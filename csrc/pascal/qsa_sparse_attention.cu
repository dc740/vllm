// Pascal fp16 QSA sparse attention over vLLM paged K/V.
// Ported from the validated decode harness math: one warp owns a split-K
// chunk for a tile of adjacent query heads, fp16 rows are read as vectors,
// and softmax statistics are accumulated in fp32.  This version is batched
// and resolves request-relative selected tokens through the paged block table.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kMainDim = 256;
constexpr int kDimsPerLane = 8;
constexpr float kNegInf = -3.0e38f;

union HalfVec8 {
  int4 words;
  __half2 h[4];
};

__device__ __forceinline__ void unpack_half8(int4 raw, float* out) {
  HalfVec8 u;
  u.words = raw;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 x = __half22float2(u.h[i]);
    out[2 * i] = x.x;
    out[2 * i + 1] = x.y;
  }
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, stride);
  }
  return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, stride));
  }
  return x;
}

template <int QT>
__global__ void qsa_sparse_partial_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, const int* __restrict__ indices,
    const int64_t* __restrict__ positions, const int* __restrict__ block_table,
    const int* __restrict__ token_to_req, float* __restrict__ partials,
    int q_heads, int kv_heads, int rows, int num_requests, int num_cache_blocks,
    int page_size, int block_topk, int compress_ratio, int chunks,
    float softmax_scale, int64_t q_stride_row, int64_t q_stride_head,
    int64_t k_stride_block, int64_t k_stride_token, int64_t k_stride_head,
    int64_t v_stride_block, int64_t v_stride_token, int64_t v_stride_head,
    int64_t indices_stride_row, int64_t table_stride_req) {
  constexpr int D = kMainDim;
  constexpr int DPL = kDimsPerLane;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int chunk = blockIdx.x * kWarpsPerBlock + warp;
  if (chunk >= chunks) return;
  const int row = blockIdx.z;
  const int qh0 = blockIdx.y * QT;
  const int group_size = q_heads / kv_heads;
  const int kvh = qh0 / group_size;
  const int dim0 = lane * DPL;

  const int request = __ldg(token_to_req + row);
  const int64_t position = __ldg(positions + row);
  const int seq_len = position >= 0 ? (int)position + 1 : 0;
  const int visible_blocks = seq_len / compress_ratio;
  const int expanded_count = min(visible_blocks, block_topk) * compress_ratio;
  const int tail_count = seq_len - visible_blocks * compress_ratio;
  const int valid_count = expanded_count + tail_count;
  const int chunk_items = (valid_count + chunks - 1) / chunks;
  const int begin = chunk * chunk_items;
  const int end = min(valid_count, begin + chunk_items);

  float qreg[QT][DPL];
#pragma unroll
  for (int qt = 0; qt < QT; ++qt) {
    const __half* qptr = q + row * q_stride_row + (qh0 + qt) * q_stride_head + dim0;
    unpack_half8(__ldg(reinterpret_cast<const int4*>(qptr)), qreg[qt]);
  }

  float acc[QT][DPL];
  float m[QT];
  float l[QT];
#pragma unroll
  for (int qt = 0; qt < QT; ++qt) {
    m[qt] = kNegInf;
    l[qt] = 0.0f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) acc[qt][i] = 0.0f;
  }

  for (int item = begin; item < end; ++item) {
    int logical = -1;
    if (item < expanded_count) {
      const int block = __ldg(indices + row * indices_stride_row + item / compress_ratio);
      if (block >= 0) logical = block * compress_ratio + item % compress_ratio;
    } else {
      const int tail_offset = item - expanded_count;
      if (tail_offset < tail_count) {
        logical = visible_blocks * compress_ratio + tail_offset;
      }
    }
    bool valid = request >= 0 && request < num_requests && logical >= 0;
    int physical_page = -1;
    int page_offset = 0;
    if (valid) {
      const int selected_page = logical / page_size;
      page_offset = logical - selected_page * page_size;
      physical_page = __ldg(block_table + request * table_stride_req + selected_page);
      valid = physical_page >= 0 && physical_page < num_cache_blocks;
    }
    if (!valid) continue;

    const int64_t kbase = (int64_t)physical_page * k_stride_block +
        (int64_t)page_offset * k_stride_token + (int64_t)kvh * k_stride_head + dim0;
    const int64_t vbase = (int64_t)physical_page * v_stride_block +
        (int64_t)page_offset * v_stride_token + (int64_t)kvh * v_stride_head + dim0;
    float kval[DPL];
    float vval[DPL];
    unpack_half8(__ldg(reinterpret_cast<const int4*>(k + kbase)), kval);
    unpack_half8(__ldg(reinterpret_cast<const int4*>(v + vbase)), vval);

#pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < DPL; ++i) dot = fmaf(qreg[qt][i], kval[i], dot);
      dot = warp_sum(dot);
      const float score = dot * softmax_scale;
      if (score > m[qt]) {
        const float corr = expf(m[qt] - score);
        l[qt] *= corr;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[qt][i] *= corr;
        m[qt] = score;
      }
      const float p = expf(score - m[qt]);
      l[qt] += p;
#pragma unroll
      for (int i = 0; i < DPL; ++i) acc[qt][i] = fmaf(p, vval[i], acc[qt][i]);
    }
  }

#pragma unroll
  for (int qt = 0; qt < QT; ++qt) {
    const int qh = qh0 + qt;
    const size_t dst =
        (((size_t)row * q_heads + qh) * chunks + chunk) * (D + 2);
#pragma unroll
    for (int i = 0; i < DPL; ++i) partials[dst + dim0 + i] = acc[qt][i];
    if (lane == 0) {
      partials[dst + D] = m[qt];
      partials[dst + D + 1] = l[qt];
    }
  }
}

template <int D>
__global__ void qsa_sparse_reduce_kernel(
    const float* __restrict__ partials, const __half* __restrict__ gate,
    __half* __restrict__ out, int q_heads, int chunks, int64_t gate_stride_row,
    int64_t gate_stride_head, int64_t out_stride_row, int64_t out_stride_head) {
  extern __shared__ float smem[];
  float* weights = smem;
  float* red = smem + chunks;
  float* scalar = red + 32;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  const int row = blockIdx.y;
  const int qh = blockIdx.x;
  const size_t base = ((size_t)row * q_heads + qh) * chunks * (D + 2);

  float local_max = kNegInf;
  for (int c = tid; c < chunks; c += blockDim.x) {
    local_max = fmaxf(local_max, partials[base + (size_t)c * (D + 2) + D]);
  }
  local_max = warp_max(local_max);
  if (lane == 0) red[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float x = lane < nwarps ? red[lane] : kNegInf;
    x = warp_max(x);
    if (lane == 0) scalar[0] = x;
  }
  __syncthreads();
  const float max_m = scalar[0];
  __syncthreads();

  for (int c = tid; c < chunks; c += blockDim.x) {
    const float mc = partials[base + (size_t)c * (D + 2) + D];
    weights[c] = mc == kNegInf ? 0.0f : expf(mc - max_m);
  }
  __syncthreads();

  float local_l = 0.0f;
  for (int c = tid; c < chunks; c += blockDim.x) {
    const float lc = partials[base + (size_t)c * (D + 2) + D + 1];
    local_l += lc * weights[c];
  }
  local_l = warp_sum(local_l);
  if (lane == 0) red[wid] = local_l;
  __syncthreads();
  if (wid == 0) {
    float x = lane < nwarps ? red[lane] : 0.0f;
    x = warp_sum(x);
    if (lane == 0) scalar[0] = x;
  }
  __syncthreads();
  const float total_l = scalar[0];

  for (int d = tid; d < D; d += blockDim.x) {
    float num = 0.0f;
    for (int c = 0; c < chunks; ++c) {
      num += partials[base + (size_t)c * (D + 2) + d] * weights[c];
    }
    float o = total_l > 0.0f ? num / total_l : 0.0f;
    const int64_t goff = row * gate_stride_row + qh * gate_stride_head + d;
    const float g = __half2float(gate[goff]);
    o *= 1.0f / (1.0f + expf(-g));
    out[row * out_stride_row + qh * out_stride_head + d] = __float2half(o);
  }
}

int sanitize_q_tile(int q_heads, int kv_heads, int q_tile) {
  if (q_heads % kv_heads != 0) return 1;
  const int group = q_heads / kv_heads;
  if ((q_tile == 2 || q_tile == 4 || q_tile == 8) && group % q_tile == 0 &&
      q_heads % q_tile == 0) {
    return q_tile;
  }
  return 1;
}

template <int QT>
void launch_qsa_qt(const __half* q, const __half* k, const __half* v,
                   const int* indices, const int64_t* positions,
                   const int* block_table, const int* token_to_req, float* partials,
                   const __half* gate, __half* out, int rows, int q_heads,
                   int kv_heads, int num_requests, int num_cache_blocks,
                   int page_size, int block_topk, int compress_ratio, int chunks,
                   float softmax_scale, int64_t q_stride_row,
                   int64_t q_stride_head, int64_t k_stride_block,
                   int64_t k_stride_token, int64_t k_stride_head,
                   int64_t v_stride_block, int64_t v_stride_token,
                   int64_t v_stride_head, int64_t indices_stride_row,
                   int64_t table_stride_req, int64_t gate_stride_row,
                   int64_t gate_stride_head, int64_t out_stride_row,
                   int64_t out_stride_head, cudaStream_t stream) {
  const dim3 block(kWarpsPerBlock * 32);
  const dim3 grid((chunks + kWarpsPerBlock - 1) / kWarpsPerBlock, q_heads / QT,
                  rows);
  qsa_sparse_partial_kernel<QT><<<grid, block, 0, stream>>>(
      q, k, v, indices, positions, block_table, token_to_req, partials, q_heads,
      kv_heads, rows, num_requests, num_cache_blocks, page_size, block_topk,
      compress_ratio, chunks, softmax_scale, q_stride_row, q_stride_head, k_stride_block,
      k_stride_token, k_stride_head, v_stride_block, v_stride_token,
      v_stride_head, indices_stride_row, table_stride_req);
  const dim3 reduce_grid(q_heads, rows);
  const int reduce_threads = 256;
  const size_t smem = ((size_t)chunks + 32 + 2) * sizeof(float);
  qsa_sparse_reduce_kernel<kMainDim><<<reduce_grid, reduce_threads, smem,
                                       stream>>>(
      partials, gate, out, q_heads, chunks, gate_stride_row, gate_stride_head,
      out_stride_row, out_stride_head);
}

}  // namespace

void pascal_qsa_sparse_attention(
    torch::Tensor& out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, torch::Tensor& indices,
    torch::Tensor& positions, torch::Tensor& block_table,
    torch::Tensor& token_to_req, torch::Tensor& output_gate,
    int64_t compress_ratio, int64_t chunks, int64_t q_tile,
    double softmax_scale) {
  TORCH_CHECK(query.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda() &&
                  indices.is_cuda() && positions.is_cuda() && block_table.is_cuda() &&
                  token_to_req.is_cuda() && output_gate.is_cuda() &&
                  out.is_cuda(),
              "pascal_qsa_sparse_attention: all tensors must be CUDA");
  TORCH_CHECK(query.scalar_type() == at::kHalf &&
                  key_cache.scalar_type() == at::kHalf &&
                  value_cache.scalar_type() == at::kHalf &&
                  output_gate.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "pascal_qsa_sparse_attention: Q/K/V/gate/out must be fp16");
  TORCH_CHECK(indices.scalar_type() == at::kInt &&
                  block_table.scalar_type() == at::kInt &&
                  token_to_req.scalar_type() == at::kInt,
              "pascal_qsa_sparse_attention: indices/table/request ids must be int32");
  TORCH_CHECK(positions.scalar_type() == at::kLong,
              "pascal_qsa_sparse_attention: positions must be int64");
  TORCH_CHECK(query.dim() == 3 && key_cache.dim() == 4 &&
                  value_cache.dim() == 4 && out.dim() == 3 &&
                  output_gate.dim() == 3,
              "pascal_qsa_sparse_attention: invalid tensor ranks");
  TORCH_CHECK(indices.dim() == 2 && positions.dim() == 1 &&
                  block_table.dim() == 2 && token_to_req.dim() == 1,
              "pascal_qsa_sparse_attention: invalid metadata ranks");

  const int rows = query.size(0);
  const int q_heads = query.size(1);
  const int head_dim = query.size(2);
  const int kv_heads = key_cache.size(2);
  const int page_size = key_cache.size(1);
  TORCH_CHECK(head_dim == kMainDim,
              "pascal_qsa_sparse_attention: only head_dim 256 is supported");
  TORCH_CHECK(out.sizes() == query.sizes() &&
                  output_gate.sizes() == query.sizes(),
              "pascal_qsa_sparse_attention: output/gate shape mismatch");
  TORCH_CHECK(value_cache.sizes() == key_cache.sizes(),
              "pascal_qsa_sparse_attention: K/V cache shape mismatch");
  TORCH_CHECK(key_cache.size(3) == head_dim && value_cache.size(3) == head_dim,
              "pascal_qsa_sparse_attention: cache head dim mismatch");
  TORCH_CHECK(q_heads % kv_heads == 0,
              "pascal_qsa_sparse_attention: query heads must group evenly");
  TORCH_CHECK(indices.size(0) == rows && indices.size(1) >= 1,
              "pascal_qsa_sparse_attention: compressed block ids need one column");
  TORCH_CHECK(positions.size(0) == rows,
              "pascal_qsa_sparse_attention: one position per row required");
  TORCH_CHECK(compress_ratio > 0,
              "pascal_qsa_sparse_attention: compress_ratio must be positive");
  TORCH_CHECK(token_to_req.size(0) == rows,
              "pascal_qsa_sparse_attention: one request id per row required");
  TORCH_CHECK(query.stride(2) == 1 && key_cache.stride(3) == 1 &&
                  value_cache.stride(3) == 1 && output_gate.stride(2) == 1 &&
                  out.stride(2) == 1,
              "pascal_qsa_sparse_attention: head dims must be contiguous");
  TORCH_CHECK(indices.stride(1) == 1 && positions.stride(0) == 1 &&
                  block_table.stride(1) == 1 && token_to_req.stride(0) == 1,
              "pascal_qsa_sparse_attention: metadata inner dims must be contiguous");
  TORCH_CHECK(chunks > 0 && chunks <= 256,
              "pascal_qsa_sparse_attention: chunks must be in [1,256]");

  // The vectorized kernel requires every row/head/token start to be 16-byte
  // aligned.  vLLM's fp16 packed QSA pages satisfy this for head_dim 256.
  auto aligned16 = [](const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
  };
  TORCH_CHECK(aligned16(query.data_ptr()) && aligned16(key_cache.data_ptr()) &&
                  aligned16(value_cache.data_ptr()) &&
                  aligned16(output_gate.data_ptr()) && aligned16(out.data_ptr()),
              "pascal_qsa_sparse_attention: base pointers must be 16-byte aligned");
  TORCH_CHECK(query.stride(0) % 8 == 0 && query.stride(1) % 8 == 0 &&
                  key_cache.stride(0) % 8 == 0 && key_cache.stride(1) % 8 == 0 &&
                  key_cache.stride(2) % 8 == 0 && value_cache.stride(0) % 8 == 0 &&
                  value_cache.stride(1) % 8 == 0 && value_cache.stride(2) % 8 == 0 &&
                  output_gate.stride(0) % 8 == 0 && output_gate.stride(1) % 8 == 0 &&
                  out.stride(0) % 8 == 0 && out.stride(1) % 8 == 0,
              "pascal_qsa_sparse_attention: strides must preserve 16-byte alignment");
  if (rows == 0) return;

  auto partials = torch::empty(
      {(int64_t)rows * q_heads * chunks * (kMainDim + 2)},
      torch::TensorOptions().dtype(torch::kFloat32).device(query.device()));

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const __half* q = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
  const __half* k = reinterpret_cast<const __half*>(key_cache.data_ptr<at::Half>());
  const __half* v = reinterpret_cast<const __half*>(value_cache.data_ptr<at::Half>());
  const __half* gate = reinterpret_cast<const __half*>(output_gate.data_ptr<at::Half>());
  __half* outp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int tile = sanitize_q_tile(q_heads, kv_heads, q_tile);
  const int block_topk = indices.size(1);

#define LAUNCH_ARGS                                                              \
  q, k, v, indices.data_ptr<int>(), positions.data_ptr<int64_t>(),               \
      block_table.data_ptr<int>(), token_to_req.data_ptr<int>(),                 \
      partials.data_ptr<float>(), gate, outp, rows,                              \
      q_heads, kv_heads, block_table.size(0), key_cache.size(0), page_size,       \
      block_topk, (int)compress_ratio, (int)chunks, (float)softmax_scale,         \
      query.stride(0), query.stride(1), key_cache.stride(0), key_cache.stride(1), \
      key_cache.stride(2), value_cache.stride(0), value_cache.stride(1),         \
      value_cache.stride(2), indices.stride(0), block_table.stride(0),           \
      output_gate.stride(0), output_gate.stride(1), out.stride(0), out.stride(1), \
      stream

  if (tile == 8) {
    launch_qsa_qt<8>(LAUNCH_ARGS);
  } else if (tile == 4) {
    launch_qsa_qt<4>(LAUNCH_ARGS);
  } else if (tile == 2) {
    launch_qsa_qt<2>(LAUNCH_ARGS);
  } else {
    launch_qsa_qt<1>(LAUNCH_ARGS);
  }
#undef LAUNCH_ARGS
}
