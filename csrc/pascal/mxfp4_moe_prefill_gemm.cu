// Grouped multi-row MXFP4 MoE prefill GEMM for Pascal sm61.
//
// The routing blocks are moe_align_block_size blocks of up to eight flat route
// rows. A warp owns four output rows with eight lanes per row, exactly like
// the decode GEMV, so the eight lanes of one output row read consecutive
// 16-byte packed-weight chunks. Unlike the decode kernel, each lane keeps one
// fp32 accumulator per token row in the routing block: every decoded weight
// element is reused immediately for all token rows before the weight stream
// advances. Activations for one 256-element K tile are converted once per
// block into fp32 shared memory, avoiding a per-output-row fp16 conversion
// in the inner loop. The activation tile is chunk-interleaved in units of
// four elements so the eight chunk lanes can make conflict-free float4
// shared-memory loads.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace {

constexpr int kBlockM = 8;
constexpr int kChunksPerTile = 8;
constexpr int kTileK = kChunksPerTile * 32;
constexpr int kRowsPerWarp = 4;  // output rows, 8 lanes per row
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kRowsPerBlock = kWarps * kRowsPerWarp;

union H8 {
  int4 raw;
  __half2 h2[4];
};

// Same E2M1 bit decode as the decode GEMV: the table entry packs the high
// fp32 halves of the high and low nibble values for one byte.
__device__ inline unsigned e2m1_f32_high(unsigned code) {
  const unsigned mag = code & 7u;
  const unsigned bits = mag == 0u   ? 0u
                        : mag == 1u ? 0x3F000000u
                                    : (126u << 23) + (mag << 22);
  return (bits | ((code & 8u) << 28)) >> 16;
}

// Compute one lane's 32-element chunk for ROWS token rows. xs contains one
// 256-element tile per token row, permuted as (four-element unit, chunk,
// element-in-unit); cl selects this lane's logical 32-element chunk. The four
// 8-element quarters share the chunk scale; decoding one quarter at a time
// keeps the weight working set at eight registers while the chunk partials
// still pay only one scale FMA per token row.
template <int ROWS>
__device__ inline void mxfp4_prefill_chunk(int4 wraw, unsigned sb,
                                           const float* __restrict__ xs,
                                           const unsigned* __restrict__ lut,
                                           int cl, float (&acc)[kBlockM]) {
  const unsigned words[4] = {(unsigned)wraw.x, (unsigned)wraw.y,
                             (unsigned)wraw.z, (unsigned)wraw.w};
  const float scale = __uint_as_float(sb ? (sb << 23) : 0x00400000u);
  float part[ROWS];
#pragma unroll
  for (int m = 0; m < ROWS; ++m) part[m] = 0.0f;

#pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter) {
    float w[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int byte_index = quarter * 4 + j;
      const unsigned byte =
          (words[byte_index >> 2] >> ((byte_index & 3) * 8)) & 0xFFu;
      const unsigned v = lut[byte];
      w[j * 2] = __uint_as_float(v << 16);
      w[j * 2 + 1] = __uint_as_float(v & 0xFFFF0000u);
    }
#pragma unroll
    for (int m = 0; m < ROWS; ++m) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int unit = quarter * 2 + u;
        const float4 xv = *reinterpret_cast<const float4*>(
            xs + m * kTileK + (unit * kChunksPerTile + cl) * 4);
        part[m] = fmaf(w[u * 4], xv.x, part[m]);
        part[m] = fmaf(w[u * 4 + 1], xv.y, part[m]);
        part[m] = fmaf(w[u * 4 + 2], xv.z, part[m]);
        part[m] = fmaf(w[u * 4 + 3], xv.w, part[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < ROWS; ++m) acc[m] = fmaf(scale, part[m], acc[m]);
}

__global__ void mxfp4_moe_prefill_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const __half* __restrict__ X, const int* __restrict__ sorted_ids,
    const int* __restrict__ expert_ids, const int* __restrict__ num_post_ptr,
    const float* __restrict__ route_weights, __half* __restrict__ out, int N,
    int K, int input_div, int numel, int sorted_len) {
  __shared__ unsigned lut[256];
  __shared__ alignas(16) float xs[2][kBlockM * kTileK];
  __shared__ int s_route[kBlockM];
  __shared__ int s_xrow[kBlockM];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r = lane >> 3;
  const int cl = lane & 7;
  const int row = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp + r;
  const bool row_ok = row < N;
  const int m_block = blockIdx.y;
  const int expert = __ldg(expert_ids + m_block);
  const int num_post = __ldg(num_post_ptr);
  const int chunks = K >> 5;
  const int tiles = (chunks + kChunksPerTile - 1) / kChunksPerTile;

  if (tid < kBlockM) {
    const int pos = m_block * kBlockM + tid;
    int route = numel;
    if (pos < num_post && pos < sorted_len) {
      route = __ldg(sorted_ids + pos);
    }
    s_route[tid] = route;
    s_xrow[tid] = route >= 0 && route < numel ? route / input_div : -1;
  }
  __syncthreads();

  int rows = 0;
  while (rows < kBlockM && s_xrow[rows] >= 0) ++rows;

  if (expert < 0) {
    if (row_ok && cl < rows) {
      out[(size_t)s_route[cl] * N + row] = __float2half_rn(0.0f);
    }
    return;
  }

  // thread groups of 32 stage one token row each; every thread loads one
  // 16-byte vector (eight fp16 values) per K tile. Rows outside the active
  // template bucket are never read, so their warps skip the conversion and
  // shared-memory stores entirely.
  const int staged_rows = rows == 0   ? 0
                          : rows == 1 ? 1
                          : rows == 2 ? 2
                          : rows <= 4 ? 4
                                      : 8;
  const int xrow_slot = tid >> 5;
  const int xvec = tid & 31;
  const int xrow = s_xrow[xrow_slot];

  auto load_x_vec = [&](int tile) {
    const int k0 = tile * kTileK + xvec * 8;
    if (xrow >= 0 && k0 < K) {
      return __ldg(reinterpret_cast<const int4*>(X + (size_t)xrow * K + k0));
    }
    return make_int4(0, 0, 0, 0);
  };

  auto store_x_vec = [&](int4 v, int stage) {
    if (xrow_slot >= staged_rows) return;
    H8 h;
    h.raw = v;
    float vals[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h.h2[i]);
      vals[i * 2] = f.x;
      vals[i * 2 + 1] = f.y;
    }
    const int chunk = xvec >> 2;
    const int unit = (xvec & 3) * 2;
    float* row_xs = xs[stage] + xrow_slot * kTileK;
    const int dst = (unit * kChunksPerTile + chunk) * 4;
    *reinterpret_cast<float4*>(row_xs + dst) =
        make_float4(vals[0], vals[1], vals[2], vals[3]);
    *reinterpret_cast<float4*>(row_xs + dst + 32) =
        make_float4(vals[4], vals[5], vals[6], vals[7]);
  };

  const int packed_chunks = K >> 5;
  const uint8_t* wrow = W + ((size_t)expert * N + row) * (size_t)(K >> 1);
  const uint8_t* srow = S + ((size_t)expert * N + row) * (size_t)chunks;

  auto load_w_vec = [&](int tile) {
    const int chunk = tile * kChunksPerTile + cl;
    if (row_ok && chunk < packed_chunks) {
      return __ldg(reinterpret_cast<const int4*>(wrow) + chunk);
    }
    return make_int4(0, 0, 0, 0);
  };
  auto load_scale = [&](int tile) -> unsigned {
    const int chunk = tile * kChunksPerTile + cl;
    return row_ok && chunk < chunks ? (unsigned)__ldg(srow + chunk) : 0u;
  };

  lut[tid] = (e2m1_f32_high(tid >> 4) << 16) | e2m1_f32_high(tid & 15);
  store_x_vec(load_x_vec(0), 0);
  int4 wreg = load_w_vec(0);
  unsigned sb = load_scale(0);
  __syncthreads();

  float acc[kBlockM];
#pragma unroll
  for (int m = 0; m < kBlockM; ++m) acc[m] = 0.0f;

  for (int tile = 0; tile < tiles; ++tile) {
    const int stage = tile & 1;
    int4 next_x = make_int4(0, 0, 0, 0);
    int4 next_w = make_int4(0, 0, 0, 0);
    unsigned next_sb = 0u;
    if (tile + 1 < tiles) {
      next_x = load_x_vec(tile + 1);
      next_w = load_w_vec(tile + 1);
      next_sb = load_scale(tile + 1);
    }
    if (rows == 1) {
      mxfp4_prefill_chunk<1>(wreg, sb, xs[stage], lut, cl, acc);
    } else if (rows == 2) {
      mxfp4_prefill_chunk<2>(wreg, sb, xs[stage], lut, cl, acc);
    } else if (rows > 0 && rows <= 4) {
      mxfp4_prefill_chunk<4>(wreg, sb, xs[stage], lut, cl, acc);
    } else if (rows > 0) {
      mxfp4_prefill_chunk<8>(wreg, sb, xs[stage], lut, cl, acc);
    }

    if (tile + 1 < tiles) {
      store_x_vec(next_x, stage ^ 1);
      __syncthreads();
    }
    wreg = next_w;
    sb = next_sb;
  }

#pragma unroll
  for (int m = 0; m < kBlockM; ++m) {
    if (m < rows) {
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], off, 8);
      }
    }
  }
  if (row_ok && cl < rows) {
    const int m = cl;
    const int route = s_route[m];
    const float rw =
        route_weights != nullptr ? __ldg(route_weights + route) : 1.0f;
    out[(size_t)route * N + row] = __float2half_rn(acc[m] * rw);
  }
}

}  // namespace

// out[num_routes,N] fp16, addressed by flat route id. x[Xrows,K] fp16,
// weight[E,N,K/2] packed MXFP4 and weight_scales[E,N,K/32] E8M0.
// sorted_token_ids/expert_ids/num_tokens_post_padded come from
// moe_align_block_size at block size eight. input_row_div maps a route id to
// an x row; topk_weights optionally multiplies output rows in the epilogue.
void mxfp4_moe_prefill_gemm(torch::Tensor& out, torch::Tensor& x,
                            torch::Tensor& weight, torch::Tensor& weight_scales,
                            torch::Tensor& sorted_token_ids,
                            torch::Tensor& expert_ids,
                            torch::Tensor& num_tokens_post_padded,
                            const std::optional<torch::Tensor>& topk_weights,
                            int64_t input_row_div) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scales.is_cuda() &&
                  out.is_cuda() && sorted_token_ids.is_cuda() &&
                  expert_ids.is_cuda() && num_tokens_post_padded.is_cuda(),
              "mxfp4_moe_prefill_gemm: tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf,
              "mxfp4_moe_prefill_gemm: x must be fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf,
              "mxfp4_moe_prefill_gemm: out must be fp16");
  TORCH_CHECK(weight.scalar_type() == at::kByte &&
                  weight_scales.scalar_type() == at::kByte,
              "mxfp4_moe_prefill_gemm: weights and scales must be uint8");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_tokens_post_padded.scalar_type() == at::kInt,
              "mxfp4_moe_prefill_gemm: routing metadata must be int32");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 3 && weight_scales.dim() == 3 &&
                  out.dim() == 2,
              "mxfp4_moe_prefill_gemm: bad tensor ranks");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                  weight_scales.is_contiguous() && out.is_contiguous() &&
                  sorted_token_ids.is_contiguous() &&
                  expert_ids.is_contiguous() &&
                  num_tokens_post_padded.is_contiguous(),
              "mxfp4_moe_prefill_gemm: tensors must be contiguous");

  const int64_t N = weight.size(1);
  const int64_t K = weight.size(2) * 2;
  const int64_t numel = out.size(0);
  TORCH_CHECK(K % 32 == 0,
              "mxfp4_moe_prefill_gemm: K must be a multiple of 32");
  TORCH_CHECK(weight_scales.size(0) == weight.size(0) &&
                  weight_scales.size(1) == N && weight_scales.size(2) == K / 32,
              "mxfp4_moe_prefill_gemm: scale layout must be (E,N,K/32)");
  TORCH_CHECK(x.size(1) == K && out.size(1) == N,
              "mxfp4_moe_prefill_gemm: GEMM shape mismatch");
  TORCH_CHECK(input_row_div > 0,
              "mxfp4_moe_prefill_gemm: bad input row divisor");
  TORCH_CHECK(
      expert_ids.numel() == (sorted_token_ids.numel() + kBlockM - 1) / kBlockM,
      "mxfp4_moe_prefill_gemm: routing length mismatch");
  TORCH_CHECK(num_tokens_post_padded.numel() >= 1,
              "mxfp4_moe_prefill_gemm: missing routing length");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16) == 0 &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
              "mxfp4_moe_prefill_gemm: 16-byte alignment required");
  if (numel == 0 || N == 0 || x.size(0) == 0 || sorted_token_ids.numel() == 0) {
    return;
  }

  const float* rw = nullptr;
  if (topk_weights.has_value()) {
    TORCH_CHECK(
        topk_weights->is_cuda() && topk_weights->scalar_type() == at::kFloat &&
            topk_weights->is_contiguous() && topk_weights->numel() >= numel,
        "mxfp4_moe_prefill_gemm: topk_weights must be fp32 [numel]");
    rw = topk_weights->data_ptr<float>();
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int m_blocks = (sorted_token_ids.numel() + kBlockM - 1) / kBlockM;
  const dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, m_blocks);
  mxfp4_moe_prefill_kernel<<<grid, kThreads, 0, stream>>>(
      weight.data_ptr<uint8_t>(), weight_scales.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      sorted_token_ids.data_ptr<int>(), expert_ids.data_ptr<int>(),
      num_tokens_post_padded.data_ptr<int>(), rw,
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), static_cast<int>(N),
      static_cast<int>(K), static_cast<int>(input_row_div),
      static_cast<int>(numel), static_cast<int>(sorted_token_ids.numel()));
}
