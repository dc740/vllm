// Decode-grouped W8A16 MoE GEMV for Pascal sm61.
//
// Weights are the canonical WNA16 uint8(q+128) rows [E,N,K]. Subtracting
// 128 is a high-bit flip, so each 16-byte weight vector is converted to the
// signed symmetric payload with four XORs and then directly fused into fp32
// FMAs. There is no per-element subtract/scale pipeline; the group scale is
// applied once per 16-element chunk.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace {

union Q16 {
  int4 raw;
  int8_t s[16];
};

union H8 {
  int4 raw;
  __half2 h2[4];
};

struct A16 {
  float v[16];
  __device__ inline void load(const __half* p, int chunk) {
    H8 a0, a1;
    const int4* q = reinterpret_cast<const int4*>(p) + chunk * 2;
    a0.raw = __ldg(q);
    a1.raw = __ldg(q + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __half22float2(a0.h2[j]);
      const float2 f1 = __half22float2(a1.h2[j]);
      v[j * 2] = f0.x;
      v[j * 2 + 1] = f0.y;
      v[8 + j * 2] = f1.x;
      v[8 + j * 2 + 1] = f1.y;
    }
  }
};

__device__ inline void load_q16_biased(const uint8_t* p, float out[16]) {
  Q16 w;
  w.raw = __ldg(reinterpret_cast<const int4*>(p));
  w.raw.x ^= 0x80808080u;
  w.raw.y ^= 0x80808080u;
  w.raw.z ^= 0x80808080u;
  w.raw.w ^= 0x80808080u;
#pragma unroll
  for (int i = 0; i < 16; ++i) out[i] = (float)w.s[i];
}

// x grid positions are sorted route positions. Equal consecutive expert ids
// form a group, and every BATCH-th position in a group is a leader. A leader
// streams the expert rows once for up to BATCH routes. y tiles output rows,
// WROWS adjacent output rows per warp. BATCH is the padded token batch, which
// bounds the number of routes any one expert can receive for unique top-k ids.
template <int BATCH, int WROWS>
__global__ void w8a16_moe_gemv_kernel(
    const uint8_t* __restrict__ W, const __half* __restrict__ X,
    const float* __restrict__ scales, const int* __restrict__ sorted_ids,
    const int* __restrict__ expert_ids, const int* __restrict__ num_post_ptr,
    const float* __restrict__ route_weights, __half* __restrict__ out, int N,
    int K, int input_div, int group_size, int mul_route_weight) {
  constexpr int WPB = 8;  // 256 threads
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int pos = blockIdx.x;
  const int num_post = __ldg(num_post_ptr);
  if (pos >= num_post) return;
  const int expert = __ldg(expert_ids + pos);
  const int row0 = (blockIdx.y * WPB + warp) * WROWS;

  if (expert < 0) {
    if (lane == 0) {
      const int route = __ldg(sorted_ids + pos);
#pragma unroll
      for (int wr = 0; wr < WROWS; ++wr) {
        const int row = row0 + wr;
        if (row < N) out[(size_t)route * N + row] = __float2half_rn(0.0f);
      }
    }
    return;
  }

  int start = pos;
  while (start > 0 && __ldg(expert_ids + start - 1) == expert) --start;
  if ((pos - start) % BATCH != 0) return;
  int end = pos + 1;
  while (end < num_post && __ldg(expert_ids + end) == expert) ++end;
  const int rows = min(BATCH, end - pos);

  const int chunks = K >> 4;
  const int groups = K / group_size;
  const int chunks_per_group = group_size >> 4;
  const size_t expert_woff = (size_t)expert * (size_t)N * (size_t)K;
  const size_t expert_soff = (size_t)expert * (size_t)N * (size_t)groups;
  float acc[BATCH][WROWS];
#pragma unroll
  for (int r = 0; r < BATCH; ++r) {
#pragma unroll
    for (int wr = 0; wr < WROWS; ++wr) acc[r][wr] = 0.0f;
  }

  for (int c = lane; c < chunks; c += 32) {
    if constexpr (BATCH <= 2 && WROWS > 1) {
      // At decode batch 1-2 the activation conversion cost is significant.
      // Keep the one/two activation chunks in registers and reuse them across
      // the output rows owned by this warp. Weight elements are still loaded
      // and converted exactly once.
      float av[BATCH][16];
#pragma unroll
      for (int r = 0; r < BATCH; ++r) {
        if (r < rows) {
          const int route = __ldg(sorted_ids + pos + r);
          const int xrow = route / input_div;
          A16 a;
          a.load(X + (size_t)xrow * K, c);
#pragma unroll
          for (int i = 0; i < 16; ++i) av[r][i] = a.v[i];
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) av[r][i] = 0.0f;
        }
      }
#pragma unroll
      for (int wr = 0; wr < WROWS; ++wr) {
        const int row = row0 + wr;
        if (row >= N) continue;
        float wv[16];
        load_q16_biased(W + expert_woff + (size_t)row * K + c * 16, wv);
        const float ws = __ldg(scales + expert_soff + (size_t)row * groups +
                               c / chunks_per_group);
#pragma unroll
        for (int r = 0; r < BATCH; ++r) {
          if (r < rows) {
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) part = fmaf(wv[i], av[r][i], part);
            acc[r][wr] = fmaf(ws, part, acc[r][wr]);
          }
        }
      }
    } else {
#pragma unroll
      for (int wr = 0; wr < WROWS; ++wr) {
        const int row = row0 + wr;
        if (row >= N) continue;
        float wv[16];
        load_q16_biased(W + expert_woff + (size_t)row * K + c * 16, wv);
        const float ws = __ldg(scales + expert_soff + (size_t)row * groups +
                               c / chunks_per_group);
#pragma unroll
        for (int r = 0; r < BATCH; ++r) {
          if (r < rows) {
            const int route = __ldg(sorted_ids + pos + r);
            const int xrow = route / input_div;
            A16 a;
            a.load(X + (size_t)xrow * K, c);
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) part = fmaf(wv[i], a.v[i], part);
            acc[r][wr] = fmaf(ws, part, acc[r][wr]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int r = 0; r < BATCH; ++r) {
#pragma unroll
      for (int wr = 0; wr < WROWS; ++wr) {
        acc[r][wr] += __shfl_xor_sync(0xffffffffu, acc[r][wr], off, 32);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < BATCH; ++r) {
      if (r < rows) {
        const int route = __ldg(sorted_ids + pos + r);
        const float rw = mul_route_weight ? __ldg(route_weights + route) : 1.0f;
#pragma unroll
        for (int wr = 0; wr < WROWS; ++wr) {
          const int row = row0 + wr;
          if (row < N) {
            out[(size_t)route * N + row] = __float2half_rn(acc[r][wr] * rw);
          }
        }
      }
    }
  }
}

template <int BATCH, int WROWS>
void launch_one(const uint8_t* W, const __half* X, const float* scales,
                const int* sorted_ids, const int* expert_ids,
                const int* num_post, const float* route_weights, __half* out,
                int routes, int N, int K, int input_div, int group_size,
                int mul_route_weight, cudaStream_t stream) {
  constexpr int WPB = 8;
  dim3 grid(routes, (N + WPB * WROWS - 1) / (WPB * WROWS));
  w8a16_moe_gemv_kernel<BATCH, WROWS><<<grid, 256, 0, stream>>>(
      W, X, scales, sorted_ids, expert_ids, num_post, route_weights, out, N,
      K, input_div, group_size, mul_route_weight);
}

template <int BATCH>
void launch_batch(const uint8_t* W, const __half* X, const float* scales,
                  const int* sorted_ids, const int* expert_ids,
                  const int* num_post, const float* route_weights, __half* out,
                  int routes, int N, int K, int input_div, int group_size,
                  int mul_route_weight, int rows_per_warp,
                  cudaStream_t stream) {
  if constexpr (BATCH == 1) {
    if (rows_per_warp == 4) {
      launch_one<1, 4>(W, X, scales, sorted_ids, expert_ids, num_post,
                       route_weights, out, routes, N, K, input_div, group_size,
                       mul_route_weight, stream);
      return;
    }
    if (rows_per_warp == 2) {
      launch_one<1, 2>(W, X, scales, sorted_ids, expert_ids, num_post,
                       route_weights, out, routes, N, K, input_div, group_size,
                       mul_route_weight, stream);
      return;
    }
  } else if constexpr (BATCH == 2) {
    if (rows_per_warp == 2) {
      launch_one<2, 2>(W, X, scales, sorted_ids, expert_ids, num_post,
                       route_weights, out, routes, N, K, input_div, group_size,
                       mul_route_weight, stream);
      return;
    }
  }
  TORCH_CHECK(rows_per_warp == 1,
              "w8a16_moe_gemv: unsupported rows_per_warp ", rows_per_warp,
              " for batch ", BATCH);
  launch_one<BATCH, 1>(W, X, scales, sorted_ids, expert_ids, num_post,
                       route_weights, out, routes, N, K, input_div, group_size,
                       mul_route_weight, stream);
}

}  // namespace

void w8a16_moe_gemv(torch::Tensor& out, torch::Tensor& x,
                    torch::Tensor& weight, torch::Tensor& weight_scales,
                    torch::Tensor& sorted_token_ids,
                    torch::Tensor& expert_ids,
                    torch::Tensor& num_tokens_post_padded,
                    const std::optional<torch::Tensor>& topk_weights,
                    int64_t input_row_div, int64_t group_size,
                    int64_t padded_batch, int64_t rows_per_warp) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scales.is_cuda() &&
                  out.is_cuda(),
              "w8a16_moe_gemv: x, weight, scales and out must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf,
              "w8a16_moe_gemv: x must be fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf,
              "w8a16_moe_gemv: out must be fp16");
  TORCH_CHECK(weight.scalar_type() == at::kByte,
              "w8a16_moe_gemv: weight must be uint8(q+128)");
  TORCH_CHECK(weight_scales.scalar_type() == at::kFloat,
              "w8a16_moe_gemv: scales must be fp32");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_tokens_post_padded.scalar_type() == at::kInt,
              "w8a16_moe_gemv: routing metadata must be int32");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 3 && weight_scales.dim() == 3 &&
                  out.dim() == 2,
              "w8a16_moe_gemv: bad tensor ranks");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                  weight_scales.is_contiguous() && out.is_contiguous() &&
                  sorted_token_ids.is_contiguous() &&
                  expert_ids.is_contiguous() &&
                  num_tokens_post_padded.is_contiguous(),
              "w8a16_moe_gemv: tensors must be contiguous");

  const int64_t N = weight.size(1);
  const int64_t K = weight.size(2);
  TORCH_CHECK(weight_scales.size(0) == weight.size(0) &&
                  weight_scales.size(1) == N,
              "w8a16_moe_gemv: scale expert/row shape mismatch");
  TORCH_CHECK(x.size(1) == K && out.size(1) == N,
              "w8a16_moe_gemv: GEMM shape mismatch");
  TORCH_CHECK(K % 16 == 0, "w8a16_moe_gemv: K must be a multiple of 16");
  TORCH_CHECK(group_size % 16 == 0 && K % group_size == 0,
              "w8a16_moe_gemv: group_size must be a multiple of 16 dividing K");
  TORCH_CHECK(weight_scales.size(2) == K / group_size,
              "w8a16_moe_gemv: scale group shape mismatch");
  TORCH_CHECK(input_row_div > 0, "w8a16_moe_gemv: bad input row divisor");
  TORCH_CHECK(sorted_token_ids.numel() == expert_ids.numel(),
              "w8a16_moe_gemv: routing length mismatch");
  TORCH_CHECK(num_tokens_post_padded.numel() >= 1,
              "w8a16_moe_gemv: missing routing length");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16) == 0 &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
              "w8a16_moe_gemv: 16-byte alignment required");

  const float* rw = nullptr;
  if (topk_weights.has_value()) {
    TORCH_CHECK(topk_weights->is_cuda() &&
                    topk_weights->scalar_type() == at::kFloat &&
                    topk_weights->is_contiguous(),
                "w8a16_moe_gemv: topk_weights must be contiguous fp32 CUDA");
    rw = topk_weights->data_ptr<float>();
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const uint8_t* W = weight.data_ptr<uint8_t>();
  const __half* X = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const float* scales = weight_scales.data_ptr<float>();
  const int* sorted = sorted_token_ids.data_ptr<int>();
  const int* eids = expert_ids.data_ptr<int>();
  const int* npost = num_tokens_post_padded.data_ptr<int>();
  __half* Y = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int routes = sorted_token_ids.numel();

  switch (padded_batch) {
    case 1:
      launch_batch<1>(W, X, scales, sorted, eids, npost, rw, Y, routes, N, K,
                      input_row_div, group_size, rw != nullptr, rows_per_warp,
                      stream);
      break;
    case 2:
      launch_batch<2>(W, X, scales, sorted, eids, npost, rw, Y, routes, N, K,
                      input_row_div, group_size, rw != nullptr, rows_per_warp,
                      stream);
      break;
    case 4:
      launch_batch<4>(W, X, scales, sorted, eids, npost, rw, Y, routes, N, K,
                      input_row_div, group_size, rw != nullptr, rows_per_warp,
                      stream);
      break;
    case 8:
      launch_batch<8>(W, X, scales, sorted, eids, npost, rw, Y, routes, N, K,
                      input_row_div, group_size, rw != nullptr, rows_per_warp,
                      stream);
      break;
    default:
      TORCH_CHECK(false, "w8a16_moe_gemv: padded batch must be one of {1,2,4,8}");
  }
}
