// FP16 GEMV for Pascal sm61 decode shapes.
// fp16 weights [N, K] row-major, fp16 activations [B, K], fp16 or fp32 output
// [B, N]. Warp-per-row streaming kernel with fp32 accumulation; reaches the
// P40 bandwidth roofline (~316 GB/s on large rows) where cuBLAS M<=8 fp16 GEMM
// achieves roughly half of that at these shapes. Batches 1..8 are compiled
// so callers never pad rows.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

union Half8Chunk {
  int4 raw;
  __half2 h2[4];
};

// One warp owns one output row; lanes read consecutive 16-byte chunks so each
// warp iteration streams a contiguous 512-byte span of the weight row.
// OUT is __half or float; accumulation is fp32 either way. The fp32 output
// variant serves fp32-logits heads (`unemb_logits_in_fp32`): the weight and
// activations stay fp16 in HBM, only the store widens.
template <int BATCH, typename OUT>
__global__ void fp16_gemv_kernel(const __half* __restrict__ W,
                                 const __half* __restrict__ X,
                                 OUT* __restrict__ Y, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= N) return;

  const int chunks = K >> 3;  // 8 halves per 16-byte chunk
  const int4* wrow = reinterpret_cast<const int4*>(W + (size_t)row * K);
  float facc[BATCH];
#pragma unroll
  for (int b = 0; b < BATCH; ++b) facc[b] = 0.0f;

  for (int c = lane; c < chunks; c += 32) {
    Half8Chunk w;
    w.raw = __ldg(wrow + c);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(w.h2[j]);
      wv[j * 2] = f.x;
      wv[j * 2 + 1] = f.y;
    }
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      Half8Chunk a;
      a.raw = __ldg(reinterpret_cast<const int4*>(X + (size_t)b * K) + c);
      float av[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(a.h2[j]);
        av[j * 2] = f.x;
        av[j * 2 + 1] = f.y;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) facc[b] += wv[i] * av[i];
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      facc[b] += __shfl_xor_sync(0xffffffffu, facc[b], off, 32);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      if constexpr (sizeof(OUT) == 4) {
        Y[(size_t)b * N + row] = facc[b];
      } else {
        Y[(size_t)b * N + row] = __float2half(facc[b]);
      }
    }
  }
}

template <typename OUT>
static void launch_fp16_gemv(const __half* W, const __half* X, OUT* Y,
                             int64_t N, int64_t K, int64_t B,
                             cudaStream_t stream) {
  constexpr int THREADS = 256;
  constexpr int WPB = THREADS / 32;
  const int blocks = (N + WPB - 1) / WPB;
  switch (B) {
    case 1:
      fp16_gemv_kernel<1, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
    case 2:
      fp16_gemv_kernel<2, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
    case 3:
      fp16_gemv_kernel<3, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
    case 4:
      fp16_gemv_kernel<4, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
    case 5:
      fp16_gemv_kernel<5, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
    case 6:
      fp16_gemv_kernel<6, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
    case 7:
      fp16_gemv_kernel<7, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
    case 8:
      fp16_gemv_kernel<8, OUT><<<blocks, THREADS, 0, stream>>>(W, X, Y, N, K);
      break;
  }
}

void fp16_gemv(torch::Tensor& out, torch::Tensor& x, torch::Tensor& weight) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && out.is_cuda(),
              "fp16_gemv: all tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf,
              "fp16_gemv: x and weight must be fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf || out.scalar_type() == at::kFloat,
              "fp16_gemv: out must be fp16 or fp32");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
              "fp16_gemv: x, weight and out must be 2-D");
  TORCH_CHECK(
      x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
      "fp16_gemv: tensors must be contiguous");

  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  const int64_t B = x.size(0);
  TORCH_CHECK(x.size(1) == K && out.size(0) == B && out.size(1) == N,
              "fp16_gemv: shape mismatch");
  TORCH_CHECK(K % 8 == 0, "fp16_gemv: K must be a multiple of 8");
  TORCH_CHECK(B >= 1 && B <= 8, "fp16_gemv: batch must be in [1, 8]");

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const __half* W =
      reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
  const __half* X = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());

  if (out.scalar_type() == at::kFloat) {
    launch_fp16_gemv(W, X, out.data_ptr<float>(), N, K, B, stream);
  } else {
    launch_fp16_gemv(W, X, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                     N, K, B, stream);
  }
}
