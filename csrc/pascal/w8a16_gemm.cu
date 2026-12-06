// W8A16 dequantize GEMV/GEMM for Pascal sm61.
// int8 weights [N, kpad] + fp32 row/group scales, fp16 activations [B, kpad],
// fp32 output [B, N]. Warp-per-row streaming kernel; the compiled batch sizes
// are 1, 2, 4 and 8, callers pad B up to the next compiled size.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

union Char16 {
  int4 raw;
  char4 c[4];
};

union Half8 {
  int4 raw;
  __half2 h2[4];
};

// Loads 16 fp16 activation values starting at base + c*16 as fp32.
struct ActVec16 {
  float v[16];
  __device__ inline void load(const __half* p, int chunk) {
    Half8 a0, a1;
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

// One warp owns one output row; lanes read consecutive 16-byte chunks so each
// warp iteration streams a contiguous 512-byte span of the weight row.
// A 16-byte chunk never crosses a GROUP boundary (GROUP is a multiple of 16),
// so the per-lane partial for a chunk is scaled once by the group scale.
// For GROUP=0 the row scale is applied after the warp reduction.
template <int BATCH, int GROUP>
__global__ void w8a16_gemm_kernel(
    const int8_t* __restrict__ W, const __half* __restrict__ X,
    const float* __restrict__ wscales, void* __restrict__ Y, int N, int kpad,
    int wscale_stride, bool out_half) {
  static_assert(GROUP == 0 || (GROUP % 16 == 0 && GROUP <= 512), "bad GROUP");
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int row = blockIdx.x * warps_per_block + warp;
  if (row >= N) return;

  const int chunks = kpad >> 4;
  const int4* wrow =
      reinterpret_cast<const int4*>(W + (size_t)row * (size_t)kpad);
  float facc[BATCH];
#pragma unroll
  for (int b = 0; b < BATCH; ++b) facc[b] = 0.0f;

  for (int c = lane; c < chunks; c += 32) {
    Char16 w;
    w.raw = __ldg(wrow + c);
    float wv[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wv[j * 4] = (float)w.c[j].x;
      wv[j * 4 + 1] = (float)w.c[j].y;
      wv[j * 4 + 2] = (float)w.c[j].z;
      wv[j * 4 + 3] = (float)w.c[j].w;
    }
    float ws = 1.0f;
    if constexpr (GROUP != 0) {
      const int g = c / (GROUP / 16);
      const int wg = wscale_stride == 1 ? 0 : g;
      ws = __ldg(wscales + (size_t)row * (size_t)wscale_stride + wg);
    }
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      ActVec16 a;
      a.load(X + (size_t)b * (size_t)kpad, c);
      float part = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) part += wv[i] * a.v[i];
      facc[b] += ws * part;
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
    float ws = 1.0f;
    if constexpr (GROUP == 0) ws = __ldg(wscales + row);
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      const float value = facc[b] * ws;
      if (out_half) {
        reinterpret_cast<__half*>(Y)[(size_t)b * (size_t)N + row] =
            __float2half(value);
      } else {
        reinterpret_cast<float*>(Y)[(size_t)b * (size_t)N + row] = value;
      }
    }
  }
}

template <int BATCH>
static void launch_w8a16_batch(const int8_t* W, const __half* X,
                               const float* ws, void* Y, int N, int kpad,
                               int group, int wstride, bool out_half,
                               cudaStream_t stream) {
  constexpr int THREADS = 256;
  constexpr int WPB = THREADS / 32;
  const int blocks = (N + WPB - 1) / WPB;
  switch (group) {
    case 0:
      w8a16_gemm_kernel<BATCH, 0>
          <<<blocks, THREADS, 0, stream>>>(W, X, ws, Y, N, kpad, wstride, out_half);
      break;
    case 16:
      w8a16_gemm_kernel<BATCH, 16>
          <<<blocks, THREADS, 0, stream>>>(W, X, ws, Y, N, kpad, wstride, out_half);
      break;
    case 32:
      w8a16_gemm_kernel<BATCH, 32>
          <<<blocks, THREADS, 0, stream>>>(W, X, ws, Y, N, kpad, wstride, out_half);
      break;
    case 64:
      w8a16_gemm_kernel<BATCH, 64>
          <<<blocks, THREADS, 0, stream>>>(W, X, ws, Y, N, kpad, wstride, out_half);
      break;
    case 128:
      w8a16_gemm_kernel<BATCH, 128>
          <<<blocks, THREADS, 0, stream>>>(W, X, ws, Y, N, kpad, wstride, out_half);
      break;
    case 256:
      w8a16_gemm_kernel<BATCH, 256>
          <<<blocks, THREADS, 0, stream>>>(W, X, ws, Y, N, kpad, wstride, out_half);
      break;
    case 512:
      w8a16_gemm_kernel<BATCH, 512>
          <<<blocks, THREADS, 0, stream>>>(W, X, ws, Y, N, kpad, wstride, out_half);
      break;
    default:
      TORCH_CHECK(false, "w8a16_gemm: unsupported group ", group);
  }
}

void w8a16_gemm(torch::Tensor& out, torch::Tensor& x, torch::Tensor& weight,
                torch::Tensor& weight_scales, int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scales.is_cuda() &&
                  out.is_cuda(),
              "w8a16_gemm: all tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "w8a16_gemm: x must be fp16");
  TORCH_CHECK(weight.scalar_type() == at::kChar,
              "w8a16_gemm: weight must be int8");
  TORCH_CHECK(weight_scales.scalar_type() == at::kFloat,
              "w8a16_gemm: weight_scales must be fp32");
  TORCH_CHECK(out.scalar_type() == at::kFloat ||
                  out.scalar_type() == at::kHalf,
              "w8a16_gemm: out must be fp32 or fp16");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
              "w8a16_gemm: x, weight and out must be 2-D");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                  out.is_contiguous() && weight_scales.is_contiguous(),
              "w8a16_gemm: tensors must be contiguous");

  const int64_t N = weight.size(0);
  const int64_t kpad = weight.size(1);
  const int64_t B = x.size(0);
  TORCH_CHECK(x.size(1) == kpad && out.size(0) == B && out.size(1) == N,
              "w8a16_gemm: shape mismatch");
  TORCH_CHECK(kpad % 16 == 0, "w8a16_gemm: kpad must be a multiple of 16");
  TORCH_CHECK(B == 1 || B == 2 || B == 4 || B == 8,
              "w8a16_gemm: batch must be one of {1,2,4,8}");

  int64_t wscale_stride = weight_scales.size(1);
  if (group_size == 0) {
    TORCH_CHECK(weight_scales.numel() == N,
                "w8a16_gemm: row scales must be [N] or [N,1]");
    wscale_stride = 1;
  } else {
    TORCH_CHECK(group_size % 16 == 0 && group_size <= 512,
                "w8a16_gemm: group_size must be 0 or a multiple of 16 <= 512");
    TORCH_CHECK(kpad % group_size == 0,
                "w8a16_gemm: kpad must be a multiple of group_size");
    TORCH_CHECK(weight_scales.size(0) == N &&
                    wscale_stride == kpad / group_size,
                "w8a16_gemm: group scales must be [N, kpad/group_size]");
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int8_t* W = weight.data_ptr<int8_t>();
  const __half* X = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const float* ws = weight_scales.data_ptr<float>();
  void* Y = out.data_ptr();
  const bool out_half = out.scalar_type() == at::kHalf;

  switch (B) {
    case 1:
      launch_w8a16_batch<1>(W, X, ws, Y, N, kpad, group_size, wscale_stride,
                            out_half, stream);
      break;
    case 2:
      launch_w8a16_batch<2>(W, X, ws, Y, N, kpad, group_size, wscale_stride,
                            out_half, stream);
      break;
    case 4:
      launch_w8a16_batch<4>(W, X, ws, Y, N, kpad, group_size, wscale_stride,
                            out_half, stream);
      break;
    case 8:
      launch_w8a16_batch<8>(W, X, ws, Y, N, kpad, group_size, wscale_stride,
                            out_half, stream);
      break;
  }
}
