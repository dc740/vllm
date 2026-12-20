// Decode-grouped MXFP4 MoE GEMV for Pascal sm61.
//
// Packed MXFP4 expert weights are uint8 [E, N, K/2] (even element in the low
// nibble) with one E8M0 scale byte per 32 elements, i.e. one scale per
// 16-byte packed chunk. A tl.dot GEMM tile pads the single decode token to 16
// fp32 rows and pays 16x wasted FMA work; this kernel instead streams the
// weight rows at the P40 bandwidth roofline. Each warp owns 4 output rows with
// 8 lanes per row: every lane loads 16-byte weight chunks, decodes them
// through a 256-entry shared-memory byte LUT (one lookup yields both fp32
// elements of the byte), and accumulates fp32 products. The per-chunk E8M0
// scale is a power of two, so applying it once to the 32-element chunk partial
// is exact.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace {

union H8 {
  int4 raw;
  __half2 h2[4];
};

// E2M1 code -> top 16 bits of the fp32 value. Every E2M1 value has a zero low
// half, and for magnitude codes 2..7 the fp32 bits are linear in the code:
// (126 << 23) + (code << 22). Codes 0/1 are the zero and the 0.5 subnormal.
__device__ inline unsigned e2m1_f32_high(unsigned code) {
  const unsigned mag = code & 7u;
  const unsigned bits = mag == 0u   ? 0u
                        : mag == 1u ? 0x3F000000u
                                    : (126u << 23) + (mag << 22);
  return (bits | ((code & 8u) << 28)) >> 16;
}

__global__ void mxfp4_moe_gemv_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const __half* __restrict__ X, const int* __restrict__ sorted_ids,
    const int* __restrict__ expert_ids, const int* __restrict__ num_post_ptr,
    const float* __restrict__ route_weights, __half* __restrict__ out, int N,
    int K, int input_div, int mul_route_weight) {
  constexpr int ROWS_PER_WARP = 4;  // 8 lanes per row
  __shared__ unsigned lut[256];

  const int pos = blockIdx.x;
  if (pos >= __ldg(num_post_ptr)) return;
  const int expert = __ldg(expert_ids + pos);
  const int route = __ldg(sorted_ids + pos);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int r = lane >> 3;
  const int cl = lane & 7;
  const int row = (blockIdx.y * (blockDim.x >> 5) + warp) * ROWS_PER_WARP + r;
  const bool row_ok = row < N;

  if (expert < 0) {
    if (cl == 0 && row_ok) {
      out[(size_t)route * N + row] = __float2half_rn(0.0f);
    }
    return;
  }

  lut[threadIdx.x] =
      (e2m1_f32_high(threadIdx.x >> 4) << 16) | e2m1_f32_high(threadIdx.x & 15);
  __syncthreads();

  const int chunks = K >> 5;  // 32 elements per 16-byte packed chunk
  const int xrow = route / input_div;
  const __half* xptr = X + (size_t)xrow * K;
  const uint8_t* wrow = W + ((size_t)expert * N + row) * (size_t)(K >> 1);
  const uint8_t* srow = S + ((size_t)expert * N + row) * (size_t)chunks;
  float acc = 0.0f;
  if (row_ok) {
    for (int c = cl; c < chunks; c += 8) {
      const int4 wraw = __ldg(reinterpret_cast<const int4*>(wrow) + c);
      const unsigned words[4] = {(unsigned)wraw.x, (unsigned)wraw.y,
                                 (unsigned)wraw.z, (unsigned)wraw.w};
      const int4* ap = reinterpret_cast<const int4*>(xptr) + c * 4;
      H8 a[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) a[k].raw = __ldg(ap + k);
      float part = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const unsigned byte = (words[j >> 2] >> ((j & 3) * 8)) & 0xFFu;
        const unsigned v = lut[byte];
        const float2 f = __half22float2(a[j >> 2].h2[j & 3]);
        part = fmaf(__uint_as_float(v << 16), f.x, part);
        part = fmaf(__uint_as_float(v & 0xFFFF0000u), f.y, part);
      }
      const unsigned sb = __ldg(srow + c);
      const float scale = __uint_as_float(sb ? (sb << 23) : 0x00400000u);
      acc = fmaf(scale, part, acc);
    }
  }

#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off, 8);
  }
  if (cl == 0 && row_ok) {
    const float rw = mul_route_weight ? __ldg(route_weights + route) : 1.0f;
    out[(size_t)route * N + row] = __float2half_rn(acc * rw);
  }
}

}  // namespace

void mxfp4_moe_gemv(torch::Tensor& out, torch::Tensor& x, torch::Tensor& weight,
                    torch::Tensor& weight_scales,
                    torch::Tensor& sorted_token_ids, torch::Tensor& expert_ids,
                    torch::Tensor& num_tokens_post_padded,
                    const std::optional<torch::Tensor>& topk_weights,
                    int64_t input_row_div) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scales.is_cuda() &&
                  out.is_cuda(),
              "mxfp4_moe_gemv: x, weight, scales and out must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "mxfp4_moe_gemv: x must be fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf,
              "mxfp4_moe_gemv: out must be fp16");
  TORCH_CHECK(weight.scalar_type() == at::kByte &&
                  weight_scales.scalar_type() == at::kByte,
              "mxfp4_moe_gemv: packed weights and E8M0 scales must be uint8");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_tokens_post_padded.scalar_type() == at::kInt,
              "mxfp4_moe_gemv: routing metadata must be int32");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 3 && weight_scales.dim() == 3 &&
                  out.dim() == 2,
              "mxfp4_moe_gemv: bad tensor ranks");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                  weight_scales.is_contiguous() && out.is_contiguous() &&
                  sorted_token_ids.is_contiguous() &&
                  expert_ids.is_contiguous() &&
                  num_tokens_post_padded.is_contiguous(),
              "mxfp4_moe_gemv: tensors must be contiguous");

  const int64_t N = weight.size(1);
  const int64_t K = weight.size(2) * 2;
  TORCH_CHECK(K % 32 == 0, "mxfp4_moe_gemv: K must be a multiple of 32");
  TORCH_CHECK(weight_scales.size(0) == weight.size(0) &&
                  weight_scales.size(1) == N && weight_scales.size(2) == K / 32,
              "mxfp4_moe_gemv: scale layout must be (E, N, K/32)");
  TORCH_CHECK(x.size(1) == K && out.size(1) == N,
              "mxfp4_moe_gemv: GEMM shape mismatch");
  TORCH_CHECK(input_row_div > 0, "mxfp4_moe_gemv: bad input row divisor");
  TORCH_CHECK(sorted_token_ids.numel() == expert_ids.numel(),
              "mxfp4_moe_gemv: routing length mismatch");
  TORCH_CHECK(num_tokens_post_padded.numel() >= 1,
              "mxfp4_moe_gemv: missing routing length");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16) == 0 &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
              "mxfp4_moe_gemv: 16-byte alignment required");

  const float* rw = nullptr;
  if (topk_weights.has_value()) {
    TORCH_CHECK(topk_weights->is_cuda() &&
                    topk_weights->scalar_type() == at::kFloat &&
                    topk_weights->is_contiguous(),
                "mxfp4_moe_gemv: topk_weights must be contiguous fp32 CUDA");
    rw = topk_weights->data_ptr<float>();
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int routes = sorted_token_ids.numel();
  constexpr int ROWS_PER_BLOCK = 8 * 4;  // 8 warps x 4 rows
  const dim3 grid(routes, (N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
  mxfp4_moe_gemv_kernel<<<grid, 256, 0, stream>>>(
      weight.data_ptr<uint8_t>(), weight_scales.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      sorted_token_ids.data_ptr<int>(), expert_ids.data_ptr<int>(),
      num_tokens_post_padded.data_ptr<int>(), rw,
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), N, K, input_row_div,
      rw != nullptr);
}
