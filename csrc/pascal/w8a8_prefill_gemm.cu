// W8A8 grouped dp4a prefill GEMM for Pascal sm61.
//
// Activations are dynamically quantized per token per 64-channel group
// (symmetric int8, fp32 scales) and weights come from the pre-quantized
// w8a16_pascal checkpoint format: int8 [N, kpad] row-major plus fp32 scales
// [N, kpad/64]. The tiled kernel accumulates int32 with dp4a inside one
// 64-channel group, then flushes through the fp32 scale product before
// crossing the group boundary, so each output element costs one cvt+mul+fma
// per group on top of the integer core. Output is fp16 with an optional
// fp16 bias applied in the epilogue.
//
// Validated in the standalone pascal_attn harness (gemm/
// prefill_int8_grouped_bench.cu): exact against an integer reference and
// 14-16 effective int8 TOPS including quantizer and epilogue at M>=1024 on
// a Tesla P40, versus 5.9 effective fp16 TFLOP/s for the production cuBLAS
// linear aggregate.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace {

constexpr int kGroup = 64;

// One warp handles one token/group. Lane l reads elements 2*l and 2*l+1,
// so the warp covers the 64-channel group with two coalesced fp16 passes and
// writes two contiguous int8 values per lane. Padding channels (k >= K)
// quantize to zero with a zero scale.
__global__ void quantize_x_g64_kernel(
        const __half* __restrict__ x,
        int8_t* __restrict__ xq,
        float* __restrict__ xs,
        int M, int K, int kpad) {
    const int groups = kpad / kGroup;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= M * groups) return;

    const int m = warp / groups;
    const int g = warp - m * groups;
    const int k0 = g * kGroup;
    const int k = k0 + lane * 2;

    float v0 = 0.0f;
    float v1 = 0.0f;
    const __half* row = x + (size_t)m * K;
    if (k + 1 < K && (reinterpret_cast<uintptr_t>(row) & 3) == 0) {
        const __half2 h = *reinterpret_cast<const __half2*>(row + k);
        v0 = __low2float(h);
        v1 = __high2float(h);
    } else {
        if (k < K) v0 = __half2float(row[k]);
        if (k + 1 < K) v1 = __half2float(row[k + 1]);
    }

    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float scale = amax * (1.0f / 127.0f);
    int q0 = 0;
    int q1 = 0;
    if (scale != 0.0f) {
        q0 = (int)rintf(v0 / scale);
        q1 = (int)rintf(v1 / scale);
        q0 = min(127, max(-127, q0));
        q1 = min(127, max(-127, q1));
    }

    int8_t* out = xq + (size_t)m * kpad + k;
    out[0] = (int8_t)q0;
    out[1] = (int8_t)q1;
    if (lane == 0) xs[(size_t)m * groups + g] = scale;
}

// Paired tile kernel. BMxBN=128x128 and 256 threads give an 8x8 output
// microtile per thread. Integer microtile accumulators live only for one
// 64-channel group; the persistent accumulators are fp32. The shared-memory
// row has four ints of padding. That preserves 16-byte row alignment and keeps
// the global-to-shared copies vectorized. BK == kGroup, so one tile is exactly
// one scale group on both operands.
__global__ void w8a8_gemm_g64_kernel(
        const int8_t* __restrict__ A,
        const int8_t* __restrict__ W,
        const float* __restrict__ xscales,
        const float* __restrict__ wscales,
        const __half* __restrict__ bias,
        __half* __restrict__ Y,
        int M, int N, int K) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int TM = 8;
    constexpr int TN = 8;
    constexpr int THREADS = 256;
    constexpr int ROW_INTS = BK / 4 + 4;
    constexpr int ROW_VECS = ROW_INTS / 4;
    constexpr int VECS_PER_ROW = BK / 16;
    constexpr int A_VECS = BM * VECS_PER_ROW;
    constexpr int W_VECS = BN * VECS_PER_ROW;
    static_assert(ROW_INTS % 4 == 0, "vector-aligned shared rows");
    static_assert(A_VECS % THREADS == 0 && W_VECS % THREADS == 0, "even tile copies");

    __shared__ int4 As[2][BM * ROW_VECS];
    __shared__ int4 Ws[2][BN * ROW_VECS];

    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int groups = K / kGroup;
    const int tiles = K / BK;

    int iacc[TM][TN];
    float facc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            facc[i][j] = 0.0f;
            iacc[i][j] = 0;
        }
    }

    // A and W have the same row count and row stride in units of int4 for
    // this tile shape. Each thread copies two vectors per matrix per stage.
    const int a_vecs_per_thread = A_VECS / THREADS;
    const int w_vecs_per_thread = W_VECS / THREADS;
    int4 areg[2];
    int4 wreg[2];
    static_assert(a_vecs_per_thread == 2 && w_vecs_per_thread == 2, "staging shape");

    auto load_tile = [&](int tile, int stage) {
#pragma unroll
        for (int r = 0; r < a_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            const int grow = block_m + row;
            if (grow < M) {
                areg[r] = *reinterpret_cast<const int4*>(
                    A + (size_t)grow * K + tile * BK + vec * 16);
            } else {
                areg[r] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int r = 0; r < w_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            const int grow = block_n + row;
            if (grow < N) {
                wreg[r] = *reinterpret_cast<const int4*>(
                    W + (size_t)grow * K + tile * BK + vec * 16);
            } else {
                wreg[r] = make_int4(0, 0, 0, 0);
            }
        }
    };

    auto store_tile = [&](int stage) {
#pragma unroll
        for (int r = 0; r < a_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            As[stage][row * ROW_VECS + vec] = areg[r];
        }
#pragma unroll
        for (int r = 0; r < w_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            Ws[stage][row * ROW_VECS + vec] = wreg[r];
        }
    };

    load_tile(0, 0);
    store_tile(0);
    __syncthreads();

    for (int tile = 0; tile < tiles; ++tile) {
        const int stage = tile & 1;
        if (tile + 1 < tiles) load_tile(tile + 1, stage ^ 1);

#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) iacc[i][j] = 0;
        }

        const int* Asi = reinterpret_cast<const int*>(As[stage]);
        const int* Wsi = reinterpret_cast<const int*>(Ws[stage]);
#pragma unroll
        for (int kk = 0; kk < BK / 4; ++kk) {
            int av[TM];
            int bv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int row = ty + i * 16;
                av[i] = Asi[row * ROW_INTS + kk];
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = tx + j * 16;
                bv[j] = Wsi[col * ROW_INTS + kk];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    iacc[i][j] = __dp4a(av[i], bv[j], iacc[i][j]);
                }
            }
        }

        const int g = tile;
        float xscale[TM];
        float wscale[TN];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = block_m + ty + i * 16;
            xscale[i] = row < M ? xscales[(size_t)row * groups + g] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = block_n + tx + j * 16;
            wscale[j] = col < N ? wscales[(size_t)col * groups + g] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                facc[i][j] = fmaf((float)iacc[i][j], xscale[i] * wscale[j], facc[i][j]);
            }
        }

        if (tile + 1 < tiles) store_tile(stage ^ 1);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = block_m + ty + i * 16;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = block_n + tx + j * 16;
            if (col < N) {
                float v = facc[i][j];
                if (bias != nullptr) {
                    v += __half2float(bias[col]);
                }
                Y[(size_t)row * N + col] = __float2half(v);
            }
        }
    }
}

}  // namespace

// out[M,N] fp16 = quantize(x[M,K] fp16) @ (int8 weight [N,kpad] with fp32
// scales [N,kpad/64])^T + optional fp16 bias [N]. K may be smaller than kpad;
// the quantizer zero-fills the padding channels.
void w8a8_prefill_gemm(torch::Tensor& out, torch::Tensor& x,
                       torch::Tensor& weight, torch::Tensor& weight_scales,
                       const std::optional<torch::Tensor>& bias) {
    TORCH_CHECK(x.scalar_type() == at::kHalf,
                "w8a8_prefill_gemm: x must be fp16");
    TORCH_CHECK(weight.scalar_type() == at::kChar,
                "w8a8_prefill_gemm: weight must be int8");
    TORCH_CHECK(weight_scales.scalar_type() == at::kFloat,
                "w8a8_prefill_gemm: weight_scales must be fp32");
    TORCH_CHECK(out.scalar_type() == at::kHalf,
                "w8a8_prefill_gemm: out must be fp16");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
                "w8a8_prefill_gemm: x, weight and out must be 2-D");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                    out.is_contiguous() && weight_scales.is_contiguous(),
                "w8a8_prefill_gemm: tensors must be contiguous");

    const int64_t N = weight.size(0);
    const int64_t kpad = weight.size(1);
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K <= kpad, "w8a8_prefill_gemm: K must not exceed kpad");
    TORCH_CHECK(out.size(0) == M && out.size(1) == N,
                "w8a8_prefill_gemm: out shape mismatch");
    TORCH_CHECK(kpad % (kGroup * 8) == 0,
                "w8a8_prefill_gemm: kpad must be a multiple of 512");
    TORCH_CHECK(weight_scales.size(0) == N &&
                    weight_scales.size(1) == kpad / kGroup,
                "w8a8_prefill_gemm: weight_scales must be [N, kpad/64]");
    if (bias.has_value()) {
        TORCH_CHECK(bias->scalar_type() == at::kHalf &&
                        bias->is_contiguous() && bias->numel() == N,
                    "w8a8_prefill_gemm: bias must be contiguous fp16 [N]");
    }
    if (M == 0 || N == 0) return;

    const int64_t groups = kpad / kGroup;
    auto opts_i8 = x.options().dtype(at::kChar);
    auto opts_f32 = x.options().dtype(at::kFloat);
    torch::Tensor xq = torch::empty({M, kpad}, opts_i8);
    torch::Tensor xs = torch::empty({M, groups}, opts_f32);

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int qwarps = static_cast<int>(M * groups);
    const int qthreads = 256;
    const int qblocks = (qwarps * 32 + qthreads - 1) / qthreads;
    quantize_x_g64_kernel<<<qblocks, qthreads, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(),
        static_cast<int>(M), static_cast<int>(K), static_cast<int>(kpad));

    dim3 grid((N + 127) / 128, (M + 127) / 128);
    w8a8_gemm_g64_kernel<<<grid, 256, 0, stream>>>(
        xq.data_ptr<int8_t>(), weight.data_ptr<int8_t>(),
        xs.data_ptr<float>(), weight_scales.data_ptr<float>(),
        bias.has_value()
            ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
            : nullptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(kpad));
}
