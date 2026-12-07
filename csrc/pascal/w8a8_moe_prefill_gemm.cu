// Routed W8A8 grouped dp4a MoE prefill GEMM for Pascal sm61.
//
// Token blocks come from moe_align_block_size with block size BM=16:
// sorted_token_ids holds flat route ids (token*topk + k) padded per expert
// with the numel sentinel, expert_ids holds one expert per BM block (or -1).
// Activations are dynamically quantized per row per 64-channel group
// (symmetric int8, fp32 scales) once per input row, so all routes of a token
// share its quantized row. Weights are the canonical WNA16 uint8(q+128)
// expert layout [E,N,K]; the +128 bias is removed by a high-bit XOR while
// staging into shared memory, and each block's dp4a accumulators flush
// through the fp32 scale product at every 64-channel group boundary.
// Output rows are written at their flat route index so the pipeline keeps
// the same route-major layout as the Triton WNA16 path.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace {

constexpr int kGroup = 64;
constexpr int kBlockM = 16;

// One warp handles one token/group. Identical math to the dense
// w8a8_prefill_gemm quantizer: lane l covers elements 2*l and 2*l+1,
// warp-reduce amax, scale = amax/127, clamp to +/-127.
__global__ void quantize_x_g64_kernel(
        const __half* __restrict__ x,
        int8_t* __restrict__ xq,
        float* __restrict__ xs,
        int M, int K) {
    const int groups = K / kGroup;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= M * groups) return;

    const int m = warp / groups;
    const int g = warp - m * groups;
    const int k = g * kGroup + lane * 2;

    const __half* row = x + (size_t)m * K;
    const __half2 h = *reinterpret_cast<const __half2*>(row + k);
    const float v0 = __low2float(h);
    const float v1 = __high2float(h);

    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float scale = amax * (1.0f / 127.0f);
    int q0 = 0;
    int q1 = 0;
    if (scale != 0.0f) {
        q0 = min(127, max(-127, (int)rintf(v0 / scale)));
        q1 = min(127, max(-127, (int)rintf(v1 / scale)));
    }

    int8_t* out = xq + (size_t)m * K + k;
    out[0] = (int8_t)q0;
    out[1] = (int8_t)q1;
    if (lane == 0) xs[(size_t)m * groups + g] = scale;
}

// Grouped MoE tile kernel. BM=16 rows from the align buffer, BN=128 weight
// rows, BK=64 matching the scale group. 128 threads, 2x8 output microtile
// per thread, double-buffered shared memory. A rows are gathered through
// sorted_token_ids; W rows are contiguous within the block's expert.
__global__ void w8a8_moe_gemm_g64_kernel(
        const int8_t* __restrict__ A,
        const uint8_t* __restrict__ W,
        const float* __restrict__ xscales,
        const float* __restrict__ wscales,
        const int* __restrict__ sorted_ids,
        const int* __restrict__ expert_ids,
        const int* __restrict__ num_post_ptr,
        const float* __restrict__ route_weights,
        __half* __restrict__ Y,
        int N, int K, int input_div, int numel, int sorted_len) {
    constexpr int BM = kBlockM;
    constexpr int BN = 128;
    constexpr int BK = kGroup;
    constexpr int TM = 2;
    constexpr int TN = 8;
    constexpr int THREADS = 128;
    constexpr int ROW_INTS = BK / 4 + 4;
    constexpr int ROW_VECS = ROW_INTS / 4;
    constexpr int VECS_PER_ROW = BK / 16;
    constexpr int A_VECS = BM * VECS_PER_ROW;
    constexpr int W_VECS = BN * VECS_PER_ROW;
    static_assert(ROW_INTS % 4 == 0, "vector-aligned shared rows");

    // Shared tiles are padded per row (ROW_VECS) for alignment, so their
    // capacity is rows*ROW_VECS, not the load-loop count A_VECS/W_VECS.
    __shared__ int4 As[2][BM * ROW_VECS];
    __shared__ int4 Ws[2][BN * ROW_VECS];
    __shared__ int s_route[BM];
    __shared__ int s_xrow[BM];

    const int m_block = blockIdx.y;
    const int expert = __ldg(expert_ids + m_block);
    if (expert < 0) return;

    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int block_n = blockIdx.x * BN;
    const int groups = K / kGroup;
    const int tiles = K / BK;

    const int num_post = __ldg(num_post_ptr);
    if (tid < BM) {
        const int pos = m_block * BM + tid;
        int route = numel;
        if (pos < num_post && pos < sorted_len) {
            route = __ldg(sorted_ids + pos);
        }
        s_route[tid] = route;
        s_xrow[tid] = route < numel ? route / input_div : -1;
    }
    __syncthreads();

    const uint8_t* We = W + (size_t)expert * N * K;
    const float* Wse = wscales + (size_t)expert * N * groups;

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

    constexpr int w_vecs_per_thread = W_VECS / THREADS;
    static_assert(W_VECS % THREADS == 0, "even weight tile copies");
    int4 wreg[w_vecs_per_thread];

    auto load_tile = [&](int tile, int stage) {
        for (int idx = tid; idx < A_VECS; idx += THREADS) {
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            const int xrow = s_xrow[row];
            int4 v = make_int4(0, 0, 0, 0);
            if (xrow >= 0) {
                v = *reinterpret_cast<const int4*>(
                    A + (size_t)xrow * K + tile * BK + vec * 16);
            }
            As[stage][row * ROW_VECS + vec] = v;
        }
#pragma unroll
        for (int r = 0; r < w_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            const int grow = block_n + row;
            int4 v = make_int4(0, 0, 0, 0);
            if (grow < N) {
                v = *reinterpret_cast<const int4*>(
                    We + (size_t)grow * K + tile * BK + vec * 16);
                // uint8(q+128) -> int8: flip the high bit of every byte.
                v.x ^= 0x80808080u;
                v.y ^= 0x80808080u;
                v.z ^= 0x80808080u;
                v.w ^= 0x80808080u;
            }
            wreg[r] = v;
        }
    };

    auto store_w_tile = [&](int stage) {
#pragma unroll
        for (int r = 0; r < w_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            Ws[stage][row * ROW_VECS + vec] = wreg[r];
        }
    };

    load_tile(0, 0);
    store_w_tile(0);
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
                const int row = ty + i * 8;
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
            const int xrow = s_xrow[ty + i * 8];
            xscale[i] = xrow >= 0 ? xscales[(size_t)xrow * groups + g] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = block_n + tx + j * 16;
            wscale[j] = col < N ? Wse[(size_t)col * groups + g] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                facc[i][j] = fmaf((float)iacc[i][j], xscale[i] * wscale[j],
                                  facc[i][j]);
            }
        }

        if (tile + 1 < tiles) store_w_tile(stage ^ 1);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = ty + i * 8;
        const int route = s_route[r];
        if (route >= numel) continue;
        const float rw =
            route_weights != nullptr ? __ldg(route_weights + route) : 1.0f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = block_n + tx + j * 16;
            if (col < N) {
                Y[(size_t)route * N + col] = __float2half(facc[i][j] * rw);
            }
        }
    }
}

}  // namespace

// out[num_routes,N] fp16, addressed by flat route id. x[Xrows,K] fp16 is
// quantized per row per 64-group; weight[E,N,K] is uint8(q+128) with fp32
// scales [E,N,K/64]. sorted_token_ids/expert_ids/num_tokens_post_padded are
// moe_align_block_size output at block size 16; num_routes equals the align
// sentinel (num tokens times topk for the first GEMM). input_row_div maps a
// route id to an x row (topk for gate/up, 1 for down). topk_weights is an
// optional flat fp32 per-route multiplier applied in the epilogue.
void w8a8_moe_prefill_gemm(torch::Tensor& out, torch::Tensor& x,
                           torch::Tensor& weight,
                           torch::Tensor& weight_scales,
                           torch::Tensor& sorted_token_ids,
                           torch::Tensor& expert_ids,
                           torch::Tensor& num_tokens_post_padded,
                           const std::optional<torch::Tensor>& topk_weights,
                           int64_t input_row_div) {
    TORCH_CHECK(x.scalar_type() == at::kHalf,
                "w8a8_moe_prefill_gemm: x must be fp16");
    TORCH_CHECK(out.scalar_type() == at::kHalf,
                "w8a8_moe_prefill_gemm: out must be fp16");
    TORCH_CHECK(weight.scalar_type() == at::kByte,
                "w8a8_moe_prefill_gemm: weight must be uint8(q+128)");
    TORCH_CHECK(weight_scales.scalar_type() == at::kFloat,
                "w8a8_moe_prefill_gemm: weight_scales must be fp32");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 3 &&
                    weight_scales.dim() == 3 && out.dim() == 2,
                "w8a8_moe_prefill_gemm: bad tensor ranks");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                    weight_scales.is_contiguous() && out.is_contiguous() &&
                    sorted_token_ids.is_contiguous() &&
                    expert_ids.is_contiguous() &&
                    num_tokens_post_padded.is_contiguous(),
                "w8a8_moe_prefill_gemm: tensors must be contiguous");
    TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt &&
                    expert_ids.scalar_type() == at::kInt &&
                    num_tokens_post_padded.scalar_type() == at::kInt,
                "w8a8_moe_prefill_gemm: routing metadata must be int32");

    const int64_t E = weight.size(0);
    const int64_t N = weight.size(1);
    const int64_t K = weight.size(2);
    const int64_t numel = out.size(0);
    TORCH_CHECK(x.size(1) == K && out.size(1) == N,
                "w8a8_moe_prefill_gemm: GEMM shape mismatch");
    TORCH_CHECK(K % kGroup == 0,
                "w8a8_moe_prefill_gemm: K must be a multiple of 64");
    TORCH_CHECK(weight_scales.size(0) == E && weight_scales.size(1) == N &&
                    weight_scales.size(2) == K / kGroup,
                "w8a8_moe_prefill_gemm: weight_scales must be [E,N,K/64]");
    TORCH_CHECK(input_row_div > 0, "w8a8_moe_prefill_gemm: bad input divisor");
    TORCH_CHECK(
        expert_ids.numel() ==
            (sorted_token_ids.numel() + kBlockM - 1) / kBlockM,
        "w8a8_moe_prefill_gemm: routing length mismatch");
    TORCH_CHECK(num_tokens_post_padded.numel() >= 1,
                "w8a8_moe_prefill_gemm: missing routing length");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
                "w8a8_moe_prefill_gemm: 16-byte alignment required");
    if (numel == 0 || N == 0 || x.size(0) == 0) return;

    const float* rw = nullptr;
    if (topk_weights.has_value()) {
        TORCH_CHECK(topk_weights->is_cuda() &&
                        topk_weights->scalar_type() == at::kFloat &&
                        topk_weights->is_contiguous() &&
                        topk_weights->numel() >= numel,
                    "w8a8_moe_prefill_gemm: topk_weights must be fp32 [numel]");
        rw = topk_weights->data_ptr<float>();
    }

    const int64_t groups = K / kGroup;
    const int64_t Xrows = x.size(0);
    torch::Tensor xq = torch::empty({Xrows, K}, x.options().dtype(at::kChar));
    torch::Tensor xs = torch::empty({Xrows, groups},
                                    x.options().dtype(at::kFloat));

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int qwarps = static_cast<int>(Xrows * groups);
    const int qthreads = 256;
    const int qblocks = (qwarps * 32 + qthreads - 1) / qthreads;
    quantize_x_g64_kernel<<<qblocks, qthreads, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(),
        static_cast<int>(Xrows), static_cast<int>(K));

    const int m_blocks = (sorted_token_ids.numel() + kBlockM - 1) / kBlockM;
    dim3 grid((N + 127) / 128, m_blocks);
    w8a8_moe_gemm_g64_kernel<<<grid, 128, 0, stream>>>(
        xq.data_ptr<int8_t>(), weight.data_ptr<uint8_t>(),
        xs.data_ptr<float>(), weight_scales.data_ptr<float>(),
        sorted_token_ids.data_ptr<int>(), expert_ids.data_ptr<int>(),
        num_tokens_post_padded.data_ptr<int>(), rw,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(input_row_div), static_cast<int>(numel),
        static_cast<int>(sorted_token_ids.numel()));
}
