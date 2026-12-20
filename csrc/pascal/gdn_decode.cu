// Pascal Gated DeltaNet/Gated DeltaProduct decode recurrence for pre-sm70
// NVIDIA GPUs.
//
// The device arithmetic, lane mapping and memory access pattern are copied
// verbatim from the validated standalone harness kernel (gdn_kernel.cu,
// opt_r4 variant). The structural additions required by serving integration
// are: the sequence dimension folded into the grid, device-side reading of
// the per-sequence state slot indices (mandatory under CUDA graph replay,
// where only device buffer contents change), dtype-templated input loads,
// activation-dtype output stores, and zero-filled output rows for padded
// batch entries (state slot id <= 0, matching the Triton packed decode
// kernel this replaces). The recurrence math itself is unchanged:
//
//   qhat = q / (sqrt(sum(q^2) + 1e-6) * sqrt(K))
//   khat = k / sqrt(sum(k^2) + 1e-6)
//   x     = a[hv] + dt_bias[hv]
//   g     = -exp(A_log[hv]) * softplus(x)
//   alpha = exp(g)
//   beta  = sigmoid(b[hv])
//   S1[v,k]  = alpha * S[v,k]
//   kv[v]    = sum_k S1[v,k] * khat[k]
//   S2[v,k]  = S1[v,k] + beta * (value[v] - kv[v]) * khat[k]
//   out[v]   = sum_k S2[v,k] * qhat[k]
//
// State layout is [slot][value_head][v_dim][k_dim] contiguous, identical to
// the layout the Triton FLA prefill/decode kernels already use, so no state
// conversion is needed at the prefill->decode boundary. Key head for value
// head hv is hv / (value_heads / key_heads) (consecutive grouping).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {

constexpr int GDN_DIM = 128;
constexpr int GDP_K_DIM = 128;
constexpr int GDP_V_DIM = 64;
constexpr int GDP_HOUSEHOLDER = 3;
constexpr int OPT_BLOCK_THREADS = 64;

struct alignas(8) half4 {
  __half x;
  __half y;
  __half z;
  __half w;
};
static_assert(sizeof(half4) == 8, "half4 must stay one 64-bit lane load");

struct alignas(8) bf164 {
  __nv_bfloat16 x;
  __nv_bfloat16 y;
  __nv_bfloat16 z;
  __nv_bfloat16 w;
};
static_assert(sizeof(bf164) == 8, "bf164 must stay one 64-bit lane load");

__device__ __forceinline__ float4 load_input4(const __half* p) {
  const half4 h = *reinterpret_cast<const half4*>(p);
  return make_float4(__half2float(h.x), __half2float(h.y), __half2float(h.z),
                     __half2float(h.w));
}

__device__ __forceinline__ float4 load_input4(const __nv_bfloat16* p) {
  const bf164 h = *reinterpret_cast<const bf164*>(p);
  return make_float4(__bfloat162float(h.x), __bfloat162float(h.y),
                     __bfloat162float(h.z), __bfloat162float(h.w));
}

__device__ __forceinline__ float load_input1(const __half* p) {
  return __half2float(*p);
}

__device__ __forceinline__ float load_input1(const __nv_bfloat16* p) {
  return __bfloat162float(*p);
}

__device__ __forceinline__ void store_output(__half* p, float x) {
  *p = __float2half(x);
}

__device__ __forceinline__ void store_output(__nv_bfloat16* p, float x) {
  *p = __float2bfloat16(x);
}

template <typename T>
struct state_access;

template <>
struct state_access<float> {
  static __device__ __forceinline__ float4 load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
  }
  static __device__ __forceinline__ void store4(float* p, float4 x) {
    *reinterpret_cast<float4*>(p) = x;
  }
};

template <>
struct state_access<__half> {
  static __device__ __forceinline__ float4 load4(const __half* p) {
    const half4 h = *reinterpret_cast<const half4*>(p);
    return make_float4(__half2float(h.x), __half2float(h.y), __half2float(h.z),
                       __half2float(h.w));
  }
  static __device__ __forceinline__ void store4(__half* p, float4 x) {
    half4 h;
    h.x = __float2half(x.x);
    h.y = __float2half(x.y);
    h.z = __float2half(x.z);
    h.w = __float2half(x.w);
    *reinterpret_cast<half4*>(p) = h;
  }
};

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float4 scale4(float4 a, float s) {
  a.x *= s;
  a.y *= s;
  a.z *= s;
  a.w *= s;
  return a;
}

__device__ __forceinline__ float4 add_scaled4(float4 a, float4 b, float s) {
  a.x += b.x * s;
  a.y += b.y * s;
  a.z += b.z * s;
  a.w += b.w * s;
  return a;
}

template <int WIDTH>
__device__ __forceinline__ float reduce_sum(float x) {
#pragma unroll
  for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  }
  return x;
}

__device__ __forceinline__ float qwen_softplus(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ void qwen_gates(float a_raw, float b_raw,
                                           float A_log, float dt_bias,
                                           float& alpha, float& beta) {
  const float x = a_raw + dt_bias;
  const float g = -expf(A_log) * qwen_softplus(x);
  alpha = expf(g);
  beta = 1.0f / (1.0f + expf(-b_raw));
}

// ROWS_PER_WARP=4 exactly as the validated opt_r4 variant. Each warp owns a
// four-row tile of one value head of one sequence; eight lanes cooperate on
// each row. wid enumerates (sequence, head, row_tile) with the row tile
// fastest so adjacent warps stream adjacent state of the same sequence.
template <typename InT, typename StateT, typename OutT>
__global__ void pascal_gdn_decode_kernel(
    const InT* __restrict__ mixed_qkv, const InT* __restrict__ a,
    const InT* __restrict__ b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, StateT* __restrict__ state,
    OutT* __restrict__ out, const int* __restrict__ ssm_state_indices,
    int64_t stride_qkv_tok, int64_t stride_a_tok, int64_t stride_b_tok,
    int64_t stride_state_slot, int batch, int key_heads, int value_heads) {
  constexpr int K = GDN_DIM;
  constexpr int V = GDN_DIM;
  constexpr int ROWS_PER_WARP = 4;
  constexpr int LANES_PER_ROW = 32 / ROWS_PER_WARP;
  static_assert(K == V, "this kernel is for square Qwen GDN heads");
  static_assert(K % (4 * LANES_PER_ROW) == 0, "bad vector lane map");

  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int warps_per_head = V / ROWS_PER_WARP;
  const int warps_per_seq = value_heads * warps_per_head;
  const int total_warps = batch * warps_per_seq;
  const int wid = blockIdx.x * warps_per_block + warp_in_block;
  if (wid >= total_warps) {
    return;
  }

  const int i_n = wid / warps_per_seq;
  const int rem = wid - i_n * warps_per_seq;
  const int hv = rem / warps_per_head;
  const int row_tile = rem - hv * warps_per_head;
  const int row_in_warp = lane / LANES_PER_ROW;
  const int lane_in_row = lane - row_in_warp * LANES_PER_ROW;
  const int row = row_tile * ROWS_PER_WARP + row_in_warp;
  const int kh = hv / (value_heads / key_heads);

  const int state_idx = ssm_state_indices[i_n];
  if (state_idx <= 0) {
    // CUDA-graph padding rows: zero output, no state access. Matches the
    // packed Triton decode kernel being replaced.
    if (lane_in_row == 0) {
      store_output(out + (int64_t)i_n * value_heads * V + (int64_t)hv * V + row,
                   0.0f);
    }
    return;
  }

  const InT* qkv_row = mixed_qkv + (int64_t)i_n * stride_qkv_tok;
  const InT* q = qkv_row + kh * K;
  const InT* kptr = qkv_row + (int64_t)key_heads * K + kh * K;
  const InT* vptr = qkv_row + (int64_t)2 * key_heads * K + hv * V;

  float4 kreg[ROWS_PER_WARP];
  float qss = 0.0f;
  float kss = 0.0f;
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int pos = r * 4 * LANES_PER_ROW + lane_in_row * 4;
    const float4 qtmp = load_input4(q + pos);
    kreg[r] = load_input4(kptr + pos);
    qss += dot4(qtmp, qtmp);
    kss += dot4(kreg[r], kreg[r]);
  }
  qss = reduce_sum<LANES_PER_ROW>(qss);
  kss = reduce_sum<LANES_PER_ROW>(kss);
  const float qscale = (1.0f / sqrtf(qss + 1.0e-6f)) * (1.0f / sqrtf((float)K));
  const float kscale = 1.0f / sqrtf(kss + 1.0e-6f);
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    kreg[r] = scale4(kreg[r], kscale);
  }

  float alpha;
  float beta;
  qwen_gates(load_input1(a + (int64_t)i_n * stride_a_tok + hv),
             load_input1(b + (int64_t)i_n * stride_b_tok + hv), A_log[hv],
             dt_bias[hv], alpha, beta);

  StateT* state_row = state + (int64_t)state_idx * stride_state_slot +
                      ((int64_t)hv * V + row) * K;
  float4 sreg[ROWS_PER_WARP];
  float kv_part = 0.0f;
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int pos = r * 4 * LANES_PER_ROW + lane_in_row * 4;
    float4 s = state_access<StateT>::load4(state_row + pos);
    s = scale4(s, alpha);
    sreg[r] = s;
    kv_part += dot4(s, kreg[r]);
  }
  const float kv = reduce_sum<LANES_PER_ROW>(kv_part);

  const float value = load_input1(vptr + row);
  const float delta = (value - kv) * beta;

  float out_part = 0.0f;
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int pos = r * 4 * LANES_PER_ROW + lane_in_row * 4;
    sreg[r] = add_scaled4(sreg[r], kreg[r], delta);
    state_access<StateT>::store4(state_row + pos, sreg[r]);
    float4 qv = load_input4(q + pos);
    qv = scale4(qv, qscale);
    out_part += dot4(sreg[r], qv);
  }
  const float output = reduce_sum<LANES_PER_ROW>(out_part);
  if (lane_in_row == 0) {
    store_output(out + (int64_t)i_n * value_heads * V + (int64_t)hv * V + row,
                 output);
  }
}

// Gated DeltaProduct decode: ML5's 128x64 state and three Householder updates.
// The same four-row/eight-lane tiling as the square GDN kernel keeps each
// state row in registers through all updates, so global state is still read
// once and written once per token.
template <typename InT, typename OutT>
__global__ void pascal_gdp_decode_kernel(
    const InT* __restrict__ mixed_qkv, const InT* __restrict__ decay_logits,
    const InT* __restrict__ beta_logits, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ state,
    OutT* __restrict__ out, const int* __restrict__ ssm_state_indices,
    int64_t stride_qkv_tok, int64_t stride_decay_tok, int64_t stride_decay_head,
    int64_t stride_beta_tok, int64_t stride_beta_head,
    int64_t stride_beta_update, int64_t stride_state_slot,
    int64_t stride_indices_seq, int batch, int heads, bool clamp_decay,
    float decay_lower_bound) {
  constexpr int K = GDP_K_DIM;
  constexpr int V = GDP_V_DIM;
  constexpr int U = GDP_HOUSEHOLDER;
  constexpr int ROWS_PER_WARP = 4;
  constexpr int LANES_PER_ROW = 32 / ROWS_PER_WARP;
  constexpr int K_CHUNKS = K / (4 * LANES_PER_ROW);
  static_assert(K == 128 && V == 64 && U == 3,
                "this kernel is for ML5 GDP heads");
  static_assert(K % (4 * LANES_PER_ROW) == 0, "bad vector lane map");

  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int warps_per_head = V / ROWS_PER_WARP;
  const int warps_per_seq = heads * warps_per_head;
  const int total_warps = batch * warps_per_seq;
  const int wid = blockIdx.x * warps_per_block + warp_in_block;
  if (wid >= total_warps) {
    return;
  }

  const int i_n = wid / warps_per_seq;
  const int rem = wid - i_n * warps_per_seq;
  const int hv = rem / warps_per_head;
  const int row_tile = rem - hv * warps_per_head;
  const int row_in_warp = lane / LANES_PER_ROW;
  const int lane_in_row = lane - row_in_warp * LANES_PER_ROW;
  const int row = row_tile * ROWS_PER_WARP + row_in_warp;

  const int state_idx = ssm_state_indices[i_n * stride_indices_seq];
  if (state_idx <= 0) {
    if (lane_in_row == 0) {
      store_output(out + ((int64_t)i_n * heads + hv) * V + row, 0.0f);
    }
    return;
  }

  const InT* qkv_row = mixed_qkv + (int64_t)i_n * stride_qkv_tok;
  const InT* q = qkv_row + hv * K;
  const InT* k_base = qkv_row + heads * K + hv * U * K;
  const InT* v_base = qkv_row + heads * K * (1 + U) + hv * U * V + row;

  float4 qreg[K_CHUNKS];
  float qss = 0.0f;
#pragma unroll
  for (int c = 0; c < K_CHUNKS; ++c) {
    const int pos = c * 4 * LANES_PER_ROW + lane_in_row * 4;
    qreg[c] = load_input4(q + pos);
    qss += dot4(qreg[c], qreg[c]);
  }
  qss = reduce_sum<LANES_PER_ROW>(qss);
  const float qscale = (1.0f / sqrtf(qss + 1.0e-6f)) * (1.0f / sqrtf((float)K));
#pragma unroll
  for (int c = 0; c < K_CHUNKS; ++c) {
    qreg[c] = scale4(qreg[c], qscale);
  }

  const float decay =
      load_input1(decay_logits + (int64_t)i_n * stride_decay_tok +
                  (int64_t)hv * stride_decay_head);
  float log_decay = -expf(A_log[hv]) * qwen_softplus(decay + dt_bias[hv]);
  if (clamp_decay) {
    log_decay = fmaxf(log_decay, decay_lower_bound);
  }
  const float alpha = expf(log_decay);

  float* state_row = state + (int64_t)state_idx * stride_state_slot +
                     ((int64_t)hv * V + row) * K;
  float4 sreg[K_CHUNKS];
#pragma unroll
  for (int c = 0; c < K_CHUNKS; ++c) {
    const int pos = c * 4 * LANES_PER_ROW + lane_in_row * 4;
    sreg[c] = scale4(state_access<float>::load4(state_row + pos), alpha);
  }

  const InT* beta_row =
      beta_logits + (int64_t)i_n * stride_beta_tok + hv * stride_beta_head;
#pragma unroll
  for (int update = 0; update < U; ++update) {
    float4 kreg[K_CHUNKS];
    float kss = 0.0f;
    const InT* kptr = k_base + update * K;
#pragma unroll
    for (int c = 0; c < K_CHUNKS; ++c) {
      const int pos = c * 4 * LANES_PER_ROW + lane_in_row * 4;
      kreg[c] = load_input4(kptr + pos);
      kss += dot4(kreg[c], kreg[c]);
    }
    kss = reduce_sum<LANES_PER_ROW>(kss);
    const float kscale = 1.0f / sqrtf(kss + 1.0e-6f);

    float kv_part = 0.0f;
#pragma unroll
    for (int c = 0; c < K_CHUNKS; ++c) {
      kreg[c] = scale4(kreg[c], kscale);
      kv_part += dot4(sreg[c], kreg[c]);
    }
    const float kv = reduce_sum<LANES_PER_ROW>(kv_part);

    const float beta_raw = load_input1(beta_row + update * stride_beta_update);
    const float beta = 1.0f / (1.0f + expf(-beta_raw));
    const float delta = (load_input1(v_base + update * V) - kv) * beta;
#pragma unroll
    for (int c = 0; c < K_CHUNKS; ++c) {
      sreg[c] = add_scaled4(sreg[c], kreg[c], delta);
    }
  }

  float out_part = 0.0f;
#pragma unroll
  for (int c = 0; c < K_CHUNKS; ++c) {
    const int pos = c * 4 * LANES_PER_ROW + lane_in_row * 4;
    state_access<float>::store4(state_row + pos, sreg[c]);
    out_part += dot4(sreg[c], qreg[c]);
  }
  const float output = reduce_sum<LANES_PER_ROW>(out_part);
  if (lane_in_row == 0) {
    store_output(out + ((int64_t)i_n * heads + hv) * V + row, output);
  }
}

template <typename InT, typename OutT>
void launch_gdp_typed(const void* mixed_qkv, const void* decay_logits,
                      const void* beta_logits, const float* A_log,
                      const float* dt_bias, void* state, void* out,
                      const int* ssm_state_indices, int64_t stride_qkv_tok,
                      int64_t stride_decay_tok, int64_t stride_decay_head,
                      int64_t stride_beta_tok, int64_t stride_beta_head,
                      int64_t stride_beta_update, int64_t stride_state_slot,
                      int64_t stride_indices_seq, int batch, int heads,
                      bool clamp_decay, float decay_lower_bound,
                      cudaStream_t stream) {
  constexpr int ROWS_PER_WARP = 4;
  const int warps_per_head = GDP_V_DIM / ROWS_PER_WARP;
  const int total_warps = batch * heads * warps_per_head;
  const int warps_per_block = OPT_BLOCK_THREADS / 32;
  const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
  pascal_gdp_decode_kernel<InT, OutT><<<blocks, OPT_BLOCK_THREADS, 0, stream>>>(
      reinterpret_cast<const InT*>(mixed_qkv),
      reinterpret_cast<const InT*>(decay_logits),
      reinterpret_cast<const InT*>(beta_logits), A_log, dt_bias,
      reinterpret_cast<float*>(state), reinterpret_cast<OutT*>(out),
      ssm_state_indices, stride_qkv_tok, stride_decay_tok, stride_decay_head,
      stride_beta_tok, stride_beta_head, stride_beta_update, stride_state_slot,
      stride_indices_seq, batch, heads, clamp_decay, decay_lower_bound);
}

template <typename InT, typename StateT, typename OutT>
void launch_typed(const void* mixed_qkv, const void* a, const void* b,
                  const float* A_log, const float* dt_bias, void* state,
                  void* out, const int* ssm_state_indices,
                  int64_t stride_qkv_tok, int64_t stride_a_tok,
                  int64_t stride_b_tok, int64_t stride_state_slot, int batch,
                  int key_heads, int value_heads, cudaStream_t stream) {
  constexpr int ROWS_PER_WARP = 4;
  const int warps_per_head = GDN_DIM / ROWS_PER_WARP;
  const int total_warps = batch * value_heads * warps_per_head;
  const int warps_per_block = OPT_BLOCK_THREADS / 32;
  const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
  pascal_gdn_decode_kernel<InT, StateT, OutT>
      <<<blocks, OPT_BLOCK_THREADS, 0, stream>>>(
          reinterpret_cast<const InT*>(mixed_qkv),
          reinterpret_cast<const InT*>(a), reinterpret_cast<const InT*>(b),
          A_log, dt_bias, reinterpret_cast<StateT*>(state),
          reinterpret_cast<OutT*>(out), ssm_state_indices, stride_qkv_tok,
          stride_a_tok, stride_b_tok, stride_state_slot, batch, key_heads,
          value_heads);
}

template <typename InT, typename OutT>
void launch_by_state(const torch::Tensor& state, const void* mixed_qkv,
                     const void* a, const void* b, const float* A_log,
                     const float* dt_bias, void* out,
                     const int* ssm_state_indices, int64_t stride_qkv_tok,
                     int64_t stride_a_tok, int64_t stride_b_tok, int batch,
                     int key_heads, int value_heads, cudaStream_t stream) {
  const int64_t slot_stride = state.stride(0);
  if (state.scalar_type() == at::kFloat) {
    launch_typed<InT, float, OutT>(
        mixed_qkv, a, b, A_log, dt_bias, state.data_ptr(), out,
        ssm_state_indices, stride_qkv_tok, stride_a_tok, stride_b_tok,
        slot_stride, batch, key_heads, value_heads, stream);
  } else {
    launch_typed<InT, __half, OutT>(
        mixed_qkv, a, b, A_log, dt_bias, state.data_ptr(), out,
        ssm_state_indices, stride_qkv_tok, stride_a_tok, stride_b_tok,
        slot_stride, batch, key_heads, value_heads, stream);
  }
}

}  // namespace

void pascal_gdn_decode(torch::Tensor& out, torch::Tensor& mixed_qkv,
                       torch::Tensor& a, torch::Tensor& b, torch::Tensor& A_log,
                       torch::Tensor& dt_bias, torch::Tensor& state,
                       torch::Tensor& ssm_state_indices, int64_t key_heads,
                       int64_t value_heads) {
  TORCH_CHECK(mixed_qkv.is_cuda() && a.is_cuda() && b.is_cuda() &&
                  state.is_cuda() && out.is_cuda() &&
                  ssm_state_indices.is_cuda(),
              "pascal_gdn_decode: all tensors must be CUDA");
  TORCH_CHECK(key_heads > 0 && value_heads > 0 && value_heads % key_heads == 0,
              "pascal_gdn_decode: bad head config");
  TORCH_CHECK(mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1,
              "pascal_gdn_decode: mixed_qkv must be [B, qkv] row-strided");
  TORCH_CHECK(mixed_qkv.size(1) >= (int64_t)2 * key_heads * GDN_DIM +
                                       (int64_t)value_heads * GDN_DIM,
              "pascal_gdn_decode: mixed_qkv row too narrow");
  TORCH_CHECK(a.dim() == 2 && a.stride(1) == 1 && a.size(1) >= value_heads,
              "pascal_gdn_decode: a must be [B, value_heads] row-strided");
  TORCH_CHECK(b.dim() == 2 && b.stride(1) == 1 && b.size(1) >= value_heads,
              "pascal_gdn_decode: b must be [B, value_heads] row-strided");
  TORCH_CHECK(A_log.scalar_type() == at::kFloat &&
                  dt_bias.scalar_type() == at::kFloat &&
                  A_log.is_contiguous() && dt_bias.is_contiguous() &&
                  A_log.numel() >= value_heads &&
                  dt_bias.numel() >= value_heads,
              "pascal_gdn_decode: A_log/dt_bias must be contiguous fp32");
  TORCH_CHECK(state.dim() == 4 && state.stride(3) == 1 &&
                  state.stride(2) == GDN_DIM &&
                  state.stride(1) == (int64_t)GDN_DIM * GDN_DIM &&
                  state.size(1) == value_heads && state.size(2) == GDN_DIM &&
                  state.size(3) == GDN_DIM,
              "pascal_gdn_decode: state must be dense [slot, hv, 128, 128]");
  TORCH_CHECK(
      state.scalar_type() == at::kFloat || state.scalar_type() == at::kHalf,
      "pascal_gdn_decode: state must be fp32 or fp16");
  TORCH_CHECK(ssm_state_indices.scalar_type() == at::kInt &&
                  ssm_state_indices.numel() >= mixed_qkv.size(0),
              "pascal_gdn_decode: ssm_state_indices must be int32[B]");
  TORCH_CHECK(out.is_contiguous() &&
                  out.numel() >= mixed_qkv.size(0) * value_heads * GDN_DIM,
              "pascal_gdn_decode: out must be contiguous [B, hv, 128]");
  TORCH_CHECK(mixed_qkv.scalar_type() == a.scalar_type() &&
                  mixed_qkv.scalar_type() == b.scalar_type() &&
                  mixed_qkv.scalar_type() == out.scalar_type(),
              "pascal_gdn_decode: qkv/a/b/out dtypes must match");
  TORCH_CHECK(mixed_qkv.scalar_type() == at::kHalf ||
                  mixed_qkv.scalar_type() == at::kBFloat16,
              "pascal_gdn_decode: activations must be fp16 or bf16");
  // Vector state/input accesses need 8-byte alignment on every base pointer.
  TORCH_CHECK((reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) % 8) == 0 &&
                  (mixed_qkv.stride(0) % 4) == 0 &&
                  (reinterpret_cast<uintptr_t>(state.data_ptr()) % 16) == 0 &&
                  (state.stride(0) % 4) == 0,
              "pascal_gdn_decode: misaligned base pointer or row stride");

  const int batch = mixed_qkv.size(0);
  if (batch == 0) {
    return;
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float* A_log_p = A_log.data_ptr<float>();
  const float* dt_bias_p = dt_bias.data_ptr<float>();
  const int* indices_p = ssm_state_indices.data_ptr<int>();

  if (mixed_qkv.scalar_type() == at::kHalf) {
    launch_by_state<__half, __half>(
        state, mixed_qkv.data_ptr(), a.data_ptr(), b.data_ptr(), A_log_p,
        dt_bias_p, out.data_ptr(), indices_p, mixed_qkv.stride(0), a.stride(0),
        b.stride(0), batch, key_heads, value_heads, stream);
  } else {
    launch_by_state<__nv_bfloat16, __nv_bfloat16>(
        state, mixed_qkv.data_ptr(), a.data_ptr(), b.data_ptr(), A_log_p,
        dt_bias_p, out.data_ptr(), indices_p, mixed_qkv.stride(0), a.stride(0),
        b.stride(0), batch, key_heads, value_heads, stream);
  }
}

void pascal_gdp_decode(torch::Tensor& out, torch::Tensor& mixed_qkv,
                       torch::Tensor& decay_logits, torch::Tensor& beta_logits,
                       torch::Tensor& A_log, torch::Tensor& dt_bias,
                       torch::Tensor& state, torch::Tensor& ssm_state_indices,
                       int64_t heads, int64_t num_householder,
                       std::optional<double> decay_lower_bound) {
  constexpr int64_t k_dim = GDP_K_DIM;
  constexpr int64_t v_dim = GDP_V_DIM;
  TORCH_CHECK(mixed_qkv.is_cuda() && decay_logits.is_cuda() &&
                  beta_logits.is_cuda() && state.is_cuda() && out.is_cuda() &&
                  ssm_state_indices.is_cuda(),
              "pascal_gdp_decode: all tensors must be CUDA");
  TORCH_CHECK(heads > 0 && num_householder == GDP_HOUSEHOLDER,
              "pascal_gdp_decode: unsupported head/update geometry");
  const int64_t qkv_dim =
      heads * k_dim * (1 + num_householder) + heads * num_householder * v_dim;
  TORCH_CHECK(mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1 &&
                  mixed_qkv.size(1) == qkv_dim,
              "pascal_gdp_decode: mixed_qkv must be packed [B, q|k*u|v*u]");
  const int64_t batch = mixed_qkv.size(0);
  TORCH_CHECK(decay_logits.dim() == 2 && decay_logits.size(0) == batch &&
                  decay_logits.size(1) == heads && decay_logits.stride(1) == 1,
              "pascal_gdp_decode: decay must be [B, heads] head-contiguous");
  TORCH_CHECK(beta_logits.dim() == 3 && beta_logits.size(0) == batch &&
                  beta_logits.size(1) == heads &&
                  beta_logits.size(2) == num_householder,
              "pascal_gdp_decode: beta must be [B, heads, updates]");
  TORCH_CHECK(A_log.scalar_type() == at::kFloat &&
                  dt_bias.scalar_type() == at::kFloat &&
                  A_log.is_contiguous() && dt_bias.is_contiguous() &&
                  A_log.numel() >= heads && dt_bias.numel() >= heads,
              "pascal_gdp_decode: A_log/dt_bias must be contiguous fp32");
  TORCH_CHECK(state.dim() == 4 && state.size(1) == heads &&
                  state.size(2) == v_dim && state.size(3) == k_dim &&
                  state.stride(3) == 1 && state.stride(2) == k_dim &&
                  state.stride(1) == v_dim * k_dim,
              "pascal_gdp_decode: state must be dense [slot, hv, 64, 128]");
  TORCH_CHECK(state.scalar_type() == at::kFloat,
              "pascal_gdp_decode: state must be fp32");
  TORCH_CHECK(ssm_state_indices.dim() == 1 &&
                  ssm_state_indices.scalar_type() == at::kInt &&
                  ssm_state_indices.numel() >= batch,
              "pascal_gdp_decode: ssm_state_indices must be int32[B]");
  TORCH_CHECK(out.dim() == 3 && out.size(0) == batch && out.size(1) == heads &&
                  out.size(2) == v_dim && out.is_contiguous(),
              "pascal_gdp_decode: out must be contiguous [B, heads, 64]");
  TORCH_CHECK(mixed_qkv.scalar_type() == decay_logits.scalar_type() &&
                  mixed_qkv.scalar_type() == beta_logits.scalar_type() &&
                  mixed_qkv.scalar_type() == out.scalar_type(),
              "pascal_gdp_decode: qkv/gate/out dtypes must match");
  TORCH_CHECK(mixed_qkv.scalar_type() == at::kHalf ||
                  mixed_qkv.scalar_type() == at::kBFloat16,
              "pascal_gdp_decode: activations must be fp16 or bf16");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) % 8) == 0 &&
                  (mixed_qkv.stride(0) % 4) == 0 &&
                  (reinterpret_cast<uintptr_t>(state.data_ptr()) % 16) == 0 &&
                  (state.stride(0) % 4) == 0,
              "pascal_gdp_decode: misaligned base pointer or row stride");
  if (batch == 0) {
    return;
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float lower_bound = decay_lower_bound.has_value()
                                ? static_cast<float>(*decay_lower_bound)
                                : 0.0f;
  if (mixed_qkv.scalar_type() == at::kHalf) {
    launch_gdp_typed<__half, __half>(
        mixed_qkv.data_ptr(), decay_logits.data_ptr(), beta_logits.data_ptr(),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), state.data_ptr(),
        out.data_ptr(), ssm_state_indices.data_ptr<int>(), mixed_qkv.stride(0),
        decay_logits.stride(0), decay_logits.stride(1), beta_logits.stride(0),
        beta_logits.stride(1), beta_logits.stride(2), state.stride(0),
        ssm_state_indices.stride(0), batch, heads,
        decay_lower_bound.has_value(), lower_bound, stream);
  } else {
    launch_gdp_typed<__nv_bfloat16, __nv_bfloat16>(
        mixed_qkv.data_ptr(), decay_logits.data_ptr(), beta_logits.data_ptr(),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), state.data_ptr(),
        out.data_ptr(), ssm_state_indices.data_ptr<int>(), mixed_qkv.stride(0),
        decay_logits.stride(0), decay_logits.stride(1), beta_logits.stride(0),
        beta_logits.stride(1), beta_logits.stride(2), state.stride(0),
        ssm_state_indices.stride(0), batch, heads,
        decay_lower_bound.has_value(), lower_bound, stream);
  }
}
