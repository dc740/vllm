# Pascal GDN decode integration - design note

Phase 1: replace the Triton FLA GDN decode recurrence with the validated
Pascal `opt_r4` CUDA kernel on pre-sm70 NVIDIA GPUs. Prefill integration is
explicitly out of scope; the seam is documented below.

## Mapping: how vLLM runs GDN decode today

Model: Qwen3.5-4B (`Qwen3_5ForConditionalGeneration`, text config
`qwen3_5_text`). Layer pattern `linear_attention x3 + full_attention`
repeated, 32 layers total: 24 GDN layers, 8 full-attention layers.

Relevant dimensions (from the HF config):

| quantity | value |
|---|---:|
| linear_num_key_heads | 16 |
| linear_num_value_heads | 32 |
| linear_key_head_dim | 128 |
| linear_value_head_dim | 128 |
| linear_conv_kernel_dim | 4 |
| key width (H*K) | 2048 |
| value width (HV*V) | 4096 |
| packed qkv row width | 8192 |
| mamba_ssm_dtype | float32 (from HF config, drives the cache dtype) |

These are exactly the Qwen4 dimensions the Pascal kernel harness was
validated against (16 key heads, 32 value heads, square 128x128 heads,
ratio 2). No dimension-envelope work is needed.

### Decode step flow (non-speculative)

1. `QwenGatedDeltaNetAttention.forward_cuda`
   (`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`):
   `in_proj_qkvz` produces `mixed_qkvz` `[num_tokens, 12288]`; split into
   `mixed_qkv` `[num_tokens, 8192]` (a strided view: row stride is the full
   12288-wide projection, last dim contiguous) and `z`. `in_proj_ba` produces
   `ba` `[num_tokens, 64]`; `split_ba` chunks it into `b`/`a`
   `[num_tokens, 32]` views with row stride 64. First half of `ba` is `b`
   (beta gate input), second half is `a` (alpha gate input).
2. `torch.ops.vllm.qwen_gdn_attention_core` -> `_forward_core`. For a pure
   decode batch (`num_prefills == 0`, no spec decode) with the default
   `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1`, it dispatches to
   `_forward_core_decode_non_spec`.
3. `causal_conv1d_update` updates the conv state in place and writes the
   post-conv SiLU activations back into `mixed_qkv` in place. Post-conv row
   layout is packed: `q` heads at `[0, 2048)`, `k` heads at `[2048, 4096)`,
   `v` heads at `[4096, 8192)`, each head-contiguous (`q[kh*K + i]`,
   `k[H*K + kh*K + i]`, `v[2*H*K + hv*V + i]`).
4. `fused_recurrent_gated_delta_rule_packed_decode`
   (`vllm/third_party/flash_linear_attention/ops/fused_recurrent.py`) runs
   one Triton kernel per layer per step:
   - grid `(V/BV, B*HV)` with `BV=32`, `BK=128`, `num_warps=1`,
     `num_stages=3`;
   - each program owns a `[32, 128]` fp32 state tile of one value head of one
     sequence (4096 fp32 elements = 128 per lane at one warp);
   - state indexing: `p = state + state_idx*slot_stride + hv*V*K + v*K + k`,
     i.e. the cache layout is `[slot][value_head][v_dim][k_dim]` with the
     contraction dimension `k` contiguous;
   - recurrence per token: `S *= exp(g)`; `v -= S @ k_norm`;
     `v *= sigmoid(b)`; `S += v outer k_norm`; `o = S @ q_norm`. q is
     additionally scaled by `K^-0.5`. Gates: `x = a + dt_bias`,
     `g = -exp(A_log) * softplus(x)`, softplus thresholded at 20.
   - key head for value head `hv` is `hv // (HV // H)` - consecutive
     grouping, matching `GDN_KV_CONSECUTIVE`.
   - sequences with `state_idx <= 0` (CUDA-graph padding, `NULL_BLOCK_ID=0`)
     write zeros to their output rows and do not touch state.
5. Output rows go to `core_attn_out` `[num_tokens, HV, V]` contiguous in the
   model activation dtype, then `RMSNormGated` + `out_proj`.

Mixed prefill+decode steps peel decode rows through
`fused_sigmoid_gating_delta_rule_update` (same recurrence, unpacked q/k/v
input layout). That path is not replaced in phase 1; it is correct but
slower for those steps.

### Kernel harness equivalence (validated upstream)

The standalone harness (`gdn_kernel.cu`, `opt_r4`) implements the identical
recurrence with the identical state layout `[value_head][V][K]`,
row-contiguous in `k`, identical gate math, identical L2 normalization
(`q/sqrt(sum(q^2)+1e-6)/sqrt(K)`, `k/sqrt(sum(k^2)+1e-6)`), identical
consecutive key-head broadcast, and fp32 arithmetic throughout. Because the
Triton cache layout already matches the harness layout exactly, **no state
transpose or conversion is needed at any boundary**: prefill (Triton/FLA,
unchanged in phase 1) writes `[hv][V][K]`, decode reads and writes the same
layout. States start at zero for new sequences.

Differences that do exist and are handled by the wrapper kernel:

1. **Device-side state-slot indexing.** vLLM continuous batching stores per-
   sequence state slot ids in an int32 device tensor rewritten every step;
   under CUDA graph replay only the device buffer contents change, so the
   slot id must be read on device. The harness kernel takes a host state
   pointer per launch. The integration kernel therefore folds the sequence
   dimension into the grid and reads `ssm_state_indices` inside the kernel.
   This is the one structural change relative to the validated harness
   kernel; the recurrence arithmetic, lane mapping and access pattern are
   copied verbatim.
2. **Batching.** The harness processes one sequence per launch. The
   integration kernel covers all sequences in one launch (one per layer per
   step, same as the Triton kernel it replaces).
3. **Input dtype.** Production runs `--dtype float16`, so q/k/v/a/b are
   already fp16 - exactly the harness input type. The wrapper also accepts
   bf16 inputs by templating the load conversion (arithmetic stays fp32
   either way).
4. **Output dtype.** The Triton kernel writes the output in the activation
   dtype (fp16); the harness emits fp32. The wrapper writes fp32
   accumulations rounded once to the output tensor dtype, matching the
   Triton kernel's behavior.
5. **Padding rows.** Replicates the packed Triton kernel: zero output rows
   for `state_idx <= 0`, no state access.

### State dtype

The HF config `mamba_ssm_dtype=float32` makes the cache fp32
(2 MiB per layer per sequence). The kernel supports fp32 and fp16 state
storage. Phase 1 runs fp32 state, matching current production numerics;
fp16 state (halved traffic, validated in the harness at ~8e-4 worst-case
relative L2 over 1000 synthetic stress steps) is an opt-in follow-up that
also needs end-to-end quality validation.

## Phase 1 integration seam

- New op `_pascal_C.pascal_gdn_decode` in `csrc/pascal/` (same registration
  pattern as the paged-attention and W8A16 ops).
- Swapped in inside `_forward_core_decode_non_spec` in place of
  `fused_recurrent_gated_delta_rule_packed_decode` when the platform is
  pre-sm70 CUDA, the shape is the supported square-128 grouped shape, the
  state dtype is fp32/fp16, and no replayssm/spec decode is active.
  Otherwise the Triton path runs unchanged. `VLLM_PASCAL_GDN_DECODE=0`
  forces the Triton path for A/B measurement.
- Prefill (Triton/FLA chunked prefill, `gather_initial_states` /
  `scatter_states` boundary) is untouched. Because the state layout is
  identical, no conversion is needed at the prefill->decode boundary.

## What phase 2 needs

- Chunked prefill scan integration (`gdn_prefill.cu`): the prefill-side
  win is smaller (~1.3x kernel-level at long lengths on chunk64) and the
  workspace is linear in prompt length (545 MiB at 4096 tokens), so it
  needs a streaming/fused rework before it can accept long prompts in a
  memory-constrained engine. The seam: replace `chunk_gated_delta_rule` for
  prefill batches, keeping the conv/post-conv prep; inputs must be unpacked
  into token-major contiguous q/k/v per sequence.
- Speculative (MTP) decode: multi-token per sequence per step, currently
  Triton `fused_sigmoid_gating_delta_rule_update` or the fused CUDA MTP
  kernel (sm70+ only).
- Mixed prefill+decode steps still route decode rows through Triton.
- fp16 state end-to-end quality validation.
- Qwen4 35B dims: identical head geometry but 30 GDN layers; nothing in the
  kernel is model-specific, so only model bring-up is needed.
