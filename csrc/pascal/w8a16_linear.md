# W8A16 linear on Pascal (sm61) — integration design

Status: validated on P40 (sm61) with Qwen3-4B-Instruct-2507 in fp16 eager
mode. Kernel output matches the fp32 dequant reference to ~2e-7 relative;
quantized conversion is exact for every converted layer; batch-1 decode
measures ~48 tok/s versus ~30 tok/s for the unquantized fp16 path (~1.6x).
The fp16 dequantized weight is deliberately retained for the prefill
fallback, so this integration trades memory for decode bandwidth: it does
not reduce weight memory.

## Kernel

`csrc/pascal/w8a16_gemm.cu` ports the validated W8A16 dequantize kernel from
the standalone `pascal_attn` research harness (`gemm/gemm_bench.cu`, branch
w8a16-gemm). On a P40 it reaches 272-310 GB/s at batch 1-4, ~1.7-2x over the
equivalent fp16 streaming kernel, because the dominant weight stream is 1
byte/element instead of 2.

Data layout (all row-major, contiguous):

- weight `W`: int8 `[N, kpad]`; `kpad` is K padded up to a multiple of 512 so
  every 16-byte vector load is in-bounds and unguarded;
- scales `ws`: fp32 `[N, kpad/group]` for grouped scales, or `[N, 1]` when
  `group_size == 0` (one scale per row);
- activations `X`: fp16 `[B, kpad]` — the kernel reads activations with the
  same kpad stride as the weights, so the caller must zero-pad;
- output `Y`: fp32 `[B, N]`; bias and the cast back to the model dtype are
  done in Python.

Compute: one warp per output row, each lane streams consecutive 16-byte
weight chunks, expands int8 to fp32 in registers, multiplies by the fp16
activation converted to fp32, and applies the group scale once per chunk
(a chunk never crosses a group boundary). fp32 shuffle reduction finishes
the row. There is no activation quantizer at all.

Compiled batch sizes are B in {1, 2, 4, 8} only, and group sizes
{0, 16, 32, 64, 128, 256, 512}.

## Op and build wiring

- `torch.ops._pascal_C.w8a16_gemm(out, x, weight, weight_scales, group_size)`
  registered in `csrc/pascal/torch_bindings.cpp`, declared in
  `csrc/pascal/pascal_ops.h`, thin wrapper `vllm._custom_ops.w8a16_gemm`.
- The `.cu` is appended to `VLLM_PASCAL_EXT_SRC` in `CMakeLists.txt`, so it
  builds inside the existing `_pascal_C` extension only when Pascal archs are
  in `CUDA_ARCHS` (same gate as the paged-attention kernels).

## Python integration

New quantization method `w8a16_pascal` in
`vllm/model_executor/layers/quantization/w8a16_pascal.py`:

- `PascalW8A16Config` — `group_size` (default 16, the low-risk quality
  default) and
  `modules_to_not_convert` (exact-name skip list). Registered in
  `QuantizationMethods` / `method_to_config`, so `--quantization
  w8a16_pascal` selects it. `min_capability 60`, activation dtype fp16 only.
- `PascalW8A16LinearMethod` — `create_weights` delegates to
  `UnquantizedLinearMethod`, so checkpoints load plain fp16 `weight`.
  `process_weights_after_loading` quantizes in row chunks: K is zero-padded
  to `kpad`, symmetric per-group absmax quantization produces `weight_int8`
  `[N, kpad]` and fp32 `weight_scales` `[N, kpad/G]`, and the fp16 parameter
  is overwritten with the dequantized weight and marked retired (still
  registered, so a reload re-runs this path).

### Which layers are quantized

`get_quant_method` quantizes every `LinearBase` instance: q/k/v/o
projections and MLP gate/up/down, including fused QKV and merged
column-parallel linears (the fused logical shards share one `[N, K]` weight,
so per-group scales span the fused matrix uniformly). Embeddings and
`lm_head` are not `LinearBase` and stay unquantized; anything else is
excluded via `modules_to_not_convert`.

### Weight conversion flow

On-load (implemented): fp16 checkpoint -> quantize during
`process_weights_after_loading`. Cost is one absmax+scale pass per matrix at
load time; no calibration data and no checkpoint format change. An offline
converter writing int8+scales checkpoints is a possible follow-up (halves
disk and load time, removes the load-time pass) but is unnecessary for
correctness and is not implemented.

### Batch-fallback policy

- B in {1..8}: pad B up to the next compiled size and pad K to `kpad`;
  weight traffic dominates so padded rows are nearly free.
- B > 8 (prefill / chunked prefill): the kernel is not compiled for these
  and would need multiple weight-streaming passes, which loses its
  bandwidth advantage. `apply` falls back to `F.linear` on the dequantized
  fp16 weight already retained in `layer.weight`; no second fp16 copy is
  materialized.

## Validation results (P40, CUDA 12.9, torch 2.15, eager)

- Kernel vs fp32 dequant reference: max relative error ~2e-7 across
  batches 1/2/4/8, groups 0/16/64/128, and odd K (kpad zero-padding).
- `process_weights_after_loading` conversion: int8, scales, and the
  retained fp16 dequantized weight are exact for all 28 conversion cases;
  scales are fp32; the fp16 weight is retired. B=9 prefill fallback matches
  `F.linear` exactly.
- Direct reload: reloading overwrites the fp16 weight, post-processing
  reruns, `weight_int8`/`weight_scales` are re-derived exactly, and all
  parameter object addresses are stable across the reload.
- Real model (Qwen3-4B-Instruct-2507, fp16, eager, CUDA_PAGED_ATTN):
  144 `LinearBase` layers converted, activations reaching `apply` are fp16,
  generation is coherent, and a bf16 load is rejected at config validation.
- CUDA graphs: not applicable to the current Pascal deployment, which runs
  eager (measured launch overhead is under 1% of decode time on P40). The
  one capture hazard in the original design, lazy fp16 fallback
  materialization inside capture, was removed: the fallback now reads the
  retained fp16 parameter directly. Graph capture remains untested if
  manually enabled.

## Remaining gaps

- Weight memory is not reduced: the fp16 dequantized weight is retained
  for the B > 8 fallback in addition to int8 + scales. The benefit is
  decode bandwidth only.
- Prefill uses the fp16 fallback, so prefill speed is unchanged.
- MoE linears are untouched (`LinearBase` only); no fused-moe method
  exists.
- bf16 is rejected; a bf16->fp16 cast path is not implemented.
- Non-default `group_size`/`modules_to_not_convert` are only reachable
  through checkpoint quantization metadata or `--hf-overrides`; there is
  no dedicated CLI plumbing, and no offline int8 checkpoint converter.
- TP > 1 is untested.
