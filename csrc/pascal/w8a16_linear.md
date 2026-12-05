# W8A16 linear on Pascal (sm61) — integration design

Status: skeleton. The CUDA kernel and torch op are wired end-to-end, but the
Python path is unvalidated on hardware and several pieces are deliberately
stubby (see "Open work" at the bottom).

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
  `process_weights_after_loading` quantizes in place: K is zero-padded to
  `kpad`, symmetric per-group absmax quantization produces `weight_int8`
  `[N, kpad]` and `weight_scales` `[N, kpad/G]`, and the fp16 parameter is
  marked retired (still registered, so a reload re-runs this path).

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
  bandwidth advantage. `apply` falls back to fp16: the int8 weight is
  dequantized once into `layer._w8a16_fp16_weight` (lazily, on first large
  batch) and `F.linear` runs normally. Note this materializes a full fp16
  copy on first large batch — the memory saving of W8A16 is only kept on a
  decode-only path.

## Open work (priority order)

1. Compile `_pascal_C` in the pascal-torch-build container and unit-test
   `w8a16_gemm` against `F.linear` on a dequantized weight (P40, batches
   1/2/4/8, group 0/64/128, odd K exercising kpad).
2. Verify `process_weights_after_loading` is actually invoked for
   `LinearBase` layers under a real model load on sm61, and that
   `x` reaching `apply` is fp16 (bf16 models are rejected by
   `get_supported_act_dtypes`; a bf16->fp16 cast path is not implemented).
3. Confirm `apply` output dtype contract (returned in `x.dtype`) matches
   what callers expect, and that bias add in fp32 is acceptable.
4. Check direct-reload/`retired` semantics: reloading should restore the
   fp16 `weight` and re-run post-processing; `weight_int8`/`weight_scales`
   have no `weight_loader`, which may need attention under the reload path.
5. MoE linears are untouched (`LinearBase` only); no fused-moe method
   exists for this kernel.
6. Optional: CUDA-graph capture compatibility (fixed shapes should be fine;
   the lazy fp16 fallback must not first trigger inside capture).
7. Optional: fp16 scales to halve scale traffic; per-token or smaller-group
   tuning; offline checkpoint converter.
