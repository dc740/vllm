# W8A16 linear on Pascal (sm61) — integration design

Status: validated on P40 (sm61) with Qwen3-4B-Instruct-2507 in fp16 eager
mode. Kernel output matches the fp32 dequant reference to ~2e-7 relative;
batch-1 decode measures ~48 tok/s versus ~30 tok/s for the unquantized fp16
path (~1.6x). Both on-load quantization and pre-quantized int8 checkpoints
are implemented. Pre-quantized loading removes the retained fp16 linear
weights: torch memory after weight loading drops from 12.69 GiB to 5.33 GiB
in the validated fp16 eager configuration, while decode remains ~48 tok/s.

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
  default), `modules_to_not_convert` (exact-name skip list), and optional
  int8 checkpoint metadata. Registered in `QuantizationMethods` /
  `method_to_config`. `--quantization w8a16_pascal` selects on-load
  quantization for a normal checkpoint; a checkpoint whose
  `quantization_config.quant_method` is `w8a16_pascal` is auto-detected.
  `min_capability 60`, activation dtype fp16 only.
- `PascalW8A16LinearMethod` — on-load mode creates plain fp16 `weight`,
  quantizes it in `process_weights_after_loading`, overwrites `weight` with
  the dequantized matrix, and marks it retired for prefill fallback and
  reload. Pre-quantized mode creates only shard-aware `weight_int8` and
  `weight_scales` parameters, validates their dtypes and shapes, and never
  registers an fp16 linear-weight parameter.

### Which layers are quantized

`get_quant_method` quantizes every `LinearBase` instance: q/k/v/o
projections and MLP gate/up/down, including fused QKV and merged
column-parallel linears (the fused logical shards share one `[N, K]` weight,
so per-group scales span the fused matrix uniformly). Embeddings and
`lm_head` are not `LinearBase` and stay unquantized; anything else is
excluded via `modules_to_not_convert`.

### Weight conversion flow

On-load: fp16 checkpoint -> quantize during `process_weights_after_loading`.
Cost is one absmax+scale pass per matrix at load time; no calibration data
and no checkpoint format change.

Pre-quantized: the `pascal_attn` `convert/convert_w8a16.py` tool writes the
original, unfused HF layout. Each selected `*.weight` matrix is replaced by
row-major contiguous `*.weight_int8` `[N, kpad]` int8 and `*.weight_scales`
`[N, kpad/group]` fp32. `config.json` declares format version 1,
`checkpoint_format: int8`, `quant_method: w8a16_pascal`, `kpad_align: 512`,
the two payload dtypes, fp16 activations, symmetric quantization, and
`layout: row_major_n_kpad`; vLLM rejects missing or inconsistent fixed
metadata. Other tensors are copied in fp16, so embeddings and `lm_head` keep
the validated fp16 behavior.

The converter quantizes original q/k/v and gate/up rows rather than vLLM's
fused matrices. Scales are row-local, so concatenating rows during fused QKV
or gate/up loading commutes with quantization. The existing shard-aware QKV,
merged-column, and row-parallel weight loaders therefore fuse int8 payloads
and scales directly, without a dequantize/requantize round trip. At group 16
the payload is 1 byte/weight plus 0.25 byte/weight of fp32 scales (1.25x the
int8 payload, or 62.5% of fp16 linear-weight storage before padding).

### Batch-fallback policy

- B in {1..8}: pad B up to the next compiled size and pad K to `kpad`;
  weight traffic dominates so padded rows are nearly free.
- B > 8 (prefill / chunked prefill): the kernel is not compiled for these
  and would need multiple weight-streaming passes, which loses its
  bandwidth advantage. On-load mode falls back to `F.linear` on the
  dequantized fp16 weight retained in `layer.weight`. Pre-quantized mode
  lazily dequantizes the int8 payload for that batch, crops/pads K as
  needed, and does not cache the fp16 matrix. The caching allocator can
  reuse the temporary across layers; the measured one-token generation cost
  for a roughly 500-token prompt rose from ~0.51 s to ~0.71 s in the
  validated configuration.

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
- Pre-quantized real model: auto-detection selects `w8a16_pascal`, 144
  fused `LinearBase` payloads load with no `weight` parameter, and every
  one of the 144 int8/scale pairs is SHA256-identical to the on-load
  quantized model. Greedy generations and both prompt and output top-5
  logprobs are exactly identical on the validation prompts (max difference
  0.0). Decode measures 48.14 tok/s versus 47.98 tok/s on-load in the same
  harness (run-to-run noise). Model weight loading takes 5.12 GiB rather
  than 12.39 GiB and about 1.4 s rather than 4.5 s after page-cache warmup.
- CUDA graphs: not applicable to the current Pascal deployment, which runs
  eager (measured launch overhead is under 1% of decode time on P40). The
  pre-quantized fallback allocates a temporary fp16 matrix during prefill,
  so graph capture of that path is not valid without a separate design.
  Graph capture remains untested if manually enabled.

## Remaining gaps

- On-load quantization still retains the fp16 dequantized weight for the
  B > 8 fallback in addition to int8 + scales. Use a pre-quantized
  checkpoint when memory matters.
- Pre-quantized prefill lazily dequantizes weights, so prefill is slower
  than the retained-fp16 fallback even though decode is unchanged.
- Routed-expert MoE decode has a separate grouped uint8(q+128) W8A16
  GEMV in `w8a16_moe_gemv.cu`; prefill and unsupported MoE cases still use
  the Triton WNA16 fallback.
- bf16 is rejected; a bf16->fp16 cast path is not implemented.
- Non-default `group_size`/`modules_to_not_convert` are only reachable
  through checkpoint quantization metadata or `--hf-overrides`; there is
  no dedicated CLI plumbing.
- TP > 1 is untested. Pre-quantized row-parallel loading also requires each
  TP input shard to remain 512-aligned; unlike on-load quantization, global
  end padding cannot introduce alignment zeros in the middle of a row.
