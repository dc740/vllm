# W8A8 grouped dp4a prefill GEMM on Pascal (sm61) — integration design

Status: validated on P40 (sm61) at op level and end-to-end with Qwen3.5-4B
(hybrid linear-attention model) from a pre-quantized `w8a16_pascal` group-64
checkpoint. Complements the W8A16 decode kernel documented in
`w8a16_linear.md`; the two share one checkpoint format and coexist in one
model instance, keyed by batch size.

## Why a separate prefill path

The W8A16 decode kernel is a warp-per-row streaming design compiled for batch
sizes {1,2,4,8}; larger batches fell back to fp16 cuBLAS, which in
pre-quantized mode means lazily dequantizing every weight matrix on every
prefill step. Measurements of fp16 prefill on Qwen3.5-4B showed body-linear
GEMMs are 53-68% of prefill wall time at 5.87-5.92 effective fp16 TFLOP/s.
dp4a int8 arithmetic on the same shapes sustains roughly 20 TOPS core on
sm61, so a grouped integer prefill GEMM is the largest single prefill lever.

## Format sharing with W8A16

Weights are bit-identical to the decode path: symmetric int8 `[N, kpad]` with
fp32 scales `[N, kpad/64]` when `group_size == 64`. The dp4a path requires
group 64 exactly, because the K tile is one scale group wide (BK=64); other
group sizes keep the fp16 fallback. Activations are quantized dynamically per
token per 64-channel group with the same scale layout (`[M, kpad/64]`). This
is the `wg64_xg64` variant that passed the real-model quality gate
(+0.117% WikiText-2 / +0.035% code perplexity); plain per-token activation
scales failed that gate and are not implemented.

## Kernel structure

`csrc/pascal/w8a8_prefill_gemm.cu` is one fused op: it allocates the int8
activation workspace, launches the quantizer, then the tiled GEMM.

- Quantizer: one warp per (token, group). Lanes cover 64 channels with two
  fp16 values each, warp-reduce amax, scale = amax/127, round-to-nearest
  clamped to +/-127, zero-fill padding channels. Measured 115-200 GB/s, which
  is 1-3% of total time; it is pure bandwidth added to the critical path.
- GEMM: paired-tile 128x128x64, 256 threads, 8x8 output microtile per thread,
  double-buffered shared memory with padded rows. Integer microtile
  accumulators live only inside one 64-channel group; at the group boundary
  they flush through the fp32 scale product `xs[m,g] * ws[n,g]` into fp32
  accumulators. fp16 output with an optional fp16 bias in the epilogue.
- The epilogue cost is inherent arithmetic on Pascal's unified int/fp pipes
  (one cvt+mul+fma per element per group against 16 dp4a), not memory
  latency: measured core-to-epilogue delta is 25-30%, and a register-preload
  variant meant to hide load latency measurably regressed throughput instead.

Measured standalone on P40 (exact correctness vs an integer reference,
including adversarial activation outliers): 19-21 TOPS core, 14-16 effective
TOPS end-to-end with quantizer and epilogue at M>=1024, versus 5.87-5.92
effective fp16 TFLOP/s for the production cuBLAS aggregate. M=64 roughly ties
fp16; M=128 is clearly ahead.

## Python integration

`PascalW8A16LinearMethod.apply` routes by batch size and format:

- B in {1..8}: the existing W8A16 streaming kernel, unchanged.
- B > 8 with `group_size == 64` and fp16 activations: `w8a8_prefill_gemm`.
  This includes small mid-size batches, because the alternative in
  pre-quantized mode is the lazy-dequant fp16 fallback, which costs full
  weight traffic plus a dequantization pass and is never competitive.
- Everything else (non-64 groups, non-fp16 activations): the fp16 fallback,
  unchanged.

The op handles any M and any K <= kpad (the quantizer zero-fills padding
channels), so no shape-based fallback is needed inside the group-64 path.

## Validation results (P40, CUDA 12.9, torch 2.15, eager)

- Op level: fp16-pipeline output matches the exact quantized-math fp32
  reference to ~4.9e-4 relative (fp16 output ULP scale) on normal,
  adversarial-outlier, zero, mixed-magnitude, ragged-K, and small-M cases,
  with and without bias. RMS error versus the unquantized fp16 reference is
  ~0.6% on normal activations, dominated by activation quantization as
  expected from the quality gate.
- End-to-end Qwen3.5-4B pre-quantized server (fp16, eager, CUDA_PAGED_ATTN,
  production-shaped streaming benchmark, serialized clean GPU), versus the
  fp16 unquantized baseline measured with the same harness:

  | prompt tokens | fp16 prefill tok/s | w8a8 prefill tok/s | prefill speedup | fp16 decode tok/s | w8a8 decode tok/s |
  |---:|---:|---:|---:|---:|---:|
  | 2048 | 663.6 | 1041.7 | 1.57x | 28.0 | 39.0 |
  | 8192 | 529.7 | 923.7 | 1.74x | 25.6 | 39.0 |
  | 32768 | 434.8 | 699.0 | 1.61x | 20.1 | 28.5 |

  The decode improvement is the unchanged W8A16 decode kernel reading half
  the weight bytes; it is a bonus of the shared checkpoint, not part of the
  prefill evaluation. Prefill gains track the measured Amdahl decomposition
  (GEMM share falls from 66% at 8k to 54% at 32k as quadratic attention
  grows).

## Remaining gaps

- The RMSNorm+quantize sequence is two passes over the activation stream;
  fusing norm output straight into the quantizer is unimplemented.
- Quality of vision-tower and MTP weights is unvalidated (they are quantized
  in the checkpoint for format uniformity but unused in text-only serving).
- bf16 activations are rejected upstream at config validation.
- TP > 1 is untested. CUDA graphs are not used by the Pascal deployment
  (eager), and the op is capture-safe but untested under capture.
