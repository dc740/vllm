# Pascal decode CUDA-graph measurement

## Verdict

Manual CUDA graphs are not currently justified for fp16 decode on the Pascal
P40 / `CUDA_PAGED_ATTN` path. Direct CUPTI activity measurement leaves only
0.24-0.36 ms per decode step outside GPU kernel execution at batch sizes 1, 2,
4, and 8. That is 0.27-0.73% of decode wall time. Even if every residual
microsecond were a removable launch gap, the gain would be far below 5%; the
real gain is lower because a model-forward graph cannot remove scheduler or
sampler work. The correct deliverable is therefore this measurement, not a
manual graph runner.

## Measurement method

The measurement used Qwen3-4B-Instruct-2507 in fp16 on one Tesla P40 (sm61),
CUDA 12.9, eager execution, and the `CUDA_PAGED_ATTN` backend. Short prompts
were used, so attention was small and the relative importance of launch
overhead was close to its worst case. Longer contexts add GPU attention time
and therefore reduce the possible relative gain.

Decode cost was isolated by subtracting a `max_tokens=1` generation from a
`max_tokens=49` generation and dividing by 48. Greedy sampling was forced with
EOS ignored. The same subtraction was applied both to wall time and to kernel
busy time, cancelling prefill and constant generation overhead.

Kernel busy time was recorded with CUPTI concurrent-kernel, memcpy, and memset
activity records. The sum of kernel durations is reported below. The union of
all device activity intervals differed from that sum by less than 0.004 ms per
step, so overlapping activity does not change the accounting. CUPTI collection
adds host overhead; since that can only add waiting time to the measured wall,
the residual percentages are conservative upper bounds for normal execution.

The fp16 weights read by each Qwen3-4B decode step are:

- 36 x `[6144, 2560]` QKV projections
- 36 x `[2560, 4096]` attention output projections
- 36 x `[19456, 2560]` fused gate/up projections
- 36 x `[2560, 9728]` MLP down projections
- 1 x `[151936, 2560]` LM head

That is 8.044 GB of fp16 weight traffic per token.

## Results

| decode batch | wall ms/step | kernel busy ms/step | busy fraction | residual ms/step |
| -------------: | -------------: | --------------------: | --------------: | -----------------: |
| 1 | 33.62 | 33.38 | 99.27% | 0.244 (0.73%) |
| 2 | 115.72 | 115.41 | 99.73% | 0.309 (0.27%) |
| 4 | 117.39 | 117.03 | 99.69% | 0.364 (0.31%) |
| 8 | 119.16 | 118.83 | 99.73% | 0.327 (0.27%) |

Uninstrumented wall-time runs gave 33.18, 115.54, 116.84, and 118.79 ms per
step for the same batch sizes, confirming that the profiler did not create the
result.

The per-step kernel decomposition shows why there is almost no launch bubble
to recover. At batch 1, the two dominant cuBLAS GEMV kernel families account
for 30.74 ms of the 33.38 ms of kernel time; paged attention accounts for
0.51 ms. At batches 2-8, the two dominant Maxwell GEMM kernel families account
for 112.6-113.6 ms per step. Other real GPU work includes paged attention
(0.63-1.60 ms), the sampler kernel (0.31-1.61 ms), KV-cache writes, RMSNorm,
RoPE, and SiLU.

The batch-1 short-context decode rate was about 30 tokens/s. Batches 2-8 had
nearly constant wall time per engine step because the skinny fp16 GEMMs leave
the batch-1 memory-streaming regime, so per-stream decode was about 8.4-8.7
tokens/s while aggregate throughput increased with batch size.

## Why the larger model does not change the verdict

The launch-overhead fraction should be smaller, not larger, for the
Ministral-3-14B TP2 decode path. It has a similar number of launched operations
per token but roughly 12.8 GB of fp16 text-weight traffic per token on each
tensor-parallel rank. At the approximately 240-250 GB/s effective weight
streaming rate measured for batch-1 Qwen decode, that linear-layer traffic
alone costs about 51 ms per token per rank, before attention and
tensor-parallel communication. CPU launch work can overlap with those long
kernels just as it does on Qwen3-4B.

## Better optimization targets

Decode time is spent executing kernels, not waiting for their launches. The
promising Pascal optimizations are therefore weight-traffic reduction and the
skinny-GEMM kernels themselves. W8A16 or another weight-only format can reduce
bytes read per token; better batch-2 through batch-8 GEMM selection or a custom
skinny kernel can attack the large batch-1 to batch-2 execution-time cliff.
Either direction has orders of magnitude more headroom than manual CUDA-graph
capture.

## Integration assessment if new measurements ever justify graphs

A manual capture runner should not be the first implementation. vLLM's FULL
CUDA-graph mode is already independent of torch.compile and Inductor: only
PIECEWISE mode requires piecewise compilation. The full-graph manager captures
the model forward with `torch.cuda.CUDAGraph` directly. `enforce_eager` must
be absent because it forcibly sets both compilation and CUDA graphs to NONE.
The intended experiment is instead:

```python
compilation_config = {
    "mode": "NONE",
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
}
```

The graph covers the model forward, not the sampler or scheduler. Before
trusting it on Pascal, the `CUDA_PAGED_ATTN` backend needs a correctness sweep
against eager decode as sequence lengths grow. The important backend hazards
are scalar launch parameters baked at capture, temporary int32/view conversions
inside the attention implementation, padded-row behavior, and the fact that
capture uses a conservative worst-case `max_seq_len`. If that experiment ever
becomes worthwhile, validate the existing FULL_DECODE_ONLY path first and fix
backend graph safety there; add custom capture machinery only for a
demonstrated limitation of that path.
