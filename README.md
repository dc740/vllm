<!-- vllm-pascal-fork-branch-doc:start -->
# Pascal vLLM fork — branch `qwen4-pp3-production-r1`

**Purpose.** Rebased Qwen4-35B-A3B production lineage for Pascal. This is the
recommended entry point for the fork unless you are bisecting the development
history or working on the earlier dense/hybrid Qwen3.5 line.

**Validation status.** Validated in full production shape on 2026-12-07. The
measurements below are the validated numbers of this rebased branch, not the
pre-rebase baseline: exact production service boot with all runtime evidence
checks, fixed-answer correctness byte-exact against the pre-rebase oracle, 6/6
realistic long-context retrieval, and decode equal or slightly faster than the
pre-rebase line at every measured resident length.

**Validated production topology.** Three Tesla P40 GPUs (Pascal, sm61),
pipeline-parallel 3, tensor-parallel 1, fp16 activations/KV, text-only mode,
CUDA graphs enabled, group64 `w8a16_pascal` dense quantization, int8 routed
experts resident on GPU, maximum model length 262144, three concurrent
full-length sequence slots. Prefix caching
is disabled in the validated configuration.

Validated build/target context for this fork is CUDA 12.9, torch 2.15, and Tesla P40 (Pascal, sm61) hardware. Pascal targets must be requested explicitly (for example `TORCH_CUDA_ARCH_LIST=6.1`); CUDA 13 removed Pascal support.

## What the final branch contains

- The complete sm61 base: Pascal build metadata, `_pascal_C`, `CUDA_PAGED_ATTN`,
  torch/Triton fallbacks, hybrid kernel-block decode, and architecture-specific
  correctness fixes.
- Dense W8A16 decode and group64 W8A8 dp4a prefill for linear layers.
- On-load int8 routed-expert quantization, decode-grouped MoE GEMV, and routed
  W8A8 dp4a MoE prefill.
- Pascal fp16 skinny GEMV for HyperConnection projections, routers, and lm_head.
- Pascal GDN decode recurrence for the hybrid layers.
- fp16 QSA sparse attention for Qwen4 full-attention layers.
- Pipeline-parallel token-broadcast stream synchronization.
- Persistent top-k single-CTA fallback for low-shared-memory Pascal devices,
  removing the former 131072-token ingestion wall.

## Production performance — validated final configuration

### Decode

Batch-1 serve-mode decode is approximately **43 tok/s**. Long-context resident
measurements are flat:

| resident context tokens | batch-1 decode tok/s |
|---:|---:|
| 8k | 41.3 |
| 32k | 40.9 |
| 64k | 40.5 |
| 131k | 40.1 |
| 262k | 39.1 |

Two concurrent decode streams sustain approximately **61 tok/s aggregate** in
steady-state decode in the production configuration (256-token prefill chunks);
the 512-token chunk variant reaches approximately **79 tok/s** at about 60k
lower KV capacity.

### Prefill ingestion and TTFT

| prompt/context tokens | ingestion tok/s | example TTFT |
|---:|---:|---:|
| 8k | 1472 | 8k in 5.6s |
| 32k | 1396 | 32k in 23.5s |
| 64k | 1222 | 64k in 54s |
| 131k | 1096 | 131k in 120s |
| 262k | 853 | 262k in 307s |

These are the production-configuration numbers (256-token prefill chunks, which
favour overlap delivery and KV capacity). The 512-token chunk variant ingests a
132k prompt at 1163 tok/s (TTFT 114s); most of the difference is chunk count,
not kernel cost.

Long prompts are batch ingestion jobs, not interactive latency: continuous
batching shares the pipeline, and a request behind a 100k+ prompt waits for that
ingestion work.

### Capacity and quality

- Maximum validated context: **262144 tokens**. This is a memory-validated serving
  limit, not a RoPE scaling trick; the model's native context is larger.
- KV pool: approximately **876k tokens** in the production memory layout.
- Three concurrent full-length 262144-token slots fit.
- Realistic agent-chat retrieval: **6/6 correct at 64k and 131k** in the validated
  production gate.

## Performance journey

- Initial Qwen4 correctness scaffold: about **2.7 tok/s** decode.
- Final production serve-mode decode: about **43 tok/s** batch 1.
- Initial production-shaped prefill bottleneck: about **53 tok/s**.
- Final production ingestion: **853-1472 tok/s**, depending on prompt length.

Useful comparisons, keeping features and measurement shape distinct:

- llama.cpp q4 single-stream reference: about **56 tok/s**, but without vLLM
  continuous batching and serving features.
- Earlier vLLM TP2 batch-8 aggregate: **94.25 tok/s** in the intermediate eager
  measurement; the final validated production target is PP3, not TP2.

## Kernel-level measurements behind the branch

| kernel/path | Tesla P40 result |
|---|---|
| dp4a int8 GEMM | 22-24 TOPS core / 14-16 TOPS production |
| cuBLAS fp16 comparison | 3.7-4.3 TOPS |
| GDN recurrence | 5.83x versus Triton at batch 1 |
| QSA sparse attention | 13x versus dense at 256k context |
| MoE W8A8 prefill kernel | 92x versus misconfigured Triton / 2.9x versus best-tuned Triton at M=256 |
| fp16 GEMV | 315.9 GB/s versus cuBLAS 54.7 GB/s at batch 1 |

These are kernel-level or microbenchmark numbers; use the end-to-end tables above
for serving expectations.

## Negative results and dead ends

- **CUDA graphs on saturated dense fp16 eager serving:** measured non-kernel time
  was only 0.27-0.73% of decode, so manual graph work was correctly rejected for
  that workload. The final Qwen4 workload is different: int8 quantization made it
  host-dispatch-bound, and vLLM CUDA graphs are a major win. Do not copy either
  conclusion without identifying the bottleneck first.
- **Triton WNA16 for int8 experts:** the first implementation regressed batch-1
  decode to 0.323x of fp16 because it paid fp32 dequant arithmetic and a 16-row
  tile for one row. Even the best-tuned Triton shape remained far behind the
  custom dp4a prefill kernel.
- **Expert caching:** closed as a primary optimization. Real routing is diffuse
  (about 198 of 256 experts touched per layer over a 64-token batch-8 trace), LRU
  thrashes across 40 layers, and practical cache budgets cannot beat the guaranteed
  byte reduction of static int8 residency.
- **Prefix caching:** disabled in production measurement because cached-prefix
  block reuse collapsed usable hybrid KV capacity in the QSA/GDN layout and lacks
  a dedicated correctness gate for this stack.

## Limitations and honest caveats

- The validated topology is narrow: Tesla P40 (Pascal, sm61), PP3/TP1, fp16,
  group64 quantization, CUDA graphs, text-only Qwen4-35B-A3B. Other parallelisms,
  models, dtypes, or GPUs are not production-validated by this branch.
- The model's native context is 1048576 tokens; 262144 is the validated memory
  limit on three 24GB-class P40 GPUs. No RoPE extension or quality-diluting context
  trick is used.
- Strict single-fact needle retrieval was not robust in an earlier 16k/32k probe.
  The positive production claim is the measured realistic agent-chat retrieval
  result above, not perfect arbitrary needle recall.
- During overlap of a second long prefill, decode delivery for the resident request
  can drop sharply (about 2 tok/s in the PP3 validation note) because prefill and
  decode share pipeline latency. The batch-2 aggregate figures above are for
  steady-state concurrent decode, not long-prefill overlap.
- CUDA-graph capture consumes memory that would otherwise be KV cache. The final
  capacity numbers already belong to the validated graph-enabled configuration.
- QSA CUDA coverage is head_dim 256 fp16 with contiguous aligned strides and evenly
  grouped heads; HiSparse physical indices are unsupported.
- W8A8 fast paths require group64/fp16 and the supported expert layout. bf16 is
  rejected rather than silently converted. Pre-quantized routed-expert checkpoints
  are not implemented; expert quantization is on-load.
- MTP/speculative decode, multimodal vision, GDN prefill scan replacement, and
  mixed prefill/decode GDN rows are outside the validated production envelope.

## Branch map

Main production lineage:

`pascal-sm61` → `w8a16-linear-prototype` → `w8a16-prequantized-checkpoint` → `prefill-int8-gemm` → `pascal-production` → `qwen4-port` → `qwen4-moe-int8` → `qwen4-decode-opt` → `qwen4-moe-prefill` → `qwen4-moe-prefill-qsa` → `pp3-stream-fix` → `qwen4-pp3-production`

Side branches retained for archaeology and bisection:

- `pascal-manual-cudagraph` — negative CUDA-graph measurement for saturated dense
  fp16 eager decode.
- `pascal-gdn-integration` — first GDN recurrence integration before the
  quantization merge.
- `qwen4-moe-decode-speed` — early QSA port before the MoE production line.

The upstream vLLM README continues below this fork-specific section.

<!-- vllm-pascal-fork-branch-doc:end -->

<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, Iluvatar CoreX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
vllm download-kernels  # precompiled kernels for faster startup
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)
