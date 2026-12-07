<!-- vllm-pascal-fork-branch-doc:start -->
# Pascal vLLM fork — branch `pascal-production`

**Purpose.** Production endpoint for the dense/hybrid Qwen3.5-4B Pascal line. It
combines the sm61 base, W8A16 decode, pre-quantized checkpoints, W8A8 dp4a prefill,
and the CUDA GDN decode recurrence.

**Lineage position.** Merge point after `prefill-int8-gemm` and
`pascal-gdn-integration`, and the immediate base for `qwen4-port`. Main line:
`pascal-sm61` → `w8a16-linear-prototype` → `w8a16-prequantized-checkpoint` → `prefill-int8-gemm` → `pascal-production` → `qwen4-port` → `qwen4-moe-int8` → `qwen4-decode-opt` → `qwen4-moe-prefill` → `qwen4-moe-prefill-qsa` → `pp3-stream-fix` → `qwen4-pp3-production`.

## Validated Qwen3.5-4B results

Hardware: Tesla P40 (Pascal, sm61). Model class: Qwen3.5-4B dense/hybrid,
fp16 activations, `CUDA_PAGED_ATTN`, pre-quantized group-64 `w8a16_pascal` weights.

### Throughput and memory

| metric | fp16 baseline | quantized Pascal stack |
|---|---:|---:|
| prefill at 2k | 663 tok/s | 1042 tok/s |
| prefill at 8k | 530 tok/s | 924 tok/s |
| prefill at 32k | 435 tok/s | 699 tok/s |
| decode at 8k | 25.6 tok/s | 39.0 tok/s |
| model weight memory | 12.7GB | 5.3GB |

The prefill improvement is 1.57-1.74x from W8A8 dp4a. TP2 adds a further
1.83-1.86x prefill scaling in the validated configuration. Decode improvement is
from W8A16 weight streaming. The hybrid decode line improved from 3.0 to 28.5
tok/s at 32k after the kernel-block/hybrid decode and quantization fixes.

### Context and quality

- The quantized model reaches 262144 tokens of context in the validated memory
  envelope; the fp16 configuration runs out of memory at 131072.
- Teacher-forced quality evaluation shows no significant regression.
- Strict long-context retrieval is 9/9 at 262k, token-identical to fp16 in the
  validated gate.

## Negative results worth keeping

- Manual CUDA graphs were measured and rejected for the early dense fp16 eager
  path: non-kernel time was only 0.24-0.36 ms per decode step, or 0.27-0.73%.
  That result does not invalidate graphs for the later host-bound int8 Qwen4
  workload; it means graphs were not the right optimization for this saturated
  dense fp16 serving shape.
- GDN prefill scan integration was not productionized: the workspace is linear in
  prompt length and needs a streaming/fused rework. Only decode recurrence is
  replaced here.

## Limitations

- This is not the Qwen4 MoE branch; routed-expert quantization and QSA arrive in
  the Qwen4 lineage.
- W8A8 prefill requires group64 and fp16 activations. Other group sizes/dtypes
  use the fp16 fallback.
- GDN prefill, speculative decode, and mixed-step decode rows remain on their
  existing Triton paths.
- bf16 is rejected by the Pascal quantization config rather than silently cast.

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
