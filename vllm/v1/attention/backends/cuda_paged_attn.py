# SPDX-License-Identifier: Apache-2.0
"""Paged attention backend for pre-Volta NVIDIA GPUs.

The flash-attention backends used by default on newer NVIDIA GPUs do not have
Pascal kernels. This backend keeps the vLLM paged-cache layout and uses the
stride-aware Triton prefill/decode implementation, which is the conservative
fallback path for sm60/sm61.
"""

from dataclasses import dataclass, replace
from typing import ClassVar

import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.platforms.interface import DeviceCapability
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.ops.chunked_prefill_paged_decode import (
    chunked_prefill_paged_decode,
    has_native_kv_cache_layout,
)
from vllm.v1.attention.ops.paged_attn import PagedAttention
from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

logger = init_logger(__name__)

_PARTITION_SIZE = 512


@dataclass
class CudaPagedAttentionMetadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    causal: bool = True
    num_decodes: int = 0
    num_decode_tokens: int = 0
    max_nondecode_query_len: int = 1


class CudaPagedAttentionMetadataBuilder(
    AttentionMetadataBuilder[CudaPagedAttentionMetadata]
):
    # Pascal cannot use CUDA graphs, but declaring support is harmless when
    # graphs are disabled; keeping this conservative also permits piecewise
    # capture if a future runtime explicitly enables it on newer GPUs.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> CudaPagedAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        attn_metadata.seq_lens.fill_(1)
        common_attn_metadata.query_start_loc.zero_()
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> CudaPagedAttentionMetadata:
        query_lens = (
            common_attn_metadata.query_start_loc_cpu[1:]
            - common_attn_metadata.query_start_loc_cpu[:-1]
        )
        num_decodes = 0
        while num_decodes < len(query_lens) and int(query_lens[num_decodes]) == 1:
            num_decodes += 1
        nondecode_lens = query_lens[num_decodes:]
        max_nondecode_query_len = (
            int(nondecode_lens.max()) if len(nondecode_lens) else 1
        )
        return CudaPagedAttentionMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            query_start_loc=common_attn_metadata.query_start_loc,
            max_seq_len=common_attn_metadata.max_seq_len,
            seq_lens=common_attn_metadata.seq_lens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            causal=common_attn_metadata.causal,
            num_decodes=num_decodes,
            num_decode_tokens=num_decodes,
            max_nondecode_query_len=max_nondecode_query_len,
        )


class CudaPagedAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
    ]

    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # Exact sizes let the core split oversized hybrid pages into native
        # kernel blocks. MultipleOf(16) would accept a 576-token page whole
        # and force decode onto the much slower generic Triton path.
        return [8, 16, 32]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 16

    @staticmethod
    def get_name() -> str:
        return "CUDA_PAGED_ATTN"

    @staticmethod
    def get_impl_cls() -> type["CudaPagedAttentionImpl"]:
        return CudaPagedAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["CudaPagedAttentionMetadataBuilder"]:
        return CudaPagedAttentionMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [32, 64, 80, 96, 112, 120, 128, 160, 192, 224, 256]

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        # This backend uses the legacy K/V-plane layout rather than the
        # blocks-first layout expected by current KV connectors.
        return False

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
        )

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(6, 0)

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Publish K and V as separate head groups for the paged layout."""
        if spec.state_content_bytes is not None:
            return spec
        assert spec.head_size == spec.head_size_v, (
            "CudaPagedAttention requires symmetric K/V head sizes."
        )
        return replace(
            spec,
            num_head_slots=2,
            state_content_bytes=spec.num_kv_heads
            * spec.head_size
            * get_dtype_size(spec.dtype),
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LHBNC, KVCacheLayout.LBHNC)


class CudaPagedAttentionImpl(AttentionImpl):
    def fused_output_quant_supported(self, quant_key: QuantKey):
        return False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.attn_type = attn_type
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = 0 if logits_soft_cap is None else logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.sinks = sinks
        if sinks is not None:
            assert sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                f"heads in the layer. Sinks shape: {sinks.shape}, "
                f"num_heads: {num_heads}."
            )

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: CudaPagedAttentionMetadata,
    ) -> torch.Tensor:
        if self.kv_cache_dtype.startswith("fp8"):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )
        context_attention_fwd(
            q=query,
            k=key,
            v=value,
            o=output,
            b_start_loc=attn_metadata.query_start_loc,
            b_seq_len=attn_metadata.seq_lens,
            max_input_len=attn_metadata.max_query_len,
            is_causal=False,
            softmax_scale=self.scale,
            sliding_window_q=self.sliding_window[0],
            sliding_window_k=self.sliding_window[1],
            sinks=self.sinks,
        )
        return output

    def _run_cuda_decode_attention(
        self,
        output: torch.Tensor,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attn_metadata: CudaPagedAttentionMetadata,
        layer: AttentionLayer,
    ) -> None:
        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens
        if num_decodes == 0 or num_decode_tokens == 0:
            return
        block_size = value_cache.shape[3]
        max_seq_len = attn_metadata.max_seq_len
        block_tables = attn_metadata.block_table[:num_decodes].to(torch.int32)
        seq_lens = attn_metadata.seq_lens[:num_decodes].to(torch.int32)
        decode_query = query[:num_decode_tokens].contiguous()
        decode_output = output[:num_decode_tokens]

        max_num_partitions = (max_seq_len + _PARTITION_SIZE - 1) // _PARTITION_SIZE
        use_v1 = max_seq_len <= 8192 and max_num_partitions == 1
        if use_v1:
            ops.paged_attention_v1(
                decode_output,
                decode_query,
                key_cache,
                value_cache,
                self.num_kv_heads,
                self.scale,
                block_tables,
                seq_lens,
                block_size,
                max_seq_len,
                self.alibi_slopes,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )
        else:
            exp_sums = torch.empty(
                num_decodes,
                self.num_heads,
                max_num_partitions,
                dtype=torch.float32,
                device=output.device,
            )
            max_logits = torch.empty_like(exp_sums)
            tmp_out = torch.empty(
                num_decodes,
                self.num_heads,
                max_num_partitions,
                self.head_size,
                dtype=torch.float32,
                device=output.device,
            )
            ops.paged_attention_v2(
                decode_output,
                exp_sums,
                max_logits,
                tmp_out,
                decode_query,
                key_cache,
                value_cache,
                self.num_kv_heads,
                self.scale,
                block_tables,
                seq_lens,
                block_size,
                max_seq_len,
                self.alibi_slopes,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: CudaPagedAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not supported"
            )
        if output_scale is not None:
            raise NotImplementedError("fused output quantization is not supported")
        if attn_metadata is None:
            return output.fill_(0)

        num_actual_tokens = attn_metadata.num_actual_tokens
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
            )

        key_cache, value_cache = PagedAttention.split_kv_cache(
            kv_cache.transpose(0, 1), self.num_kv_heads, self.head_size
        )
        num_decode_tokens = 0
        can_use_cuda_decode = (
            isinstance(attn_metadata.causal, bool)
            and attn_metadata.causal
            and self.sliding_window[0] < 0
            and self.sinks is None
            and self.logits_soft_cap == 0
            and self.kv_cache_dtype in ("auto", "float16")
            and query.dtype in (torch.float16, torch.float32)
            and value_cache.shape[3] in (8, 16, 32)
        )
        if can_use_cuda_decode:
            self._run_cuda_decode_attention(
                output, query, key_cache, value_cache, attn_metadata, layer
            )
            num_decode_tokens = attn_metadata.num_decode_tokens

        if num_decode_tokens < num_actual_tokens:
            if num_decode_tokens:
                num_decodes = attn_metadata.num_decodes
                query_start_loc = (
                    attn_metadata.query_start_loc[num_decodes:] - num_decode_tokens
                )
                block_table = attn_metadata.block_table[num_decodes:]
                seq_lens = attn_metadata.seq_lens[num_decodes:]
                max_query_len = attn_metadata.max_nondecode_query_len
            else:
                query_start_loc = attn_metadata.query_start_loc
                block_table = attn_metadata.block_table
                seq_lens = attn_metadata.seq_lens
                max_query_len = attn_metadata.max_query_len
            chunked_prefill_paged_decode(
                query=query[num_decode_tokens:num_actual_tokens],
                key=(
                    key[num_decode_tokens:num_actual_tokens]
                    if key is not None
                    else None
                ),
                value=(
                    value[num_decode_tokens:num_actual_tokens]
                    if value is not None
                    else None
                ),
                output=output[num_decode_tokens:num_actual_tokens],
                kv_cache_dtype=self.kv_cache_dtype,
                key_cache=key_cache,
                value_cache=value_cache,
                block_table=block_table,
                query_start_loc=query_start_loc,
                seq_lens=seq_lens,
                max_seq_len=attn_metadata.max_seq_len,
                max_query_len=max_query_len,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
                alibi_slopes=self.alibi_slopes,
                sliding_window=1 + self.sliding_window[0],
                sm_scale=self.scale,
                output_scale=output_scale,
                sinks=self.sinks,
                causal=attn_metadata.causal,
            )
        return output

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return
        key_cache, value_cache = PagedAttention.split_kv_cache(
            kv_cache.transpose(0, 1), self.num_kv_heads, self.head_size
        )
        block_size = value_cache.shape[3]
        if block_size in (16, 32) and has_native_kv_cache_layout(
            key_cache, value_cache
        ):
            PagedAttention.write_to_paged_cache(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
                False,
            )
        else:
            triton_reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
                0,
            )
