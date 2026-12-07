# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8A16/W8A8 quantization for Pascal (sm61) linear layers.

Weights use symmetric int8 with fp32 per-group scales along K, either
quantized on load or loaded directly from a pre-quantized checkpoint. Small
batches (decode) run the warp-per-row streaming W8A16 kernel
(`torch.ops._pascal_C.w8a16_gemm`), compiled for batch sizes {1,2,4,8} only;
see csrc/pascal/w8a16_linear.md for its contract. Larger batches (prefill)
run the grouped W8A8 dp4a GEMM (`torch.ops._pascal_C.w8a8_prefill_gemm`)
when group_size is 64: activations are dynamically quantized per token per
64-channel group, matching the weight group granularity. The fp16 fallback
covers every remaining case (non-64 groups or non-fp16 activations).
"""

import os
from typing import Any

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    int8_w8a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    make_wna16_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.parameter import (
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    ModelWeightParameter,
)
from vllm.model_executor.utils import (
    replace_parameter,
    retire_parameter,
    set_weight_attrs,
)
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

# Kernel reads weights and activations as 16-byte vectors, so K is padded to
# this stride on quantization.
_W8A16_KPAD_ALIGN = 512
# The CUDA op is only compiled for these batch sizes.
_W8A16_BATCHES = (1, 2, 4, 8)


def _kpad(k: int) -> int:
    return (k + _W8A16_KPAD_ALIGN - 1) // _W8A16_KPAD_ALIGN * _W8A16_KPAD_ALIGN


class PascalW8A16Config(QuantizationConfig):
    """W8A16 (int8 weights + fp32 group scales, fp16 activations) for
    linear layers on Pascal GPUs, quantized either on load or offline."""

    def __init__(
        self,
        group_size: int = 16,
        modules_to_not_convert: list[str] | None = None,
        checkpoint_format: str | None = None,
        format_version: int | None = None,
        experts_only: bool = False,
        gpu_resident_experts: bool = False,
    ) -> None:
        super().__init__()
        if group_size != 0 and group_size not in (16, 32, 64, 128, 256, 512):
            raise ValueError(
                "w8a16_pascal group_size must be 0 (per-row scales) or one of "
                f"16/32/64/128/256/512 so it divides the 512-aligned kpad, "
                f"got {group_size}"
            )
        if checkpoint_format not in (None, "int8"):
            raise ValueError(
                "w8a16_pascal checkpoint_format must be 'int8', "
                f"got {checkpoint_format!r}"
            )
        self.prequantized = checkpoint_format == "int8"
        if self.prequantized and format_version != 1:
            raise ValueError(
                "w8a16_pascal int8 checkpoints must declare format_version 1, "
                f"got {format_version!r}"
            )
        self.group_size = group_size
        self.modules_to_not_convert = modules_to_not_convert or []
        self.experts_only = experts_only
        self.gpu_resident_experts = gpu_resident_experts

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "w8a16_pascal"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PascalW8A16Config":
        checkpoint_format = cls.get_from_keys_or(config, ["checkpoint_format"], None)
        result = cls(
            group_size=cls.get_from_keys_or(config, ["group_size"], 16),
            modules_to_not_convert=cls.get_from_keys_or(
                config, ["modules_to_not_convert"], None
            ),
            checkpoint_format=checkpoint_format,
            format_version=cls.get_from_keys_or(config, ["format_version"], None),
            experts_only=cls.get_from_keys_or(config, ["experts_only"], False),
            gpu_resident_experts=cls.get_from_keys_or(
                config, ["gpu_resident_experts"], False
            ),
        )
        if result.prequantized:
            fixed_fields = {
                "kpad_align": _W8A16_KPAD_ALIGN,
                "weight_dtype": "int8",
                "scale_dtype": "float32",
                "activation_dtype": "float16",
                "symmetric": True,
                "layout": "row_major_n_kpad",
            }
            missing = [key for key in fixed_fields if key not in config]
            mismatches = {
                key: (config.get(key), expected)
                for key, expected in fixed_fields.items()
                if key in config and config[key] != expected
            }
            if missing or mismatches:
                raise ValueError(
                    "unsupported w8a16_pascal checkpoint metadata: "
                    f"missing={missing}, mismatches={mismatches}"
                )
        return result

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            if self.prequantized:
                raise NotImplementedError(
                    "w8a16_pascal pre-quantized checkpoints do not cover MoE experts yet"
                )
            if is_layer_skipped(prefix, self.modules_to_not_convert):
                return None
            return PascalW8A16MoEMethod(
                layer.moe_config, self.group_size, self.gpu_resident_experts
            )
        if isinstance(layer, LinearBase):
            if self.experts_only or is_layer_skipped(
                prefix,
                self.modules_to_not_convert,
            ):
                return UnquantizedLinearMethod()
            return PascalW8A16LinearMethod(self.group_size, self.prequantized)
        return None


class PascalW8A16Experts(TritonWNA16Experts):
    """Decode-specific grouped W8A16 expert kernel for small token batches.

    The CUDA path consumes the same uint8(q+128) expert layout as the Triton
    WNA16 fallback. It uses block-size-one routing metadata, so a batch-one
    token never pays a 16-row GEMM tile. Weight rows are streamed once per
    contiguous expert group and shared by all routes in that group.
    """

    @staticmethod
    def _rows_per_warp(padded_batch: int) -> int:
        return 1

    def _use_pascal_decode(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: MoEActivation,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
    ) -> bool:
        if (
            hidden_states.size(0) == 0
            or hidden_states.size(0) > _W8A16_BATCHES[-1]
            or hidden_states.dtype != torch.half
            or not hidden_states.is_contiguous()
            or activation != MoEActivation.SILU
            or self.activation_config.clamp_limit is not None
            or a1q_scale is not None
            or a2_scale is not None
            or not self.quant_config.use_int8_w8a16
            or self.w1_zp is not None
            or self.w2_zp is not None
            or self.w1_bias is not None
            or self.w2_bias is not None
            or self.block_shape is None
            or self.block_shape[0] != 0
        ):
            return False
        group = self.block_shape[1]
        return (
            w1.dtype == torch.uint8
            and w2.dtype == torch.uint8
            and w1.is_contiguous()
            and w2.is_contiguous()
            and self.w1_scale is not None
            and self.w2_scale is not None
            and self.w1_scale.dtype == torch.float32
            and self.w2_scale.dtype == torch.float32
            and self.w1_scale.is_contiguous()
            and self.w2_scale.is_contiguous()
            and topk_weights.dtype == torch.float32
            and topk_weights.is_contiguous()
            and group % 16 == 0
            and w1.size(2) % group == 0
            and w2.size(2) % group == 0
            and w1.size(2) % 16 == 0
            and w2.size(2) % 16 == 0
            and self.w1_scale.shape == (*w1.shape[:2], w1.size(2) // group)
            and self.w2_scale.shape == (*w2.shape[:2], w2.size(2) // group)
        )

    def _use_pascal_prefill(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: MoEActivation,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
    ) -> bool:
        # The Triton WNA16 fallback pads every expert's routes to a 64-row
        # tile; at ~8 tokens/expert that is ~8x wasted fp32 work. The dp4a
        # path quantizes activations per token per 64-group, so it needs the
        # weight group granularity to be exactly 64 as well.
        if hidden_states.size(0) <= _W8A16_BATCHES[-1]:
            return False
        if not self._use_pascal_decode(
            hidden_states[:1],
            w1,
            w2,
            topk_weights,
            activation,
            a1q_scale,
            a2_scale,
        ):
            return False
        return (
            self.block_shape[1] == 64
            and hidden_states.size(1) % 64 == 0
            and w1.size(2) % 64 == 0
            and w2.size(2) % 64 == 0
            and os.getenv("VLLM_PASCAL_MOE_PREFILL_W8A8", "1") == "1"
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta,
        apply_router_weight_on_input: bool,
    ):
        if self._use_pascal_prefill(
            hidden_states,
            w1,
            w2,
            topk_weights,
            activation,
            a1q_scale,
            a2_scale,
        ):
            return self._apply_pascal_prefill(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                workspace13,
                workspace2,
                apply_router_weight_on_input,
            )

        if not self._use_pascal_decode(
            hidden_states,
            w1,
            w2,
            topk_weights,
            activation,
            a1q_scale,
            a2_scale,
        ):
            return super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )

        E, num_tokens, N, K, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = E
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        group = self.block_shape[1]
        padded_batch = next(b for b in _W8A16_BATCHES if b >= num_tokens)
        rows_per_warp = self._rows_per_warp(padded_batch)

        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, activation_out_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        num_align_experts = w1.shape[0] if expert_map is None else global_num_experts
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, 1, num_align_experts, expert_map
        )

        ops.w8a16_moe_gemv(
            intermediate_cache1.view(-1, N),
            hidden_states,
            w1,
            self.w1_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            None,
            top_k_num,
            group,
            padded_batch,
            rows_per_warp,
        )
        self.activation(
            activation, intermediate_cache2, intermediate_cache1.view(-1, N)
        )
        ops.w8a16_moe_gemv(
            intermediate_cache3.view(-1, K),
            intermediate_cache2,
            w2,
            self.w2_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            None if apply_router_weight_on_input else topk_weights,
            1,
            group,
            padded_batch,
            rows_per_warp,
        )
        self.moe_sum(intermediate_cache3, output)

    def _apply_pascal_prefill(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        apply_router_weight_on_input: bool,
    ):
        # Same buffer layout as the Triton path: route-major intermediates
        # reduced by moe_sum. BM=16 caps per-expert padding at 16 rows.
        E, num_tokens, N, K, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = E
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, activation_out_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        num_align_experts = w1.shape[0] if expert_map is None else global_num_experts
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, 16, num_align_experts, expert_map
        )

        ops.w8a8_moe_prefill_gemm(
            intermediate_cache1.view(-1, N),
            hidden_states,
            w1,
            self.w1_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            None,
            top_k_num,
        )
        self.activation(
            activation, intermediate_cache2, intermediate_cache1.view(-1, N)
        )
        ops.w8a8_moe_prefill_gemm(
            intermediate_cache3.view(-1, K),
            intermediate_cache2,
            w2,
            self.w2_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            None if apply_router_weight_on_input else topk_weights,
            1,
        )
        self.moe_sum(intermediate_cache3, output)


class PascalW8A16MoEMethod(UnquantizedFusedMoEMethod):
    """On-load symmetric int8 quantization for routed experts.

    The Triton WNA16 kernel consumes uint8 values biased by 128. Keeping the
    weights in that form halves UVA PCIe traffic on Pascal; unlike the linear
    W8A16 path, activations stay fp16 because decode is weight-bandwidth-bound.
    """

    def __init__(self, moe, group_size: int, gpu_resident: bool = False) -> None:
        super().__init__(moe)
        if group_size <= 0:
            raise ValueError("w8a16_pascal MoE requires grouped scales")
        self.group_size = group_size
        self.experts_cls = PascalW8A16Experts
        self.gpu_resident = gpu_resident

    def _runtime_tensor(
        self, cpu_tensor: torch.Tensor, source: torch.Tensor, use_uva: bool
    ) -> torch.Tensor:
        if use_uva and not self.gpu_resident:
            tensor = get_accelerator_view_from_cpu_tensor(cpu_tensor)
            tensor._vllm_is_uva_offloaded = True
            return tensor
        tensor = cpu_tensor.to(source.device)
        if use_uva:
            # The source was offloaded, so the loader's device context would
            # re-offload this replacement after processing; keep it resident.
            tensor._vllm_keep_device_resident = True
        return tensor

    def _quantize_weight(
        self, weight: torch.Tensor, use_uva: bool, chunk_experts: int = 16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if weight.ndim != 3:
            raise ValueError(f"expert weight must be 3D, got {weight.shape}")
        num_experts, rows, k = weight.shape
        group = self.group_size
        if k % group:
            raise ValueError(
                f"w8a16_pascal MoE K={k} is not divisible by group_size={group}"
            )
        qweight_cpu = torch.empty(
            num_experts, rows, k, dtype=torch.uint8, pin_memory=True
        )
        scales_cpu = torch.empty(
            num_experts, rows, k // group, dtype=torch.float32, pin_memory=True
        )
        for expert0 in range(0, num_experts, chunk_experts):
            expert1 = min(expert0 + chunk_experts, num_experts)
            w32 = weight[expert0:expert1].float()
            wg = w32.view(expert1 - expert0, rows, k // group, group)
            lo, hi = wg.aminmax(dim=3)
            scales = torch.maximum(lo.abs(), hi.abs()).clamp(min=1e-8) * (1.0 / 127.0)
            q = (wg / scales.unsqueeze(3)).round().clamp(-127, 127)
            qweight_cpu[expert0:expert1].copy_(
                (q + 128).to(torch.uint8).view(expert1 - expert0, rows, k)
            )
            scales_cpu[expert0:expert1].copy_(scales)
        return (
            self._runtime_tensor(qweight_cpu, weight, use_uva),
            self._runtime_tensor(scales_cpu, weight, use_uva),
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        w13, w13_scales = self._quantize_weight(
            layer.w13_weight.data,
            getattr(layer.w13_weight, "_vllm_is_uva_offloaded", False),
        )
        w2, w2_scales = self._quantize_weight(
            layer.w2_weight.data,
            getattr(layer.w2_weight, "_vllm_is_uva_offloaded", False),
        )
        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w13_scales", w13_scales)
        replace_parameter(layer, "w2_scales", w2_scales)

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_wna16_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            backend=WNA16MoEBackend.TRITON,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return int8_w8a16_moe_quant_config(
            w1_scale=layer.w13_scales,
            w2_scale=layer.w2_scales,
            block_shape=[0, self.group_size],
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


class PascalW8A16LinearMethod(LinearMethodBase):
    """Linear method using int8 weights and fp32 group scales.

    On-load mode creates an ordinary fp16 `weight`, quantizes it after
    loading, and keeps its dequantized value for prefill-sized batches.
    Pre-quantized mode creates only `weight_int8` [N, kpad] and
    `weight_scales` [N, kpad/G] ([N, 1] for per-row scales); prefill-sized
    batches dequantize the weight lazily instead.
    """

    def __init__(self, group_size: int, prequantized: bool = False) -> None:
        self.group_size = group_size
        self.prequantized = prequantized
        self._fallback = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if not self.prequantized:
            self._fallback.create_weights(
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )
            return

        if (
            input_size != input_size_per_partition
            and input_size_per_partition % _W8A16_KPAD_ALIGN != 0
        ):
            raise ValueError(
                "pre-quantized w8a16_pascal row-parallel weights require every "
                "TP input shard to be 512-aligned; use TP=1 or on-load "
                "quantization for this shape"
            )

        weight_loader = extra_weight_attrs.pop("weight_loader")

        def checked_loader(dtype):
            def load(param, loaded_weight, *args):
                if loaded_weight.dtype != dtype:
                    raise ValueError(
                        f"w8a16_pascal checkpoint tensor dtype "
                        f"{loaded_weight.dtype} does not match required {dtype}"
                    )
                return weight_loader(param, loaded_weight, *args)

            return load

        output_size_per_partition = sum(output_partition_sizes)
        kpad = _kpad(input_size_per_partition)
        group = self.group_size or kpad
        n_groups = kpad // group

        weight_int8 = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                kpad,
                dtype=torch.int8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=checked_loader(torch.int8),
        )
        scale_data = torch.empty(
            output_size_per_partition,
            n_groups,
            dtype=torch.float32,
        )
        scale_args = {
            "data": scale_data,
            "output_dim": 0,
            "weight_loader": checked_loader(torch.float32),
        }
        if self.group_size == 0:
            # A row scale is replicated on row-parallel ranks.
            weight_scales = ChannelQuantScaleParameter(**scale_args)
        else:
            weight_scales = GroupQuantScaleParameter(input_dim=1, **scale_args)

        layer.register_parameter("weight_int8", weight_int8)
        layer.register_parameter("weight_scales", weight_scales)
        set_weight_attrs(weight_int8, extra_weight_attrs)
        set_weight_attrs(weight_scales, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.prequantized:
            kpad = _kpad(layer.input_size_per_partition)
            group = self.group_size or kpad
            expected_q_shape = (layer.output_size_per_partition, kpad)
            expected_s_shape = (layer.output_size_per_partition, kpad // group)
            if tuple(layer.weight_int8.shape) != expected_q_shape:
                raise ValueError(
                    f"w8a16_pascal weight_int8 shape {tuple(layer.weight_int8.shape)} "
                    f"does not match expected {expected_q_shape}"
                )
            if tuple(layer.weight_scales.shape) != expected_s_shape:
                raise ValueError(
                    f"w8a16_pascal weight_scales shape "
                    f"{tuple(layer.weight_scales.shape)} does not match expected "
                    f"{expected_s_shape}"
                )
            if layer.weight_int8.dtype != torch.int8:
                raise ValueError("w8a16_pascal weight_int8 must be int8")
            if layer.weight_scales.dtype != torch.float32:
                raise ValueError("w8a16_pascal weight_scales must be fp32")
            return

        w = layer.weight.data
        N, K = w.shape
        kpad = _kpad(K)
        group = self.group_size or kpad
        n_groups = kpad // group

        weight_int8 = torch.empty(N, kpad, dtype=torch.int8, device=w.device)
        scales = torch.empty(N, n_groups, dtype=torch.float32, device=w.device)

        for row0 in range(0, N, 1024):
            row1 = min(row0 + 1024, N)
            rows = row1 - row0
            w32 = w.new_zeros(rows, kpad, dtype=torch.float32)
            w32[:, :K].copy_(w[row0:row1])
            wg = w32.view(rows, n_groups, group)

            lo, hi = wg.aminmax(dim=2)
            sc = torch.maximum(lo.abs(), hi.abs()).clamp(min=1e-8) * (1.0 / 127.0)
            q = (wg / sc.unsqueeze(2)).round().clamp(-127, 127)
            weight_int8[row0:row1].copy_(q.view(rows, kpad))
            scales[row0:row1].copy_(sc)

            # Keep a dequantized fp16 copy in the checkpoint parameter for
            # prefill-sized batches. Reloading overwrites it before this reruns.
            wg.copy_(q.mul_(sc.unsqueeze(2)))
            w[row0:row1].copy_(wg.view(rows, kpad)[:, :K])

        replace_parameter(layer, "weight_int8", weight_int8)
        replace_parameter(layer, "weight_scales", scales)
        retire_parameter(layer, "weight")
        if self.group_size == 64 and w.device.type != "cpu":
            # Every runtime path reads the int8 tensors for group64 (decode
            # GEMV or the dp4a prefill kernel), and the fp16 copy is only an
            # exact dequantization of them, so its memory is dead weight.
            del layer._parameters["weight"]

    def _dequantize_weight(
        self, layer: torch.nn.Module, dtype: torch.dtype
    ) -> torch.Tensor:
        q = layer.weight_int8
        group = self.group_size or q.shape[1]
        qg = q.view(q.shape[0], q.shape[1] // group, group)
        out = torch.empty_like(q, dtype=dtype)
        torch.mul(
            qg,
            layer.weight_scales.unsqueeze(2),
            out=out.view(qg.shape),
        )
        return out

    def _apply_w8a8_prefill(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        x2: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # The dp4a kernel handles any K <= kpad (the quantizer zero-fills the
        # padding channels), any M, and applies an fp16 bias in its epilogue.
        # A non-fp16 bias (none of the supported models produce one) is added
        # in Python instead.
        xp = x2.contiguous()
        out = torch.empty(
            xp.shape[0],
            layer.weight_int8.shape[0],
            dtype=torch.half,
            device=x.device,
        )
        epilogue_bias = bias if (bias is not None and bias.dtype == torch.half) else None
        ops.w8a8_prefill_gemm(
            out, xp, layer.weight_int8, layer.weight_scales, epilogue_bias
        )
        if bias is not None and epilogue_bias is None:
            out = out + bias.to(out.dtype)
        return out.reshape(*x.shape[:-1], -1)

    def _apply_prefill_fallback(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        weight = getattr(layer, "weight", None)
        if weight is not None:
            return torch.nn.functional.linear(x, weight.to(x.dtype), bias)

        x2 = x.reshape(-1, x.shape[-1])
        K = x2.shape[1]
        kpad = layer.weight_int8.shape[1]
        if K != kpad:
            xp = x2.new_zeros(x2.shape[0], kpad)
            xp[:, :K] = x2
        else:
            xp = x2
        weight = self._dequantize_weight(layer, x.dtype)
        out = torch.nn.functional.linear(xp, weight, bias)
        return out.reshape(*x.shape[:-1], -1)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        B = x2.shape[0]
        if B > _W8A16_BATCHES[-1]:
            if self.group_size == 64 and x.dtype == torch.half:
                return self._apply_w8a8_prefill(layer, x, x2, bias)
            return self._apply_prefill_fallback(layer, x, bias)

        B_pad = next(b for b in _W8A16_BATCHES if b >= B)
        K = x2.shape[1]
        kpad = layer.weight_int8.shape[1]
        if B_pad != B or K != kpad:
            xp = x2.new_zeros(B_pad, kpad)
            xp[:B, :K] = x2
        else:
            xp = x2

        out_dtype = torch.float32 if bias is not None else x.dtype
        out = torch.empty(
            B_pad,
            layer.weight_int8.shape[0],
            dtype=out_dtype,
            device=x.device,
        )
        ops.w8a16_gemm(
            out, xp, layer.weight_int8, layer.weight_scales, self.group_size
        )
        out = out[:B]
        if bias is not None:
            return (out + bias.to(out.dtype)).to(x.dtype).reshape(
                *x.shape[:-1], -1
            )
        return out.reshape(*x.shape[:-1], -1)
