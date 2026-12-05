# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8A16 weight-only quantization for Pascal (sm61) decode linears.

Weights are loaded in fp16 and quantized on-load to symmetric int8 with fp32
per-group scales along K. The CUDA op (`torch.ops._pascal_C.w8a16_gemm`) is a
warp-per-row streaming kernel compiled for batch sizes {1,2,4,8} only; see
csrc/pascal/w8a16_linear.md for the kernel contract and the batch-fallback
policy.
"""

from typing import Any

import torch

from vllm import _custom_ops as ops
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
from vllm.model_executor.utils import replace_parameter

# Kernel reads weights and activations as 16-byte vectors, so K is padded to
# this stride on quantization.
_W8A16_KPAD_ALIGN = 512
# The CUDA op is only compiled for these batch sizes.
_W8A16_BATCHES = (1, 2, 4, 8)


class PascalW8A16Config(QuantizationConfig):
    """On-load W8A16 (int8 weights + fp32 group scales, fp16 activations)
    for linear layers on Pascal GPUs."""

    def __init__(
        self,
        group_size: int = 16,
        modules_to_not_convert: list[str] | None = None,
    ) -> None:
        super().__init__()
        if group_size != 0 and group_size not in (16, 32, 64, 128, 256, 512):
            raise ValueError(
                "w8a16_pascal group_size must be 0 (per-row scales) or one of "
                f"16/32/64/128/256/512 so it divides the 512-aligned kpad, "
                f"got {group_size}"
            )
        self.group_size = group_size
        self.modules_to_not_convert = modules_to_not_convert or []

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
        return cls(
            group_size=cls.get_from_keys_or(config, ["group_size"], 16),
            modules_to_not_convert=cls.get_from_keys_or(
                config, ["modules_to_not_convert"], None
            ),
        )

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        # On-load method: never selected from checkpoint metadata, only via
        # `--quantization w8a16_pascal` or a checkpoint that names it.
        return "w8a16_pascal" if user_quant == "w8a16_pascal" else None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix,
                self.modules_to_not_convert,
            ):
                return UnquantizedLinearMethod()
            return PascalW8A16LinearMethod(self.group_size)
        return None


class PascalW8A16LinearMethod(LinearMethodBase):
    """Linear method with int8 weights quantized on load.

    `weight` is created as an ordinary fp16 parameter so the checkpoint loads
    normally; `process_weights_after_loading` replaces it with the int8
    payload `weight_int8` [N, kpad] and fp32 `weight_scales` [N, kpad/G]
    ([N, 1] for per-row scales).
    """

    def __init__(self, group_size: int) -> None:
        self.group_size = group_size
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
        self._fallback.create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        N, K = w.shape
        kpad = (
            (K + _W8A16_KPAD_ALIGN - 1) // _W8A16_KPAD_ALIGN
        ) * _W8A16_KPAD_ALIGN
        group = self.group_size or kpad
        n_groups = kpad // group

        w_pad = w.new_zeros(N, kpad, dtype=torch.float32)
        w_pad[:, :K] = w.float()
        wg = w_pad.view(N, n_groups, group)

        scales = wg.abs().amax(dim=2).clamp(min=1e-8) / 127.0
        q = (wg / scales.unsqueeze(2)).round().clamp(-127, 127).to(torch.int8)

        replace_parameter(layer, "weight_int8", q.view(N, kpad))
        replace_parameter(layer, "weight_scales", scales)
        # The fp16 parameter stays registered for reload; nothing reads it in
        # the fast path. The >8-token fallback dequantizes lazily into
        # `layer._w8a16_fp16_weight`.
        layer.weight.retired = True
        layer._w8a16_fp16_weight = None

    def _fp16_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        cached = getattr(layer, "_w8a16_fp16_weight", None)
        if cached is None:
            N, kpad = layer.weight_int8.shape
            group = self.group_size or kpad
            q = layer.weight_int8.float().view(N, -1, group)
            w = (q * layer.weight_scales.unsqueeze(2)).reshape(N, kpad)
            # Drop the kpad columns past K, which are zero anyway.
            K = layer.weight.shape[1]
            cached = w[:, :K].to(torch.half)
            layer._w8a16_fp16_weight = cached
        return cached

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        B = x2.shape[0]
        if B > _W8A16_BATCHES[-1]:
            # Honest fallback for prefill-sized batches: dequantize once and
            # run the fp16 path.
            return torch.nn.functional.linear(
                x, self._fp16_weight(layer).to(x.dtype), bias
            )

        B_pad = next(b for b in _W8A16_BATCHES if b >= B)
        K = x2.shape[1]
        kpad = layer.weight_int8.shape[1]
        if B_pad != B or K != kpad:
            xp = x2.new_zeros(B_pad, kpad)
            xp[:B, :K] = x2
        else:
            xp = x2

        out = torch.empty(B_pad, layer.weight_int8.shape[0], dtype=torch.float32, device=x.device)
        ops.w8a16_gemm(out, xp, layer.weight_int8, layer.weight_scales, self.group_size)
        out = out[:B]
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.to(x.dtype).reshape(*x.shape[:-1], -1)
