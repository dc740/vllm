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
from vllm.model_executor.utils import replace_parameter, retire_parameter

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
    normally; `process_weights_after_loading` creates the int8 payload
    `weight_int8` [N, kpad] and fp32 `weight_scales` [N, kpad/G] ([N, 1] for
    per-row scales), then overwrites `weight` with the dequantized fp16
    matrix used by prefill-sized batches.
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

        weight_int8 = torch.empty(N, kpad, dtype=torch.int8, device=w.device)
        scales = torch.empty(N, n_groups, dtype=torch.float32, device=w.device)

        for row0 in range(0, N, 1024):
            row1 = min(row0 + 1024, N)
            rows = row1 - row0
            w32 = w.new_zeros(rows, kpad, dtype=torch.float32)
            w32[:, :K].copy_(w[row0:row1])
            wg = w32.view(rows, n_groups, group)

            lo, hi = wg.aminmax(dim=2)
            sc = torch.maximum(lo.abs(), hi.abs()).clamp(min=1e-8) / 127.0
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

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        B = x2.shape[0]
        if B > _W8A16_BATCHES[-1]:
            # Prefill-sized batches use the dequantized fp16 weight kept in
            # the checkpoint parameter.
            return torch.nn.functional.linear(x, layer.weight.to(x.dtype), bias)

        B_pad = next(b for b in _W8A16_BATCHES if b >= B)
        K = x2.shape[1]
        kpad = layer.weight_int8.shape[1]
        if B_pad != B or K != kpad:
            xp = x2.new_zeros(B_pad, kpad)
            xp[:B, :K] = x2
        else:
            xp = x2

        out = torch.empty(
            B_pad,
            layer.weight_int8.shape[0],
            dtype=torch.float32,
            device=x.device,
        )
        ops.w8a16_gemm(
            out, xp, layer.weight_int8, layer.weight_scales, self.group_size
        )
        out = out[:B]
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.to(x.dtype).reshape(*x.shape[:-1], -1)
