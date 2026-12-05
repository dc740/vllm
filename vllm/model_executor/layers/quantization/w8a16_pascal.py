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
        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix,
                self.modules_to_not_convert,
            ):
                return UnquantizedLinearMethod()
            return PascalW8A16LinearMethod(self.group_size, self.prequantized)
        return None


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
