# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only int8 GEMM for ML5's GDN projections on pre-tensor-core NVIDIA GPUs.

The BF16 `wqkv_gate` and `o_proj` weights of linear-attention blocks are
quantized to symmetric int8 with one fp32 scale per group of `group_size`
consecutive K elements while loading, halving their HBM footprint and the
bytes a decode step reads. The Triton kernel dequantizes inside the GEMM
loop and accumulates in fp32, so no full-precision copy is ever
materialized; both operands are widened to fp32 because Pascal lowers
`tl.dot` to fp32 FMAs either way.
"""

import torch

import vllm.envs as envs
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.model_loader.reload.layerwise import (
    initialize_online_processing,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

_W8A16_GROUP_SIZE = 16


def _pascal_w8a16_gdn_enabled() -> bool:
    return (
        envs.VLLM_PASCAL_W8A16_GDN
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(60)
    )


@triton.jit
def _w8a16_gemm_kernel(
    a_ptr,
    b_ptr,
    s_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_sn,
    stride_sg,
    stride_cm,
    stride_cn,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """C[M, N] = A[M, K] @ dequant(B)[N, K]^T with in-tile int8 dequantization.

    B is int8 (N, K) row-major, scales fp32 (N, K // GROUP_SIZE). A may be
    fp16 or bf16; the fp32 accumulator is stored in C's dtype.
    """
    tl.static_assert(BLOCK_K % GROUP_SIZE == 0)
    SCALE_GROUPS: tl.constexpr = BLOCK_K // GROUP_SIZE

    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    offs_sg = tl.arange(0, SCALE_GROUPS)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk
    s_ptrs = s_ptr + offs_n[:, None] * stride_sn + offs_sg[None, :] * stride_sg

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        remaining_k = K - k * BLOCK_K
        a = tl.load(
            a_ptrs,
            mask=m_mask[:, None] & (offs_k[None, :] < remaining_k),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=n_mask[:, None] & (offs_k[None, :] < remaining_k),
            other=0,
        ).to(tl.float32)
        scale = tl.load(
            s_ptrs,
            mask=n_mask[:, None]
            & (offs_sg[None, :] < tl.cdiv(remaining_k, GROUP_SIZE)),
            other=0.0,
        )
        scale_bytes = tl.reshape(
            tl.broadcast_to(
                scale[:, :, None],
                (BLOCK_N, SCALE_GROUPS, GROUP_SIZE),
            ),
            (BLOCK_N, BLOCK_K),
        )
        w = (b * scale_bytes).T

        accumulator = tl.dot(a.to(tl.float32), w, acc=accumulator)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        s_ptrs += SCALE_GROUPS * stride_sg

    c = accumulator.to(c_ptr.type.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _w8a16_gemv_kernel(
    a_ptr,
    b_ptr,
    s_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_sn,
    stride_sg,
    stride_cm,
    stride_cn,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-row C[1, N] = A[1, K] @ dequant(B)[N, K]^T, reduction-scheduled.

    `tl.dot` pads the token dimension to 16 rows of fp32 FFMAs, which is
    16x wasted work for the single-token decode shape and leaves the kernel
    overhead-bound on Pascal. The multiply-sum reduction streams the int8
    weight close to HBM bandwidth instead: the decode critical path is the
    weight bytes, not the arithmetic.
    """
    tl.static_assert(BLOCK_K % GROUP_SIZE == 0)
    SCALE_GROUPS: tl.constexpr = BLOCK_K // GROUP_SIZE

    pid_n = tl.program_id(axis=0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_sg = tl.arange(0, SCALE_GROUPS)
    n_mask = offs_n < N

    a_ptrs = a_ptr + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk
    s_ptrs = s_ptr + offs_n[:, None] * stride_sn + offs_sg[None, :] * stride_sg

    accumulator = tl.zeros((1, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        remaining_k = K - k * BLOCK_K
        k_mask = offs_k[None, :] < remaining_k
        a = tl.load(a_ptrs, mask=k_mask, other=0.0).to(tl.float32)
        b = tl.load(
            b_ptrs,
            mask=n_mask[:, None] & k_mask,
            other=0,
        ).to(tl.float32)
        n_groups = tl.cdiv(remaining_k, GROUP_SIZE)
        scale = tl.load(
            s_ptrs,
            mask=n_mask[:, None] & (offs_sg[None, :] < n_groups),
            other=0.0,
        )
        scale_bytes = tl.reshape(
            tl.broadcast_to(
                scale[:, :, None],
                (BLOCK_N, SCALE_GROUPS, GROUP_SIZE),
            ),
            (BLOCK_N, BLOCK_K),
        )
        w = b * scale_bytes

        accumulator += tl.sum(a[:, None, :] * w[None, :, :], axis=2)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        s_ptrs += SCALE_GROUPS * stride_sg

    c = accumulator.to(c_ptr.type.element_ty)
    c_ptrs = c_ptr + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=n_mask[None, :])


def _w8a16_config(num_tokens: int) -> dict[str, int]:
    """Conservative sm61 tiles, mirroring the Pascal MXFP4 experts: fp32
    operand tiles must fit Pascal's small shared-memory budget."""
    if num_tokens <= 32:
        block_m = 16
    elif num_tokens <= 128:
        block_m = 32
    else:
        block_m = 64
    return {
        "BLOCK_M": block_m,
        "BLOCK_N": 32 if num_tokens == 1 else 64,
        "BLOCK_K": 32,
        "num_warps": 4,
        "num_stages": 3 if block_m <= 32 else 2,
    }


def w8a16_gemm(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """`x @ dequant(weight_int8)^T` for 2-D `x`, in `x`'s dtype."""
    assert x.dim() == 2 and weight_int8.dim() == 2
    assert weight_int8.dtype == torch.int8 and weight_scales.dtype == torch.float32
    assert x.size(1) == weight_int8.size(1)
    assert weight_scales.size(0) == weight_int8.size(0)
    assert weight_scales.size(1) * group_size == weight_int8.size(1)
    assert weight_int8.stride(-1) == 1 and weight_scales.stride(-1) == 1

    x2 = x if x.is_contiguous() else x.contiguous()
    M, K = x2.shape
    N = weight_int8.size(0)
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    if M == 0:
        return out

    if M == 1:
        # Single-token decode: the reduction-scheduled GEMV streams the int8
        # weight near HBM bandwidth (sm61 P40: ~250 of ~290 GB/s).
        _w8a16_gemv_kernel[(cdiv(N, 16),)](
            x2,
            weight_int8,
            weight_scales,
            out,
            M,
            N,
            K,
            x2.stride(0),
            x2.stride(1),
            weight_int8.stride(0),
            weight_int8.stride(1),
            weight_scales.stride(0),
            weight_scales.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_N=16,
            BLOCK_K=512,
            num_warps=4,
            num_stages=2,
        )
        return out

    config = _w8a16_config(M)
    grid = (
        cdiv(M, config["BLOCK_M"]),
        cdiv(N, config["BLOCK_N"]),
    )
    _w8a16_gemm_kernel[grid](
        x2,
        weight_int8,
        weight_scales,
        out,
        M,
        N,
        K,
        x2.stride(0),
        x2.stride(1),
        weight_int8.stride(0),
        weight_int8.stride(1),
        weight_scales.stride(0),
        weight_scales.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=config["BLOCK_M"],
        BLOCK_N=config["BLOCK_N"],
        BLOCK_K=config["BLOCK_K"],
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
    return out


@torch.no_grad()
def quantize_int8_groupwise(
    weight: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 quantization of `weight` [N, K] rows in fp32 scales.

    Returns int8 [N, K] codes and fp32 [N, K // group_size] scales, the
    layout `_w8a16_gemm_kernel` reads. Row chunks bound the fp32
    quantization workspace.
    """
    assert weight.dim() == 2
    N, K = weight.shape
    assert K % group_size == 0, f"w8a16 group_size {group_size} must divide K={K}"
    n_groups = K // group_size
    weight_int8 = torch.empty(N, K, dtype=torch.int8, device=weight.device)
    scales = torch.empty(N, n_groups, dtype=torch.float32, device=weight.device)

    for row0 in range(0, N, 1024):
        row1 = min(row0 + 1024, N)
        rows = row1 - row0
        w32 = weight[row0:row1].to(torch.float32).view(rows, n_groups, group_size)
        lo, hi = w32.aminmax(dim=2)
        sc = torch.maximum(lo.abs(), hi.abs()).clamp(min=1e-8) * (1.0 / 127.0)
        q = (w32 / sc.unsqueeze(2)).round().clamp(-127, 127)
        weight_int8[row0:row1].copy_(q.view(rows, K))
        scales[row0:row1].copy_(sc)
    return weight_int8, scales


def dequantize_int8_groupwise(
    weight_int8: torch.Tensor, scales: torch.Tensor, group_size: int
) -> torch.Tensor:
    """fp32 reference dequantization of `quantize_int8_groupwise` output."""
    N, K = weight_int8.shape
    n_groups = K // group_size
    q = weight_int8.to(torch.float32).view(N, n_groups, group_size)
    return (q * scales.unsqueeze(2)).view(N, K)


class PascalW8A16GDNLinearMethod(LinearMethodBase):
    """Online weight-only int8 linear method for ML5 GDN projections.

    Loads the BF16 checkpoint weight as usual, quantizes it to symmetric
    int8 with fp32 group scales after loading, and frees the full-precision
    source: `uses_meta_device` makes `replace_parameter` rebind rather than
    copy into the loaded storage.
    """

    uses_meta_device = True

    def __init__(self, group_size: int = _W8A16_GROUP_SIZE) -> None:
        self.group_size = group_size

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
        if input_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"w8a16 group_size {self.group_size} must divide "
                f"input_size_per_partition {input_size_per_partition}"
            )
        weight_loader = extra_weight_attrs.pop("weight_loader")
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                device="meta",  # materialized and processed during loading
                dtype=params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

        initialize_online_processing(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        weight_int8, scales = quantize_int8_groupwise(
            layer.weight.data, self.group_size
        )
        replace_parameter(layer, "weight", weight_int8)
        replace_parameter(layer, "weight_scale", scales)

        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        out = w8a16_gemm(x2, layer.weight, layer.weight_scale, self.group_size)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.reshape(*shape[:-1], -1)
