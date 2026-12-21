# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 weight-only Triton experts for ML5 on pre-tensor-core NVIDIA GPUs.

The packed expert weights stay in HBM as uint8 pairs of E2M1 values with one
E8M0 scale per 32 elements. Each GEMM tile expands only its packed K tile and
accumulates in fp32, so no full-precision expert copy is ever materialized.
"""

import os

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe import write_zeros_to_output
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import clamped_relu2
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

MXFP4_BLOCK_SIZE = 32
# Largest decode batch served by the sm61 grouped GEMV. Larger batches use
# the grouped prefill kernel with routing blocks of eight token rows.
_MXFP4_GEMV_MAX_TOKENS = 8
_MXFP4_PREFILL_BLOCK_M = 8


def _pascal_mxfp4_gemv_enabled() -> bool:
    return (
        os.getenv("VLLM_PASCAL_MXFP4_MOE_GEMV", "1") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(60)
    )


def _pascal_mxfp4_prefill_enabled() -> bool:
    return (
        os.getenv("VLLM_PASCAL_MXFP4_MOE_PREFILL_GEMM", "1") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(60)
    )


@triton.jit
def _e2m1_to_f32(code):
    exp = (code >> 1) & 0x3
    mantissa = code & 0x1
    nonzero = (exp > 0) | (mantissa > 0)
    # Rebias the E2M1 exponent (bias 1) into fp32 (bias 127); exponent zero
    # carries the subnormal 0.5 as exponent -1 with no mantissa bits.
    f32_exp = tl.where(nonzero, exp + 126, 0)
    f32_mantissa = tl.where(exp > 0, mantissa, 0)
    bits = ((code >> 3) << 31) | (f32_exp << 23) | (f32_mantissa << 22)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e8m0_to_f32(code):
    # Code 0 is the subnormal 2**-127 (fp32 bits 0x00400000); the other codes
    # are exponent bits with the fp32 bias already matching E8M0's.
    return tl.where(code == 0, 0x00400000, code << 23).to(tl.float32, bitcast=True)


@triton.jit
def _fused_moe_mxfp4_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    """One routed-expert GEMM with in-tile MXFP4 dequantization.

    Logical B is (E, N, K); storage is uint8 (E, N, K // 2), even elements in
    low nibbles. Scales are uint8 E8M0 (E, N, K // 32). A may be fp16, bf16 or
    fp32; both operands are widened to fp32 because Pascal lowers tl.dot to
    fp32 FMAs either way.
    """
    tl.static_assert(BLOCK_SIZE_K % 32 == 0)
    PACKED_K: tl.constexpr = BLOCK_SIZE_K // 2
    SCALE_GROUPS: tl.constexpr = BLOCK_SIZE_K // 32
    VALUES_PER_SCALE: tl.constexpr = 16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_pk = tl.arange(0, PACKED_K)
    offs_sg = tl.arange(0, SCALE_GROUPS)

    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )
    # Keep the packed-K dimension contiguous in the load tile. Interleaving
    # the decoded nibbles along that last dimension gives natural K order;
    # transposing then yields the (K, N) operand layout tl.dot expects.
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_pk[None, :] * stride_bk
    )
    scale_ptrs = (
        b_scale_ptr
        + off_experts * stride_bse
        + offs_bn[:, None] * stride_bsn
        + offs_sg[None, :] * stride_bsk
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        remaining_k = K - k * BLOCK_SIZE_K
        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < remaining_k),
            other=0.0,
        )
        packed = tl.load(
            b_ptrs,
            mask=offs_pk[None, :] < tl.cdiv(remaining_k, 2),
            other=0,
        ).to(tl.int32)
        scale = tl.load(
            scale_ptrs,
            mask=offs_sg[None, :] < tl.cdiv(remaining_k, 32),
            other=0,
        ).to(tl.int32)

        scale_f = _e8m0_to_f32(scale)
        scale_bytes = tl.reshape(
            tl.broadcast_to(
                scale_f[:, :, None],
                (BLOCK_SIZE_N, SCALE_GROUPS, VALUES_PER_SCALE),
            ),
            (BLOCK_SIZE_N, PACKED_K),
        )
        b_lo = _e2m1_to_f32(packed & 0xF) * scale_bytes
        b_hi = _e2m1_to_f32((packed >> 4) & 0xF) * scale_bytes
        b = tl.interleave(b_lo, b_hi).T

        accumulator = tl.dot(a.to(tl.float32), b, acc=accumulator)

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += PACKED_K * stride_bk
        scale_ptrs += SCALE_GROUPS * stride_bsk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def pascal_mxfp4_moe_config(num_tokens: int) -> dict[str, int]:
    """Conservative sm61 tiles: fp32 operand tiles must fit Pascal's small
    shared-memory budget without Hopper-style pipelining or TMA."""
    if num_tokens <= 32:
        block_m = 16
    elif num_tokens <= 128:
        block_m = 32
    else:
        block_m = 64
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": 32 if num_tokens == 1 else 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3 if block_m <= 32 else 2,
    }


def invoke_fused_moe_mxfp4_triton_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    B_scale: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, int],
    compute_type: tl.dtype,
):
    """Launch one MXFP4 expert GEMM.

    A is (rows, K), B is packed uint8 (E, N, K // 2), and B_scale is uint8
    E8M0 (E, N, K // 32). C uses the flattened routed-row layout of the fused
    MoE Triton kernels.
    """
    assert A.is_contiguous() and A.dim() == 2
    assert B.dtype == B_scale.dtype == torch.uint8
    assert B.dim() == B_scale.dim() == 3
    assert B.size(0) == B_scale.size(0) and B.size(1) == B_scale.size(1)
    assert B.size(2) * 2 == A.size(1)
    assert B_scale.size(2) * MXFP4_BLOCK_SIZE == A.size(1)
    assert B.stride(-1) == 1 and B_scale.stride(-1) == 1
    assert config["BLOCK_SIZE_K"] % MXFP4_BLOCK_SIZE == 0
    assert A.size(1) % MXFP4_BLOCK_SIZE == 0

    num_tokens = A.size(0) * top_k
    EM = sorted_token_ids.size(0)
    if A.size(0) < config["BLOCK_SIZE_M"]:
        EM = min(EM, A.size(0) * top_k * config["BLOCK_SIZE_M"])
    grid = lambda meta: (
        triton.cdiv(EM, meta["BLOCK_SIZE_M"])
        * triton.cdiv(B.size(1), meta["BLOCK_SIZE_N"]),
    )

    _fused_moe_mxfp4_kernel[grid](
        A,
        B,
        C,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),
        A.size(1),
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        **config,
    )


class Mxfp4TritonExperts(mk.FusedMoEExpertsModular):
    """Weight-only MXFP4 experts using the dequantizing Triton GEMM above."""

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_cuda()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        # MXFP8-trained expert activations are intentionally run unquantized
        # on Pascal; is_supported_config reports this as an activation fallback.
        return None

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace1 = (M, topk, max(activation_out_dim, K))
        workspace2 = (M, topk, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _use_pascal_decode(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
    ) -> bool:
        if (
            hidden_states.size(0) < 1
            or hidden_states.size(0) > _MXFP4_GEMV_MAX_TOKENS
            or hidden_states.dtype != torch.float16
            or not hidden_states.is_contiguous()
            or a1q_scale is not None
            or a2_scale is not None
            or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
            or not _pascal_mxfp4_gemv_enabled()
        ):
            return False
        E = w1.shape[0]
        return (
            w1.dtype == w2.dtype == torch.uint8
            and self.w1_scale is not None
            and self.w2_scale is not None
            and self.w1_scale.dtype == self.w2_scale.dtype == torch.uint8
            and w1.is_contiguous()
            and w2.is_contiguous()
            and self.w1_scale.is_contiguous()
            and self.w2_scale.is_contiguous()
            and w1.dim() == w2.dim() == 3
            and w2.size(0) == E
            and w1.size(2) * 2 == hidden_states.size(1)
            and w2.size(2) * 2 == w1.size(1)
            and w1.size(2) % 16 == 0
            and w2.size(2) % 16 == 0
            and self.w1_scale.shape == (E, w1.size(1), w1.size(2) // 16)
            and self.w2_scale.shape == (E, w2.size(1), w2.size(2) // 16)
        )

    def _apply_pascal_decode(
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
            topk_ids, 1, num_align_experts, expert_map
        )

        ops.mxfp4_moe_gemv(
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
        ops.mxfp4_moe_gemv(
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
        self.moe_sum(intermediate_cache3, output, topk_ids, expert_map)

    def _use_pascal_prefill(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
    ) -> bool:
        if (
            hidden_states.size(0) <= _MXFP4_GEMV_MAX_TOKENS
            or hidden_states.dtype != torch.float16
            or not hidden_states.is_contiguous()
            or a1q_scale is not None
            or a2_scale is not None
            or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
            or hidden_states.data_ptr() % 16 != 0
            or w1.data_ptr() % 16 != 0
            or w2.data_ptr() % 16 != 0
            or not _pascal_mxfp4_prefill_enabled()
        ):
            return False
        E = w1.shape[0]
        return (
            w1.dtype == w2.dtype == torch.uint8
            and self.w1_scale is not None
            and self.w2_scale is not None
            and self.w1_scale.dtype == self.w2_scale.dtype == torch.uint8
            and w1.is_contiguous()
            and w2.is_contiguous()
            and self.w1_scale.is_contiguous()
            and self.w2_scale.is_contiguous()
            and w1.dim() == w2.dim() == 3
            and w2.size(0) == E
            and w1.size(2) * 2 == hidden_states.size(1)
            and w2.size(2) * 2 == w1.size(1)
            and w1.size(2) % 16 == 0
            and w2.size(2) % 16 == 0
            and self.w1_scale.shape == (E, w1.size(1), w1.size(2) // 16)
            and self.w2_scale.shape == (E, w2.size(1), w2.size(2) // 16)
        )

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
            topk_ids, _MXFP4_PREFILL_BLOCK_M, num_align_experts, expert_map
        )

        ops.mxfp4_moe_prefill_gemm(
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
        ops.mxfp4_moe_prefill_gemm(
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
        self.moe_sum(intermediate_cache3, output, topk_ids, expert_map)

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
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert a1q_scale is None and a2_scale is None, (
            "MXFP4 W4A16 experts take unquantized activations"
        )
        assert hidden_states.is_contiguous() and hidden_states.dim() == 2
        assert hidden_states.dtype in (torch.float16, torch.bfloat16, torch.float32)
        assert w1.size(2) * 2 == hidden_states.size(1), (
            f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2) * 2}"
        )
        assert w2.size(2) * 2 == w1.size(1), (
            f"Intermediate size mismatch {w1.size(1)} != {w2.size(2) * 2}"
        )
        assert w1.stride(-1) == 1 and w2.stride(-1) == 1
        E, num_tokens, N, K, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = E

        if self._use_pascal_decode(
            hidden_states, w1, w2, topk_weights, a1q_scale, a2_scale
        ):
            return self._apply_pascal_decode(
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

        if self._use_pascal_prefill(
            hidden_states, w1, w2, topk_weights, a1q_scale, a2_scale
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

        config = pascal_mxfp4_moe_config(num_tokens)
        if hidden_states.dtype == torch.float16:
            compute_type = tl.float16
        elif hidden_states.dtype == torch.bfloat16:
            compute_type = tl.bfloat16
        else:
            compute_type = tl.float32

        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, activation_out_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        num_align_experts = w1.shape[0] if expert_map is None else global_num_experts
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            config["BLOCK_SIZE_M"],
            num_align_experts,
            expert_map,
        )

        invoke_fused_moe_mxfp4_triton_kernel(
            hidden_states,
            w1,
            self.w1_scale,
            intermediate_cache1,
            None,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            False,
            top_k_num,
            config,
            compute_type,
        )

        self.activation(
            activation, intermediate_cache2, intermediate_cache1.view(-1, N)
        )

        invoke_fused_moe_mxfp4_triton_kernel(
            intermediate_cache2,
            w2,
            self.w2_scale,
            intermediate_cache3,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            not apply_router_weight_on_input,
            1,
            config,
            compute_type,
        )

        self.moe_sum(intermediate_cache3, output, topk_ids, expert_map)

    def moe_sum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        if expert_map is not None:
            ops.moe_sum(input, output, topk_ids, expert_map)
        else:
            ops.moe_sum(input, output)


class ClampedReLU2Mxfp4TritonExperts(Mxfp4TritonExperts):
    """ML5's clamped squared-ReLU activation over MXFP4 Triton experts."""

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            or Mxfp4TritonExperts._supports_activation(activation)
        )

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs: object,
    ) -> None:
        if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
            clamp_scale = self.moe_config.activation_clamped_relu2_limit
            assert clamp_scale is not None, (
                "clamped_relu2_no_mul needs activation_clamped_relu2_limit"
            )
            output.copy_(clamped_relu2(input, clamp_scale))
            return
        super().activation(activation, output, input, **kwargs)
