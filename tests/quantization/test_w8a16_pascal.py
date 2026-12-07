# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-quantized W8A16 Pascal checkpoint loading."""

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.w8a16_pascal import (
    PascalW8A16Config,
)


def _config(group_size=16):
    return PascalW8A16Config(
        group_size=group_size,
        checkpoint_format="int8",
        format_version=1,
    )


def _shard(tensor: torch.Tensor, shard_id):
    tensor.shard_id = shard_id
    return tensor


@override_parallel_groups(SingleRankGroup())
def test_qkv_shards_load_into_prequantized_parameters():
    layer = QKVParallelLinear(
        hidden_size=16,
        head_size=4,
        total_num_heads=2,
        total_num_kv_heads=1,
        bias=False,
        params_dtype=torch.float16,
        quant_config=_config(),
        disable_tp=True,
    )
    assert not hasattr(layer, "weight")
    assert layer.weight_int8.shape == (16, 512)
    assert layer.weight_scales.shape == (16, 32)

    q = torch.full((8, 512), 2, dtype=torch.int8)
    k = torch.full((4, 512), 3, dtype=torch.int8)
    v = torch.full((4, 512), 4, dtype=torch.int8)
    qs = torch.full((8, 32), 0.5, dtype=torch.float32)
    ks = torch.full((4, 32), 0.25, dtype=torch.float32)
    vs = torch.full((4, 32), 0.125, dtype=torch.float32)
    weights = [
        ("weight_int8", _shard(q, "q")),
        ("weight_int8", _shard(k, "k")),
        ("weight_int8", _shard(v, "v")),
        ("weight_scales", _shard(qs, "q")),
        ("weight_scales", _shard(ks, "k")),
        ("weight_scales", _shard(vs, "v")),
    ]
    assert set(layer.load_weights(weights)) == {"weight_int8", "weight_scales"}

    torch.testing.assert_close(layer.weight_int8[:8], q, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_int8[8:12], k, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_int8[12:], v, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scales[:8], qs, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scales[8:12], ks, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scales[12:], vs, rtol=0, atol=0)


@override_parallel_groups(SingleRankGroup())
def test_merged_and_row_shapes_load_without_fp16_weight():
    merged = MergedColumnParallelLinear(
        16,
        [6, 10],
        bias=False,
        params_dtype=torch.float16,
        quant_config=_config(),
        disable_tp=True,
    )
    row = RowParallelLinear(
        16,
        4,
        bias=False,
        params_dtype=torch.float16,
        quant_config=_config(),
        disable_tp=True,
    )
    assert not hasattr(merged, "weight")
    assert not hasattr(row, "weight")
    assert merged.weight_int8.shape == (16, 512)
    assert row.weight_int8.shape == (4, 512)

    gate = torch.full((6, 512), 5, dtype=torch.int8)
    up = torch.full((10, 512), 6, dtype=torch.int8)
    list(
        merged.load_weights(
            [
                ("weight_int8", _shard(gate, 0)),
                ("weight_int8", _shard(up, 1)),
            ]
        )
    )
    torch.testing.assert_close(merged.weight_int8[:6], gate, rtol=0, atol=0)
    torch.testing.assert_close(merged.weight_int8[6:], up, rtol=0, atol=0)

    row_q = torch.full((4, 512), 7, dtype=torch.int8)
    row.weight_int8.weight_loader(row.weight_int8, row_q)
    torch.testing.assert_close(row.weight_int8, row_q, rtol=0, atol=0)

    try:
        row.weight_int8.weight_loader(row.weight_int8, row_q.float())
    except ValueError as exc:
        assert "torch.int8" in str(exc)
    else:
        raise AssertionError("fp32 weight_int8 payload was accepted")


@override_parallel_groups(SingleRankGroup())
def test_lazy_prefill_fallback_matches_dequantized_reference():
    layer = RowParallelLinear(
        20,
        4,
        bias=True,
        params_dtype=torch.float16,
        quant_config=_config(),
        disable_tp=True,
    )
    gen = torch.Generator().manual_seed(0)
    q = torch.randint(-127, 128, (4, 512), generator=gen, dtype=torch.int8)
    q[:, 20:] = 0
    scales = torch.rand((4, 32), generator=gen) + 0.01
    layer.weight_int8.data.copy_(q)
    layer.weight_scales.data.copy_(scales)
    layer.bias.data.copy_(torch.randn(4, generator=gen).half())

    x = torch.randn(9, 20, generator=gen).half()
    actual = layer.quant_method.apply(layer, x, layer.bias)

    wg = q.float().view(4, 32, 16) * scales.unsqueeze(2)
    weight = wg.view(4, 512)[:, :20].half()
    expected = torch.nn.functional.linear(x, weight, layer.bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@override_parallel_groups(SingleRankGroup())
def test_experts_only_leaves_linear_weights_unquantized():
    config = PascalW8A16Config.from_config(
        {"quant_method": "w8a16_pascal", "experts_only": True}
    )
    layer = RowParallelLinear(
        16,
        4,
        bias=False,
        params_dtype=torch.float16,
        quant_config=config,
        disable_tp=True,
    )
    assert isinstance(layer.quant_method, UnquantizedLinearMethod)
    assert hasattr(layer, "weight")
    assert not hasattr(layer, "weight_int8")


def test_moe_int8_grouped_quantization_roundtrip():
    moe_config = FusedMoEConfig(
        num_experts=2,
        experts_per_token=1,
        hidden_dim=8,
        intermediate_size=5,
        num_local_experts=2,
        num_logical_experts=2,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.float16,
        device="cpu",
        routing_method=RoutingMethodType.Renormalize,
    )
    method = PascalW8A16MoEMethod(moe_config, 4)
    weight = torch.randn(2, 5, 8, dtype=torch.float16)

    qweight, scales = method._quantize_weight(weight, use_uva=False)

    assert qweight.dtype == torch.uint8
    assert scales.dtype == torch.float32
    dequantized = (qweight.float() - 128.0) * scales.repeat_interleave(4, dim=2)
    max_error = float(scales.max() / 2) * 1.01
    torch.testing.assert_close(dequantized, weight.float(), rtol=0, atol=max_error)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_moe_gemv_decode_kernel_matches_fp32_reference():
    from vllm import _custom_ops as ops

    torch.cuda.manual_seed(0)
    device = torch.device("cuda")
    group = 16
    topk = 2
    E, N, K = 5, 34, 64
    gen = torch.Generator(device="cpu").manual_seed(3)
    q = torch.randint(0, 256, (E, N, K), generator=gen, dtype=torch.uint8)
    scales = (
        torch.rand((E, N, K // group), generator=gen, dtype=torch.float32) * 0.001
        + 0.0001
    )

    for batch in (1, 2, 4, 8):
        rows = batch * topk
        x = torch.randn(batch, K, generator=gen, dtype=torch.float32)
        # Adversarial activation magnitudes remain exactly representable in fp16.
        x[:, ::17] *= 128.0
        x[:, 1::19] *= 0.001
        x = x.half().to(device)

        for routing in ("distinct", "single_expert"):
            if routing == "distinct":
                experts = torch.arange(rows, dtype=torch.int32) % E
            else:
                experts = torch.full((rows,), E - 1, dtype=torch.int32)
            order = torch.argsort(experts)
            sorted_ids = order.to(torch.int32).to(device)
            expert_ids = experts[order].to(device)
            num_post = torch.tensor([rows], dtype=torch.int32, device=device)
            weights = torch.rand(rows, generator=gen, dtype=torch.float32).to(device)
            out = torch.empty(rows, N, dtype=torch.half, device=device)

            ops.w8a16_moe_gemv(
                out,
                x,
                q.to(device),
                scales.to(device),
                sorted_ids,
                expert_ids,
                num_post,
                weights,
                topk,
                group,
                next(b for b in (1, 2, 4, 8) if b >= batch),
                1,
            )

            x32 = x.float().cpu()
            q32 = (q.float() - 128.0).view(E, N, K // group, group)
            w32 = (q32 * scales.unsqueeze(3)).view(E, N, K)
            expected = torch.empty(rows, N, dtype=torch.float32)
            sorted_cpu = sorted_ids.cpu()
            experts_cpu = expert_ids.cpu()
            weights_cpu = weights.cpu()
            for pos in range(rows):
                route = int(sorted_cpu[pos])
                token = route // topk
                expected[route] = (
                    x32[token] @ w32[int(experts_cpu[pos])].T
                ) * weights_cpu[route]

            torch.testing.assert_close(
                out.float().cpu(), expected, rtol=2e-2, atol=2e-2
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_w8a8_prefill_gemm_matches_quantized_reference():
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    torch.cuda.manual_seed(0)
    device = torch.device("cuda")
    group = 64
    gen = torch.Generator(device="cpu").manual_seed(5)

    def quantize_rowwise(x32):
        groups = x32.view(x32.shape[0], x32.shape[1] // group, group)
        amax = groups.abs().amax(dim=2)
        scale = amax * (1.0 / 127.0)
        q = torch.where(
            scale.unsqueeze(2) > 0,
            (groups / scale.clamp(min=1e-30).unsqueeze(2))
            .round()
            .clamp(-127, 127),
            torch.zeros_like(groups),
        )
        return q.view_as(x32), scale

    # M > 8 selects the prefill path; num tokens below num_experts covers the
    # small-batch align kernel, and uneven/all-one-expert routing covers
    # ragged and fully packed blocks.
    for E, N, K, topk in ((5, 34 * 4, 128, 2), (16, 128, 256, 3)):
        q = torch.randint(0, 256, (E, N, K), generator=gen, dtype=torch.uint8)
        scales = (
            torch.rand(
                (E, N, K // group), generator=gen, dtype=torch.float32
            )
            * 0.001
            + 0.0001
        )
        wq_dev, ws_dev = q.to(device), scales.to(device)

        for num_tokens, routing in (
            (3, "few_tokens"),
            (9, "uneven"),
            (40, "uneven"),
            (40, "single_expert"),
        ):
            x = torch.randn(num_tokens, K, generator=gen, dtype=torch.float32)
            x[:, ::17] *= 32.0
            x[:, 1::19] *= 0.001
            x = x.half().to(device)
            numel = num_tokens * topk

            if routing == "single_expert":
                topk_ids = torch.full(
                    (num_tokens, topk), E - 1, dtype=torch.int32
                )
            elif routing == "few_tokens":
                topk_ids = (
                    torch.arange(numel, dtype=torch.int32) % E
                ).view(num_tokens, topk)
            else:
                counts = torch.randint(0, 5, (E,), generator=gen)
                topk_ids = torch.repeat_interleave(
                    torch.arange(E, dtype=torch.int32),
                    counts.clamp(min=0),
                )[:numel]
                if topk_ids.numel() < numel:
                    topk_ids = torch.cat(
                        [topk_ids, torch.zeros(numel - topk_ids.numel(),
                                               dtype=torch.int32)]
                    )
                topk_ids = topk_ids[torch.randperm(numel, generator=gen)]
                topk_ids = topk_ids.view(num_tokens, topk)
            topk_dev = topk_ids.to(device)

            sorted_ids, expert_ids, num_post = moe_align_block_size(
                topk_dev, 16, E, None
            )
            weights = torch.rand(
                numel, generator=gen, dtype=torch.float32
            ).to(device)

            xq, xs = quantize_rowwise(x.float().cpu())
            wq8 = (q.float() - 128.0).view(E, N, K // group, group)

            for mul_w in (False, True):
                out = torch.full(
                    (numel, N), float("nan"), dtype=torch.half, device=device
                )
                ops.w8a8_moe_prefill_gemm(
                    out,
                    x,
                    wq_dev,
                    ws_dev,
                    sorted_ids,
                    expert_ids,
                    num_post,
                    weights if mul_w else None,
                    topk,
                )
                # Exact quantized math in fp32: int8 dot products over
                # 64 channels are exact in fp32.
                flat_experts = topk_ids.view(-1)
                # int_acc[r, kgroup, n] = sum_k q_x[r,k] * q_w[e,n,k]
                int_acc = torch.einsum(
                    "rgk,rngk->rgn",
                    xq.view(numel // topk, 1, K)
                    .expand(numel // topk, topk, K)
                    .reshape(numel, K // group, group)
                    .float(),
                    wq8[flat_experts],
                )
                expected = (
                    int_acc
                    * xs.view(numel // topk, 1, K // group)
                    .expand(numel // topk, topk, K // group)
                    .reshape(numel, K // group, 1)
                    * scales[flat_experts]
                    .view(numel, N, K // group)
                    .transpose(1, 2)
                ).sum(dim=1)
                if mul_w:
                    expected = expected * weights.cpu().unsqueeze(1)
                torch.testing.assert_close(
                    out.float().cpu(),
                    expected,
                    rtol=2e-2,
                    atol=2e-2,
                )


def test_int8_checkpoint_metadata_is_validated():
    config = PascalW8A16Config.from_config(
        {
            "quant_method": "w8a16_pascal",
            "checkpoint_format": "int8",
            "format_version": 1,
            "group_size": 64,
            "kpad_align": 512,
            "weight_dtype": "int8",
            "scale_dtype": "float32",
            "activation_dtype": "float16",
            "symmetric": True,
            "layout": "row_major_n_kpad",
        }
    )
    assert config.prequantized
    assert config.group_size == 64

    try:
        PascalW8A16Config.from_config(
            {"checkpoint_format": "int8", "format_version": 2}
        )
    except ValueError as exc:
        assert "format_version 1" in str(exc)
    else:
        raise AssertionError("unsupported format_version was accepted")

    try:
        PascalW8A16Config.from_config(
            {"checkpoint_format": "int8", "format_version": 1}
        )
    except ValueError as exc:
        assert "kpad_align" in str(exc)
    else:
        raise AssertionError("incomplete int8 metadata was accepted")
