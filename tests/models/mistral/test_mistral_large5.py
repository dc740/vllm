# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM-native Mistral Large 5 config, pattern, and weight mapping."""

import copy
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from vllm.models.mistral.common.layer_pattern import (
    blocks_of_sublayers,
    get_ml5_layer_specs,
    parse_hybrid_layer_pattern,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    pick_geometry,
)
from vllm.models.mistral.mistral_large5.nvidia.indexer import packed_hybrid_block_size
from vllm.models.mistral.mistral_large5.nvidia.model import (
    dequantize_fp8_weight_to_bf16,
    map_ml5_weight_name,
    mxfp8_scale_exponents,
    prepare_ml5_weights,
    quantize_weight_to_mxfp8,
)
from vllm.models.mistral.mistral_large5.nvidia.mtp import map_ml5_mtp_weight_name
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
    MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
    prepare_ml5_mxfp4_linear_routed_experts,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQABackend,
)
from vllm.transformers_utils.configs.mistral import (
    adapt_config_dict,
    drop_trunk_quantization_without_scales,
    get_mistral_large_5_mtp_config,
)

ML5_FLASH_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM"
    "*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
)

ML5_NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def _run_fresh_python(source: str, *, triton_interpret: bool = False) -> None:
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{root}{os.pathsep}{env['PYTHONPATH']}" if "PYTHONPATH" in env else str(root)
    )
    if triton_interpret:
        env["TRITON_INTERPRET"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _ml5_flash_params(*, with_vision: bool = True) -> dict:
    sharing = ["off"] * len(ML5_FLASH_PATTERN)
    for idx, ch in enumerate(ML5_FLASH_PATTERN):
        if ch == "*":
            sharing[idx] = "full"
    params = {
        "dim": 5632,
        "n_layers": len(ML5_FLASH_PATTERN),
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "residual_in_fp32": True,
        "unemb_logits_in_fp32": True,
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "hybrid_layer_pattern": ML5_FLASH_PATTERN,
        "layer_naming_convention": "megatron",
        "nope": "nope",
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_indexer_q_amax_floor": 0.0,
            "fp8_indexer_k_amax_floor": 0.0,
            "fp8_kv_cache_scale_floor": 0.0,
            "match_nope": True,
            "ssmax_scaling": False,
            "sharing": ",".join(sharing),
        },
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "quantization": {
            "qformat_weight": "fp8_e4m3",
            "qformat_act": "fp8_e4m3",
            "qformat_classif": None,
            "qscheme_weight": "BLOCK",
            "qscheme_act": "BLOCK",
            "block_size_in": 32,
            "block_size_out": 1,
            "use_ue8m0_for_qscales": True,
            "quantize_indexer_q_projection": True,
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
        },
        "mtp": {"n_layers": 1, "depth": 3},
        "max_seq_len": 1048576,
        # Simulate MistralConfigParser's float32 inference from BF16 + F32 scales.
        "dtype": torch.float32,
    }
    if with_vision:
        params["multimodal"] = {
            "encoder_type": "vit_packed_sequence",
            "vision_encoder_args": {
                "hidden_size": 2048,
                "patch_size": 14,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "num_channels": 3,
                "max_image_size": 1540,
                "rope_theta": 10000.0,
            },
            "image_token_id": 10,
            "mm_projector_id": "patch_merge",
            "projector_gelu_tanh_approximate": True,
            "use_mlp_bias": False,
            "add_pre_mm_projector_layer_norm": True,
            "spatial_merge_size": 2,
        }
    return params


def test_ml5_flash_pattern_parsing():
    layer_types, ffn_types = parse_hybrid_layer_pattern(ML5_FLASH_PATTERN)
    assert len(layer_types) == 52
    assert layer_types.count("full_attention") == 12
    assert layer_types.count("linear_attention") == 40
    assert ffn_types.count("dense") == 4
    assert ffn_types.count("moe") == 36
    assert ffn_types.count("none") == 12

    sublayer_blocks = blocks_of_sublayers(ML5_FLASH_PATTERN)
    assert len(sublayer_blocks) == 92
    # Slot 0 (M) + Slot 1 (-) -> block 0; Slot 2 (M) + Slot 3 (-) -> block 1;
    # Slot 4 (M) -> block 2; Slot 5 (*) + Slot 6 (E) -> block 3;
    # Slot 7 (M) + Slot 8 (E) -> block 4.
    assert sublayer_blocks[:9] == [0, 0, 1, 1, 2, 3, 3, 4, 4]


def test_ml5_flash_config_adaptation_multimodal():
    config = adapt_config_dict(_ml5_flash_params(with_vision=True), defaults={})
    assert config.architectures == ["MistralLarge5ForConditionalGeneration"]
    assert config.model_type == "pixtral"
    assert config.head_dtype == "float32"

    text = config.text_config
    assert text.architectures == ["MistralLarge5ForCausalLM"]
    assert text.model_type == "mistral_large5"
    assert text.dtype in ("bfloat16", torch.bfloat16)
    assert text.max_position_embeddings == 1048576
    assert text.num_hidden_layers == 52
    assert text.hidden_size == 5632
    assert text.intermediate_size == 22528
    assert text.num_attention_heads == 32
    assert text.num_key_value_heads == 1
    assert text.head_dim == 256
    assert text.num_residual_streams == 3
    assert text.wide_residual_max_forget == pytest.approx(0.1)
    assert text.residual_in_fp32 is True
    assert text.head_dtype == "float32"
    assert text.linear_attention_type == "gdp"
    assert text.linear_num_key_heads == 40
    assert text.linear_num_value_heads == 40
    assert text.linear_key_head_dim == 128
    assert text.linear_value_head_dim == 64
    assert text.linear_num_householder == 3
    assert text.linear_decay_lower_bound == pytest.approx(-20.0)
    assert text.n_routed_experts == 512
    assert text.num_experts_per_tok == 10
    assert text.moe_intermediate_size == 7168
    assert text.moe_latent_size == 1536
    assert text.scoring_func == "sigmoid"
    assert text.router_bias_space == "logit"
    assert text.index_topk == 2048
    assert text.index_n_heads == 8
    assert text.index_head_dim == 128
    assert text.dsa_fp8_kv_cache is True
    assert text.index_topk_pattern.count("F") == 12
    assert text.index_topk_pattern.count("D") == 40

    qcfg = config.quantization_config
    assert qcfg["quant_method"] == "modelopt"
    assert qcfg["quantization"]["quant_algo"] == "MXFP8"
    assert "*lm_head" in qcfg["quantization"]["exclude_modules"]

    vis = config.vision_config
    assert vis.hidden_size == 2048
    assert vis.patch_size == 14
    assert vis.spatial_merge_size == 2
    assert vis.mm_projector_id == "patch_merge"
    assert vis.add_pre_mm_projector_layer_norm is True
    assert vis.projector_gelu_tanh_approximate is True

    specs = get_ml5_layer_specs(text)
    assert len(specs) == 52
    assert specs[0].is_linear_attention and specs[0].ffn_type == "dense"
    assert specs[2].is_linear_attention and not specs[2].has_ffn
    assert not specs[3].is_linear_attention and specs[3].use_sparse and specs[3].is_moe
    assert specs[4].is_linear_attention and specs[4].is_moe


def test_ml5_flash_config_adaptation_text_only_and_nano():
    text_cfg = adapt_config_dict(_ml5_flash_params(with_vision=False), defaults={})
    assert text_cfg.architectures == ["MistralLarge5ForCausalLM"]
    assert text_cfg.num_hidden_layers == 52

    nano_params = copy.deepcopy(_ml5_flash_params(with_vision=False))
    nano_params["dim"] = 3072
    nano_params["hidden_dim"] = 12288
    nano_params["n_heads"] = 16
    nano_params["n_layers"] = len(ML5_NANO_PATTERN)
    nano_params["hybrid_layer_pattern"] = ML5_NANO_PATTERN
    nano_params["residual_in_fp32"] = False
    nano_params["gdp"]["n_qk_heads"] = 24
    nano_params["gdp"]["n_v_heads"] = 24
    nano_params["gdp"]["decay"]["lower_bound"] = None
    nano_params["dsa"]["n_heads"] = 4
    nano_params["dsa"]["sharing"] = ",".join(
        "full" if ch == "*" else "off" for ch in ML5_NANO_PATTERN
    )
    nano_params["moe"]["expert_hidden_dim"] = 4096
    nano_params["moe"]["expert_latent_dim"] = 768
    nano_params["moe"]["router_bias_space"] = "score"

    nano_cfg = adapt_config_dict(nano_params, defaults={})
    assert nano_cfg.architectures == ["MistralLarge5ForCausalLM"]
    assert nano_cfg.num_hidden_layers == 40
    assert nano_cfg.linear_decay_lower_bound is None
    assert nano_cfg.router_bias_space == "score"
    assert nano_cfg.index_topk_pattern.count("F") == 8


def test_ml5_weight_name_mapping():
    sublayer_blocks = blocks_of_sublayers(ML5_FLASH_PATTERN)

    cases = {
        "mm_embeddings.tok_embeddings.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
        "wide_residual_readout.read_logit": "model.wide_residual_readout.read_logit",
        # Type #0: standalone GDP (slot 0 -> block 0)
        "layers.0.attention_norm.weight": "model.layers.0.input_layernorm.weight",
        "layers.0.attention_connection.reader.read_logit": (
            "model.layers.0.attention_wide_residual.read_logit"
        ),
        "layers.0.attention_connection.writer.write_logit": (
            "model.layers.0.attention_wide_residual.write_logit"
        ),
        "layers.0.attention_connection.writer.discount.retention_logit": (
            "model.layers.0.attention_wide_residual.retention_logit"
        ),
        "layers.0.attention.decay.A_log": "model.layers.0.self_attn.A_log",
        "layers.0.attention.decay.dt_bias": "model.layers.0.self_attn.dt_bias",
        "layers.0.attention.wq.weight": "model.layers.0.self_attn.wq.weight",
        "layers.0.attention.wo.weight": "model.layers.0.self_attn.o_proj.weight",
        # Type #1: standalone dense FFN (slot 1 -> block 0)
        "layers.1.ffn_norm.weight": "model.layers.0.post_attention_layernorm.weight",
        "layers.1.ffn_connection.reader.read_logit": (
            "model.layers.0.ffn_wide_residual.read_logit"
        ),
        "layers.1.ffn.ffn.w1.weight": "model.layers.0.mlp.w1.weight",
        "layers.1.ffn.ffn.w2.qscale_weight": "model.layers.0.mlp.w2.qscale_weight",
        # Type #2: fused DSA + shortcut MoE (slot 5 -> block 3)
        "layers.5.attention.wq.qscale_weight": (
            "model.layers.3.self_attn.wq.qscale_weight"
        ),
        "layers.5.attention.wo.weight": "model.layers.3.self_attn.o_proj.weight",
        "layers.5.attention.indexer.wq_b.weight": (
            "model.layers.3.self_attn.indexer.wq_b.weight"
        ),
        "layers.5.shortcut_moe_pre_norm.weight": (
            "model.layers.3.mlp.shortcut_norm.weight"
        ),
        "layers.5.shortcut_moe_reader.read_logit": (
            "model.layers.3.mlp.shortcut_wide_residual.read_logit"
        ),
        "layers.5.gate.weight": "model.layers.3.mlp.gate.weight",
        "layers.5.router_biases": "model.layers.3.mlp.router_biases",
        "layers.5.routed_expert_down_proj.weight": (
            "model.layers.3.mlp.routed_expert_down_proj.weight"
        ),
        "layers.5.experts.17.w1.weight": "model.layers.3.mlp.experts.17.w1.weight",
        "layers.5.shared_experts.w2.qscale_weight": (
            "model.layers.3.mlp.shared_experts.w2.qscale_weight"
        ),
        # Skipped keys
        "mtp_layers.0.attention.wq.weight": None,
        "mtp_norm.weight": None,
        "mm_embeddings.vision_encoder.patch_conv.weight": None,
    }
    for src, expected in cases.items():
        assert map_ml5_weight_name(src, sublayer_blocks) == expected


def test_mxfp8_quantize_and_dequantize_roundtrip():
    torch.manual_seed(0)
    weight = torch.randn(64, 128, dtype=torch.bfloat16) * 0.5
    # Power-of-two per-block scales [64, 4]
    exponents = torch.randint(-6, 4, (64, 4), dtype=torch.int32)
    scale = torch.pow(2.0, exponents.float())

    qweight, qscale = quantize_weight_to_mxfp8(weight, scale)
    assert qweight.dtype == torch.float8_e4m3fn
    assert qscale.dtype == torch.uint8
    assert torch.equal(qscale.cpu(), mxfp8_scale_exponents(scale))

    deq = dequantize_fp8_weight_to_bf16(qweight.cpu(), scale)
    assert deq.dtype == torch.bfloat16
    assert torch.allclose(deq.cpu(), weight, atol=0.15, rtol=0.15)

    deq_u8 = dequantize_fp8_weight_to_bf16(qweight.cpu(), qscale.cpu())
    assert deq_u8.dtype == torch.bfloat16
    assert torch.allclose(deq_u8.cpu(), weight, atol=0.15, rtol=0.15)


def test_ml5_dsa_sharing_pattern_and_packed_block_size():
    params = _ml5_flash_params(with_vision=False)
    pattern = "M-*E*E*E"
    params["hybrid_layer_pattern"] = pattern
    params["n_layers"] = len(pattern)
    # 3 full-attention slots: first owns an indexer ("full"), second shares
    # it ("shared"), third is dense ("off").
    params["dsa"]["sharing"] = ",".join(
        ["off", "off", "full", "off", "shared", "off", "off", "off"]
    )
    cfg = adapt_config_dict(params, defaults={})
    assert cfg.index_topk_pattern == ["D", "F", "S", "D"]

    specs = get_ml5_layer_specs(cfg)
    assert [(s.mixer_type, s.use_sparse, s.has_indexer) for s in specs] == [
        ("linear_attention", False, False),
        ("full_attention", True, True),
        ("full_attention", True, False),
        ("full_attention", False, False),
    ]

    # Packed hybrid block size must count only the 1 active indexer, not all 3
    # full-attention layers.
    vllm_cfg: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg),
        cache_config=SimpleNamespace(block_size=16),
    )
    all_full_cfg = copy.deepcopy(cfg)
    all_full_cfg.index_topk_pattern = ["D", "F", "F", "F"]
    vllm_all_full: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=all_full_cfg),
        cache_config=SimpleNamespace(block_size=16),
    )
    bs_shared = packed_hybrid_block_size(vllm_cfg, 528, 1 << 20, 16)
    bs_all_full = packed_hybrid_block_size(vllm_all_full, 528, 1 << 20, 16)
    assert bs_shared is not None and bs_all_full is not None
    # Fewer indexers => smaller row_bytes_per_token => larger block_size.
    assert bs_shared > bs_all_full


def test_ml5_interleaved_is_moe_layer():
    # Interleaved pattern: block 0 dense, block 1 none, block 2 moe,
    # block 3 none, block 4 none, block 5 moe.
    pattern = "M-M*EMM*E"
    for with_vision in (False, True):
        params = _ml5_flash_params(with_vision=with_vision)
        params["hybrid_layer_pattern"] = pattern
        params["n_layers"] = len(pattern)
        params["dsa"]["sharing"] = None
        cfg = adapt_config_dict(params, defaults={})
        text_cfg = cfg.text_config if with_vision else cfg
        assert text_cfg.ffn_layer_types == [
            "dense",
            "none",
            "moe",
            "none",
            "none",
            "moe",
        ]
        assert [text_cfg.is_moe_layer(i) for i in range(6)] == [
            False,
            False,
            True,
            False,
            False,
            True,
        ]
        # Cumulative MoE count before each layer (mirrors
        # ModelConfig.get_total_num_moe_layers(layer_id)).
        assert [sum(map(text_cfg.is_moe_layer, range(i))) for i in range(7)] == [
            0,
            0,
            0,
            1,
            1,
            1,
            2,
        ]
        # Ensure PreTrainedConfig JSON serialization stays clean.
        assert isinstance(text_cfg.to_json_string(), str)


def test_ml5_packed_mxfp4_flag_and_quant_registration():
    params = _ml5_flash_params(with_vision=True)
    params["converted"] = {"PackMxfp4RoutedExperts": True}
    cfg = adapt_config_dict(params, defaults={})
    assert (
        cfg.quantization_config["quantization"]["packed_mxfp4_routed_experts"] is True
    )

    mxfp8_mxfp4 = "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
    bf16_mxfp4 = "mistral_bf16_mxfp4_mxfp8_routed_experts"
    assert mxfp8_mxfp4 in QUANTIZATION_METHODS
    assert bf16_mxfp4 in QUANTIZATION_METHODS
    assert (
        get_quantization_config(mxfp8_mxfp4)
        is MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
    )
    assert (
        get_quantization_config(bf16_mxfp4) is MistralBf16Mxfp4Mxfp8RoutedExpertsConfig
    )

    q_mxfp8 = MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.from_config(
        cfg.quantization_config
    )
    assert q_mxfp8.packed_routed_experts is True
    q_bf16 = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig.from_config(
        cfg.quantization_config
    )
    assert q_bf16.packed_routed_experts is True
    assert q_bf16.get_config_filenames() == []


def test_ml5_mtp_config_weight_mapping_and_packed_block_size():
    params = _ml5_flash_params(with_vision=True)
    params["mtp"] = {
        "n_layers": 1,
        "depth": 5,
        "norm_strategy": "megatron",
        "is_moe": True,
        "shortcut_moe": False,
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_indexer_q_amax_floor": 0.0,
            "fp8_indexer_k_amax_floor": 0.0,
        },
    }
    cfg = adapt_config_dict(params, defaults={})
    text = cfg.text_config
    assert text.mtp_config["depth"] == 5
    assert text.mtp_config["norm_strategy"] == "megatron"

    draft = get_mistral_large_5_mtp_config(text)
    assert draft.model_type == "mistral_large5_mtp"
    assert draft.architectures == ["MistralLarge5MTP"]
    assert draft.num_hidden_layers == 1
    assert draft.n_predict == 1
    assert draft.mtp_depth == 5
    assert draft.num_residual_streams == 1
    assert draft.latent_moe_shortcut is False
    assert draft.mtp_norm_strategy == "megatron"
    assert draft.index_topk == 2048
    assert draft.dsa_fp8_kv_cache is True

    # Draft layer weight mapping (target has 52 layers -> offset 52).
    assert (
        map_ml5_mtp_weight_name("mtp_linear.weight", 52, latent_moe_shortcut=False)
        == "model.eagle_linear.weight"
    )
    assert (
        map_ml5_mtp_weight_name("mtp_norm_e.weight", 52, latent_moe_shortcut=False)
        == "model.norm_e.weight"
    )
    assert (
        map_ml5_mtp_weight_name("mtp_norm_h.weight", 52, latent_moe_shortcut=False)
        == "model.norm_h.weight"
    )
    assert (
        map_ml5_mtp_weight_name("mtp_norm.weight", 52, latent_moe_shortcut=False)
        == "model.norm.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "mtp_layers.0.attention.wo.weight", 52, latent_moe_shortcut=False
        )
        == "model.layers.52.self_attn.o_proj.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "mtp_layers.0.feed_forward.w1.weight", 52, latent_moe_shortcut=False
        )
        == "model.layers.52.mlp.w1.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "layers.0.attention.wq.weight", 52, latent_moe_shortcut=False
        )
        is None
    )
    with pytest.raises(ValueError, match="shortcut_moe"):
        map_ml5_mtp_weight_name(
            "mtp_layers.0.shortcut_moe_pre_norm.weight",
            52,
            latent_moe_shortcut=False,
        )

    # Adding an MTP draft layer increases row_bytes_per_token, reducing block size.
    vllm_no_mtp: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=None,
    )
    vllm_with_mtp: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft)
        ),
    )
    bs_no_mtp = packed_hybrid_block_size(vllm_no_mtp, 528, 1 << 21, 64)
    bs_with_mtp = packed_hybrid_block_size(vllm_with_mtp, 528, 1 << 21, 64)
    assert bs_no_mtp is not None and bs_with_mtp is not None
    assert bs_with_mtp < bs_no_mtp


def test_prepare_ml5_weights_cpu_staging_and_bf16_stray_qscale():
    class _DummyLinear(LinearBase):
        def __init__(self, dtype: torch.dtype, unquantized: bool) -> None:
            torch.nn.Module.__init__(self)
            self.quant_method = UnquantizedLinearMethod() if unquantized else None
            self.weight = torch.nn.Parameter(
                torch.empty(64, 128, dtype=dtype), requires_grad=False
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    root = torch.nn.Module()
    root.fp8_proj = _DummyLinear(torch.float8_e4m3fn, unquantized=False)
    root.bf16_proj = _DummyLinear(torch.bfloat16, unquantized=True)
    root.deq_proj = _DummyLinear(torch.float16, unquantized=True)

    torch.manual_seed(1)
    bf16_w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.5
    scale = torch.pow(2.0, torch.randint(-4, 3, (64, 4), dtype=torch.int32).float())
    qweight, _ = quantize_weight_to_mxfp8(bf16_w, scale)

    # Reverse arrival order (BF16 weight before qscale_weight) for MXFP8 target,
    # BF16 target with stray qscale_weight/qscale_act (BF16+MXFP4 preset), and
    # a stored-MXFP8 weight on an unquantized target (the Pascal trunk path).
    stream = [
        ("fp8_proj.weight", bf16_w),
        ("fp8_proj.qscale_act", torch.ones(1)),
        ("bf16_proj.qscale_weight", scale),
        ("bf16_proj.qscale_act", torch.ones(1)),
        ("bf16_proj.weight", bf16_w),
        ("deq_proj.qscale_weight", scale),
        ("deq_proj.weight", qweight),
        ("fp8_proj.qscale_weight", scale),
    ]
    out = dict(prepare_ml5_weights(root, {}, stream, lambda n: n))
    assert set(out) == {
        "fp8_proj.weight",
        "fp8_proj.weight_scale",
        "bf16_proj.weight",
        "deq_proj.weight",
    }
    assert out["fp8_proj.weight"].dtype == torch.float8_e4m3fn
    assert out["fp8_proj.weight_scale"].dtype == torch.uint8
    assert torch.equal(out["bf16_proj.weight"], bf16_w)
    assert out["deq_proj.weight"].dtype == torch.bfloat16
    assert torch.equal(
        out["deq_proj.weight"], dequantize_fp8_weight_to_bf16(qweight, scale)
    )


def test_ml5_kv_connector_and_ar_wide_geometry():
    assert MistralSparseMQABackend.supports_kv_connector() is True
    for hidden_size in (3072, 5632):
        for num_tokens in (1, 16, 48, 128):
            _, cs, th = pick_geometry(hidden_size, num_tokens)
            assert cs in (1, 2, 4, 8)
            assert 32 <= th <= 1024 and th % 32 == 0


def test_ml5_sparse_mqa_pascal_gate_and_dtypes(monkeypatch: pytest.MonkeyPatch):
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa
    from vllm.platforms.interface import DeviceCapability

    monkeypatch.delenv("VLLM_PASCAL_SPARSE_MQA", raising=False)
    assert not MistralSparseMQABackend.supports_compute_capability(
        DeviceCapability(6, 1)
    )
    monkeypatch.setenv("VLLM_PASCAL_SPARSE_MQA", "1")
    assert MistralSparseMQABackend.supports_compute_capability(DeviceCapability(6, 1))
    assert MistralSparseMQABackend.supports_compute_capability(DeviceCapability(9, 0))
    assert MistralSparseMQABackend.supports_dtype(torch.float16)
    assert MistralSparseMQABackend.supports_dtype(torch.bfloat16)

    monkeypatch.setattr(
        sparse_mqa.current_platform,
        "is_device_capability_family",
        lambda family: family == 60,
    )
    assert not MistralSparseMQABackend.supports_kv_cache_dtype("fp8_ds_mla")
    assert MistralSparseMQABackend.supports_kv_cache_dtype("float16")
    monkeypatch.setattr(
        sparse_mqa.current_platform,
        "is_device_capability_family",
        lambda family: family == 90,
    )
    assert MistralSparseMQABackend.supports_kv_cache_dtype("fp8_ds_mla")


# Model-variant coverage: behavior that differs between ML5 nano and flash, and
# vLLM-native helper plumbing.


def _ml5_nano_params(*, with_vision: bool = True) -> dict:
    params = copy.deepcopy(_ml5_flash_params(with_vision=with_vision))
    params.update(
        dim=3072,
        hidden_dim=12288,
        n_heads=16,
        n_layers=len(ML5_NANO_PATTERN),
        hybrid_layer_pattern=ML5_NANO_PATTERN,
        residual_in_fp32=False,
    )
    params["gdp"].update(n_qk_heads=24, n_v_heads=24)
    params["gdp"]["decay"]["lower_bound"] = None
    params["dsa"]["n_heads"] = 4
    params["dsa"]["sharing"] = ",".join(
        "full" if ch == "*" else "off" for ch in ML5_NANO_PATTERN
    )
    params["moe"].update(
        expert_hidden_dim=4096, expert_latent_dim=768, router_bias_space="score"
    )
    return params


ML5_SIZES = {
    "nano": (_ml5_nano_params, None, False),
    "flash": (_ml5_flash_params, -20.0, True),
}


@pytest.mark.parametrize("size", list(ML5_SIZES))
def test_ml5_size_specific_config(size: str):
    make_params, lower_bound, residual_in_fp32 = ML5_SIZES[size]
    text = adapt_config_dict(make_params(with_vision=False), defaults={})
    assert text.architectures == ["MistralLarge5ForCausalLM"]
    assert text.linear_decay_lower_bound == lower_bound
    assert text.residual_in_fp32 is residual_in_fp32


@pytest.mark.parametrize("size", list(ML5_SIZES))
def test_ml5_vision_config_builds_pixtral_encoder_args(size: str):
    """Upstream Pixtral's VisionEncoderArgs needs image_size and image_token_id,
    which ML5 keeps as `max_image_size` and next to the encoder args."""
    from dataclasses import fields

    from vllm.model_executor.models.pixtral import VisionEncoderArgs

    config = adapt_config_dict(ML5_SIZES[size][0](with_vision=True), defaults={})
    names = {f.name for f in fields(VisionEncoderArgs)}
    vision_args = VisionEncoderArgs(
        **{k: v for k, v in config.vision_config.to_dict().items() if k in names}
    )
    assert vision_args.image_size == 1540
    assert vision_args.image_token_id == 10
    assert vision_args.spatial_merge_size == 2
    assert vision_args.adapter_bias is False


@pytest.mark.parametrize("size", list(ML5_SIZES))
@pytest.mark.parametrize("fp8_indexer", [True, False])
def test_ml5_indexer_prefill_buffer_size(size: str, fp8_indexer: bool):
    from vllm.models.mistral.mistral_large5.nvidia.indexer import (
        _max_prefill_buffer_size,
        indexer_cache_row,
    )
    from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
        is_pascal_indexer_supported,
    )

    params = ML5_SIZES[size][0](with_vision=False)
    params["dsa"]["fp8_indexer"] = fp8_indexer
    text = adapt_config_dict(params, defaults={})
    head_dim, dtype = indexer_cache_row(text)
    pascal_bf16 = text.index_head_dim == 128 and is_pascal_indexer_supported()
    fp8_row = (text.index_head_dim + text.index_head_dim // 128 * 4, torch.uint8)
    bf16_row = (text.index_head_dim, torch.bfloat16)
    assert (head_dim, dtype) == (
        fp8_row if fp8_indexer and not pascal_bf16 else bf16_row
    )

    def vllm_config(hf_text_config: Any) -> SimpleNamespace:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=65536, hf_text_config=hf_text_config
            ),
            attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
        )

    # ML5 has no MLA latent: DeepSeek-V3.2's sizing, as upstream does.
    assert _max_prefill_buffer_size(vllm_config(text), head_dim, dtype) == (
        65536 * (576 * 2 // 132) * 5
    )
    # With an MLA latent, the budget is counted in entries of the cache row and
    # always holds at least one full-length request.
    mla = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    entry_bytes = head_dim * dtype.itemsize
    expected = 65536 * max(1, (576 * 2 // entry_bytes) * 5)
    assert _max_prefill_buffer_size(vllm_config(mla), head_dim, dtype) == expected
    tiny = SimpleNamespace(kv_lora_rank=1, qk_rope_head_dim=1)
    assert _max_prefill_buffer_size(vllm_config(tiny), head_dim, dtype) == 65536


def test_ml5_pascal_indexer_fp8_roundtrip():
    """UE8M0-scaled e4m3 values round-trip exactly through the BF16 cache."""
    from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
        quantize_indexer_fp8,
    )

    torch.manual_seed(0)
    x = torch.randn(7, 4, 128, dtype=torch.float16) * torch.exp2(
        torch.randint(-12, 9, (7, 4, 128)).half()
    )
    x[0].zero_()
    x[1, 0, 0] = torch.finfo(torch.float16).max
    x[1, 0, 1] = 2**-24
    for floor in (0.0, 1e-10, 1e-3):
        actual = quantize_indexer_fp8(x, floor, torch.bfloat16)
        assert torch.isfinite(actual[1]).all()
        x32 = x.float()
        scale_ratio = torch.clamp_min(x32.abs().amax(dim=-1), floor) / 448.0
        scale = torch.exp2(torch.ceil(torch.log2(scale_ratio)))
        quant_scale = torch.where(scale == 0, scale, scale.reciprocal())
        exponents = torch.log2(scale[scale != 0])
        assert torch.equal(exponents, torch.round(exponents))
        expected = (
            torch.clamp(x32 * quant_scale.unsqueeze(-1), -448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .float()
            * scale.unsqueeze(-1)
        ).to(torch.bfloat16)
        assert torch.equal(actual, expected)


def test_ml5_pascal_indexer_fused_quantize_cache_interpreter():
    """The fused quantize/insert kernel is bit-exact with the torch round-trip."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
            quantize_indexer_fp8,
            quantize_q_write_k_cache,
        )

        torch.manual_seed(3)
        rows, heads, head_dim, block_size = 5, 4, 128, 4
        for dtype in (torch.float16, torch.bfloat16):
            q = torch.randn(rows, heads, head_dim, dtype=dtype) * torch.exp2(
                torch.randint(-18, 8, (rows, heads, head_dim)).to(dtype)
            )
            k = torch.randn(rows, head_dim, dtype=dtype) * torch.exp2(
                torch.randint(-18, 8, (rows, head_dim)).to(dtype)
            )
            q[0, 0].zero_()
            k[0].zero_()
            q[1, 0, 0] = 2**-24
            k[1, 0] = 2**-24
            cache = torch.zeros(6, block_size, head_dim, dtype=torch.bfloat16)
            slots = torch.tensor([0, 5, -1, 13, 22], dtype=torch.int64)
            weights = torch.randn(rows, heads, dtype=dtype)
            actual_q, actual_weights = quantize_q_write_k_cache(
                q, weights, 0.37, k, cache, slots, 1e-12, 1e-12
            )
            expected_q = quantize_indexer_fp8(q, 1e-12, torch.bfloat16)
            expected_k = quantize_indexer_fp8(k, 1e-12, torch.bfloat16)
            assert torch.equal(actual_q, expected_q)
            assert torch.equal(actual_weights, weights.float() * 0.37)
            for row, slot in enumerate(slots.tolist()):
                if slot < 0:
                    continue
                assert torch.equal(
                    cache[slot // block_size, slot % block_size], expected_k[row]
                )
            assert cache[2, 2].abs().sum() == 0
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_indexer_uses_bf16_cache_row(monkeypatch: pytest.MonkeyPatch):
    from vllm.models.mistral.mistral_large5.nvidia import pascal_indexer
    from vllm.models.mistral.mistral_large5.nvidia.indexer import indexer_cache_row

    text = adapt_config_dict(_ml5_flash_params(with_vision=False), defaults={})
    monkeypatch.setattr(pascal_indexer.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        pascal_indexer.current_platform,
        "is_device_capability_family",
        lambda family: family == 60,
    )
    assert indexer_cache_row(text) == (128, torch.bfloat16)

    monkeypatch.setattr(
        pascal_indexer.current_platform,
        "is_device_capability_family",
        lambda family: family == 90,
    )
    assert indexer_cache_row(text) == (132, torch.uint8)


def test_ml5_pascal_indexer_cudagraph_support(
    monkeypatch: pytest.MonkeyPatch,
):
    """Pascal supports padded plain-decode graphs, not multi-token spec rows."""
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.models.mistral.mistral_large5.nvidia import pascal_indexer
    from vllm.models.mistral.mistral_large5.nvidia.indexer import (
        MistralLarge5IndexerMetadataBuilder,
    )
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.kv_cache_interface import KVCacheSpec

    cfg = VllmConfig(device_config=DeviceConfig("cpu"))
    spec = KVCacheSpec(block_size=64)
    monkeypatch.setattr(pascal_indexer.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        pascal_indexer.current_platform,
        "is_device_capability_family",
        lambda family: family == 60,
    )
    assert (
        MistralLarge5IndexerMetadataBuilder.get_cudagraph_support(cfg, spec)
        is AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    monkeypatch.setattr(
        pascal_indexer.current_platform,
        "is_device_capability_family",
        lambda family: family == 90,
    )
    assert (
        MistralLarge5IndexerMetadataBuilder.get_cudagraph_support(cfg, spec)
        is not AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )


def test_ml5_pascal_indexer_pads_decode_logits_only_for_full_capture():
    """FULL capture freezes logits at max_model_len; eager keeps batch width."""
    from vllm.config import CUDAGraphMode
    from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
        _decode_logits_width,
    )
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    metadata = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([5, 0], dtype=torch.int32),
        max_seq_len=5,
        slot_mapping=torch.empty(0, dtype=torch.int64),
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=0,
        num_prefill_tokens=0,
    )
    assert _decode_logits_width(metadata, 32, CUDAGraphMode.NONE) == 5
    assert _decode_logits_width(metadata, 32, CUDAGraphMode.PIECEWISE) == 5
    assert _decode_logits_width(metadata, 32, CUDAGraphMode.FULL) == 32


def test_ml5_pascal_indexer_topk_masks_padded_logits_columns():
    """A graph-width logits row selects only positions below its row length."""
    from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
        _torch_topk_ascending,
    )

    logits = torch.full((2, 8), -float("inf"))
    logits[0, :3] = torch.tensor([0.2, 0.8, 0.5])
    row_lens = torch.tensor([3, 0], dtype=torch.int32)
    topk = torch.empty(2, 4, dtype=torch.int32)
    _torch_topk_ascending(logits, row_lens, topk, 4)
    assert torch.equal(
        topk, torch.tensor([[0, 1, 2, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    )


def test_ml5_fused_gdn_decode_prep_large_batch_supported(
    monkeypatch: pytest.MonkeyPatch,
):
    """The sm61-safe two-phase split-K path keeps fused prep available for
    large decode batches."""
    from vllm.config import CUDAGraphMode
    from vllm.models.mistral.mistral_large5.nvidia import gdp
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    monkeypatch.setattr(
        gdp,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
    )
    layer = SimpleNamespace(
        num_spec=0,
        conv_kernel_size=4,
        decode_prep_windows={1},
        local_v_heads=24,
        num_householder=3,
        w_decay_beta=object(),
    )

    def uses_fused(num_decodes: int) -> bool:
        metadata = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=num_decodes,
            num_decode_tokens=num_decodes,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=num_decodes,
        )
        return gdp.MistralGDPAttention._use_fused_decode_prep(layer, metadata)

    assert uses_fused(24)
    assert uses_fused(25)
    assert uses_fused(32768)


def test_ml5_gdn_decode_prep_gemv_numerics_interpreter():
    """The small-batch fused prep path matches conv1d_update plus the
    decay/beta projection on CPU tensors."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.gdp_decode_prep import (
            gdn_decode_prep,
        )

        torch.manual_seed(0)
        batch, dim, hidden_size, heads, updates = 3, 128, 64, 2, 3
        rows = heads * (1 + updates)
        mixed = (torch.randn(batch, dim) * 0.25).half()
        conv_state = (torch.randn(8, dim, 3) * 0.25).half()
        conv_weight = (torch.randn(dim, 4) * 0.25).half()
        hidden = (torch.randn(batch, hidden_size) * 0.25).half()
        weight = (torch.randn(rows, hidden_size) * 0.25).half()
        state_indices = torch.tensor([3, 0, 5], dtype=torch.int32)

        expected_qkv = mixed.clone()
        expected_state = conv_state.clone()
        for row, slot in enumerate(state_indices.tolist()):
            if slot == 0:
                continue
            taps = expected_state[slot].clone()
            expected_state[slot, :, 0] = taps[:, 1]
            expected_state[slot, :, 1] = taps[:, 2]
            expected_state[slot, :, 2] = mixed[row]
            acc = (
                taps[:, 0].float() * conv_weight[:, 0].float()
                + taps[:, 1].float() * conv_weight[:, 1].float()
                + taps[:, 2].float() * conv_weight[:, 2].float()
                + mixed[row].float() * conv_weight[:, 3].float()
            )
            expected_qkv[row] = (acc / (1 + torch.exp(-acc))).half()
        projection = (hidden.float() @ weight.float().T).half()
        expected_decay = projection[:, :heads]
        expected_beta = projection[:, heads:].view(batch, heads, updates)

        actual_qkv = mixed.clone()
        actual_state = conv_state.clone()
        decay, beta = gdn_decode_prep(
            actual_qkv,
            actual_state,
            conv_weight,
            state_indices,
            hidden,
            weight,
            heads,
            updates,
            0,
        )
        torch.testing.assert_close(
            actual_qkv, expected_qkv, atol=2e-3, rtol=2e-3
        )
        torch.testing.assert_close(
            actual_state, expected_state, atol=0, rtol=0
        )
        torch.testing.assert_close(decay, expected_decay, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(beta, expected_beta, atol=2e-3, rtol=2e-3)
        """,
        triton_interpret=True,
    )


def test_ml5_gdn_decode_prep_reduce_numerics_interpreter():
    """The sm61 split-K reduction sums partials and preserves beta's
    update-major output layout."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.gdp_decode_prep import (
            _gdn_decode_prep_reduce_kernel,
        )

        torch.manual_seed(0)
        tokens, heads, updates, block_m, split_k = 20, 2, 3, 16, 4
        rows = heads * (1 + updates)
        block_n = 8
        tiles = 2
        partials = torch.randn(tiles, split_k, block_m, block_n)
        out = torch.empty(tokens, rows, dtype=torch.float16)
        expected = torch.zeros_like(out)
        for tile in range(tiles):
            for local_token in range(block_m):
                token = tile * block_m + local_token
                if token >= tokens:
                    continue
                total = partials[tile, :, local_token].sum(0)
                for row in range(rows):
                    column = (
                        row
                        if row < heads
                        else heads
                        + (row - heads) % updates * heads
                        + (row - heads) // updates
                    )
                    expected[token, column] = total[row].half()

        _gdn_decode_prep_reduce_kernel[(tiles,)](
            partials,
            out,
            tokens,
            HEADS=heads,
            UPDATES=updates,
            SPLIT_K=split_k,
            SPLIT_KV=False,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        """,
        triton_interpret=True,
    )


def test_ml5_gdn_decode_prep_large_batch_compiles_sm61():
    """The two-phase split-K decode-prep fits Pascal shared memory."""
    _run_fresh_python(
        r"""
        import triton as real_triton
        import triton.language as real_tl
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource, compile as triton_compile

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.gdp_decode_prep import (
            _gdn_decode_prep_gemm_kernel,
            _gdn_decode_prep_reduce_kernel,
        )

        signature = {}
        pointer_types = {
            "x_ptr": "*fp16",
            "conv_state_ptr": "*fp16",
            "conv_weight_ptr": "*fp16",
            "state_indices_ptr": "*i32",
            "query_start_loc_ptr": "*i32",
            "num_accepted_tokens_ptr": "*i32",
            "hidden_ptr": "*fp16",
            "weight_ptr": "*fp16",
            "out_ptr": "*fp16",
            "k_out_ptr": "*fp16",
            "v_out_ptr": "*fp16",
            "partials_ptr": "*fp32",
            "semaphores_ptr": "*i32",
        }
        for param in _gdn_decode_prep_gemm_kernel.params:
            if param.is_constexpr:
                signature[param.name] = "constexpr"
            else:
                signature[param.name] = pointer_types.get(param.name, "i32")
        compiled = triton_compile(
            ASTSource(
                _gdn_decode_prep_gemm_kernel,
                signature=signature,
                constexprs={
                    "DIM": 16896,
                    "K": 3072,
                    "HEADS": 24,
                    "UPDATES": 3,
                    "BLOCK_C": 1024,
                    "BLOCK_M": 16,
                    "BLOCK_N": 128,
                    "NUM_K_BLOCKS": 3,
                    "SPLIT_K": 16,
                    "EVEN_K": True,
                    "IS_SPEC": False,
                    "LAUNCH_PDL": False,
                    "SPLIT_KV": False,
                    "K_HEADS": 0,
                    "K_HEAD_DIM": 0,
                    "V_HEAD_DIM": 0,
                    "SEPARATE_SPLIT_K_REDUCTION": True,
                    "BLOCK_K": 64,
                    "NUM_STAGES": 1,
                },
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 4, "num_stages": 1, "maxnreg": 96},
        )
        assert ".target sm_61" in compiled.asm["ptx"]
        assert compiled.metadata.shared < 48 * 1024

        reduce_signature = {
            "partials_ptr": "*fp32",
            "out_ptr": "*fp16",
            "num_tokens": "i32",
            "HEADS": "constexpr",
            "UPDATES": "constexpr",
            "SPLIT_K": "constexpr",
            "SPLIT_KV": "constexpr",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        }
        reduced = triton_compile(
            ASTSource(
                _gdn_decode_prep_reduce_kernel,
                signature=reduce_signature,
                constexprs={
                    "HEADS": 24,
                    "UPDATES": 3,
                    "SPLIT_K": 16,
                    "SPLIT_KV": False,
                    "BLOCK_M": 16,
                    "BLOCK_N": 128,
                },
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 4},
        )
        assert ".target sm_61" in reduced.asm["ptx"]
        assert reduced.metadata.shared < 48 * 1024
        """
    )


def test_ml5_pascal_gdp_decode_dispatch_uses_packed_layout(
    monkeypatch: pytest.MonkeyPatch,
):
    """The Pascal op gets ML5's packed Householder rows and the strided block
    table column used by eager continuous batching."""
    from vllm.models.mistral.mistral_large5.nvidia import gdp

    batch, heads, updates = 3, 24, 3
    qkv_dim = heads * 128 + heads * updates * (128 + 64)
    mixed_qkv = torch.zeros(batch, qkv_dim, dtype=torch.float16)
    decay = torch.zeros(batch, heads, dtype=torch.float16)
    beta = torch.zeros(batch, heads, updates, dtype=torch.float16)
    state = torch.zeros(8, heads, 64, 128)
    output = torch.empty(batch, heads, 64, dtype=torch.float16)
    slots = torch.tensor([[3, 90], [0, 91], [4, 92]], dtype=torch.int32)
    calls: list[tuple[torch.Tensor, ...]] = []
    monkeypatch.setattr(
        gdp.ops,
        "pascal_gdp_decode",
        lambda *args: calls.append(args),
    )
    layer = SimpleNamespace(
        use_pascal_gdp_decode=True,
        kv_cache=(None, state),
        A_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads),
        decay_lower_bound=-20.0,
        local_v_heads=heads,
        num_householder=updates,
    )

    gdp.MistralGDPAttention._decode(
        layer,
        mixed_qkv,
        decay,
        beta,
        slots[:, :1],
        torch.arange(batch + 1, dtype=torch.int32),
        None,
        output,
    )

    assert len(calls) == 1
    call = calls[0]
    assert call[0] is output
    assert call[1] is mixed_qkv
    assert call[2] is decay
    assert call[3] is beta
    assert call[6] is state
    assert call[7].stride(0) == 2
    assert call[7].tolist() == [3, 0, 4]
    assert call[8:] == (heads, updates, -20.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
def test_ml5_pascal_gdp_decode_matches_fp32_reference(
    decay_lower_bound: float | None,
):
    """The CUDA recurrence matches the packed FLA semantics, including a
    strided state-slot column and update-major beta logits."""
    from vllm import _custom_ops as ops

    if not ops.pascal_gdp_decode_available():
        pytest.skip("Pascal extension is not in this build")

    torch.manual_seed(0)
    device = torch.device("cuda")
    batch, heads, updates = 5, 24, 3
    q_dim = heads * 128
    k_dim = heads * updates * 128
    v_dim = heads * updates * 64
    mixed_qkv = (torch.randn(batch, q_dim + k_dim + v_dim, device=device) * 0.25).half()
    decay = (torch.randn(batch, heads, device=device) * 0.5).half()
    # Cake's update-major beta layout also exercises the strided op contract.
    beta_logits = (
        torch.randn(batch, updates, heads, device=device).transpose(1, 2) * 2
    ).half()
    A_log = torch.randn(heads, device=device) * 0.4
    dt_bias = torch.randn(heads, device=device) * 0.5
    state = torch.randn(8, heads, 64, 128, device=device) * 0.1
    reference_state = state.clone()
    block_table = torch.tensor(
        [[3, 90], [0, 91], [4, 92], [2, 93], [7, 94]],
        dtype=torch.int32,
        device=device,
    )
    state_indices = block_table[:, 0]
    reference_output = torch.zeros(batch, heads, 64, device=device)

    q = mixed_qkv[:, :q_dim].view(batch, heads, 128).float()
    k = mixed_qkv[:, q_dim : q_dim + k_dim].view(batch, heads, updates, 128).float()
    v = mixed_qkv[:, q_dim + k_dim :].view(batch, heads, updates, 64).float()
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * 128**-0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    log_decay = -A_log.exp() * torch.nn.functional.softplus(decay.float() + dt_bias)
    if decay_lower_bound is not None:
        log_decay = log_decay.clamp_min(decay_lower_bound)
    alpha = log_decay.exp()
    beta = beta_logits.float().sigmoid()
    for row, slot in enumerate(state_indices.tolist()):
        if slot <= 0:
            continue
        for head in range(heads):
            h = reference_state[slot, head] * alpha[row, head]
            for update in range(updates):
                kv = (h * k[row, head, update]).sum(-1)
                delta = (v[row, head, update] - kv) * beta[row, head, update]
                h += delta[:, None] * k[row, head, update]
            reference_state[slot, head] = h
            reference_output[row, head] = (h * q[row, head]).sum(-1)

    actual_state = state.clone()
    actual_output = torch.empty(batch, heads, 64, dtype=torch.float16, device=device)
    ops.pascal_gdp_decode(
        actual_output,
        mixed_qkv,
        decay,
        beta_logits,
        A_log,
        dt_bias,
        actual_state,
        state_indices,
        heads,
        updates,
        decay_lower_bound,
    )
    torch.testing.assert_close(actual_state, reference_state, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        actual_output,
        reference_output.half(),
        atol=1e-3,
        rtol=1e-3,
    )


@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
@pytest.mark.parametrize("cake_has_lower_bound", [True, False])
def test_ml5_cake_gdp_gating_on_decay_lower_bound(
    monkeypatch: pytest.MonkeyPatch,
    decay_lower_bound: float | None,
    cake_has_lower_bound: bool,
):
    """Released FlashInfer's Cake GDP kernel cannot clamp the log decay: flash's
    layers (lower bound -20) must leave those windows to FLA, nano's may use it."""
    from vllm.models.mistral.mistral_large5.nvidia import gdp

    monkeypatch.setattr(gdp, "_HAS_CAKE_GDP", True)
    monkeypatch.setattr(gdp, "_CAKE_HAS_DECAY_LOWER_BOUND", cake_has_lower_bound)
    monkeypatch.setattr(gdp, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(gdp, "is_cake_gdp_supported", lambda *args: True)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    layer = SimpleNamespace(
        get_state_dtype=lambda: (torch.bfloat16, torch.float32),
        decay_lower_bound=decay_lower_bound,
        head_k_dim=128,
        head_v_dim=64,
        local_k_heads=10,
        local_v_heads=10,
        num_householder=3,
    )
    supported = gdp.MistralGDPAttention._cake_supports_windows(layer, 4)
    assert supported == (decay_lower_bound is None or cake_has_lower_bound)


@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
def test_ml5_cake_gdp_call_passes_decay_lower_bound_only_when_set(
    monkeypatch: pytest.MonkeyPatch, decay_lower_bound: float | None
):
    from vllm.models.mistral.mistral_large5.nvidia import gdp

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        gdp,
        "cake_gated_delta_product_mtp",
        lambda *args, **kwargs: calls.append(kwargs),
        raising=False,
    )
    tokens, heads, householder = 2, 4, 3
    gdp.gated_delta_net_decode_fp32_state(
        q=torch.zeros(tokens, heads, 128),
        k=torch.zeros(tokens, heads, householder, 128),
        v=torch.zeros(tokens, heads, householder, 64),
        decay=torch.zeros(tokens, heads),
        beta_logits=torch.zeros(tokens, heads, householder),
        a_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads),
        decay_lower_bound=decay_lower_bound,
        ssm_state=torch.zeros(4, heads, 64, 128),
        state_indices=torch.tensor([[0], [1]]),
        num_accepted_tokens=None,
        output=torch.zeros(tokens, heads, 64),
    )
    assert len(calls) == 1
    if decay_lower_bound is None:
        assert "decay_lower_bound" not in calls[0]
    else:
        assert calls[0]["decay_lower_bound"] == decay_lower_bound


def test_ml5_sparse_mqa_sm100_kernel_selection():
    """Selects vLLM's FlashMLA sparse-MQA kernels when this build has them, else
    None (the Triton kernels)."""
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa

    sparse_mqa._sm100_sparse_mqa_kernels.cache_clear()
    try:
        kernels = sparse_mqa._sm100_sparse_mqa_kernels()
        has_flashmla = False
        try:
            import vllm._flashmla_C  # noqa: F401

            has_flashmla = hasattr(torch.ops._flashmla_C, "sparse_mqa_prefill_fwd")
        except ImportError:
            pass
        if has_flashmla:
            assert kernels is not None and all(callable(k) for k in kernels)
            assert [k.__name__ for k in kernels] == list(
                sparse_mqa._SPARSE_MQA_KERNEL_NAMES
            )
        else:
            assert kernels is None
    finally:
        sparse_mqa._sm100_sparse_mqa_kernels.cache_clear()


def test_ml5_pascal_sparse_mqa_compiles_sm61():
    """The Pascal sparse-MQA tile fits sm61 shared memory in final and split-K."""
    _run_fresh_python(
        r"""
        import triton as real_triton
        import triton.language as real_tl
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource, compile as triton_compile

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
            _sparse_mqa_bf16_final_kernel,
            _sparse_mqa_bf16_split_kernel,
            _sparse_mqa_merge_kernel,
        )

        def signature_for(kernel, pointer_types):
            signature = {}
            for param in kernel.params:
                if param.is_constexpr:
                    signature[param.name] = "constexpr"
                elif param.name in pointer_types:
                    signature[param.name] = pointer_types[param.name]
                elif param.name == "sm_scale_log2":
                    signature[param.name] = "fp32"
                else:
                    signature[param.name] = "i32"
            return signature

        pointer_types = {
            "q_ptr": "*fp16",
            "kv_ptr": "*fp16",
            "out_ptr": "*fp16",
            "indices_ptr": "*i32",
            "topk_length_ptr": "*i32",
            "max_logits_ptr": "*fp32",
            "lse_ptr": "*fp32",
            "mid_out_ptr": "*fp32",
            "mid_lse_ptr": "*fp32",
            "mid_max_ptr": "*fp32",
        }
        constexprs = {
            "BLOCK_H": 16,
            "BLOCK_N": 16,
            "HEAD_DIM": 256,
            "HAS_TOPK_LENGTH": True,
            "LOGE2_VAL": 1.4426950408889634,
        }
        for kernel in (_sparse_mqa_bf16_final_kernel, _sparse_mqa_bf16_split_kernel):
            kernel_constexprs = dict(constexprs)
            if kernel is _sparse_mqa_bf16_split_kernel:
                kernel_constexprs["NUM_KV_SPLITS"] = 2
            compiled = triton_compile(
                ASTSource(
                    kernel,
                    signature=signature_for(kernel, pointer_types),
                    constexprs=kernel_constexprs,
                ),
                target=GPUTarget("cuda", 61, 32),
                options={"num_warps": 8, "num_stages": 1},
            )
            assert ".target sm_61" in compiled.asm["ptx"]
            assert compiled.metadata.shared < 48 * 1024

        merge_compiled = triton_compile(
            ASTSource(
                _sparse_mqa_merge_kernel,
                signature=signature_for(_sparse_mqa_merge_kernel, pointer_types),
                constexprs={
                    "NUM_KV_SPLITS": 2,
                    "BLOCK_H": 16,
                    "BLOCK_DV_TILE": 128,
                },
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 4},
        )
        assert ".target sm_61" in merge_compiled.asm["ptx"]
        """
    )


def test_ml5_pascal_indexer_kernels_compile_sm61():
    """The BF16 cache writer and paged logits kernel compile for sm61."""
    _run_fresh_python(
        r"""
        import triton as real_triton
        import triton.language as real_tl
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource, compile as triton_compile

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
            _decode_row_metadata_kernel,
            _fill_valid_topk_indices_kernel,
            _pascal_indexer_k_cache_write_kernel,
            _pascal_indexer_logits_kernel,
            _pascal_indexer_quantize_cache_kernel,
            _sort_topk_indices_kernel,
        )

        def signature_for(kernel, pointer_types):
            signature = {}
            for param in kernel.params:
                if param.is_constexpr:
                    signature[param.name] = "constexpr"
                elif param.name in pointer_types:
                    signature[param.name] = pointer_types[param.name]
                elif param.name in {"weights_scale", "q_amax_floor", "k_amax_floor"}:
                    signature[param.name] = "fp32"
                else:
                    signature[param.name] = "i32"
            return signature

        write_pointers = {
            "k_ptr": "*bf16",
            "slot_mapping_ptr": "*i64",
            "cache_ptr": "*bf16",
        }
        write_compiled = triton_compile(
            ASTSource(
                _pascal_indexer_k_cache_write_kernel,
                signature=signature_for(
                    _pascal_indexer_k_cache_write_kernel, write_pointers
                ),
                constexprs={"HEAD_DIM": 128},
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 1},
        )
        assert ".target sm_61" in write_compiled.asm["ptx"]

        logits_pointers = {
            "q_ptr": "*bf16",
            "weights_ptr": "*fp32",
            "cache_ptr": "*bf16",
            "block_table_ptr": "*i32",
            "request_ids_ptr": "*i32",
            "row_lens_ptr": "*i32",
            "logits_ptr": "*fp32",
        }
        for num_heads in (4, 8):
            compiled = triton_compile(
                ASTSource(
                    _pascal_indexer_logits_kernel,
                    signature=signature_for(
                        _pascal_indexer_logits_kernel, logits_pointers
                    ),
                    constexprs={
                        "NUM_HEADS": num_heads,
                        "HEAD_DIM": 128,
                        "BLOCK_N": 32,
                        "TILES_PER_PROG": 4,
                        "REQUEST_IS_ROW": num_heads == 8,
                    },
                ),
                target=GPUTarget("cuda", 61, 32),
                options={"num_warps": 4},
            )
            assert ".target sm_61" in compiled.asm["ptx"]
            assert compiled.metadata.shared < 48 * 1024

        quantize_pointers = {
            "q_ptr": "*fp16",
            "q_out_ptr": "*bf16",
            "weights_ptr": "*fp16",
            "weights_out_ptr": "*fp32",
            "k_ptr": "*fp16",
            "slot_mapping_ptr": "*i64",
            "cache_ptr": "*bf16",
        }
        quantize_compiled = triton_compile(
            ASTSource(
                _pascal_indexer_quantize_cache_kernel,
                signature=signature_for(
                    _pascal_indexer_quantize_cache_kernel, quantize_pointers
                ),
                constexprs={"NUM_HEADS": 8, "HEAD_DIM": 128},
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 1},
        )
        assert ".target sm_61" in quantize_compiled.asm["ptx"]
        assert quantize_compiled.metadata.shared < 48 * 1024

        fill_compiled = triton_compile(
            ASTSource(
                _fill_valid_topk_indices_kernel,
                signature=signature_for(
                    _fill_valid_topk_indices_kernel,
                    {"indices_ptr": "*i32", "row_lens_ptr": "*i32"},
                ),
                constexprs={"TOPK_POW2": 2048},
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 8},
        )
        assert ".target sm_61" in fill_compiled.asm["ptx"]
        assert fill_compiled.metadata.shared < 48 * 1024

        sort_compiled = triton_compile(
            ASTSource(
                _sort_topk_indices_kernel,
                signature=signature_for(
                    _sort_topk_indices_kernel,
                    {"indices_ptr": "*i32", "row_lens_ptr": "*i32"},
                ),
                constexprs={"TOPK_POW2": 2048},
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 8},
        )
        assert ".target sm_61" in sort_compiled.asm["ptx"]
        assert sort_compiled.metadata.shared < 48 * 1024

        metadata_compiled = triton_compile(
            ASTSource(
                _decode_row_metadata_kernel,
                signature=signature_for(
                    _decode_row_metadata_kernel,
                    {
                        "decode_lens_ptr": "*i32",
                        "seq_lens_ptr": "*i32",
                        "request_ids_ptr": "*i32",
                        "row_lens_ptr": "*i32",
                    },
                ),
                constexprs={},
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 1},
        )
        assert ".target sm_61" in metadata_compiled.asm["ptx"]
        """
    )


def test_ml5_pascal_wide_residual_compiles_sm61():
    """Fp16 activations and fp16/fp32 residual streams compile for sm61."""
    _run_fresh_python(
        r"""
        import triton as real_triton
        import triton.language as real_tl
        import triton.language.extra.libdevice as real_tldevice
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource, compile as triton_compile

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.tldevice = real_tldevice
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
            _fused_wide_read_rms_norm_kernel,
        )

        logit_ptrs = {
            "read_logit_ptr",
            "read_logit2_ptr",
            "write_logit_ptr",
            "retention_logit_ptr",
        }
        stream_ptrs = {"streams_ptr", "new_streams_ptr"}
        scale_ptrs = {"q_ptr", "scale_ptr", "q2_ptr", "scale2_ptr"}

        def signature_for(stream_type):
            signature = {}
            for param in _fused_wide_read_rms_norm_kernel.params:
                if param.is_constexpr:
                    signature[param.name] = "constexpr"
                elif param.name in logit_ptrs:
                    signature[param.name] = "*fp32"
                elif param.name in stream_ptrs:
                    signature[param.name] = stream_type
                elif param.name in scale_ptrs:
                    signature[param.name] = "*u8"
                elif param.name.endswith("_ptr"):
                    signature[param.name] = "*fp16"
                elif param.name in ("eps", "eps2", "max_forget"):
                    signature[param.name] = "fp32"
                else:
                    signature[param.name] = "i32"
            return signature

        # Nano uses fp16 streams at hidden 3072; Flash uses fp32 streams at
        # hidden 5632. READ2+WRITE+EXTRA_UPDATE is the widest activation mix.
        for stream_type, hidden_size, block_size in (
            ("*fp16", 3072, 4096),
            ("*fp32", 5632, 8192),
        ):
            compiled = triton_compile(
                ASTSource(
                    _fused_wide_read_rms_norm_kernel,
                    signature=signature_for(stream_type),
                    constexprs={
                        "NUM_STREAMS": 3,
                        "HIDDEN_SIZE": hidden_size,
                        "BLOCK_SIZE": block_size,
                        "STORE_NORMED": True,
                        "QUANTIZE": False,
                        "READ2": True,
                        "STORE_NORMED2": True,
                        "QUANTIZE2": False,
                        "WRITE": True,
                        "EXTRA_UPDATE": True,
                        "launch_pdl": False,
                    },
                ),
                target=GPUTarget("cuda", 61, 32),
                options={"num_warps": 16, "enable_fp_fusion": False},
            )
            assert ".target sm_61" in compiled.asm["ptx"]
            assert compiled.metadata.shared < 48 * 1024
        """
    )


def test_ml5_pascal_sparse_mqa_fp16_numerics_interpreter():
    """FP16 sparse MQA matches a reference in both single-pass and split-K."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
            _launch_config_for,
            triton_sparse_mqa_fwd,
        )
        from vllm.platforms import current_platform

        current_platform.is_cuda = lambda: True
        current_platform.is_device_capability_family = lambda family: family == 60
        assert _launch_config_for(32) == (16, 16, 8, 1)

        torch.manual_seed(0)
        tokens, heads, rows, topk = 2, 16, 24, 32
        q = torch.randn(tokens, heads, 256, dtype=torch.float16) * 0.25
        kv = torch.randn(rows, 1, 512, dtype=torch.float16) * 0.25
        indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
        indices[0, 0, :10] = torch.randperm(rows, dtype=torch.int32)[:10]
        indices[1, 0, :8] = torch.randint(0, rows + 4, (8,), dtype=torch.int32)
        valid_counts = torch.tensor([10, 0], dtype=torch.int32)
        sm_scale = 0.0625

        reference = torch.zeros_like(q)
        reference_lse = torch.full(
            (tokens, heads), float("inf"), dtype=torch.float32
        )
        reference_max = torch.full(
            (tokens, heads), -float("inf"), dtype=torch.float32
        )
        for token in range(tokens):
            count = int(valid_counts[token])
            if count == 0:
                continue
            for head in range(heads):
                selected = indices[token, 0, :count].long()
                selected = selected[(selected >= 0) & (selected < rows)]
                if len(selected) == 0:
                    continue
                keys = kv[selected, 0, :256].float()
                values = kv[selected, 0, 256:].float()
                logits = (q[token, head].float() @ keys.T) * sm_scale
                probs = torch.softmax(logits, dim=-1)
                reference[token, head] = (
                    probs.to(torch.float16).float() @ values
                ).to(torch.float16)
                reference_lse[token, head] = torch.logsumexp(logits, dim=-1)
                reference_max[token, head] = logits.max()

        out = torch.empty_like(q)
        for num_splits in (1, 2):
            actual, max_logits, lse = triton_sparse_mqa_fwd(
                q,
                kv,
                indices,
                sm_scale,
                None,
                valid_counts,
                out,
                num_splits=num_splits,
            )
            torch.testing.assert_close(actual, reference, rtol=0.0, atol=3e-4)
            for actual_stat, reference_stat in (
                (lse, reference_lse),
                (max_logits, reference_max),
            ):
                finite = torch.isfinite(reference_stat)
                assert torch.equal(torch.isfinite(actual_stat), finite)
                assert torch.equal(actual_stat[~finite], reference_stat[~finite])
                torch.testing.assert_close(
                    actual_stat[finite], reference_stat[finite], rtol=1e-5, atol=1e-5
                )
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_indexer_logits_numerics_interpreter():
    """Paged BF16 logits match a torch reference, including strided cache rows."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
            _launch_pascal_indexer_logits,
            write_pascal_indexer_k_cache,
        )

        torch.manual_seed(0)
        block_size, head_dim, heads = 4, 128, 4
        backing = torch.randn(4, block_size, head_dim + 5).to(torch.bfloat16)
        cache = backing[:, :, :head_dim]
        skipped = cache[0, 0].clone()
        k_write = torch.randn(2, head_dim, dtype=torch.bfloat16)
        write_pascal_indexer_k_cache(
            k_write, cache, torch.tensor([-1, 3 * block_size + 2])
        )
        assert torch.equal(cache[0, 0], skipped)
        assert torch.equal(cache[3, 2], k_write[1])

        rows, width = 3, 9
        q = torch.randn(rows, heads, head_dim, dtype=torch.bfloat16) * 0.2
        weights = torch.randn(rows, heads, dtype=torch.float32) * 0.3
        block_table = torch.tensor(
            [[0, 1, 2], [2, 1, 0], [1, 0, 2]], dtype=torch.int32
        )
        request_ids = torch.tensor([0, 1, 2], dtype=torch.int32)
        row_lens = torch.tensor([4, 9, 0], dtype=torch.int32)
        logits = torch.full((rows, width), 777.0, dtype=torch.float32)
        _launch_pascal_indexer_logits(
            q,
            weights,
            cache,
            block_table,
            request_ids,
            row_lens,
            logits,
        )

        expected = torch.full_like(logits, -float("inf"))
        for row in range(rows):
            for position in range(int(row_lens[row])):
                request = int(request_ids[row])
                block = int(block_table[request, position // block_size])
                key = cache[block, position % block_size].float()
                dots = (q[row].float() * key).sum(dim=-1)
                expected[row, position] = (
                    weights[row] * torch.relu(dots)
                ).sum()

        finite = expected != -float("inf")
        torch.testing.assert_close(
            logits[finite], expected[finite], rtol=2e-5, atol=2e-5
        )
        assert torch.equal(logits[~finite], torch.full_like(logits[~finite], 777.0))

        row_major_logits = torch.full((rows, width), 777.0, dtype=torch.float32)
        wrong_request_ids = torch.tensor([2, 0, 1], dtype=torch.int32)
        _launch_pascal_indexer_logits(
            q,
            weights,
            cache,
            block_table,
            wrong_request_ids,
            row_lens,
            row_major_logits,
            request_is_row=True,
        )
        torch.testing.assert_close(row_major_logits, logits, rtol=0.0, atol=0.0)
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_indexer_randomized_topk_interpreter():
    """100 randomized non-tie cases match torch top-k indices exactly."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
            _score_topk_rows,
            quantize_indexer_fp8,
        )

        def reference_topk(cache, block_table, q, weights, request_ids, row_lens, topk):
            result = torch.full((q.shape[0], topk), -1, dtype=torch.int32)
            block_size = cache.shape[1]
            for row in range(q.shape[0]):
                row_len = int(row_lens[row])
                scores = []
                for position in range(row_len):
                    request = int(request_ids[row])
                    block = int(block_table[request, position // block_size])
                    key = cache[block, position % block_size].float()
                    dots = (q[row].float() * key).sum(dim=-1)
                    scores.append((weights[row] * torch.relu(dots)).sum())
                count = min(topk, row_len)
                if count:
                    indices = torch.tensor(scores).topk(count).indices.sort().values
                    result[row, :count] = indices.to(torch.int32)
            return result

        torch.manual_seed(123)
        head_dim, heads, block_size, topk = 128, 4, 4, 8
        for case in range(100):
            rows = 1 + case % 3
            width = 1 + (case * 7) % 65
            pages = (width + block_size - 1) // block_size
            num_blocks = max(2, pages)
            cache = torch.randn(num_blocks, block_size, head_dim).abs().bfloat16()
            cache.copy_(quantize_indexer_fp8(cache, 0.0, torch.bfloat16))
            q = torch.randn(rows, heads, head_dim).abs().bfloat16() * 0.3
            q.copy_(quantize_indexer_fp8(q, 0.0, torch.bfloat16))
            weights = torch.randn(rows, heads) * 0.4
            block_table = torch.stack(
                [
                    torch.randperm(num_blocks, dtype=torch.int32)[:pages]
                    for _ in range(rows)
                ]
            )
            request_ids = torch.arange(rows, dtype=torch.int32)
            row_lens = torch.tensor(
                [(case + row * 11) % (width + 1) for row in range(rows)],
                dtype=torch.int32,
            )
            actual = torch.zeros(rows, topk, dtype=torch.int32)
            _score_topk_rows(
                q,
                weights,
                cache,
                block_table,
                request_ids,
                row_lens,
                width,
                actual,
                topk,
            )
            expected = reference_topk(
                cache, block_table, q, weights, request_ids, row_lens, topk
            )
            assert torch.equal(actual, expected), f"case {case}"
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_indexer_metadata_and_sort_interpreter():
    """Decode ownership rows and ascending top-k compaction match references."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
            _decode_row_metadata_kernel,
            _fill_valid_topk_indices_kernel,
            _sort_topk_indices,
        )

        decode_lens = torch.tensor([1, 2], dtype=torch.int32)
        seq_lens = torch.tensor([[5, 6], [3, 4]], dtype=torch.int32)
        request_ids = torch.empty(4, dtype=torch.int32)
        row_lens = torch.empty(4, dtype=torch.int32)
        _decode_row_metadata_kernel[(4,)](
            decode_lens,
            seq_lens,
            seq_lens.stride(0),
            seq_lens.shape[1],
            2,
            request_ids,
            row_lens,
            num_warps=1,
        )
        assert torch.equal(request_ids, torch.tensor([0, 1, 1, 0], dtype=torch.int32))
        assert torch.equal(row_lens, torch.tensor([6, 3, 4, 0], dtype=torch.int32))

        fill_lens = torch.tensor([3, 0], dtype=torch.int32)
        filled = torch.zeros(2, 5, dtype=torch.int32)
        _fill_valid_topk_indices_kernel[(2,)](
            filled,
            filled.stride(0),
            fill_lens,
            5,
            TOPK_POW2=8,
            num_warps=1,
        )
        assert torch.equal(
            filled,
            torch.tensor(
                [[0, 1, 2, -1, -1], [-1, -1, -1, -1, -1]], dtype=torch.int32
            ),
        )

        indices = torch.tensor(
            [[7, 3, 5, 0, 2, 6, 1, 4], [8, 1, 7, 2, 6, 3, 5, 4]],
            dtype=torch.int32,
        )
        lens = torch.tensor([9, 9], dtype=torch.int32)
        _sort_topk_indices(indices, lens, 8)
        assert torch.equal(
            indices,
            torch.tensor(
                [[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]],
                dtype=torch.int32,
            ),
        )
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_indexer_op_matches_torch_interpreter():
    """Cache insert plus decode/prefill top-k match a torch reference."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        import vllm.models.mistral.mistral_large5.nvidia.pascal_indexer as pascal
        from vllm.config import DeviceConfig, VllmConfig
        from vllm.forward_context import set_forward_context
        from vllm.v1.attention.backends.mla.indexer import (
            DeepseekV32IndexerMetadata,
            DeepseekV32IndexerPrefillChunkMetadata,
            DeepseekV32IndexerPrefillMetadata,
            DeepSeekV32IndexerDecodeMetadata,
        )

        torch.manual_seed(1)
        block_size, head_dim, heads = 4, 128, 4
        vllm_config = VllmConfig(device_config=DeviceConfig("cpu"))

        def slot_for(block_table, request, position):
            return (
                int(block_table[request, position // block_size]) * block_size
                + position % block_size
            )

        def reference_logits(cache, block_table, q, weights, request_ids, row_lens):
            width = int(row_lens.max())
            result = torch.full(
                (q.shape[0], width), -float("inf"), dtype=torch.float32
            )
            for row in range(q.shape[0]):
                for position in range(int(row_lens[row])):
                    request = int(request_ids[row])
                    block = int(block_table[request, position // block_size])
                    key = cache[block, position % block_size].float()
                    dots = (q[row].float() * key).sum(dim=-1)
                    result[row, position] = (
                        weights[row] * torch.relu(dots)
                    ).sum()
            return result

        def reference_topk(cache, block_table, q, weights, request_ids, row_lens, topk):
            logits = reference_logits(
                cache, block_table, q, weights, request_ids, row_lens
            )
            result = torch.full((q.shape[0], topk), -1, dtype=torch.int32)
            for row in range(q.shape[0]):
                count = min(topk, int(row_lens[row]))
                if count:
                    indices = logits[row, : int(row_lens[row])].topk(count).indices
                    result[row, :count] = indices.sort().values.to(torch.int32)
            return result

        def strided_cache(seed):
            torch.manual_seed(seed)
            backing = torch.randn(8, block_size, head_dim + 5).to(torch.bfloat16)
            return backing[:, :, :head_dim]

        # Native two-token speculative decode: seq_lens is [requests, next_n]
        # while q/top-k rows are flattened request-major.
        rows, topk, width = 4, 4, 6
        cache = strided_cache(2)
        cache.copy_(pascal.quantize_indexer_fp8(cache, 0.0, torch.bfloat16))
        block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        seq_lens = torch.tensor([[5, 6], [4, 5]], dtype=torch.int32)
        q = torch.randn(rows, heads, head_dim, dtype=torch.bfloat16) * 0.2
        k = torch.randn(rows, head_dim, dtype=torch.bfloat16) * 0.2
        weights = torch.randn(rows, heads, dtype=torch.float32) * 0.2
        positions = [4, 5, 3, 4]
        requests = [0, 0, 1, 1]
        slots = torch.tensor(
            [
                slot_for(block_table, request, position)
                for request, position in zip(requests, positions)
            ],
            dtype=torch.int64,
        )
        decode = DeepSeekV32IndexerDecodeMetadata(
            block_table=block_table,
            seq_lens=seq_lens,
            decode_lens=torch.tensor([2, 2], dtype=torch.int32),
            requires_padding=False,
            schedule_metadata=torch.empty(0, dtype=torch.int32),
            write_max_decode_len=2,
            query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        )
        metadata = DeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([6, 5], dtype=torch.int32),
            max_seq_len=width,
            slot_mapping=slots,
            num_decodes=2,
            num_decode_tokens=rows,
            num_prefills=0,
            num_prefill_tokens=0,
            decode=decode,
        )
        actual = torch.zeros(rows, topk, dtype=torch.int32)
        with set_forward_context({"indexer": metadata}, vllm_config):
            pascal.mistral_large5_pascal_sparse_attn_indexer(
                torch.empty(rows, 1),
                "indexer",
                cache,
                q,
                k,
                weights,
                0.37,
                True,
                0.0,
                0.0,
                topk,
                head_dim,
                width,
                actual,
            )
        quantized_q = pascal.quantize_indexer_fp8(q, 0.0, torch.bfloat16)
        quantized_k = pascal.quantize_indexer_fp8(k, 0.0, torch.bfloat16)
        for row, slot in enumerate(slots.tolist()):
            assert torch.equal(
                cache[slot // block_size, slot % block_size], quantized_k[row]
            )
        expected = reference_topk(
            cache,
            block_table,
            quantized_q,
            weights * 0.37,
            torch.tensor(requests, dtype=torch.int32),
            seq_lens.reshape(-1),
            topk,
        )
        assert torch.equal(actual, expected)

        # Two prefill requests in one packed chunk. Their row starts differ in
        # the flattened metadata but top-k positions are request-local.
        rows, topk, width = 4, 3, 5
        cache = strided_cache(3)
        block_table = torch.tensor([[4, 5], [6, 7]], dtype=torch.int32)
        q = torch.randn(rows, heads, head_dim, dtype=torch.bfloat16) * 0.2
        k = torch.randn(rows, head_dim, dtype=torch.bfloat16) * 0.2
        weights = torch.randn(rows, heads, dtype=torch.float32) * 0.2
        positions = [3, 4, 1, 2]
        requests = [0, 0, 1, 1]
        slots = torch.tensor(
            [
                slot_for(block_table, request, position)
                for request, position in zip(requests, positions)
            ],
            dtype=torch.int64,
        )
        starts = torch.tensor([0, 0, 5, 5], dtype=torch.int32)
        ends = torch.tensor([4, 5, 7, 8], dtype=torch.int32)
        cu_seq_lens = torch.tensor([0, 5, 8], dtype=torch.int32)
        chunk = DeepseekV32IndexerPrefillChunkMetadata(
            block_table=block_table,
            cu_seqlen_ks=starts,
            cu_seqlen_ke=ends,
            cu_seq_lens=cu_seq_lens,
            token_to_seq=torch.tensor([0] * 5 + [1] * 3, dtype=torch.int32),
            total_seq_lens=8,
            max_seqlen_k=width,
            token_start=0,
            token_end=rows,
            num_reqs=2,
            local_cu_seq_lens=cu_seq_lens,
            local_total_seq_lens=8,
            max_local_total_seq_lens=8,
        )
        metadata = DeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([5, 3], dtype=torch.int32),
            max_seq_len=width,
            slot_mapping=slots,
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=2,
            num_prefill_tokens=rows,
            prefill=DeepseekV32IndexerPrefillMetadata(chunks=[chunk]),
        )
        actual = torch.zeros(rows, topk, dtype=torch.int32)
        with set_forward_context({"indexer": metadata}, vllm_config):
            pascal.mistral_large5_pascal_sparse_attn_indexer(
                torch.empty(rows, 1),
                "indexer",
                cache,
                q,
                k,
                weights,
                1.0,
                False,
                0.0,
                0.0,
                topk,
                head_dim,
                width,
                actual,
            )
        expected = reference_topk(
            cache,
            block_table,
            q,
            weights,
            torch.tensor(requests, dtype=torch.int32),
            ends - starts,
            topk,
        )
        assert torch.equal(actual, expected)
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_indexer_decode_row_metadata():
    """Ragged native spec decode rows recover per-token lens and owners."""
    from vllm.models.mistral.mistral_large5.nvidia.pascal_indexer import (
        _decode_row_metadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
    )

    empty_i32 = torch.empty(0, dtype=torch.int32)
    flattened = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros(3, 1, dtype=torch.int32),
        seq_lens=torch.tensor([[5], [2], [7]], dtype=torch.int32),
        decode_lens=torch.ones(3, dtype=torch.int32),
        requires_padding=False,
        schedule_metadata=empty_i32,
    )
    request_ids, row_lens = _decode_row_metadata(flattened, 3, torch.device("cpu"))
    assert torch.equal(request_ids, torch.tensor([0, 1, 2], dtype=torch.int32))
    assert torch.equal(row_lens, torch.tensor([5, 2, 7], dtype=torch.int32))

    uniform = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros(2, 1, dtype=torch.int32),
        seq_lens=torch.tensor([[5, 6], [4, 5]], dtype=torch.int32),
        decode_lens=torch.tensor([2, 2], dtype=torch.int32),
        requires_padding=False,
        schedule_metadata=empty_i32,
        write_max_decode_len=2,
    )
    request_ids, row_lens = _decode_row_metadata(uniform, 4, torch.device("cpu"))
    assert torch.equal(request_ids, torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    assert torch.equal(row_lens, torch.tensor([5, 6, 4, 5], dtype=torch.int32))

    # The padded grid's first column starts max_decode_len tokens before the
    # final position, but a one-token row must use its own causal length.
    ragged = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros(2, 1, dtype=torch.int32),
        seq_lens=torch.tensor([[5, 6], [3, 4]], dtype=torch.int32),
        decode_lens=torch.tensor([1, 2], dtype=torch.int32),
        requires_padding=True,
        schedule_metadata=empty_i32,
        write_max_decode_len=2,
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
    )
    request_ids, row_lens = _decode_row_metadata(ragged, 4, torch.device("cpu"))
    assert torch.equal(request_ids, torch.tensor([0, 1, 1, 0], dtype=torch.int32))
    assert torch.equal(row_lens, torch.tensor([6, 3, 4, 0], dtype=torch.int32))

    # A padded plain-decode batch has the same (rows, 1) seq_lens shape as a
    # flattened batch, but its zero-length padding requests must not gain rows.
    padded_plain = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros(2, 1, dtype=torch.int32),
        seq_lens=torch.tensor([[25], [7]], dtype=torch.int32),
        decode_lens=torch.tensor([1, 0], dtype=torch.int32),
        requires_padding=True,
        schedule_metadata=empty_i32,
        write_max_decode_len=1,
        query_start_loc=torch.tensor([0, 1, 1], dtype=torch.int32),
    )
    request_ids, row_lens = _decode_row_metadata(padded_plain, 2, torch.device("cpu"))
    assert torch.equal(request_ids, torch.tensor([0, 0], dtype=torch.int32))
    assert torch.equal(row_lens, torch.tensor([25, 0], dtype=torch.int32))


def test_ml5_clamped_relu2_moe_activation_plumbing():
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )

    activation = MoEActivation.CLAMPED_RELU2_NO_MUL
    assert MoEActivation(activation.value) is activation
    assert not activation.is_gated
    moe_config = SimpleNamespace(
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        activation_clamped_relu2_limit=16.0,
    )
    quant_config = SimpleNamespace(
        gemm1_clamp_limit=None, gemm1_alpha=None, gemm1_beta=None
    )
    config = ApplyMoEActivationConfig.from_configs(moe_config, quant_config)
    assert config.activation_clamped_relu2_limit == 16.0


def test_ml5_clamped_relu2_flashinfer_activation_type():
    pytest.importorskip("flashinfer")
    from flashinfer.fused_moe.core import ActivationType

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_type,
    )

    if not hasattr(ActivationType, "ClampedRelu2"):
        with pytest.raises(ValueError, match="ClampedRelu2"):
            activation_to_flashinfer_type(MoEActivation.CLAMPED_RELU2_NO_MUL)
        return
    assert (
        activation_to_flashinfer_type(MoEActivation.CLAMPED_RELU2_NO_MUL)
        == ActivationType.ClampedRelu2
    )


def test_ml5_mxfp4_linear_scale_padding_is_zeroed():
    """Out-of-range transport bytes cannot leak into padded expert GEMMs."""
    torch.manual_seed(0)
    layer = torch.nn.Module()
    for name in ("w13_weight", "w2_weight"):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.full((2, 34, 128), 255, dtype=torch.uint8),
                requires_grad=False,
            ),
        )
    for name in ("w13_weight_scale", "w2_weight_scale"):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.full((2, 34, 8), 255, dtype=torch.uint8),
                requires_grad=False,
            ),
        )
    w13_weight = torch.randint(0, 256, (2, 32, 128), dtype=torch.uint8)
    w2_weight = torch.randint(0, 256, (2, 32, 128), dtype=torch.uint8)
    w13_scale = torch.randint(1, 255, (2, 32, 8), dtype=torch.uint8)
    w2_scale = torch.randint(1, 255, (2, 32, 8), dtype=torch.uint8)

    prepare_ml5_mxfp4_linear_routed_experts(
        layer, w13_weight, w2_weight, w13_scale, w2_scale
    )

    for name, transport in (
        ("w13_weight", w13_weight),
        ("w2_weight", w2_weight),
        ("w13_weight_scale", w13_scale),
        ("w2_weight_scale", w2_scale),
    ):
        param = layer.get_parameter(name)
        assert torch.equal(param[:, :32], transport)
        assert torch.count_nonzero(param[:, 32:]).item() == 0


def test_ml5_pascal_mxfp4_triton_kernel_numerics_interpreter():
    """The packed-nibble/E8M0 GEMM reproduces dequant+matmul without a GPU."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.mxfp4_triton_experts import (
            invoke_fused_moe_mxfp4_triton_kernel,
        )

        def decode_mxfp4(weight, scales):
            low = (weight & 0xF).to(torch.int32)
            high = (weight >> 4).to(torch.int32)
            magnitudes = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
            )

            def values(codes):
                sign = torch.where((codes & 8) != 0, -1.0, 1.0)
                return sign * magnitudes[codes & 7]

            scale_f32 = torch.ldexp(
                torch.ones_like(scales, dtype=torch.float32),
                scales.to(torch.int32) - 127,
            )
            scale_bytes = scale_f32.repeat_interleave(16, dim=2)
            out = torch.empty(
                *weight.shape[:2], weight.shape[2] * 2, dtype=torch.float32
            )
            out[:, :, 0::2] = values(low) * scale_bytes
            out[:, :, 1::2] = values(high) * scale_bytes
            return out

        torch.manual_seed(3)
        experts, intermediate, hidden, tokens, topk = 3, 64, 96, 3, 2
        hidden_states = torch.randn(tokens, hidden, dtype=torch.float16)
        w1 = torch.randint(
            0, 256, (experts, intermediate, hidden // 2), dtype=torch.uint8
        )
        w1_scale = torch.randint(
            118, 132, (experts, intermediate, hidden // 32), dtype=torch.uint8
        )
        w1_scale[1, 0, 0] = 0
        topk_ids = torch.tensor([[0, 2], [1, 0], [2, 1]], dtype=torch.int32)

        routed_rows = list(range(tokens * topk))
        blocks = []
        for expert in range(experts):
            rows = [
                row
                for row in routed_rows
                if topk_ids.flatten()[row].item() == expert
            ]
            rows += [tokens * topk] * (16 - len(rows))
            blocks.append(rows)
        sorted_token_ids = torch.tensor(sum(blocks, []), dtype=torch.int32)
        expert_ids = torch.arange(experts, dtype=torch.int32)
        num_tokens_post_padded = torch.tensor([16 * experts], dtype=torch.int32)
        config = {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 1,
            "num_warps": 4,
            "num_stages": 3,
        }

        gemm1_out = torch.full(
            (tokens, topk, intermediate), torch.nan, dtype=torch.float16
        )
        invoke_fused_moe_mxfp4_triton_kernel(
            hidden_states,
            w1,
            w1_scale,
            gemm1_out,
            None,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            False,
            topk,
            config,
            real_tl.float16,
        )
        w1_ref = decode_mxfp4(w1, w1_scale)
        gemm1_ref = torch.zeros_like(gemm1_out)
        for token in range(tokens):
            for slot in range(topk):
                expert = topk_ids[token, slot].item()
                gemm1_ref[token, slot] = (
                    hidden_states[token].float() @ w1_ref[expert].T
                ).to(torch.float16)
        assert torch.equal(gemm1_out, gemm1_ref)

        output_width = 64
        intermediate_states = torch.randn(
            tokens * topk, intermediate, dtype=torch.float16
        )
        w2 = torch.randint(
            0, 256, (experts, output_width, intermediate // 2), dtype=torch.uint8
        )
        w2_scale = torch.randint(
            118, 132, (experts, output_width, intermediate // 32), dtype=torch.uint8
        )
        router_weights = torch.rand(tokens * topk, dtype=torch.float16)
        gemm2_out = torch.zeros(tokens, topk, output_width, dtype=torch.float16)
        invoke_fused_moe_mxfp4_triton_kernel(
            intermediate_states,
            w2,
            w2_scale,
            gemm2_out,
            router_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            True,
            1,
            config,
            real_tl.float16,
        )
        w2_ref = decode_mxfp4(w2, w2_scale)
        gemm2_ref = torch.zeros_like(gemm2_out)
        for token in range(tokens):
            for slot in range(topk):
                row = token * topk + slot
                expert = topk_ids[token, slot].item()
                gemm2_ref[token, slot] = (
                    (intermediate_states[row].float() @ w2_ref[expert].T)
                    * router_weights[row].float()
                ).to(torch.float16)
        assert torch.equal(gemm2_out, gemm2_ref)
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_mxfp4_experts_apply_interpreter():
    """The modular path handles activation, router weights, EP masks, and reduction."""
    _run_fresh_python(
        r"""
        from unittest.mock import patch

        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        import vllm.models.mistral.mistral_large5.nvidia.mxfp4_triton_experts as mx
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
            mxfp4_w4a16_moe_quant_config,
        )
        from vllm.models.mistral.mistral_large5.nvidia.moe import clamped_relu2
        from vllm.platforms import current_platform

        def decode_mxfp4(weight, scales):
            low = (weight & 0xF).to(torch.int32)
            high = (weight >> 4).to(torch.int32)
            magnitudes = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
            )

            def values(codes):
                sign = torch.where((codes & 8) != 0, -1.0, 1.0)
                return sign * magnitudes[codes & 7]

            scale_f32 = torch.ldexp(
                torch.ones_like(scales, dtype=torch.float32),
                scales.to(torch.int32) - 127,
            ).repeat_interleave(16, dim=2)
            out = torch.empty(
                *weight.shape[:2], weight.shape[2] * 2, dtype=torch.float32
            )
            out[:, :, 0::2] = values(low) * scale_f32
            out[:, :, 1::2] = values(high) * scale_f32
            return out

        def align_block_size(topk_ids, block_size, num_experts, expert_map):
            flat = topk_ids.flatten()
            sentinel = flat.numel()
            rows_out = []
            expert_out = []
            total = 0
            for expert in range(num_experts):
                rows = [
                    row for row in range(sentinel) if flat[row].item() == expert
                ]
                for start in range(0, len(rows), block_size):
                    block = rows[start : start + block_size]
                    rows_out.extend(block + [sentinel] * (block_size - len(block)))
                    mapped = expert if expert_map is None else expert_map[expert].item()
                    expert_out.append(mapped)
                    total += block_size
            max_rows = sentinel + num_experts * (block_size - 1)
            sorted_ids = torch.full((max_rows,), sentinel, dtype=torch.int32)
            sorted_ids[: len(rows_out)] = torch.tensor(rows_out, dtype=torch.int32)
            max_blocks = -(-max_rows // block_size)
            expert_ids = torch.full((max_blocks,), -1, dtype=torch.int32)
            expert_ids[: len(expert_out)] = torch.tensor(expert_out, dtype=torch.int32)
            return sorted_ids, expert_ids, torch.tensor([total], dtype=torch.int32)

        def moe_sum(input, output, topk_ids=None, expert_map=None):
            output.zero_()
            for token in range(output.shape[0]):
                for slot in range(input.shape[1]):
                    expert = topk_ids[token, slot].item()
                    if expert < 0 or expert_map[expert].item() < 0:
                        continue
                    output[token] += input[token, slot]

        torch.manual_seed(5)
        with (
            patch.object(current_platform, "is_cuda", lambda: True),
            patch.object(current_platform, "is_cuda_alike", lambda: True),
        ):
            moe_config = FusedMoEConfig(
                num_experts=3,
                experts_per_token=2,
                hidden_dim=96,
                intermediate_size=64,
                num_local_experts=2,
                num_logical_experts=3,
                activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
                device="cuda",
                routing_method=RoutingMethodType.TopK,
                moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
                in_dtype=torch.float16,
                activation_clamped_relu2_limit=16.0,
            )

        local_experts, tokens, topk, intermediate, hidden = 2, 3, 2, 64, 96
        w1 = torch.randint(
            0, 256, (local_experts, intermediate, hidden // 2), dtype=torch.uint8
        )
        w1_scale = torch.randint(
            122, 125, (local_experts, intermediate, hidden // 32), dtype=torch.uint8
        )
        w2 = torch.randint(
            0, 256, (local_experts, hidden, intermediate // 2), dtype=torch.uint8
        )
        w2_scale = torch.randint(
            122, 125, (local_experts, hidden, intermediate // 32), dtype=torch.uint8
        )
        quant_config = mxfp4_w4a16_moe_quant_config(
            w1_scale=w1_scale, w2_scale=w2_scale
        )
        experts = mx.ClampedReLU2Mxfp4TritonExperts(moe_config, quant_config)
        mx.moe_align_block_size = align_block_size
        mx.ops.moe_sum = moe_sum

        hidden_states = torch.randn(tokens, hidden, dtype=torch.float16)
        topk_ids = torch.tensor([[0, 2], [1, 0], [2, 1]], dtype=torch.int32)
        topk_weights = torch.rand(tokens, topk, dtype=torch.float32)
        expert_map = torch.tensor([0, -1, 1], dtype=torch.int32)
        output = torch.full((tokens, hidden), torch.nan, dtype=torch.float16)
        workspace13 = torch.zeros((tokens, topk, hidden), dtype=torch.float16)
        workspace2 = torch.zeros_like(workspace13)
        experts.apply(
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.CLAMPED_RELU2_NO_MUL,
            3,
            expert_map,
            None,
            None,
            workspace13,
            workspace2,
            None,
            False,
        )

        w1_ref = decode_mxfp4(w1, w1_scale)
        w2_ref = decode_mxfp4(w2, w2_scale)
        reference_acc = torch.zeros(tokens, hidden, dtype=torch.float32)
        for token in range(tokens):
            for slot in range(topk):
                local_expert = expert_map[topk_ids[token, slot]].item()
                if local_expert < 0:
                    continue
                gemm1 = (
                    hidden_states[token].float() @ w1_ref[local_expert].T
                ).to(torch.float16)
                activated = clamped_relu2(gemm1, 16.0)
                gemm2 = (activated.float() @ w2_ref[local_expert].T).to(torch.float16)
                contribution = (
                    gemm2.float() * topk_weights[token, slot]
                ).to(torch.float16)
                reference_acc[token] += contribution.float()
        reference = reference_acc.to(torch.float16)
        torch.testing.assert_close(output, reference, rtol=2e-3, atol=3e-2)
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_mxfp4_triton_kernel_compiles_sm61():
    """Both routed-GEMM variants compile for sm61 within Pascal shared memory."""
    _run_fresh_python(
        r"""
        import triton as real_triton
        import triton.language as real_tl
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource, compile as triton_compile

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.mxfp4_triton_experts import (
            _fused_moe_mxfp4_kernel,
        )

        signature = {
            "a_ptr": "*fp16",
            "b_ptr": "*u8",
            "c_ptr": "*fp16",
            "b_scale_ptr": "*u8",
            "topk_weights_ptr": "*fp16",
            "sorted_token_ids_ptr": "*i32",
            "expert_ids_ptr": "*i32",
            "num_tokens_post_padded_ptr": "*i32",
            "N": "i32",
            "K": "i32",
            "EM": "i32",
            "num_valid_tokens": "i32",
            "stride_am": "i32",
            "stride_ak": "i32",
            "stride_be": "i32",
            "stride_bk": "i32",
            "stride_bn": "i32",
            "stride_cm": "i32",
            "stride_cn": "i32",
            "stride_bse": "i32",
            "stride_bsk": "i32",
            "stride_bsn": "i32",
            "BLOCK_SIZE_M": "constexpr",
            "BLOCK_SIZE_N": "constexpr",
            "BLOCK_SIZE_K": "constexpr",
            "GROUP_SIZE_M": "constexpr",
            "MUL_ROUTED_WEIGHT": "constexpr",
            "top_k": "constexpr",
            "compute_type": "constexpr",
        }
        for mul_routed_weight, topk in ((False, 2), (True, 1)):
            constexprs = {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 32,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 1,
                "MUL_ROUTED_WEIGHT": mul_routed_weight,
                "top_k": topk,
                "compute_type": real_tl.float16,
            }
            compiled = triton_compile(
                ASTSource(
                    _fused_moe_mxfp4_kernel,
                    signature=signature,
                    constexprs=constexprs,
                ),
                target=GPUTarget("cuda", 61, 32),
                options={"num_warps": 4, "num_stages": 3},
            )
            assert ".target sm_61" in compiled.asm["ptx"]
            assert compiled.metadata.shared <= 48 * 1024

        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            _downcast_to_mxfp,
        )

        quant_signature = {
            "mx_tensor_ptr": "*u8",
            "stride_mxt_outer": "i32",
            "stride_mxt_quant": "constexpr",
            "mx_scale_ptr": "*u8",
            "stride_mx_scale_outer": "i32",
            "stride_mx_scale_quant": "i32",
            "src_ptr": "*fp16",
            "stride_src_outer": "i32",
            "stride_src_quant": "i32",
            "outer_dim": "i32",
            "quant_dim": "i32",
            "BLOCK_SIZE_OUT_DIM": "constexpr",
            "BLOCK_SIZE_QUANT_DIM": "constexpr",
        }
        quant_compiled = triton_compile(
            ASTSource(
                _downcast_to_mxfp,
                signature=quant_signature,
                constexprs={
                    "stride_mxt_quant": 1,
                    "BLOCK_SIZE_OUT_DIM": 128,
                    "BLOCK_SIZE_QUANT_DIM": 32,
                },
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 8},
        )
        assert ".target sm_61" in quant_compiled.asm["ptx"]
        """
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_online_mxfp4_quantize_streams_cpu_staged_experts():
    """CPU-staged experts quantize on the accelerator, one expert at a time, to
    the same values as experts already on it."""
    from vllm.model_executor.layers.quantization.online.mxfp4 import (
        _quantize_mxfp4_moe_weight,
    )

    torch.manual_seed(0)
    weight = torch.randn(4, 256, 512, dtype=torch.bfloat16)
    q_cpu, s_cpu = _quantize_mxfp4_moe_weight(weight)
    q_gpu, s_gpu = _quantize_mxfp4_moe_weight(weight.cuda())
    assert q_cpu.device.type == s_cpu.device.type == "cuda"
    assert torch.equal(q_cpu, q_gpu)
    assert torch.equal(s_cpu, s_gpu)


@pytest.mark.parametrize(
    ("version", "safe"),
    [("0.7.6.post1", False), ("0.7.7", True), ("0.8.0rc1", True)],
)
def test_ml5_swap_ab_moe_pdl_gated_on_flashinfer_version(version: str, safe: bool):
    from vllm.models.mistral.mistral_large5.nvidia.flashinfer_cutedsl_mxfp4_moe import (  # noqa: E501
        swap_ab_pdl_is_safe,
    )

    assert swap_ab_pdl_is_safe(version) is safe


def test_ml5_routed_moe_overlap_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
):
    """Without VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1 the routed experts stay on the
    main stream, even when a policy file exists for their shape."""
    import json

    from vllm.models.mistral.mistral_large5.nvidia import routed_moe_overlap as rmo

    experts_cls = rmo._SUPPORTED_EXPERTS[0]
    moe_config = SimpleNamespace(
        num_experts=512,
        experts_per_token=10,
        hidden_dim=1536,
        intermediate_size_per_partition=1792,
    )
    monkeypatch.setattr(rmo, "_config_device_name", lambda: "NVIDIA_B300")
    name = rmo.policy_file_name(experts_cls, 512, 10, 1536, 1792)
    (tmp_path / name).write_text(
        json.dumps(
            {
                "side_all_reduce_max_tokens": 0,
                "green_min_tokens": 128,
                "clc_min_tokens": 128,
                "green_sm_count": 104,
            }
        )
    )
    monkeypatch.setenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP", raising=False)
    assert rmo._policy_for(experts_cls, moe_config) is None
    monkeypatch.setenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP", "1")
    policy = rmo._policy_for(experts_cls, moe_config)
    assert policy is not None and policy.green_sm_count == 104


@pytest.mark.parametrize("max_seq_len", [335872, 1048576])
def test_ml5_max_position_embeddings_from_max_seq_len(max_seq_len: int):
    """Real ML5 params.json has `max_seq_len` but no `max_position_embeddings`;
    the derived max length must follow `max_seq_len`, not the generic 128000."""
    params = _ml5_nano_params(with_vision=False)
    params["max_seq_len"] = max_seq_len
    params.pop("max_position_embeddings", None)
    text = adapt_config_dict(params, defaults={})
    assert text.max_position_embeddings == max_seq_len


def test_ml5_cudnn_gdp_prefill_casts_beta_logits_to_fp32(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify cuDNN GDP prefill casts BF16 beta_logits to FP32 before the kernel."""
    from vllm.models.mistral.mistral_large5.nvidia import gdp

    captured: dict[str, torch.Tensor] = {}

    def fake_run_gdp_fwd(q, k, v, decay, beta_logits, cu_seqlens, n_hh, **kwargs):
        del k, v, decay, cu_seqlens, n_hh, kwargs
        captured["beta_logits"] = beta_logits
        return (torch.zeros_like(q),)

    monkeypatch.setattr(
        gdp,
        "cudnn_gdp",
        SimpleNamespace(fprop_cache={}, run_gdp_fwd=fake_run_gdp_fwd),
        raising=False,
    )
    monkeypatch.setattr(gdp, "_GDP_IN_POOL_GRAPHS", {})

    tokens, heads, n_hh, dim = 4, 2, 2, 8
    q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    k = torch.zeros(tokens, heads, n_hh, dim, dtype=torch.bfloat16)
    v = torch.zeros(tokens, heads, n_hh, dim, dtype=torch.bfloat16)
    decay = torch.zeros(tokens, heads, dtype=torch.bfloat16)
    beta_logits = torch.full((tokens, heads, n_hh), 7.0, dtype=torch.bfloat16)
    a_log = torch.zeros(heads, dtype=torch.float32)
    dt_bias = torch.zeros(heads, dtype=torch.float32)
    ssm_state = torch.zeros(2, heads, dim, dim, dtype=torch.float32)
    state_indices = torch.tensor([0], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32)

    gdp.gated_delta_net_prefill_cudnn_in_pool(
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        None,
        ssm_state,
        state_indices,
        cu_seqlens,
    )
    assert captured["beta_logits"].dtype == torch.float32
    assert captured["beta_logits"].shape == (tokens, n_hh, heads)
    assert captured["beta_logits"].is_contiguous()


@pytest.mark.parametrize("quantization_value", [None, "omit"])
def test_ml5_bf16_packed_mxfp4_without_quantization_block(quantization_value):
    """BF16 checkpoints with converted.PackMxfp4RoutedExperts must select the
    BF16+MXFP4 routed-experts quantization config even without `quantization`."""
    params = _ml5_flash_params(with_vision=True)
    if quantization_value == "omit":
        params.pop("quantization", None)
    else:
        params["quantization"] = quantization_value
    params["converted"] = {"PackMxfp4RoutedExperts": True}

    cfg = adapt_config_dict(params, defaults={})
    assert cfg.quantization_config["quant_method"] == (
        "mistral_bf16_mxfp4_mxfp8_routed_experts"
    )
    assert (
        cfg.quantization_config["quantization"]["packed_mxfp4_routed_experts"] is True
    )


_MXFP8_TRUNK = {
    "qformat_weight": "fp8_e4m3",
    "qformat_act": "fp8_e4m3",
    "qscheme_weight": "BLOCK",
    "qscheme_act": "BLOCK",
    "block_size_in": 32,
    "block_size_out": 1,
    "use_ue8m0_for_qscales": True,
    "qdynamic_act": True,
}
_BF16_TRUNK_NAMES = [
    "layers.0.attention.wq.weight",
    "layers.12.experts.0.w1.weight",
    "layers.12.experts.0.w1.weight_scale",
]
_MXFP8_TRUNK_NAMES = [*_BF16_TRUNK_NAMES, "layers.12.attention.wq.qscale_weight"]


@pytest.mark.parametrize(
    ("packed", "param_names", "expected_method"),
    [
        # Release layout: params.json declares MXFP8, tensors are a BF16 trunk.
        (True, _BF16_TRUNK_NAMES, "mistral_bf16_mxfp4_mxfp8_routed_experts"),
        # Nano-style MXFP8 trunk layers ship qscale_weight: keep MXFP8.
        (True, _MXFP8_TRUNK_NAMES, "modelopt"),
        # Unpacked MXFP8 checkpoints are never touched.
        (False, _BF16_TRUNK_NAMES, "modelopt"),
        # Without tensor metadata there is nothing to contradict params.json.
        (True, [], "modelopt"),
    ],
)
def test_ml5_trunk_quantization_follows_stored_scales(
    packed: bool, param_names: list[str], expected_method: str
):
    params = _ml5_flash_params(with_vision=True)
    params["quantization"] = dict(_MXFP8_TRUNK)
    if packed:
        params["converted"] = {"PackMxfp4RoutedExperts": True}

    dropped = drop_trunk_quantization_without_scales(params, param_names)

    assert dropped is (expected_method != "modelopt")
    cfg = adapt_config_dict(params, defaults={})
    assert cfg.quantization_config["quant_method"] == expected_method


def test_ml5_sigmoid_bias_routing_resolves_padding_mask(
    monkeypatch: pytest.MonkeyPatch,
):
    """CUDA-graph padding rows from get_moe_padding_mask must route to -1 / 0."""
    from vllm.models.mistral.mistral_large5.nvidia import moe

    padding = torch.tensor([False, True, False, True])
    monkeypatch.setattr(moe, "get_moe_padding_mask", lambda n: padding[:n])

    gating = torch.randn(4, 16, dtype=torch.bfloat16)
    bias = torch.zeros(16, dtype=torch.float32)
    topk_weights, topk_ids = moe.sigmoid_bias_routing(
        hidden_states=torch.empty(0),
        gating_output=gating,
        topk=4,
        renormalize=True,
        router_biases=bias,
        routed_scale=1.0,
        bias_space="score",
    )
    assert torch.all(topk_ids[padding] == -1)
    assert torch.all(topk_weights[padding] == 0.0)
    assert torch.all(topk_ids[~padding] >= 0)
    assert torch.allclose(topk_weights[~padding].sum(dim=-1), torch.ones(2), atol=1e-5)


@pytest.mark.parametrize(
    ("family", "expected_cache_dtype"), [(60, "auto"), (90, "fp8_ds_mla")]
)
def test_ml5_sparse_mqa_kv_cache_default_by_capability(
    monkeypatch: pytest.MonkeyPatch, family: int, expected_cache_dtype: str
):
    """Pascal keeps auto (fp16) KV because e4m3 Triton kernels do not compile."""
    from vllm.model_executor.models import config as models_config

    monkeypatch.setattr(
        models_config.HybridAttentionMambaModelConfig,
        "verify_and_update_config",
        staticmethod(lambda _cfg: None),
    )
    monkeypatch.setattr(
        "vllm.models.mistral.mistral_large5.nvidia.fp8_scales."
        "exclude_ml5_modules_without_fp8_scales",
        lambda _cfg: None,
    )
    monkeypatch.setattr(
        models_config, "_set_deepseek_indexer_logits_dtype", lambda _cfg: None
    )
    monkeypatch.setattr(models_config.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        models_config.current_platform,
        "is_device_capability_family",
        lambda requested: requested == family,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=64),
            multimodal_config=None,
        ),
        kernel_config=SimpleNamespace(enable_flashinfer_autotune=False),
        compilation_config=SimpleNamespace(_attention_ops=[], splitting_ops=[]),
        cache_config=SimpleNamespace(
            cache_dtype="auto", user_specified_block_size=False, block_size=16
        ),
    )

    models_config.MistralLarge5ForCausalLMConfig.verify_and_update_config(cfg)

    assert cfg.cache_config.cache_dtype == expected_cache_dtype
    assert (
        "vllm::mistral_large5_pascal_sparse_attn_indexer"
        in cfg.compilation_config.splitting_ops
    )


def test_ml5_blackwell_vit_defaults_to_torch_sdpa(monkeypatch: pytest.MonkeyPatch):
    """Blackwell ML5 multimodal defaults mm_encoder_attn_backend to TORCH_SDPA
    without clobbering an explicit user choice or changing non-Blackwell GPUs."""
    from vllm.model_executor.models import config as models_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    def _make_vllm_config(mm_backend):
        text_cfg = SimpleNamespace(index_topk=None)
        mm_cfg = SimpleNamespace(mm_encoder_attn_backend=mm_backend)
        model_cfg = SimpleNamespace(
            hf_text_config=text_cfg,
            multimodal_config=mm_cfg,
            quantization=None,
        )
        return SimpleNamespace(
            model_config=model_cfg,
            quant_config=None,
            cache_config=SimpleNamespace(
                cache_dtype="auto", user_specified_block_size=False, block_size=16
            ),
            kernel_config=SimpleNamespace(enable_flashinfer_autotune=False),
            compilation_config=SimpleNamespace(_attention_ops=[], splitting_ops=[]),
        )

    monkeypatch.setattr(
        models_config.HybridAttentionMambaModelConfig,
        "verify_and_update_config",
        staticmethod(lambda _cfg: None),
    )
    monkeypatch.setattr(
        "vllm.models.mistral.mistral_large5.nvidia.fp8_scales."
        "exclude_ml5_modules_without_fp8_scales",
        lambda _cfg: None,
    )

    monkeypatch.setattr(models_config.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        models_config.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 100,
    )
    cfg = _make_vllm_config(None)
    models_config.MistralLarge5ForCausalLMConfig.verify_and_update_config(cfg)
    assert (
        cfg.model_config.multimodal_config.mm_encoder_attn_backend
        == AttentionBackendEnum.TORCH_SDPA
    )

    explicit = _make_vllm_config(AttentionBackendEnum.FLASH_ATTN)
    models_config.MistralLarge5ForCausalLMConfig.verify_and_update_config(explicit)
    assert (
        explicit.model_config.multimodal_config.mm_encoder_attn_backend
        == AttentionBackendEnum.FLASH_ATTN
    )

    monkeypatch.setattr(
        models_config.current_platform,
        "is_device_capability_family",
        lambda _fam: False,
    )
    hopper = _make_vllm_config(None)
    models_config.MistralLarge5ForCausalLMConfig.verify_and_update_config(hopper)
    assert hopper.model_config.multimodal_config.mm_encoder_attn_backend is None


def test_ml5_packed_mxfp4_auto_selects_without_user_quantization():
    """Packed MXFP4 checkpoints must auto-select the ML5 MXFP4 quant method when
    `--quantization` is omitted instead of being hijacked to `modelopt_mxfp8`."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    mxfp8_mxfp4 = "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
    bf16_mxfp4 = "mistral_bf16_mxfp4_mxfp8_routed_experts"

    def _resolve(quant_cfg: dict[str, Any], user_quant: str | None) -> str | None:
        # Mirror ModelConfig._verify_quantization override priority order.
        for cls in (
            MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
            MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
            ModelOptMxFp8Config,
        ):
            override = cls.override_quantization_method(quant_cfg, user_quant)
            if override is not None:
                return override
        return quant_cfg.get("quant_method")

    nano_packed = _ml5_nano_params(with_vision=True)
    nano_packed["converted"] = {"PackMxfp4RoutedExperts": True}
    nano_qcfg = adapt_config_dict(nano_packed, defaults={}).quantization_config
    assert _resolve(nano_qcfg, None) == mxfp8_mxfp4
    assert _resolve(nano_qcfg, mxfp8_mxfp4) == mxfp8_mxfp4
    assert _resolve(nano_qcfg, bf16_mxfp4) == bf16_mxfp4

    flash_packed = _ml5_flash_params(with_vision=True)
    flash_packed["quantization"] = None
    flash_packed["converted"] = {"PackMxfp4RoutedExperts": True}
    flash_qcfg = adapt_config_dict(flash_packed, defaults={}).quantization_config
    assert _resolve(flash_qcfg, None) == bf16_mxfp4
    assert _resolve(flash_qcfg, bf16_mxfp4) == bf16_mxfp4
    assert (
        MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.override_quantization_method(
            flash_qcfg, mxfp8_mxfp4
        )
        is None
    )

    nano_unpacked = _ml5_nano_params(with_vision=True)
    nano_unpacked_qcfg = adapt_config_dict(
        nano_unpacked, defaults={}
    ).quantization_config
    assert _resolve(nano_unpacked_qcfg, None) == "modelopt_mxfp8"
    assert _resolve(nano_unpacked_qcfg, mxfp8_mxfp4) == mxfp8_mxfp4


def test_ml5_humming_clamped_relu2_activation():
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
        apply_moe_activation_supported,
    )
    from vllm.model_executor.layers.quantization.utils.humming.activation import (
        get_humming_activation,
    )

    assert not apply_moe_activation_supported(MoEActivation.CLAMPED_RELU2_NO_MUL)
    with pytest.raises(ValueError, match="activation_clamped_relu2_limit"):
        get_humming_activation(MoEActivation.CLAMPED_RELU2_NO_MUL)

    act = get_humming_activation(
        MoEActivation.CLAMPED_RELU2_NO_MUL,
        ApplyMoEActivationConfig(activation_clamped_relu2_limit=16.0),
    )
    assert act["activation_type"] == "unary"
    assert "__float2bfloat16_rn((16.0f) * tanhf(a / (16.0f)))" in act["activation_impl"]


def test_ml5_humming_clamped_relu2_supported_and_guarded():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Static,
    )

    assert HummingIndexedExperts._supports_activation(
        MoEActivation.CLAMPED_RELU2_NO_MUL
    )
    auto_cfg = SimpleNamespace(
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        moe_backend="auto",
    )
    ok, reason = HummingIndexedExperts.is_supported_config(
        HummingIndexedExperts,
        auto_cfg,  # type: ignore[arg-type]
        kMxfp4Static,
        None,
        FusedMoEActivationFormat.PaddedStandard,
    )
    assert not ok and reason is not None and "requested" in reason


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "cfg_cls",
    [
        MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
        MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
    ],
)
def test_ml5_hopper_mxfp4_quant_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    cfg_cls: type[MistralModelOptMxfp4Mxfp8RoutedExpertsConfig],
    packed: bool,
):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.models.mistral.mistral_large5.nvidia import (
        mxfp4_routed_experts as mre,
    )

    assert cfg_cls.get_min_capability() == 90

    qcfg = cfg_cls.from_config(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["*lm_head"],
                "packed_mxfp4_routed_experts": packed,
            },
        }
    )

    sentinel_packed = object()
    sentinel_online = object()

    class _DummyPacked(Mxfp4MoEMethod):
        def __init__(self, *, moe: Any) -> None:
            self.tag = sentinel_packed
            self.moe = moe

    class _DummyOnline(mre.MistralHopperOnlineMxfp4MoEMethod):
        def __init__(self, *, moe: Any) -> None:
            self.tag = sentinel_online
            self.moe = moe

    monkeypatch.setattr(
        mre.current_platform, "is_device_capability", lambda cap: cap == 90
    )
    monkeypatch.setattr(mre, "Mxfp4MoEMethod", _DummyPacked)
    monkeypatch.setattr(mre, "MistralHopperOnlineMxfp4MoEMethod", _DummyOnline)

    fake_layer = object.__new__(RoutedExperts)
    fake_layer.moe_config = SimpleNamespace(moe_backend="humming")

    method = qcfg.get_quant_method(fake_layer, "model.layers.0.mlp.experts")
    if packed:
        assert isinstance(method, _DummyPacked) and method.tag is sentinel_packed
    else:
        assert isinstance(method, _DummyOnline) and method.tag is sentinel_online


@pytest.mark.parametrize(
    "cfg_cls",
    [
        MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
        MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
    ],
)
def test_ml5_pascal_mxfp4_quant_dispatch_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    cfg_cls: type[MistralModelOptMxfp4Mxfp8RoutedExpertsConfig],
):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.models.mistral.mistral_large5.nvidia import (
        mxfp4_routed_experts as mre,
    )

    monkeypatch.setattr(mre.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mre.current_platform,
        "is_device_capability_family",
        lambda family: family == 60,
    )
    monkeypatch.delenv("VLLM_PASCAL_MXFP4_MOE", raising=False)
    assert cfg_cls.get_min_capability() == 90

    monkeypatch.setenv("VLLM_PASCAL_MXFP4_MOE", "1")
    assert cfg_cls.get_min_capability() == 60
    qcfg = cfg_cls.from_config(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["*lm_head"],
            },
        }
    )
    assert qcfg.get_supported_act_dtypes() == [torch.float16]

    sentinel = object()

    class _DummyPascal:
        def __init__(self, *, moe: Any, packed: bool) -> None:
            self.tag = sentinel
            self.moe = moe
            self.packed = packed

    monkeypatch.setattr(mre, "MistralPascalMxfp4MoEMethod", _DummyPascal)
    fake_layer = object.__new__(RoutedExperts)
    fake_layer.moe_config = SimpleNamespace(moe_backend="auto")
    method = qcfg.get_quant_method(fake_layer, "model.layers.0.mlp.experts")
    assert isinstance(method, _DummyPascal)
    assert method.tag is sentinel
    assert method.packed is False


def test_ml5_pascal_mxfp4_method_accepts_clamped_relu2_config(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.models.mistral.mistral_large5.nvidia import (
        mxfp4_routed_experts as mre,
    )

    monkeypatch.setattr(mre.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(mre.current_platform, "is_cuda_alike", lambda: True)
    moe_config = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=768,
        intermediate_size=4096,
        num_local_experts=4,
        num_logical_experts=4,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
        activation_clamped_relu2_limit=16.0,
    )

    method = mre.MistralPascalMxfp4MoEMethod(moe=moe_config)

    assert method.experts_cls is mre.ClampedReLU2Mxfp4TritonExperts
    assert method.weight_block_size == [1, 32]
    assert method.maybe_roundup_sizes(
        768, 4096, torch.float16, moe_config.moe_parallel_config
    ) == (768, 4096)


def test_ml5_lm_head_weight_stays_fp16(monkeypatch: pytest.MonkeyPatch):
    """The untied head keeps the fp16 model dtype although logits compute in fp32.

    `unemb_logits_in_fp32` sets `head_dtype` float32, but nothing may pin or
    upcast the ParallelLMHead parameter itself: at vocab 262144 x 3072 an fp32
    head costs 1.5 GiB more than fp16 on the pipeline stage holding it.
    """
    import vllm.model_executor.layers.vocab_parallel_embedding as vocab_mod
    import vllm.model_executor.parameter as parameter_mod
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.utils.torch_utils import set_default_torch_dtype

    for module in (vocab_mod, parameter_mod):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_rank", lambda: 0, raising=False
        )
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: 1, raising=False
        )

    qcfg = MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.from_config(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["*lm_head"],
            },
        }
    )
    with set_default_torch_dtype(torch.float16):
        head = ParallelLMHead(96, 32, quant_config=qcfg, prefix="lm_head")
    assert head.weight.dtype == torch.float16

    # The consolidated checkpoint stores output.weight in BF16; loading it
    # converts into the fp16 parameter rather than replacing it.
    loaded = torch.randn(96, 32, dtype=torch.bfloat16)
    head.weight.weight_loader(head.weight, loaded)
    assert head.weight.dtype == torch.float16
    assert torch.equal(head.weight[:96], loaded.to(torch.float16))


def test_ml5_pascal_w8a16_quantize_roundtrip():
    """int8 groupwise quantization error stays within half a scale per element."""
    from vllm.models.mistral.mistral_large5.nvidia.w8a16_linear import (
        dequantize_int8_groupwise,
        quantize_int8_groupwise,
    )

    torch.manual_seed(0)
    weight = torch.randn(64, 3072, dtype=torch.float16) * 0.02
    weight[0].zero_()
    weight_int8, scales = quantize_int8_groupwise(weight, 16)
    assert weight_int8.dtype == torch.int8 and weight_int8.shape == weight.shape
    assert scales.dtype == torch.float32 and scales.shape == (64, 192)

    ref = dequantize_int8_groupwise(weight_int8, scales, 16)
    err = (ref - weight.float()).abs()
    scale_per_element = scales.repeat_interleave(16, dim=1)
    # Round-to-nearest bounded by half a scale; zero rows quantize to zeros.
    assert (err <= scale_per_element * 0.5 + 1e-6).all()
    assert (weight_int8[0] == 0).all()


def test_ml5_pascal_w8a16_kernel_numerics_interpreter():
    """The int8 dequant GEMM reproduces dequant+matmul without a GPU."""
    _run_fresh_python(
        r"""
        import torch
        import triton as real_triton
        import triton.language as real_tl

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.w8a16_linear import (
            dequantize_int8_groupwise,
            quantize_int8_groupwise,
            w8a16_gemm,
        )

        torch.manual_seed(0)
        for rows, cols, tokens in ((96, 64, 3), (32, 32, 1), (128, 192, 16),
                                   (64, 96, 33)):
            weight = torch.randn(rows, cols, dtype=torch.float16) * 0.05
            weight_int8, scales = quantize_int8_groupwise(weight, 16)
            x = torch.randn(tokens, cols, dtype=torch.float16)
            out = w8a16_gemm(x, weight_int8, scales, 16)
            ref = x.float() @ dequantize_int8_groupwise(
                weight_int8, scales, 16
            ).t()
            err = (out.float() - ref).abs().max().item()
            assert err < 1e-2, (rows, cols, tokens, err)
        """,
        triton_interpret=True,
    )


def test_ml5_pascal_w8a16_compiles_sm61():
    """The int8 dequant GEMM tile fits sm61 shared memory."""
    _run_fresh_python(
        r"""
        import triton as real_triton
        import triton.language as real_tl
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource, compile as triton_compile

        import vllm.triton_utils as wrapper

        wrapper.triton = real_triton
        wrapper.tl = real_tl
        wrapper.HAS_TRITON = True

        from vllm.models.mistral.mistral_large5.nvidia.w8a16_linear import (
            _w8a16_gemm_kernel,
            _w8a16_gemv_kernel,
        )

        def signature_of(kernel):
            signature = {}
            for param in kernel.params:
                if param.is_constexpr:
                    signature[param.name] = "constexpr"
                elif param.name in ("a_ptr", "c_ptr"):
                    signature[param.name] = "*fp16"
                elif param.name == "b_ptr":
                    signature[param.name] = "*i8"
                elif param.name == "s_ptr":
                    signature[param.name] = "*fp32"
                elif param.name.startswith("stride"):
                    signature[param.name] = "i64"
                else:
                    signature[param.name] = "i32"
            return signature

        for block_m, block_n, tokens in ((16, 32, 1), (16, 64, 8), (64, 64, 256)):
            compiled = triton_compile(
                ASTSource(
                    _w8a16_gemm_kernel,
                    signature=signature_of(_w8a16_gemm_kernel),
                    constexprs={
                        "GROUP_SIZE": 16,
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": 32,
                    },
                ),
                target=GPUTarget("cuda", 61, 32),
                options={"num_warps": 4, "num_stages": 2},
            )
            assert ".target sm_61" in compiled.asm["ptx"]
            assert compiled.metadata.shared < 48 * 1024

        # The single-token decode GEMV is the decode critical path.
        compiled = triton_compile(
            ASTSource(
                _w8a16_gemv_kernel,
                signature=signature_of(_w8a16_gemv_kernel),
                constexprs={
                    "GROUP_SIZE": 16,
                    "BLOCK_N": 16,
                    "BLOCK_K": 512,
                },
            ),
            target=GPUTarget("cuda", 61, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        assert ".target sm_61" in compiled.asm["ptx"]
        assert compiled.metadata.shared < 48 * 1024
        """
    )


def test_ml5_pascal_w8a16_gdn_dispatch_is_opt_in(monkeypatch: pytest.MonkeyPatch):
    """GDN projections quantize only with the env opt-in on Pascal."""
    from vllm.models.mistral.mistral_large5.nvidia import (
        mxfp4_routed_experts as mre,
    )
    from vllm.models.mistral.mistral_large5.nvidia.w8a16_linear import (
        PascalW8A16GDNLinearMethod,
    )

    monkeypatch.setattr(mre.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mre.current_platform,
        "is_device_capability_family",
        lambda family: family == 60,
    )

    qcfg = MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.from_config(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["model.layers.4.self_attn.*", "*lm_head"],
            },
        }
    )
    fake_linear = object.__new__(LinearBase)
    gdn_wqkv = "model.layers.4.self_attn.wqkv_gate"
    gdn_o_proj = "model.layers.4.self_attn.o_proj"

    monkeypatch.delenv("VLLM_PASCAL_W8A16_GDN", raising=False)
    assert isinstance(
        qcfg.get_quant_method(fake_linear, gdn_wqkv), UnquantizedLinearMethod
    )

    monkeypatch.setenv("VLLM_PASCAL_W8A16_GDN", "1")
    assert isinstance(
        qcfg.get_quant_method(fake_linear, gdn_wqkv), PascalW8A16GDNLinearMethod
    )
    assert isinstance(
        qcfg.get_quant_method(fake_linear, gdn_o_proj), PascalW8A16GDNLinearMethod
    )
    # Other excluded modules of the block (conv1d-shaped or small) stay BF16.
    assert isinstance(
        qcfg.get_quant_method(fake_linear, "model.layers.4.self_attn.conv1d"),
        UnquantizedLinearMethod,
    )


def test_ml5_pascal_w8a16_loads_through_layerwise_reload(
    monkeypatch: pytest.MonkeyPatch,
):
    """A real row-parallel layer loads fp16 and finishes as int8 plus scales."""
    import vllm.model_executor.layers.linear as linear_mod
    import vllm.model_executor.parameter as parameter_mod
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.model_loader.reload.layerwise import (
        record_metadata_for_reloading,
    )
    from vllm.models.mistral.mistral_large5.nvidia import (
        mxfp4_routed_experts as mre,
    )
    from vllm.models.mistral.mistral_large5.nvidia.w8a16_linear import (
        dequantize_int8_groupwise,
    )

    monkeypatch.setattr(mre.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mre.current_platform,
        "is_device_capability_family",
        lambda family: family == 60,
    )
    for module in (linear_mod, parameter_mod):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_rank", lambda: 0, raising=False
        )
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: 1, raising=False
        )
    monkeypatch.setenv("VLLM_PASCAL_W8A16_GDN", "1")
    qcfg = MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.from_config(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["model.layers.4.self_attn.*"],
            },
        }
    )

    layer = RowParallelLinear(
        32,
        64,
        bias=False,
        params_dtype=torch.float16,
        quant_config=qcfg,
        prefix="model.layers.4.self_attn.o_proj",
    )
    assert layer.weight.is_meta

    record_metadata_for_reloading(layer)
    torch.manual_seed(0)
    loaded = torch.randn(64, 32, dtype=torch.float16) * 0.02
    layer.weight.weight_loader(layer.weight, loaded)

    assert layer.weight.dtype == torch.int8
    assert layer.weight.shape == (64, 32)
    assert layer.weight_scale.dtype == torch.float32
    assert layer.weight_scale.shape == (64, 2)
    ref = dequantize_int8_groupwise(layer.weight, layer.weight_scale, 16)
    err = (ref - loaded.float()).abs()
    scale_per_element = layer.weight_scale.repeat_interleave(16, dim=1)
    assert (err <= scale_per_element * 0.5 + 1e-6).all()


def _decode_mxfp4_reference(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 reference dequantization of packed MXFP4 weights with E8M0 scales."""
    low = (weight & 0xF).to(torch.int32)
    high = (weight >> 4).to(torch.int32)
    magnitudes = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
    )

    def values(codes: torch.Tensor) -> torch.Tensor:
        sign = torch.where((codes & 8) != 0, -1.0, 1.0)
        return sign * magnitudes[codes & 7]

    scale_f32 = torch.ldexp(
        torch.ones_like(scales, dtype=torch.float32),
        scales.to(torch.int32) - 127,
    ).repeat_interleave(16, dim=2)
    out = torch.empty(*weight.shape[:2], weight.shape[2] * 2, dtype=torch.float32)
    out[:, :, 0::2] = values(low) * scale_f32
    out[:, :, 1::2] = values(high) * scale_f32
    return out


def _align_block_size_reference(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Host model of `moe_align_block_size` for the CPU dispatch tests."""
    flat = topk_ids.flatten()
    sentinel = flat.numel()
    rows_out: list[int] = []
    expert_out: list[int] = []
    total = 0
    for expert in range(num_experts):
        rows = [row for row in range(sentinel) if flat[row].item() == expert]
        for start in range(0, len(rows), block_size):
            block = rows[start : start + block_size]
            rows_out.extend(block + [sentinel] * (block_size - len(block)))
            mapped = expert if expert_map is None else expert_map[expert].item()
            expert_out.append(mapped)
            total += block_size
    max_rows = sentinel + num_experts * (block_size - 1)
    sorted_ids = torch.full((max_rows,), sentinel, dtype=torch.int32)
    sorted_ids[: len(rows_out)] = torch.tensor(rows_out, dtype=torch.int32)
    max_blocks = -(-max_rows // block_size)
    expert_ids = torch.full((max_blocks,), -1, dtype=torch.int32)
    expert_ids[: len(expert_out)] = torch.tensor(expert_out, dtype=torch.int32)
    return sorted_ids, expert_ids, torch.tensor([total], dtype=torch.int32)


def _mxfp4_moe_gemv_cpu_reference(
    out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    input_row_div: int,
) -> None:
    """Host model of the sm61 grouped MXFP4 GEMV op contract."""
    w32 = _decode_mxfp4_reference(weight, weight_scales)
    x32 = x.float()
    # `topk_weights` arrives route-major (tokens, top_k) or flat per route.
    route_weights = None if topk_weights is None else topk_weights.reshape(-1)
    for pos in range(int(num_tokens_post_padded.item())):
        route = int(sorted_token_ids[pos])
        expert = int(expert_ids[pos])
        if expert < 0:
            out[route].zero_()
            continue
        val = x32[route // input_row_div] @ w32[expert].T
        if route_weights is not None:
            val = val * route_weights[route].float()
        out[route] = val.to(torch.float16)


def _mxfp4_moe_prefill_cpu_reference(
    out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    input_row_div: int,
) -> None:
    """Host model of the sm61 grouped MXFP4 prefill op contract."""
    w32 = _decode_mxfp4_reference(weight, weight_scales)
    x32 = x.float()
    route_weights = None if topk_weights is None else topk_weights.reshape(-1)
    for pos in range(int(num_tokens_post_padded.item())):
        route = int(sorted_token_ids[pos])
        if route >= out.size(0):
            continue
        expert = int(expert_ids[pos // 8])
        if expert < 0:
            out[route].zero_()
            continue
        val = x32[route // input_row_div] @ w32[expert].T
        if route_weights is not None:
            val = val * route_weights[route].float()
        out[route] = val.to(torch.float16)


def _pascal_mxfp4_test_experts(
    monkeypatch: pytest.MonkeyPatch,
    local_experts: int = 2,
    intermediate: int = 64,
    hidden: int = 96,
    scale_dtype: torch.dtype = torch.uint8,
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.models.mistral.mistral_large5.nvidia import (
        mxfp4_triton_experts as mx,
    )

    monkeypatch.setattr(mx.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(mx.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        mx.current_platform,
        "is_device_capability_family",
        lambda family: family == 60,
    )
    monkeypatch.setenv("VLLM_PASCAL_MXFP4_MOE_GEMV", "1")
    monkeypatch.setenv("VLLM_PASCAL_MXFP4_MOE_PREFILL_GEMM", "1")
    moe_config = FusedMoEConfig(
        num_experts=3,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=local_experts,
        num_logical_experts=3,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
        activation_clamped_relu2_limit=16.0,
    )
    w1_scale = torch.randint(
        122, 125, (local_experts, intermediate, hidden // 32), dtype=torch.uint8
    ).to(scale_dtype)
    w2_scale = torch.randint(
        122, 125, (local_experts, hidden, intermediate // 32), dtype=torch.uint8
    ).to(scale_dtype)
    quant_config = mxfp4_w4a16_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale)
    return mx, mx.ClampedReLU2Mxfp4TritonExperts(moe_config, quant_config)


def test_ml5_pascal_mxfp4_gemv_dispatch_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
):
    """The sm61 grouped GEMV takes only fp16 decode shapes with linear scales."""
    mx, experts = _pascal_mxfp4_test_experts(monkeypatch)
    hidden, intermediate, local_experts = 96, 64, 2
    w1 = torch.randint(
        0, 256, (local_experts, intermediate, hidden // 2), dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (local_experts, hidden, intermediate // 2), dtype=torch.uint8
    )
    hidden_states = torch.randn(3, hidden, dtype=torch.float16)
    topk_weights = torch.rand(3, 2, dtype=torch.float32)

    assert experts._use_pascal_decode(hidden_states, w1, w2, topk_weights, None, None)

    monkeypatch.setenv("VLLM_PASCAL_MXFP4_MOE_GEMV", "0")
    assert not experts._use_pascal_decode(
        hidden_states, w1, w2, topk_weights, None, None
    )
    monkeypatch.setenv("VLLM_PASCAL_MXFP4_MOE_GEMV", "1")

    # Larger batches stay on the tl.dot kernel, whose 16-row tile amortizes.
    assert not experts._use_pascal_decode(
        torch.randn(9, hidden, dtype=torch.float16), w1, w2, topk_weights, None, None
    )
    assert not experts._use_pascal_decode(
        hidden_states.to(torch.bfloat16), w1, w2, topk_weights, None, None
    )
    assert not experts._use_pascal_decode(
        hidden_states, w1, w2, topk_weights.half(), None, None
    )
    # Non-linear (CuTe MMA) scales must keep the Triton kernel.
    _, cu_te_experts = _pascal_mxfp4_test_experts(
        monkeypatch, scale_dtype=torch.float32
    )
    assert not cu_te_experts._use_pascal_decode(
        hidden_states, w1, w2, topk_weights, None, None
    )
    monkeypatch.setattr(
        mx.current_platform,
        "is_device_capability_family",
        lambda family: False,
    )
    assert not experts._use_pascal_decode(
        hidden_states, w1, w2, topk_weights, None, None
    )


def test_ml5_pascal_mxfp4_gemv_apply_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
):
    """The grouped-GEMV apply path feeds w1/w2 with the right route metadata."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.models.mistral.mistral_large5.nvidia.moe import clamped_relu2

    mx, experts = _pascal_mxfp4_test_experts(monkeypatch)
    local_experts, tokens, topk, intermediate, hidden = 2, 3, 2, 64, 96
    w1 = torch.randint(
        0, 256, (local_experts, intermediate, hidden // 2), dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (local_experts, hidden, intermediate // 2), dtype=torch.uint8
    )
    monkeypatch.setattr(mx, "moe_align_block_size", _align_block_size_reference)
    monkeypatch.setattr(mx.ops, "mxfp4_moe_gemv", _mxfp4_moe_gemv_cpu_reference)
    monkeypatch.setattr(
        mx.ops,
        "moe_sum",
        lambda input, output, topk_ids=None, expert_map=None: output.copy_(
            input.float().sum(dim=1).to(output.dtype)
        ),
    )

    torch.manual_seed(5)
    hidden_states = torch.randn(tokens, hidden, dtype=torch.float16)
    topk_ids = torch.tensor([[0, 2], [1, 0], [2, 1]], dtype=torch.int32)
    topk_weights = torch.rand(tokens, topk, dtype=torch.float32)
    expert_map = torch.tensor([0, -1, 1], dtype=torch.int32)
    output = torch.full((tokens, hidden), torch.nan, dtype=torch.float16)
    workspace13 = torch.zeros((tokens, topk, hidden), dtype=torch.float16)
    workspace2 = torch.zeros_like(workspace13)
    experts.apply(
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.CLAMPED_RELU2_NO_MUL,
        3,
        expert_map,
        None,
        None,
        workspace13,
        workspace2,
        None,
        False,
    )

    w1_ref = _decode_mxfp4_reference(w1, experts.w1_scale)
    w2_ref = _decode_mxfp4_reference(w2, experts.w2_scale)
    reference_acc = torch.zeros(tokens, hidden, dtype=torch.float32)
    for token in range(tokens):
        for slot in range(topk):
            local_expert = expert_map[topk_ids[token, slot]].item()
            if local_expert < 0:
                continue
            gemm1 = (hidden_states[token].float() @ w1_ref[local_expert].T).to(
                torch.float16
            )
            activated = clamped_relu2(gemm1, 16.0)
            gemm2 = (activated.float() @ w2_ref[local_expert].T).to(torch.float16)
            contribution = (gemm2.float() * topk_weights[token, slot]).to(torch.float16)
            reference_acc[token] += contribution.float()
    reference = reference_acc.to(torch.float16)
    torch.testing.assert_close(output, reference, rtol=2e-3, atol=3e-2)


def test_ml5_pascal_mxfp4_prefill_dispatch_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
):
    """The multi-row sm61 kernel takes only fp16 prefill shapes and linear scales."""
    mx, experts = _pascal_mxfp4_test_experts(monkeypatch)
    hidden, intermediate, local_experts = 96, 64, 2
    w1 = torch.randint(
        0, 256, (local_experts, intermediate, hidden // 2), dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (local_experts, hidden, intermediate // 2), dtype=torch.uint8
    )
    hidden_states = torch.randn(9, hidden, dtype=torch.float16)
    topk_weights = torch.rand(9, 2, dtype=torch.float32)

    assert experts._use_pascal_prefill(hidden_states, w1, w2, topk_weights, None, None)

    monkeypatch.setenv("VLLM_PASCAL_MXFP4_MOE_PREFILL_GEMM", "0")
    assert not experts._use_pascal_prefill(
        hidden_states, w1, w2, topk_weights, None, None
    )
    monkeypatch.setenv("VLLM_PASCAL_MXFP4_MOE_PREFILL_GEMM", "1")

    # Decode-size batches remain on the grouped GEMV even during chunked prefill.
    assert not experts._use_pascal_prefill(
        torch.randn(8, hidden, dtype=torch.float16), w1, w2, topk_weights, None, None
    )
    assert not experts._use_pascal_prefill(
        hidden_states.to(torch.bfloat16), w1, w2, topk_weights, None, None
    )
    assert not experts._use_pascal_prefill(
        hidden_states, w1, w2, topk_weights.half(), None, None
    )
    _, cu_te_experts = _pascal_mxfp4_test_experts(
        monkeypatch, scale_dtype=torch.float32
    )
    assert not cu_te_experts._use_pascal_prefill(
        hidden_states, w1, w2, topk_weights, None, None
    )
    monkeypatch.setattr(
        mx.current_platform,
        "is_device_capability_family",
        lambda family: False,
    )
    assert not experts._use_pascal_prefill(
        hidden_states, w1, w2, topk_weights, None, None
    )


def test_ml5_pascal_mxfp4_prefill_apply_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
):
    """The grouped-prefill apply path feeds w1/w2 with block-eight metadata."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.models.mistral.mistral_large5.nvidia.moe import clamped_relu2

    mx, experts = _pascal_mxfp4_test_experts(monkeypatch)
    local_experts, tokens, topk, intermediate, hidden = 2, 9, 2, 64, 96
    w1 = torch.randint(
        0, 256, (local_experts, intermediate, hidden // 2), dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (local_experts, hidden, intermediate // 2), dtype=torch.uint8
    )
    monkeypatch.setattr(mx, "moe_align_block_size", _align_block_size_reference)
    monkeypatch.setattr(
        mx.ops, "mxfp4_moe_prefill_gemm", _mxfp4_moe_prefill_cpu_reference
    )
    monkeypatch.setattr(
        mx.ops,
        "moe_sum",
        lambda input, output, topk_ids=None, expert_map=None: output.copy_(
            input.float().sum(dim=1).to(output.dtype)
        ),
    )

    torch.manual_seed(6)
    hidden_states = torch.randn(tokens, hidden, dtype=torch.float16)
    topk_ids = torch.randint(0, 3, (tokens, topk), dtype=torch.int32)
    topk_weights = torch.rand(tokens, topk, dtype=torch.float32)
    expert_map = torch.tensor([0, -1, 1], dtype=torch.int32)
    output = torch.full((tokens, hidden), torch.nan, dtype=torch.float16)
    workspace13 = torch.zeros((tokens, topk, hidden), dtype=torch.float16)
    workspace2 = torch.zeros_like(workspace13)
    experts.apply(
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.CLAMPED_RELU2_NO_MUL,
        3,
        expert_map,
        None,
        None,
        workspace13,
        workspace2,
        None,
        False,
    )

    w1_ref = _decode_mxfp4_reference(w1, experts.w1_scale)
    w2_ref = _decode_mxfp4_reference(w2, experts.w2_scale)
    reference_acc = torch.zeros(tokens, hidden, dtype=torch.float32)
    for token in range(tokens):
        for slot in range(topk):
            local_expert = expert_map[topk_ids[token, slot]].item()
            if local_expert < 0:
                continue
            gemm1 = (hidden_states[token].float() @ w1_ref[local_expert].T).to(
                torch.float16
            )
            activated = clamped_relu2(gemm1, 16.0)
            gemm2 = (activated.float() @ w2_ref[local_expert].T).to(torch.float16)
            contribution = (gemm2.float() * topk_weights[token, slot]).to(torch.float16)
            reference_acc[token] += contribution.float()
    reference = reference_acc.to(torch.float16)
    torch.testing.assert_close(output, reference, rtol=2e-3, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_ml5_pascal_mxfp4_moe_gemv_matches_fp32_reference():
    """The sm61 grouped MXFP4 GEMV reproduces decode matmuls in fp32."""
    from vllm import _custom_ops as ops

    device = torch.device("cuda")
    topk = 2
    E, N, K = 5, 34, 64
    gen = torch.Generator(device="cpu").manual_seed(7)
    packed = torch.randint(0, 256, (E, N, K // 2), generator=gen, dtype=torch.uint8)
    scales = torch.randint(122, 127, (E, N, K // 32), generator=gen, dtype=torch.uint8)
    # E8M0 code zero is the 2**-127 subnormal scale.
    scales[1, 0, 0] = 0
    w32 = _decode_mxfp4_reference(packed, scales)
    packed_dev, scales_dev = packed.to(device), scales.to(device)

    for batch in (1, 2, 8):
        rows = batch * topk
        x = torch.randn(batch, K, generator=gen, dtype=torch.float32)
        x[:, ::17] *= 8.0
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
            for use_weights in (False, True):
                out = torch.empty(rows, N, dtype=torch.half, device=device)
                ops.mxfp4_moe_gemv(
                    out,
                    x,
                    packed_dev,
                    scales_dev,
                    sorted_ids,
                    expert_ids,
                    num_post,
                    weights if use_weights else None,
                    topk,
                )
                expected = torch.empty(rows, N, dtype=torch.float32)
                for pos in range(rows):
                    route = int(sorted_ids[pos].item())
                    val = (
                        x[route // topk].float().cpu()
                        @ w32[int(expert_ids[pos].item())].T
                    )
                    if use_weights:
                        val = val * weights[route].item()
                    expected[route] = val
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float().cpu(), expected, rtol=2e-2, atol=2e-2
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_ml5_pascal_mxfp4_moe_prefill_matches_fp32_reference():
    """The sm61 multi-row MXFP4 GEMM handles ragged expert blocks in fp32."""
    from vllm import _custom_ops as ops

    device = torch.device("cuda")
    topk = 2
    batch = 16
    rows = batch * topk
    gen = torch.Generator(device="cpu").manual_seed(17)
    counts = [1, 2, 3, 4, 5, 8, 9]
    E = len(counts)
    varied_experts = torch.cat(
        [
            torch.full((count,), expert, dtype=torch.int32)
            for expert, count in enumerate(counts)
        ]
    )
    assert varied_experts.numel() == rows

    for N, K, input_div in ((67, 160, topk), (45, 288, 1)):
        packed = torch.randint(0, 256, (E, N, K // 2), generator=gen, dtype=torch.uint8)
        scales = torch.randint(
            120, 126, (E, N, K // 32), generator=gen, dtype=torch.uint8
        )
        # Cover the E8M0 subnormal, minimum normal, unity-scale, all-zero
        # weights, and every sign/magnitude code in the first rows.
        scales[1, 0, 0] = 0
        scales[2, 0, 0] = 1
        scales[3, 0, 0] = 127
        packed[0, 0].zero_()
        packed[4, 0, :8] = torch.tensor(
            [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8
        )
        w32 = _decode_mxfp4_reference(packed, scales)
        packed_dev, scales_dev = packed.to(device), scales.to(device)

        x = torch.randn(rows, K, generator=gen, dtype=torch.float32)
        x[:, ::17] *= 8.0
        x[:, 1::19] *= -0.125
        x = x.half().to(device)

        for routing in ("varied", "single_expert", "invalid_expert"):
            if routing == "varied" or routing == "invalid_expert":
                topk_ids = varied_experts.view(batch, topk)
            else:
                topk_ids = torch.full((batch, topk), E - 1, dtype=torch.int32)
            sorted_cpu, experts_cpu, post_cpu = _align_block_size_reference(
                topk_ids, 8, E, None
            )
            if routing == "invalid_expert":
                experts_cpu[0] = -1
            sorted_ids = sorted_cpu.to(device)
            expert_ids = experts_cpu.to(device)
            num_post = post_cpu.to(device)
            weights = torch.rand(rows, generator=gen, dtype=torch.float32).to(device)

            for use_weights in (False, True):
                out = torch.full((rows, N), torch.nan, dtype=torch.half, device=device)
                ops.mxfp4_moe_prefill_gemm(
                    out,
                    x,
                    packed_dev,
                    scales_dev,
                    sorted_ids,
                    expert_ids,
                    num_post,
                    weights if use_weights else None,
                    input_div,
                )
                expected = torch.zeros(rows, N, dtype=torch.float32)
                for pos in range(int(post_cpu.item())):
                    route = int(sorted_cpu[pos].item())
                    if route >= rows:
                        continue
                    expert = int(experts_cpu[pos // 8].item())
                    if expert < 0:
                        continue
                    val = x[route // input_div].float().cpu() @ w32[expert].T
                    if use_weights:
                        val = val * weights[route].item()
                    expected[route] = val
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float().cpu(), expected, rtol=2e-3, atol=3e-2
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_pascal_fp16_gemv_fp32_output_matches_fp32_reference():
    """The fp32-output fp16 GEMV keeps the fp32 accumulation of the fp16 path."""
    from vllm import _custom_ops as ops

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(11)
    N, K = 34, 64
    weight = torch.randn(N, K, generator=gen, dtype=torch.float16).to(device)
    for batch in (1, 2, 8):
        x = torch.randn(batch, K, generator=gen, dtype=torch.float16).to(device)
        out_half = torch.empty(batch, N, dtype=torch.half, device=device)
        out_f32 = torch.empty(batch, N, dtype=torch.float32, device=device)
        ops.fp16_gemv(out_half, x, weight)
        ops.fp16_gemv(out_f32, x, weight)
        expected = x.float().cpu() @ weight.float().cpu().T
        torch.testing.assert_close(out_f32.cpu(), expected, rtol=1e-4, atol=1e-3)
        torch.testing.assert_close(
            out_half.float().cpu(), expected, rtol=2e-3, atol=2e-2
        )


def test_ml5_mtp_propagates_target_max_model_len(monkeypatch: pytest.MonkeyPatch):
    from vllm.models.mistral.mistral_large5.nvidia import mtp as mtp_mod
    from vllm.models.mistral.mistral_large5.nvidia.indexer import (
        _max_prefill_buffer_size,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        _prefill_workspace_rows,
    )

    draft_hf = SimpleNamespace(
        vocab_size=131072,
        hidden_size=256,
        softmax_tanh_gating=None,
    )
    draft_hf.get_text_config = lambda: draft_hf

    target_model_config = SimpleNamespace(
        max_model_len=1_048_576,
        get_total_num_hidden_layers=lambda: 40,
    )
    draft_model_config = SimpleNamespace(
        max_model_len=128_000,
        hf_config=draft_hf,
        hf_text_config=draft_hf,
    )
    vllm_config = SimpleNamespace(
        model_config=target_model_config,
        quant_config=None,
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=2),
        speculative_config=SimpleNamespace(
            draft_model_config=draft_model_config,
            draft_load_config=None,
        ),
        load_config=SimpleNamespace(load_format="auto"),
    )

    observed: dict[str, int] = {}

    class _DummyMTPModel(torch.nn.Module):
        def __init__(self, *, vllm_config: Any, **_kwargs: Any) -> None:
            super().__init__()
            observed["max_model_len"] = vllm_config.model_config.max_model_len
            observed["workspace_rows"] = _prefill_workspace_rows(vllm_config)
            observed["indexer_buf"] = _max_prefill_buffer_size(
                vllm_config, 132, torch.uint8
            )

    monkeypatch.setattr(mtp_mod, "MistralLarge5MTPModel", _DummyMTPModel)
    monkeypatch.setattr(mtp_mod, "get_draft_quant_config", lambda _cfg: None)
    monkeypatch.setattr(
        mtp_mod, "LogitsProcessor", lambda *_a, **_kw: torch.nn.Identity()
    )

    draft = mtp_mod.MistralLarge5MTP(vllm_config=vllm_config)  # type: ignore[arg-type]

    assert draft.lm_head is None
    assert observed["max_model_len"] == 1_048_576
    assert observed["workspace_rows"] == 1_048_576 * 2
    assert observed["indexer_buf"] == 1_048_576 * (576 * 2 // 132) * 2
    assert vllm_config.model_config is target_model_config
    assert draft_model_config.max_model_len == 128_000
