# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pascal DSA indexer for Mistral Large 5.

sm60/61 has no DeepGEMM MQA-logits kernel and Triton cannot lower FP8
conversions there. This path keeps the checkpoint's FP8 indexer numerics by
round-tripping activations through software e4m3 quantization, then stores the
exactly representable dequantized values in a BF16 key cache. Scoring reads the
paged cache directly; row top-k uses torch so it has no compiled-CUDA or
architecture-specific dependency.
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    dense_logits_rows,
)

_FP8_E4M3_MAX = 448.0
_LOGITS_BLOCK_N = 16


def is_pascal_indexer_supported() -> bool:
    return current_platform.is_cuda() and current_platform.is_device_capability_family(
        60
    )


def _ue8m0_scale_from_amax(
    amax: torch.Tensor, amax_floor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upward power-of-two scale and zero-safe reciprocal, as the CUDA path."""
    scale = torch.clamp_min(amax, amax_floor) / _FP8_E4M3_MAX
    scale_bits = (scale.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.view(torch.float32)
    quant_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    return scale, quant_scale


def quantize_indexer_fp8(
    values: torch.Tensor, amax_floor: float, output_dtype: torch.dtype
) -> torch.Tensor:
    """Dequantized e4m3 values with their UE8M0 scale folded back in.

    e4m3 carries at most four significand bits and the scale is a power of
    two, so the product is exact in BF16 apart from insignificant subnormal
    underflow at the bottom of BF16's exponent range.
    """
    values32 = values.float()
    amax = values32.abs().amax(dim=-1)
    scale, quant_scale = _ue8m0_scale_from_amax(amax, amax_floor)
    scaled = torch.clamp(
        values32 * quant_scale.unsqueeze(-1), min=-_FP8_E4M3_MAX, max=_FP8_E4M3_MAX
    )
    quantized = scaled.to(torch.float8_e4m3fn).float()
    return (quantized * scale.unsqueeze(-1)).to(output_dtype)


@triton.jit
def _pascal_indexer_k_cache_write_kernel(
    k_ptr: tl.tensor,
    k_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    num_cache_tokens: tl.tensor,
    cache_ptr: tl.tensor,
    cache_block_size: tl.tensor,
    cache_block_stride: tl.tensor,
    cache_token_stride: tl.tensor,
    HEAD_DIM: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(
        slot_mapping_ptr + token, mask=token < num_cache_tokens, other=-1
    ).to(tl.int64)
    if slot < 0:
        return
    offsets = tl.arange(0, HEAD_DIM)
    values = tl.load(k_ptr + token * k_stride + offsets)
    block_idx = slot // cache_block_size
    block_offset = slot % cache_block_size
    cache_base = block_idx * cache_block_stride + block_offset * cache_token_stride
    tl.store(cache_ptr + cache_base + offsets, values)


@triton.jit
def _pascal_indexer_logits_kernel(
    q_ptr: tl.tensor,
    q_s0: tl.tensor,
    q_s1: tl.tensor,
    weights_ptr: tl.tensor,
    weights_s0: tl.tensor,
    cache_ptr: tl.tensor,
    cache_block_size: tl.tensor,
    cache_block_stride: tl.tensor,
    cache_token_stride: tl.tensor,
    block_table_ptr: tl.tensor,
    block_table_stride: tl.tensor,
    request_ids_ptr: tl.tensor,
    row_lens_ptr: tl.tensor,
    logits_ptr: tl.tensor,
    logits_stride: tl.tensor,
    width: tl.tensor,
    num_key_tiles: tl.tensor,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    flat_id = tl.program_id(0)
    key_start = (flat_id % num_key_tiles) * BLOCK_N
    row = (flat_id // num_key_tiles).to(tl.int64)
    key_offsets = key_start + tl.arange(0, BLOCK_N)
    row_len = tl.load(row_lens_ptr + row)
    if key_start >= row_len:
        padding = tl.full((BLOCK_N,), float("-inf"), dtype=tl.float32)
        tl.store(
            logits_ptr + row * logits_stride + key_offsets,
            padding,
            mask=key_offsets < width,
        )
        return
    valid = key_offsets < row_len
    request = tl.load(request_ids_ptr + row).to(tl.int64)
    page_offsets = key_offsets // cache_block_size
    token_offsets = key_offsets % cache_block_size
    blocks = tl.load(
        block_table_ptr + request * block_table_stride + page_offsets,
        mask=valid,
        other=0,
    ).to(tl.int64)
    cache_bases = blocks * cache_block_stride + token_offsets * cache_token_stride
    dim_offsets = tl.arange(0, HEAD_DIM)
    keys = tl.load(
        cache_ptr + cache_bases[:, None] + dim_offsets[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    scores = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for head in tl.static_range(NUM_HEADS):
        query = tl.load(q_ptr + row * q_s0 + head * q_s1 + dim_offsets).to(tl.float32)
        dot = tl.sum(query[None, :] * keys, axis=1)
        weight = tl.load(weights_ptr + row * weights_s0 + head).to(tl.float32)
        scores += weight * tl.maximum(dot, 0.0)

    scores = tl.where(valid, scores, float("-inf"))
    tl.store(
        logits_ptr + row * logits_stride + key_offsets,
        scores,
        mask=key_offsets < width,
    )


def write_pascal_indexer_k_cache(
    k: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor
) -> None:
    """Write dequantized keys at the metadata's paged slots."""
    if k.shape[0] == 0 or slot_mapping.shape[0] == 0:
        return
    assert k.ndim == 2 and k.stride(-1) == 1
    assert kv_cache.ndim == 3 and kv_cache.stride(-1) == 1
    head_dim = k.shape[1]
    assert kv_cache.shape[2] == head_dim
    _pascal_indexer_k_cache_write_kernel[(k.shape[0],)](
        k,
        k.stride(0),
        slot_mapping,
        slot_mapping.shape[0],
        kv_cache,
        kv_cache.shape[1],
        kv_cache.stride(0),
        kv_cache.stride(1),
        HEAD_DIM=head_dim,
        num_warps=1,
    )


def _launch_pascal_indexer_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    row_lens: torch.Tensor,
    logits: torch.Tensor,
) -> None:
    rows, width = logits.shape
    if rows == 0 or width == 0:
        return
    num_heads, head_dim = q.shape[1:]
    assert q.stride(-1) == 1 and weights.stride(-1) == 1
    assert kv_cache.ndim == 3 and kv_cache.stride(-1) == 1
    assert logits.stride(-1) == 1
    # One wide x grid dimension also covers a 1M-token row's 65536 key tiles.
    num_key_tiles = triton.cdiv(width, _LOGITS_BLOCK_N)
    _pascal_indexer_logits_kernel[(rows * num_key_tiles,)](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        kv_cache,
        kv_cache.shape[1],
        kv_cache.stride(0),
        kv_cache.stride(1),
        block_table,
        block_table.stride(0),
        request_ids,
        row_lens,
        logits,
        logits.stride(0),
        width,
        num_key_tiles,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_N=_LOGITS_BLOCK_N,
        num_warps=4,
    )


def _torch_topk_ascending(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    """Exact-set row top-k, emitted as ascending valid positions then -1."""
    topk_indices.fill_(-1)
    width = logits.shape[1]
    count = min(topk_tokens, width)
    if logits.shape[0] == 0 or count == 0:
        return
    indices = logits.topk(count, dim=1, sorted=False).indices
    valid = indices < row_lens.unsqueeze(1)
    max_index = torch.iinfo(indices.dtype).max
    sortable = torch.where(valid, indices, max_index)
    ascending = torch.sort(sortable, dim=1).values
    ascending = torch.where(ascending == max_index, -1, ascending)
    topk_indices[:, :count].copy_(ascending.to(torch.int32))


def _score_topk_window(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    row_lens: torch.Tensor,
    width: int,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    if q.shape[0] == 0 or width == 0:
        return
    # Keep the logits tensor scoped to one row window so consecutive windows
    # reuse the same allocator block.
    logits = torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device)
    _launch_pascal_indexer_logits(
        q, weights, kv_cache, block_table, request_ids, row_lens, logits
    )
    _torch_topk_ascending(logits, row_lens, topk_indices, topk_tokens)


def _score_topk_rows(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    row_lens: torch.Tensor,
    width: int,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    width = max(1, int(width))
    rows_per_window = dense_logits_rows(width)
    for start in range(0, q.shape[0], rows_per_window):
        end = min(start + rows_per_window, q.shape[0])
        _score_topk_window(
            q[start:end],
            weights[start:end],
            kv_cache,
            block_table,
            request_ids[start:end],
            row_lens[start:end],
            width,
            topk_indices[start:end],
            topk_tokens,
        )


def _decode_logits_width(
    metadata: DeepseekV32IndexerMetadata,
    max_model_len: int,
    cudagraph_runtime_mode: CUDAGraphMode,
) -> int:
    """Decode logits width; FULL graphs freeze it at the model maximum."""
    if cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return max_model_len
    return min(max_model_len, max(1, metadata.max_seq_len))


def _prefill_request_ids(chunk) -> torch.Tensor:
    assert chunk.local_cu_seq_lens is not None
    request_ids = (
        torch.searchsorted(chunk.local_cu_seq_lens, chunk.cu_seqlen_ks, right=True) - 1
    )
    return request_ids.clamp(min=0, max=chunk.num_reqs - 1).to(torch.int32)


def _decode_row_metadata(
    decode,
    num_rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flattened request ids and causal row lengths of decode tokens."""
    seq_lens = decode.seq_lens
    if num_rows == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return empty, empty
    assert seq_lens.ndim == 2, "Pascal indexer expects 2D decode seq_lens"
    # Flattened rows have one one-token decode_lens entry per row, so the
    # cumulative mapping below reduces them to row i owned by expanded row i.
    num_requests = decode.decode_lens.shape[0]
    assert seq_lens.shape[0] == num_requests, (
        f"Decode seq_lens rows {seq_lens.shape[0]} do not match "
        f"decode_lens entries {num_requests}"
    )
    # Native rows are flat request-major rows followed by any CUDA-graph
    # padding. The padded seq_lens grid holds the request's final length in its
    # last column; row i of a request with d tokens sees final - d + i + 1 keys.
    decode_lens = decode.decode_lens[:num_requests]
    cumsum = torch.cumsum(decode_lens, dim=0)
    flat_rows = torch.arange(num_rows, device=device)
    request_ids_long = torch.searchsorted(cumsum, flat_rows, right=True)
    live = flat_rows < cumsum[-1]
    request_ids_long = torch.where(
        live, request_ids_long.clamp(max=num_requests - 1), 0
    )
    row_starts = cumsum[request_ids_long] - decode_lens[request_ids_long]
    local_offsets = flat_rows - row_starts
    final_lens = seq_lens[:, -1].to(torch.int64)
    row_lens = (
        final_lens[request_ids_long] - decode_lens[request_ids_long] + local_offsets + 1
    )
    row_lens = torch.where(live, row_lens, 0)
    return request_ids_long.to(torch.int32), row_lens.clamp_min(0).to(torch.int32)


@eager_break_during_capture
def mistral_large5_pascal_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    use_fp8: bool,
    q_amax_floor: float,
    k_amax_floor: float,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    """ML5 Pascal indexer: quantize, cache insert, logits, and row top-k."""
    if use_fp8:
        q = quantize_indexer_fp8(q, q_amax_floor, kv_cache.dtype)
        k = quantize_indexer_fp8(k, k_amax_floor, kv_cache.dtype)
    else:
        k = k.to(kv_cache.dtype)

    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if not isinstance(attn_metadata, dict):
        # Profile and dummy runs: real prefill/decode windows are bounded by
        # the same logits budget used by the stock indexer.
        logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        _ = torch.empty(logits_bytes, dtype=torch.uint8, device=hidden_states.device)
        return topk_indices_buffer

    metadata = attn_metadata[_resolve_layer_name(k_cache_prefix)]
    assert isinstance(metadata, DeepseekV32IndexerMetadata)
    assert q.ndim == 3 and q.shape[0] == hidden_states.shape[0]
    assert q.shape[2] == head_dim and weights.shape == q.shape[:2]
    assert kv_cache.numel() > 0, "indexer cache is not bound"

    slot_mapping = metadata.slot_mapping
    num_cache_tokens = slot_mapping.shape[0]
    assert k.shape[0] >= num_cache_tokens
    if num_cache_tokens:
        write_pascal_indexer_k_cache(k[:num_cache_tokens], kv_cache, slot_mapping)

    topk_indices_buffer[: hidden_states.shape[0]] = -1

    prefill_metadata = metadata.prefill
    if prefill_metadata is not None and prefill_metadata.chunks:
        assert prefill_metadata.shardq_split is None, (
            "The Pascal ML5 indexer does not support ShardQ prefill"
        )
        for chunk in prefill_metadata.chunks:
            row_start, row_end = chunk.token_start, chunk.token_end
            rows = row_end - row_start
            topk_out = topk_indices_buffer[row_start:row_end, :topk_tokens]
            if rows == 0 or chunk.local_total_seq_lens == 0:
                topk_out.fill_(-1)
                continue
            request_ids = _prefill_request_ids(chunk)
            row_lens = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
            _score_topk_rows(
                q[row_start:row_end],
                weights[row_start:row_end],
                kv_cache,
                chunk.block_table,
                request_ids,
                row_lens,
                chunk.max_seqlen_k,
                topk_out,
                topk_tokens,
            )

    if metadata.num_decodes > 0 and metadata.decode is not None:
        rows = metadata.num_decode_tokens
        request_ids, row_lens = _decode_row_metadata(
            metadata.decode, rows, hidden_states.device
        )
        width = _decode_logits_width(
            metadata,
            max_model_len,
            forward_context.cudagraph_runtime_mode,
        )
        _score_topk_rows(
            q[:rows],
            weights[:rows],
            kv_cache,
            metadata.decode.block_table,
            request_ids,
            row_lens,
            width,
            topk_indices_buffer[:rows, :topk_tokens],
            topk_tokens,
        )

    return topk_indices_buffer


def _mistral_large5_pascal_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    use_fp8: bool,
    q_amax_floor: float,
    k_amax_floor: float,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    del hidden_states, k_cache_prefix, kv_cache, q, k, weights
    del use_fp8, q_amax_floor, k_amax_floor, topk_tokens, head_dim, max_model_len
    return topk_indices_buffer


direct_register_custom_op(
    op_name="mistral_large5_pascal_sparse_attn_indexer",
    op_func=mistral_large5_pascal_sparse_attn_indexer,
    mutates_args=["topk_indices_buffer"],
    fake_impl=_mistral_large5_pascal_sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


class PascalSparseAttnIndexer(nn.Module):
    """Single-rank Pascal sparse-indexer op used by Mistral Large 5."""

    def __init__(
        self,
        k_cache,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        topk_indices_buffer: torch.Tensor,
        use_fp8: bool,
        q_amax_floor: float,
        k_amax_floor: float,
    ) -> None:
        super().__init__()
        parallel_config = get_current_vllm_config().parallel_config
        if (
            parallel_config.prefill_context_parallel_size != 1
            or parallel_config.decode_context_parallel_size != 1
        ):
            raise NotImplementedError(
                "The Pascal ML5 indexer does not support context parallelism"
            )
        self.k_cache = k_cache
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.topk_indices_buffer = topk_indices_buffer
        self.use_fp8 = use_fp8
        self.q_amax_floor = q_amax_floor
        self.k_amax_floor = k_amax_floor

    def forward(
        self,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        return torch.ops.vllm.mistral_large5_pascal_sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q,
            k,
            weights,
            self.use_fp8,
            self.q_amax_floor,
            self.k_amax_floor,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.topk_indices_buffer,
        )
