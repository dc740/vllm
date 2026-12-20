# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pascal DSA indexer for Mistral Large 5.

sm60/61 has no DeepGEMM MQA-logits kernel and Triton cannot lower FP8
conversions there. This path keeps the checkpoint's FP8 indexer numerics by
round-tripping activations through software e4m3 quantization, then stores the
exactly representable dequantized values in a BF16 key cache. Scoring reads the
paged cache directly; CUDA row top-k uses the shared persistent radix kernel
for supported widths and torch otherwise.
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE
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
from vllm.v1.worker.workspace import current_workspace_manager

_FP8_E4M3_MAX = 448.0
_LOGITS_BLOCK_N = 32
_LOGITS_TILES_PER_PROG = 4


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
def _e4m3_rounded_f32(x: tl.tensor) -> tl.tensor:
    """X rounded like e4m3fn, represented again as fp32."""
    bits = x.to(tl.uint32, bitcast=True)
    sign = bits & 0x80000000
    abs_bits = bits & 0x7FFFFFFF
    exponent = abs_bits >> 23
    mantissa = abs_bits & 0x007FFFFF

    # Normal e4m3 values keep three significand bits. Rounding up out of the
    # mantissa increments the exponent, exactly as in the fp32 representation.
    kept = mantissa >> 20
    remainder = mantissa & 0x000FFFFF
    halfway = 0x00080000
    round_up = (remainder > halfway) | ((remainder == halfway) & ((kept & 1) != 0))
    kept = kept + round_up.to(tl.uint32)
    normal_exponent = exponent + (kept >> 3)
    normal_bits = (normal_exponent << 23) | ((kept & 7) << 20)

    # Below the minimum normal e4m3 exponent the format has a fixed ulp of
    # 2^-9. These values are small enough that floating-point floor/modulo
    # operations on their scaled integer are exact.
    abs_x = abs_bits.to(tl.float32, bitcast=True)
    scaled = abs_x * 512.0
    floor = tl.floor(scaled)
    fraction = scaled - floor
    floor_int = floor.to(tl.int32)
    round_subnormal = (fraction > 0.5) | ((fraction == 0.5) & ((floor_int & 1) != 0))
    subnormal = (floor + round_subnormal.to(tl.float32)) * (1.0 / 512.0)
    subnormal_bits = subnormal.to(tl.uint32, bitcast=True)

    result_bits = tl.where(exponent < 121, subnormal_bits, normal_bits)
    return (sign | result_bits).to(tl.float32, bitcast=True)


@triton.jit
def _quantize_e4m3_row(values: tl.tensor, amax_floor: tl.tensor) -> tl.tensor:
    amax = tl.max(tl.abs(values), axis=0)
    ratio = tl.div_rn(tl.maximum(amax, amax_floor), 448.0)
    scale_bits = (ratio.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.to(tl.float32, bitcast=True)
    quant_scale = tl.where(scale == 0.0, 0.0, tl.div_rn(1.0, scale))
    scaled = tl.minimum(tl.maximum(values * quant_scale, -448.0), 448.0)
    return _e4m3_rounded_f32(scaled) * scale


@triton.jit
def _pascal_indexer_quantize_cache_kernel(
    q_ptr: tl.tensor,
    q_s0: tl.tensor,
    q_s1: tl.tensor,
    q_out_ptr: tl.tensor,
    q_out_s0: tl.tensor,
    q_out_s1: tl.tensor,
    weights_ptr: tl.tensor,
    weights_s0: tl.tensor,
    weights_out_ptr: tl.tensor,
    weights_scale: tl.tensor,
    k_ptr: tl.tensor,
    k_s0: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    num_cache_tokens: tl.tensor,
    cache_ptr: tl.tensor,
    cache_block_size: tl.tensor,
    cache_block_stride: tl.tensor,
    cache_token_stride: tl.tensor,
    num_q_vectors: tl.tensor,
    q_amax_floor: tl.tensor,
    k_amax_floor: tl.tensor,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
) -> None:
    vector = tl.program_id(0)
    offsets = tl.arange(0, HEAD_DIM)
    if vector < num_q_vectors:
        q_row = vector // NUM_HEADS
        head = vector % NUM_HEADS
        values = tl.load(q_ptr + q_row.to(tl.int64) * q_s0 + head * q_s1 + offsets).to(
            tl.float32
        )
        quantized = _quantize_e4m3_row(values, q_amax_floor)
        tl.store(
            q_out_ptr + q_row.to(tl.int64) * q_out_s0 + head * q_out_s1 + offsets,
            quantized.to(q_out_ptr.dtype.element_ty),
        )
        weight = tl.load(weights_ptr + q_row.to(tl.int64) * weights_s0 + head)
        tl.store(
            weights_out_ptr + vector,
            weight.to(tl.float32) * weights_scale,
        )
    else:
        k_row = (vector - num_q_vectors).to(tl.int64)
        slot = tl.load(
            slot_mapping_ptr + k_row, mask=k_row < num_cache_tokens, other=-1
        )
        if slot >= 0:
            values = tl.load(k_ptr + k_row * k_s0 + offsets).to(tl.float32)
            quantized = _quantize_e4m3_row(values, k_amax_floor)
            slot = slot.to(tl.int64)
            block_idx = slot // cache_block_size
            block_offset = slot % cache_block_size
            cache_base = (
                block_idx * cache_block_stride + block_offset * cache_token_stride
            )
            tl.store(cache_ptr + cache_base + offsets, quantized)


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
    num_tile_programs: tl.tensor,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    REQUEST_IS_ROW: tl.constexpr,
) -> None:
    flat_id = tl.program_id(0)
    tile_program = flat_id % num_tile_programs
    row = (flat_id // num_tile_programs).to(tl.int64)
    row_len = tl.load(row_lens_ptr + row)
    first_tile = tile_program * TILES_PER_PROG
    if first_tile * BLOCK_N >= row_len:
        return

    request = row if REQUEST_IS_ROW else tl.load(request_ids_ptr + row).to(tl.int64)
    dim_offsets = tl.arange(0, HEAD_DIM)
    key_offsets_in_tile = tl.arange(0, BLOCK_N)
    last_tile = tl.minimum(first_tile + TILES_PER_PROG, tl.cdiv(row_len, BLOCK_N))
    for tile in tl.range(first_tile, last_tile, num_stages=1):
        key_offsets = tile * BLOCK_N + key_offsets_in_tile
        valid = key_offsets < row_len
        page_offsets = key_offsets // cache_block_size
        token_offsets = key_offsets % cache_block_size
        blocks = tl.load(
            block_table_ptr + request * block_table_stride + page_offsets,
            mask=valid,
            other=0,
        ).to(tl.int64)
        cache_bases = blocks * cache_block_stride + token_offsets * cache_token_stride
        keys = tl.load(
            cache_ptr + cache_bases[:, None] + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for head in tl.static_range(NUM_HEADS):
            query = tl.load(q_ptr + row * q_s0 + head * q_s1 + dim_offsets).to(
                tl.float32
            )
            dot = tl.sum(keys * query[None, :], axis=1)
            weight = tl.load(weights_ptr + row * weights_s0 + head).to(tl.float32)
            scores += weight * tl.maximum(dot, 0.0)
        tl.store(
            logits_ptr + row * logits_stride + key_offsets,
            scores,
            mask=valid & (key_offsets < width),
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


def quantize_q_write_k_cache(
    q: torch.Tensor,
    weights: torch.Tensor,
    weights_scale: float,
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_amax_floor: float,
    k_amax_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize q, scale weights, and insert quantized keys in one launch."""
    rows, num_heads, head_dim = q.shape
    q_out = torch.empty_like(
        q, dtype=kv_cache.dtype, memory_format=torch.contiguous_format
    )
    weights_out = torch.empty(rows, num_heads, dtype=torch.float32, device=q.device)
    if rows == 0:
        return q_out, weights_out
    assert q.stride(-1) == 1 and k.ndim == 2 and k.stride(-1) == 1
    assert weights.shape == (rows, num_heads) and weights.stride(-1) == 1
    assert kv_cache.ndim == 3 and kv_cache.stride(-1) == 1
    assert kv_cache.shape[2] == head_dim and k.shape == (rows, head_dim)
    num_q_vectors = rows * num_heads
    _pascal_indexer_quantize_cache_kernel[(num_q_vectors + rows,)](
        q,
        q.stride(0),
        q.stride(1),
        q_out,
        q_out.stride(0),
        q_out.stride(1),
        weights,
        weights.stride(0),
        weights_out,
        weights_scale,
        k,
        k.stride(0),
        slot_mapping,
        slot_mapping.shape[0],
        kv_cache,
        kv_cache.shape[1],
        kv_cache.stride(0),
        kv_cache.stride(1),
        num_q_vectors,
        q_amax_floor,
        k_amax_floor,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        num_warps=1,
    )
    return q_out, weights_out


def _launch_pascal_indexer_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    row_lens: torch.Tensor,
    logits: torch.Tensor,
    request_is_row: bool = False,
) -> None:
    rows, width = logits.shape
    if rows == 0 or width == 0:
        return
    num_heads, head_dim = q.shape[1:]
    assert q.stride(-1) == 1 and weights.stride(-1) == 1
    assert kv_cache.ndim == 3 and kv_cache.stride(-1) == 1
    assert logits.stride(-1) == 1
    # One wide x grid dimension also covers a 1M-token row's tile programs.
    num_tile_programs = triton.cdiv(width, _LOGITS_BLOCK_N * _LOGITS_TILES_PER_PROG)
    _pascal_indexer_logits_kernel[(rows * num_tile_programs,)](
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
        num_tile_programs,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_N=_LOGITS_BLOCK_N,
        TILES_PER_PROG=_LOGITS_TILES_PER_PROG,
        REQUEST_IS_ROW=request_is_row,
        num_warps=4,
    )


@triton.jit
def _fill_valid_topk_indices_kernel(
    indices_ptr: tl.tensor,
    row_stride: tl.tensor,
    row_lens_ptr: tl.tensor,
    topk: tl.tensor,
    TOPK_POW2: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_len = tl.load(row_lens_ptr + row)
    offsets = tl.arange(0, TOPK_POW2)
    indices = tl.where((offsets < row_len) & (offsets < topk), offsets, -1)
    tl.store(indices_ptr + row * row_stride + offsets, indices, mask=offsets < topk)


@triton.jit
def _sort_topk_indices_kernel(
    indices_ptr: tl.tensor,
    row_stride: tl.tensor,
    row_lens_ptr: tl.tensor,
    topk: tl.tensor,
    TOPK_POW2: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_len = tl.load(row_lens_ptr + row)
    if row_len <= topk:
        # persistent_topk's short-row path already emits 0..len-1, then -1.
        return
    offsets = tl.arange(0, TOPK_POW2)
    indices = tl.load(
        indices_ptr + row * row_stride + offsets, mask=offsets < topk, other=-1
    )
    indices = tl.where(indices < 0, 0x7FFFFFFF, indices)
    indices = tl.sort(indices)
    indices = tl.where(indices == 0x7FFFFFFF, -1, indices)
    tl.store(indices_ptr + row * row_stride + offsets, indices, mask=offsets < topk)


def _fill_valid_topk_indices(
    topk_indices: torch.Tensor, row_lens: torch.Tensor, topk_tokens: int
) -> None:
    rows = topk_indices.shape[0]
    if rows == 0:
        return
    if topk_indices.is_cuda:
        _fill_valid_topk_indices_kernel[(rows,)](
            topk_indices,
            topk_indices.stride(0),
            row_lens,
            topk_tokens,
            TOPK_POW2=triton.next_power_of_2(topk_tokens),
            num_warps=8,
        )
        return
    positions = torch.arange(topk_tokens, device=topk_indices.device)
    valid = positions.unsqueeze(0) < row_lens.unsqueeze(1)
    topk_indices.copy_(torch.where(valid, positions.unsqueeze(0), -1).to(torch.int32))


def _sort_topk_indices(
    topk_indices: torch.Tensor, row_lens: torch.Tensor, topk_tokens: int
) -> None:
    rows = topk_indices.shape[0]
    if rows == 0:
        return
    assert topk_indices.stride(-1) == 1
    _sort_topk_indices_kernel[(rows,)](
        topk_indices,
        topk_indices.stride(0),
        row_lens,
        topk_tokens,
        TOPK_POW2=topk_tokens,
        num_warps=8,
    )


def _torch_topk_ascending(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    """Exact-set row top-k, emitted as ascending valid positions then -1."""
    topk_indices.fill_(-1)
    rows, width = logits.shape
    count = min(topk_tokens, width)
    if rows == 0 or count == 0:
        return
    columns = torch.arange(width, device=logits.device)
    valid_columns = columns.unsqueeze(0) < row_lens.unsqueeze(1)
    valid_logits = torch.where(valid_columns, logits, -float("inf"))
    indices = valid_logits.topk(count, dim=1, sorted=False).indices
    valid = indices < row_lens.unsqueeze(1)
    max_index = torch.iinfo(indices.dtype).max
    sortable = torch.where(valid, indices, max_index)
    ascending = torch.sort(sortable, dim=1).values
    ascending = torch.where(ascending == max_index, -1, ascending)
    topk_indices[:, :count].copy_(ascending.to(torch.int32))


def _persistent_topk_ascending(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    max_seq_len: int,
) -> None:
    assert topk_indices.is_contiguous()
    (topk_workspace,) = current_workspace_manager().get_simultaneous(
        ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
    )
    torch.ops._C.persistent_topk(
        logits,
        row_lens,
        topk_indices,
        topk_workspace,
        topk_tokens,
        max_seq_len,
    )
    if max_seq_len > topk_tokens:
        _sort_topk_indices(topk_indices, row_lens, topk_tokens)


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
    request_is_row: bool = False,
) -> None:
    if q.shape[0] == 0 or width == 0:
        return
    if width <= topk_tokens:
        _fill_valid_topk_indices(topk_indices, row_lens, topk_tokens)
        return
    # Keep the logits tensor scoped to one row window so consecutive windows
    # reuse the same allocator block.
    logits = torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device)
    _launch_pascal_indexer_logits(
        q,
        weights,
        kv_cache,
        block_table,
        request_ids,
        row_lens,
        logits,
        request_is_row,
    )
    if logits.is_cuda and topk_tokens in (512, 1024, 2048):
        _persistent_topk_ascending(logits, row_lens, topk_indices, topk_tokens, width)
    else:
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
    request_is_row: bool = False,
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
            request_is_row,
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


@triton.jit
def _decode_row_metadata_kernel(
    decode_lens_ptr: tl.tensor,
    seq_lens_ptr: tl.tensor,
    seq_lens_stride: tl.tensor,
    seq_lens_width: tl.tensor,
    num_requests: tl.tensor,
    request_ids_ptr: tl.tensor,
    row_lens_ptr: tl.tensor,
) -> None:
    row = tl.program_id(0)
    running = 0
    request = 0
    local_offset = 0
    decode_len = 0
    live = False
    for req in range(num_requests):
        req_decode_len = tl.load(decode_lens_ptr + req)
        in_req = (row >= running) & (row < running + req_decode_len)
        request = tl.where(in_req, req, request)
        local_offset = tl.where(in_req, row - running, local_offset)
        decode_len = tl.where(in_req, req_decode_len, decode_len)
        live |= in_req
        running += req_decode_len

    final_len = tl.load(
        seq_lens_ptr + request * seq_lens_stride + seq_lens_width - 1
    ).to(tl.int32)
    row_len = final_len - decode_len + local_offset + 1
    row_len = tl.where(live, row_len, 0)
    tl.store(request_ids_ptr + row, request)
    tl.store(row_lens_ptr + row, tl.maximum(row_len, 0))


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
    num_requests = decode.decode_lens.shape[0]
    assert seq_lens.shape[0] == num_requests, (
        f"Decode seq_lens rows {seq_lens.shape[0]} do not match "
        f"decode_lens entries {num_requests}"
    )
    if device.type != "cuda":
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
        row_lens_torch = (
            final_lens[request_ids_long]
            - decode_lens[request_ids_long]
            + local_offsets
            + 1
        )
        row_lens_torch = torch.where(live, row_lens_torch, 0)
        return request_ids_long.to(torch.int32), row_lens_torch.clamp_min(0).to(
            torch.int32
        )
    request_ids = torch.empty(num_rows, dtype=torch.int32, device=device)
    row_lens = torch.empty(num_rows, dtype=torch.int32, device=device)
    _decode_row_metadata_kernel[(num_rows,)](
        decode.decode_lens,
        seq_lens,
        seq_lens.stride(0),
        seq_lens.shape[1],
        num_requests,
        request_ids,
        row_lens,
        num_warps=1,
    )
    return request_ids, row_lens


@eager_break_during_capture
def mistral_large5_pascal_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    weights_scale: float,
    use_fp8: bool,
    q_amax_floor: float,
    k_amax_floor: float,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    """ML5 Pascal indexer: quantize, cache insert, logits, and row top-k."""
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if not isinstance(attn_metadata, dict):
        # Profile and dummy runs: real prefill/decode windows are bounded by
        # the same logits budget used by the stock indexer.
        logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        _ = torch.empty(logits_bytes, dtype=torch.uint8, device=hidden_states.device)
        current_workspace_manager().get_simultaneous(
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        )
        return topk_indices_buffer

    metadata = attn_metadata[_resolve_layer_name(k_cache_prefix)]
    assert isinstance(metadata, DeepseekV32IndexerMetadata)
    assert q.ndim == 3 and q.shape[0] == hidden_states.shape[0]
    assert q.shape[2] == head_dim and weights.shape == q.shape[:2]
    assert kv_cache.numel() > 0, "indexer cache is not bound"

    slot_mapping = metadata.slot_mapping
    num_cache_tokens = slot_mapping.shape[0]
    assert k.shape[0] >= num_cache_tokens
    if use_fp8:
        q, weights = quantize_q_write_k_cache(
            q,
            weights,
            weights_scale,
            k,
            kv_cache,
            slot_mapping,
            q_amax_floor,
            k_amax_floor,
        )
    else:
        q = q.to(kv_cache.dtype)
        if num_cache_tokens:
            write_pascal_indexer_k_cache(
                k[:num_cache_tokens].to(kv_cache.dtype), kv_cache, slot_mapping
            )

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
        decode = metadata.decode
        request_is_row = (
            decode.seq_lens.shape[0] == rows
            and decode.seq_lens.shape[1] == 1
            and decode.seq_lens.stride(0) == 1
        )
        if request_is_row:
            row_lens = decode.seq_lens[:, 0]
            request_ids = row_lens
        else:
            request_ids, row_lens = _decode_row_metadata(
                decode, rows, hidden_states.device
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
            decode.block_table,
            request_ids,
            row_lens,
            width,
            topk_indices_buffer[:rows, :topk_tokens],
            topk_tokens,
            request_is_row,
        )

    return topk_indices_buffer


def _mistral_large5_pascal_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    weights_scale: float,
    use_fp8: bool,
    q_amax_floor: float,
    k_amax_floor: float,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    del hidden_states, k_cache_prefix, kv_cache, q, k, weights, weights_scale
    del use_fp8, q_amax_floor, k_amax_floor, topk_tokens, head_dim, max_model_len
    return topk_indices_buffer


direct_register_custom_op(
    op_name="mistral_large5_pascal_sparse_attn_indexer",
    op_func=mistral_large5_pascal_sparse_attn_indexer,
    mutates_args=["kv_cache", "topk_indices_buffer"],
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
        weights_scale: float,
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
        self.weights_scale = weights_scale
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
            self.weights_scale,
            self.use_fp8,
            self.q_amax_floor,
            self.k_amax_floor,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.topk_indices_buffer,
        )
