#pragma once

#include <torch/extension.h>

void paged_attention_v1(
    torch::Tensor& out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks, const int64_t blocksparse_vert_stride,
    const int64_t blocksparse_block_size, const int64_t blocksparse_head_sliding_step);

void paged_attention_v2(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks, const int64_t blocksparse_vert_stride,
    const int64_t blocksparse_block_size, const int64_t blocksparse_head_sliding_step);

// Gated DeltaNet decode recurrence for pre-sm70 CUDA. One launch covers the
// whole decode batch: out [B, value_heads, 128] activation dtype, mixed_qkv
// post-conv packed rows [B, 2*key_heads*128 + value_heads*128], a/b gate
// inputs [B, value_heads] row-strided, A_log/dt_bias fp32 [value_heads],
// state [slots, value_heads, 128, 128] fp32/fp16 updated in place,
// ssm_state_indices int32 [B] device-side slot ids (<=0 marks padding).
void pascal_gdn_decode(torch::Tensor& out, torch::Tensor& mixed_qkv,
                       torch::Tensor& a, torch::Tensor& b,
                       torch::Tensor& A_log, torch::Tensor& dt_bias,
                       torch::Tensor& state,
                       torch::Tensor& ssm_state_indices, int64_t key_heads,
                       int64_t value_heads);
