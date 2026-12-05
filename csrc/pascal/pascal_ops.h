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

// W8A16 dequantize GEMM: out[B,N] fp32 = x[B,kpad] fp16 @ (int8 weight
// [N,kpad] * fp32 scales [N,kpad/group])^T. group_size 0 = one scale per row,
// otherwise a multiple of 16 up to 512. B must be one of {1,2,4,8}.
void w8a16_gemm(torch::Tensor& out, torch::Tensor& x, torch::Tensor& weight,
                torch::Tensor& weight_scales, int64_t group_size);

// W8A8 grouped dp4a prefill GEMM: dynamically quantizes x[M,K] fp16 per token
// per 64-channel group and multiplies by the int8 weight [N,kpad] with fp32
// group scales [N,kpad/64]. Output is fp16 [M,N]; bias is an optional fp16
// [N] applied in the epilogue. Grouped int32 accumulation flushes through the
// scale product at every 64-channel boundary.
void w8a8_prefill_gemm(torch::Tensor& out, torch::Tensor& x,
                       torch::Tensor& weight, torch::Tensor& weight_scales,
                       const std::optional<torch::Tensor>& bias);
