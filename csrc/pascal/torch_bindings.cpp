// Pascal paged-attention op registrations.
#include <torch/library.h>

#include "core/registration.h"
#include "pascal_ops.h"

TORCH_LIBRARY_FRAGMENT(_pascal_C, ops) {
  ops.def(
      "paged_attention_v1(Tensor! out, Tensor query, Tensor key_cache, "
      "Tensor value_cache, int num_kv_heads, float scale, Tensor block_tables, "
      "Tensor seq_lens, int block_size, int max_seq_len, Tensor? alibi_slopes, "
      "str kv_cache_dtype, Tensor k_scale, Tensor v_scale, int tp_rank, "
      "int blocksparse_local_blocks, int blocksparse_vert_stride, "
      "int blocksparse_block_size, int blocksparse_head_sliding_step) -> ()");
  ops.impl("paged_attention_v1", torch::kCUDA, &paged_attention_v1);

  ops.def(
      "paged_attention_v2(Tensor! out, Tensor! exp_sums, Tensor! max_logits, "
      "Tensor! tmp_out, Tensor query, Tensor key_cache, Tensor value_cache, "
      "int num_kv_heads, float scale, Tensor block_tables, Tensor seq_lens, "
      "int block_size, int max_seq_len, Tensor? alibi_slopes, "
      "str kv_cache_dtype, Tensor k_scale, Tensor v_scale, int tp_rank, "
      "int blocksparse_local_blocks, int blocksparse_vert_stride, "
      "int blocksparse_block_size, int blocksparse_head_sliding_step) -> ()");
  ops.impl("paged_attention_v2", torch::kCUDA, &paged_attention_v2);

  ops.def(
      "w8a16_gemm(Tensor! out, Tensor x, Tensor weight, "
      "Tensor weight_scales, int group_size) -> ()");
  ops.impl("w8a16_gemm", torch::kCUDA, &w8a16_gemm);

  ops.def(
      "w8a16_moe_gemv(Tensor! out, Tensor x, Tensor weight, "
      "Tensor weight_scales, Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, Tensor? topk_weights, "
      "int input_row_div, int group_size, int padded_batch, "
      "int rows_per_warp) -> ()");
  ops.impl("w8a16_moe_gemv", torch::kCUDA, &w8a16_moe_gemv);

  ops.def(
      "mxfp4_moe_gemv(Tensor! out, Tensor x, Tensor weight, "
      "Tensor weight_scales, Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, Tensor? topk_weights, "
      "int input_row_div) -> ()");
  ops.impl("mxfp4_moe_gemv", torch::kCUDA, &mxfp4_moe_gemv);

  ops.def(
      "mxfp4_moe_prefill_gemm(Tensor! out, Tensor x, Tensor weight, "
      "Tensor weight_scales, Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, Tensor? topk_weights, "
      "int input_row_div) -> ()");
  ops.impl("mxfp4_moe_prefill_gemm", torch::kCUDA, &mxfp4_moe_prefill_gemm);

  ops.def(
      "w8a8_prefill_gemm(Tensor! out, Tensor x, Tensor weight, "
      "Tensor weight_scales, Tensor? bias) -> ()");
  ops.impl("w8a8_prefill_gemm", torch::kCUDA, &w8a8_prefill_gemm);

  ops.def(
      "w8a8_moe_prefill_gemm(Tensor! out, Tensor x, Tensor weight, "
      "Tensor weight_scales, Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, Tensor? topk_weights, "
      "int input_row_div) -> ()");
  ops.impl("w8a8_moe_prefill_gemm", torch::kCUDA, &w8a8_moe_prefill_gemm);

  ops.def("fp16_gemv(Tensor! out, Tensor x, Tensor weight) -> ()");
  ops.impl("fp16_gemv", torch::kCUDA, &fp16_gemv);

  ops.def(
      "pascal_gdn_decode(Tensor! out, Tensor mixed_qkv, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor! state, Tensor ssm_state_indices, "
      "int key_heads, int value_heads) -> ()");
  ops.impl("pascal_gdn_decode", torch::kCUDA, &pascal_gdn_decode);

  ops.def(
      "pascal_gdp_decode(Tensor! out, Tensor mixed_qkv, Tensor decay_logits, "
      "Tensor beta_logits, Tensor A_log, Tensor dt_bias, Tensor! state, "
      "Tensor ssm_state_indices, int heads, int num_householder, "
      "float? decay_lower_bound=None) -> ()");
  ops.impl("pascal_gdp_decode", torch::kCUDA, &pascal_gdp_decode);

  ops.def(
      "pascal_qsa_sparse_attention(Tensor! out, Tensor query, Tensor "
      "key_cache, "
      "Tensor value_cache, Tensor indices, Tensor block_table, "
      "Tensor token_to_req, Tensor output_gate, int chunks, int q_tile, "
      "float softmax_scale) -> ()");
  ops.impl("pascal_qsa_sparse_attention", torch::kCUDA,
           &pascal_qsa_sparse_attention);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
