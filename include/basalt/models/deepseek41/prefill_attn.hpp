// include/basalt/models/deepseek41/prefill_attn.hpp - tensor-core sparse MQA for prompt chunks.
#pragma once

#include "basalt/models/deepseek41/attn.hpp"

namespace basalt::models::deepseek41 {

/// sparse_mqa with the scores and the weighted sum on fp16 tensor cores (fp32 accumulate, fp32 softmax). Same
/// arguments, workspace and result layout as sparse_mqa; the latents are the caches' (Fp8 window and Fp4 compressed,
/// whose values are exact in fp16, or F16 both). Queries and the softmax weights are rounded to fp16.
/// When `workspace` is non-null (sized >= sparse_mqa_tc_union_bytes(a.n_tokens, a.n_sel)), `a.n_tokens >= 64`,
/// and `a.sel != nullptr && a.n_sel > 0`, runs the multi-query (G=8) sparse KV union path.
void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream);

/// Bytes of workspace required by sparse_mqa_tc's multi-query (G=8) sparse KV union prepass.
size_t sparse_mqa_tc_union_bytes(int n_tokens, int n_sel);

}  // namespace basalt::models::deepseek41
