// DeepSeek-V4.1 grouped wo_a decode kernel: one launch for all groups and tokens.
#pragma once

namespace basalt::models::deepseek41 {

/// oa[t][g*1024 + r] = wo_a[g] row r . q8_1 column (t*8+g) of `xq`.
/// For n_tokens <= 8 (or MXFP8 type 46), bitwise equal to one native single-column MMVQ launch per (token, group).
/// When kernels::native_mmvq_fast_wide() is enabled and type == 8 (Q8_0) with n_tokens > 8, dispatches a single-pass
/// unmasked Tensor Core MMA kernel (with pre-Ampere chunked fallback); FP32 reduction order differs within float rounding.
/// Supports GGUF types 8 (Q8_0), 13 (Q5_K), 14 (Q6_K) and 46 (MXFP8); returns false for others.
bool wo_a_grouped(int type, const void* wo_a, const void* xq, float* oa, int n_tokens, void* stream);

}  // namespace basalt::models::deepseek41
