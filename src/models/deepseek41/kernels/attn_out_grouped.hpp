// DeepSeek-V4.1 grouped wo_a decode kernel: one launch for all groups and tokens.
#pragma once

namespace basalt::models::deepseek41 {

/// oa[t][g*1024 + r] = wo_a[g] row r . q8_1 column (t*8+g) of `xq`.
/// For exact mode (native_mmvq_fast_wide() == false, n_tokens <= 8) or MXFP8 type 46, bitwise equal to one native
/// single-column MMVQ launch per (token, group). When kernels::native_mmvq_fast_wide() is enabled and type == 8
/// (Q8_0) for any n_tokens in 1..64, dispatches a single-pass cp.async-pipelined Tensor Core MMA kernel (with
/// pre-Ampere / unaligned fallback); FP32 reduction order differs within float rounding while staying bitwise
/// invariant across batch width and token position.
/// Supports GGUF types 8 (Q8_0), 13 (Q5_K), 14 (Q6_K) and 46 (MXFP8); returns false for others.
bool wo_a_grouped(int type, const void* wo_a, const void* xq, float* oa, int n_tokens, void* stream);

/// Same projection as `wo_a_grouped`, with Q8_1 quantization fused directly into the 32-row epilogue (writing
/// `n_tokens * 8 * 32` Q8_1 blocks to `oa_q8`, bitwise identical to `native_quantize_q8_1(oa, oa_q8, 8192, n_tokens)`).
/// Supports GGUF types 8 (Q8_0), 13 (Q5_K), and 14 (Q6_K); returns false for others (e.g. MXFP8 type 46).
bool wo_a_grouped_q81(int type, const void* wo_a, const void* xq, void* oa_q8, int n_tokens, void* stream);

}  // namespace basalt::models::deepseek41
