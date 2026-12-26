// include/basalt/kernels/row_norm.hpp - RMS norms of fp32 rows of up to 8192 values, alone and fused with the hyper-connection
// collapse that feeds them.
//
// A call takes T tokens (any T >= 1) and the result for a token does not depend on T. `stream` may be null (the call then
// synchronises).
#pragma once

namespace basalt::kernels {

/// out[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * w[i], one fp32 row of n (multiple of 4, at most 8192) per token.
void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream);

/// hc_pre followed by rms_norm_rows in one launch: cur = hc_pre(x, pre) is stored, out = rms_norm(cur) * w.
void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream);

/// hc_post followed by hc_pre and rms_norm_rows in one PDL launch (using the same `coef[T][coef_stride]`):
/// `x_out` (if non-null) receives the 4 updated streams, `cur` (if non-null) receives the collapsed row, and `out`
/// receives `rms_norm(cur) * w`. Bitwise identical to `hc_post` + `hc_pre_rms_norm`.
void hc_post_pre_rms_norm(const float* f, const float* x, const float* coef, int coef_stride, const float* w,
                          int n_tokens, int n, float eps, float* x_out, float* cur, float* out, void* stream);

/// out[t][i] = (x[t][i] - mean) * rsqrt(var + eps) * w[i] + b[i], with mean and var over the row in double, in index
/// order: the arithmetic a host reference does term for term. One thread a row (n up to 4096).
void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream);

}  // namespace basalt::kernels
