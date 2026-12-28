// include/basalt/kernels/row_norm.hpp - RMS norms of fp32 rows of up to 8192 values, alone and fused with the hyper-connection
// collapse that feeds them.
//
// A call takes T tokens (any T >= 1) and the result for a token does not depend on T. `stream` may be null (the call then
// synchronises).
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Optional deferred device-MoE all-hit weighted sum + shared-expert add fused into `hc_post_pre_rms_norm_fused`:
/// when `d_n_misses != nullptr` and `*d_n_misses == 0`, computes
///   f[t][i] = sum_{k=0}^{n_rows-1} w[t*n_rows + k] * (ids[t*n_rows + k] >= 0 ? ex_rows[(t*n_rows + k)*n + i] : 0)
///             + (add ? add[t][i] : 0)
/// in registers in the exact summation order of the standalone all-hit weighted sum; otherwise reads `f[t][i]`.
struct HcPostDevWsum {
    const float* ex_rows = nullptr;
    const float* w = nullptr;
    const int32_t* ids = nullptr;
    const int32_t* d_n_misses = nullptr;
    const float* add = nullptr;
    int n_rows = 0;
};

/// Optional fused output sinks for `hc_post_pre_rms_norm_fused` (all receive the exact same normed values as `out`):
/// - `out_q8`: Q8_1 blocks bitwise identical to `native_quantize_q8_1(out, out_q8, n, n_tokens)` (`n % 32 == 0`).
/// - `out_copy`: device FP32 duplicate (e.g. `ex_xf32_` for EXL3/STQ routed experts).
/// - `out_host`: mapped pinned host FP32 copy (e.g. `d_x_host_` for CPU/peer expert miss fallback).
struct HcNormSinks {
    void* out_q8 = nullptr;
    float* out_copy = nullptr;
    float* out_host = nullptr;
};

/// out[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * w[i], one fp32 row of n (multiple of 4, at most 8192) per token.
void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream);

/// Same as `rms_norm_rows`, optionally emitting Q8_1 blocks at `out_q8` bitwise identical to `native_quantize_q8_1`.
void rms_norm_rows_q8(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* out_q8,
                      void* stream);

/// hc_pre followed by rms_norm_rows in one launch: cur = hc_pre(x, pre) is stored, out = rms_norm(cur) * w.
void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream);

/// Same as `hc_pre_rms_norm`, optionally emitting Q8_1 blocks at `out_q8` bitwise identical to `native_quantize_q8_1`.
void hc_pre_rms_norm_q8(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n,
                        float eps, float* cur, float* out, void* out_q8, void* stream);

/// hc_post followed by hc_pre and rms_norm_rows in one PDL launch (using the same `coef[T][coef_stride]`):
/// `x_out` (if non-null) receives the 4 updated streams, `cur` (if non-null) receives the collapsed row, and `out`
/// receives `rms_norm(cur) * w`. Bitwise identical to `hc_post` + `hc_pre_rms_norm`.
void hc_post_pre_rms_norm(const float* f, const float* x, const float* coef, int coef_stride, const float* w,
                          int n_tokens, int n, float eps, float* x_out, float* cur, float* out, void* stream);

/// Fused `hc_post_pre_rms_norm` with optional deferred device-MoE all-hit weighted sum (`wsum`) and optional extra
/// normed output sinks (`out_q8`, `out_copy`, `out_host`). Bitwise identical to the unfused sequence.
void hc_post_pre_rms_norm_fused(const float* f, const float* x, const float* coef, int coef_stride, const float* w,
                                int n_tokens, int n, float eps, float* x_out, float* cur, float* out,
                                const HcNormSinks& sinks, const HcPostDevWsum& wsum, void* stream);

/// out[t][i] = (x[t][i] - mean) * rsqrt(var + eps) * w[i] + b[i], with mean and var over the row in double, in index
/// order: the arithmetic a host reference does term for term. One thread a row (n up to 4096).
void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream);

}  // namespace basalt::kernels
