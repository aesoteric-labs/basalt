// include/basalt/prefill/dense_tc_gemm.hpp - transient-slab zero-VRAM Q8_0 -> MXFP8 (VEC32_UE8M0) cuBLASLt
// Tensor Core GEMM for sensitivity-gated dense prefill projections on sm_120/121.
#pragma once

#include "basalt/prefill/dense_tc_policy.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::dense_tc {

/// Transient-slab zero-VRAM Q8_0 -> MXFP8 (VEC32_UE8M0) cuBLASLt GEMM for sm_120/121.
/// Uses `scratch` (`scratch_bytes`) transiently for E4M3 codes, 128x4 swizzled UE8M0 scales, and cuBLASLt workspace.
/// When `n_groups > 1` (e.g. block-diagonal wo_a), reads `x` as [n_tokens][n_groups][cols] FP32 and writes token-major
/// `out[t * ld_dst + g * rows + r]` (`ld_dst >= n_groups * rows`, typically `n_groups * rows`).
/// Returns false with nothing overwritten if the device lacks MXFP8 cuBLASLt support, scratch is too small, or
/// cuBLASLt returns no heuristic (caller falls back transparently to prefill::mmq).
bool mxfp8_transient_gemm_grouped(const void* w_q8_0, const float* x_f32, float* out, int rows, int cols, int n_tokens,
                                  int n_groups, int ld_dst, void* scratch, size_t scratch_bytes, void* stream);

inline bool mxfp8_transient_gemm(const void* w_q8_0, const float* x_f32, float* out, int rows, int cols, int n_tokens,
                                 void* scratch, size_t scratch_bytes, void* stream) {
    return mxfp8_transient_gemm_grouped(w_q8_0, x_f32, out, rows, cols, n_tokens, 1, rows, scratch, scratch_bytes,
                                        stream);
}

/// Top-level sensitivity-gated dense prefill dispatcher: selects Mxfp8CublasLt on sm_120/121 (layer >= 1,
/// !reproducible, T >= 64, Q8_0), else returns false for transparent prefill::mmq fallback.
bool try_dense_tc_grouped(ProjRole role, int layer, const void* w, int weight_type, const float* x_f32, float* out,
                          int rows, int cols, int n_tokens, int n_groups, int ld_dst, bool reproducible, void* scratch,
                          size_t scratch_bytes, void* stream);

inline bool try_dense_tc(ProjRole role, int layer, const void* w, int weight_type, const float* x_f32, float* out,
                         int rows, int cols, int n_tokens, bool reproducible, void* scratch, size_t scratch_bytes,
                         void* stream) {
    return try_dense_tc_grouped(role, layer, w, weight_type, x_f32, out, rows, cols, n_tokens, 1, rows, reproducible,
                                scratch, scratch_bytes, stream);
}

}  // namespace basalt::prefill::dense_tc
