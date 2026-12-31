// include/basalt/prefill/dense_tc_gemm.hpp - native Tensor Core dense prefill GEMMs for Q8_0 matrices:
// 1. Block-32 Q8_0 x Q8_1 mma.m16n8k32.s8 (sm_80+, 36 KiB SMEM = 2 CTAs/SM, 0-ULP exact to block-32 Q8_0 x Q8_1).
// 2. Transient-slab zero-VRAM Q8_0 -> MXFP8 (VEC32_UE8M0) cuBLASLt GEMM (sm_120/121, sensitivity-gated).
#pragma once

#include "basalt/prefill/dense_tc_policy.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::dense_tc {

/// Exact block-32 Q8_0 x Q8_1 Tensor Core GEMM (mma.m16n8k32.s8, 2-stage cp.async.cg, 36 KiB SMEM = 2 CTAs/SM).
/// Computes out[t * ld_dst + g * rows + r] = sum_k W_g[r][k] * X[t * n_groups + g][k] for g < n_groups.
/// `w` is [n_groups][rows][cols] Q8_0 blocks (16-byte aligned), `xq` is [n_tokens * n_groups][cols] Q8_1 blocks
/// (from kernels::native_quantize_q8_1, 16-byte aligned), `rows % 64 == 0`, `cols % 256 == 0`.
/// Returns false with nothing launched if inputs violate alignment/shape constraints.
bool q8_block32_gemm_grouped(const void* w_q8_0, const void* x_q8_1, float* out, int rows, int cols, int n_tokens,
                             int n_groups, int ld_dst, void* stream);

/// Convenience wrapper for a single dense matrix (`n_groups = 1, ld_dst = rows`).
inline bool q8_block32_gemm(const void* w_q8_0, const void* x_q8_1, float* out, int rows, int cols, int n_tokens,
                            void* stream) {
    return q8_block32_gemm_grouped(w_q8_0, x_q8_1, out, rows, cols, n_tokens, 1, rows, stream);
}

/// Transient-slab zero-VRAM Q8_0 -> MXFP8 (VEC32_UE8M0) cuBLASLt GEMM for sm_120/121.
/// Uses `scratch` (`scratch_bytes`) transiently for E4M3 codes, 128x4 swizzled UE8M0 scales, and cuBLASLt workspace.
/// When `n_groups > 1` (e.g. block-diagonal wo_a), reads `x` as [n_tokens][n_groups][cols] FP32 and writes each group g
/// to `out + g * rows` with leading dimension `ld_dst = n_groups * rows`.
/// Returns false with nothing overwritten if the device lacks MXFP8 cuBLASLt support, scratch is too small, or
/// cuBLASLt returns no heuristic (caller falls back to Q8Block32Mma or MMQ).
bool mxfp8_transient_gemm_grouped(const void* w_q8_0, const float* x_f32, float* out, int rows, int cols, int n_tokens,
                                  int n_groups, int ld_dst, void* scratch, size_t scratch_bytes, void* stream);

inline bool mxfp8_transient_gemm(const void* w_q8_0, const float* x_f32, float* out, int rows, int cols, int n_tokens,
                                 void* scratch, size_t scratch_bytes, void* stream) {
    return mxfp8_transient_gemm_grouped(w_q8_0, x_f32, out, rows, cols, n_tokens, 1, rows, scratch, scratch_bytes,
                                        stream);
}

/// Top-level sensitivity-gated dense prefill dispatcher: selects Mxfp8CublasLt (sm_120/121, non-L0, non-reproducible),
/// else Q8Block32Mma (sm_80+, exact block-32 Q8_0 x Q8_1 TC), else returns false for transparent MMQ fallback.
/// `scratch` (`scratch_bytes`) is reused for both MXFP8 transient slabs and Q8_1 quantized activations.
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
