// include/basalt/prefill/stq_fp16_gemm.hpp - FP16-accumulate Tensor Core prefill for dequantized STQ/EXL3 experts:
// per-token row-scaled FP16 activations + CUBLAS_COMPUTE_16F GEMMs + fused inverse-scale clamped SwiGLU and
// FP16->FP32 down rescale. Keeps --reproducible and cc < 80 peers (e.g. sm_75) on exact CUBLAS_COMPUTE_32F.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::prefill::stq_fp16 {

/// Power-of-2 target max magnitude per row for FP16-acc activations: keeps values in normal FP16 range down to
/// ~3e-5 * amax while leaving >32K headroom against FP16 accumulator overflow.
inline constexpr float kRowScaleTarget = 2.0f;
inline constexpr float kRowScaleMinAmax = 1e-30f;

struct RowScaleParams {
    float scale = 0.0f;       ///< multiplier to restore original magnitude: x_orig ~= x_scaled * scale
    float inv_scale = 0.0f;   ///< multiplier applied before FP16 cast: x_scaled = fp16(x_orig * inv_scale)
};

/// Computes per-row scaling factors for a row whose maximum absolute element is `amax`.
inline RowScaleParams compute_row_scale(float amax) noexcept {
    if (!std::isfinite(amax) || amax <= kRowScaleMinAmax) return {0.0f, 0.0f};
    return {amax * (1.0f / kRowScaleTarget), kRowScaleTarget / amax};
}

enum class StqPrefillPath : uint8_t {
    CublasF32 = 0,
    CublasF16RowScaled = 1,
};

/// Selects the STQ/EXL3 large-expert prefill GEMM path from geometry, reproducibility flag, and compute capability
/// (`cc = major * 10 + minor`). Uses row-scaled CUBLAS_COMPUTE_16F (2x Tensor Core throughput on sm_86 and sm_120)
/// on sm_80+ when not --reproducible, and keeps --reproducible and cc < 80 peers on exact CUBLAS_COMPUTE_32F.
inline StqPrefillPath select_stq_prefill_path(int n_embd, int n_ff, float clamp_limit, bool reproducible,
                                              int cc) noexcept {
    (void) clamp_limit;
    if (reproducible || n_embd <= 0 || n_ff <= 0) return StqPrefillPath::CublasF32;
    if (cc >= 80) return StqPrefillPath::CublasF16RowScaled;
    return StqPrefillPath::CublasF32;
}

/// Cached runtime compute capability (`major * 10 + minor`) for CUDA device `device` (<= 0 on error).
int device_cc_cached(int device) noexcept;

/// Row-scaled FP32 -> FP16 cast: for each row r < rows, row_scales[r] = amax(x[r]) / kRowScaleTarget and
/// dst[r][c] = fp16(x[r][c] * inv_scale).
void cast_f32_to_f16_rowscaled(const float* x, uint16_t* dst, float* row_scales, int64_t rows, int cols,
                               void* stream);

/// Row-scaled gather from FP32 rows `x[tok[r]]` into FP16 `dst[r]` and FP32 `row_scales[r]`.
void gather_f32_to_f16_rowscaled(const float* x, const int32_t* tok, uint16_t* dst, float* row_scales, int64_t rows,
                                 int cols, void* stream);

/// Row-scaled gather from unscaled FP16 rows `x_f16[tok[r]]` into row-scaled FP16 `dst[r]` and FP32 `row_scales[r]`.
void gather_f16_rowscaled(const uint16_t* x_f16, const int32_t* tok, uint16_t* dst, float* row_scales, int64_t rows,
                          int cols, void* stream);

/// Gathers pre-scaled FP16 rows `x_f16[tok[r]]` and their FP32 `x_scales[tok[r]]` into contiguous `dst_f16` / `dst_scales`.
void gather_f16_with_scales(const uint16_t* x_f16, const float* x_scales, const int32_t* tok, uint16_t* dst_f16,
                            float* dst_scales, int64_t rows, int cols, void* stream);

/// Gathers pre-scaled FP16 rows `x_f16[tok[r]]` and restores original magnitude into unscaled FP16 `dst_f16[r]`
/// via `fp16(fp32(x_f16[tok[r]][c]) * x_scales[tok[r]])` (for fallback into unscaled CUBLAS_COMPUTE_32F).
void gather_f16_unscale(const uint16_t* x_f16, const float* x_scales, const int32_t* tok, uint16_t* dst_f16,
                        int64_t rows, int cols, void* stream);

/// Fused inverse-scale + clamped interleaved SwiGLU + row-scaling:
/// reads FP16 interleaved `gu_f16[r][2*k..2*k+1]`, multiplies by `x_scales[r]`, applies clamped SwiGLU in FP32,
/// computes per-row `h_scales[r]`, and stores row-scaled FP16 `h_f16[r][k]`.
void swiglu_interleaved_clamped_f16_rowscaled(const uint16_t* gu_f16, const float* x_scales, uint16_t* h_f16,
                                              float* h_scales, int64_t rows, int n_ff, float limit, void* stream);

/// Rescales row-major FP16 `src_f16[r][c]` by `row_scales[r]` into FP32 `dst_f32[r][c]`.
void rescale_f16_to_f32(const uint16_t* src_f16, const float* row_scales, float* dst_f32, int64_t rows, int cols,
                        void* stream);

}  // namespace basalt::prefill::stq_fp16
