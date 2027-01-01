// include/basalt/prefill/stq_fp16_gemm.hpp - FP16-accumulate Tensor Core prefill for dequantized STQ/EXL3 experts:
// - Path A: per-token row-scaled FP16 activations + CUBLAS_COMPUTE_16F GEMMs + fused inverse-scale clamped SwiGLU
//   and FP16->FP32 down rescale.
// - Path B: grouped disjoint-tile BM={32,64,96,128} mma.m16n8k16.f16 with per-K=32 FP32 flush and fused
//   interleaved clamped-SwiGLU->FP16 epilogue (zero gu_ HBM round-trip, single launch per batch of up to 4 experts).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::prefill::stq_fp16 {

/// Power-of-2 target max magnitude per row for FP16-acc activations: keeps values in normal FP16 range down to
/// ~3e-5 * amax while leaving >32K headroom against FP16 accumulator overflow.
inline constexpr float kRowScaleTarget = 2.0f;
inline constexpr float kRowScaleMinAmax = 1e-30f;
inline constexpr int kMaxGroupedExperts = 4;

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
    GroupedMmaHalfAcc = 2,
};

struct StqTilePlan {
    int bm = 32;
    int total_m_tiles = 0;
    int expert_m_tiles[kMaxGroupedExperts] = {};
    int expert_m_tile_off[kMaxGroupedExperts] = {};
};

/// Selects tile height BM in {32, 64, 96, 128} minimizing padded row waste + per-tile launch overhead across a
/// grouped batch of experts.
inline int choose_grouped_bm(const int* expert_rows, int n_experts) noexcept {
    if (!expert_rows || n_experts <= 0) return 32;
    const int n = n_experts < kMaxGroupedExperts ? n_experts : kMaxGroupedExperts;
    constexpr int kCands[4] = {32, 64, 96, 128};
    constexpr int64_t kTileOverhead = 16;
    int best_bm = 32;
    int64_t best_cost = -1;
    for (int bm : kCands) {
        int64_t tiles = 0;
        for (int j = 0; j < n; ++j) {
            const int r = expert_rows[j] > 0 ? expert_rows[j] : 0;
            tiles += (r + bm - 1) / bm;
        }
        const int64_t cost = tiles * ((int64_t) bm + kTileOverhead);
        if (best_cost < 0 || cost < best_cost) {
            best_cost = cost;
            best_bm = bm;
        }
    }
    return best_bm;
}

/// Plans disjoint M-tile ranges across `n_experts` (<= kMaxGroupedExperts) for a grouped MMA launch.
inline StqTilePlan plan_grouped_tiles(const int* expert_rows, int n_experts) noexcept {
    StqTilePlan p;
    if (!expert_rows || n_experts <= 0) return p;
    const int n = n_experts < kMaxGroupedExperts ? n_experts : kMaxGroupedExperts;
    p.bm = choose_grouped_bm(expert_rows, n);
    int cur = 0;
    for (int j = 0; j < n; ++j) {
        const int r = expert_rows[j] > 0 ? expert_rows[j] : 0;
        const int nt = (r + p.bm - 1) / p.bm;
        p.expert_m_tile_off[j] = cur;
        p.expert_m_tiles[j] = nt;
        cur += nt;
    }
    p.total_m_tiles = cur;
    return p;
}

/// Selects the STQ/EXL3 large-expert prefill GEMM path from geometry, clamp bound, reproducibility flag, and
/// compute capability (`cc = major * 10 + minor`).
inline StqPrefillPath select_stq_prefill_path(int n_embd, int n_ff, float clamp_limit, bool reproducible,
                                              int cc) noexcept {
    if (reproducible || n_embd <= 0 || n_ff <= 0) return StqPrefillPath::CublasF32;
    // Path B (grouped mma.m16n8k16.f16 with per-K=32 FP32 flush + fused clamped SwiGLU) requires sm_80+,
    // BN=128 / BK=32 alignment (n_embd % 128 == 0, n_ff % 64 == 0 so 2*n_ff % 128 == 0 and ff % 32 == 0),
    // and bounded SwiGLU output (0 < limit <= 16 so |h| <= 256 never overflows per-K=32 FP16 accumulation).
    if (cc >= 80 && n_embd >= 128 && (n_embd % 128) == 0 && n_ff >= 64 && (n_ff % 64) == 0 &&
        clamp_limit > 0.0f && clamp_limit <= 16.0f) {
        return StqPrefillPath::GroupedMmaHalfAcc;
    }
    // Path A (row-scaled CUBLAS_COMPUTE_16F) accumulates full K in FP16 without per-K=32 FP32 flush; keep cc < 80
    // peers (e.g. sm_75) on exact CUBLAS_COMPUTE_32F so mixed-arch peer parity stays within FP32 bounds even for
    // high-scale STQ weights, and use Path A only on sm_80+ shapes where Path B cannot run.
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

/// Fused inverse-scale + clamped interleaved SwiGLU + row-scaling for Path A:
/// reads FP16 interleaved `gu_f16[r][2*k..2*k+1]`, multiplies by `x_scales[r]`, applies clamped SwiGLU in FP32,
/// computes per-row `h_scales[r]`, and stores row-scaled FP16 `h_f16[r][k]`.
void swiglu_interleaved_clamped_f16_rowscaled(const uint16_t* gu_f16, const float* x_scales, uint16_t* h_f16,
                                              float* h_scales, int64_t rows, int n_ff, float limit, void* stream);

/// Rescales row-major FP16 `src_f16[r][c]` by `row_scales[r]` into FP32 `dst_f32[r][c]`.
void rescale_f16_to_f32(const uint16_t* src_f16, const float* row_scales, float* dst_f32, int64_t rows, int cols,
                        void* stream);

struct StqGroupedGuArgs {
    int n_experts = 0;
    const uint16_t* w_gu[kMaxGroupedExperts] = {};
    const int32_t* tok_idx[kMaxGroupedExperts] = {};
    int32_t x_row_off[kMaxGroupedExperts] = {};
    int32_t h_row_off[kMaxGroupedExperts] = {};
    int32_t rows[kMaxGroupedExperts] = {};
    const uint16_t* x_f16 = nullptr;
    const float* x_scales = nullptr;
    uint16_t* h_f16 = nullptr;
    int n_embd = 0;
    int n_ff = 0;
    float clamp_limit = 0.0f;
};

struct StqGroupedDownArgs {
    int n_experts = 0;
    const uint16_t* w_dn[kMaxGroupedExperts] = {};
    int32_t h_row_off[kMaxGroupedExperts] = {};
    int32_t out_row_off[kMaxGroupedExperts] = {};
    int32_t rows[kMaxGroupedExperts] = {};
    const uint16_t* h_f16 = nullptr;
    const float* h_scales = nullptr;
    float* out_f32 = nullptr;
    int n_embd = 0;
    int n_ff = 0;
};

/// Grouped disjoint-tile FP16-acc Gate/Up GEMM with per-K=32 FP32 flush and fused clamped SwiGLU -> FP16 epilogue.
void grouped_gu_swiglu_f16(const StqGroupedGuArgs& args, void* stream);

/// Grouped disjoint-tile FP16-acc Down GEMM with per-K=32 FP32 flush -> FP32 output.
void grouped_down_f16(const StqGroupedDownArgs& args, void* stream);

}  // namespace basalt::prefill::stq_fp16
