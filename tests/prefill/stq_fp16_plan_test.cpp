// tests/prefill/stq_fp16_plan_test.cpp - CPU tests for STQ/EXL3 FP16-acc row-scaling bounds, grouped tile
// planning, architecture/reproducibility path selection, and per-K=32 FP16-acc numerical accuracy.
#include "basalt/prefill/stq_fp16_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace basalt::prefill::stq_fp16;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

// Software IEEE-754 binary16 round-to-nearest-even (CPU reference without CUDA headers).
float round_f16(float x) {
    if (!std::isfinite(x)) return x;
    if (x == 0.0f) return 0.0f;
    const float ax = std::fabs(x);
    if (ax > 65504.0f) return std::copysign(std::numeric_limits<float>::infinity(), x);
    int exp = 0;
    (void) std::frexp(ax, &exp);            // ax = m * 2^exp, m in [0.5, 1)
    const int e16 = exp - 1;                // ax = (2*m) * 2^e16, 2*m in [1, 2)
    float r = 0.0f;
    if (e16 < -14) {
        // subnormal: unit step is 2^-24
        r = std::ldexp(std::nearbyint(std::ldexp(ax, 24)), -24);
    } else {
        // normal: 10 mantissa bits -> step is 2^(e16 - 10)
        r = std::ldexp(std::nearbyint(std::ldexp(ax, 10 - e16)), e16 - 10);
    }
    return std::copysign(r, x);
}

void test_row_scale_bounds() {
    // Degenerate / non-finite / near-zero inputs map cleanly to {0, 0}.
    for (float bad : {0.0f, -0.0f, -1.0f, 1e-35f, kRowScaleMinAmax, std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        const RowScaleParams p = compute_row_scale(bad);
        CHECK(p.scale == 0.0f && p.inv_scale == 0.0f);
    }
    // Normal range: exact reconstruction and bounded scaled magnitude <= kRowScaleTarget.
    for (float amax : {1e-20f, 1e-6f, 0.25f, 1.0f, 2.0f, 13.75f, 512.0f, 65504.0f, 1e6f, 1e20f}) {
        const RowScaleParams p = compute_row_scale(amax);
        CHECK(std::isfinite(p.scale) && std::isfinite(p.inv_scale));
        CHECK(p.scale > 0.0f && p.inv_scale > 0.0f);
        const float scaled_max = amax * p.inv_scale;
        CHECK(std::fabs(scaled_max - kRowScaleTarget) <= 1e-6f * kRowScaleTarget);
        const float prod = p.scale * p.inv_scale;
        CHECK(std::fabs(prod - 1.0f) <= 1e-6f);
        // Even for huge inputs (amax = 1e6), scaled values stay well inside normal FP16 range.
        const float h = round_f16(scaled_max);
        CHECK(std::isfinite(h) && std::fabs(h - kRowScaleTarget) == 0.0f);
    }
    // Worst-case K=5120 dot product with |w| <= 4 stays well below FP16 max (65504).
    CHECK(5120.0f * kRowScaleTarget * 4.0f < 65504.0f);
}

void test_grouped_tile_planning() {
    // Empty / invalid inputs.
    {
        const StqTilePlan p = plan_grouped_tiles(nullptr, 0);
        CHECK(p.bm == 32 && p.total_m_tiles == 0);
    }
    // Single-expert BM choices across representative row counts.
    {
        const int r28[1] = {28};
        const int r32[1] = {32};
        const int r60[1] = {60};
        const int r92[1] = {92};
        const int r128[1] = {128};
        const int r512[1] = {512};
        CHECK(choose_grouped_bm(r28, 1) == 32);
        CHECK(choose_grouped_bm(r32, 1) == 32);
        CHECK(choose_grouped_bm(r60, 1) == 64);
        CHECK(choose_grouped_bm(r92, 1) == 96);
        CHECK(choose_grouped_bm(r128, 1) == 128);
        CHECK(choose_grouped_bm(r512, 1) == 128);
    }
    // Disjoint-tile prefix coverage invariant across mixed 4-expert batches (including 0-row experts).
    const int cases[][4] = {
        {25, 30, 32, 27},
        {40, 64, 55, 60},
        {85, 96, 90, 88},
        {128, 250, 512, 190},
        {0, 77, 0, 145},
        {1, 2048, 33, 97},
    };
    for (const auto& c : cases) {
        const StqTilePlan p = plan_grouped_tiles(c, 4);
        CHECK(p.bm == 32 || p.bm == 64 || p.bm == 96 || p.bm == 128);
        int expected_off = 0;
        for (int j = 0; j < 4; ++j) {
            CHECK(p.expert_m_tile_off[j] == expected_off);
            const int need = (c[j] + p.bm - 1) / p.bm;
            CHECK(p.expert_m_tiles[j] == need);
            CHECK(p.expert_m_tiles[j] * p.bm >= c[j]);
            expected_off += need;
        }
        CHECK(p.total_m_tiles == expected_off);
    }
}

void test_path_selection() {
    // DS4.1 geometry: n=5120, ff=2304, limit=10.
    for (int cc : {80, 86, 89, 90, 100, 120, 121}) {
        CHECK(select_stq_prefill_path(5120, 2304, 10.0f, /*reproducible=*/false, cc) ==
              StqPrefillPath::GroupedMmaHalfAcc);
        // --reproducible always forces exact CUBLAS_COMPUTE_32F fallback.
        CHECK(select_stq_prefill_path(5120, 2304, 10.0f, /*reproducible=*/true, cc) == StqPrefillPath::CublasF32);
    }
    // Unclamped (limit <= 0), large clamp (> 16), or unaligned dims fall back cleanly to Path A (row-scaled FP16 cuBLAS).
    CHECK(select_stq_prefill_path(5120, 2304, 16.0f, false, 120) == StqPrefillPath::GroupedMmaHalfAcc);
    CHECK(select_stq_prefill_path(5120, 2304, 0.0f, false, 120) == StqPrefillPath::CublasF16RowScaled);
    CHECK(select_stq_prefill_path(5120, 2304, 32.0f, false, 120) == StqPrefillPath::CublasF16RowScaled);
    CHECK(select_stq_prefill_path(5120, 100, 10.0f, false, 86) == StqPrefillPath::CublasF16RowScaled);
    CHECK(select_stq_prefill_path(100, 2304, 10.0f, false, 86) == StqPrefillPath::CublasF16RowScaled);
    // sm_75 (cc < 80) stays on exact CublasF32 to avoid full-K FP16-acc drift on mixed-arch peer cards.
    CHECK(select_stq_prefill_path(5120, 2304, 10.0f, false, 75) == StqPrefillPath::CublasF32);
    // Below sm_70 or invalid dims use CublasF32.
    CHECK(select_stq_prefill_path(5120, 2304, 10.0f, false, 61) == StqPrefillPath::CublasF32);
    CHECK(select_stq_prefill_path(0, 2304, 10.0f, false, 120) == StqPrefillPath::CublasF32);
}

// Verify that per-K=32 FP16-acc with FP32 flush + row-scaled activations matches FP64 reference well inside the
// ds41_prefill_ffn_parity tolerance (rel RMS < 5e-3), even with heavy outlier channels.
void test_k32_half_acc_numerics() {
    constexpr int K = 5120;
    constexpr int N = 64;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist_x(0.0f, 1.5f);
    std::normal_distribution<float> dist_w(0.0f, 0.05f);

    std::vector<float> x(K);
    for (float& v : x) v = dist_x(rng);
    // Inject strong activation outliers (realistic LLM hidden-state spikes).
    x[17] = 180.0f;
    x[1029] = -240.0f;
    x[4095] = 135.0f;

    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    const RowScaleParams sp = compute_row_scale(amax);
    std::vector<float> x_f16(K);
    for (int k = 0; k < K; ++k) x_f16[k] = round_f16(x[k] * sp.inv_scale);

    double sq_err = 0.0, sq_ref = 0.0;
    for (int r = 0; r < N; ++r) {
        double ref = 0.0;
        float acc_k32 = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 32) {
            float slice_f16 = 0.0f;
            for (int kk = 0; kk < 32; ++kk) {
                const float w = round_f16(dist_w(rng));
                ref += (double) w * (double) x[k0 + kk];
                slice_f16 = round_f16(slice_f16 + round_f16(w * x_f16[k0 + kk]));
            }
            CHECK(std::isfinite(slice_f16));
            acc_k32 += slice_f16;
        }
        const double got = (double) (acc_k32 * sp.scale);
        const double d = got - ref;
        sq_err += d * d;
        sq_ref += ref * ref;
    }
    const double rel_rms = std::sqrt(sq_err / sq_ref);
    std::printf("stq k32 half-acc CPU simulation (K=%d with outliers): rel RMS = %.3e\n", K, rel_rms);
    CHECK(rel_rms < 5e-3);
}

}  // namespace

int main() {
    test_row_scale_bounds();
    test_grouped_tile_planning();
    test_path_selection();
    test_k32_half_acc_numerics();
    std::printf(g_fail ? "FAILED (%d failures)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
