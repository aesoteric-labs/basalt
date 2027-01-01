// tests/prefill/stq_fp16_plan_test.cpp - CPU tests for STQ/EXL3 FP16-acc row-scaling bounds,
// architecture/reproducibility path selection, and FP16-acc numerical accuracy.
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
        r = std::ldexp(std::nearbyint(std::ldexp(ax, 24)), -24);
    } else {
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
        const float h = round_f16(scaled_max);
        CHECK(std::isfinite(h) && std::fabs(h - kRowScaleTarget) == 0.0f);
    }
    // Worst-case K=5120 dot product with |w| <= 4 stays well below FP16 max (65504).
    CHECK(5120.0f * kRowScaleTarget * 4.0f < 65504.0f);
}

void test_path_selection() {
    // DS4.1 geometry: n=5120, ff=2304, limit=10 -> sm_80+ uses row-scaled CUBLAS_COMPUTE_16F.
    for (int cc : {80, 86, 89, 90, 100, 120, 121}) {
        CHECK(select_stq_prefill_path(5120, 2304, 10.0f, /*reproducible=*/false, cc) ==
              StqPrefillPath::CublasF16RowScaled);
        // --reproducible always forces exact CUBLAS_COMPUTE_32F fallback.
        CHECK(select_stq_prefill_path(5120, 2304, 10.0f, /*reproducible=*/true, cc) == StqPrefillPath::CublasF32);
    }
    // Works for any valid shape/clamp on sm_80+.
    CHECK(select_stq_prefill_path(5120, 2304, 0.0f, false, 120) == StqPrefillPath::CublasF16RowScaled);
    CHECK(select_stq_prefill_path(5120, 100, 10.0f, false, 86) == StqPrefillPath::CublasF16RowScaled);
    // sm_75 and older (cc < 80) stay on exact CublasF32 for mixed-arch peer parity.
    CHECK(select_stq_prefill_path(5120, 2304, 10.0f, false, 75) == StqPrefillPath::CublasF32);
    CHECK(select_stq_prefill_path(5120, 2304, 10.0f, false, 61) == StqPrefillPath::CublasF32);
    CHECK(select_stq_prefill_path(0, 2304, 10.0f, false, 120) == StqPrefillPath::CublasF32);
    CHECK(select_stq_prefill_path(5120, 0, 10.0f, false, 120) == StqPrefillPath::CublasF32);
}

// Verify row-scaled FP16-acc (16-wide HMMA accumulation steps) matches FP64 reference cleanly even with heavy outliers.
void test_rowscaled_f16_acc_numerics() {
    constexpr int K = 5120;
    constexpr int N = 64;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist_x(0.0f, 1.5f);
    std::normal_distribution<float> dist_w(0.0f, 0.04f);

    std::vector<float> x(K);
    for (float& v : x) v = dist_x(rng);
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
        float acc_f16 = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 16) {
            float part = 0.0f;
            for (int kk = 0; kk < 16; ++kk) {
                const float w = round_f16(dist_w(rng));
                ref += (double) w * (double) x[k0 + kk];
                part += w * x_f16[k0 + kk];
            }
            acc_f16 = round_f16(acc_f16 + round_f16(part));
            CHECK(std::isfinite(acc_f16));
        }
        const double got = (double) (acc_f16 * sp.scale);
        const double d = got - ref;
        sq_err += d * d;
        sq_ref += ref * ref;
    }
    const double rel_rms = std::sqrt(sq_err / sq_ref);
    std::printf("stq row-scaled f16-acc CPU simulation (K=%d with outliers): rel RMS = %.3e\n", K, rel_rms);
    CHECK(rel_rms < 5e-3);
}

}  // namespace

int main() {
    test_row_scale_bounds();
    test_path_selection();
    test_rowscaled_f16_acc_numerics();
    std::printf(g_fail ? "FAILED (%d failures)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
