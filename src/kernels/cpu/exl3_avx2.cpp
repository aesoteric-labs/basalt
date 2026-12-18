// src/kernels/cpu/exl3_avx2.cpp - the EXL3 rows on AVX2 + FMA + F16C.  See exl3_cpu.hpp for the format and the
// arithmetic; this file computes the same integers and the same float chain as the scalar kernel.
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// The row kernel lives in exl3_avx2_rows.inc, compiled here as rows_avx2_base (AVX2) and in exl3_avx2_vnni.cpp as
// rows_avx2_vnni (AVX-VNNI); rows_avx2 dispatches between them at run time behind cpu_avxvnni_ok().
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>
#include <immintrin.h>

#define BASALT_EXL3_VNNI 0
#define BASALT_EXL3_EXPORT(name) name##_base
#include "exl3_avx2_rows.inc"

namespace basalt::kernels::cpu::exl3_detail {
namespace {

// hadamard128's butterflies on one block of 128 floats in sixteen registers: the same additions and
// subtractions in the same order, then the same scale
inline void fwht128(__m256 r[16]) {
    for (int i = 0; i < 16; ++i) {
        __m256 v = r[i], b;
        b = _mm256_permute_ps(v, 0xB1);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xAA);
        b = _mm256_permute_ps(v, 0x4E);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xCC);
        b = _mm256_permute2f128_ps(v, v, 1);
        r[i] = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xF0);
    }
    for (int len = 1; len < 16; len <<= 1)
        for (int i = 0; i < 16; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const __m256 a = r[j], c = r[j + len];
                r[j] = _mm256_add_ps(a, c);
                r[j + len] = _mm256_sub_ps(a, c);
            }
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt((float) kExl3Had));
    for (int i = 0; i < 16; ++i) r[i] = _mm256_mul_ps(r[i], scale);
}

inline __m256 f16x8(const uint8_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) p)); }

inline float max8(__m256 m) {
    __m128 v = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 1)));
}

inline int32_t sum4(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1)));
}

}  // namespace

void prep_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    // A tile's 16 int16 after the pack below are the input pairs (2 p, 2 p + 1) in the order 0 1 4 5 2 3 6 7; a
    // slot pair of qp holds one input pair, so each half of qp is a permutation of those eight 32-bit lanes.
    constexpr int kPackedAt[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    alignas(32) int32_t idx[2][8];
    for (int j = 0; j < 16; ++j) idx[j / 8][j % 8] = kPackedAt[kExl3Slot[2 * j] / 2];
    const __m256i ix0 = _mm256_load_si256((const __m256i*) idx[0]), ix1 = _mm256_load_si256((const __m256i*) idx[1]);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    float sum = 0.0f;
    for (int b = 0; b < n / kExl3Had; ++b) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i)
            r[i] = _mm256_mul_ps(_mm256_loadu_ps(x + b * kExl3Had + 8 * i), f16x8(suh_f16 + 2 * (b * kExl3Had + 8 * i)));
        fwht128(r);
        __m256 m = _mm256_andnot_ps(sign, r[0]);
        for (int i = 1; i < 16; ++i) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, r[i]));
        const float amax = max8(m);
        const bool live = amax >= kExl3MinAmax;   // the scalar rule
        const __m256 inv = _mm256_set1_ps(live ? 32767.0f / amax : 0.0f);
        a.d[b] = live ? amax / 32767.0f : 0.0f;
        __m256i qs = _mm256_setzero_si256();
        for (int kt = 0; kt < 8; ++kt) {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt], inv));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt + 1], inv));
            qs = _mm256_add_epi32(qs, _mm256_add_epi32(q0, q1));
            const __m256i q16 = _mm256_packs_epi32(q0, q1);
            int16_t* qp = a.qp[8 * b + kt];
            _mm256_store_si256((__m256i*) qp, _mm256_permutevar8x32_epi32(q16, ix0));
            _mm256_store_si256((__m256i*) (qp + 16), _mm256_permutevar8x32_epi32(q16, ix1));
            // the PAIR1 kernels read the tile's inputs in order: packs_epi32 leaves qwords [0..3, 8..11, 4..7, 12..15]
            _mm256_storeu_si256((__m256i*) (a.qi + 16 * (8 * b + kt)), _mm256_permute4x64_epi64(q16, 0xD8));
        }
        const int32_t qsum = sum4(_mm_add_epi32(_mm256_castsi256_si128(qs), _mm256_extracti128_si256(qs, 1)));
        a.qs[b] = qsum;
        sum = std::fma((float) qsum, a.d[b], sum);
    }
    a.off = sum * kExl3Offset;
}

void prep_stq_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / kExl3Had; ++b) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i)
            r[i] = _mm256_mul_ps(_mm256_loadu_ps(x + b * kExl3Had + 8 * i), f16x8(suh_f16 + 2 * (b * kExl3Had + 8 * i)));
        fwht128(r);
        __m256 m = _mm256_andnot_ps(sign, r[0]);
        for (int i = 1; i < 16; ++i) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, r[i]));
        const float amax = max8(m);
        const bool live = amax >= kExl3MinAmax;
        const __m256 inv = _mm256_set1_ps(live ? 16384.0f / amax : 0.0f);
        a.d[b] = live ? amax / 16384.0f : 0.0f;
        for (int kt = 0; kt < 8; ++kt) {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt], inv));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(r[2 * kt + 1], inv));
            const __m256i q16 = _mm256_packs_epi32(q0, q1);
            _mm256_storeu_si256((__m256i*) (a.qi + 16 * (8 * b + kt)), _mm256_permute4x64_epi64(q16, 0xD8));
        }
    }
}

void finish_avx2(float* v, const uint8_t* svh_f16, int r0, int r1) {
    for (int b = r0; b < r1; b += kExl3Had) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + b + 8 * i);
        fwht128(r);
        for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + b + 8 * i, _mm256_mul_ps(r[i], f16x8(svh_f16 + 2 * (b + 8 * i))));
    }
}

void swiglu_silu_avx2(const float* g, const float* u, float* out, int n, float limit) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_lim = _mm256_set1_ps(limit);
    const __m256 v_nlim = _mm256_set1_ps(-limit);
    const __m256 v_lo = _mm256_set1_ps(kSwigluExpLo);
    const __m256 v_hi = _mm256_set1_ps(kSwigluExpHi);
    const __m256 v_log2e = _mm256_set1_ps(kSwigluLog2E);
    const __m256 v_ln2hi = _mm256_set1_ps(kSwigluLn2Hi);
    const __m256 v_ln2lo = _mm256_set1_ps(kSwigluLn2Lo);
    const __m256 v_c1 = _mm256_set1_ps(kSwigluExpC1);
    const __m256 v_c2 = _mm256_set1_ps(kSwigluExpC2);
    const __m256 v_c3 = _mm256_set1_ps(kSwigluExpC3);
    const __m256 v_c4 = _mm256_set1_ps(kSwigluExpC4);
    const __m256 v_c5 = _mm256_set1_ps(kSwigluExpC5);
    const __m256 v_c6 = _mm256_set1_ps(kSwigluExpC6);
    const __m256i v_127 = _mm256_set1_epi32(127);
    const bool clamp = limit > 0.f;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 gv = _mm256_loadu_ps(g + i);
        __m256 uv = _mm256_loadu_ps(u + i);
        if (clamp) {
            gv = _mm256_min_ps(gv, v_lim);
            uv = _mm256_max_ps(_mm256_min_ps(uv, v_lim), v_nlim);
        }
        const __m256 x = _mm256_sub_ps(v_zero, gv);
        const __m256 xc = _mm256_max_ps(_mm256_min_ps(x, v_hi), v_lo);
        const __m256i k = _mm256_cvtps_epi32(_mm256_mul_ps(xc, v_log2e));
        const __m256 kf = _mm256_cvtepi32_ps(k);
        __m256 r = _mm256_fmadd_ps(kf, v_ln2hi, xc);
        r = _mm256_fmadd_ps(kf, v_ln2lo, r);
        __m256 p = _mm256_fmadd_ps(v_c6, r, v_c5);
        p = _mm256_fmadd_ps(p, r, v_c4);
        p = _mm256_fmadd_ps(p, r, v_c3);
        p = _mm256_fmadd_ps(p, r, v_c2);
        p = _mm256_fmadd_ps(p, r, v_c1);
        p = _mm256_fmadd_ps(p, r, v_one);
        const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, v_127), 23));
        __m256 e = _mm256_mul_ps(p, pow2k);
        const __m256 under = _mm256_cmp_ps(x, v_lo, _CMP_LT_OQ);
        e = _mm256_andnot_ps(under, e);
        __m256 res = _mm256_mul_ps(_mm256_div_ps(gv, _mm256_add_ps(v_one, e)), uv);
        const __m256 over = _mm256_cmp_ps(x, v_hi, _CMP_GT_OQ);
        res = _mm256_andnot_ps(over, res);
        _mm256_storeu_ps(out + i, res);
    }
    if (i < n) swiglu_silu_scalar(g + i, u + i, out + i, n - i, limit);
}

void rows_avx2(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) rows_avx2_vnni(k2, w, n_in, a, nt, out, r0, r1);
    else rows_avx2_base(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
