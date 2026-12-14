// tests/kernels/narrow_lut_host_test.cpp - exhaustive CPU host parity for bit-exact E4M3 and E2M1 LUT decoders
// (include/basalt/kernels/narrow_lut.hpp) used by pre-Ada / pre-Blackwell CUDA targets (sm_86, sm_90a).
#include "basalt/kernels/narrow_lut.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

namespace kd = basalt::kernels::detail;

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// Exact IEEE-754 FP16 bits for any exact finite FP32 value (normal or zero, as all E4M3/E2M1 values are in FP16).
uint16_t exact_f32_to_f16(float v) {
    const uint32_t u = f32_bits(v);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0) return sign;
    const int exp32 = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    const uint32_t mant32 = abs_u & 0x7FFFFFu;
    // All nonzero E4M3FN values have 2^-9 <= |v| <= 448, which are all FP16 normals (exp16 in [6, 23]).
    const int exp16 = exp32 + 15;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp16) << 10) | (mant32 >> 13));
}

// Exact BF16 bits for any exact finite FP32 value (lower 16 bits are zero for all E4M3/E2M1 values).
uint16_t exact_f32_to_bf16(float v) {
    return static_cast<uint16_t>(f32_bits(v) >> 16);
}

// Independent mathematical E4M3FN reference (OCP FP8 E4M3FN: bias 7, no inf, 0x7F/0xFF = NaN).
bool e4m3_ref(uint8_t b, uint16_t& want_f16, uint16_t& want_bf16) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 7u;
    if (exp == 15u && mant == 7u) {
        want_f16 = 0x7FFFu;   // canonical FP16 qNaN (matches cuda_fp8.hpp / cvt.rn.f16x2.e4m3x2)
        want_bf16 = 0x7FFFu;  // matches f16x2_bf16x2(0x7FFF) and cuda_fp8.hpp host widening
        return true;
    }
    float val = (exp == 0u) ? std::ldexp(static_cast<float>(mant), -9)
                            : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    if (sign) val = -val;
    want_f16 = exact_f32_to_f16(val);
    want_bf16 = exact_f32_to_bf16(val);
    return false;
}

float e2m1_ref_val(uint32_t nib) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

}  // namespace

int main() {
    int fails = 0;

    // 1. Exhaustive single-byte E4M3FN -> FP16 & BF16 (256 codes).
    uint16_t ref_f16[256], ref_bf16[256];
    for (uint32_t b = 0; b < 256; ++b) {
        e4m3_ref(static_cast<uint8_t>(b), ref_f16[b], ref_bf16[b]);
        const uint32_t got_f16 = kd::e4m3_to_f16_lut(b);
        const uint32_t got_bf16 = kd::e4m3_to_bf16_lut(b);
        if (got_f16 != ref_f16[b] && fails++ < 16)
            std::printf("FAIL e4m3_to_f16_lut(0x%02x): got 0x%04x want 0x%04x\n", b, got_f16, ref_f16[b]);
        if (got_bf16 != ref_bf16[b] && fails++ < 16)
            std::printf("FAIL e4m3_to_bf16_lut(0x%02x): got 0x%04x want 0x%04x\n", b, got_bf16, ref_bf16[b]);
    }

    // 2. Exhaustive packed E4M3x2 -> f16x2 & bf16x2 (all 65,536 pairs).
    for (uint32_t x = 0; x < 65536u; ++x) {
        const uint32_t b0 = x & 0xFFu, b1 = (x >> 8) & 0xFFu;
        const uint32_t want_f16x2 = static_cast<uint32_t>(ref_f16[b0]) | (static_cast<uint32_t>(ref_f16[b1]) << 16);
        const uint32_t want_bf16x2 = static_cast<uint32_t>(ref_bf16[b0]) | (static_cast<uint32_t>(ref_bf16[b1]) << 16);
        const uint32_t got_f16x2 = kd::e4m3x2_to_f16x2_lut(x);
        const uint32_t got_bf16x2 = kd::e4m3x2_to_bf16x2_lut(x);
        if (got_f16x2 != want_f16x2 && fails++ < 16)
            std::printf("FAIL e4m3x2_to_f16x2_lut(0x%04x): got 0x%08x want 0x%08x\n", x, got_f16x2, want_f16x2);
        if (got_bf16x2 != want_bf16x2 && fails++ < 16)
            std::printf("FAIL e4m3x2_to_bf16x2_lut(0x%04x): got 0x%08x want 0x%08x\n", x, got_bf16x2, want_bf16x2);
    }

    // 3. Exhaustive E2M1x8 -> f16x2 & bf16x2 across all 65,536 16-bit half-words in both low and high halves.
    for (uint32_t i = 0; i < 65536u; ++i) {
        const uint32_t w = i | (((i * 257u + 0x5A3Cu) & 0xFFFFu) << 16);
        uint32_t f16[4], bf16[4];
        kd::e2m1x8_to_f16x2_lut(w, f16);
        kd::e2m1x8_to_bf16x2_lut(w, bf16);
        for (int j = 0; j < 4; ++j) {
            const uint32_t n0 = (w >> (8 * j)) & 0xFu;
            const uint32_t n1 = (w >> (8 * j + 4)) & 0xFu;
            const uint32_t wf16 = static_cast<uint32_t>(exact_f32_to_f16(e2m1_ref_val(n0))) |
                                  (static_cast<uint32_t>(exact_f32_to_f16(e2m1_ref_val(n1))) << 16);
            const uint32_t wbf16 = static_cast<uint32_t>(exact_f32_to_bf16(e2m1_ref_val(n0))) |
                                   (static_cast<uint32_t>(exact_f32_to_bf16(e2m1_ref_val(n1))) << 16);
            if (f16[j] != wf16 && fails++ < 16)
                std::printf("FAIL e2m1x8_to_f16x2_lut(0x%08x)[%d]: got 0x%08x want 0x%08x\n", w, j, f16[j], wf16);
            if (bf16[j] != wbf16 && fails++ < 16)
                std::printf("FAIL e2m1x8_to_bf16x2_lut(0x%08x)[%d]: got 0x%08x want 0x%08x\n", w, j, bf16[j], wbf16);
        }
    }

    if (fails) {
        std::printf("narrow_lut_host_test: FAIL (%d mismatches)\n", fails);
        return 1;
    }
    std::printf("narrow_lut_host_test: OK (65536 e4m3x2 f16/bf16 + 524288 e2m1 f16/bf16 decodes, 0 mismatches)\n");
    return 0;
}
