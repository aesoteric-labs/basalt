// include/basalt/kernels/narrow_lut.hpp - bit-exact register-only LUT decoders for E4M3 and E2M1 -> FP16 / BF16.
// Shared between pre-Hopper/pre-Blackwell CUDA device fallbacks (__CUDA_ARCH__ < 890 / < 1000) and CPU host parity tests.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_NARROW_HD __host__ __device__ __forceinline__
#else
#define BASALT_NARROW_HD inline
#endif

namespace basalt::kernels::detail {

/// Matches PTX prmt.b32 (default mode): pick 4 bytes from the 8-byte concatenation (hi << 32) | lo.
BASALT_NARROW_HD uint32_t narrow_byte_perm(uint32_t lo, uint32_t hi, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    return __byte_perm(lo, hi, sel);
#else
    const uint64_t src = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (4 * i)) & 0xFu;
        const uint32_t idx = s & 7u;
        uint32_t byte = static_cast<uint32_t>((src >> (8 * idx)) & 0xFFu);
        if (s & 8u) byte = (byte & 0x80u) ? 0xFFu : 0x00u;
        out |= byte << (8 * i);
    }
    return out;
#endif
}

/// One E4M3FN byte -> exact IEEE FP16 bits (zero-memory-load, branchless PRMT LUT for subnormals; 0x7F/0xFF -> 0x7FFF qNaN).
BASALT_NARROW_HD uint32_t e4m3_to_f16_lut(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t mag = b & 0x7Fu;
    const uint32_t sub = (narrow_byte_perm(0x1E1C1800u, 0x23222120u, mag) & 0xFFu) << 8;
    const uint32_t norm = (mag + 0x40u) << 7;
    const uint32_t val = sign | ((mag < 8u) ? sub : norm);
    return (mag == 0x7Fu) ? 0x7FFFu : val;
}

/// Two E4M3FN bytes (low 16 bits, low byte -> low half) -> packed f16x2 bits.
BASALT_NARROW_HD uint32_t e4m3x2_to_f16x2_lut(uint32_t x) {
    return e4m3_to_f16_lut(x & 0xFFu) | (e4m3_to_f16_lut((x >> 8) & 0xFFu) << 16);
}

/// One E4M3FN byte -> exact BF16 bits (zero-memory-load, branchless PRMT LUT for subnormals; 0x7F/0xFF -> 0x7FFF qNaN,
/// matching f16x2_bf16x2(0x7FFF) and cvt.rn.bf16x2.e4m3x2).
BASALT_NARROW_HD uint32_t e4m3_to_bf16_lut(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t mag = b & 0x7Fu;
    const uint32_t hi = narrow_byte_perm(0x3B3B3B00u, 0x3C3C3C3Cu, mag) & 0xFFu;
    const uint32_t lo = narrow_byte_perm(0xC0800000u, 0x60402000u, mag) & 0xFFu;
    const uint32_t sub = (hi << 8) | lo;
    const uint32_t norm = (mag + 0x3C0u) << 4;
    const uint32_t val = sign | ((mag < 8u) ? sub : norm);
    return (mag == 0x7Fu) ? 0x7FFFu : val;
}

/// Two E4M3FN bytes (low 16 bits, low byte -> low half) -> packed bf16x2 bits.
BASALT_NARROW_HD uint32_t e4m3x2_to_bf16x2_lut(uint32_t x) {
    return e4m3_to_bf16_lut(x & 0xFFu) | (e4m3_to_bf16_lut((x >> 8) & 0xFFu) << 16);
}

/// Eight E2M1 nibbles in w -> four packed f16x2 words (bit-exact, incl. -0.0).
BASALT_NARROW_HD void e2m1x8_to_f16x2_lut(uint32_t w, uint32_t (&d)[4]) {
    const uint32_t hi0 = narrow_byte_perm(0x3E3C3800u, 0x46444240u, w & 0x7777u);
    const uint32_t hi1 = narrow_byte_perm(0x3E3C3800u, 0x46444240u, (w >> 16) & 0x7777u);
    d[0] = narrow_byte_perm(hi0, 0u, 0x1404u) | ((w & 0x00000008u) << 12) | ((w & 0x00000080u) << 24);
    d[1] = narrow_byte_perm(hi0, 0u, 0x3424u) | ((w & 0x00000800u) << 4)  | ((w & 0x00008000u) << 16);
    d[2] = narrow_byte_perm(hi1, 0u, 0x1404u) | ((w & 0x00080000u) >> 4)  | ((w & 0x00800000u) << 8);
    d[3] = narrow_byte_perm(hi1, 0u, 0x3424u) | ((w & 0x08000000u) >> 12) | (w & 0x80000000u);
}

/// Eight E2M1 nibbles in w -> four packed bf16x2 words (bit-exact, incl. -0.0).
BASALT_NARROW_HD void e2m1x8_to_bf16x2_lut(uint32_t w, uint32_t (&h)[4]) {
    const uint32_t s0 = w & 0x7777u;
    const uint32_t s1 = (w >> 16) & 0x7777u;
    const uint32_t hi0 = narrow_byte_perm(0x3F3F3F00u, 0x40404040u, s0);
    const uint32_t lo0 = narrow_byte_perm(0xC0800000u, 0xC0804000u, s0);
    const uint32_t hi1 = narrow_byte_perm(0x3F3F3F00u, 0x40404040u, s1);
    const uint32_t lo1 = narrow_byte_perm(0xC0800000u, 0xC0804000u, s1);
    h[0] = narrow_byte_perm(lo0, hi0, 0x5140u) | ((w & 0x00000008u) << 12) | ((w & 0x00000080u) << 24);
    h[1] = narrow_byte_perm(lo0, hi0, 0x7362u) | ((w & 0x00000800u) << 4)  | ((w & 0x00008000u) << 16);
    h[2] = narrow_byte_perm(lo1, hi1, 0x5140u) | ((w & 0x00080000u) >> 4)  | ((w & 0x00800000u) << 8);
    h[3] = narrow_byte_perm(lo1, hi1, 0x7362u) | ((w & 0x08000000u) >> 12) | (w & 0x80000000u);
}

}  // namespace basalt::kernels::detail

#undef BASALT_NARROW_HD
