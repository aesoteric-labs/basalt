#pragma once
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu). cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 exist only on the arch- and
// family-specific targets, so only translation units built for BASALT_CUDA_ARCH_A include this header.

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    // sm_90a lacks cvt.rn.f16x2.e2m1x2: decode 8 E2M1 nibbles bit-exactly into 4 f16x2 words via byte-perm LUTs.
    // Magnitudes {0..7} -> FP16 {0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600}; bit 3 -> 0x8000 (incl. -0.0).
    const uint32_t hi0 = __byte_perm(0x3E3C3800u, 0x46444240u, w & 0x7777u);
    const uint32_t hi1 = __byte_perm(0x3E3C3800u, 0x46444240u, (w >> 16) & 0x7777u);
    d[0] = __byte_perm(hi0, 0u, 0x1404u) | ((w & 0x00000008u) << 12) | ((w & 0x00000080u) << 24);
    d[1] = __byte_perm(hi0, 0u, 0x3424u) | ((w & 0x00000800u) << 4)  | ((w & 0x00008000u) << 16);
    d[2] = __byte_perm(hi1, 0u, 0x1404u) | ((w & 0x00080000u) >> 4)  | ((w & 0x00800000u) << 8);
    d[3] = __byte_perm(hi1, 0u, 0x3424u) | ((w & 0x08000000u) >> 12) | (w & 0x80000000u);
#else
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#endif
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
}

}  // namespace basalt::kernels
