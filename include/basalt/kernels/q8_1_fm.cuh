// include/basalt/kernels/q8_1_fm.cuh - native_quantize_q8_1's 32-value block (built with fast math) written with the
// instructions it compiles to, so a kernel built without fast math quantizes its own output to the same bits.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The q8_1 block: fp16 scale and sum, then 32 codes.
struct Q81Fm {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float fm_max(float a, float b) { float y; asm("max.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float fm_abs(float a) { float y; asm("abs.ftz.f32 %0, %1;" : "=f"(y) : "f"(a)); return y; }
__device__ __forceinline__ float fm_add(float a, float b) { float y; asm("add.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float fm_div(float a, float b) { float y; asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }

/// The code of `xi` in a block of scale `d` (finite) and largest magnitude `amax`.
__device__ __forceinline__ int8_t q8_1_code_fm(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float r = roundf(fm_div(xi, d));
    return (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
}

/// Block `ib` of `y` from a full warp: lane l holds value l of the block.
__device__ __forceinline__ void q8_1_store_fm(float xi, Q81Fm* y, size_t ib, int lane) {
    float amax = fm_abs(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fm_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = fm_add(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    const float d = q8_1_finite(fm_div(amax, 127.0f));
    y[ib].qs[lane] = q8_1_code_fm(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

/// Block `ib` of `y` from a half-warp: `lane16` (0..15) holds consecutive values `(2 * lane16, 2 * lane16 + 1)`.
/// Replays the exact `q8_1_store_fm` butterfly tree (`o = 16, 8, 4, 2, 1`), producing bitwise identical bytes.
__device__ __forceinline__ void q8_1_store_fm_pair(float v0, float v1, Q81Fm* y, size_t ib, int lane16) {
    float amax = fm_max(fm_abs(v0), fm_abs(v1));
    float s0 = v0, s1 = v1;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        amax = fm_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        s0 = fm_add(s0, __shfl_xor_sync(0xffffffffu, s0, o));
        s1 = fm_add(s1, __shfl_xor_sync(0xffffffffu, s1, o));
    }
    const float sum = fm_add(s0, s1);
    const float d = q8_1_finite(fm_div(amax, 127.0f));
    y[ib].qs[2 * lane16] = q8_1_code_fm(v0, d, amax);
    y[ib].qs[2 * lane16 + 1] = q8_1_code_fm(v1, d, amax);
    if (lane16 == 0) y[ib].ds = q8_1_ds(d, sum);
}

/// Block `ib` of `y` from 4 consecutive lanes (`q4 = lane & 3`): lane `q4` holds elements `8*j + 2*q4` (`v0[j]`) and
/// `8*j + 2*q4 + 1` (`v1[j]`) for `j = 0..3`. Replays the exact `q8_1_store_fm` butterfly tree, bitwise identical.
__device__ __forceinline__ void q8_1_store_fm_quad(const float (&v0)[4], const float (&v1)[4], Q81Fm* y, size_t ib,
                                                   int q4) {
    float amax = fm_max(fm_abs(v0[0]), fm_abs(v1[0]));
#pragma unroll
    for (int j = 1; j < 4; ++j) amax = fm_max(amax, fm_max(fm_abs(v0[j]), fm_abs(v1[j])));
    amax = fm_max(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fm_max(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float se = fm_add(fm_add(v0[0], v0[2]), fm_add(v0[1], v0[3]));
    float so = fm_add(fm_add(v1[0], v1[2]), fm_add(v1[1], v1[3]));
    se = fm_add(se, __shfl_xor_sync(0xffffffffu, se, 2));
    so = fm_add(so, __shfl_xor_sync(0xffffffffu, so, 2));
    se = fm_add(se, __shfl_xor_sync(0xffffffffu, se, 1));
    so = fm_add(so, __shfl_xor_sync(0xffffffffu, so, 1));
    const float sum = fm_add(se, so);
    const float d = q8_1_finite(fm_div(amax, 127.0f));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[ib].qs[8 * j + 2 * q4] = q8_1_code_fm(v0[j], d, amax);
        y[ib].qs[8 * j + 2 * q4 + 1] = q8_1_code_fm(v1[j], d, amax);
    }
    if (q4 == 0) y[ib].ds = q8_1_ds(d, sum);
}

/// Block `ib` of `y` from 8 consecutive lanes (`lane8 = lane & 7`): lane `lane8` holds 4 consecutive elements
/// `4 * lane8 + {0, 1, 2, 3}` in `v` (float4). Replays the exact `q8_1_store_fm` butterfly tree (`o = 16, 8, 4, 2, 1`),
/// producing bitwise identical bytes. All 32 lanes of the warp must call this function uniformly; `active` gates writes.
__device__ __forceinline__ void q8_1_store_fm_f4(float4 v, Q81Fm* y, size_t ib, int lane8, bool active) {
    float amax = fm_max(fm_max(fm_abs(v.x), fm_abs(v.y)), fm_max(fm_abs(v.z), fm_abs(v.w)));
    float s0 = v.x, s1 = v.y, s2 = v.z, s3 = v.w;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fm_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        s0 = fm_add(s0, __shfl_xor_sync(0xffffffffu, s0, o));
        s1 = fm_add(s1, __shfl_xor_sync(0xffffffffu, s1, o));
        s2 = fm_add(s2, __shfl_xor_sync(0xffffffffu, s2, o));
        s3 = fm_add(s3, __shfl_xor_sync(0xffffffffu, s3, o));
    }
    if (!active) return;
    const float sum = fm_add(fm_add(s0, s2), fm_add(s1, s3));
    const float d = q8_1_finite(fm_div(amax, 127.0f));
    const uint32_t q4 = (uint32_t) (uint8_t) q8_1_code_fm(v.x, d, amax) |
                        ((uint32_t) (uint8_t) q8_1_code_fm(v.y, d, amax) << 8) |
                        ((uint32_t) (uint8_t) q8_1_code_fm(v.z, d, amax) << 16) |
                        ((uint32_t) (uint8_t) q8_1_code_fm(v.w, d, amax) << 24);
    reinterpret_cast<uint32_t*>(y[ib].qs)[lane8] = q4;
    if (lane8 == 0) y[ib].ds = q8_1_ds(d, sum);
}

}  // namespace basalt::kernels
