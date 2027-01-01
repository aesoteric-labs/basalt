// Compact 3-block/SM FP16 Tensor Core MQA compute loop, epilogue, and dynamic split-K helpers for DeepSeek-V4.1.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41::mqa_tc {

constexpr int kTcThreads = 256;
constexpr int kTcHeads = 16;
constexpr int kTcTile = 16;
constexpr int kTcLd = kAttnHeadDim + 8;   // 520 halves (zero bank conflicts for ldmatrix)
constexpr int kTcPLd = kTcTile + 8;       // 24 halves (48 bytes = 16-byte aligned, zero bank conflicts)
constexpr int kWinTilesMax = (kAttnWindow + kTcTile - 1) / kTcTile;  // 8

struct MqaTcRowDesc {
    const uint8_t* win_base;
    const uint8_t* comp_base;
    const int32_t* sel_row;
    int wn;
    int wstart_mod;
    int wcap;
    int n_sel;
    int comp_lim;
};

struct MqaTcSmem {
    alignas(128) uint16_t ks[kTcTile * kTcLd];        // 16,640 B (stages Q once, then 16 KV rows)
    alignas(128) float sp[8 * kTcHeads * kTcTile];    // 8,192 B (8 K-warps x 16H x 16K scores)
    alignas(128) uint16_t ph[kTcHeads * kTcPLd];      // 768 B
    float alpha_s[kTcHeads];                          // 64 B
    float l_s[kTcHeads];                              // 64 B
    float m_s[kTcHeads];                              // 64 B
    int row_ok[kTcTile];                              // 64 B
    MqaTcRowDesc d;                                   // 48 B (keeps row pointers/limits out of regs)
};

__device__ __forceinline__ int mqa_tc_mod_pos(int start, int cap) {
    int r = (int) ((int64_t) start % cap);
    if (r < 0) r += cap;
    return r;
}

__device__ __forceinline__ int mqa_tc_resolve_row(const MqaTcRowDesc& d, int t_idx, int c_load) {
    if (t_idx < kWinTilesMax) {
        const int j = t_idx * kTcTile + c_load;
        if (j < d.wn) {
            int r = d.wstart_mod + j;
            while (r >= d.wcap) r -= d.wcap;
            return r;
        }
        return -1;
    }
    const int j = (t_idx - kWinTilesMax) * kTcTile + c_load;
    if (j < d.n_sel) {
        const int id_c = d.sel_row[j];
        if (id_c >= 0 && id_c < d.comp_lim) return id_c;
    }
    return -1;
}

template <bool kPacked>
__device__ __forceinline__ void mqa_tc_load_tile(uint16_t* ks, int* row_ok, const MqaTcRowDesc& d, int t_idx, int r,
                                                 int c_load, int l16) {
    if (l16 == 0) row_ok[c_load] = r >= 0 ? 1 : 0;
    uint16_t* dst = ks + c_load * kTcLd + l16 * 32;
    if constexpr (kPacked) {
        if (r >= 0) {
            if (t_idx < kWinTilesMax) {
                const uint8_t* row = d.win_base + (size_t) r * kWinRowBytes;
                const __half2 hs = __float2half2_rn(rows::ue8m0_value(row[kLatent + l16]));
                const uint4 u0 = reinterpret_cast<const uint4*>(row)[l16 * 2];
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    e4m3x2_to_h2(u0.x & 0xffffu, hs), e4m3x2_to_h2(u0.x >> 16, hs),
                    e4m3x2_to_h2(u0.y & 0xffffu, hs), e4m3x2_to_h2(u0.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
                    e4m3x2_to_h2(u0.z & 0xffffu, hs), e4m3x2_to_h2(u0.z >> 16, hs),
                    e4m3x2_to_h2(u0.w & 0xffffu, hs), e4m3x2_to_h2(u0.w >> 16, hs));
                const uint4 u1 = reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
                *reinterpret_cast<uint4*>(dst + 16) = make_uint4(
                    e4m3x2_to_h2(u1.x & 0xffffu, hs), e4m3x2_to_h2(u1.x >> 16, hs),
                    e4m3x2_to_h2(u1.y & 0xffffu, hs), e4m3x2_to_h2(u1.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 24) = make_uint4(
                    e4m3x2_to_h2(u1.z & 0xffffu, hs), e4m3x2_to_h2(u1.z >> 16, hs),
                    e4m3x2_to_h2(u1.w & 0xffffu, hs), e4m3x2_to_h2(u1.w >> 16, hs));
            } else {
                const uint8_t* row = d.comp_base + (size_t) r * kCompRowBytes;
                const uint4 q = reinterpret_cast<const uint4*>(row)[l16];
                const uint16_t sc16 = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
                const __half2 hs0 =
                    __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 & 0xffu), __NV_E4M3)));
                const __half2 hs1 =
                    __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 >> 8), __NV_E4M3)));
                *reinterpret_cast<uint4*>(dst) = fp4x8_to_h8(q.x, hs0);
                *reinterpret_cast<uint4*>(dst + 8) = fp4x8_to_h8(q.y, hs0);
                *reinterpret_cast<uint4*>(dst + 16) = fp4x8_to_h8(q.z, hs1);
                *reinterpret_cast<uint4*>(dst + 24) = fp4x8_to_h8(q.w, hs1);
            }
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst) = z;
            *reinterpret_cast<uint4*>(dst + 8) = z;
            *reinterpret_cast<uint4*>(dst + 16) = z;
            *reinterpret_cast<uint4*>(dst + 24) = z;
        }
    } else {
        if (r >= 0) {
            const uint8_t* base = (t_idx < kWinTilesMax) ? d.win_base : d.comp_base;
            const uint4* src = reinterpret_cast<const uint4*>(base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
            *reinterpret_cast<uint4*>(dst) = src[0];
            *reinterpret_cast<uint4*>(dst + 8) = src[1];
            *reinterpret_cast<uint4*>(dst + 16) = src[2];
            *reinterpret_cast<uint4*>(dst + 24) = src[3];
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst) = z;
            *reinterpret_cast<uint4*>(dst + 8) = z;
            *reinterpret_cast<uint4*>(dst + 16) = z;
            *reinterpret_cast<uint4*>(dst + 24) = z;
        }
    }
}

// Unified 16-head TC MQA compute loop: populates acc[8][4] and sm.m_s/sm.l_s, returning false if no valid keys exist.
// Keeps Q in warp registers (q_frag[4][4]) so smem stays ~25.4 KiB with <= 80 regs and 0 B stack (3 blocks/SM).
template <bool kPacked, bool kFused>
__device__ __forceinline__ bool mqa_tc_loop(MqaTcSmem& sm, const float* q_ptr, float scale, int tile_beg,
                                            int tile_end, const float* sinks_h0, bool apply_q_rope,
                                            float (&acc)[8][4]) {
    const int tid = (int) threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int id = lane >> 3, r8 = lane & 7;
    const int c_load = tid >> 4, l16 = tid & 15;
    const int h_sm = w * 2 + (lane >> 4), k16 = lane & 15;

    // Locate first non-empty tile in [tile_beg, tile_end).
    int cur = (tile_beg < kWinTilesMax && tile_beg * kTcTile >= sm.d.wn) ? kWinTilesMax : tile_beg;
    int cur_r = -1;
    bool any_cur = false;
    while (cur < tile_end) {
        cur_r = mqa_tc_resolve_row(sm.d, cur, c_load);
        if (cur < kWinTilesMax) {
            any_cur = true;
            break;
        }
        any_cur = __syncthreads_or(cur_r >= 0);
        if (any_cur) break;
        ++cur;
    }
    if (!any_cur) return false;

    if (k16 == 0) {
        sm.m_s[h_sm] = kFused ? sinks_h0[h_sm] : -INFINITY;
        sm.l_s[h_sm] = kFused ? 1.f : 0.f;
    }

    // Load scaled Q [16, 512] into sm.ks -> warp registers q_frag[4][4], freeing sm.ks for KV tiles.
    // When apply_q_rope is set, sm.sp[0..63] holds precomputed (cos*mscale, sin*mscale) for the 32 RoPE pairs.
    {
        const float4* qg4 = reinterpret_cast<const float4*>(q_ptr);
#pragma unroll
        for (int i = tid; i < kTcHeads * (kAttnHeadDim / 4); i += kTcThreads) {
            float4 v = qg4[i];
            const int h = i >> 7, e4 = i & 127;
            if (apply_q_rope && e4 >= kAttnNopeDim / 4) {
                const int p0 = (e4 - kAttnNopeDim / 4) * 2;
                const float c0 = sm.sp[2 * p0], s0 = sm.sp[2 * p0 + 1];
                const float c1 = sm.sp[2 * p0 + 2], s1 = sm.sp[2 * p0 + 3];
                const float vx = v.x * c0 - v.y * s0;
                const float vy = v.x * s0 + v.y * c0;
                const float vz = v.z * c1 - v.w * s1;
                const float vw = v.z * s1 + v.w * c1;
                v.x = vx; v.y = vy; v.z = vz; v.w = vw;
            }
            const __half2 h01 = __floats2half2_rn(v.x * scale, v.y * scale);
            const __half2 h23 = __floats2half2_rn(v.z * scale, v.w * scale);
            *reinterpret_cast<uint2*>(sm.ks + h * kTcLd + e4 * 4) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
    __syncthreads();

    uint32_t q_frag[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int kb = w * 64 + k * 16;
        ldsm4(q_frag[k], sm.ks + ((id & 1) * 8 + r8) * kTcLd + kb + (id >> 1) * 8);
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll 1
    for (int t = cur; t < tile_end;) {
        mqa_tc_load_tile<kPacked>(sm.ks, sm.row_ok, sm.d, t, cur_r, c_load, l16);
        __syncthreads();

        // S = Q K^T: 8 warps split K = 512 into 64 dims/warp; 8-key halves run sequentially to cap live regs <= 80.
        {
            const int row = lane >> 2;
            const int col0 = (lane & 3) * 2;
            float* spw = sm.sp + w * (kTcHeads * kTcTile);
#pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int kb = w * 64 + kk * 32;
                    uint32_t b[4];
                    ldsm4(b, sm.ks + (cp * 8 + r8) * kTcLd + kb + id * 8);
                    uint32_t ch[2] = {0u, 0u};
                    mma16816_hacc(ch, q_frag[2 * kk], b[0], b[1]);
                    mma16816_hacc(ch, q_frag[2 * kk + 1], b[2], b[3]);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ch[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ch[1]));
                    cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
                }
                *reinterpret_cast<float2*>(spw + row * kTcTile + cp * 8 + col0) = make_float2(cf[0], cf[1]);
                *reinterpret_cast<float2*>(spw + (row + 8) * kTcTile + cp * 8 + col0) = make_float2(cf[2], cf[3]);
            }
        }
        __syncthreads();

        // Online softmax over 16 keys across all 256 threads (half-warp per head), reducing 8 K-warp score partials.
        {
            const bool valid = sm.row_ok[k16] != 0;
            float sc = -INFINITY;
            if (valid) {
                const int off = h_sm * kTcTile + k16;
                const float s01 = sm.sp[0 * 256 + off] + sm.sp[1 * 256 + off];
                const float s23 = sm.sp[2 * 256 + off] + sm.sp[3 * 256 + off];
                const float s45 = sm.sp[4 * 256 + off] + sm.sp[5 * 256 + off];
                const float s67 = sm.sp[6 * 256 + off] + sm.sp[7 * 256 + off];
                sc = (s01 + s23) + (s45 + s67);
            }
            float mx = sc;
#pragma unroll
            for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            // Single-owner access on sm.m_s[h_sm] (k16 == 0 loads & broadcasts via warp shuffle) avoids any WAR race.
            const float m_old = __shfl_sync(0xffffffffu, k16 == 0 ? sm.m_s[h_sm] : 0.f, lane & 16);
            const bool init_inf = !kFused && (m_old == -INFINITY);
            const bool rescale = mx > m_old;
            const float nm = rescale ? mx : m_old;
            const float alpha = init_inf ? 0.f : (rescale ? __expf(m_old - nm) : 1.f);
            const float p = (valid && sc > -INFINITY) ? __expf(sc - nm) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            sm.ph[h_sm * kTcPLd + k16] = __half_as_ushort(__float2half_rn(p));
            if (k16 == 0) {
                sm.m_s[h_sm] = nm;
                sm.l_s[h_sm] = (rescale || init_inf) ? (sm.l_s[h_sm] * alpha + sum) : (sm.l_s[h_sm] + sum);
                sm.alpha_s[h_sm] = alpha;
            }
        }
        __syncthreads();

        // O = O * alpha + P V (8 warps x 64 output dims, k = 16 single step).
        {
            const float a0 = sm.alpha_s[lane >> 2], a1 = sm.alpha_s[(lane >> 2) + 8];
            if (__any_sync(0xffffffffu, a0 != 1.f)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j][0] *= a0;
                    acc[j][1] *= a0;
                }
            }
            if (__any_sync(0xffffffffu, a1 != 1.f)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j][2] *= a1;
                    acc[j][3] *= a1;
                }
            }
            uint32_t ah[4];
            ldsm4(ah, sm.ph + ((id & 1) * 8 + r8) * kTcPLd + (id >> 1) * 8);
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                uint32_t b[4];
                ldsm4t(b, sm.ks + ((id & 1) * 8 + r8) * kTcLd + w * 64 + jj * 16 + (id >> 1) * 8);
                uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
                mma16816_hacc(d0, ah, b[0], b[1]);
                mma16816_hacc(d1, ah, b[2], b[3]);
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
                acc[2 * jj][0] += f00.x; acc[2 * jj][1] += f00.y;
                acc[2 * jj][2] += f01.x; acc[2 * jj][3] += f01.y;
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
                acc[2 * jj + 1][0] += f10.x; acc[2 * jj + 1][1] += f10.y;
                acc[2 * jj + 1][2] += f11.x; acc[2 * jj + 1][3] += f11.y;
            }
        }

        // Advance to next non-empty tile; the first __syncthreads_or doubles as the post-PV barrier on sm.ks.
        ++t;
        if (t < kWinTilesMax && t * kTcTile >= sm.d.wn) t = kWinTilesMax;
        if (t >= tile_end) break;
        cur_r = mqa_tc_resolve_row(sm.d, t, c_load);
        if (t < kWinTilesMax) {
            __syncthreads();
            continue;
        }
        bool any_nxt = __syncthreads_or(cur_r >= 0);
        while (!any_nxt && ++t < tile_end) {
            cur_r = mqa_tc_resolve_row(sm.d, t, c_load);
            any_nxt = __syncthreads_or(cur_r >= 0);
        }
        if (!any_nxt) break;
    }
    return true;
}

__device__ __forceinline__ void mqa_tc_sincos(int qpos, float step, float mscale, bool inverse, float& cs_c,
                                              float& cs_s) {
    // Double-precision Payne-Hanek-free quadrant reduction onto [-pi/4, pi/4] + degree-7/8 minimax polynomials
    // (< 0.5 ULP vs IEEE sincosf, zero libdevice call, STACK:0 LOCAL:0).
    constexpr double kInvHalfPi = 0.63661977236758134307553505349006;
    constexpr double kHalfPiHi = 1.57079632679489661923132169163975;
    const double ang = (double) ((float) qpos * step);
    const double qd = rint(ang * kInvHalfPi);
    const int q = (int) qd;
    const float r = (float) (ang - qd * kHalfPiHi);
    const float r2 = r * r;
    float s = fmaf(r2, 2.601903036e-6f, -1.980741872e-4f);
    s = fmaf(r2, s, 8.333025500e-3f);
    s = fmaf(r2, s, -1.666665668e-1f);
    s = fmaf(r * r2, s, r);
    float c = fmaf(r2, 2.443315712e-5f, -1.388731625e-3f);
    c = fmaf(r2, c, 4.166664183e-2f);
    c = fmaf(r2, c, -0.5f);
    c = fmaf(r2, c, 1.f);
    float sc = (q & 1) ? -s : c;
    float ss = (q & 1) ? c : s;
    if (q & 2) {
        sc = -sc;
        ss = -ss;
    }
    cs_c = sc * mscale;
    cs_s = ss * (inverse ? -mscale : mscale);
}

template <bool kFused>
__device__ __forceinline__ void mqa_tc_epilogue(MqaTcSmem& sm, bool had_keys, const float (&acc)[8][4], int qpos,
                                                const RopeTable& rope, float* out_h0, kernels::Q81Fm* out_q8_h0,
                                                float* mlp0, size_t ml_head, __half* o0, size_t o_head) {
    const int tid = (int) threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int row0 = lane >> 2, row1 = row0 + 8;
    const int q4 = lane & 3;
    if constexpr (kFused) {
        (void) mlp0; (void) ml_head; (void) o0; (void) o_head;
        if (!had_keys) {
            if (out_h0 != nullptr) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = w * 64 + j * 8 + q4 * 2;
                    *reinterpret_cast<float2*>(out_h0 + (size_t) row0 * kAttnHeadDim + col) = make_float2(0.f, 0.f);
                    *reinterpret_cast<float2*>(out_h0 + (size_t) row1 * kAttnHeadDim + col) = make_float2(0.f, 0.f);
                }
            }
            if (out_q8_h0 != nullptr) {
                const float z[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const size_t ib0 = (size_t) row0 * (kAttnHeadDim / 32) + (size_t) (2 * w + b);
                    const size_t ib1 = (size_t) row1 * (kAttnHeadDim / 32) + (size_t) (2 * w + b);
                    kernels::q8_1_store_fm_quad(z, z, out_q8_h0, ib0, q4);
                    kernels::q8_1_store_fm_quad(z, z, out_q8_h0, ib1, q4);
                }
            }
            return;
        }
        const float inv0 = 1.f / sm.l_s[row0], inv1 = 1.f / sm.l_s[row1];
        if (w < 7) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                float v0[4], v1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jf = b * 4 + j;
                    v0[j] = acc[jf][0] * inv0;
                    v1[j] = acc[jf][1] * inv0;
                    if (out_h0 != nullptr) {
                        const int col = w * 64 + jf * 8 + q4 * 2;
                        *reinterpret_cast<float2*>(out_h0 + (size_t) row0 * kAttnHeadDim + col) =
                            make_float2(v0[j], v1[j]);
                    }
                }
                if (out_q8_h0 != nullptr)
                    kernels::q8_1_store_fm_quad(v0, v1, out_q8_h0,
                                                (size_t) row0 * (kAttnHeadDim / 32) + (size_t) (2 * w + b), q4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jf = b * 4 + j;
                    v0[j] = acc[jf][2] * inv1;
                    v1[j] = acc[jf][3] * inv1;
                    if (out_h0 != nullptr) {
                        const int col = w * 64 + jf * 8 + q4 * 2;
                        *reinterpret_cast<float2*>(out_h0 + (size_t) row1 * kAttnHeadDim + col) =
                            make_float2(v0[j], v1[j]);
                    }
                }
                if (out_q8_h0 != nullptr)
                    kernels::q8_1_store_fm_quad(v0, v1, out_q8_h0,
                                                (size_t) row1 * (kAttnHeadDim / 32) + (size_t) (2 * w + b), q4);
            }
            return;
        }
        // Warp 7 stages normalized dims 448..511 into dead sm.sp (4 KiB of 8 KiB) so acc[8][4] is dead during RoPE.
        float* stage = sm.sp;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int off = (j * 32 + lane) * 4;
            *reinterpret_cast<float4*>(stage + off) =
                make_float4(acc[j][0] * inv0, acc[j][1] * inv0, acc[j][2] * inv1, acc[j][3] * inv1);
        }
        float cs_c, cs_s;
        mqa_tc_sincos(qpos, rope.step[lane], rope.mscale, true, cs_c, cs_s);
#pragma unroll 1
        for (int b = 0; b < 2; ++b) {
            float v0[4], v1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jf = b * 4 + j;
                const int pair = jf * 4 + q4;
                const float c = __shfl_sync(0xffffffffu, cs_c, pair);
                const float s = __shfl_sync(0xffffffffu, cs_s, pair);
                const float2 v = *reinterpret_cast<const float2*>(stage + (jf * 32 + lane) * 4);
                v0[j] = v.x * c - v.y * s;
                v1[j] = v.x * s + v.y * c;
                if (out_h0 != nullptr) {
                    const int col = 7 * 64 + jf * 8 + q4 * 2;
                    *reinterpret_cast<float2*>(out_h0 + (size_t) row0 * kAttnHeadDim + col) = make_float2(v0[j], v1[j]);
                }
            }
            if (out_q8_h0 != nullptr)
                kernels::q8_1_store_fm_quad(v0, v1, out_q8_h0, (size_t) row0 * (kAttnHeadDim / 32) + (size_t) (14 + b),
                                            q4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jf = b * 4 + j;
                const int pair = jf * 4 + q4;
                const float c = __shfl_sync(0xffffffffu, cs_c, pair);
                const float s = __shfl_sync(0xffffffffu, cs_s, pair);
                const float2 v = *reinterpret_cast<const float2*>(stage + (jf * 32 + lane) * 4 + 2);
                v0[j] = v.x * c - v.y * s;
                v1[j] = v.x * s + v.y * c;
                if (out_h0 != nullptr) {
                    const int col = 7 * 64 + jf * 8 + q4 * 2;
                    *reinterpret_cast<float2*>(out_h0 + (size_t) row1 * kAttnHeadDim + col) = make_float2(v0[j], v1[j]);
                }
            }
            if (out_q8_h0 != nullptr)
                kernels::q8_1_store_fm_quad(v0, v1, out_q8_h0, (size_t) row1 * (kAttnHeadDim / 32) + (size_t) (14 + b),
                                            q4);
        }
    } else {
        (void) qpos; (void) rope; (void) out_h0; (void) out_q8_h0;
        if (!had_keys) {
            if (tid < kTcHeads) {
                float* m = mlp0 + (size_t) tid * ml_head;
                m[0] = -INFINITY;
                m[1] = 0.f;
            }
            return;
        }
        if (tid < kTcHeads) {
            float* mlp = mlp0 + (size_t) tid * ml_head;
            mlp[0] = sm.m_s[tid];
            mlp[1] = sm.l_s[tid];
        }
        // Normalize partial sum by chunk denominator l_s >= 1 before storing FP16 (2x lower o_part bandwidth, no overflow).
        const float inv0 = sm.l_s[row0] > 0.f ? (1.f / sm.l_s[row0]) : 0.f;
        const float inv1 = sm.l_s[row1] > 0.f ? (1.f / sm.l_s[row1]) : 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = w * 64 + j * 8 + (lane & 3) * 2;
            *reinterpret_cast<__half2*>(o0 + (size_t) row0 * o_head + col) =
                __floats2half2_rn(acc[j][0] * inv0, acc[j][1] * inv0);
            *reinterpret_cast<__half2*>(o0 + (size_t) row1 * o_head + col) =
                __floats2half2_rn(acc[j][2] * inv1, acc[j][3] * inv1);
        }
    }
}

// Choose split-K factor for TC MQA: target a single full 3-block/SM wave without over-splitting o_part bandwidth,
// switching to fused single-pass (n_splits == 1, zero o_part and zero merge) once head-group blocks saturate SMs.
inline int choose_tc_splits(int n_rows, int n_sel, int max_chunks, int sms) {
    const int base_blocks = n_rows * (kAttnHeads / kTcHeads);
    if (n_sel == 0) {
        return (base_blocks * 2 >= sms || n_rows >= 8) ? 1 : std::min(max_chunks, 2);
    }
    const int cap_blocks = 3 * sms;
    if (base_blocks * 2 > cap_blocks) return 1;
    int best = 1;
    constexpr int kDivs[] = {1, 2, 4, 5, 8, 10};
    for (int d : kDivs) {
        if (d > max_chunks) break;
        if (base_blocks * d <= cap_blocks) best = d;
    }
    if (base_blocks * 2 >= sms && best > 2) best = 2;
    else if (base_blocks * 3 >= sms && best > 4) best = 4;
    return best;
}

// Effective batch tile capacity when using FP16 o_part (2x smaller per split, clamped to n_rows before int cast).
inline int mqa_tc_eff_cap(int ws_cap, int n_rows, int max_chunks, int n_splits) {
    const size_t ws_per_row_max = (size_t) max_chunks * (kAttnHeadDim + 2);
    const size_t ws_per_row_cur = (size_t) n_splits * (kAttnHeadDim / 2 + 2);
    const size_t scaled = ((size_t) ws_cap * ws_per_row_max) / ws_per_row_cur;
    return (int) std::min<size_t>((size_t) n_rows, std::max<size_t>((size_t) ws_cap, scaled));
}

}  // namespace basalt::models::deepseek41::mqa_tc
