// Sparse MQA with an attention sink, the inverse RoPE of its output, and the RoPE tables: adapted from the
// DeepSeek-V4.1 attention graph (build_attention41) and ggml's rope_ext / rope_ext_back in the llama.cpp
// DeepSeek-V4.1 support.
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
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/kernels/mqa_chunk.cuh"
#include "basalt/kernels/pdl.hpp"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace basalt::models::deepseek41 {

// ---- RoPE tables ------------------------------------------------------------------------------------------------

namespace {

float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * std::log((float) n_ctx_orig / (n_rot * 2.0f * 3.14159265358979323846f)) / (2.0f * std::log(base));
}

}  // namespace

RopeTable make_rope_table(float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast,
                          float beta_slow, int n_ctx_orig) {
    constexpr int n_dims = kAttnRopeDim;
    const float lo = std::max(0.0f, std::floor(yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base)));
    const float hi = std::min((float) (n_dims - 1), std::ceil(yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base)));
    const float theta_scale = std::pow(freq_base, -2.0f / n_dims);
    RopeTable t{};
    float extrap = 1.0f;
    for (int i = 0; i < n_dims / 2; ++i) {
        float step = freq_scale * extrap;
        if (ext_factor != 0.0f) {
            const float y = ((float) i - lo) / std::max(0.001f, hi - lo);
            const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
            step = step * (1.0f - ramp) + extrap * ramp;
        }
        t.step[i] = step;
        extrap *= theta_scale;
    }
    t.mscale = attn_factor;
    if (ext_factor != 0.0f) t.mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    return t;
}

RopeTable rope_table_window() { return make_rope_table(10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0); }

RopeTable rope_table_compressed(float freq_base, float factor, float beta_fast, float beta_slow, int n_ctx_orig) {
    const float freq_scale = 1.0f / factor;
    // the YaRN magnitude correction is cancelled, as the model's reference applies none
    const float attn_factor = 1.0f / (1.0f + 0.1f * std::log(1.0f / freq_scale));
    return make_rope_table(freq_base, freq_scale, 1.0f, attn_factor, beta_fast, beta_slow, n_ctx_orig);
}

namespace {

constexpr int kBlockThreads = 256;

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// One warp per row: the rope pairs of the last 64 dims.
__global__ void rope_rows_kernel(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos,
                                 RopeTable rope, bool inverse) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int row = blockIdx.x;
    const int i = threadIdx.x;  // pair
    if (row >= n_rows || i >= kAttnRopeDim / 2) return;
    float* p = rows + (size_t) row * row_stride + (row_stride - kAttnRopeDim) + 2 * i;
    float x0 = p[0], x1 = p[1];
    rotate_pair(x0, x1, (float) pos[row / rows_per_pos], rope.step[i], rope.mscale, inverse);
    p[0] = x0;
    p[1] = x1;
}

// ---- partial attention: one block per (chunk of 64 keys, group of HB heads, token) ---------------------------

// How a row type is read (mqa_chunk.cuh): Raw4 values 4i..4i+3 (i < 128) and Raw2 values 2i, 2i+1 (i < 256) as loaded, with
// their scale where the row has one; converted to float at use.
namespace mqa = basalt::kernels::mqa;
using mqa::NoScales;
static_assert(mqa::kChunk == kAttnChunk && mqa::kLatent == kAttnHeadDim && mqa::kThreads == kBlockThreads, "the shared chunk stage");
struct RowF32 {
    using Raw4 = float4;
    using Raw2 = float2;
    using Scales = NoScales;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static constexpr int kRowBytes = kAttnHeadDim * 4;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const float4*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) { k[0] = v.x; k[1] = v.y; k[2] = v.z; k[3] = v.w; }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
};
struct RowF16 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    using Scales = NoScales;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static constexpr int kRowBytes = kAttnHeadDim * 2;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint2*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        k[0] = a.x; k[1] = a.y; k[2] = b.x; k[3] = b.y;
    }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
        k[0] = f.x; k[1] = f.y;
    }
};
// ---- Compact 3-block/SM FP16 Tensor Core MQA (16 heads x 16-key tiles, register-resident Q) ----
using mqa_tc::e4m3x2_to_h2;
using mqa_tc::fp4x8_to_h8;
using mqa_tc::ldsm4;
using mqa_tc::ldsm4t;
using mqa_tc::mma16816_hacc;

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
            if (r >= d.wcap) r -= d.wcap;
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
                                            int tile_end, const float* sinks_h0, float (&acc)[8][4]) {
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
    {
        const float4* qg4 = reinterpret_cast<const float4*>(q_ptr);
#pragma unroll
        for (int i = tid; i < kTcHeads * (kAttnHeadDim / 4); i += kBlockThreads) {
            const float4 v = qg4[i];
            const __half2 h01 = __floats2half2_rn(v.x * scale, v.y * scale);
            const __half2 h23 = __floats2half2_rn(v.z * scale, v.w * scale);
            const int h = i >> 7, e4 = i & 127;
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
            const float m_old = sm.m_s[h_sm];
            const float nm = fmaxf(m_old, mx);
            const float alpha = (!kFused && m_old == -INFINITY) ? 0.f : __expf(m_old - nm);
            const float p = valid ? __expf(sc - nm) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            sm.ph[h_sm * kTcPLd + k16] = __half_as_ushort(__float2half_rn(p));
            if (k16 == 0) {
                sm.m_s[h_sm] = nm;
                sm.l_s[h_sm] = sm.l_s[h_sm] * alpha + sum;
                sm.alpha_s[h_sm] = alpha;
            }
        }
        __syncthreads();

        // O = O * alpha + P V (8 warps x 64 output dims, k = 16 single step).
        {
            const float a0 = sm.alpha_s[lane >> 2], a1 = sm.alpha_s[(lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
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

template <bool kFused>
__device__ __forceinline__ void mqa_tc_epilogue(MqaTcSmem& sm, bool had_keys, const float (&acc)[8][4], int qpos,
                                                const RopeTable& rope, float* out_h0, float* mlp0, size_t ml_head,
                                                __half* o0, size_t o_head) {
    const int tid = (int) threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int row0 = lane >> 2, row1 = row0 + 8;
    if constexpr (kFused) {
        if (!had_keys) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = w * 64 + j * 8 + (lane & 3) * 2;
                *reinterpret_cast<float2*>(out_h0 + (size_t) row0 * kAttnHeadDim + col) = make_float2(0.f, 0.f);
                *reinterpret_cast<float2*>(out_h0 + (size_t) row1 * kAttnHeadDim + col) = make_float2(0.f, 0.f);
            }
            return;
        }
        const float inv0 = 1.f / sm.l_s[row0], inv1 = 1.f / sm.l_s[row1];
        if (w < 7) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = w * 64 + j * 8 + (lane & 3) * 2;
                *reinterpret_cast<float2*>(out_h0 + (size_t) row0 * kAttnHeadDim + col) =
                    make_float2(acc[j][0] * inv0, acc[j][1] * inv0);
                *reinterpret_cast<float2*>(out_h0 + (size_t) row1 * kAttnHeadDim + col) =
                    make_float2(acc[j][2] * inv1, acc[j][3] * inv1);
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
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        const double ang = (double) ((float) qpos * rope.step[lane]);
        const float red = (float) (ang - kTwoPi * rint(ang * kInvTwoPi));
        float cs_s, cs_c;
        __sincosf(red, &cs_s, &cs_c);
        cs_c *= rope.mscale;
        cs_s *= -rope.mscale;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int pair = j * 4 + (lane & 3);
            const float c = __shfl_sync(0xffffffffu, cs_c, pair);
            const float s = __shfl_sync(0xffffffffu, cs_s, pair);
            const float4 v = *reinterpret_cast<const float4*>(stage + (j * 32 + lane) * 4);
            const int col = 7 * 64 + j * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(out_h0 + (size_t) row0 * kAttnHeadDim + col) =
                make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
            *reinterpret_cast<float2*>(out_h0 + (size_t) row1 * kAttnHeadDim + col) =
                make_float2(v.z * c - v.w * s, v.z * s + v.w * c);
        }
    } else {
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

template <bool kPacked, bool kFused>
__global__ void __launch_bounds__(kBlockThreads, 3)
mqa_tc_kernel(MqaArgs a, int total_tiles, int n_splits, __half* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ MqaTcSmem sm;
    const int g = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int slot = kFused ? 0 : (int) blockIdx.z;
    const int head0 = g * kTcHeads;
    if (threadIdx.x == 0) {
        const bool sparse = a.sel != nullptr && a.n_sel > 0;
        sm.d = {
            static_cast<const uint8_t*>(a.win),
            static_cast<const uint8_t*>(a.comp),
            sparse ? (a.sel + (size_t) t * a.n_sel) : nullptr,
            a.win_n[t],
            mqa_tc_mod_pos(a.win_start[t], a.win_cap),
            a.win_cap,
            sparse ? a.n_sel : 0,
            sparse ? a.comp_limit[t] : 0,
        };
    }
    __syncthreads();
    const int tile_beg = kFused ? 0 : (slot * total_tiles) / n_splits;
    const int tile_end = kFused ? total_tiles : ((slot + 1) * total_tiles) / n_splits;
    const float* q_ptr = a.q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim;
    float acc[8][4];
    const bool had_keys = mqa_tc_loop<kPacked, kFused>(sm, q_ptr, a.scale, tile_beg, tile_end,
                                                       kFused ? (a.sinks + head0) : nullptr, acc);
    float* out_h0 = kFused ? (a.out + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim) : nullptr;
    float* mlp0 = kFused ? nullptr : (ml + (((size_t) t * kAttnHeads + head0) * n_splits + slot) * 2);
    __half* o0 = kFused ? nullptr : (o_part + (((size_t) t * kAttnHeads + head0) * n_splits + slot) * kAttnHeadDim);
    mqa_tc_epilogue<kFused>(sm, had_keys, acc, kFused ? a.pos[t] : 0, a.rope, out_h0, mlp0, (size_t) n_splits * 2, o0,
                            (size_t) n_splits * kAttnHeadDim);
}

template <bool kPacked, bool kFused>
__global__ void __launch_bounds__(kBlockThreads, 3)
mqa_tc_batch_kernel(MqaBatchArgs a, int row0, int total_tiles, int n_splits, __half* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ MqaTcSmem sm;
    const int g = (int) blockIdx.x;
    const int local_r = (int) blockIdx.y;
    const int slot = kFused ? 0 : (int) blockIdx.z;
    const int gr = row0 + local_r;
    const int head0 = g * kTcHeads;
    if (threadIdx.x == 0) {
        const MqaBatchSeg& sg = a.seg[a.row_seg[gr]];
        const int lt = a.row_local[gr];
        const bool sparse = a.sel != nullptr && a.n_sel > 0;
        sm.d = {
            static_cast<const uint8_t*>(sg.win),
            static_cast<const uint8_t*>(sg.comp),
            sparse ? (a.sel + (size_t) gr * a.n_sel) : nullptr,
            sg.dpos[2 * a.pos_stride + lt],
            mqa_tc_mod_pos(sg.dpos[a.pos_stride + lt], a.win_cap),
            a.win_cap,
            sparse ? a.n_sel : 0,
            sparse ? sg.dpos[3 * a.pos_stride + lt] : 0,
        };
    }
    __syncthreads();
    const int tile_beg = kFused ? 0 : (slot * total_tiles) / n_splits;
    const int tile_end = kFused ? total_tiles : ((slot + 1) * total_tiles) / n_splits;
    const float* q_ptr = a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim;
    float acc[8][4];
    const bool had_keys = mqa_tc_loop<kPacked, kFused>(sm, q_ptr, a.scale, tile_beg, tile_end,
                                                       kFused ? (a.sinks + head0) : nullptr, acc);
    float* out_h0 = kFused ? (a.out + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim) : nullptr;
    float* mlp0 = kFused ? nullptr : (ml + (((size_t) local_r * kAttnHeads + head0) * n_splits + slot) * 2);
    __half* o0 = kFused ? nullptr : (o_part + (((size_t) local_r * kAttnHeads + head0) * n_splits + slot) * kAttnHeadDim);
    mqa_tc_epilogue<kFused>(sm, had_keys, acc, kFused ? a.qpos[gr] : 0, a.rope, out_h0, mlp0, (size_t) n_splits * 2, o0,
                            (size_t) n_splits * kAttnHeadDim);
}

template <bool kPacked>
__global__ void __launch_bounds__(kBlockThreads, 2)
mqa_tc_partial_batch_dev_kernel(MqaBatchDevArgs a, int row0, int n_win, int n_chunks_total, float* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int slot = (int) blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = (int) blockIdx.y;
    const int local_r = (int) blockIdx.z;
    const int gr = row0 + local_r;
    const int tid = (int) threadIdx.x;
    const int si = (int) a.row_seg[gr];
    const int lt = (int) a.row_local[gr];
    const int32_t* dpos = a.seg_dpos[si] + a.dpos_layer_offset;

    __shared__ int rowid[kAttnChunk];
    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int wn = dpos[2 * a.pos_stride + lt];
            if (j < wn) {
                const int ws = dpos[a.pos_stride + lt];
                const int cap = a.win_cap;
                r = (int) (((int64_t) ws + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) gr * a.n_sel + j];
            const int lim = dpos[3 * a.pos_stride + lt];
            if (id >= 0 && id < lim) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * kTcHeads;
    float* mlp0 = ml + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < kTcHeads) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }
    const float* q_ptr = a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim;
    float* o0 = o_part + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    const void* base = kWindow ? a.seg_win[si] : a.seg_comp[si];
    mqa_tc_chunk<kPacked>(kWindow, static_cast<const uint8_t*>(base), q_ptr, a.scale, rowid, mlp0,
                          (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

// Blocks [0, n_win) are window chunks (rows of type W, indexing the ring), the rest compressed chunks (rows of type C,
// indexing the selected ids).
template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads) mqa_partial_kernel(MqaArgs a, int n_win, int n_chunks_total, float* o_part,
                                                                    float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ int rowid[kAttnChunk];

    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            if (j < a.win_n[t]) {
                const int cap = a.win_cap;
                r = (int) (((int64_t) a.win_start[t] + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) t * a.n_sel + j];
            if (id >= 0 && id < a.comp_limit[t]) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) qs[i] = qg[i];
    __syncthreads();

    float* o0 = o_part + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(kWindow ? a.win : a.comp), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads) mqa_partial_batch_kernel(MqaBatchArgs a, int row0, int n_win,
                                                                          int n_chunks_total, float* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int local_r = blockIdx.z;
    const int gr = row0 + local_r;
    const int tid = threadIdx.x;
    const MqaBatchSeg& sg = a.seg[a.row_seg[gr]];
    const int lt = a.row_local[gr];

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ int rowid[kAttnChunk];

    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int wn = sg.dpos[2 * a.pos_stride + lt];
            if (j < wn) {
                const int ws = sg.dpos[a.pos_stride + lt];
                const int cap = a.win_cap;
                r = (int) (((int64_t) ws + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) gr * a.n_sel + j];
            const int lim = sg.dpos[3 * a.pos_stride + lt];
            if (id >= 0 && id < lim) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) qs[i] = qg[i];
    __syncthreads();

    float* o0 = o_part + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(kWindow ? sg.win : sg.comp), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads)
mqa_partial_batch_dev_kernel(MqaBatchDevArgs a, int row0, int n_win, int n_chunks_total, float* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int local_r = blockIdx.z;
    const int gr = row0 + local_r;
    const int tid = threadIdx.x;
    const int si = (int) a.row_seg[gr];
    const int lt = (int) a.row_local[gr];
    const int32_t* dpos = a.seg_dpos[si] + a.dpos_layer_offset;

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ int rowid[kAttnChunk];

    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int wn = dpos[2 * a.pos_stride + lt];
            if (j < wn) {
                const int ws = dpos[a.pos_stride + lt];
                const int cap = a.win_cap;
                r = (int) (((int64_t) ws + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) gr * a.n_sel + j];
            const int lim = dpos[3 * a.pos_stride + lt];
            if (id >= 0 && id < lim) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) qs[i] = qg[i];
    __syncthreads();

    float* o0 = o_part + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    const void* base = kWindow ? a.seg_win[si] : a.seg_comp[si];
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(base), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

// ---- merge of the chunks with the sink, then the inverse RoPE -------------------------------------------------

__global__ void __launch_bounds__(256) mqa_merge_kernel(const float* o_part, const float* ml, int n_chunks,
                                                        const float* sinks, const int32_t* pos, RopeTable rope,
                                                        float* out) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * kAttnHeads + h;
    float2 o[1];
    mqa::merge<1, false>(o_part + head * n_chunks * kAttnHeadDim, 0, ml + head * n_chunks * 2, 0, n_chunks, sinks + h, nullptr, o);
    float acc0 = o[0].x, acc1 = o[0].y;
    const int d = 2 * tid;
    if (d >= kAttnNopeDim) rotate_pair(acc0, acc1, (float) pos[t], rope.step[(d - kAttnNopeDim) / 2], rope.mscale, true);
    reinterpret_cast<float2*>(out + head * kAttnHeadDim)[tid] = make_float2(acc0, acc1);
}

// Merge of normalized FP16 split-K partials with the sink, then inverse RoPE.
__global__ void __launch_bounds__(256) mqa_merge_fp16_kernel(const __half* o_part, const float* ml, int n_chunks,
                                                             const float* sinks, const int32_t* pos, RopeTable rope,
                                                             float* out) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * kAttnHeads + h;
    const float* mlp = ml + head * n_chunks * 2;
    const __half* oh = o_part + head * n_chunks * kAttnHeadDim;
    const float sink = sinks[h];
    float M = sink;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, mlp[2 * c]);
    float denom = expf(sink - M);
    float acc0 = 0.f, acc1 = 0.f;
    for (int c = 0; c < n_chunks; ++c) {
        const float m = mlp[2 * c];
        if (m == -INFINITY) continue;
        const float w = mlp[2 * c + 1] * expf(m - M);
        denom += w;
        const float2 v = __half22float2(reinterpret_cast<const __half2*>(oh + (size_t) c * kAttnHeadDim)[tid]);
        acc0 = fmaf(v.x, w, acc0);
        acc1 = fmaf(v.y, w, acc1);
    }
    const float inv = 1.0f / denom;
    acc0 *= inv;
    acc1 *= inv;
    const int d = 2 * tid;
    if (d >= kAttnNopeDim) rotate_pair(acc0, acc1, (float) pos[t], rope.step[(d - kAttnNopeDim) / 2], rope.mscale, true);
    reinterpret_cast<float2*>(out + head * kAttnHeadDim)[tid] = make_float2(acc0, acc1);
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int sm_count_dev() {
    static std::atomic<int> cached[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64) {
        int s = cached[dev].load(std::memory_order_relaxed);
        if (s > 0) return s;
        cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
        if (s > 0) cached[dev].store(s, std::memory_order_relaxed);
        return s > 0 ? s : 1;
    }
    int s = 0;
    cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
    return s > 0 ? s : 1;
}

// 8 heads a block where the launch still fits one block per SM (the short windows: twice the blocks, each half the
// work), else 16; the heads of a block share no sums, so both give the same bits
template <class W, class C>
void launch_partial(const MqaArgs& a, int n_win, int n_total, float* o_part, float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * a.n_tokens <= sms)
        kernels::launch_pdl(mqa_partial_kernel<W, C, 8>, dim3(n_total, kAttnHeads / 8, a.n_tokens), dim3(kBlockThreads),
                            0, s, a, n_win, n_total, o_part, ml);
    else
        kernels::launch_pdl(mqa_partial_kernel<W, C, 16>, dim3(n_total, kAttnHeads / 16, a.n_tokens),
                            dim3(kBlockThreads), 0, s, a, n_win, n_total, o_part, ml);
    check_launch("mqa_partial");
}

template <class W, class C>
void launch_partial_batch(const MqaBatchArgs& a, int row0, int tile_rows, int n_win, int n_total, float* o_part,
                          float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * tile_rows <= sms)
        kernels::launch_pdl(mqa_partial_batch_kernel<W, C, 8>, dim3(n_total, kAttnHeads / 8, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    else
        kernels::launch_pdl(mqa_partial_batch_kernel<W, C, 16>, dim3(n_total, kAttnHeads / 16, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    check_launch("mqa_partial_batch");
}

template <class W, class C>
void launch_partial_batch_dev(const MqaBatchDevArgs& a, int row0, int tile_rows, int n_win, int n_total, float* o_part,
                              float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * tile_rows <= sms)
        kernels::launch_pdl(mqa_partial_batch_dev_kernel<W, C, 8>, dim3(n_total, kAttnHeads / 8, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    else
        kernels::launch_pdl(mqa_partial_batch_dev_kernel<W, C, 16>, dim3(n_total, kAttnHeads / 16, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    check_launch("mqa_partial_batch_dev");
}

}  // namespace

void rope_rows(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos, const RopeTable& rope,
               bool inverse, void* stream) {
    kernels::launch_pdl(rope_rows_kernel, dim3(n_rows), dim3(32), 0, (cudaStream_t) stream, rows, n_rows, row_stride,
                        rows_per_pos, pos, rope, inverse);
    check_launch("rope_rows");
}

namespace {
int win_chunks() { return (kAttnWindow + kAttnChunk - 1) / kAttnChunk; }
int sel_chunks(int n_sel) { return (n_sel + kAttnChunk - 1) / kAttnChunk; }

// Choose split-K factor for TC MQA: target a single full 3-block/SM wave without over-splitting o_part bandwidth,
// switching to fused single-pass (n_splits == 1, zero o_part and zero merge) once head-group blocks saturate SMs.
int choose_tc_splits(int n_rows, int n_sel, int max_chunks, int sms) {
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

template <bool kPacked>
void launch_tc_single(const MqaArgs& a, int total_tiles, int n_splits, float* workspace, cudaStream_t s) {
    constexpr int kGroups = kAttnHeads / kTcHeads;
    if (n_splits == 1) {
        kernels::launch_pdl(mqa_tc_kernel<kPacked, true>, dim3(kGroups, a.n_tokens), dim3(kBlockThreads), 0, s, a,
                            total_tiles, 1, nullptr, nullptr);
        check_launch("mqa_tc_fused");
        return;
    }
    __half* o_part = reinterpret_cast<__half*>(workspace);
    float* ml = workspace + (size_t) a.n_tokens * kAttnHeads * n_splits * (kAttnHeadDim / 2);
    kernels::launch_pdl(mqa_tc_kernel<kPacked, false>, dim3(kGroups, a.n_tokens, n_splits), dim3(kBlockThreads), 0, s,
                        a, total_tiles, n_splits, o_part, ml);
    check_launch("mqa_tc_partial");
    kernels::launch_pdl(mqa_merge_fp16_kernel, dim3(kAttnHeads, a.n_tokens), dim3(256), 0, s, o_part, ml, n_splits,
                        a.sinks, a.pos, a.rope, a.out);
    check_launch("mqa_merge_fp16");
}

template <bool kPacked>
void launch_tc_batch(const MqaBatchArgs& a, int ws_cap, int total_tiles, int max_chunks, int n_splits, float* workspace,
                     cudaStream_t s) {
    constexpr int kGroups = kAttnHeads / kTcHeads;
    if (n_splits == 1) {
        kernels::launch_pdl(mqa_tc_batch_kernel<kPacked, true>, dim3(kGroups, a.n_rows), dim3(kBlockThreads), 0, s, a,
                            0, total_tiles, 1, nullptr, nullptr);
        check_launch("mqa_tc_fused_batch");
        return;
    }
    // FP16 o_part halves workspace per chunk, allowing larger batch tiles without exceeding workspace size.
    const size_t ws_per_row_max = (size_t) max_chunks * (kAttnHeadDim + 2);
    const size_t ws_per_row_cur = (size_t) n_splits * (kAttnHeadDim / 2 + 2);
    const int eff_cap = std::max(ws_cap, (int) (((size_t) ws_cap * ws_per_row_max) / ws_per_row_cur));
    for (int r0 = 0; r0 < a.n_rows; r0 += eff_cap) {
        const int tr = std::min(eff_cap, a.n_rows - r0);
        __half* o_part = reinterpret_cast<__half*>(workspace);
        float* ml = workspace + (size_t) tr * kAttnHeads * n_splits * (kAttnHeadDim / 2);
        kernels::launch_pdl(mqa_tc_batch_kernel<kPacked, false>, dim3(kGroups, tr, n_splits), dim3(kBlockThreads), 0, s,
                            a, r0, total_tiles, n_splits, o_part, ml);
        check_launch("mqa_tc_partial_batch");
        kernels::launch_pdl(mqa_merge_fp16_kernel, dim3(kAttnHeads, tr), dim3(256), 0, s, o_part, ml, n_splits, a.sinks,
                            a.qpos + r0, a.rope, a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim);
        check_launch("mqa_merge_fp16");
    }
}
}  // namespace

size_t sparse_mqa_workspace_floats(int n_tokens, int n_sel) {
    const size_t n_chunks = (size_t) win_chunks() + sel_chunks(n_sel);
    return (size_t) n_tokens * kAttnHeads * n_chunks * (kAttnHeadDim + 2);
}

void sparse_mqa(const MqaArgs& a, float* workspace, void* stream) {
    if (a.n_tokens < 1 || a.n_tokens > kAttnMaxTokens) throw std::invalid_argument("sparse_mqa: n_tokens");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa: n_sel");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    const int eff_sel = sparse ? a.n_sel : 0;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(eff_sel);
    const int total_tiles = kWinTilesMax + (eff_sel + kTcTile - 1) / kTcTile;

    // window and compressed chunks share one launch
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;
    if (w == LatentType::Fp8 && c == LatentType::Fp4) {
        const int n_splits = choose_tc_splits(a.n_tokens, eff_sel, n_chunks, sm_count_dev());
        launch_tc_single<true>(a, total_tiles, n_splits, workspace, s);
        return;
    }
    if (w == LatentType::F16 && c == LatentType::F16) {
        const int n_splits = choose_tc_splits(a.n_tokens, eff_sel, n_chunks, sm_count_dev());
        launch_tc_single<false>(a, total_tiles, n_splits, workspace, s);
        return;
    }
    float* o_part = workspace;
    float* ml = workspace + (size_t) a.n_tokens * kAttnHeads * n_chunks * kAttnHeadDim;
    if (w == LatentType::F16 && c == LatentType::F32) launch_partial<RowF16, RowF32>(a, nw, n_chunks, o_part, ml, s);
    else if (w == LatentType::F32 && c == LatentType::F32) launch_partial<RowF32, RowF32>(a, nw, n_chunks, o_part, ml, s);
    else throw std::invalid_argument("sparse_mqa: latent types");
    kernels::launch_pdl(mqa_merge_kernel, dim3(kAttnHeads, a.n_tokens), dim3(256), 0, s, o_part, ml, n_chunks, a.sinks,
                        a.pos, a.rope, a.out);
    check_launch("mqa_merge");
}

void sparse_mqa_batch(const MqaBatchArgs& a, int ws_cap, float* workspace, void* stream) {
    if (a.n_rows < 1 || a.n_rows > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch: n_rows");
    if (a.n_segs < 1 || a.n_segs > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch: n_segs");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa_batch: n_sel");
    if (a.win_cap < 1 || a.pos_stride < 1 || ws_cap < 1) throw std::invalid_argument("sparse_mqa_batch: bad stride/cap");
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    for (int r = 0; r < a.n_rows; ++r) {
        const int si = a.row_seg[r];
        if (si >= a.n_segs || a.row_local[r] >= a.pos_stride || a.seg[si].win == nullptr || a.seg[si].dpos == nullptr ||
            (sparse && a.seg[si].comp == nullptr))
            throw std::invalid_argument("sparse_mqa_batch: bad segment");
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int eff_sel = sparse ? a.n_sel : 0;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(eff_sel);
    const int total_tiles = kWinTilesMax + (eff_sel + kTcTile - 1) / kTcTile;
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;

    if (w == LatentType::Fp8 && c == LatentType::Fp4) {
        const int n_splits = choose_tc_splits(a.n_rows, eff_sel, n_chunks, sm_count_dev());
        launch_tc_batch<true>(a, ws_cap, total_tiles, n_chunks, n_splits, workspace, s);
        return;
    }
    if (w == LatentType::F16 && c == LatentType::F16) {
        const int n_splits = choose_tc_splits(a.n_rows, eff_sel, n_chunks, sm_count_dev());
        launch_tc_batch<false>(a, ws_cap, total_tiles, n_chunks, n_splits, workspace, s);
        return;
    }

    for (int r0 = 0; r0 < a.n_rows; r0 += ws_cap) {
        const int tr = std::min(ws_cap, a.n_rows - r0);
        float* o_part = workspace;
        float* ml = workspace + (size_t) tr * kAttnHeads * n_chunks * kAttnHeadDim;
        if (w == LatentType::F16 && c == LatentType::F32) launch_partial_batch<RowF16, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else if (w == LatentType::F32 && c == LatentType::F32) launch_partial_batch<RowF32, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else throw std::invalid_argument("sparse_mqa_batch: latent types");
        kernels::launch_pdl(mqa_merge_kernel, dim3(kAttnHeads, tr), dim3(256), 0, s, o_part, ml, n_chunks, a.sinks,
                            a.qpos + r0, a.rope, a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim);
        check_launch("mqa_merge");
    }
}

void sparse_mqa_batch_dev(const MqaBatchDevArgs& a, int ws_cap, float* workspace, void* stream) {
    if (a.n_rows < 1 || a.n_rows > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch_dev: n_rows");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa_batch_dev: n_sel");
    if (a.win_cap < 1 || a.pos_stride < 1 || ws_cap < 1) throw std::invalid_argument("sparse_mqa_batch_dev: bad stride/cap");
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    if (!a.seg_win || !a.seg_dpos || !a.row_seg || !a.row_local || (sparse && !a.seg_comp))
        throw std::invalid_argument("sparse_mqa_batch_dev: null device table");
    cudaStream_t s = (cudaStream_t) stream;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(sparse ? a.n_sel : 0);
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;

    for (int r0 = 0; r0 < a.n_rows; r0 += ws_cap) {
        const int tr = std::min(ws_cap, a.n_rows - r0);
        float* o_part = workspace;
        float* ml = workspace + (size_t) tr * kAttnHeads * n_chunks * kAttnHeadDim;
        if (w == LatentType::Fp8 && c == LatentType::Fp4) {
            kernels::launch_pdl(mqa_tc_partial_batch_dev_kernel<true>, dim3(n_chunks, kAttnHeads / kTcHeads, tr),
                                dim3(kBlockThreads), 0, s, a, r0, nw, n_chunks, o_part, ml);
            check_launch("mqa_tc_partial_batch_dev");
        } else if (w == LatentType::F16 && c == LatentType::F16) {
            kernels::launch_pdl(mqa_tc_partial_batch_dev_kernel<false>, dim3(n_chunks, kAttnHeads / kTcHeads, tr),
                                dim3(kBlockThreads), 0, s, a, r0, nw, n_chunks, o_part, ml);
            check_launch("mqa_tc_partial_batch_dev");
        } else if (w == LatentType::F16 && c == LatentType::F32) launch_partial_batch_dev<RowF16, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else if (w == LatentType::F32 && c == LatentType::F32) launch_partial_batch_dev<RowF32, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else throw std::invalid_argument("sparse_mqa_batch_dev: latent types");
        kernels::launch_pdl(mqa_merge_kernel, dim3(kAttnHeads, tr), dim3(256), 0, s, o_part, ml, n_chunks, a.sinks,
                            a.qpos + r0, a.rope, a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim);
        check_launch("mqa_merge");
    }
}

}  // namespace basalt::models::deepseek41
