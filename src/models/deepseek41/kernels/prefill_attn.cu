// DeepSeek-V4.1 prompt-chunk sparse MQA on tensor cores: single-pass fused Flash-MLA with reverse causal Q-tile
// scheduling, cp.async.cg double-buffered raw KV staging, lazy-rescale softmax, and zero-stack inline inverse RoPE.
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
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

using mqa_tc::e4m3x2_to_h2;
using mqa_tc::fp4x8_to_h8;
using mqa_tc::ldsm4;
using mqa_tc::ldsm4t;
using mqa_tc::mma16816_hacc;

constexpr int kMmaCells = 32;
constexpr int kLd = kAttnHeadDim + 8;   // 520 halves (zero bank conflicts for ldmatrix)
constexpr int kPLd = kMmaCells + 8;     // 40 halves
constexpr int kBlockHeads = 32;         // 2 blocks of 32 heads = 64 heads total
constexpr int kThreads = 512;           // 16 warps/block (4 warps/sub-core)
constexpr int kWinChunks16 = kWinRowBytes / 16;    // 33 x 16 B chunks per FP8 window row
constexpr int kCompChunks16 = kCompRowBytes / 16;  // 18 x 16 B chunks per FP4 compressed row

static_assert(kWinRowBytes % 16 == 0 && kCompRowBytes % 16 == 0, "packed KV rows must be 16-byte aligned");

template <bool kPacked>
constexpr size_t fused_smem_bytes() {
    // qh[32,520] + ks[32,520] + ph[32,40] + sp[2][32][32] + alpha_s[32] + l_s[32] + cur_ok[32] + nxt_row[32]
    // (+ raw_stage[32, kWinRowBytes] for packed cp.async.cg double-buffering).
    return (size_t) (kBlockHeads * kLd + kMmaCells * kLd + kBlockHeads * kPLd) * 2 +
           (2 * (size_t) kBlockHeads * kMmaCells + 2 * kBlockHeads) * sizeof(float) +
           2 * (size_t) kMmaCells * sizeof(int) + (kPacked ? (size_t) kMmaCells * kWinRowBytes : 0u);
}
static_assert(fused_smem_bytes<true>() <= 101376, "packed prefill_attn smem must fit within 99 KiB dynamic SMEM");
static_assert(fused_smem_bytes<false>() <= 101376, "fp16 prefill_attn smem must fit within 99 KiB dynamic SMEM");

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes) : "memory");
#else
    if (bytes == 16) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, int qpos, float step, float mscale, bool inverse) {
    // Double-precision quadrant reduction onto [-pi/4, pi/4] + degree-7/8 minimax polynomials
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
    const float cs_c = sc * mscale;
    const float cs_s = ss * (inverse ? -mscale : mscale);
    const float a = x0 * cs_c - x1 * cs_s;
    const float b = x0 * cs_s + x1 * cs_c;
    x0 = a;
    x1 = b;
}

__device__ __forceinline__ void zero_ks_chunk(uint16_t* dst) {
    const uint4 z = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(dst) = z;
    *reinterpret_cast<uint4*>(dst + 8) = z;
    *reinterpret_cast<uint4*>(dst + 16) = z;
    *reinterpret_cast<uint4*>(dst + 24) = z;
}

__device__ __forceinline__ void unpack_win_fp8_row(const uint8_t* row, int l16, uint16_t* dst) {
    const uint4 u0 = reinterpret_cast<const uint4*>(row)[l16 * 2];
    const uint4 u1 = reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
    const __half2 hs = __float2half2_rn(rows::ue8m0_value(row[kLatent + l16]));
    *reinterpret_cast<uint4*>(dst) = make_uint4(
        e4m3x2_to_h2(u0.x & 0xffffu, hs), e4m3x2_to_h2(u0.x >> 16, hs),
        e4m3x2_to_h2(u0.y & 0xffffu, hs), e4m3x2_to_h2(u0.y >> 16, hs));
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
        e4m3x2_to_h2(u0.z & 0xffffu, hs), e4m3x2_to_h2(u0.z >> 16, hs),
        e4m3x2_to_h2(u0.w & 0xffffu, hs), e4m3x2_to_h2(u0.w >> 16, hs));
    *reinterpret_cast<uint4*>(dst + 16) = make_uint4(
        e4m3x2_to_h2(u1.x & 0xffffu, hs), e4m3x2_to_h2(u1.x >> 16, hs),
        e4m3x2_to_h2(u1.y & 0xffffu, hs), e4m3x2_to_h2(u1.y >> 16, hs));
    *reinterpret_cast<uint4*>(dst + 24) = make_uint4(
        e4m3x2_to_h2(u1.z & 0xffffu, hs), e4m3x2_to_h2(u1.z >> 16, hs),
        e4m3x2_to_h2(u1.w & 0xffffu, hs), e4m3x2_to_h2(u1.w >> 16, hs));
}

__device__ __forceinline__ void unpack_comp_fp4_row(const uint8_t* row, int l16, uint16_t* dst) {
    const uint4 q = reinterpret_cast<const uint4*>(row)[l16];
    const uint16_t sc16 = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
    const __half2 hs0 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 & 0xffu), __NV_E4M3)));
    const __half2 hs1 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 >> 8), __NV_E4M3)));
    *reinterpret_cast<uint4*>(dst) = fp4x8_to_h8(q.x, hs0);
    *reinterpret_cast<uint4*>(dst + 8) = fp4x8_to_h8(q.y, hs0);
    *reinterpret_cast<uint4*>(dst + 16) = fp4x8_to_h8(q.z, hs1);
    *reinterpret_cast<uint4*>(dst + 24) = fp4x8_to_h8(q.w, hs1);
}

// Issues cp.async.cg for 32 consecutive window rows [j0, j0 + 32) directly without an extra nxt_row barrier.
__device__ __forceinline__ void cp_async_win_rows(uint8_t* raw_stage, const uint8_t* win_base, int64_t wstart,
                                                  int wcap, int wn, int j0, int tid) {
    constexpr int kTotal = kMmaCells * kWinChunks16;
    for (int i = tid; i < kTotal; i += kThreads) {
        const int r_idx = i / kWinChunks16;
        const int c_idx = i - r_idx * kWinChunks16;
        const int j = j0 + r_idx;
        const bool vc = j < wn;
        int r = 0;
        if (vc) {
            r = (int) ((wstart + j) % wcap);
            if (r < 0) r += wcap;
        }
        cp_async16_z(raw_stage + (size_t) r_idx * kWinRowBytes + c_idx * 16,
                     win_base + (size_t) r * kWinRowBytes + c_idx * 16,
                     vc ? 16 : 0);
    }
    cp_commit();
}

__device__ __forceinline__ void cp_async_comp_rows(uint8_t* raw_stage, const uint8_t* comp_base, const int* row_ids,
                                                   int tid) {
    constexpr int kTotal = kMmaCells * kCompChunks16;
    for (int i = tid; i < kTotal; i += kThreads) {
        const int r_idx = i / kCompChunks16;
        const int c_idx = i - r_idx * kCompChunks16;
        const int r = row_ids[r_idx];
        cp_async16_z(raw_stage + (size_t) r_idx * kCompRowBytes + c_idx * 16,
                     comp_base + (size_t) (r >= 0 ? r : 0) * kCompRowBytes + c_idx * 16,
                     r >= 0 ? 16 : 0);
    }
    cp_commit();
}

// Single-pass fused Flash-MLA kernel (1 token x 32 heads per CTA):
// - Longest-first reverse causal Q-tile scheduling (gridDim.y - 1 - blockIdx.y).
// - Packed FP8/FP4 path double-buffers raw global KV tiles via cp.async.cg into raw_stage while MMA runs on ks.
// - Lazy-rescale online softmax and fused zero-stack inline inverse RoPE on dims 448..511.
template <bool kPacked>
__global__ void __launch_bounds__(kThreads, 1) mqa_tc_fused_kernel(MqaArgs a, bool sparse) {
    extern __shared__ __align__(128) unsigned char smraw[];
    constexpr int M = kBlockHeads;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);
    float* alpha_s = sp + 2 * M * kMmaCells;
    float* l_s = alpha_s + M;
    int* cur_ok = reinterpret_cast<int*>(l_s + M);
    int* nxt_row = cur_ok + kMmaCells;
    uint8_t* raw_stage = reinterpret_cast<uint8_t*>(nxt_row + kMmaCells);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * M;
    const int t = (int) (gridDim.y - 1u - blockIdx.y);
    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1, kh = (w >> 1) & 1, cp = w >> 2, dq = w >> 1;
    const int c_load = tid >> 4, l16 = tid & 15;

    const float4* qg4 = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + h0) * kAttnHeadDim);
    const float sc_q = a.scale;
#pragma unroll
    for (int i = tid; i < M * (kAttnHeadDim / 4); i += kThreads) {
        const float4 v = qg4[i];
        const __half2 h01 = __floats2half2_rn(v.x * sc_q, v.y * sc_q);
        const __half2 h23 = __floats2half2_rn(v.z * sc_q, v.w * sc_q);
        const int h = i >> 7, e4 = i & 127;
        *reinterpret_cast<uint2*>(qh + h * kLd + e4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }

    float m[2] = {a.sinks[h0 + w * 2], a.sinks[h0 + w * 2 + 1]};
    float l[2] = {1.f, 1.f};
    if (tid < M) l_s[tid] = 1.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int wn = a.win_n[t];
    const int64_t wstart = a.win_start[t];
    const int wcap = a.win_cap;
    const int n_sel = sparse ? a.n_sel : 0;
    const int comp_lim = sparse ? a.comp_limit[t] : 0;
    const int32_t* sel_row = sparse ? (a.sel + (size_t) t * n_sel) : nullptr;
    const uint8_t* win_base = static_cast<const uint8_t*>(a.win);
    const uint8_t* comp_base = static_cast<const uint8_t*>(a.comp);

    auto run_mma = [&]() {
        // S = Q K^T (2x-rate FP16 MMA per 32-dim pair, flushed to FP32 every kk for <3e-4 accuracy).
        {
            float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kb = (kh * 16 + kk * 2) * 16;
                uint32_t b[4], ah0[4], ah1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
                ldsm4(ah0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                uint32_t ch[2] = {0u, 0u};
                mma16816_hacc(ch, ah0, b[0], b[1]);
                mma16816_hacc(ch, ah1, b[2], b[3]);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ch[0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ch[1]));
                cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
            }
            const int row = rg * 16 + (lane >> 2);
            const int col = cp * 8 + (lane & 3) * 2;
            sp[(kh * M + row) * 32 + col] = cf[0];
            sp[(kh * M + row) * 32 + col + 1] = cf[1];
            sp[(kh * M + row + 8) * 32 + col] = cf[2];
            sp[(kh * M + row + 8) * 32 + col + 1] = cf[3];
        }
        __syncthreads();

        // Online softmax with lazy rescale: 2 heads/warp, 1 lane/key.
        const bool valid_lane = cur_ok[lane] != 0;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh;
            const float sc = valid_lane ? (sp[h * 32 + lane] + sp[(M + h) * 32 + lane]) : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const bool rescale = mx > m[hh];
            const float nm = rescale ? mx : m[hh];
            const float alpha = rescale ? __expf(m[hh] - nm) : 1.f;
            const float p = valid_lane ? __expf(sc - nm) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = rescale ? (l[hh] * alpha + sum) : (l[hh] + sum);
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();

        // O = O * alpha + P V (skipping accumulator rescale whenever all warp rows have alpha == 1.0f).
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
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
            uint32_t d[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) d[j][0] = d[j][1] = 0u;
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                    mma16816_hacc(d[2 * jj], ah, b[0], b[1]);
                    mma16816_hacc(d[2 * jj + 1], ah, b[2], b[3]);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][1]));
                acc[j][0] += f0.x; acc[j][1] += f0.y;
                acc[j][2] += f1.x; acc[j][3] += f1.y;
            }
        }
    };

    // Phase 1: Window rows.
    if constexpr (kPacked) {
        if (wn > 0) {
            cp_async_win_rows(raw_stage, win_base, wstart, wcap, wn, 0, tid);
            for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
                cp_wait0();
                __syncthreads();
                const bool vc = (j0 + c_load) < wn;
                if (l16 == 0) cur_ok[c_load] = vc ? 1 : 0;
                uint16_t* dst = ks + c_load * kLd + l16 * 32;
                if (vc) unpack_win_fp8_row(raw_stage + (size_t) c_load * kWinRowBytes, l16, dst);
                else zero_ks_chunk(dst);
                __syncthreads();
                if (j0 + kMmaCells < wn) cp_async_win_rows(raw_stage, win_base, wstart, wcap, wn, j0 + kMmaCells, tid);
                run_mma();
            }
        }
    } else {
        for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
            __syncthreads();
            const int j = j0 + c_load;
            const bool vc = j < wn;
            int r = -1;
            if (vc) {
                r = (int) ((wstart + j) % wcap);
                if (r < 0) r += wcap;
            }
            if (l16 == 0) cur_ok[c_load] = vc ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if (vc) {
                const uint4* src = reinterpret_cast<const uint4*>(win_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst) = src[0];
                *reinterpret_cast<uint4*>(dst + 8) = src[1];
                *reinterpret_cast<uint4*>(dst + 16) = src[2];
                *reinterpret_cast<uint4*>(dst + 24) = src[3];
            } else {
                zero_ks_chunk(dst);
            }
            __syncthreads();
            run_mma();
        }
    }

    // Phase 2: Selected compressed rows.
    if constexpr (kPacked) {
        auto find_next_comp = [&](int start_j0) -> int {
            for (int j0 = start_j0; j0 < n_sel; j0 += kMmaCells) {
                int r = -1;
                if (tid < kMmaCells) {
                    const int j = j0 + tid;
                    if (j < n_sel) {
                        const int id_c = sel_row[j];
                        if (id_c >= 0 && id_c < comp_lim) r = id_c;
                    }
                    nxt_row[tid] = r;
                }
                if (__syncthreads_or(r >= 0)) return j0;
            }
            return n_sel;
        };
        if (n_sel > 0) {
            __syncthreads();
            int j0 = find_next_comp(0);
            if (j0 < n_sel) {
                cp_async_comp_rows(raw_stage, comp_base, nxt_row, tid);
                while (j0 < n_sel) {
                    cp_wait0();
                    __syncthreads();
                    const int r_cur = nxt_row[c_load];
                    if (l16 == 0) cur_ok[c_load] = r_cur >= 0 ? 1 : 0;
                    uint16_t* dst = ks + c_load * kLd + l16 * 32;
                    if (r_cur >= 0) unpack_comp_fp4_row(raw_stage + (size_t) c_load * kCompRowBytes, l16, dst);
                    else zero_ks_chunk(dst);
                    __syncthreads();
                    const int nj0 = find_next_comp(j0 + kMmaCells);
                    if (nj0 < n_sel) cp_async_comp_rows(raw_stage, comp_base, nxt_row, tid);
                    run_mma();
                    j0 = nj0;
                }
            }
        }
    } else {
        for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
            const int j = j0 + c_load;
            int r = -1;
            if (j < n_sel) {
                const int id_c = sel_row[j];
                if (id_c >= 0 && id_c < comp_lim) r = id_c;
            }
            if (!__syncthreads_or(r >= 0)) continue;
            if (l16 == 0) cur_ok[c_load] = r >= 0 ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if (r >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(comp_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst) = src[0];
                *reinterpret_cast<uint4*>(dst + 8) = src[1];
                *reinterpret_cast<uint4*>(dst + 16) = src[2];
                *reinterpret_cast<uint4*>(dst + 24) = src[3];
            } else {
                zero_ks_chunk(dst);
            }
            __syncthreads();
            run_mma();
        }
    }

    __syncthreads();
    const int row = rg * 16 + (lane >> 2);
    const float i0 = 1.f / l_s[row], i1 = 1.f / l_s[row + 8];
    const int qpos = a.pos[t];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = dq * 64 + j * 8 + (lane & 3) * 2;
        float x0 = acc[j][0] * i0, x1 = acc[j][1] * i0;
        float y0 = acc[j][2] * i1, y1 = acc[j][3] * i1;
        if (dq == 7) {
            const float step = a.rope.step[(dd - kAttnNopeDim) >> 1];
            rotate_pair(x0, x1, qpos, step, a.rope.mscale, true);
            rotate_pair(y0, y1, qpos, step, a.rope.mscale, true);
        }
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row) * kAttnHeadDim + dd) = make_float2(x0, x1);
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row + 8) * kAttnHeadDim + dd) = make_float2(y0, y1);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <bool kPacked>
void launch_fused(const MqaArgs& a, bool sparse, cudaStream_t s) {
    static std::atomic<bool> attr[64];
    constexpr size_t kSmem = fused_smem_bytes<kPacked>();
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !attr[dev].load(std::memory_order_acquire)) {
        const cudaError_t ae =
            cudaFuncSetAttribute(mqa_tc_fused_kernel<kPacked>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
        if (ae == cudaSuccess && dev >= 0 && dev < 64) attr[dev].store(true, std::memory_order_release);
    }
    mqa_tc_fused_kernel<kPacked><<<dim3(kAttnHeads / kBlockHeads, a.n_tokens), kThreads, kSmem, s>>>(a, sparse);
    check("mqa_tc_fused");
}

}  // namespace

void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream) {
    (void) workspace;
    const bool packed = a.win_type == LatentType::Fp8;
    if (a.n_tokens < 1 || a.n_sel > 512 || a.n_sel < 0 || (a.win_type != LatentType::Fp8 && a.win_type != LatentType::F16) ||
        (a.sel && a.n_sel > 0 && a.comp_type != (packed ? LatentType::Fp4 : LatentType::F16)))
        throw std::invalid_argument("sparse_mqa_tc: arguments");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    if (packed) launch_fused<true>(a, sparse, s);
    else launch_fused<false>(a, sparse, s);
}

}  // namespace basalt::models::deepseek41
