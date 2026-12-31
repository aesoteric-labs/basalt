// DeepSeek-V4.1 prompt-chunk sparse MQA on tensor cores: single-pass fused Flash-MLA with reverse causal Q-tile
// scheduling, cp.async.cg double-buffered raw KV staging, lazy-rescale softmax, and G=8 multi-query sorted sparse KV
// union for long-context prefill.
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

#include <algorithm>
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
constexpr int kBlockHeads = 32;         // 2 blocks of 32 heads = 64 heads total (single-token kernel)
constexpr int kMqGroup = 8;             // consecutive query tokens sharing each sparse KV union tile
constexpr int kMqHeads = 4;             // 4 heads x 8 tokens = 32 query rows per CTA (16 blocks/group)
constexpr int kMqMinTokens = 64;        // minimum tokens to dispatch the G=8 multi-query sparse-union path
constexpr int kThreads = 512;           // 16 warps/block (4 warps/sub-core)
constexpr int kWinChunks16 = kWinRowBytes / 16;    // 33 x 16 B chunks per FP8 window row
constexpr int kCompChunks16 = kCompRowBytes / 16;  // 18 x 16 B chunks per FP4 compressed row
constexpr int kMqUnionMax = kMqGroup * kTopK;      // 4096 max entries per 8-token union

static_assert(kWinRowBytes % 16 == 0 && kCompRowBytes % 16 == 0, "packed KV rows must be 16-byte aligned");
static_assert(kMqGroup * kMqHeads == kBlockHeads, "G=8 x 4 heads matches M=32 MMA tile height");

constexpr size_t align16(size_t n) { return (n + 15u) & ~static_cast<size_t>(15u); }

template <bool kPacked>
constexpr size_t fused_smem_bytes() {
    // qh[32,520] + ks[32,520] + ph[32,40] + sp[2][32][32] + alpha_s[32] + l_s[32] + cur_mask[32] + nxt_mask[32] +
    // nxt_row[32] (+ raw_stage[32, kWinRowBytes] for packed cp.async.cg double-buffering).
    return (size_t) (kBlockHeads * kLd + kMmaCells * kLd + kBlockHeads * kPLd) * 2 +
           (2 * (size_t) kBlockHeads * kMmaCells + 2 * kBlockHeads) * sizeof(float) +
           3 * (size_t) kMmaCells * sizeof(int) + (kPacked ? (size_t) kMmaCells * kWinRowBytes : 0u);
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

__device__ __forceinline__ void cp_async_rows(uint8_t* raw_stage, const uint8_t* base, const int* row_ids,
                                              int row_bytes, int chunks16, int tid) {
    const int total = kMmaCells * chunks16;
    for (int i = tid; i < total; i += kThreads) {
        const int r_idx = i / chunks16;
        const int c_idx = i - r_idx * chunks16;
        const int r = row_ids[r_idx];
        cp_async16_z(raw_stage + (size_t) r_idx * row_bytes + c_idx * 16,
                     base + (size_t) (r >= 0 ? r : 0) * row_bytes + c_idx * 16,
                     r >= 0 ? 16 : 0);
    }
    cp_commit();
}

// Shared QK^T + lazy-rescale online softmax + PV MMA tile over M=32 query rows and 32 KV rows in `ks`.
// When `kMultiQuery` is false, `cur_mask[lane] != 0` gates all 32 rows identically; when true, bit `(row >> 2)` of
// `cur_mask[lane]` gates the 4 heads belonging to query token `row >> 2`.
template <bool kMultiQuery>
__device__ __forceinline__ void run_mma_tile_impl(const uint16_t* qh, const uint16_t* ks, uint16_t* ph, float* sp,
                                                  float* alpha_s, float* l_s, const int* cur_mask, float (&m)[2],
                                                  float (&l)[2], float (&acc)[8][4], int w, int lane, int id, int r8,
                                                  int rg, int kh, int cp, int dq) {
    constexpr int M = kBlockHeads;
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

    // Online softmax with lazy rescale: 2 rows/warp, 1 lane/key.
    const uint32_t lane_mask = (uint32_t) cur_mask[lane];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int h = w * 2 + hh;
        const bool valid_lane = kMultiQuery ? ((lane_mask & (1u << (h >> 2))) != 0u) : (lane_mask != 0u);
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
}

// Single-pass fused Flash-MLA kernel (1 token x 32 heads per CTA):
// - Longest-first reverse causal Q-tile scheduling (gridDim.y - 1 - blockIdx.y).
// - Packed FP8/FP4 path double-buffers raw global KV tiles via cp.async.cg into raw_stage while MMA runs on ks.
// - Lazy-rescale online softmax and fused in-register inverse RoPE on dims 448..511.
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
    int* cur_mask = reinterpret_cast<int*>(l_s + M);
    int* nxt_mask = cur_mask + kMmaCells;
    int* nxt_row = nxt_mask + kMmaCells;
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
        run_mma_tile_impl<false>(qh, ks, ph, sp, alpha_s, l_s, cur_mask, m, l, acc, w, lane, id, r8, rg, kh, cp, dq);
    };

    // Phase 1: Window rows.
    if constexpr (kPacked) {
        if (wn > 0) {
            if (tid < kMmaCells) {
                const bool vc = tid < wn;
                int r = -1;
                if (vc) {
                    r = (int) ((wstart + tid) % wcap);
                    if (r < 0) r += wcap;
                }
                nxt_row[tid] = r;
                nxt_mask[tid] = vc ? 1 : 0;
            }
            __syncthreads();
            cp_async_rows(raw_stage, win_base, nxt_row, kWinRowBytes, kWinChunks16, tid);

            for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
                cp_wait0();
                __syncthreads();
                const int r_cur = nxt_row[c_load];
                if (l16 == 0) cur_mask[c_load] = nxt_mask[c_load];
                uint16_t* dst = ks + c_load * kLd + l16 * 32;
                if (r_cur >= 0) unpack_win_fp8_row(raw_stage + (size_t) c_load * kWinRowBytes, l16, dst);
                else zero_ks_chunk(dst);
                __syncthreads();

                const int nj0 = j0 + kMmaCells;
                if (nj0 < wn) {
                    if (tid < kMmaCells) {
                        const int j = nj0 + tid;
                        const bool vc = j < wn;
                        int r = -1;
                        if (vc) {
                            r = (int) ((wstart + j) % wcap);
                            if (r < 0) r += wcap;
                        }
                        nxt_row[tid] = r;
                        nxt_mask[tid] = vc ? 1 : 0;
                    }
                    __syncthreads();
                    cp_async_rows(raw_stage, win_base, nxt_row, kWinRowBytes, kWinChunks16, tid);
                }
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
            if (l16 == 0) cur_mask[c_load] = vc ? 1 : 0;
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
                    nxt_mask[tid] = r >= 0 ? 1 : 0;
                }
                if (__syncthreads_or(r >= 0)) return j0;
            }
            return n_sel;
        };
        if (n_sel > 0) {
            __syncthreads();
            int j0 = find_next_comp(0);
            if (j0 < n_sel) {
                cp_async_rows(raw_stage, comp_base, nxt_row, kCompRowBytes, kCompChunks16, tid);
                while (j0 < n_sel) {
                    cp_wait0();
                    __syncthreads();
                    const int r_cur = nxt_row[c_load];
                    if (l16 == 0) cur_mask[c_load] = nxt_mask[c_load];
                    uint16_t* dst = ks + c_load * kLd + l16 * 32;
                    if (r_cur >= 0) unpack_comp_fp4_row(raw_stage + (size_t) c_load * kCompRowBytes, l16, dst);
                    else zero_ks_chunk(dst);
                    __syncthreads();

                    const int nj0 = find_next_comp(j0 + kMmaCells);
                    if (nj0 < n_sel) cp_async_rows(raw_stage, comp_base, nxt_row, kCompRowBytes, kCompChunks16, tid);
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
            if (l16 == 0) cur_mask[c_load] = r >= 0 ? 1 : 0;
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

// ---- Multi-query (G=8) sorted sparse KV union prepass + fused kernel ------------------------------------------

struct Mq8UnionPtrs {
    int32_t* group_n;
    int32_t* rows;
    uint8_t* masks;
    int cap_per_group;
};

Mq8UnionPtrs carve_mq8_union(void* ws, int n_tokens, int n_sel) {
    const int n_groups = (n_tokens + kMqGroup - 1) / kMqGroup;
    const int cap = (int) align16((size_t) kMqGroup * (size_t) n_sel);
    uint8_t* p = static_cast<uint8_t*>(ws);
    Mq8UnionPtrs u;
    u.group_n = reinterpret_cast<int32_t*>(p);
    p += align16((size_t) n_groups * sizeof(int32_t));
    u.rows = reinterpret_cast<int32_t*>(p);
    p += align16((size_t) n_groups * (size_t) cap * sizeof(int32_t));
    u.masks = p;
    u.cap_per_group = cap;
    return u;
}

// Merges selected compressed KV row IDs across G=8 consecutive query tokens into ascending (unique_kv_row, qmask).
// Handles arbitrary order and duplicate IDs within a single token without altering any token's exact multiset.
__global__ void __launch_bounds__(kThreads)
mq8_union_kernel(const int32_t* __restrict__ sel, const int32_t* __restrict__ comp_limit, int n_tokens, int n_sel,
                 int cap_per_group, int32_t* __restrict__ group_n, int32_t* __restrict__ out_rows,
                 uint8_t* __restrict__ out_masks) {
    __shared__ uint32_t keys[kMqUnionMax];
    __shared__ int wsum[16];
    __shared__ int s_valid_n;
    __shared__ int s_has_dup;

    const int grp = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int t0 = grp * kMqGroup;
    const int nt = min(kMqGroup, n_tokens - t0);
    const int raw_n = nt * n_sel;

    int N = 1;
    while (N < raw_n) N <<= 1;

    for (int i = tid; i < N; i += kThreads) {
        uint32_t key = 0xffffffffu;
        if (i < raw_n) {
            const int tok = i / n_sel;
            const int sidx = i - tok * n_sel;
            const int id = sel[(size_t) (t0 + tok) * n_sel + sidx];
            if (id >= 0 && id < comp_limit[t0 + tok] && id < (1 << 29)) key = ((uint32_t) id << 3) | (uint32_t) tok;
        }
        keys[i] = key;
    }
    if (tid == 0) {
        s_valid_n = 0;
        s_has_dup = 0;
    }
    __syncthreads();

    // Bitonic sort ascending on (row_id << 3) | tok; invalid sentinels (0xffffffffu) sort to the tail.
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += kThreads) {
                const int ix = i ^ j;
                if (ix > i) {
                    const bool up = (i & k) == 0;
                    const uint32_t a = keys[i], b = keys[ix];
                    if ((a > b) == up) {
                        keys[i] = b;
                        keys[ix] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < N; i += kThreads) {
        if (keys[i] != 0xffffffffu && (i + 1 == N || keys[i + 1] == 0xffffffffu)) s_valid_n = i + 1;
    }
    __syncthreads();

    const int valid_n = s_valid_n;
    for (int i = tid; i < valid_n; i += kThreads) {
        if (i > 0 && keys[i] == keys[i - 1]) s_has_dup = 1;
    }
    __syncthreads();

    int32_t* dst_r = out_rows + (size_t) grp * cap_per_group;
    uint8_t* dst_m = out_masks + (size_t) grp * cap_per_group;
    if (valid_n == 0) {
        if (tid == 0) group_n[grp] = 0;
        return;
    }

    if (s_has_dup) {
        for (int i = tid; i < valid_n; i += kThreads) {
            dst_r[i] = (int32_t) (keys[i] >> 3);
            dst_m[i] = (uint8_t) (1u << (keys[i] & 7u));
        }
        if (tid == 0) group_n[grp] = valid_n;
        return;
    }

    int total_out = 0;
    for (int base = 0; base < valid_n; base += kThreads) {
        const int i = base + tid;
        const bool is_head = (i < valid_n) && (i == 0 || (keys[i] >> 3) != (keys[i - 1] >> 3));
        uint32_t row_id = 0u, mask = 0u;
        if (is_head) {
            row_id = keys[i] >> 3;
            for (int d = 0; d < kMqGroup && i + d < valid_n && (keys[i + d] >> 3) == row_id; ++d) {
                mask |= (1u << (keys[i + d] & 7u));
            }
        }
        const uint32_t ballot = __ballot_sync(0xffffffffu, is_head);
        const int rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) wsum[warp] = __popc(ballot);
        __syncthreads();
        int pref = 0, chunk_tot = 0;
#pragma unroll
        for (int wi = 0; wi < 16; ++wi) {
            if (wi < warp) pref += wsum[wi];
            chunk_tot += wsum[wi];
        }
        if (is_head) {
            const int pos = total_out + pref + rank;
            dst_r[pos] = (int32_t) row_id;
            dst_m[pos] = (uint8_t) mask;
        }
        total_out += chunk_tot;
        __syncthreads();
    }
    if (tid == 0) group_n[grp] = total_out;
}

// Multi-query (G=8 tokens x 4 heads = 32 query rows per CTA) fused Flash-MLA kernel:
// Dequantizes each shared window / sparse-union KV row ONCE across up to 8 tokens, using the exact same M=32 MMA
// geometry, cp.async.cg raw KV double-buffering, lazy-rescale softmax, and fused inverse RoPE.
template <bool kPacked>
__global__ void __launch_bounds__(kThreads, 1)
mqa_tc_fused_mq8_kernel(MqaArgs a, const int32_t* __restrict__ u_group_n, const int32_t* __restrict__ u_rows_base,
                        const uint8_t* __restrict__ u_masks_base, int u_cap) {
    extern __shared__ __align__(128) unsigned char smraw[];
    constexpr int M = kBlockHeads;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);
    float* alpha_s = sp + 2 * M * kMmaCells;
    float* l_s = alpha_s + M;
    int* cur_mask = reinterpret_cast<int*>(l_s + M);
    int* nxt_mask = cur_mask + kMmaCells;
    int* nxt_row = nxt_mask + kMmaCells;
    uint8_t* raw_stage = reinterpret_cast<uint8_t*>(nxt_row + kMmaCells);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * kMqHeads;
    const int grp = (int) (gridDim.y - 1u - blockIdx.y);
    const int t0 = grp * kMqGroup;
    const int nt = min(kMqGroup, a.n_tokens - t0);
    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1, kh = (w >> 1) & 1, cp = w >> 2, dq = w >> 1;
    const int c_load = tid >> 4, l16 = tid & 15;

    const float sc_q = a.scale;
#pragma unroll
    for (int i = tid; i < M * (kAttnHeadDim / 4); i += kThreads) {
        const int r = i >> 7, e4 = i & 127;
        const int tok = r >> 2, hl = r & 3;
        uint2 out2 = make_uint2(0u, 0u);
        if (tok < nt) {
            const float4* qg4 = reinterpret_cast<const float4*>(
                a.q + ((size_t) (t0 + tok) * kAttnHeads + h0 + hl) * kAttnHeadDim);
            const float4 v = qg4[e4];
            const __half2 h01 = __floats2half2_rn(v.x * sc_q, v.y * sc_q);
            const __half2 h23 = __floats2half2_rn(v.z * sc_q, v.w * sc_q);
            out2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
        *reinterpret_cast<uint2*>(qh + r * kLd + e4 * 4) = out2;
    }

    const int r_sm0 = w * 2, r_sm1 = r_sm0 + 1;
    float m[2] = {
        (r_sm0 >> 2) < nt ? a.sinks[h0 + (r_sm0 & 3)] : 0.f,
        (r_sm1 >> 2) < nt ? a.sinks[h0 + (r_sm1 & 3)] : 0.f,
    };
    float l[2] = {1.f, 1.f};
    if (tid < M) l_s[tid] = 1.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int wcap = a.win_cap;
    const uint8_t* win_base = static_cast<const uint8_t*>(a.win);
    const uint8_t* comp_base = static_cast<const uint8_t*>(a.comp);

    __shared__ int64_t ws_g[kMqGroup];
    __shared__ int wn_g[kMqGroup];
    if (tid < kMqGroup) {
        ws_g[tid] = tid < nt ? a.win_start[t0 + tid] : 0;
        wn_g[tid] = tid < nt ? a.win_n[t0 + tid] : 0;
    }
    __syncthreads();
    int64_t u_lo = INT64_MAX, u_hi = INT64_MIN;
#pragma unroll
    for (int k = 0; k < kMqGroup; ++k) {
        if (wn_g[k] > 0) {
            u_lo = min(u_lo, ws_g[k]);
            u_hi = max(u_hi, ws_g[k] + wn_g[k]);
        }
    }

    auto run_mma = [&]() {
        run_mma_tile_impl<true>(qh, ks, ph, sp, alpha_s, l_s, cur_mask, m, l, acc, w, lane, id, r8, rg, kh, cp, dq);
    };

    // Phase 1: Window rows — coalesce into one contiguous union span whenever all nt tokens overlap within
    // kAttnWindow + kMqGroup (100% of real prefill chunks); otherwise step per token for arbitrary synthetic offsets.
    if (u_hi > u_lo) {
        const bool coalesced_win = (u_hi - u_lo) <= (int64_t) (kAttnWindow + kMqGroup);
        auto fill_win_union_meta = [&](int j0, int n_span) {
            if (tid < kMmaCells) {
                const int j = j0 + tid;
                int r = -1;
                int mask = 0;
                if (j < n_span) {
                    const int64_t p = u_lo + j;
#pragma unroll
                    for (int k = 0; k < kMqGroup; ++k) {
                        if (wn_g[k] > 0 && p >= ws_g[k] && p < ws_g[k] + wn_g[k]) mask |= (1 << k);
                    }
                    if (mask != 0) {
                        r = (int) (p % wcap);
                        if (r < 0) r += wcap;
                    }
                }
                nxt_row[tid] = r;
                nxt_mask[tid] = mask;
            }
        };

        if (coalesced_win) {
            const int n_span = (int) (u_hi - u_lo);
            if constexpr (kPacked) {
                fill_win_union_meta(0, n_span);
                __syncthreads();
                cp_async_rows(raw_stage, win_base, nxt_row, kWinRowBytes, kWinChunks16, tid);
                for (int j0 = 0; j0 < n_span; j0 += kMmaCells) {
                    cp_wait0();
                    __syncthreads();
                    const int r_cur = nxt_row[c_load];
                    if (l16 == 0) cur_mask[c_load] = nxt_mask[c_load];
                    uint16_t* dst = ks + c_load * kLd + l16 * 32;
                    if (r_cur >= 0) unpack_win_fp8_row(raw_stage + (size_t) c_load * kWinRowBytes, l16, dst);
                    else zero_ks_chunk(dst);
                    __syncthreads();
                    if (j0 + kMmaCells < n_span) {
                        fill_win_union_meta(j0 + kMmaCells, n_span);
                        __syncthreads();
                        cp_async_rows(raw_stage, win_base, nxt_row, kWinRowBytes, kWinChunks16, tid);
                    }
                    run_mma();
                }
            } else {
                for (int j0 = 0; j0 < n_span; j0 += kMmaCells) {
                    __syncthreads();
                    fill_win_union_meta(j0, n_span);
                    __syncthreads();
                    const int r = nxt_row[c_load];
                    if (l16 == 0) cur_mask[c_load] = nxt_mask[c_load];
                    uint16_t* dst = ks + c_load * kLd + l16 * 32;
                    if (r >= 0) {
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
        } else {
            for (int k = 0; k < nt; ++k) {
                const int wnk = wn_g[k];
                const int64_t wsk = ws_g[k];
                const int bit = 1 << k;
                for (int j0 = 0; j0 < wnk; j0 += kMmaCells) {
                    __syncthreads();
                    const int j = j0 + c_load;
                    const bool vc = j < wnk;
                    int r = -1;
                    if (vc) {
                        r = (int) ((wsk + j) % wcap);
                        if (r < 0) r += wcap;
                    }
                    if (l16 == 0) cur_mask[c_load] = vc ? bit : 0;
                    uint16_t* dst = ks + c_load * kLd + l16 * 32;
                    if constexpr (kPacked) {
                        if (vc) unpack_win_fp8_row(win_base + (size_t) r * kWinRowBytes, l16, dst);
                        else zero_ks_chunk(dst);
                    } else {
                        if (vc) {
                            const uint4* src = reinterpret_cast<const uint4*>(win_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                            *reinterpret_cast<uint4*>(dst) = src[0];
                            *reinterpret_cast<uint4*>(dst + 8) = src[1];
                            *reinterpret_cast<uint4*>(dst + 16) = src[2];
                            *reinterpret_cast<uint4*>(dst + 24) = src[3];
                        } else {
                            zero_ks_chunk(dst);
                        }
                    }
                    __syncthreads();
                    run_mma();
                }
            }
        }
    }

    // Phase 2: Sorted sparse KV union rows (dequantized once across up to 8 tokens).
    const int n_u = u_group_n[grp];
    const int32_t* u_rows = u_rows_base + (size_t) grp * u_cap;
    const uint8_t* u_masks = u_masks_base + (size_t) grp * u_cap;
    if (n_u > 0) {
        auto fill_union_meta = [&](int j0) {
            if (tid < kMmaCells) {
                const int j = j0 + tid;
                const bool vc = j < n_u;
                nxt_row[tid] = vc ? u_rows[j] : -1;
                nxt_mask[tid] = vc ? (int) u_masks[j] : 0;
            }
        };
        if constexpr (kPacked) {
            __syncthreads();
            fill_union_meta(0);
            __syncthreads();
            cp_async_rows(raw_stage, comp_base, nxt_row, kCompRowBytes, kCompChunks16, tid);
            for (int j0 = 0; j0 < n_u; j0 += kMmaCells) {
                cp_wait0();
                __syncthreads();
                const int r_cur = nxt_row[c_load];
                if (l16 == 0) cur_mask[c_load] = nxt_mask[c_load];
                uint16_t* dst = ks + c_load * kLd + l16 * 32;
                if (r_cur >= 0) unpack_comp_fp4_row(raw_stage + (size_t) c_load * kCompRowBytes, l16, dst);
                else zero_ks_chunk(dst);
                __syncthreads();
                if (j0 + kMmaCells < n_u) {
                    fill_union_meta(j0 + kMmaCells);
                    __syncthreads();
                    cp_async_rows(raw_stage, comp_base, nxt_row, kCompRowBytes, kCompChunks16, tid);
                }
                run_mma();
            }
        } else {
            for (int j0 = 0; j0 < n_u; j0 += kMmaCells) {
                __syncthreads();
                const int j = j0 + c_load;
                const bool vc = j < n_u;
                const int r = vc ? u_rows[j] : -1;
                if (l16 == 0) cur_mask[c_load] = vc ? (int) u_masks[j] : 0;
                uint16_t* dst = ks + c_load * kLd + l16 * 32;
                if (vc) {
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
    }

    __syncthreads();
    const int row0 = rg * 16 + (lane >> 2), row1 = row0 + 8;
    const int tok0 = row0 >> 2, hl0 = row0 & 3;
    const int tok1 = row1 >> 2, hl1 = row1 & 3;
    const float i0 = 1.f / l_s[row0], i1 = 1.f / l_s[row1];
    const int qpos0 = tok0 < nt ? a.pos[t0 + tok0] : 0;
    const int qpos1 = tok1 < nt ? a.pos[t0 + tok1] : 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = dq * 64 + j * 8 + (lane & 3) * 2;
        float x0 = acc[j][0] * i0, x1 = acc[j][1] * i0;
        float y0 = acc[j][2] * i1, y1 = acc[j][3] * i1;
        if (dq == 7) {
            const float step = a.rope.step[(dd - kAttnNopeDim) >> 1];
            if (tok0 < nt) rotate_pair(x0, x1, qpos0, step, a.rope.mscale, true);
            if (tok1 < nt) rotate_pair(y0, y1, qpos1, step, a.rope.mscale, true);
        }
        if (tok0 < nt) {
            *reinterpret_cast<float2*>(a.out + ((size_t) (t0 + tok0) * kAttnHeads + h0 + hl0) * kAttnHeadDim + dd) =
                make_float2(x0, x1);
        }
        if (tok1 < nt) {
            *reinterpret_cast<float2*>(a.out + ((size_t) (t0 + tok1) * kAttnHeads + h0 + hl1) * kAttnHeadDim + dd) =
                make_float2(y0, y1);
        }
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

template <bool kPacked>
void launch_fused_mq8(const MqaArgs& a, void* workspace, cudaStream_t s) {
    static std::atomic<bool> attr[64];
    constexpr size_t kSmem = fused_smem_bytes<kPacked>();
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !attr[dev].load(std::memory_order_acquire)) {
        const cudaError_t ae = cudaFuncSetAttribute(mqa_tc_fused_mq8_kernel<kPacked>,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
        if (ae == cudaSuccess && dev >= 0 && dev < 64) attr[dev].store(true, std::memory_order_release);
    }
    const int n_groups = (a.n_tokens + kMqGroup - 1) / kMqGroup;
    const Mq8UnionPtrs u = carve_mq8_union(workspace, a.n_tokens, a.n_sel);
    mq8_union_kernel<<<n_groups, kThreads, 0, s>>>(a.sel, a.comp_limit, a.n_tokens, a.n_sel, u.cap_per_group,
                                                   u.group_n, u.rows, u.masks);
    check("mq8_union");
    mqa_tc_fused_mq8_kernel<kPacked><<<dim3(kAttnHeads / kMqHeads, n_groups), kThreads, kSmem, s>>>(
        a, u.group_n, u.rows, u.masks, u.cap_per_group);
    check("mqa_tc_fused_mq8");
}

}  // namespace

size_t sparse_mqa_tc_union_bytes(int n_tokens, int n_sel) {
    if (n_tokens <= 0 || n_sel <= 0) return 0;
    const int n_groups = (n_tokens + kMqGroup - 1) / kMqGroup;
    const size_t cap = align16((size_t) kMqGroup * (size_t) std::min(n_sel, kTopK));
    return align16((size_t) n_groups * sizeof(int32_t)) +
           align16((size_t) n_groups * cap * sizeof(int32_t)) +
           align16((size_t) n_groups * cap * sizeof(uint8_t));
}

void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream) {
    const bool packed = a.win_type == LatentType::Fp8;
    if (a.n_tokens < 1 || a.n_sel > 512 || a.n_sel < 0 || (a.win_type != LatentType::Fp8 && a.win_type != LatentType::F16) ||
        (a.sel && a.n_sel > 0 && a.comp_type != (packed ? LatentType::Fp4 : LatentType::F16)))
        throw std::invalid_argument("sparse_mqa_tc: arguments");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    if (sparse && workspace != nullptr && a.n_tokens >= kMqMinTokens) {
        if (packed) launch_fused_mq8<true>(a, workspace, s);
        else launch_fused_mq8<false>(a, workspace, s);
        return;
    }
    if (packed) launch_fused<true>(a, sparse, s);
    else launch_fused<false>(a, sparse, s);
}

}  // namespace basalt::models::deepseek41
