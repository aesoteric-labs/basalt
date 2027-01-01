// src/models/deepseek41/kernels/attn_index_shortlist.cuh - exact stride-8 coarse-filtered two-stage shortlist
// kernels for long-context prefill indexing (n_comp >= 32768, CacheFormat::Fp8):
//   Stage 1: stride-8 MXFP4/BF16 TC coarse scoring + exact K-th largest order_key threshold tau_ord[t].
//   Stage 2: full MXFP4/BF16 TC scoring with fused Level-1 block_max + compact shortlist emission (ord >= tau_ord[t]).
//   Stage 3: compact radix top-K (breaking ties by original row index) + zero-sync exact overflow fallback.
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

#include "attn_index_batch.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

static_assert(kIdxShortlistStride == 8, "shortlist coarse stride is 8 (matches Level-1 block_size == 8)");
static_assert(kIdxShortlistCap >= kTopK, "shortlist capacity must exceed kTopK");

// Stage 1a: stride-8 coarse tensor-core scorer (scores j = 0, 8, 16, ... into coarse_scores[t][0..n_coarse)).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 4 : kTok == 4 ? 3 : kTok <= 6 ? 2 : 1)
#else
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 6 : kTok == 4 ? 4 : kTok <= 6 ? 3 : 2)
#endif
idx_score_tc_coarse_kernel(const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                           const uint8_t* ik, int n_comp, int ratio, float w_scale,
                           float* __restrict__ coarse_scores) {
    constexpr int kThreads = kTok * 64;
    extern __shared__ __align__(128) unsigned char tc_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(tc_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);
    uint16_t* Bs_bf16 = reinterpret_cast<uint16_t*>(part + (size_t) kTok * 2 * kTcRows);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tok = warp >> 1;
    const int half = warp & 1;

    const int t0 = (int) (gridDim.y - 1u - blockIdx.y) * kTok;
    const int nt = min(kTok, n_tokens - t0);
    const int n_eff = eff_rows(pos, n_tokens, ratio, n_comp);
    const int n_coarse = (n_comp + kIdxShortlistStride - 1) / kIdxShortlistStride;
    const int n_eff_c = (n_eff + kIdxShortlistStride - 1) / kIdxShortlistStride;
    if ((int) blockIdx.x * kTcRows >= n_eff_c) return;

    QueryMxfp4 q;
    load_q_mxfp4(iq, t0 + tok, half, tok < nt, q);
    const float w0 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? min(n_comp, (pos[t0 + tok] + 1) / ratio) : 0;
    const int nv_c = (nv_tok + kIdxShortlistStride - 1) / kIdxShortlistStride;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kThreads - 1) / kThreads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kThreads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int ci = tile_base + r;
                const int j = ci * kIdxShortlistStride;
                const bool ok = (ci < n_eff_c && j < n_eff);
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = (int) gridDim.x * kTcRows;
    load_b(0, (int) blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = (int) blockIdx.x * kTcRows; base < n_eff_c; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_eff_c) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
        score_tile64_mxfp4<kThreads>(q, Bcur, Bs_bf16, tok < nt, w0, w1, part + (tok * 2 + half) * kTcRows);
        __syncthreads();
        if (half == 1 && tok < nt) {
            const float* p0 = part + (tok * 2) * kTcRows;
            const float* p1 = p0 + kTcRows;
            float* out_row = coarse_scores + (size_t) (t0 + tok) * n_coarse;
#pragma unroll
            for (int off = 0; off < kTcRows; off += 32) {
                const int jj = off + lane;
                const int ci = base + jj;
                if (ci < n_eff_c) out_row[ci] = ci < nv_c ? (p0[jj] + p1[jj]) : -INFINITY;
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Stage 1b: exact K-th largest order_key from coarse_scores[t][0..nv_c) -> tau_ord[t].
// Also resets short_cnt[t], overflow[t], and *any_overflow before Stage 2.
__global__ void __launch_bounds__(kTopkThreads)
coarse_threshold_kernel(const float* coarse_scores, int n_comp, int n_coarse, int K, const int32_t* pos, int ratio,
                        uint32_t* __restrict__ tau_ord, uint32_t* __restrict__ short_cnt,
                        int32_t* __restrict__ overflow, int32_t* __restrict__ any_overflow) {
    constexpr int kHistBins = 2048;
    __shared__ uint32_t hist[kHistBins];
    __shared__ uint32_t eq_keys[kTopkMax];
    __shared__ int wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_nvalid, s_thr_bin, s_need, s_eq_cnt;

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    if (tid == 0) {
        short_cnt[t] = 0u;
        overflow[t] = 0;
        if (t == 0) *any_overflow = 0;
    }

    const int nv_tok = min(n_comp, (pos[t] + 1) / ratio);
    const int nv_c = (nv_tok + kIdxShortlistStride - 1) / kIdxShortlistStride;
    if (nv_c < K) {
        if (tid == 0) tau_ord[t] = 0u;
        return;
    }

    const float* s = coarse_scores + (size_t) t * n_coarse;
    for (int i = tid; i < kHistBins; i += kTopkThreads) hist[i] = 0u;
    __syncthreads();

    int local_valid = 0;
    for (int base = 0; base < nv_c; base += kTopkThreads) {
        const int i = base + tid;
        const bool ok = i < nv_c && (s[i] > -INFINITY);
        if (ok) ++local_valid;
        const uint32_t bin = ok ? (order_key(s[i]) >> 21) : 0xffffffffu;
        const uint32_t m = __match_any_sync(0xffffffffu, bin);
        if (ok && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
    }

    int lv = local_valid;
#pragma unroll
    for (int o = 16; o; o >>= 1) lv += __shfl_xor_sync(0xffffffffu, lv, o);
    if (lane == 0) wsum[warp] = lv;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 32; ++w) tot += wsum[w];
        s_nvalid = tot;
        s_thr_bin = 0;
        s_need = K;
        s_eq_cnt = 0;
    }
    __syncthreads();

    if (s_nvalid < K) {
        if (tid == 0) tau_ord[t] = 0u;
        return;
    }

    // Parallel reverse suffix scan over 2048 bins (2 bins/thread).
    const int b0 = tid * 2, b1 = b0 + 1;
    const int c0 = (int) hist[b0], c1 = (int) hist[b1];
    int pair_above = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32) pair_above += y;
    }
    if (lane == 0) wsum[warp] = pair_above;
    __syncthreads();
    int hi_warps = 0;
#pragma unroll
    for (int w = 0; w < 32; ++w) {
        if (w > warp) hi_warps += wsum[w];
    }
    const int above_b0 = pair_above + hi_warps;
    const int above_b1 = above_b0 - c0;
    const int strict_b1 = above_b1 - c1;
    if (above_b1 >= K && strict_b1 < K) {
        s_thr_bin = b1;
        s_need = K - strict_b1;
    } else if (above_b0 >= K && above_b1 < K) {
        s_thr_bin = b0;
        s_need = K - above_b1;
    }
    __syncthreads();

    const uint32_t thr_bin = (uint32_t) s_thr_bin;
    for (int i = tid; i < nv_c; i += kTopkThreads) {
        const float v = s[i];
        if (v > -INFINITY) {
            const uint32_t k = order_key(v);
            if ((k >> 21) == thr_bin) {
                const int p = atomicAdd(&s_eq_cnt, 1);
                if (p < kTopkMax) eq_keys[p] = k;
            }
        }
    }
    if (tid == 0) s_prefix = thr_bin << 21;
    __syncthreads();

    // 3 x 7-bit radix passes to pin the exact 32-bit K-th largest order_key.
    const int eq_cnt = s_eq_cnt;
    const bool use_smem = eq_cnt <= kTopkMax;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = 14 - 7 * pass;
        if (tid < 128) hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        if (use_smem) {
            for (int i = tid; i < eq_cnt; i += kTopkThreads) {
                const uint32_t k = eq_keys[i];
                if ((k >> (shift + 7)) == (prefix >> (shift + 7))) atomicAdd(&hist[(k >> shift) & 127u], 1u);
            }
        } else {
            for (int i = tid; i < nv_c; i += kTopkThreads) {
                const float v = s[i];
                if (v > -INFINITY) {
                    const uint32_t k = order_key(v);
                    if ((k >> (shift + 7)) == (prefix >> (shift + 7))) atomicAdd(&hist[(k >> shift) & 127u], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, cum = 0, sel = 0;
            for (int b = 127; b >= 0; --b) {
                if (cum + (int) hist[b] >= need) { sel = b; break; }
                cum += (int) hist[b];
            }
            s_need = need - cum;
            s_prefix = prefix | ((uint32_t) sel << shift);
        }
        __syncthreads();
    }
    if (tid == 0) tau_ord[t] = s_prefix;
}

// Stage 2: full MXFP4/BF16 TC scoring over all n_comp rows, emitting only rows with order_key(sc) >= tau_ord[t]
// into compact (short_scores, short_ids) and fusing Level-1 block_max (block_size == 8) into bscore when non-null.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 4 : kTok == 4 ? 3 : kTok <= 6 ? 2 : 1)
#else
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 6 : kTok == 4 ? 4 : kTok <= 6 ? 3 : 2)
#endif
idx_score_tc_filter_kernel(const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                           const uint8_t* ik, int n_comp, int ratio, float w_scale,
                           const uint32_t* __restrict__ tau_ord, float* __restrict__ short_scores,
                           int32_t* __restrict__ short_ids, uint32_t* __restrict__ short_cnt,
                           int32_t* __restrict__ overflow, int32_t* __restrict__ any_overflow,
                           float* __restrict__ bscore) {
    constexpr int kThreads = kTok * 64;
    extern __shared__ __align__(128) unsigned char tc_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(tc_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);
    uint16_t* Bs_bf16 = reinterpret_cast<uint16_t*>(part + (size_t) kTok * 2 * kTcRows);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tok = warp >> 1;
    const int half = warp & 1;

    const int t0 = (int) (gridDim.y - 1u - blockIdx.y) * kTok;
    const int nt = min(kTok, n_tokens - t0);
    const int n_eff = eff_rows(pos, n_tokens, ratio, n_comp);
    if ((int) blockIdx.x * kTcRows >= n_eff) return;

    QueryMxfp4 q;
    load_q_mxfp4(iq, t0 + tok, half, tok < nt, q);
    const float w0 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? min(n_comp, (pos[t0 + tok] + 1) / ratio) : 0;
    const uint32_t tau_tok = (tok < nt) ? tau_ord[t0 + tok] : 0xffffffffu;
    const int n_blk = (n_comp + kIdxShortlistStride - 1) / kIdxShortlistStride;
    const int n_eff_blk = (n_eff + kIdxShortlistStride - 1) / kIdxShortlistStride;
    const int newest_blk = nv_tok > 0 ? (nv_tok - 1) >> 3 : -1;
    const uint32_t lane_lt = (1u << lane) - 1u;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kThreads - 1) / kThreads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kThreads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int j = tile_base + r;
                const bool ok = j < n_eff;
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = (int) gridDim.x * kTcRows;
    load_b(0, (int) blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = (int) blockIdx.x * kTcRows; base < n_eff; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_eff) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
        score_tile64_mxfp4<kThreads>(q, Bcur, Bs_bf16, tok < nt, w0, w1, part + (tok * 2 + half) * kTcRows);
        __syncthreads();
        if (half == 1 && tok < nt) {
            const int t_idx = t0 + tok;
            const float* p0 = part + (tok * 2) * kTcRows;
            const float* p1 = p0 + kTcRows;
            float* sh_sc = short_scores + (size_t) t_idx * kIdxShortlistCap;
            int32_t* sh_id = short_ids + (size_t) t_idx * kIdxShortlistCap;
#pragma unroll
            for (int off = 0; off < kTcRows; off += 32) {
                const int jj = off + lane;
                const int j = base + jj;
                const bool vis = j < nv_tok;
                const float sc = vis ? (p0[jj] + p1[jj]) : -INFINITY;
                if (bscore != nullptr) {
                    float bm = (j < n_eff) ? sc : -INFINITY;
                    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
                    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                    const int b = j >> 3;
                    if ((lane & 7) == 0 && b < n_eff_blk) {
                        if (b == newest_blk) bm += 1e30f;
                        bscore[(size_t) t_idx * n_blk + b] = bm;
                    }
                }
                const bool keep = vis && (sc > -INFINITY) && (order_key(sc) >= tau_tok);
                const uint32_t mask = __ballot_sync(0xffffffffu, keep);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    const uint32_t cnt_w = (uint32_t) __popc(mask);
                    uint32_t base_p = 0u;
                    if (lane == leader) base_p = atomicAdd(&short_cnt[t_idx], cnt_w);
                    base_p = __shfl_sync(0xffffffffu, base_p, leader);
                    if (base_p + cnt_w > (uint32_t) kIdxShortlistCap) {
                        if (lane == leader) {
                            overflow[t_idx] = 1;
                            *any_overflow = 1;
                        }
                    } else if (keep) {
                        const uint32_t p = base_p + (uint32_t) __popc(mask & lane_lt);
                        sh_sc[p] = sc;
                        sh_id[p] = j;
                    }
                }
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Stage 3a: compact radix top-K over short_scores[t][0..short_cnt[t]) breaking ties by original row ID short_ids[t].
// If > kTopkMax exact ties fall on the boundary key, delegates to the exact ascending-order overflow kernel.
__global__ void __launch_bounds__(kTopkThreads)
topk_shortlist_kernel(const float* short_scores, const int32_t* short_ids, const uint32_t* short_cnt,
                      int32_t* __restrict__ overflow, int32_t* __restrict__ any_overflow, int K,
                      int32_t* __restrict__ out, int out_ld, int32_t* __restrict__ out_n) {
    constexpr int kHistBins = 2048;
    __shared__ uint32_t hist[kHistBins];
    __shared__ int ids[kTopkMax];
    __shared__ uint32_t eq_keys[kTopkMax];
    __shared__ int eq_ids[kTopkMax];
    __shared__ int wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_thr_bin, s_need, s_gt_cnt, s_eq_cnt, s_tie_cnt;

    const int t = (int) blockIdx.x;
    if (overflow[t] != 0) return;

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int n = min((int) short_cnt[t], kIdxShortlistCap);
    const float* s = short_scores + (size_t) t * kIdxShortlistCap;
    const int32_t* rids = short_ids + (size_t) t * kIdxShortlistCap;

    int cnt = 0;
    if (n <= K) {
        for (int i = tid; i < n; i += kTopkThreads) ids[i] = rids[i];
        cnt = n;
        __syncthreads();
    } else {
        for (int i = tid; i < kHistBins; i += kTopkThreads) hist[i] = 0u;
        if (tid == 0) {
            s_thr_bin = 0;
            s_need = K;
            s_gt_cnt = 0;
            s_eq_cnt = 0;
            s_tie_cnt = 0;
        }
        __syncthreads();

        for (int base = 0; base < n; base += kTopkThreads) {
            const int i = base + tid;
            const bool ok = i < n;
            const uint32_t bin = ok ? (order_key(s[i]) >> 21) : 0xffffffffu;
            const uint32_t m = __match_any_sync(0xffffffffu, bin);
            if (ok && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
        }
        __syncthreads();

        const int b0 = tid * 2, b1 = b0 + 1;
        const int c0 = (int) hist[b0], c1 = (int) hist[b1];
        int pair_above = c0 + c1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, pair_above, o);
            if (lane + o < 32) pair_above += y;
        }
        if (lane == 0) wsum[warp] = pair_above;
        __syncthreads();
        int hi_warps = 0;
#pragma unroll
        for (int w = 0; w < 32; ++w) {
            if (w > warp) hi_warps += wsum[w];
        }
        const int above_b0 = pair_above + hi_warps;
        const int above_b1 = above_b0 - c0;
        const int strict_b1 = above_b1 - c1;
        if (above_b1 >= K && strict_b1 < K) {
            s_thr_bin = b1;
            s_need = K - strict_b1;
        } else if (above_b0 >= K && above_b1 < K) {
            s_thr_bin = b0;
            s_need = K - above_b1;
        }
        __syncthreads();

        const uint32_t thr_bin = (uint32_t) s_thr_bin;
        for (int i = tid; i < n; i += kTopkThreads) {
            const uint32_t key = order_key(s[i]);
            const uint32_t bin = key >> 21;
            if (bin > thr_bin) {
                const int p = atomicAdd(&s_gt_cnt, 1);
                if (p < kTopkMax) ids[p] = rids[i];
            } else if (bin == thr_bin) {
                const int p = atomicAdd(&s_eq_cnt, 1);
                if (p < kTopkMax) {
                    eq_keys[p] = key;
                    eq_ids[p] = rids[i];
                }
            }
        }
        __syncthreads();

        cnt = s_gt_cnt;
        const int need_in_bin = s_need;
        const int eq_cnt = s_eq_cnt;
        if (eq_cnt <= kTopkMax) {
            if (eq_cnt > need_in_bin) {
                int N = 1;
                while (N < eq_cnt) N <<= 1;
                for (int i = eq_cnt + tid; i < N; i += kTopkThreads) {
                    eq_keys[i] = 0u;
                    eq_ids[i] = INT32_MAX;
                }
                __syncthreads();
                for (int k = 2; k <= N; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < N; i += kTopkThreads) {
                            const int ix = i ^ j;
                            if (ix > i) {
                                const bool up = (i & k) == 0;
                                const uint32_t ka = eq_keys[i], kb = eq_keys[ix];
                                const int ia = eq_ids[i], ib = eq_ids[ix];
                                const bool a_worse = (ka < kb) || (ka == kb && ia > ib);
                                if (a_worse == up) {
                                    eq_keys[i] = kb; eq_keys[ix] = ka;
                                    eq_ids[i] = ib; eq_ids[ix] = ia;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            const int take = min(eq_cnt, need_in_bin);
            for (int i = tid; i < take; i += kTopkThreads) ids[cnt + i] = eq_ids[i];
            cnt += take;
            __syncthreads();
        } else {
            if (tid == 0) s_prefix = thr_bin << 21;
            __syncthreads();
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = 14 - 7 * pass;
                if (tid < 128) hist[tid] = 0u;
                __syncthreads();
                const uint32_t prefix = s_prefix;
                for (int i = tid; i < n; i += kTopkThreads) {
                    const uint32_t key = order_key(s[i]);
                    if ((key >> (shift + 7)) == (prefix >> (shift + 7))) atomicAdd(&hist[(key >> shift) & 127u], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    int need = s_need, cum = 0, sel = 0;
                    for (int b = 127; b >= 0; --b) {
                        if (cum + (int) hist[b] >= need) { sel = b; break; }
                        cum += (int) hist[b];
                    }
                    s_need = need - cum;
                    s_prefix = prefix | ((uint32_t) sel << shift);
                }
                __syncthreads();
            }
            const uint32_t thr = s_prefix;
            const int need_eq = s_need;
            for (int i = tid; i < n; i += kTopkThreads) {
                const uint32_t key = order_key(s[i]);
                if ((key >> 21) == thr_bin && key > thr) {
                    const int p = atomicAdd(&s_gt_cnt, 1);
                    if (p < kTopkMax) ids[p] = rids[i];
                } else if (key == thr) {
                    const int p = atomicAdd(&s_tie_cnt, 1);
                    if (p < kTopkMax) eq_ids[p] = rids[i];
                }
            }
            __syncthreads();
            if (s_tie_cnt > kTopkMax) {
                if (tid == 0) {
                    overflow[t] = 1;
                    *any_overflow = 1;
                }
                return;
            }
            cnt = s_gt_cnt;
            const int tc = s_tie_cnt;
            int N = 1;
            while (N < tc) N <<= 1;
            for (int i = tc + tid; i < N; i += kTopkThreads) eq_ids[i] = INT32_MAX;
            __syncthreads();
            for (int k = 2; k <= N; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < N; i += kTopkThreads) {
                        const int ix = i ^ j;
                        if (ix > i) {
                            const bool up = (i & k) == 0;
                            const int a = eq_ids[i], b = eq_ids[ix];
                            if ((a > b) == up) { eq_ids[i] = b; eq_ids[ix] = a; }
                        }
                    }
                    __syncthreads();
                }
            }
            const int take = min(tc, need_eq);
            for (int i = tid; i < take; i += kTopkThreads) ids[cnt + i] = eq_ids[i];
            cnt += take;
            __syncthreads();
        }
    }

    int N = 1;
    while (N < cnt) N <<= 1;
    for (int i = cnt + tid; i < N; i += kTopkThreads) ids[i] = INT32_MAX;
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += kTopkThreads) {
                const int ix = i ^ j;
                if (ix > i) {
                    const bool up = (i & k) == 0;
                    const int a = ids[i], b = ids[ix];
                    if ((a > b) == up) { ids[i] = b; ids[ix] = a; }
                }
            }
            __syncthreads();
        }
    }
    int32_t* out_t = out + (size_t) t * out_ld;
    for (int i = tid; i < out_ld; i += kTopkThreads) out_t[i] = i < cnt ? ids[i] : -1;
    if (tid == 0) out_n[t] = cnt;
}

// Stage 3b: zero-sync exact overflow fallback (returns on first clock when overflow[t] == 0).
// Recomputes exact MXFP4/BF16 scores in ascending row order via 2-pass radix selection with zero extra DRAM.
constexpr size_t kOverflowSmemBytes =
    (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) 2 * kTcRows * sizeof(float) + kL2Bf16Bytes +
    (size_t) kTcRows * sizeof(float) + (size_t) kTopK * sizeof(int32_t) +
    (size_t) kTopkMax * (sizeof(uint32_t) + sizeof(int32_t)) + 256u;
static_assert(kOverflowSmemBytes <= 49152, "overflow fallback smem fits in default 48 KiB dynamic shared memory");

__global__ void __launch_bounds__(kL2Threads)
idx_score_overflow_topk_kernel(const float* iq, const float* iw, const int32_t* pos, const uint8_t* ik, int n_comp,
                               int ratio, float w_scale, int K, const int32_t* overflow, const int32_t* any_overflow,
                               int32_t* __restrict__ out, int out_ld, int32_t* __restrict__ out_n) {
    if (*any_overflow == 0) return;
    const int t = (int) blockIdx.x;
    if (overflow[t] == 0) return;

    extern __shared__ __align__(128) unsigned char ov_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(ov_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);
    uint16_t* Bs_bf16 = reinterpret_cast<uint16_t*>(part + (size_t) 2 * kTcRows);
    float* tile_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(Bs_bf16) + kL2Bf16Bytes);
    int32_t* ids = reinterpret_cast<int32_t*>(tile_sc + kTcRows);
    uint32_t* eq_keys = reinterpret_cast<uint32_t*>(ids + kTopK);   // aliases hist[2048] in Pass 1 / Pass 2b
    int32_t* eq_ids = reinterpret_cast<int32_t*>(eq_keys + kTopkMax);
    uint32_t* hist = eq_keys;

    __shared__ uint32_t s_prefix;
    __shared__ int s_nvalid, s_thr_bin, s_need, s_gt_cnt, s_eq_cnt, s_tie_taken;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, group = lane >> 2;
    const int half = warp & 1, n_half = warp >> 1;
    const int nv = min(n_comp, (pos[t] + 1) / ratio);

    QueryMxfp4 q;
    load_q_mxfp4(iq, t, half, true, q);
    const float w0 = iw[t * kIdxHeads + half * 16 + group] * w_scale;
    const float w1 = iw[t * kIdxHeads + half * 16 + group + 8] * w_scale;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kL2Threads - 1) / kL2Threads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kL2Threads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int j = tile_base + r;
                const bool ok = j < nv;
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    auto stream_tiles = [&](auto&& on_tile) {
        if (nv <= 0) return;
        load_b(0, 0);
        cp_commit();
        int stage = 0;
        for (int base = 0; base < nv; base += kTcRows) {
            const int cur = stage;
            const int nxt = stage ^ 1;
            const int next_base = base + kTcRows;
            if (next_base < nv) load_b(nxt, next_base);
            cp_commit();
            cp_wait<1>();
            __syncthreads();
            const int n_base = n_half * 32;
            const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
            unpack_keys_to_bf16<kTcRows, kL2Threads>(Bcur, 0, Bs_bf16);
            __syncthreads();
#endif
            score_keys_mxfp4<4>(q, Bcur, n_base, Bs_bf16, n_base, w0, w1, part + half * kTcRows);
            __syncthreads();
            if (tid < kTcRows) {
                const int j = base + tid;
                tile_sc[tid] = j < nv ? (part[tid] + part[kTcRows + tid]) : -INFINITY;
            }
            __syncthreads();
            on_tile(base);
            __syncthreads();
            stage ^= 1;
        }
        cp_wait<0>();
    };

    // Pass 1: 11-bit histogram + valid count.
    for (int i = tid; i < 2048; i += kL2Threads) hist[i] = 0u;
    if (tid == 0) {
        s_nvalid = 0;
        s_thr_bin = 0;
        s_need = K;
        s_gt_cnt = 0;
        s_eq_cnt = 0;
        s_tie_taken = 0;
    }
    __syncthreads();

    stream_tiles([&](int base) {
        if (tid < kTcRows && base + tid < nv && tile_sc[tid] > -INFINITY) {
            atomicAdd(&s_nvalid, 1);
            atomicAdd(&hist[order_key(tile_sc[tid]) >> 21], 1u);
        }
    });

    if (tid == 0) {
        if (s_nvalid > K) {
            int cum = 0;
            for (int b = 2047; b >= 0; --b) {
                const int c = (int) hist[b];
                if (cum + c >= K) {
                    s_thr_bin = b;
                    s_need = K - cum;
                    s_eq_cnt = c;
                    break;
                }
                cum += c;
            }
        }
    }
    __syncthreads();

    const bool all = s_nvalid <= K;
    const uint32_t thr_bin = (uint32_t) s_thr_bin;
    const int bin_cnt = s_eq_cnt;
    int cnt = 0;

    if (all || bin_cnt <= kTopkMax) {
        if (tid == 0) s_eq_cnt = 0;
        __syncthreads();
        stream_tiles([&](int base) {
            if (tid < kTcRows && base + tid < nv) {
                const float v = tile_sc[tid];
                if (v > -INFINITY) {
                    if (all) {
                        const int p = atomicAdd(&s_gt_cnt, 1);
                        if (p < kTopK) ids[p] = base + tid;
                    } else {
                        const uint32_t key = order_key(v);
                        const uint32_t bin = key >> 21;
                        if (bin > thr_bin) {
                            const int p = atomicAdd(&s_gt_cnt, 1);
                            if (p < kTopK) ids[p] = base + tid;
                        } else if (bin == thr_bin) {
                            const int p = atomicAdd(&s_eq_cnt, 1);
                            if (p < kTopkMax) {
                                eq_keys[p] = key;
                                eq_ids[p] = base + tid;
                            }
                        }
                    }
                }
            }
        });
        cnt = s_gt_cnt;
        if (!all) {
            const int ec = s_eq_cnt;
            const int need_b = s_need;
            if (ec > need_b) {
                int N = 1;
                while (N < ec) N <<= 1;
                for (int i = ec + tid; i < N; i += kL2Threads) {
                    eq_keys[i] = 0u;
                    eq_ids[i] = INT32_MAX;
                }
                __syncthreads();
                for (int k = 2; k <= N; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < N; i += kL2Threads) {
                            const int ix = i ^ j;
                            if (ix > i) {
                                const bool up = (i & k) == 0;
                                const uint32_t ka = eq_keys[i], kb = eq_keys[ix];
                                const int ia = eq_ids[i], ib = eq_ids[ix];
                                const bool a_worse = (ka < kb) || (ka == kb && ia > ib);
                                if (a_worse == up) {
                                    eq_keys[i] = kb; eq_keys[ix] = ka;
                                    eq_ids[i] = ib; eq_ids[ix] = ia;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            const int take = min(ec, need_b);
            for (int i = tid; i < take; i += kL2Threads) ids[cnt + i] = eq_ids[i];
            cnt += take;
            __syncthreads();
        }
    } else {
        // Massive tie (> kTopkMax rows in thr_bin): 3 x 7-bit radix passes then ascending scan.
        if (tid == 0) s_prefix = thr_bin << 21;
        __syncthreads();
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = 14 - 7 * pass;
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            stream_tiles([&](int base) {
                if (tid < kTcRows && base + tid < nv && tile_sc[tid] > -INFINITY) {
                    const uint32_t key = order_key(tile_sc[tid]);
                    if ((key >> (shift + 7)) == (prefix >> (shift + 7))) atomicAdd(&hist[(key >> shift) & 127u], 1u);
                }
            });
            if (tid == 0) {
                int need = s_need, cum = 0, sel = 0;
                for (int b = 127; b >= 0; --b) {
                    if (cum + (int) hist[b] >= need) { sel = b; break; }
                    cum += (int) hist[b];
                }
                s_need = need - cum;
                s_prefix = prefix | ((uint32_t) sel << shift);
            }
            __syncthreads();
        }
        const uint32_t thr = s_prefix;
        const int need_eq = s_need;
        stream_tiles([&](int base) {
            // Single-thread ordered scan per 64-key tile preserves exact lowest-index tie-breaking.
            if (tid == 0) {
                const int end = min(kTcRows, nv - base);
                for (int r = 0; r < end; ++r) {
                    const float v = tile_sc[r];
                    if (!(v > -INFINITY)) continue;
                    const uint32_t key = order_key(v);
                    if (key > thr) {
                        if (s_gt_cnt < kTopK) ids[s_gt_cnt++] = base + r;
                    } else if (key == thr && s_tie_taken < need_eq) {
                        eq_ids[s_tie_taken++] = base + r;
                    }
                }
            }
        });
        cnt = s_gt_cnt;
        const int take = min(s_tie_taken, need_eq);
        for (int i = tid; i < take; i += kL2Threads) ids[cnt + i] = eq_ids[i];
        cnt += take;
        __syncthreads();
    }

    int N = 1;
    while (N < cnt) N <<= 1;
    for (int i = cnt + tid; i < N; i += kL2Threads) ids[i] = INT32_MAX;
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += kL2Threads) {
                const int ix = i ^ j;
                if (ix > i) {
                    const bool up = (i & k) == 0;
                    const int a = ids[i], b = ids[ix];
                    if ((a > b) == up) { ids[i] = b; ids[ix] = a; }
                }
            }
            __syncthreads();
        }
    }
    int32_t* out_t = out + (size_t) t * out_ld;
    for (int i = tid; i < out_ld; i += kL2Threads) out_t[i] = i < cnt ? ids[i] : -1;
    if (tid == 0) out_n[t] = cnt;
}

struct ShortlistWs {
    float* iq;
    float* iw;
    float* coarse;        // [T][n_coarse], reused as bscore in Stage 2 for Level1
    float* short_scores;  // [T][kIdxShortlistCap]
    int32_t* short_ids;   // [T][kIdxShortlistCap]
    uint32_t* tau_ord;    // [T]
    uint32_t* short_cnt;  // [T]
    int32_t* overflow;    // [T]
    int32_t* any_overflow;// [1]
    SelState* sel;        // aliases short_scores + short_ids after Stage 3 for Level1 block select_top
    size_t sel_avail;
};

ShortlistWs carve_shortlist_batch(void* base, int T, int n_comp) {
    const int n_coarse = (n_comp + kIdxShortlistStride - 1) / kIdxShortlistStride;
    uint8_t* p = static_cast<uint8_t*>(base);
    p = reinterpret_cast<uint8_t*>(align256_sz(reinterpret_cast<uintptr_t>(p)));
    ShortlistWs w{};
    w.iq = reinterpret_cast<float*>(p);
    p += align256_sz((size_t) T * kIdxHeads * kIdxDim * sizeof(float));
    w.iw = reinterpret_cast<float*>(p);
    p += align256_sz((size_t) T * kIdxHeads * sizeof(float));
    w.coarse = reinterpret_cast<float*>(p);
    p += align256_sz((size_t) T * (size_t) n_coarse * sizeof(float));
    uint8_t* reuse_start = p;
    w.short_scores = reinterpret_cast<float*>(p);
    p += align256_sz((size_t) T * (size_t) kIdxShortlistCap * sizeof(float));
    w.short_ids = reinterpret_cast<int32_t*>(p);
    p += align256_sz((size_t) T * (size_t) kIdxShortlistCap * sizeof(int32_t));
    w.tau_ord = reinterpret_cast<uint32_t*>(p);
    p += align256_sz((size_t) T * sizeof(uint32_t));
    w.short_cnt = reinterpret_cast<uint32_t*>(p);
    p += align256_sz((size_t) T * sizeof(uint32_t));
    w.overflow = reinterpret_cast<int32_t*>(p);
    p += align256_sz((size_t) T * sizeof(int32_t));
    w.any_overflow = reinterpret_cast<int32_t*>(p);
    w.sel = reinterpret_cast<SelState*>(reuse_start);
    w.sel_avail = std::max<size_t>((size_t) (p - reuse_start), align256_sz(sizeof(SelState)));
    return w;
}

size_t shortlist_batch_bytes(int T, int n_comp) {
    const int n_coarse = (n_comp + kIdxShortlistStride - 1) / kIdxShortlistStride;
    const size_t head = align256_sz((size_t) T * kIdxHeads * kIdxDim * sizeof(float)) +
                        align256_sz((size_t) T * kIdxHeads * sizeof(float)) +
                        align256_sz((size_t) T * (size_t) n_coarse * sizeof(float));
    const size_t short_region = align256_sz((size_t) T * (size_t) kIdxShortlistCap * sizeof(float)) +
                                align256_sz((size_t) T * (size_t) kIdxShortlistCap * sizeof(int32_t)) +
                                3u * align256_sz((size_t) T * sizeof(uint32_t)) + 256u;
    const size_t min_sel = align256_sz(sizeof(SelState));
    return 256u + head + std::max(short_region, min_sel);
}

}  // namespace
}  // namespace basalt::models::deepseek41
