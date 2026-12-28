// src/models/deepseek41/kernels/attn_index_topk.cuh - the top-k kernels of attn_index.cu: the single-block radix top-k
// and the multi-block select (begin, passes, mask, final).
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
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

#include "attn_index_common.cuh"
#include "attn_index_score.cuh"

#include "basalt/models/deepseek41/attn_index.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

// ---- top-k ----------------------------------------------------------------------------------------------------

constexpr int kScoreBlocks = 1360;   // score blocks per token; each walks the row groups beyond the grid
constexpr int kTopkThreads = 1024;
constexpr int kTopkMax = 2048;

__device__ __forceinline__ uint32_t order_key(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) == 0u) u = 0u;  // canonicalize -0.0f and +0.0f to tie at 0x80000000u
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exclusive scan of a 0/1 flag over the block; `total` is the block sum. wsum >= 32 ints.
__device__ int block_scan(int flag, int& total, int* wsum) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const uint32_t b = __ballot_sync(0xffffffffu, flag);
    const int rank = __popc(b & ((1u << lane) - 1u));
    __syncthreads();
    if (lane == 0) wsum[warp] = __popc(b);
    __syncthreads();
    int base = 0, tot = 0;
    for (int i = 0; i < nw; ++i) {
        if (i < warp) base += wsum[i];
        tot += wsum[i];
    }
    total = tot;
    return base + rank;
}

// Stage: one token's top-k from one block over its first n scores s[0..n). Keeps the K highest finite scores (ties to
// the lower index), sorted by index ascending, and pads out[0..out_ld) with -1; *out_n gets the count. A score of
// -inf is never kept. Uses 2-pass coalesced float4 scans with 11-bit (2048-bin) histogram + smem compaction.
__device__ void topk_block_impl(const float* s, int n, int K, int32_t* __restrict__ out, int out_ld,
                                int32_t* __restrict__ out_n, const int32_t* cids = nullptr,
                                int block_size = 1) {
    constexpr int kHistBins = 2048;  // top 11 bits of order_key (shift 21)
    __shared__ uint32_t hist[kHistBins];
    __shared__ int ids[kTopkMax];
    __shared__ uint32_t eq_keys[kTopkMax];
    __shared__ int eq_ids[kTopkMax];
    __shared__ int wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_nvalid, s_thr_bin, s_need, s_gt_cnt, s_eq_cnt, s_base;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int i = tid; i < kHistBins; i += kTopkThreads) hist[i] = 0;
    __syncthreads();

    const int misalign = (int) ((((uintptr_t) s) >> 2) & 3u);
    const int head = min(n, (4 - misalign) & 3);
    const int n4 = (n - head) >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* s4 = reinterpret_cast<const float4*>(s + head);

    auto hist_add_warp = [&](bool valid, uint32_t bin) {
        const uint32_t key = valid ? bin : 0xffffffffu;
        const uint32_t m = __match_any_sync(0xffffffffu, key);
        if (valid && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
    };

    // Pass 1: coalesced float4 scan -> count valid rows + 11-bit coarse histogram.
    int local_valid = 0;
    if (tid < head) {
        const float v = s[tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&hist[order_key(v) >> 21], 1u);
        }
    }
    for (int base = 0; base < n4; base += kTopkThreads) {
        const int i4 = base + tid;
        const bool in_b = i4 < n4;
        float4 fv = in_b ? s4[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok = in_b && (vals[q] > -INFINITY);
            if (ok) ++local_valid;
            hist_add_warp(ok, ok ? (order_key(vals[q]) >> 21) : 0u);
        }
    }
    if (tid < (n - tail_start)) {
        const float v = s[tail_start + tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&hist[order_key(v) >> 21], 1u);
        }
    }

    // Block-sum local_valid -> s_nvalid.
    int lv = local_valid;
#pragma unroll
    for (int o = 16; o; o >>= 1) lv += __shfl_xor_sync(0xffffffffu, lv, o);
    if (lane == 0) wsum[warp] = lv;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 32; ++w) tot += wsum[w];
        s_nvalid = tot;
        s_gt_cnt = 0;
        s_eq_cnt = 0;
        s_base = 0;
        s_thr_bin = 0;
        s_need = K;
    }
    __syncthreads();

    const int nvalid = s_nvalid;
    const bool all = nvalid <= K;
    if (!all) {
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
    }

    const uint32_t thr_bin = (uint32_t) s_thr_bin;

    // Pass 2: coalesced float4 compaction of strictly-above (> thr_bin) and boundary (== thr_bin) entries.
    auto emit_val = [&](float v, int idx) {
        if (!(v > -INFINITY)) return;
        if (all) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (p < kTopkMax) ids[p] = idx;
            return;
        }
        const uint32_t key = order_key(v);
        const uint32_t bin = key >> 21;
        if (bin > thr_bin) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (p < kTopkMax) ids[p] = idx;
        } else if (bin == thr_bin) {
            const int p = atomicAdd(&s_eq_cnt, 1);
            if (p < kTopkMax) {
                eq_keys[p] = key;
                eq_ids[p] = idx;
            }
        }
    };

    if (tid < head) emit_val(s[tid], tid);
    for (int i4 = tid; i4 < n4; i4 += kTopkThreads) {
        const float4 fv = s4[i4];
        const int idx0 = head + (i4 << 2);
        emit_val(fv.x, idx0);
        emit_val(fv.y, idx0 + 1);
        emit_val(fv.z, idx0 + 2);
        emit_val(fv.w, idx0 + 3);
    }
    if (tid < (n - tail_start)) emit_val(s[tail_start + tid], tail_start + tid);
    __syncthreads();

    int cnt = s_gt_cnt;
    if (!all) {
        const int need_in_bin = s_need;
        const int eq_cnt = s_eq_cnt;
        if (eq_cnt <= kTopkMax) {
            if (eq_cnt > need_in_bin) {
                // Bitonic sort (eq_keys, eq_ids) by descending key, ascending id.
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
            // Rare fallback (>2048 entries fell in the exact same 11-bit bin): refine remaining 21 bits (3 x 7-bit passes).
            if (tid == 0) s_prefix = thr_bin << 21;
            __syncthreads();
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = 14 - 7 * pass;
                if (tid < 128) hist[tid] = 0;
                __syncthreads();
                const uint32_t prefix = s_prefix;
                for (int i = tid; i < n; i += kTopkThreads) {
                    const float v = s[i];
                    if (!(v > -INFINITY)) continue;
                    const uint32_t key = order_key(v);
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
            for (int i0 = 0; i0 < n; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool ok = i < n && s[i] > -INFINITY && (order_key(s[i]) >> 21) == thr_bin && order_key(s[i]) > thr;
                int tot;
                const int r = block_scan(ok ? 1 : 0, tot, wsum);
                if (ok) ids[s_gt_cnt + r] = i;
                __syncthreads();
                if (tid == 0) s_gt_cnt += tot;
                __syncthreads();
            }
            for (int i0 = 0; i0 < n && s_base < need_eq; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool eq = i < n && s[i] > -INFINITY && order_key(s[i]) == thr;
                int tot;
                const int r = block_scan(eq ? 1 : 0, tot, wsum);
                if (eq && s_base + r < need_eq) ids[s_gt_cnt + s_base + r] = i;
                __syncthreads();
                if (tid == 0) s_base += min(tot, need_eq - s_base);
                __syncthreads();
            }
            if (tid == 0) s_gt_cnt += s_base;
            __syncthreads();
            cnt = s_gt_cnt;
        }
    }

    if (cids) {
        for (int i = tid; i < cnt; i += kTopkThreads) {
            const int ci = ids[i];
            ids[i] = cids[ci / block_size] * block_size + (ci % block_size);
        }
        __syncthreads();
    }

    // Bitonic sort ids[0..cnt) ascending by index.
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
    for (int i = tid; i < out_ld; i += kTopkThreads) out[i] = i < cnt ? ids[i] : -1;
    if (tid == 0) *out_n = cnt;
}

__device__ void topk_block(const float* s, int n, int K, int32_t* __restrict__ out, int out_ld,
                           int32_t* __restrict__ out_n) {
    topk_block_impl(s, n, K, out, out_ld, out_n);
}

// One block per token: topk_block over the rows the call's last position sees (all of n without `pos`).
__global__ void __launch_bounds__(kTopkThreads) topk_kernel(const float* scores, int n, int K,
                                                            int32_t* __restrict__ out, int out_ld,
                                                            int32_t* __restrict__ out_n, const int32_t* pos,
                                                            int ratio, int block_size) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x;
    const float* s = scores + (size_t) t * n;   // rows are n apart; the call may see fewer
    if (pos) {
        n = eff_rows(pos, gridDim.x, ratio, n * (block_size ? block_size : 1));
        if (block_size) n = (n + block_size - 1) / block_size;
    }
    topk_block(s, n, K, out + (size_t) t * out_ld, out_ld, out_n + t);
}

// Level-2 compact top-k: reads compact scores[t * n_comp + 0..n_cand) and maps winning indices back to row IDs.
__global__ void __launch_bounds__(kTopkThreads) topk_l2_kernel(
    const float* scores, int n_comp, int K, int32_t* __restrict__ out, int out_ld,
    int32_t* __restrict__ out_n, const int32_t* pos, int ratio, int block_size,
    const int32_t* cand_ids, const int32_t* cand_n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x;
    const int nv = (pos[t] + 1) / ratio;
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_n[t];
    const float* s = scores + (size_t) t * n_comp;
    const bool all_blks = cn >= n_blk;
    topk_block_impl(s, all_blks ? min(nv, n_comp) : (cn * block_size), K,
                    out + (size_t) t * out_ld, out_ld, out_n + t,
                    all_blks ? nullptr : (cand_ids + (size_t) t * kMaxCandBlocks), block_size);
}

}  // namespace
}  // namespace basalt::models::deepseek41
