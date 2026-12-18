// src/models/deepseek41/kernels/attn_index_select.cuh - multi-block adaptive 2/3-read top-k selection stages and
// kernels of attn_index.cu.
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

#include "attn_index_topk.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

// ---- top-k of each token over many blocks ----------------------------------------------------------------------
//
// Multi-block adaptive 2/3-read selection:
//   - Tokens with <= kSelOneBlock rows finish directly in select_begin_stage via 2-pass topk_block_impl.
//   - Longer tokens run a 12-bit (4096-bin) multi-block coarse histogram (read #1), then select_collect1_stage
//     (read #2) collects strictly-above IDs (<= K) and boundary-bin (key, id) pairs when bin_cnt <= kSelEqCap.
//     When > kSelEqCap rows fall in one 12-bit bin, select_collect1_stage builds the next 10-bit histogram
//     (22-bit precision) and select_collect2_stage (read #3) collects the narrowed boundary bin across all SMs;
//     only exact massive ties (> kSelEqCap rows sharing the top 22 bits) use hist3[1024] in select_final_stage.

constexpr int kSelThreads = 256;
constexpr int kSelHistThreads = 512;
constexpr int kSelOneBlock = 8192;
constexpr int kSelBlocks = 128;
constexpr int kSelBins = 4096;        // top 12 bits of order_key (shift 20)
constexpr int kSelEqCap = 8192;       // boundary-bin buffer capacity before next radix refinement

enum SelMode : int32_t {
    kSelMulti = 0,
    kSelDone = 1,
    kSelFast = 2,
    kSelPass2 = 3,
    kSelOverflow = 4,
};

struct alignas(256) SelState {
    uint32_t hist[kSelBins];
    uint32_t hist2[1024];
    uint32_t hist3[1024];
    int32_t gt_ids[kTopkMax];
    uint32_t eq_keys[kSelEqCap];
    int32_t eq_ids[kSelEqCap];
    uint32_t n_valid;
    uint32_t gt_cnt;
    uint32_t eq_cnt;
    uint32_t thr_bin;
    uint32_t prefix22;
    int32_t need1;
    int32_t need2;
    int32_t all;
    int32_t mode0;
    int32_t mode1;
    int32_t mode2;
};

__device__ __forceinline__ int sel_rows(int n, const int32_t* pos, int ratio, int block_size) {
    const int rows = min(n * (block_size ? block_size : 1), (pos[0] + 1) / ratio);
    return block_size ? (rows + block_size - 1) / block_size : rows;
}

__device__ __forceinline__ SelState* sel_state(SelState* st, size_t stride, int tok_idx) {
    return reinterpret_cast<SelState*>(reinterpret_cast<char*>(st) + stride * (size_t) tok_idx);
}

// Parallel 1024-bin reverse suffix scan (1 thread per bin, blockDim.x == 1024).
__device__ __forceinline__ void pick_bin1024(const uint32_t* hist, int need, int* wsum,
                                             uint32_t& s_bin, int& s_need, int& s_cnt) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = (int) hist[tid];
    int above = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += y;
    }
    if (lane == 0) wsum[warp] = above;
    __syncthreads();
    int hi_warps = 0;
#pragma unroll
    for (int w = 0; w < 32; ++w) {
        if (w > warp) hi_warps += wsum[w];
    }
    const int above_b = above + hi_warps;
    const int strict_b = above_b - c;
    if (above_b >= need && strict_b < need) {
        s_bin = (uint32_t) tid;
        s_need = need - strict_b;
        s_cnt = c;
    }
    __syncthreads();
}

// Parallel 1024-bin reverse suffix scan with 256 threads (4 bins per thread).
__device__ __forceinline__ void pick_bin1024_t256(const uint32_t* hist, int need, int* wsum,
                                                  uint32_t& s_bin, int& s_need, int& s_cnt) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int b0 = tid * 4;
    const int c0 = (int) hist[b0], c1 = (int) hist[b0 + 1], c2 = (int) hist[b0 + 2], c3 = (int) hist[b0 + 3];
    const int sum4 = c0 + c1 + c2 + c3;
    int above = sum4;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += y;
    }
    if (lane == 0) wsum[warp] = above;
    __syncthreads();
    int hi_warps = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w > warp) hi_warps += wsum[w];
    }
    const int above_g = above + hi_warps;
    const int strict_g = above_g - sum4;
    if (above_g >= need && strict_g < need) {
        const int cs[4] = {c0, c1, c2, c3};
        int acc = strict_g;
        for (int j = 3; j >= 0; --j) {
            if (acc + cs[j] >= need) {
                s_bin = (uint32_t) (b0 + j);
                s_need = need - acc;
                s_cnt = cs[j];
                break;
            }
            acc += cs[j];
        }
    }
    __syncthreads();
}

// Stage 1 (1024 threads): finish small tokens in one block or clear SelState for multi-block selection.
__device__ void select_begin_stage(const float* s, int rows, int K, int32_t* __restrict__ out, int out_ld,
                                   int32_t* __restrict__ out_n, SelState* st) {
    if (rows <= kSelOneBlock) {
        topk_block_impl(s, rows, K, out, out_ld, out_n);
        if (threadIdx.x == 0) st->mode0 = kSelDone;
        return;
    }
    const int tid = threadIdx.x;
    reinterpret_cast<uint4*>(st->hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    st->hist2[tid] = 0u;
    st->hist3[tid] = 0u;
    if (tid == 0) {
        st->n_valid = 0u;
        st->gt_cnt = 0u;
        st->eq_cnt = 0u;
        st->thr_bin = 0u;
        st->prefix22 = 0u;
        st->need1 = K;
        st->need2 = K;
        st->all = 0;
        st->mode0 = kSelMulti;
        st->mode1 = kSelMulti;
        st->mode2 = kSelMulti;
    }
}

// Stage 2 (512 threads, read #1): coalesced float4 12-bit coarse histogram + valid count.
__device__ void select_hist12_stage(const float* s, int rows, int blk_x, int grid_x, SelState* st) {
    if (st->mode0 == kSelDone) return;
    __shared__ __align__(16) uint32_t sh[kSelBins];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    uint4* sh4 = reinterpret_cast<uint4*>(sh);
    sh4[tid] = make_uint4(0u, 0u, 0u, 0u);
    sh4[tid + kSelHistThreads] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    const int misalign = (int) ((((uintptr_t) s) >> 2) & 3u);
    const int head = min(rows, (4 - misalign) & 3);
    const int n4 = (rows - head) >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* s4 = reinterpret_cast<const float4*>(s + head);

    auto hist_add_warp = [&](bool valid, uint32_t bin) {
        const uint32_t key = valid ? bin : 0xffffffffu;
        const uint32_t m = __match_any_sync(0xffffffffu, key);
        if (valid && lane == (__ffs(m) - 1)) atomicAdd(&sh[bin], (uint32_t) __popc(m));
    };

    int local_valid = 0;
    if (blk_x == 0 && tid < head) {
        const float v = s[tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&sh[order_key(v) >> 20], 1u);
        }
    }
    for (int base = blk_x * kSelHistThreads; base < n4; base += grid_x * kSelHistThreads) {
        const int i4 = base + tid;
        const bool in_b = i4 < n4;
        const float4 fv = in_b ? s4[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok = in_b && (vals[q] > -INFINITY);
            if (ok) ++local_valid;
            hist_add_warp(ok, ok ? (order_key(vals[q]) >> 20) : 0u);
        }
    }
    if (blk_x == 0 && tid < (rows - tail_start)) {
        const float v = s[tail_start + tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&sh[order_key(v) >> 20], 1u);
        }
    }

    int lv = local_valid;
#pragma unroll
    for (int o = 16; o; o >>= 1) lv += __shfl_xor_sync(0xffffffffu, lv, o);
    if (lane == 0 && lv) atomicAdd(&st->n_valid, (uint32_t) lv);
    __syncthreads();

    for (int i = tid; i < kSelBins; i += kSelHistThreads) {
        const uint32_t c = sh[i];
        if (c) atomicAdd(&st->hist[i], c);
    }
}

// Warp-aggregated append of `idx` to `st->gt_ids` and optional `(key, idx)` to `st->eq_keys/eq_ids`.
__device__ __forceinline__ void emit_sel_warp(bool is_gt, bool is_eq, uint32_t key, int idx, bool collect_eq,
                                              int lane, uint32_t lane_lt, SelState* st, uint32_t* sh_next,
                                              int next_shift) {
    const uint32_t mg = __ballot_sync(0xffffffffu, is_gt);
    if (mg) {
        const int leader = __ffs(mg) - 1;
        uint32_t base_p = 0u;
        if (lane == leader) base_p = atomicAdd(&st->gt_cnt, (uint32_t) __popc(mg));
        base_p = __shfl_sync(0xffffffffu, base_p, leader);
        if (is_gt) {
            const uint32_t p = base_p + (uint32_t) __popc(mg & lane_lt);
            if (p < (uint32_t) kTopkMax) st->gt_ids[p] = idx;
        }
    }
    if (collect_eq) {
        const uint32_t me = __ballot_sync(0xffffffffu, is_eq);
        if (me) {
            const int leader = __ffs(me) - 1;
            uint32_t base_p = 0u;
            if (lane == leader) base_p = atomicAdd(&st->eq_cnt, (uint32_t) __popc(me));
            base_p = __shfl_sync(0xffffffffu, base_p, leader);
            if (is_eq) {
                const uint32_t p = base_p + (uint32_t) __popc(me & lane_lt);
                if (p < (uint32_t) kSelEqCap) {
                    st->eq_keys[p] = key;
                    st->eq_ids[p] = idx;
                }
            }
        }
    } else {
        const uint32_t b2 = is_eq ? ((key >> next_shift) & 1023u) : 0xffffffffu;
        const uint32_t m2 = __match_any_sync(0xffffffffu, b2);
        if (is_eq && lane == (__ffs(m2) - 1)) atomicAdd(&sh_next[b2], (uint32_t) __popc(m2));
    }
}

// Stage 3 (256 threads, read #2): pick 12-bit threshold bin; collect directly if bin_cnt <= kSelEqCap,
// otherwise emit strictly-above IDs and build the 10-bit refinement histogram (bits 19..10).
__device__ void select_collect1_stage(const float* s, int rows, int K, int blk_x, int grid_x, SelState* st) {
    if (st->mode0 == kSelDone) return;
    __shared__ __align__(16) uint32_t sh2[1024];
    __shared__ int wsum[8];
    __shared__ uint32_t s_thr_bin;
    __shared__ int s_need, s_bin_cnt;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nvalid = (int) st->n_valid;
    const bool all = nvalid <= K;
    if (tid == 0) { s_thr_bin = 0u; s_need = K; s_bin_cnt = 0; }
    __syncthreads();

    if (!all) {
        const int b0 = tid * 16;
        int sum16 = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) sum16 += (int) st->hist[b0 + j];
        int above = sum16;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, above, o);
            if (lane + o < 32) above += y;
        }
        if (lane == 0) wsum[warp] = above;
        __syncthreads();
        int hi_warps = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w > warp) hi_warps += wsum[w];
        const int above_g = above + hi_warps;
        const int strict_g = above_g - sum16;
        if (above_g >= K && strict_g < K) {
            int acc = strict_g;
            for (int j = 15; j >= 0; --j) {
                const int c = (int) st->hist[b0 + j];
                if (acc + c >= K) {
                    s_thr_bin = (uint32_t) (b0 + j);
                    s_need = K - acc;
                    s_bin_cnt = c;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t thr_bin = s_thr_bin;
    const bool fast = all || (s_bin_cnt <= kSelEqCap);
    if (blk_x == 0 && tid == 0) {
        st->thr_bin = thr_bin;
        st->need1 = s_need;
        st->all = all ? 1 : 0;
        st->mode1 = fast ? kSelFast : kSelPass2;
    }
    if (!fast) {
        reinterpret_cast<uint4*>(sh2)[tid] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
    }

    const int misalign = (int) ((((uintptr_t) s) >> 2) & 3u);
    const int head = min(rows, (4 - misalign) & 3);
    const int n4 = (rows - head) >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* s4 = reinterpret_cast<const float4*>(s + head);
    const uint32_t lane_lt = (1u << lane) - 1u;

    auto step = [&](bool valid, float v, int idx) {
        bool is_gt = false, is_eq = false;
        uint32_t key = 0u;
        if (valid && (v > -INFINITY)) {
            if (all) {
                is_gt = true;
            } else {
                key = order_key(v);
                const uint32_t bin = key >> 20;
                is_gt = bin > thr_bin;
                is_eq = bin == thr_bin;
            }
        }
        emit_sel_warp(is_gt, is_eq, key, idx, fast, lane, lane_lt, st, sh2, 10);
    };

    if (blk_x == 0 && head > 0) step(tid < head, tid < head ? s[tid] : -INFINITY, tid);
    for (int base = blk_x * kSelThreads; base < n4; base += grid_x * kSelThreads) {
        const int i4 = base + tid;
        const bool in_b = i4 < n4;
        const float4 fv = in_b ? s4[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const int idx0 = head + (i4 << 2);
        step(in_b, fv.x, idx0);
        step(in_b, fv.y, idx0 + 1);
        step(in_b, fv.z, idx0 + 2);
        step(in_b, fv.w, idx0 + 3);
    }
    if (blk_x == 0 && tail_start < rows) {
        const int rem = rows - tail_start;
        step(tid < rem, tid < rem ? s[tail_start + tid] : -INFINITY, tail_start + tid);
    }

    if (!fast) {
        __syncthreads();
        for (int i = tid; i < 1024; i += kSelThreads) {
            const uint32_t c = sh2[i];
            if (c) atomicAdd(&st->hist2[i], c);
        }
    }
}

// Stage 3b (256 threads, skipped immediately on kSelFast; read #3 only when a 12-bit bin exceeds kSelEqCap):
// pick 22-bit prefix from hist2[1024] and collect across all SMs, or build hist3[1024] for exact massive ties.
__device__ void select_collect2_stage(const float* s, int rows, int blk_x, int grid_x, SelState* st) {
    if (st->mode0 == kSelDone || st->mode1 != kSelPass2) return;
    __shared__ __align__(16) uint32_t sh3[1024];
    __shared__ int wsum[8];
    __shared__ uint32_t s_bin2;
    __shared__ int s_need2, s_cnt2;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const uint32_t thr_bin = st->thr_bin;
    const int need1 = st->need1;
    if (tid == 0) { s_bin2 = 0u; s_need2 = need1; s_cnt2 = 0; }
    __syncthreads();
    pick_bin1024_t256(st->hist2, need1, wsum, s_bin2, s_need2, s_cnt2);

    const uint32_t prefix22 = (thr_bin << 10) | s_bin2;
    const bool fast = s_cnt2 <= kSelEqCap;
    if (blk_x == 0 && tid == 0) {
        st->prefix22 = prefix22;
        st->need2 = s_need2;
        st->mode2 = fast ? kSelFast : kSelOverflow;
    }
    if (!fast) {
        reinterpret_cast<uint4*>(sh3)[tid] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
    }

    const int misalign = (int) ((((uintptr_t) s) >> 2) & 3u);
    const int head = min(rows, (4 - misalign) & 3);
    const int n4 = (rows - head) >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* s4 = reinterpret_cast<const float4*>(s + head);
    const uint32_t lane_lt = (1u << lane) - 1u;

    auto step = [&](bool valid, float v, int idx) {
        bool is_gt = false, is_eq = false;
        uint32_t key = 0u;
        if (valid && (v > -INFINITY)) {
            key = order_key(v);
            if ((key >> 20) == thr_bin) {
                const uint32_t p22 = key >> 10;
                is_gt = p22 > prefix22;
                is_eq = p22 == prefix22;
            }
        }
        emit_sel_warp(is_gt, is_eq, key, idx, fast, lane, lane_lt, st, sh3, 0);
    };

    if (blk_x == 0 && head > 0) step(tid < head, tid < head ? s[tid] : -INFINITY, tid);
    for (int base = blk_x * kSelThreads; base < n4; base += grid_x * kSelThreads) {
        const int i4 = base + tid;
        const bool in_b = i4 < n4;
        const float4 fv = in_b ? s4[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const int idx0 = head + (i4 << 2);
        step(in_b, fv.x, idx0);
        step(in_b, fv.y, idx0 + 1);
        step(in_b, fv.z, idx0 + 2);
        step(in_b, fv.w, idx0 + 3);
    }
    if (blk_x == 0 && tail_start < rows) {
        const int rem = rows - tail_start;
        step(tid < rem, tid < rem ? s[tail_start + tid] : -INFINITY, tail_start + tid);
    }

    if (!fast) {
        __syncthreads();
        for (int i = tid; i < 1024; i += kSelThreads) {
            const uint32_t c = sh3[i];
            if (c) atomicAdd(&st->hist3[i], c);
        }
    }
}

// Stage 4 (1024 threads): finalize winning IDs in smem and output ascending row IDs padded with -1.
__device__ void select_final_stage(const float* s, int rows, int32_t* __restrict__ out, int out_ld,
                                   int32_t* __restrict__ out_n, SelState* st) {
    if (st->mode0 == kSelDone) return;
    __shared__ int ids[kTopkMax];
    __shared__ uint32_t eq_keys[kTopkMax];
    __shared__ int eq_ids[kTopkMax];
    __shared__ uint32_t hist[1024];
    __shared__ int wsum[32];
    __shared__ uint32_t s_bin, s_thr;
    __shared__ int s_need, s_cnt, s_gt_cnt, s_tie_cnt, s_base;

    const int tid = threadIdx.x;
    const int gt_cnt = min((int) st->gt_cnt, kTopkMax);
    for (int i = tid; i < gt_cnt; i += kTopkThreads) ids[i] = st->gt_ids[i];
    if (tid == 0) {
        s_gt_cnt = gt_cnt;
        s_tie_cnt = 0;
        s_base = 0;
    }
    __syncthreads();

    int cnt = gt_cnt;
    if (!st->all) {
        const int final_mode = (st->mode1 == kSelPass2) ? st->mode2 : st->mode1;
        const int need = (st->mode1 == kSelPass2) ? st->need2 : st->need1;
        if (final_mode == kSelFast) {
            const int eq_cnt = min((int) st->eq_cnt, kSelEqCap);
            if (eq_cnt <= kTopkMax) {
                for (int i = tid; i < eq_cnt; i += kTopkThreads) {
                    eq_keys[i] = st->eq_keys[i];
                    eq_ids[i] = st->eq_ids[i];
                }
                __syncthreads();
                if (eq_cnt > need) {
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
                const int take = min(eq_cnt, need);
                for (int i = tid; i < take; i += kTopkThreads) ids[cnt + i] = eq_ids[i];
                cnt += take;
                __syncthreads();
            } else {
                const uint32_t thr_bin = st->thr_bin;
                hist[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < eq_cnt; i += kTopkThreads)
                    atomicAdd(&hist[(st->eq_keys[i] >> 10) & 1023u], 1u);
                __syncthreads();
                pick_bin1024(hist, need, wsum, s_bin, s_need, s_cnt);
                const uint32_t prefix20 = (thr_bin << 20) | (s_bin << 10);
                const int need2 = s_need;

                hist[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < eq_cnt; i += kTopkThreads) {
                    const uint32_t k = st->eq_keys[i];
                    if ((k >> 10) == (prefix20 >> 10)) atomicAdd(&hist[k & 1023u], 1u);
                }
                __syncthreads();
                pick_bin1024(hist, need2, wsum, s_bin, s_need, s_cnt);
                const uint32_t thr = prefix20 | s_bin;
                const int need_eq = s_need;
                const int tie_cnt = s_cnt;

                for (int i = tid; i < eq_cnt; i += kTopkThreads) {
                    const uint32_t k = st->eq_keys[i];
                    if (k > thr) {
                        const int p = atomicAdd(&s_gt_cnt, 1);
                        if (p < kTopkMax) ids[p] = st->eq_ids[i];
                    } else if (k == thr && tie_cnt <= kTopkMax) {
                        const int p = atomicAdd(&s_tie_cnt, 1);
                        if (p < kTopkMax) eq_ids[p] = st->eq_ids[i];
                    }
                }
                __syncthreads();
                cnt = s_gt_cnt;
                if (tie_cnt <= kTopkMax) {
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
                } else {
                    for (int i0 = 0; i0 < rows && s_base < need_eq; i0 += kTopkThreads) {
                        const int i = i0 + tid;
                        const bool eq = i < rows && (s[i] > -INFINITY) && order_key(s[i]) == thr;
                        int tot;
                        const int r = block_scan(eq ? 1 : 0, tot, wsum);
                        if (eq && s_base + r < need_eq) ids[cnt + s_base + r] = i;
                        __syncthreads();
                        if (tid == 0) s_base += min(tot, need_eq - s_base);
                        __syncthreads();
                    }
                    cnt += s_base;
                }
            }
        } else {
            // Exact massive-tie tail: hist3[1024] already holds the bottom 10 bits of prefix22.
            const uint32_t prefix22 = st->prefix22;
            const int prev_need = need;
            pick_bin1024(st->hist3, prev_need, wsum, s_bin, s_need, s_cnt);
            if (tid == 0) s_thr = (prefix22 << 10) | s_bin;
            __syncthreads();
            const uint32_t thr = s_thr;
            const int need_eq = s_need;
            const int gt_in_p22 = prev_need - need_eq;
            if (gt_in_p22 > 0) {
                for (int i0 = 0; i0 < rows; i0 += kTopkThreads) {
                    const int i = i0 + tid;
                    const bool ok = i < rows && (s[i] > -INFINITY) && (order_key(s[i]) >> 10) == prefix22 &&
                                    order_key(s[i]) > thr;
                    int tot;
                    const int r = block_scan(ok ? 1 : 0, tot, wsum);
                    if (ok) ids[s_gt_cnt + r] = i;
                    __syncthreads();
                    if (tid == 0) s_gt_cnt += tot;
                    __syncthreads();
                }
            }
            for (int i0 = 0; i0 < rows && s_base < need_eq; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool eq = i < rows && (s[i] > -INFINITY) && order_key(s[i]) == thr;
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

    // Bitonic sort ids[0..cnt) ascending by row index.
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

__global__ void __launch_bounds__(kTopkThreads) select_begin_kernel(const float* s, int n, int K,
                                                                    int32_t* __restrict__ out, int out_ld,
                                                                    int32_t* __restrict__ out_n,
                                                                    const int32_t* pos, int ratio,
                                                                    int block_size, SelState* st, size_t stride) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int rows = sel_rows(n, pos + t, ratio, block_size);
    select_begin_stage(s + (size_t) n * t, rows, K, out + (size_t) out_ld * t, out_ld, out_n + t,
                       sel_state(st, stride, t));
}

__global__ void __launch_bounds__(kSelHistThreads) select_hist12_kernel(const float* s, int n,
                                                                        const int32_t* pos, int ratio, int block_size,
                                                                        SelState* st, size_t stride) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int rows = sel_rows(n, pos + t, ratio, block_size);
    select_hist12_stage(s + (size_t) n * t, rows, blockIdx.x, gridDim.x, sel_state(st, stride, t));
}

__global__ void __launch_bounds__(kSelThreads) select_collect1_kernel(const float* s, int n, int K,
                                                                      const int32_t* pos, int ratio, int block_size,
                                                                      SelState* st, size_t stride) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int rows = sel_rows(n, pos + t, ratio, block_size);
    select_collect1_stage(s + (size_t) n * t, rows, K, blockIdx.x, gridDim.x, sel_state(st, stride, t));
}

__global__ void __launch_bounds__(kSelThreads) select_collect2_kernel(const float* s, int n,
                                                                      const int32_t* pos, int ratio, int block_size,
                                                                      SelState* st, size_t stride) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int rows = sel_rows(n, pos + t, ratio, block_size);
    select_collect2_stage(s + (size_t) n * t, rows, blockIdx.x, gridDim.x, sel_state(st, stride, t));
}

__global__ void __launch_bounds__(kTopkThreads) select_final_kernel(const float* s, int n, int32_t* __restrict__ out,
                                                                    int out_ld, int32_t* __restrict__ out_n,
                                                                    const int32_t* pos, int ratio, int block_size,
                                                                    SelState* st, size_t stride) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int rows = sel_rows(n, pos + t, ratio, block_size);
    select_final_stage(s + (size_t) n * t, rows, out + (size_t) out_ld * t, out_ld, out_n + t,
                       sel_state(st, stride, t));
}

}  // namespace
}  // namespace basalt::models::deepseek41
