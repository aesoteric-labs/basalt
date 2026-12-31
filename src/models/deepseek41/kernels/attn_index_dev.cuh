// src/models/deepseek41/kernels/attn_index_dev.cuh - graph-capturable device-indirect multi-segment KV compressor,
// index-key writer, and sparse indexer kernels for attn_index.cu.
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
#include "attn_index_select.cuh"
#include "attn_index_topk.cuh"
#include "attn_index_window.cuh"

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

// Device-indirect batched KV compressor: one block per row across ragged segments.
// Segments with seg_nr[s] == 1 update seg_state_kv/score immediately (matching compress_kernel); segments with
// seg_nr[s] > 1 leave carried state untouched and save ckv/csc into seg_cws[s] at row_local[r] so
// compress_window_commit folds accepted prefixes identically to compress_window.
__global__ void compress_batch_dev_kernel(const float* ckv, const float* csc, const int32_t* qpos, int ratio,
                                          float eps, const float* __restrict__ norm_w,
                                          const float* __restrict__ freq, const uint8_t* row_seg,
                                          const uint8_t* row_local, const uint8_t* seg_nr,
                                          float* const* seg_state_kv, float* const* seg_state_score,
                                          void* const* seg_comp_kv, void* const* seg_cws, float* comp_pre,
                                          int32_t* row_of, bool packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int r = blockIdx.x, c = threadIdx.x;
    const int seg = row_seg[r];
    const int loc = row_local[r];
    const int nr = seg_nr[seg];
    const int p = qpos[r];
    const float cur_kv = ckv[(size_t) r * kLatent + c];
    const float cur_sc = csc ? csc[(size_t) r * kLatent + c] : 0.f;
    if (nr > 1 && seg_cws != nullptr) {
        float* scws = static_cast<float*>(seg_cws[seg]);
        if (scws != nullptr) {
            scws[(size_t) loc * kLatent + c] = cur_kv;
            if (ratio > 1 && csc) scws[(size_t) (kMaxT + loc) * kLatent + c] = cur_sc;
        }
    }
    const bool close = (p + 1) % ratio == 0;
    if (c == 0) row_of[r] = close ? (p / ratio) : kNoRow;
    if (close) {
        float* st_kv = seg_state_kv[seg];
        float* st_sc = seg_state_score[seg];
        float kv[2] = {0.f, 0.f}, sc[2] = {0.f, 0.f};
        for (int j = 0; j < ratio; ++j) {
            const int back = ratio - 1 - j;
            if (loc - back >= 0) {
                const int rs = r - back;
                kv[j] = ckv[(size_t) rs * kLatent + c];
                sc[j] = csc ? csc[(size_t) rs * kLatent + c] : 0.f;
            } else {
                kv[j] = st_kv[j * kLatent + c];
                sc[j] = st_sc[j * kLatent + c];
            }
        }
        float m = sc[0];
        if (ratio > 1) m = fmaxf(m, sc[1]);
        float den = 0.f, num = 0.f;
        for (int j = 0; j < ratio; ++j) {
            const float e = expf(sc[j] - m);
            den += e;
            num += kv[j] * e;
        }
        const float comp = num / den;
        const float ss = block_sum(comp * comp, red);
        const float y = comp * (1.0f / sqrtf(ss / kLatent + eps)) * norm_w[c];
        comp_pre[(size_t) r * kLatent + c] = y;
        sh[c] = y;
        __syncthreads();
        float o = y;
        if (c >= kLatent - kRopeDim) {
            const int pr = (c - (kLatent - kRopeDim)) >> 1;
            float x0 = sh[kLatent - kRopeDim + 2 * pr], x1 = sh[kLatent - kRopeDim + 2 * pr + 1];
            rotate_pair(x0, x1, (float) (p + 1 - ratio), freq[pr]);
            o = (c & 1) ? x1 : x0;
        }
        put_comp(o, c, static_cast<uint8_t*>(seg_comp_kv[seg]), (size_t) (p / ratio), packed);
    }
    if (nr == 1) {
        const int slot = p % ratio;
        seg_state_kv[seg][slot * kLatent + c] = cur_kv;
        seg_state_score[seg][slot * kLatent + c] = cur_sc;
    }
}

// Device-indirect batched index-key writer: identical arithmetic to index_key_kernel, routing each closed row to its
// segment's comp_ik buffer via seg_comp_ik[row_seg[t]].
#if BASALT_CUDA_CC >= 90 && !defined(BASALT_PEER_TURING)
__global__ void __cluster_dims__(kKeyBlocks, 1, 1) __launch_bounds__(32 * kKeyRows)
#else
__global__ void __launch_bounds__(32 * kKeyRows)
#endif
index_key_batch_dev_kernel(const float* comp_pre, const int32_t* row_of, const int32_t* qpos, int ratio, float eps,
                           const uint16_t* __restrict__ w, const float* __restrict__ norm_w,
                           const float* __restrict__ freq, const uint8_t* row_seg, void* const* seg_comp_ik,
                           bool packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int row = row_of[t];
    if (row < 0) return;
    uint8_t* comp_ik = static_cast<uint8_t*>(seg_comp_ik[row_seg[t]]);
    if (comp_ik == nullptr) return;
    __shared__ float x[kLatent];
    __shared__ float y[kIdxDim];
    __shared__ float red[32];
    for (int i = threadIdx.x; i < kLatent; i += blockDim.x) x[i] = comp_pre[(size_t) t * kLatent + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
#if BASALT_CUDA_CC >= 90 && !defined(BASALT_PEER_TURING)
    cg::cluster_group cl = cg::this_cluster();
    const int rank = (int) cl.block_rank();
    __shared__ float part[kKeyRows];
    const float p = index_key_row(w, x, rank * kKeyRows + warp);
    if ((threadIdx.x & 31) == 0) part[warp] = p;
    cl.sync();
    if (rank == 0 && threadIdx.x < kIdxDim)
        y[threadIdx.x] = cl.map_shared_rank(part, threadIdx.x / kKeyRows)[threadIdx.x % kKeyRows];
    cl.sync();
    if (rank != 0) return;
#else
    for (int b = 0; b < kKeyBlocks; ++b) {
        const float p = index_key_row(w, x, b * kKeyRows + warp);
        if ((threadIdx.x & 31) == 0) y[b * kKeyRows + warp] = p;
    }
    __syncthreads();
#endif
    const float v = threadIdx.x < kIdxDim ? y[threadIdx.x] : 0.f;
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kIdxDim + eps);
    if (threadIdx.x < kIdxDim) y[threadIdx.x] = v * r * norm_w[threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kIdxDim) {
        const int c = threadIdx.x;
        float o = y[c];
        if (c >= kIdxDim - kRopeDim) {
            const int pr = (c - (kIdxDim - kRopeDim)) >> 1;
            float x0 = y[kIdxDim - kRopeDim + 2 * pr], x1 = y[kIdxDim - kRopeDim + 2 * pr + 1];
            rotate_pair(x0, x1, (float) (qpos[t] + 1 - ratio), freq[pr]);
            o = (c & 1) ? x1 : x0;
        }
        put_idx(o, c, comp_ik, (size_t) row, packed);
    }
}

// Device-indirect MXFP4 tensor-core scorer for Full, Level-1 (cand_ids == nullptr), and Level-2 (cand_ids != nullptr)
// over row tile [r0, r0 + gridDim.y). Bitwise identical per row to idx_score_l2_tc_kernel.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
__global__ void __launch_bounds__(kL2Threads, 3)
#else
__global__ void __launch_bounds__(kL2Threads, 6)
#endif
idx_score_l2_tc_dev_kernel(const float* iq, const float* iw, const int32_t* qpos, const void* const* seg_comp_ik,
                           const uint8_t* row_seg, int r0, int n_comp, int score_ld, int ratio, int block_size,
                           const int32_t* cand_ids, const int32_t* cand_n, float w_scale, const uint8_t* row_dense,
                           float* __restrict__ scores) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = r0 + (int) blockIdx.y;
    if (row_dense && row_dense[t]) return;
    extern __shared__ __align__(128) unsigned char l2_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(l2_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);
    uint16_t* Bs_bf16 = reinterpret_cast<uint16_t*>(part + (size_t) 2 * kTcRows);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int half = warp & 1;
    const int n_half = warp >> 1;

    const int nv = min(n_comp, (qpos[t] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_ids ? cand_n[t] : n_blk;
    const bool all_blks = !cand_ids || cn >= n_blk;
    const int n_cand = all_blks ? min(nv, score_ld) : min(score_ld, cn * block_size);
    if ((int) blockIdx.x * kTcRows >= n_cand) return;

    const uint8_t* ik = static_cast<const uint8_t*>(seg_comp_ik[row_seg[t]]);
    const int32_t* cids = cand_ids ? cand_ids + (size_t) t * kMaxCandBlocks : nullptr;
    QueryMxfp4 q;
    load_q_mxfp4(iq, t, half, true, q);
    const float w0 = iw[t * kIdxHeads + half * 16 + group] * w_scale;
    const float w1 = iw[t * kIdxHeads + half * 16 + group + 8] * w_scale;
    float* out_row = scores + (size_t) blockIdx.y * score_ld;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kL2Threads - 1) / kL2Threads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kL2Threads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int ci = tile_base + r;
                int j = -1;
                if (ci < n_cand) j = all_blks ? ci : (cids[ci / block_size] * block_size + (ci % block_size));
                const bool ok = (j >= 0 && j < nv);
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kTcRows; base < n_cand; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_cand) load_b(nxt, next_base);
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
        if (half == 1) {
            const int jj = n_base + lane;
            const int ci = base + jj;
            if (ci < n_cand) {
                const int j = all_blks ? ci : (cids[ci / block_size] * block_size + (ci % block_size));
                out_row[ci] = (j >= 0 && j < nv) ? (part[jj] + part[kTcRows + jj]) : -INFINITY;
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Level-2 compact top-k over row tile [r0, r0 + gridDim.x).
__global__ void __launch_bounds__(kTopkThreads)
topk_l2_dev_kernel(const float* scores, int n_comp, int score_ld, int K, int32_t* __restrict__ out, int out_ld,
                   int32_t* __restrict__ out_n, const int32_t* qpos, int r0, int ratio, int block_size,
                   const int32_t* cand_ids, const int32_t* cand_n, const uint8_t* row_dense) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int loc = (int) blockIdx.x;
    const int t = r0 + loc;
    if (row_dense && row_dense[t]) return;
    const int nv = min(n_comp, (qpos[t] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_n[t];
    const bool all_blks = cn >= n_blk;
    const int n_rows = all_blks ? min(nv, score_ld) : min(score_ld, cn * block_size);
    const float* s = scores + (size_t) loc * score_ld;
    topk_block_impl(s, n_rows, K, out + (size_t) t * out_ld, out_ld, out_n + t,
                    all_blks ? nullptr : (cand_ids + (size_t) t * kMaxCandBlocks), block_size);
}

// Per-row Level-1 block maximum over row tile [0, gridDim.y) with independent per-row positions.
__global__ void block_max_dev_kernel(const float* scores, const int32_t* pos, int n_comp, int n_blk, int ratio,
                                     int block_size, const uint8_t* row_dense, int r0, float* __restrict__ bscore) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = (int) blockIdx.y;
    if (row_dense && row_dense[r0 + t]) return;
    const int nv = min(n_comp, (pos[t] + 1) / ratio);
    const int n_eff_blk = (nv + block_size - 1) / block_size;
    const int newest_blk = nv > 0 ? (nv - 1) / block_size : -1;
    const float* sc = scores + (size_t) t * n_comp;
    float* bs = bscore + (size_t) t * n_blk;
    const int stride = gridDim.x * blockDim.x;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < n_eff_blk; b += stride) {
        float m = -INFINITY;
        for (int j = b * block_size; j < min(nv, (b + 1) * block_size); ++j) m = fmaxf(m, sc[j]);
        if (b == newest_blk) m += 1e30f;
        bs[b] = m;
    }
}

// Per-row single-block top-k: each block t uses its own pos[t] via sel_rows so segments at unrelated positions
// never read uninitialized tail scores.
__global__ void __launch_bounds__(kTopkThreads)
topk_per_row_kernel(const float* scores, int n, int K, int32_t* __restrict__ out, int out_ld,
                    int32_t* __restrict__ out_n, const int32_t* pos, int ratio, int block_size,
                    const uint8_t* row_dense, int r0) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = (int) blockIdx.x;
    if (row_dense && row_dense[r0 + t]) return;
    const int rows = sel_rows(n, pos + t, ratio, block_size);
    topk_block(scores + (size_t) t * n, rows, K, out + (size_t) t * out_ld, out_ld, out_n + t);
}

// Device-indirect copy of indexer top-k selections into per-segment DFly2 tap buffers when non-null.
__global__ void copy_dfly_sel_dev_kernel(const int32_t* out_ids, const uint8_t* row_seg, const uint8_t* row_local,
                                         int32_t* const* seg_dfly_sel) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = (int) blockIdx.x;
    int32_t* dst_base = seg_dfly_sel[row_seg[r]];
    if (dst_base == nullptr) return;
    int32_t* dst = dst_base + (size_t) row_local[r] * kTopK;
    const int32_t* src = out_ids + (size_t) r * kTopK;
    for (int i = threadIdx.x; i < kTopK; i += blockDim.x) dst[i] = src[i];
}

}  // namespace
}  // namespace basalt::models::deepseek41

#include "attn_index_dev_group.cuh"
