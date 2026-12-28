// src/models/deepseek41/kernels/attn_index_dense.cuh - dense-step indexer bypass helpers and kernels for
// attn_index.cu (when active visible rows <= kTopK, every visible/candidate row is attended without scoring).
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

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kDenseThreads = kTopK;  // 512 threads: 1 thread per output top-k slot

// Host-built descriptor for eager dense-step bypass in indexer_rank_batch.
struct DenseBatchDesc {
    int32_t row_n_comp[kMaxRows];
    uint8_t row_dense[kMaxRows];
};
static_assert(sizeof(DenseBatchDesc) <= 512, "DenseBatchDesc fits comfortably in kernel params");

// Write exact dense-bypass outputs for one row using kDenseThreads (512) threads.
// mode: 0 = Full, 1 = Level1, 2 = Level2.
__device__ __forceinline__ void dense_bypass_write_row(int mode, int n_comp, int score_ld, int pos, int ratio,
                                                       int block_size, int32_t* __restrict__ out_ids,
                                                       int32_t* __restrict__ out_n, int32_t* cand_ids,
                                                       int32_t* cand_n) {
    const int tid = threadIdx.x;
    const int nv = max(0, min(n_comp, (pos + 1) / ratio));
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = (mode == 2 && cand_n) ? *cand_n : n_blk;
    const bool is_l2_sub = (mode == 2) && cand_ids != nullptr && (cn < n_blk);

    if (!is_l2_sub) {
        const int eff_nv = (mode == 2 && score_ld > 0) ? min(nv, score_ld) : nv;
        out_ids[tid] = (tid < eff_nv) ? tid : -1;
        if (tid == 0) *out_n = eff_nv;
        if (mode == 1 && cand_ids && cand_n) {
            const int n_eff_blk = (nv + block_size - 1) / block_size;
            for (int b = tid; b < kMaxCandBlocks; b += kDenseThreads) cand_ids[b] = (b < n_eff_blk) ? b : -1;
            if (tid == 0) *cand_n = n_eff_blk;
        }
        return;
    }

    __shared__ int s_ids[kTopK];
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const int max_ci = min(score_ld, max(0, cn) * block_size);
    for (int ci = tid; ci < max_ci; ci += kDenseThreads) {
        const int b = cand_ids[ci / block_size];
        const int j = b * block_size + (ci % block_size);
        if (b >= 0 && j >= 0 && j < nv) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < kTopK) s_ids[p] = j;
        }
    }
    __syncthreads();

    const int cnt = min(s_cnt, kTopK);
    int N = 1;
    while (N < cnt) N <<= 1;
    for (int i = cnt + tid; i < N; i += kDenseThreads) s_ids[i] = INT32_MAX;
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < N) {
                const int ix = tid ^ j;
                if (ix > tid) {
                    const bool up = (tid & k) == 0;
                    const int a = s_ids[tid], b = s_ids[ix];
                    if ((a > b) == up) { s_ids[tid] = b; s_ids[ix] = a; }
                }
            }
            __syncthreads();
        }
    }
    out_ids[tid] = (tid < cnt) ? s_ids[tid] : -1;
    if (tid == 0) *out_n = cnt;
}

__global__ void __launch_bounds__(kDenseThreads)
dense_bypass_single_kernel(int mode, int n_comp, int score_ld, const int32_t* pos, int ratio, int block_size,
                           int32_t* __restrict__ out_ids, int32_t* __restrict__ out_n, int32_t* cand_ids,
                           int32_t* cand_n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = (int) blockIdx.x;
    dense_bypass_write_row(mode, n_comp, score_ld, pos[t], ratio, block_size, out_ids + (size_t) t * kTopK, out_n + t,
                           cand_ids ? (cand_ids + (size_t) t * kMaxCandBlocks) : nullptr,
                           cand_n ? (cand_n + t) : nullptr);
}

__global__ void __launch_bounds__(kDenseThreads)
dense_bypass_prefill_kernel(int mode, int n_comp, int score_ld, const int32_t* pos, int ratio, int block_size,
                            int32_t* __restrict__ out_ids, int32_t* __restrict__ out_n, int32_t* cand_ids,
                            int32_t* cand_n) {
    const int t = (int) blockIdx.x;
    dense_bypass_write_row(mode, n_comp, score_ld, pos[t], ratio, block_size, out_ids + (size_t) t * kTopK, out_n + t,
                           cand_ids ? (cand_ids + (size_t) t * kMaxCandBlocks) : nullptr,
                           cand_n ? (cand_n + t) : nullptr);
}

__global__ void __launch_bounds__(kDenseThreads)
dense_bypass_batch_kernel(int mode, int cand_cap, const int32_t* qpos, int ratio, int block_size,
                          int32_t* __restrict__ out_ids, int32_t* __restrict__ out_n, int32_t* cand_ids,
                          int32_t* cand_n, DenseBatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = (int) blockIdx.x;
    if (!desc.row_dense[r]) return;
    const int n_comp = desc.row_n_comp[r];
    const int score_ld = (mode == 2) ? min(n_comp, cand_cap * block_size) : n_comp;
    dense_bypass_write_row(mode, n_comp, score_ld, qpos[r], ratio, block_size, out_ids + (size_t) r * kTopK, out_n + r,
                           cand_ids ? (cand_ids + (size_t) r * kMaxCandBlocks) : nullptr,
                           cand_n ? (cand_n + r) : nullptr);
}

}  // namespace
}  // namespace basalt::models::deepseek41
