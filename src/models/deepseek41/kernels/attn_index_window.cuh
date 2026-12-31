// src/models/deepseek41/kernels/attn_index_window.cuh - the window and compressor kernels of attn_index.cu: the bf16
// gemv, the cache-row writers, the window ring and the KV compressor with its index key.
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

#include "basalt/models/deepseek41/attn_index.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace basalt::models::deepseek41 {
namespace {

// ---- gemv -----------------------------------------------------------------------------------------------------

constexpr int kGemvWarps = 4;   // warps per block
constexpr int kGemvAhead = 4;   // weight chunks a lane loads before it sums them

// Stage: output `row` for `kTok` consecutive tokens starting at `t0`, one warp. Each loaded BF16 weight chunk is
// unpacked once and reused across the warp's tokens; lane l sums the 8-wide chunks l, l + 32, ... in order and the
// warp then sums the lanes, so every (row, token) pair is bitwise identical to single-token gemv_bf16_row.
template <int kTok>
__device__ __forceinline__ void gemv_bf16_row_multi(const uint16_t* __restrict__ w, const float* x, int in,
                                                    int out, int row, int t0, int nt, float* __restrict__ y) {
    constexpr int kAhead = kTok >= 4 ? 2 : kGemvAhead;
    const int lane = threadIdx.x & 31, n8 = in / 8;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) row * in);
    float acc[kTok];
#pragma unroll
    for (int dt = 0; dt < kTok; ++dt) acc[dt] = 0.f;
    for (int c0 = lane; c0 < n8; c0 += 32 * kAhead) {
        uint4 q[kAhead];
#pragma unroll
        for (int k = 0; k < kAhead; ++k) {
            const int c = c0 + 32 * k;
            if (c < n8) q[k] = wr[c];
        }
#pragma unroll
        for (int k = 0; k < kAhead; ++k) {
            const int c = c0 + 32 * k;
            if (c >= n8) break;
            const uint32_t u[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2 * i] = __uint_as_float(u[i] << 16);
                wf[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
#pragma unroll
            for (int dt = 0; dt < kTok; ++dt) {
                if (dt < nt) {
                    const float* xt = x + (size_t) (t0 + dt) * in + c * 8;
                    const float4 a = *reinterpret_cast<const float4*>(xt);
                    const float4 b = *reinterpret_cast<const float4*>(xt + 4);
                    acc[dt] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x +
                               wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
                }
            }
        }
    }
#pragma unroll
    for (int dt = 0; dt < kTok; ++dt) {
        if (dt < nt) {
            const float s = warp_sum(acc[dt]);
            if (lane == 0) y[(size_t) (t0 + dt) * out + row] = s;
        }
    }
}

// A warp per (output row, token chunk of up to kTok): weight rows are read once per chunk in registers.
template <int kTok>
__global__ void __launch_bounds__(32 * kGemvWarps)
gemv_bf16_kernel(const uint16_t* __restrict__ w, const float* x, int n_tokens, int in, int out,
                 float* __restrict__ y) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int n_chunks = (n_tokens + kTok - 1) / kTok;
    const int g = blockIdx.x * kGemvWarps + (threadIdx.x >> 5);
    const int row = g / n_chunks;
    if (row >= out) return;
    const int t0 = (g - row * n_chunks) * kTok;
    gemv_bf16_row_multi<kTok>(w, x, in, out, row, t0, min(kTok, n_tokens - t0), y);
}

inline cudaStream_t as_stream(void* s) { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- cache rows -----------------------------------------------------------------------------------------------

// Value c of row r in the cache format: packed (a full warp per group, cache_rows.cuh) or fp16 as it is.
__device__ __forceinline__ void put_win(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (packed) rows::put_fp8(o, c, kLatent, rows0 + r * kWinRowBytes);
    else reinterpret_cast<__half*>(rows0)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_comp(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (packed) rows::put_fp4(o, c, kLatent, rows0 + r * kCompRowBytes);
    else reinterpret_cast<__half*>(rows0)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_idx(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (!packed) {
        reinterpret_cast<__half*>(rows0)[r * kIdxDim + c] = __float2half(o);
        return;
    }
    uint8_t* dst = rows0 + r * kIdxRowBytes;
    rows::put_fp4p(o, c, kIdxDim, dst);
    if (c < kIdxRowBytes - kIdxDim / 2 - kIdxDim / 32) dst[kIdxDim / 2 + kIdxDim / 32 + c] = 0;   // the padding
}

// ---- window ring ----------------------------------------------------------------------------------------------

__device__ __forceinline__ void kv_window_row(const float* raw, const float* __restrict__ norm_w,
                                              int32_t p, float eps, const float* __restrict__ freq,
                                              float* __restrict__ kv_out, uint8_t* __restrict__ ring, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int c = threadIdx.x;
    const float v = raw[c];
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int pair = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * pair], x1 = sh[kLatent - kRopeDim + 2 * pair + 1];
        rotate_pair(x0, x1, (float) p, freq[pair]);
        o = (c & 1) ? x1 : x0;
    }
    if (kv_out) kv_out[c] = o;
    put_win(o, c, ring, (size_t) (p % kWindowSlots), packed);
}

__global__ void kv_window_kernel(const float* raw, const float* __restrict__ norm_w,
                                 const int32_t* pos, float eps, const float* __restrict__ freq,
                                 float* __restrict__ kv_out, uint8_t* __restrict__ ring, bool packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x;
    kv_window_row(raw + (size_t) t * kLatent, norm_w, pos[t], eps, freq,
                  kv_out ? kv_out + (size_t) t * kLatent : nullptr, ring, packed);
}

__global__ void kv_window_batch_kernel(const float* raw, const float* __restrict__ norm_w,
                                       const int32_t* pos, float eps, const float* __restrict__ freq,
                                       KvWindowBatch batch, bool packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x;
    kv_window_row(raw + (size_t) t * kLatent, norm_w, pos[t], eps, freq, nullptr, batch.ring[batch.row_seg[t]], packed);
}

__global__ void kv_window_batch_dev_kernel(const float* raw, const float* __restrict__ norm_w,
                                           const int32_t* pos, float eps, const float* __restrict__ freq,
                                           void* const* layer_rings, const uint8_t* row_seg, bool packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x;
    kv_window_row(raw + (size_t) t * kLatent, norm_w, pos[t], eps, freq, nullptr,
                  static_cast<uint8_t*>(layer_rings[row_seg[t]]), packed);
}

// ---- compressor -----------------------------------------------------------------------------------------------

// One block, 512 threads (a channel each); tokens run in order so a group closed inside the call sees the rows of
// the call and of earlier calls alike.
__global__ void compress_kernel(const float* ckv, const float* csc,
                                const int32_t* pos, int n_tokens, int ratio, float eps,
                                const float* __restrict__ norm_w, const float* __restrict__ freq,
                                float* state_kv, float* state_score,
                                uint8_t* __restrict__ comp_kv, float* __restrict__ comp_pre,
                                int32_t* __restrict__ row_of, bool packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int c = threadIdx.x;
    float kv[2], sc[2];
    kv[0] = state_kv[c];
    sc[0] = state_score[c];
    kv[1] = ratio > 1 ? state_kv[kLatent + c] : 0.f;
    sc[1] = ratio > 1 ? state_score[kLatent + c] : 0.f;
    for (int t = 0; t < n_tokens; ++t) {
        const int p = pos[t];
        const int slot = p % ratio;
        const float nkv = ckv[(size_t) t * kLatent + c];
        const float nsc = csc ? csc[(size_t) t * kLatent + c] : 0.f;
        if (slot == 0) { kv[0] = nkv; sc[0] = nsc; } else { kv[1] = nkv; sc[1] = nsc; }
        const bool close = (p + 1) % ratio == 0;
        if (c == 0) row_of[t] = close ? p / ratio : kNoRow;
        if (!close) continue;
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
        comp_pre[(size_t) t * kLatent + c] = y;
        sh[c] = y;
        __syncthreads();
        float o = y;
        if (c >= kLatent - kRopeDim) {
            const int pr = (c - (kLatent - kRopeDim)) >> 1;
            float x0 = sh[kLatent - kRopeDim + 2 * pr], x1 = sh[kLatent - kRopeDim + 2 * pr + 1];
            rotate_pair(x0, x1, (float) (p + 1 - ratio), freq[pr]);
            o = (c & 1) ? x1 : x0;
        }
        put_comp(o, c, comp_kv, (size_t) (p / ratio), packed);
        __syncthreads();
    }
    state_kv[c] = kv[0];
    state_score[c] = sc[0];
    if (ratio > 1) {
        state_kv[kLatent + c] = kv[1];
        state_score[kLatent + c] = sc[1];
    }
}

constexpr int kKeyBlocks = 8;                     // a cluster per token
constexpr int kKeyRows = kIdxDim / kKeyBlocks;     // rows of the key per block, a warp each

// Stage: row `o` of the key's projection, one warp; lane l sums the inputs l, l + 32, ... in order.
__device__ __forceinline__ float index_key_row(const uint16_t* __restrict__ w, const float* x, int o) {
    const int lane = threadIdx.x & 31;
    uint16_t q[kLatent / 32];
#pragma unroll
    for (int k = 0; k < kLatent / 32; ++k) q[k] = w[(size_t) o * kLatent + lane + 32 * k];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < kLatent / 32; ++k) acc += bf16_to_f32(q[k]) * x[lane + 32 * k];
    return warp_sum(acc);
}

// Index key of a closed group: rms_norm(w_idx_k . comp) * norm_w, rotated at the group's first position. On sm_90+,
// a cluster of kKeyBlocks blocks per token splits the projection's rows; on sm_86, a single block per token loops over
// the kKeyBlocks slices with the exact same per-row warp reduction order.
#if BASALT_CUDA_CC >= 90 && !defined(BASALT_PEER_TURING)
__global__ void __cluster_dims__(kKeyBlocks, 1, 1) __launch_bounds__(32 * kKeyRows)
#else
__global__ void __launch_bounds__(32 * kKeyRows)
#endif
index_key_kernel(const float* comp_pre, const int32_t* row_of,
                 const int32_t* pos, int ratio, float eps,
                 const uint16_t* __restrict__ w, const float* __restrict__ norm_w,
                 const float* __restrict__ freq, uint8_t* __restrict__ comp_ik, bool packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int row = row_of[t];
    if (row < 0) return;   // the whole cluster (or block): it is one token's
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
    if (rank == 0 && threadIdx.x < kIdxDim) y[threadIdx.x] = cl.map_shared_rank(part, threadIdx.x / kKeyRows)[threadIdx.x % kKeyRows];
    cl.sync();   // the other blocks' rows are read: they may go
    if (rank != 0) return;
#else
    for (int b = 0; b < kKeyBlocks; ++b) {
        const float p = index_key_row(w, x, b * kKeyRows + warp);
        if ((threadIdx.x & 31) == 0) y[b * kKeyRows + warp] = p;
    }
    __syncthreads();
#endif
    const float v = threadIdx.x < kIdxDim ? y[threadIdx.x] : 0.f;
    const float ss = block_sum(v * v, red);   // the threads past the key add zeros
    const float r = 1.0f / sqrtf(ss / kIdxDim + eps);
    if (threadIdx.x < kIdxDim) y[threadIdx.x] = v * r * norm_w[threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kIdxDim) {
        const int c = threadIdx.x;
        float o = y[c];
        if (c >= kIdxDim - kRopeDim) {
            const int p = (c - (kIdxDim - kRopeDim)) >> 1;
            float x0 = y[kIdxDim - kRopeDim + 2 * p], x1 = y[kIdxDim - kRopeDim + 2 * p + 1];
            rotate_pair(x0, x1, (float) (pos[t] + 1 - ratio), freq[p]);
            o = (c & 1) ? x1 : x0;
        }
        put_idx(o, c, comp_ik, (size_t) row, packed);
    }
}

}  // namespace
}  // namespace basalt::models::deepseek41
