// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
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
// DeepSeek-V4.1 wo_a for decode: all 8 groups (and every token) of the block-diagonal projection in one launch.
// Each output row runs the arithmetic of native_q5_k_mmvq / native_q6_k_mmvq / native_q8_0_mmvq with one column
// (same q8_1 activation, same per-block order, same cross-warp and shuffle reduction), so the results are bitwise equal.
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::deepseek41 {
namespace {

constexpr int QK = 256;
constexpr int WARP = 32;
constexpr int WARPS = 4;
constexpr int Q5_VDR = 2;
constexpr int Q5_QI = 32;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(Q5KBlock) == 176 && sizeof(Q6KBlock) == 210 && sizeof(Q81Block) == 36 && sizeof(Q80Block) == 34);

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = DP4A(v0i, u[2 * i], DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i], DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}


// Exact pinned native_small_q80_kernel arithmetic: two DP4A in word order, then d0 * d1 * sumi.
__device__ __forceinline__ float q8_q8_dot(const Q80Block* __restrict__ w, const Q81Block* x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) sumi = DP4A(load_int_b2(w->qs, iqs + i), reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

struct Q5Fmt {
    using Block = Q5KBlock;
    static constexpr int kElems = QK;
    static constexpr int kBlocksPerIter = Q5_VDR * WARPS * WARP / Q5_QI;
    static __device__ __forceinline__ int kqs(int tid) { return Q5_VDR * (tid % (Q5_QI / Q5_VDR)); }
    static __device__ __forceinline__ int kbx0(int tid) { return tid / (Q5_QI / Q5_VDR); }
    static __device__ __forceinline__ float dot(const Block* w, const Q81Block* x, int iqs) { return q5_q8_dot(w, x, iqs); }
};
struct Q6Fmt {
    using Block = Q6KBlock;
    static constexpr int kElems = QK;
    static constexpr int kBlocksPerIter = WARPS * WARP / 32;
    static __device__ __forceinline__ int kqs(int tid) { return tid % 32; }
    static __device__ __forceinline__ int kbx0(int tid) { return tid / 32; }
    static __device__ __forceinline__ float dot(const Block* w, const Q81Block* x, int iqs) { return q6_q8_dot(w, x, iqs); }
};
// native_small_q80_kernel's mapping (QI 8, two words per thread): its blocks are not 4-byte aligned.
struct Q8Fmt {
    using Block = Q80Block;
    static constexpr int kElems = 32;
    static constexpr int kBlocksPerIter = 2 * WARPS * WARP / 8;
    static __device__ __forceinline__ int kqs(int tid) { return 2 * (tid % 4); }
    static __device__ __forceinline__ int kbx0(int tid) { return tid / 4; }
    static __device__ __forceinline__ float dot(const Block* w, const Q81Block* x, int iqs) { return q8_q8_dot(w, x, iqs); }
};

// grid (rows / 32, groups); block 512 (4 warp-groups x 4 warps x 32 lanes): 32 consecutive output rows of one group
// for all NT tokens, each warp-group computing 8 rows in exact native_mmvq order. Fuses Q8_1 quantization directly
// over the 32-row block when `y_q8 != nullptr`, matching native_quantize_q8_1 bit for bit.
template <typename F, int NT>
__global__ void __launch_bounds__(4 * WARPS * WARP, 1)
wo_a_grouped_tokens_kernel(const typename F::Block* __restrict__ w, const Q81Block* x, float* __restrict__ y,
                           kernels::Q81Fm* __restrict__ y_q8) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    constexpr int kGroupIn = kAttnGroupIn;
    constexpr int blocks_per_row = kGroupIn / F::kElems;
    constexpr int kRowGroups = 4;
    constexpr int kRowsPerRg = 32 / kRowGroups;   // 8
    const int tid = int(threadIdx.x);
    const int rg = tid >> 7;                      // 0..3
    const int local_tid = tid & 127;              // 0..127 (matches WARP * wy + lx)
    const int wy = local_tid >> 5;                // 0..3
    const int lx = local_tid & 31;                // 0..31
    const int row0 = int(blockIdx.x) * 32;
    const int g = int(blockIdx.y);
    const typename F::Block* wg = w + (size_t) g * kAttnOutRank * blocks_per_row;
    __shared__ float partial[kRowGroups][WARPS - 1][NT][WARP];
    __shared__ float s_out[NT][32];
    for (int s = 0; s < kRowsPerRg; ++s) {
        const int r_in_blk = rg * kRowsPerRg + s;
        const int row = row0 + r_in_blk;
        float tmp[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) tmp[t] = 0.0f;
        for (int kbx = F::kbx0(local_tid); kbx < blocks_per_row; kbx += F::kBlocksPerIter) {
            const typename F::Block* wb = wg + (size_t) row * blocks_per_row + kbx;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                tmp[t] += F::dot(wb, x + (size_t) (t * kAttnGroups + g) * (kGroupIn / 32) + kbx * (F::kElems / 32),
                                 F::kqs(local_tid));
        }
        if (wy > 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) partial[rg][wy - 1][t][lx] = tmp[t];
        }
        __syncthreads();
        if (wy == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[t] += partial[rg][l][t][lx];
                tmp[t] = warp_sum(tmp[t]);
                if (lx == 0) s_out[t][r_in_blk] = tmp[t];
            }
        }
        __syncthreads();
    }
    const int wp = tid >> 5;
    const int lane = tid & 31;
    if (wp < NT) {
        const float val = s_out[wp][lane];
        const size_t flat = (size_t) wp * (kAttnGroups * kAttnOutRank) + (size_t) g * kAttnOutRank + (size_t) row0;
        if (y != nullptr) y[flat + lane] = val;
        if (y_q8 != nullptr) kernels::q8_1_store_fm(val, y_q8, flat / 32, lane);
    }
}

template <typename F>
void launch(const void* wo_a, const void* xq, float* oa, kernels::Q81Fm* oa_q8, int n_tokens, cudaStream_t s) {
    static_assert(kAttnOutRank % 32 == 0, "wo_a_grouped 32-row block geometry");
    const dim3 grid(kAttnOutRank / 32, kAttnGroups), block(4 * WARPS * WARP);
    const auto* w = static_cast<const typename F::Block*>(wo_a);
    const auto* x = static_cast<const Q81Block*>(xq);
    switch (n_tokens) {
        case 1: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 1>, grid, block, 0, s, w, x, oa, oa_q8); break;
        case 2: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 2>, grid, block, 0, s, w, x, oa, oa_q8); break;
        case 3: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 3>, grid, block, 0, s, w, x, oa, oa_q8); break;
        case 4: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 4>, grid, block, 0, s, w, x, oa, oa_q8); break;
        case 5: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 5>, grid, block, 0, s, w, x, oa, oa_q8); break;
        case 6: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 6>, grid, block, 0, s, w, x, oa, oa_q8); break;
        case 7: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 7>, grid, block, 0, s, w, x, oa, oa_q8); break;
        default: kernels::launch_pdl(wo_a_grouped_tokens_kernel<F, 8>, grid, block, 0, s, w, x, oa, oa_q8); break;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void wo_a_mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
#endif

template <int NTILES>
constexpr size_t wo_a_q80_mma_smem_bytes() {
    return size_t(8) * size_t(128 * NTILES) * sizeof(float);
}

// Single-pass grouped Q8_0 Tensor Core MMA for n_tokens > 8 (fast-wide mode), 32 output rows per block
// (2 row-groups x 4 K-warps) with optional fused Q8_1 epilogue. Each token sums 4 K-warp partials in a fixed order
// independent of batch width and token position.
// grid = (kAttnOutRank / 32, ceil(n_tokens / (8 * NTILES)), kAttnGroups), block = 256 (8 warps).
template <int NTILES>
__global__ void __launch_bounds__(256, 2)
wo_a_grouped_q80_mma_kernel(const Q80Block* __restrict__ w, const Q81Block* x, float* __restrict__ y,
                            kernels::Q81Fm* __restrict__ y_q8, int n_tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    constexpr int nb = kAttnGroupIn / 32;   // 128
    constexpr int SLOTS = 128 * NTILES;
    static_assert(kAttnOutRank % 32 == 0 && nb % 4 == 0, "wo_a_grouped_q80_mma geometry");
    extern __shared__ float s_part[];   // [2 row-groups x 4 K-warps][SLOTS] = 4 * NTILES KiB
    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int rgrp = wp >> 2;           // 0: rows 0..15, 1: rows 16..31
    const int kwp = wp & 3;             // 0..3: K-block stride 4
    const int row0 = int(blockIdx.x) * 32;
    const int row_base = row0 + rgrp * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, n_tokens - c0);
    const int grp = int(blockIdx.z);
    const Q80Block* wg = w + size_t(grp) * kAttnOutRank * nb;
    const Q80Block* wa = wg + size_t(row_base + g) * nb;
    const Q80Block* wb = wg + size_t(row_base + g + 8) * nb;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int kbx = kwp; kbx < nb; kbx += 4) {
        const uint32_t a0 = uint32_t(load_int_b2(wa[kbx].qs, t));
        const uint32_t a2 = uint32_t(load_int_b2(wa[kbx].qs, 4 + t));
        const uint32_t a1 = uint32_t(load_int_b2(wb[kbx].qs, t));
        const uint32_t a3 = uint32_t(load_int_b2(wb[kbx].qs, 4 + t));
        const float da = __half2float(wa[kbx].d);
        const float db = __half2float(wb[kbx].d);
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = c0 + 8 * nt;
            if (cb >= n_tokens) continue;
            const int cg = cb + g;
            const Q81Block* xg = cg < n_tokens ? x + size_t(cg * kAttnGroups + grp) * nb + kbx : nullptr;
            const uint32_t b0 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
            const uint32_t b1 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;
            const float dx_g = xg ? __low2float(xg->ds) : 0.0f;
            const float dx0 = __shfl_sync(0xffffffffu, dx_g, 8 * t);
            const float dx1 = __shfl_sync(0xffffffffu, dx_g, 8 * t + 4);
            int si[4];
            wo_a_mma_s8(si, a0, a1, a2, a3, b0, b1);
            acc[nt][0] = fmaf(da * dx0, float(si[0]), acc[nt][0]);
            acc[nt][1] = fmaf(da * dx1, float(si[1]), acc[nt][1]);
            acc[nt][2] = fmaf(db * dx0, float(si[2]), acc[nt][2]);
            acc[nt][3] = fmaf(db * dx1, float(si[3]), acc[nt][3]);
        }
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        if (c0 + 8 * nt >= n_tokens) continue;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            s_part[wp * SLOTS + (nt * 4 + f) * 32 + lane] = acc[nt][f];
        }
    }
    __syncthreads();
    // 1 warp per token (lane = 0..31 = 32 consecutive output rows -> 1 complete Q8_1 block).
    for (int lcol = wp; lcol < nc; lcol += 8) {
        const int rg = lane >> 4;
        const int r16 = lane & 15;
        const int tt = lcol >> 3;
        const int f = ((r16 >> 3) << 1) | (lcol & 1);
        const int sl_lane = ((r16 & 7) << 2) | ((lcol & 7) >> 1);
        const int slot = (tt * 4 + f) * 32 + sl_lane;
        const int bw = rg * 4;
        const float s0 = s_part[(bw + 0) * SLOTS + slot] + s_part[(bw + 1) * SLOTS + slot];
        const float s1 = s_part[(bw + 2) * SLOTS + slot] + s_part[(bw + 3) * SLOTS + slot];
        const float val = s0 + s1;
        const size_t flat = size_t(c0 + lcol) * (kAttnGroups * kAttnOutRank) + size_t(grp) * kAttnOutRank + row0;
        if (y != nullptr) y[flat + lane] = val;
        if (y_q8 != nullptr) kernels::q8_1_store_fm(val, y_q8, flat / 32, lane);
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

bool wo_a_q80_mma_ready() {
    static std::atomic<int> state[64];
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(mu);
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0;
            cudaFuncAttributes f2{}, f4{}, f6{}, f8{};
            const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaFuncGetAttributes(&f2, wo_a_grouped_q80_mma_kernel<2>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f4, wo_a_grouped_q80_mma_kernel<4>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f6, wo_a_grouped_q80_mma_kernel<6>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f8, wo_a_grouped_q80_mma_kernel<8>) == cudaSuccess &&
                            major >= 8 &&
                            f2.ptxVersion >= 80 && f4.ptxVersion >= 80 &&
                            f6.ptxVersion >= 80 && f8.ptxVersion >= 80;
            if (!ok) {
                (void) cudaGetLastError();
                v = -1;
            } else {
                v = 1;
            }
            state[dev].store(v, std::memory_order_release);
        }
    }
    return v > 0;
}

bool launch_wo_a_q80_mma(const void* wo_a, const void* xq, float* oa, kernels::Q81Fm* oa_q8, int n_tokens,
                         cudaStream_t s) {
    if (!wo_a_q80_mma_ready()) return false;
    const auto* w = static_cast<const Q80Block*>(wo_a);
    const auto* x = static_cast<const Q81Block*>(xq);
    const unsigned gx = kAttnOutRank / 32;   // 32
    const unsigned gz = kAttnGroups;         // 8
    auto go = [&](auto tag) -> bool {
        constexpr int NT = decltype(tag)::value;
        const unsigned gy = unsigned((n_tokens + 8 * NT - 1) / (8 * NT));
        if (gy > 65535u) return false;
        kernels::launch_pdl(wo_a_grouped_q80_mma_kernel<NT>, dim3(gx, gy, gz), dim3(256),
                            wo_a_q80_mma_smem_bytes<NT>(), s, w, x, oa, oa_q8, n_tokens);
        return true;
    };
    bool launched = false;
    if (n_tokens <= 16) launched = go(std::integral_constant<int, 2>{});
    else if (n_tokens <= 32) launched = go(std::integral_constant<int, 4>{});
    else if (n_tokens <= 48) launched = go(std::integral_constant<int, 6>{});
    else launched = go(std::integral_constant<int, 8>{});
    if (!launched) return false;
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("wo_a_grouped q80 mma: ") + cudaGetErrorString(err));
    return true;
}

bool wo_a_grouped_impl(int type, const void* wo_a, const void* xq, float* oa, kernels::Q81Fm* oa_q8, int n_tokens,
                       void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (type != 14 && type != 13 && type != 8) return false;
    if (type == 8 && n_tokens > 8 && kernels::native_mmvq_fast_wide()) {
        if (launch_wo_a_q80_mma(wo_a, xq, oa, oa_q8, n_tokens, s)) return true;
        // Pre-Ampere fallback: chunk in steps of kAttnMaxTokens (8).
        const size_t tile_q8 = kernels::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, 1);
        const size_t out_blocks = (size_t) (kAttnGroups * kAttnOutRank) / 32;
        for (int t0 = 0; t0 < n_tokens; t0 += kAttnMaxTokens) {
            launch<Q8Fmt>(wo_a, static_cast<const char*>(xq) + size_t(t0) * tile_q8,
                          oa ? (oa + size_t(t0) * (kAttnGroups * kAttnOutRank)) : nullptr,
                          oa_q8 ? (oa_q8 + size_t(t0) * out_blocks) : nullptr,
                          std::min(kAttnMaxTokens, n_tokens - t0), s);
        }
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("wo_a_grouped: launch failed");
        return true;
    }
    if (n_tokens < 1 || n_tokens > 8) throw std::invalid_argument("wo_a_grouped: tokens");
    if (type == 14) launch<Q6Fmt>(wo_a, xq, oa, oa_q8, n_tokens, s);
    else if (type == 13) launch<Q5Fmt>(wo_a, xq, oa, oa_q8, n_tokens, s);
    else launch<Q8Fmt>(wo_a, xq, oa, oa_q8, n_tokens, s);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("wo_a_grouped: launch failed");
    return true;
}

}  // namespace

bool wo_a_grouped(int type, const void* wo_a, const void* xq, float* oa, int n_tokens, void* stream) {
    if (type == 46) {
        if (n_tokens < 1) throw std::invalid_argument("wo_a_grouped: tokens");
        kernels::native_mxfp8_mmvq_grouped(wo_a, xq, oa, kAttnGroupIn, kAttnOutRank, kAttnGroups, n_tokens, stream);
        return true;
    }
    return wo_a_grouped_impl(type, wo_a, xq, oa, nullptr, n_tokens, stream);
}

bool wo_a_grouped_q81(int type, const void* wo_a, const void* xq, void* oa_q8, int n_tokens, void* stream) {
    if (type == 46) return false;
    return wo_a_grouped_impl(type, wo_a, xq, nullptr, static_cast<kernels::Q81Fm*>(oa_q8), n_tokens, stream);
}

}  // namespace basalt::models::deepseek41
