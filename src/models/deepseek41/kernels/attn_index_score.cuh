// src/models/deepseek41/kernels/attn_index_score.cuh - the indexer scoring kernels of attn_index.cu: the query
// rotation, the score kernels (generic, tensor-core and two-level) and the block maxima.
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

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

// ---- indexer --------------------------------------------------------------------------------------------------

// Rotates the last kRopeDim dims of every query head, then (`round`) rounds the head as an index key, in place.
// Block (token, head), a thread per dim.
__global__ void idx_rope_round_kernel(float* iq, const int32_t* pos, const float* __restrict__ freq,
                                      bool round) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x, c = threadIdx.x;
    float* v = iq + ((size_t) t * kIdxHeads + blockIdx.y) * kIdxDim;
    float o = v[c];
    const float other = __shfl_xor_sync(0xffffffffu, o, 1);
    if (c >= kIdxDim - kRopeDim) {
        float x0 = (c & 1) ? other : o, x1 = (c & 1) ? o : other;
        rotate_pair(x0, x1, (float) pos[t], freq[(c - (kIdxDim - kRopeDim)) >> 1]);
        o = (c & 1) ? x1 : x0;
    }
    v[c] = round ? rows::round_fp4p(o) : o;
}

// Rows any token of the call can see: positions ascend, so the last token sees the most. `cap` bounds the buffers.
__device__ __forceinline__ int eff_rows(const int32_t* pos, int n_tokens, int ratio, int cap) {
    return min(cap, (pos[n_tokens - 1] + 1) / ratio);
}

// score[t][j] over j < n_comp for CacheFormat::Fp16 (only rows visible to a token of the call are written);
// -inf where the row is not visible to the token or its block is not a candidate.
__global__ void idx_score_kernel(const float* iq, const float* iw,
                                 const int32_t* pos, const uint8_t* ik, int n_comp,
                                 int ratio, int block_size, const uint8_t* blk_ok, int blk_ld,
                                 float w_scale, float* __restrict__ scores) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ __align__(16) float q[kIdxHeads * kIdxDim];
    __shared__ float w[kIdxHeads];
    const int t = blockIdx.y;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    if (blockIdx.x * blockDim.x >= n_eff) return;
    for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += blockDim.x) q[i] = iq[(size_t) t * kIdxHeads * kIdxDim + i];
    if (threadIdx.x < kIdxHeads) w[threadIdx.x] = iw[t * kIdxHeads + threadIdx.x];
    __syncthreads();
    // the grid is capped, so a block walks the row groups gridDim.x apart
    for (int base = blockIdx.x * blockDim.x; base < n_eff; base += gridDim.x * blockDim.x) {
        const int j = base + threadIdx.x;
        if (j >= n_eff) continue;
        const int nv = (pos[t] + 1) / ratio;
        float* out = scores + (size_t) t * n_comp + j;
        if (j >= nv || (blk_ok && !blk_ok[(size_t) t * blk_ld + j / block_size])) {
            *out = -INFINITY;
            continue;
        }
        float acc[kIdxHeads];
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[h] = 0.f;
        const uint8_t* row = ik + (size_t) j * (kIdxDim * 2);
        for (int c = 0; c < kIdxDim / 8; ++c) {
            float k[8];
            const uint4 u = reinterpret_cast<const uint4*>(row)[c];
            const __half2* hp = reinterpret_cast<const __half2*>(&u);
    #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(hp[i]);
                k[2 * i] = f.x;
                k[2 * i + 1] = f.y;
            }
    #pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8]);
                const float4 b = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8 + 4]);
                acc[h] += k[0] * a.x + k[1] * a.y + k[2] * a.z + k[3] * a.w + k[4] * b.x + k[5] * b.y + k[6] * b.z +
                          k[7] * b.w;
            }
        }
        float s = 0.f;
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) s += fmaxf(acc[h], 0.f) * (w[h] * w_scale);
        *out = s;
    }
}

// Block-scaled MXFP4 tensor-core indexer scoring for CacheFormat::Fp8: queries (already rounded to E2M1 with
// power-of-two UE8M0 scales per 32 by idx_rope_round_kernel) are packed once per warp directly into MMA operand
// registers, and the 80-byte FP4p key rows (64 B E2M1 codes + 4 B UE8M0 scales + 12 B pad) stream via 2-stage
// cp.async.cg into conflict-free smem (stride 20 u32) for two m16n8k64.ue8m0 MMAs per 8-key tile.
constexpr int kTcTok = 8, kTcRows = 64, kTcScoreBlocks = 128;
constexpr int kTcBf16HalfRows = 32;
constexpr int kIdxRowWords = kIdxRowBytes / 4;   // 20 u32: [0..15] E2M1 codes, [16] UE8M0 scales, [17..19] pad
constexpr int kIdxRowChunks = kIdxRowBytes / 16; // 5 x 16 B aligned chunks per key row
constexpr int kBsStages = 2;
static_assert(kIdxRowBytes == 80 && kIdxRowBytes % 16 == 0, "index key row is 80 B (5 x 16 B)");
static_assert(kIdxDim == 128, "MXFP4 indexer assumes kIdxDim == 128 (two m16n8k64 steps)");

#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC >= 120
constexpr size_t kTcBf16Bytes = 0;
constexpr size_t kL2Bf16Bytes = 0;
#else
constexpr size_t kTcBf16Bytes = (size_t) kTcBf16HalfRows * kIdxDim * sizeof(uint16_t);
constexpr size_t kL2Bf16Bytes = (size_t) kTcRows * kIdxDim * sizeof(uint16_t);
#endif

template <int kTok>
constexpr size_t tc_smem_bytes() {
    return (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) kTok * 2 * kTcRows * sizeof(float) + kTcBf16Bytes;
}

#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC >= 120 && defined(BASALT_PEER_TURING)
inline int idx_device_cc_major() {
    static std::atomic<int> known[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 12;
    }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            v = 12;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}
template <int kTok>
inline size_t tc_smem_bytes_dev() {
    const size_t bf = idx_device_cc_major() < 12 ? (size_t) kTcBf16HalfRows * kIdxDim * sizeof(uint16_t) : 0;
    return (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) kTok * 2 * kTcRows * sizeof(float) + bf;
}
inline size_t l2_smem_bytes_dev() {
    const size_t bf = idx_device_cc_major() < 12 ? (size_t) kTcRows * kIdxDim * sizeof(uint16_t) : 0;
    return (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) 2 * kTcRows * sizeof(float) + bf;
}
#else
template <int kTok>
constexpr size_t tc_smem_bytes_dev() {
    return tc_smem_bytes<kTok>();
}
constexpr size_t l2_smem_bytes_dev() {
    return (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) 2 * kTcRows * sizeof(float) + kL2Bf16Bytes;
}
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = bytes ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
__device__ __forceinline__ int swiz_bf16_128(int row, int col8) {
    return row * kIdxDim + ((col8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ uint32_t f2_to_bf16x2(float2 f) {
#if __CUDA_ARCH__ < 800
    constexpr float kFp16Max = 65504.0f;
    const __half2 h = __float22half2_rn(
        make_float2(fminf(fmaxf(f.x, -kFp16Max), kFp16Max), fminf(fmaxf(f.y, -kFp16Max), kFp16Max)));
    return *reinterpret_cast<const uint32_t*>(&h);
#else
    const __nv_bfloat162 b = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b);
#endif
}

__device__ __forceinline__ void ldsm4_bf16(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma16816_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void idx_e2m1x8_to_h2x4(uint32_t codes, uint32_t out[4]) {
#if __CUDA_ARCH__ >= 1000
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t tmp = static_cast<uint16_t>((codes >> (8 * i)) & 0xffu);
        uint32_t v;
        asm("{ .reg .b8 lo, hi;\n"
            "  mov.b16 {lo, hi}, %1;\n"
            "  cvt.rn.f16x2.e2m1x2 %0, lo; }\n"
            : "=r"(v)
            : "h"(tmp));
        out[i] = v;
    }
#else
    const uint32_t lo = codes & 0x0f0f0f0fu;
    const uint32_t hi = (codes >> 4) & 0x0f0f0f0fu;
    const uint32_t l = ((lo & 0x07070707u) << 1) | ((lo & 0x08080808u) << 4);
    const uint32_t h = ((hi & 0x07070707u) << 1) | ((hi & 0x08080808u) << 4);
    const uint32_t a = __byte_perm(l, h, 0x5140u);
    const uint32_t b = __byte_perm(l, h, 0x7362u);
    const __half2 k16k = __float2half2_rn(16384.0f);
    const uint32_t raw[4] = {
        __byte_perm(a, 0u, 0x1404u),
        __byte_perm(a, 0u, 0x3424u),
        __byte_perm(b, 0u, 0x1404u),
        __byte_perm(b, 0u, 0x3424u),
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&raw[i]), k16k);
        out[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
#endif
}

__device__ __forceinline__ float idx_ue8m0_to_f32(uint32_t e) {
    return e ? __uint_as_float(e << 23) : __uint_as_float(0x00400000u);
}

// Cooperatively unpack `kRows` MXFP4 key rows from `Bcur + row_off * kIdxRowWords` into XOR-swizzled BF16 smem.
// Exact in BF16 for normalized UE8M0 scales (1 <= e <= 252); extreme subnormals (e <= 1) flush to zero in BF16 MMA
// and e >= 253 overflows to +/-Inf.
template <int kRows, int kThreads>
__device__ __forceinline__ void unpack_keys_to_bf16(const uint32_t* Bcur, int row_off, uint16_t* Bs_bf16) {
    constexpr int kChunks = kRows * (kIdxDim / 8);  // 16 chunks of 8 values per row
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = tid; i < kChunks; i += kThreads) {
        const int r = i >> 4;
        const int col8 = i & 15;
        const uint32_t* br = Bcur + (row_off + r) * kIdxRowWords;
        const uint32_t w = br[col8];
        const float sc = idx_ue8m0_to_f32((br[16] >> (8 * (col8 >> 2))) & 0xffu);
        uint32_t h[4];
        idx_e2m1x8_to_h2x4(w, h);
        uint32_t bf[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[q]));
            bf[q] = f2_to_bf16x2(make_float2(f.x * sc, f.y * sc));
        }
        *reinterpret_cast<uint4*>(Bs_bf16 + swiz_bf16_128(r, col8)) = make_uint4(bf[0], bf[1], bf[2], bf[3]);
    }
}
#else
// c += A (16 heads x 64 dims, E2M1 + UE8M0 scale per 32) * B (64 dims x 8 keys, same format).
// sfa / sfb carry the step's two UE8M0 scale bytes in bits [15:0].
__device__ __forceinline__ void mma16864_mxfp4(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                               uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

// Pack 8 scaled floats into 8 consecutive E2M1 nibbles (even index in the low nibble, matching cache_rows.cuh).
__device__ __forceinline__ uint32_t pack_e2m1x8(float4 f0, float4 f1, float inv_s) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0.x * inv_s), "f"(f0.y * inv_s), "f"(f0.z * inv_s), "f"(f0.w * inv_s),
          "f"(f1.x * inv_s), "f"(f1.y * inv_s), "f"(f1.z * inv_s), "f"(f1.w * inv_s));
    return out;
}

// Pack one 32-dim group of a pre-rounded query head across the 4 consecutive lanes `tig = 0..3` of `group = lane >> 2`.
// Returns this lane's 8 E2M1 nibbles and sets `sb` to the group's UE8M0 scale byte (identical across tig 0..3).
__device__ __forceinline__ uint32_t pack_q_group32(const float* q_g32, int tig, uint32_t& sb) {
    const float4 f0 = *reinterpret_cast<const float4*>(q_g32 + tig * 8);
    const float4 f1 = *reinterpret_cast<const float4*>(q_g32 + tig * 8 + 4);
    float a = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    a = fmaxf(a, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    const float s = rows::pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
    sb = (__float_as_uint(s) >> 23) & 0xffu;
    const float inv_s = sb < 254u ? __uint_as_float((254u - sb) << 23) : 0.f;
    return pack_e2m1x8(f0, f1, inv_s);
}
#endif

// Per-warp query operands for 16 heads x 128 dims.
// On native MXFP4 MMA targets, a0/a1 hold E2M1 m16n8k64 operands and sfa0/sfa1 hold UE8M0 scales.
// On BF16 MMA targets, qa[8][4] holds the pre-rounded query exact in BF16 in m16n8k16 register layout.
struct QueryMxfp4 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    uint32_t qa[8][4];
#else
    uint32_t a0[4];
    uint32_t a1[4];
    uint32_t sfa0;
    uint32_t sfa1;
#endif
};

__device__ __forceinline__ void load_q_mxfp4(const float* iq, int tok_idx, int half, bool valid, QueryMxfp4& q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    if (!valid) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q.qa[k][0] = q.qa[k][1] = q.qa[k][2] = q.qa[k][3] = 0u;
        return;
    }
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const float* q_lo = iq + ((size_t) tok_idx * kIdxHeads + half * 16 + group) * kIdxDim;
    const float* q_hi = q_lo + 8 * kIdxDim;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c0 = k * 16 + tig * 2;
        q.qa[k][0] = f2_to_bf16x2(*reinterpret_cast<const float2*>(q_lo + c0));
        q.qa[k][1] = f2_to_bf16x2(*reinterpret_cast<const float2*>(q_hi + c0));
        q.qa[k][2] = f2_to_bf16x2(*reinterpret_cast<const float2*>(q_lo + c0 + 8));
        q.qa[k][3] = f2_to_bf16x2(*reinterpret_cast<const float2*>(q_hi + c0 + 8));
    }
#else
    if (!valid) {
        q.a0[0] = q.a0[1] = q.a0[2] = q.a0[3] = 0u;
        q.a1[0] = q.a1[1] = q.a1[2] = q.a1[3] = 0u;
        q.sfa0 = 0x7f7fu;
        q.sfa1 = 0x7f7fu;
        return;
    }
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const float* q_lo = iq + ((size_t) tok_idx * kIdxHeads + half * 16 + group) * kIdxDim;
    const float* q_hi = q_lo + 8 * kIdxDim;
    uint32_t sb_lo[4], sb_hi[4];
    uint32_t w_lo[4], w_hi[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        w_lo[g] = pack_q_group32(q_lo + g * 32, tig, sb_lo[g]);
        w_hi[g] = pack_q_group32(q_hi + g * 32, tig, sb_hi[g]);
    }
    q.a0[0] = w_lo[0]; q.a0[1] = w_hi[0]; q.a0[2] = w_lo[1]; q.a0[3] = w_hi[1];
    q.a1[0] = w_lo[2]; q.a1[1] = w_hi[2]; q.a1[2] = w_lo[3]; q.a1[3] = w_hi[3];
    // SFALayout: (lane & 1) == 0 holds row `group`; (lane & 1) == 1 holds row `group + 8`.
    const bool hi = (lane & 1) != 0;
    q.sfa0 = (hi ? sb_hi[0] : sb_lo[0]) | ((hi ? sb_hi[1] : sb_lo[1]) << 8);
    q.sfa1 = (hi ? sb_hi[2] : sb_lo[2]) | ((hi ? sb_hi[3] : sb_lo[3]) << 8);
#endif
}

// Compute ReLU-weighted partial head sums for `kNumN` consecutive 8-key tiles (must be even on BF16 MMA targets).
// On BF16 MMA targets, reads XOR-swizzled BF16 keys from `Bs_bf16` starting at row `bf16_row_base`.
// On MXFP4 MMA targets, reads packed key rows directly from `Bcur` starting at row `raw_row_base`.
template <int kNumN>
__device__ __forceinline__ void score_keys_mxfp4(const QueryMxfp4& q, const uint32_t* Bcur, int raw_row_base,
                                                 const uint16_t* Bs_bf16, int bf16_row_base,
                                                 float w0, float w1, float* part_dst) {
    const int lane = threadIdx.x & 31;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    (void) Bcur;
    static_assert(kNumN % 2 == 0, "kNumN must be even for ldmatrix.x4");
    const int r8 = lane & 7;
    const int id = lane >> 3;
#pragma unroll
    for (int nb = 0; nb < kNumN / 2; ++nb) {
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int row = bf16_row_base + nb * 16 + (id >> 1) * 8 + r8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t b[4];
            ldsm4_bf16(b, Bs_bf16 + swiz_bf16_128(row, k * 2 + (id & 1)));
            mma16816_bf16(acc0, q.qa[k], b[0], b[1]);
            mma16816_bf16(acc1, q.qa[k], b[2], b[3]);
        }
        auto reduce_store = [&](const float acc[4], int n_idx) {
            float se = fmaxf(acc[0], 0.f) * w0 + fmaxf(acc[2], 0.f) * w1;
            float so = fmaxf(acc[1], 0.f) * w0 + fmaxf(acc[3], 0.f) * w1;
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 16);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            if (lane < 4) {
                part_dst[raw_row_base + n_idx * 8 + lane * 2] = se;
                part_dst[raw_row_base + n_idx * 8 + lane * 2 + 1] = so;
            }
        };
        reduce_store(acc0, nb * 2);
        reduce_store(acc1, nb * 2 + 1);
    }
#else
    (void) Bs_bf16;
    (void) bf16_row_base;
    const int group = lane >> 2;
    const int tig = lane & 3;
#pragma unroll
    for (int n = 0; n < kNumN; ++n) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* br = Bcur + (raw_row_base + n * 8 + group) * kIdxRowWords;
        const uint32_t sfb = br[16];
        const uint32_t b0 = br[tig];
        const uint32_t b1 = br[4 + tig];
        mma16864_mxfp4(acc, q.a0, b0, b1, q.sfa0, sfb & 0xffffu);
        const uint32_t b2 = br[8 + tig];
        const uint32_t b3 = br[12 + tig];
        mma16864_mxfp4(acc, q.a1, b2, b3, q.sfa1, sfb >> 16);
        float se = fmaxf(acc[0], 0.f) * w0 + fmaxf(acc[2], 0.f) * w1;
        float so = fmaxf(acc[1], 0.f) * w0 + fmaxf(acc[3], 0.f) * w1;
        se += __shfl_xor_sync(0xffffffffu, se, 16);
        so += __shfl_xor_sync(0xffffffffu, so, 16);
        se += __shfl_xor_sync(0xffffffffu, se, 8);
        so += __shfl_xor_sync(0xffffffffu, so, 8);
        se += __shfl_xor_sync(0xffffffffu, se, 4);
        so += __shfl_xor_sync(0xffffffffu, so, 4);
        if (lane < 4) {
            part_dst[raw_row_base + n * 8 + lane * 2] = se;
            part_dst[raw_row_base + n * 8 + lane * 2 + 1] = so;
        }
    }
#endif
}

// Score all 64 keys of `Bcur` across all `kTok` warps: on BF16 MMA targets, cooperatively unpacks two 32-key halves
// into `Bs_bf16` once per block so all warps share the unpacked keys; on MXFP4 MMA targets, runs directly from `Bcur`.
template <int kThreads>
__device__ __forceinline__ void score_tile64_mxfp4(const QueryMxfp4& q, const uint32_t* Bcur, uint16_t* Bs_bf16,
                                                   bool tok_active, float w0, float w1, float* part_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    unpack_keys_to_bf16<kTcBf16HalfRows, kThreads>(Bcur, 0, Bs_bf16);
    __syncthreads();
    if (tok_active) score_keys_mxfp4<4>(q, Bcur, 0, Bs_bf16, 0, w0, w1, part_dst);
    __syncthreads();
    unpack_keys_to_bf16<kTcBf16HalfRows, kThreads>(Bcur, kTcBf16HalfRows, Bs_bf16);
    __syncthreads();
    if (tok_active) score_keys_mxfp4<4>(q, Bcur, kTcBf16HalfRows, Bs_bf16, 0, w0, w1, part_dst);
#else
    (void) Bs_bf16;
    if (tok_active) score_keys_mxfp4<8>(q, Bcur, 0, nullptr, 0, w0, w1, part_dst);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 4 : kTok == 4 ? 3 : kTok <= 6 ? 2 : 1)
#else
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 6 : kTok == 4 ? 4 : kTok <= 6 ? 3 : 2)
#endif
idx_score_tc_kernel(const float* iq, const float* iw,
                    const int32_t* pos, int n_tokens,
                    const uint8_t* ik, int n_comp, int ratio,
                    float w_scale, float* __restrict__ scores) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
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

    const int t0 = blockIdx.y * kTok;
    const int nt = min(kTok, n_tokens - t0);
    const int n_eff = eff_rows(pos, n_tokens, ratio, n_comp);
    if (blockIdx.x * kTcRows >= n_eff) return;

    QueryMxfp4 q;
    load_q_mxfp4(iq, t0 + tok, half, tok < nt, q);
    const float w0 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? ((pos[t0 + tok] + 1) / ratio) : 0;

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

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kTcRows; base < n_eff; base += tile_stride) {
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
            const float* p0 = part + (tok * 2) * kTcRows;
            const float* p1 = p0 + kTcRows;
            float* out_row = scores + (size_t) (t0 + tok) * n_comp;
#pragma unroll
            for (int off = 0; off < kTcRows; off += 32) {
                const int jj = off + lane;
                const int j = base + jj;
                if (j < n_eff) out_row[j] = j < nv_tok ? (p0[jj] + p1[jj]) : -INFINITY;
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Level-2 (or single-token full when cand_ids == nullptr) tensor-core scorer: scores token blockIdx.y's visible or
// candidate rows into scores[t * n_comp + 0..n_cand), bitwise identical to idx_score_tc_kernel.
constexpr int kL2Threads = 128;  // 4 warps: 2 head-halves x 2 N-halves of 32 keys
constexpr int kL2Blocks = 64;
constexpr size_t kL2Smem = (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) 2 * kTcRows * sizeof(float) + kL2Bf16Bytes;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
__global__ void __launch_bounds__(kL2Threads, 3) idx_score_l2_tc_kernel(
#else
__global__ void __launch_bounds__(kL2Threads, 6) idx_score_l2_tc_kernel(
#endif
    const float* iq, const float* iw, const int32_t* pos,
    const uint8_t* ik, int n_comp, int ratio, int block_size,
    const int32_t* cand_ids, const int32_t* cand_n, float w_scale,
    float* __restrict__ scores) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    extern __shared__ __align__(128) unsigned char l2_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(l2_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);
    uint16_t* Bs_bf16 = reinterpret_cast<uint16_t*>(part + (size_t) 2 * kTcRows);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int half = warp & 1;
    const int n_half = warp >> 1;  // 0: keys 0..31, 1: keys 32..63
    const int t = blockIdx.y;

    const int nv = min(n_comp, (pos[t] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_ids ? cand_n[t] : n_blk;
    const bool all_blks = !cand_ids || cn >= n_blk;
    const int n_cand = all_blks ? nv : (cn * block_size);
    if (blockIdx.x * kTcRows >= n_cand) return;

    const int32_t* cids = cand_ids ? cand_ids + (size_t) t * kMaxCandBlocks : nullptr;
    QueryMxfp4 q;
    load_q_mxfp4(iq, t, half, true, q);
    const float w0 = iw[t * kIdxHeads + half * 16 + group] * w_scale;
    const float w1 = iw[t * kIdxHeads + half * 16 + group + 8] * w_scale;

    float* out_row = scores + (size_t) t * n_comp;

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

// Best score per block, plus 1e30 on the block holding the newest visible row.
__global__ void block_max_kernel(const float* scores, const int32_t* pos, int n_comp,
                                 int ratio, int block_size, float* __restrict__ bscore) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    const int n_eff_blk = (n_eff + block_size - 1) / block_size;
    const int nv = (pos[t] + 1) / ratio;
    const int newest_blk = nv > 0 ? (nv - 1) / block_size : -1;
    const int stride = gridDim.x * blockDim.x;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < n_eff_blk; b += stride) {
        float m = -INFINITY;
        for (int j = b * block_size; j < min(n_eff, (b + 1) * block_size); ++j) m = fmaxf(m, scores[(size_t) t * n_comp + j]);
        if (b == newest_blk) m += 1e30f;
        bscore[(size_t) t * n_blk + b] = m;
    }
}

__global__ void mark_blocks_kernel(const int32_t* cand, const int32_t* cand_n, int n_blk,
                                   const int32_t* pos, int n_comp, int ratio, int block_size,
                                   uint8_t* __restrict__ ok) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x;
    const int n_eff = (eff_rows(pos, gridDim.x, ratio, n_comp) + block_size - 1) / block_size;
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) ok[(size_t) t * n_blk + i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < cand_n[t]; i += blockDim.x) {
        const int b = cand[(size_t) t * kMaxCandBlocks + i];
        if (b >= 0 && b < n_eff) ok[(size_t) t * n_blk + b] = 1;
    }
}

}  // namespace
}  // namespace basalt::models::deepseek41
