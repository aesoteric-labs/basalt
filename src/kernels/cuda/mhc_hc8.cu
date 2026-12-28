// src/kernels/cuda/mhc_hc8.cu - repacked 8-bit hyper-connection mixes (hc8) with fused Sinkhorn epilogue and
// PDL, plus fused hc_post + hc_pre + rms_norm_rows.
//
// The planar hc8 layout (16-byte aligned int8 codes followed by one fp16 scale per 32 codes), branchless i8x4
// byte_perm conversion, and transposed warp reduction (tsum) are adapted from Strata (MIT License).
// The mHC Sinkhorn and stream collapse/expansion formulas are adapted from llama.cpp (MIT License,
// Copyright (c) 2023-2026 The ggml authors).
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/kernels/row_norm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kSlots = kHcCoef + 1;      // 24 mix dots + 1 sum of squares
constexpr int kSlice = 512;              // 32 lanes x 16 codes = 16 fp16-scale groups
constexpr int kMixGroups = kHcCoef / 8;  // 3 groups x 8 warps = 24 mix rows
constexpr int kXsStride4 = 34;           // padded float4 stride per quarter (0 bank conflicts on read and write)
constexpr int kMaxTileTok = 8;
constexpr int kMaxSplitTok = 64;
constexpr int kMaxTiles = kMaxSplitTok / kMaxTileTok;
constexpr int kMaxSlices = 64;           // flat <= 32768 (n_embd <= 8192)
constexpr int kNormMaxVec = 8;           // float4 per thread: n <= 4 * kNormMaxVec * kThreads = 8192

static_assert(kHcCoef == kMixGroups * kWarps, "kHcCoef must equal kMixGroups * kWarps");
static_assert(kSlice == 32 * 16 && kSlice % kHc8Group == 0, "hc8 slice geometry");
static_assert((size_t) kMaxTiles * sizeof(unsigned) <= kHc8CounterBytes, "counter header fits kMaxTiles");

// 4 signed int8 codes -> 4 exact floats without I2F: bias by +128 into [0, 255] under 2^23, then subtract 2^23 + 128.
__device__ __forceinline__ void i8x4(uint32_t w, float* f) {
    const uint32_t u = w ^ 0x80808080u;
    f[0] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)), 8388736.0f);
    f[1] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)), 8388736.0f);
    f[2] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)), 8388736.0f);
    f[3] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)), 8388736.0f);
}

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

__device__ __forceinline__ float dot16(const float* w, float4 x0, float4 x1, float4 x2, float4 x3) {
    float d = __fmul_rn(w[0], x0.x);
    d = __fmaf_rn(w[1], x0.y, d);
    d = __fmaf_rn(w[2], x0.z, d);
    d = __fmaf_rn(w[3], x0.w, d);
    d = __fmaf_rn(w[4], x1.x, d);
    d = __fmaf_rn(w[5], x1.y, d);
    d = __fmaf_rn(w[6], x1.z, d);
    d = __fmaf_rn(w[7], x1.w, d);
    d = __fmaf_rn(w[8], x2.x, d);
    d = __fmaf_rn(w[9], x2.y, d);
    d = __fmaf_rn(w[10], x2.z, d);
    d = __fmaf_rn(w[11], x2.w, d);
    d = __fmaf_rn(w[12], x3.x, d);
    d = __fmaf_rn(w[13], x3.y, d);
    d = __fmaf_rn(w[14], x3.z, d);
    d = __fmaf_rn(w[15], x3.w, d);
    return d;
}

__device__ __forceinline__ float warp_sum_rn(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// Transposed butterfly reduction of S power-of-two slots over a warp: every slot uses the exact same __fadd_rn
// xor-butterfly tree (16, 8, 4, 2, 1) as warp_sum_rn, leaving slot `lane >> tsum_sh(S)` in each lane.
template <int S, int O>
__device__ __forceinline__ float tsum_lvl(const float* v, int lane) {
    if constexpr (O == 0) {
        static_assert(S == 1, "every slot reduced");
        return v[0];
    } else if constexpr (S == 1) {
        float x = v[0];
#pragma unroll
        for (int o = O; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
        return x;
    } else {
        constexpr int H = S / 2;
        float w[H];
        const bool up = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = up ? v[j] : v[H + j];
            const float keep = up ? v[H + j] : v[j];
            w[j] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, O));
        }
        return tsum_lvl<H, O / 2>(w, lane);
    }
}

template <int S>
__device__ __forceinline__ float tsum(const float (&v)[S], int lane) {
    static_assert(S >= 1 && S <= 32 && (S & (S - 1)) == 0, "tsum slots must be power of two");
    return tsum_lvl<S, 16>(v, lane);
}

__host__ __device__ constexpr int tsum_sh(int S) {
    return S == 32 ? 0 : S == 16 ? 1 : S == 8 ? 2 : S == 4 ? 3 : S == 2 ? 4 : 5;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoidf_hc(float v) { return 1.f / (1.f + expf(-v)); }

// Exact inline IEEE-754 RN division for positive normal Sinkhorn denominators, avoiding the __nv_fdiv_rn subroutine
// call inside the 20-iteration loop.
__device__ __forceinline__ float div_rn_fast(float a, float b) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
    r = fmaf(fmaf(-b, r, 1.f), r, r);
    const float q = __fmul_rn(a, r);
    return fmaf(fmaf(-b, q, a), r, q);
}

// Stage: compute 24 mHC coefficients (pre[4], post[4], Sinkhorn comb[16]) for one token in one warp from the
// pre-reduced sum of squares `ss` and lane-owned mix dot `dot_lane` (valid for lane < 24).
__device__ __forceinline__ void hc_coef_from_sums(float dot_lane, float ss, const float* __restrict__ scale,
                                                  const float* __restrict__ base, int flat, float rms_eps, float hc_eps,
                                                  int iters, float* __restrict__ coef, float* mix_s) {
    const int lane = (int) (threadIdx.x & 31);
    const float rs = rsqrtf(ss / (float) flat + rms_eps);
    mix_s[lane] = (lane < kHcCoef) ? (dot_lane * rs) : 0.f;
    __syncwarp();
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    if (lane < 4) coef[lane] = sigmoidf_hc(mix_s[lane] * sc0 + base[lane]) + hc_eps;
    else if (lane < 8) coef[lane] = 2.f * sigmoidf_hc(mix_s[lane] * sc1 + base[lane]);
    const int e = lane & 15;
    float v = mix_s[8 + e] * sc2 + base[8 + e];
    float mx = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    v = expf(v - mx);
    float sm = v + __shfl_xor_sync(0xffffffffu, v, 1);
    sm += __shfl_xor_sync(0xffffffffu, sm, 2);
    const bool fast_div = hc_eps >= 1e-20f && hc_eps <= 1.f;
    v = (fast_div ? div_rn_fast(v, sm) : v / sm) + hc_eps;
    for (int it = 0; it < iters; ++it) {
        if (it > 0) {
            float r = v + __shfl_xor_sync(0xffffffffu, v, 1);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            const float rd = r + hc_eps;
            v = fast_div ? div_rn_fast(v, rd) : v / rd;
        }
        float c = v + __shfl_xor_sync(0xffffffffu, v, 4);
        c += __shfl_xor_sync(0xffffffffu, c, 8);
        const float cd = c + hc_eps;
        v = fast_div ? div_rn_fast(v, cd) : v / cd;
    }
    if (lane < 16) coef[8 + e] = v;
}

__global__ void __launch_bounds__(kThreads)
hc8_repack_q8_0_kernel(const uint8_t* __restrict__ q8, uint8_t* __restrict__ out, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    if (b >= n_blocks) return;
    const uint8_t* p = q8 + b * kHc8BlockBytes;
    out[b * kHc8Group + lane] = p[2 + lane];
    if (lane == 0)
        reinterpret_cast<uint16_t*>(out + n_blocks * kHc8Group)[b] = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
}

// Single-launch decode hc8 mixes: S slices x 3 mix-groups (8 rows/CTA) x ceil(T/BT) tiles.
// The winning CTA reduces slices in exact kHcSplits-grouped order (identical to hc8_mixes_prompt_partial_kernel +
// hc8_coef_splits_kernel) so every token is bitwise identical across all widths T >= 1.
template <int BT>
__global__ void __launch_bounds__(kThreads)
hc8_mixes_split_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                       const float* __restrict__ hc_scale, const float* __restrict__ hc_base, const float* x, int flat,
                       int n_tokens, int n_slices, float rms_eps, float hc_eps, int iters, float* ws, unsigned* cnt,
                       float* coef) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int slice = (int) blockIdx.x, grp = (int) blockIdx.y, tile = (int) blockIdx.z;
    const int mix = grp * kWarps + warp;
    const int col0 = slice * kSlice;

    const uint4 wq = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) mix * flat + col0) + lane);
    const uint16_t wsc = __ldg(scales + (size_t) mix * (flat / kHc8Group) + slice * 16 + (lane >> 1));

    pdl_wait();
    pdl_launch_dependents();

    __shared__ __align__(16) float4 xs4[BT][4 * kXsStride4];
    __shared__ float red_ss[kWarps][BT];
    __shared__ float mix_s[BT][32];
    __shared__ int s_last;

    const int t0 = tile * BT;
    const int nt = min(BT, n_tokens - t0);
    const int i4 = tid & 127, k0 = tid >> 7;
    const int dst_idx = (i4 & 3) * kXsStride4 + (i4 >> 2);

    constexpr int kPasses = (BT + 1) / 2;
    float4 av[kPasses];
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const int k = k0 + 2 * p;
        if (k < nt) av[p] = reinterpret_cast<const float4*>(x + (size_t) (t0 + k) * flat + col0)[i4];
    }
    float wf[16];
    i8x4(wq.x, wf);
    i8x4(wq.y, wf + 4);
    i8x4(wq.z, wf + 8);
    i8x4(wq.w, wf + 12);
    const float sc = h2f(wsc);

#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const int k = k0 + 2 * p;
        if (k < nt) {
            const float4 a = av[p];
            xs4[k][dst_idx] = a;
            if (grp == 0) {
                float q = __fmul_rn(a.x, a.x);
                q = __fmaf_rn(a.y, a.y, q);
                q = __fmaf_rn(a.z, a.z, q);
                q = __fmaf_rn(a.w, a.w, q);
                q = warp_sum_rn(q);
                if (lane == 0) red_ss[warp][k] = q;
            }
        }
    }
    __syncthreads();

    if (grp == 0 && tid < nt) {
        const int w0 = (tid & 1) * 4;
        const float ss = __fadd_rn(__fadd_rn(__fadd_rn(red_ss[w0][tid], red_ss[w0 + 1][tid]), red_ss[w0 + 2][tid]),
                                   red_ss[w0 + 3][tid]);
        ws[((size_t) (t0 + tid) * n_slices + slice) * kSlots + kHcCoef] = ss;
    }

    float v[BT];
#pragma unroll
    for (int k = 0; k < BT; ++k) v[k] = 0.f;
#pragma unroll
    for (int k = 0; k < BT; ++k) {
        if (k < nt) {
            const float4 x0 = xs4[k][lane];
            const float4 x1 = xs4[k][kXsStride4 + lane];
            const float4 x2 = xs4[k][2 * kXsStride4 + lane];
            const float4 x3 = xs4[k][3 * kXsStride4 + lane];
            v[k] = __fmul_rn(sc, dot16(wf, x0, x1, x2, x3));
        }
    }
    const float tot = tsum<BT>(v, lane);
    constexpr int kSh = tsum_sh(BT);
    const int k_out = lane >> kSh;
    if ((lane & ((1 << kSh) - 1)) == 0 && k_out < nt)
        ws[((size_t) (t0 + k_out) * n_slices + slice) * kSlots + mix] = tot;

    __syncthreads();
    __threadfence();
    if (tid == 0) s_last = atomicAdd(cnt + tile, 1u) == (unsigned) (n_slices * kMixGroups - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid == 0) cnt[tile] = 0u;

    if (warp >= nt) return;
    const int tok = t0 + warp;
    const float* tok_ws = ws + (size_t) tok * n_slices * kSlots;
    const int sp_len = (n_slices % kHcSplits == 0) ? (n_slices / kHcSplits) : n_slices;
    const int n_sp = n_slices / sp_len;
    float ss = 0.f;
    for (int sp = 0; sp < n_sp; ++sp) {
        float sub = 0.f;
        for (int k = 0; k < sp_len; ++k)
            sub = __fadd_rn(sub, __ldcg(tok_ws + (size_t) (sp * sp_len + k) * kSlots + kHcCoef));
        ss = __fadd_rn(ss, sub);
    }
    float dot_lane = 0.f;
    if (lane < kHcCoef) {
        for (int sp = 0; sp < n_sp; ++sp) {
            float sub = 0.f;
            for (int k = 0; k < sp_len; ++k)
                sub = __fadd_rn(sub, __ldcg(tok_ws + (size_t) (sp * sp_len + k) * kSlots + lane));
            dot_lane = __fadd_rn(dot_lane, sub);
        }
    }
    hc_coef_from_sums(dot_lane, ss, hc_scale, hc_base, flat, rms_eps, hc_eps, iters, coef + (size_t) tok * kHcCoef,
                      mix_s[warp]);
}

// High-occupancy prompt hc8 partials: dim3(kHcSplits, ceil(T / 8)) saturates all SMs (256 CTAs at T=256, 512 at
// T=512, 1024 at T=1024) with 17.7 KiB smem/CTA, register-only transposed warp reduction (tsum<8>), and zero tile
// counter cap. Produces the exact kHcSplits partial sums summed by hc8_coef_splits_kernel (bitwise identical to
// hc8_mixes_split_kernel across all T >= 1).
__global__ void __launch_bounds__(kThreads)
hc8_mixes_prompt_partial_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales, const float* x,
                                int flat, int n_tokens, int sp_len, float* ws) {
    pdl_wait();
    pdl_launch_dependents();

    __shared__ __align__(16) float4 xs4[kMaxTileTok][4 * kXsStride4];
    __shared__ float red_ss[kWarps][kMaxTileTok];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int split = (int) blockIdx.x;
    const int t0 = (int) blockIdx.y * kMaxTileTok;
    const int nt = min(kMaxTileTok, n_tokens - t0);
    const int i4 = tid & 127, k0 = tid >> 7;
    const int dst_idx = (i4 & 3) * kXsStride4 + (i4 >> 2);
    const int n_groups = flat / kHc8Group;
    const int slice0 = split * sp_len;

    float dot_acc[kMixGroups] = {0.f, 0.f, 0.f};
    float ss_acc = 0.f;

    for (int k_sl = 0; k_sl < sp_len; ++k_sl) {
        const int slice = slice0 + k_sl;
        const int col0 = slice * kSlice;

        // Issue all 4 float4 x loads per thread before storing/reducing to hide DRAM latency.
        float4 av[4];
        if (nt == kMaxTileTok) {
#pragma unroll
            for (int p = 0; p < 4; ++p)
                av[p] = reinterpret_cast<const float4*>(x + (size_t) (t0 + k0 + 2 * p) * flat + col0)[i4];
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k = k0 + 2 * p;
                if (k < nt) av[p] = reinterpret_cast<const float4*>(x + (size_t) (t0 + k) * flat + col0)[i4];
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k = k0 + 2 * p;
            if (k < nt) {
                const float4 a = av[p];
                xs4[k][dst_idx] = a;
                float q = __fmul_rn(a.x, a.x);
                q = __fmaf_rn(a.y, a.y, q);
                q = __fmaf_rn(a.z, a.z, q);
                q = __fmaf_rn(a.w, a.w, q);
                q = warp_sum_rn(q);
                if (lane == 0) red_ss[warp][k] = q;
            }
        }
        __syncthreads();

        if (tid < nt) {
            const int w0 = (tid & 1) * 4;
            const float ss = __fadd_rn(__fadd_rn(__fadd_rn(red_ss[w0][tid], red_ss[w0 + 1][tid]), red_ss[w0 + 2][tid]),
                                       red_ss[w0 + 3][tid]);
            ss_acc = __fadd_rn(ss_acc, ss);
        }

#pragma unroll
        for (int grp = 0; grp < kMixGroups; ++grp) {
            const int mix = grp * kWarps + warp;
            const uint4 wq = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) mix * flat + col0) + lane);
            const uint16_t wsc = __ldg(scales + (size_t) mix * n_groups + slice * 16 + (lane >> 1));
            float wf[16];
            i8x4(wq.x, wf);
            i8x4(wq.y, wf + 4);
            i8x4(wq.z, wf + 8);
            i8x4(wq.w, wf + 12);
            const float sc = h2f(wsc);
            float v[kMaxTileTok];
            if (nt == kMaxTileTok) {
#pragma unroll
                for (int k = 0; k < kMaxTileTok; ++k) {
                    const float4 x0 = xs4[k][lane];
                    const float4 x1 = xs4[k][kXsStride4 + lane];
                    const float4 x2 = xs4[k][2 * kXsStride4 + lane];
                    const float4 x3 = xs4[k][3 * kXsStride4 + lane];
                    v[k] = __fmul_rn(sc, dot16(wf, x0, x1, x2, x3));
                }
            } else {
#pragma unroll
                for (int k = 0; k < kMaxTileTok; ++k) {
                    if (k < nt) {
                        const float4 x0 = xs4[k][lane];
                        const float4 x1 = xs4[k][kXsStride4 + lane];
                        const float4 x2 = xs4[k][2 * kXsStride4 + lane];
                        const float4 x3 = xs4[k][3 * kXsStride4 + lane];
                        v[k] = __fmul_rn(sc, dot16(wf, x0, x1, x2, x3));
                    } else {
                        v[k] = 0.f;
                    }
                }
            }
            const float tot = tsum<kMaxTileTok>(v, lane);
            if ((lane & 3) == 0 && (lane >> 2) < nt) dot_acc[grp] = __fadd_rn(dot_acc[grp], tot);
        }
        __syncthreads();
    }

    if (tid < nt) ws[((size_t) (t0 + tid) * kHcSplits + split) * kSlots + kHcCoef] = ss_acc;
    const int k_out = lane >> 2;
    if ((lane & 3) == 0 && k_out < nt) {
        float* part = ws + ((size_t) (t0 + k_out) * kHcSplits + split) * kSlots;
#pragma unroll
        for (int grp = 0; grp < kMixGroups; ++grp) part[grp * kWarps + warp] = dot_acc[grp];
    }
}

__global__ void __launch_bounds__(128)
hc8_coef_splits_kernel(const float* ws, const float* __restrict__ scale, const float* __restrict__ base, int flat,
                       int n_tokens, float rms_eps, float hc_eps, int iters, float* __restrict__ coef) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float mix_s[4][32];
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int tok = (int) blockIdx.x * 4 + warp;
    if (tok >= n_tokens) return;
    const float* tok_ws = ws + (size_t) tok * kHcSplits * kSlots;
    float ss = 0.f;
#pragma unroll
    for (int sp = 0; sp < kHcSplits; ++sp) ss = __fadd_rn(ss, tok_ws[(size_t) sp * kSlots + kHcCoef]);
    float dot_lane = 0.f;
    if (lane < kHcCoef) {
#pragma unroll
        for (int sp = 0; sp < kHcSplits; ++sp) dot_lane = __fadd_rn(dot_lane, tok_ws[(size_t) sp * kSlots + lane]);
    }
    hc_coef_from_sums(dot_lane, ss, scale, base, flat, rms_eps, hc_eps, iters, coef + (size_t) tok * kHcCoef,
                      mix_s[warp]);
}

// Fused hc_post + hc_pre + rms_norm_rows: computes updated streams `x_out` (optional), collapsed row `cur`
// (optional), and normed row `out` in one PDL launch with the exact arithmetic and reduction order of
// hc_post + hc_pre_rms_norm.
__global__ void __launch_bounds__(kThreads)
hc_post_pre_rms_norm_kernel(const float* __restrict__ w, int n, float eps, const float* f, const float* x,
                            const float* coef, int coef_stride, float* x_out, float* cur, float* out) {
    const int n4 = n >> 2;
    float4 wv[kNormMaxVec];
#pragma unroll
    for (int c = 0; c < kNormMaxVec; ++c) {
        const int i = (int) threadIdx.x + c * kThreads;
        if (i < n4) wv[c] = make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
    }

    pdl_wait();
    pdl_launch_dependents();

    __shared__ float red[kWarps];
    const int t = (int) blockIdx.x;
    const float* cf = coef + (size_t) t * coef_stride;
    float pre[kHcMult], post[kHcMult], comb[kHcMult][kHcMult];
#pragma unroll
    for (int d = 0; d < kHcMult; ++d) {
        pre[d] = cf[d];
        post[d] = cf[4 + d];
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) comb[s][d] = cf[8 + s * 4 + d];
    }

    const float4* ft = reinterpret_cast<const float4*>(f + (size_t) t * n);
    const float4* xt = reinterpret_cast<const float4*>(x + (size_t) t * kHcMult * n);
    float4* xot = x_out ? reinterpret_cast<float4*>(x_out + (size_t) t * kHcMult * n) : nullptr;
    float4* curt = cur ? reinterpret_cast<float4*>(cur + (size_t) t * n) : nullptr;
    float4* outt = reinterpret_cast<float4*>(out + (size_t) t * n);

    float4 v[kNormMaxVec];
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < kNormMaxVec; ++c) {
        const int i = (int) threadIdx.x + c * kThreads;
        if (i < n4) {
            const float4 fv = ft[i];
            float4 xs[kHcMult];
#pragma unroll
            for (int s = 0; s < kHcMult; ++s) xs[s] = xt[(size_t) s * n4 + i];
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int d = 0; d < kHcMult; ++d) {
                float4 o = make_float4(fv.x * post[d], fv.y * post[d], fv.z * post[d], fv.w * post[d]);
#pragma unroll
                for (int s = 0; s < kHcMult; ++s) {
                    o.x = fmaf(xs[s].x, comb[s][d], o.x);
                    o.y = fmaf(xs[s].y, comb[s][d], o.y);
                    o.z = fmaf(xs[s].z, comb[s][d], o.z);
                    o.w = fmaf(xs[s].w, comb[s][d], o.w);
                }
                if (xot) xot[(size_t) d * n4 + i] = o;
                if (d == 0) {
                    acc = make_float4(o.x * pre[0], o.y * pre[0], o.z * pre[0], o.w * pre[0]);
                } else {
                    acc.x = fmaf(o.x, pre[d], acc.x);
                    acc.y = fmaf(o.y, pre[d], acc.y);
                    acc.z = fmaf(o.z, pre[d], acc.z);
                    acc.w = fmaf(o.w, pre[d], acc.w);
                }
            }
            v[c] = acc;
            if (curt) curt[i] = acc;
            ss = fmaf(acc.x, acc.x, ss);
            ss = fmaf(acc.y, acc.y, ss);
            ss = fmaf(acc.z, acc.z, ss);
            ss = fmaf(acc.w, acc.w, ss);
        }
    }

    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) tot += red[i];
    const float scale = rsqrtf(tot / (float) n + eps);
#pragma unroll
    for (int c = 0; c < kNormMaxVec; ++c) {
        const int i = (int) threadIdx.x + c * kThreads;
        if (i < n4) {
            outt[i] = make_float4(v[c].x * scale * wv[c].x, v[c].y * scale * wv[c].y, v[c].z * scale * wv[c].z,
                                  v[c].w * scale * wv[c].w);
        }
    }
}

// Fused hc_post_pre_rms_norm with optional deferred device-MoE all-hit weighted sum (`kHasWsum`) and optional extra
// normed output sinks (`out_q8`, `out_copy`, `out_host`). Bitwise identical to the unfused sequence.
template <int kVecs, bool kHasWsum>
__global__ void __launch_bounds__(kThreads)
hc_post_pre_rms_norm_fused_kernel(const float* __restrict__ w, int n, float eps, const float* f, const float* x,
                                  const float* coef, int coef_stride, float* x_out, float* cur, float* out,
                                  HcNormSinks sinks, HcPostDevWsum wsum) {
    pdl_wait();
    pdl_launch_dependents();

    __shared__ float red[kWarps];
    __shared__ float s_cf[24];
    __shared__ int32_t s_wsum_ids[8];
    __shared__ float s_wsum_w[8];
    __shared__ int s_all_hits;

    const int t = (int) blockIdx.x;
    const int n4 = n >> 2;
    const float* cf = coef + (size_t) t * coef_stride;
    if (threadIdx.x < 24) s_cf[threadIdx.x] = cf[threadIdx.x];

    if constexpr (kHasWsum) {
        if (threadIdx.x == 0) {
            s_all_hits = (wsum.d_n_misses != nullptr && *wsum.d_n_misses == 0) ? 1 : 0;
        }
        if ((int) threadIdx.x < wsum.n_rows && (int) threadIdx.x < 8) {
            const int r = t * wsum.n_rows + (int) threadIdx.x;
            s_wsum_ids[threadIdx.x] = wsum.ids[r];
            s_wsum_w[threadIdx.x] = wsum.w[r];
        }
    }
    __syncthreads();

    const bool all_hits = kHasWsum && (s_all_hits != 0);
    const int wsum_k = kHasWsum ? (wsum.n_rows < 8 ? wsum.n_rows : 8) : 0;

    const float4* ft = reinterpret_cast<const float4*>(f + (size_t) t * n);
    const float4* xt = reinterpret_cast<const float4*>(x + (size_t) t * kHcMult * n);
    float4* xot = x_out ? reinterpret_cast<float4*>(x_out + (size_t) t * kHcMult * n) : nullptr;
    float4* curt = cur ? reinterpret_cast<float4*>(cur + (size_t) t * n) : nullptr;
    float4* outt = reinterpret_cast<float4*>(out + (size_t) t * n);
    float4* copyt = sinks.out_copy ? reinterpret_cast<float4*>(sinks.out_copy + (size_t) t * n) : nullptr;
    float4* hostt = sinks.out_host ? reinterpret_cast<float4*>(sinks.out_host + (size_t) t * n) : nullptr;
    Q81Fm* out_q8 = static_cast<Q81Fm*>(sinks.out_q8);

    float4 v[kVecs];
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
        const int i = (int) threadIdx.x + c * kThreads;
        if (i < n4) {
            float4 fv;
            if constexpr (kHasWsum) {
                if (all_hits) {
                    float sx = 0.f, sy = 0.f, sz = 0.f, sw = 0.f;
                    for (int k = 0; k < wsum_k; ++k) {
                        const int32_t eid = s_wsum_ids[k];
                        const float wk = s_wsum_w[k];
                        const float4 vk =
                            eid >= 0
                                ? reinterpret_cast<const float4*>(wsum.ex_rows + (size_t) (t * wsum_k + k) * n)[i]
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                        sx = fmaf(wk, vk.x, sx);
                        sy = fmaf(wk, vk.y, sy);
                        sz = fmaf(wk, vk.z, sz);
                        sw = fmaf(wk, vk.w, sw);
                    }
                    if (wsum.add) {
                        const float4 av = reinterpret_cast<const float4*>(wsum.add + (size_t) t * n)[i];
                        fv = make_float4(sx + av.x, sy + av.y, sz + av.z, sw + av.w);
                    } else {
                        fv = make_float4(sx, sy, sz, sw);
                    }
                } else {
                    fv = ft[i];
                }
            } else {
                fv = ft[i];
            }
            float4 xs[kHcMult];
#pragma unroll
            for (int s = 0; s < kHcMult; ++s) xs[s] = xt[(size_t) s * n4 + i];
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int d = 0; d < kHcMult; ++d) {
                const float pd = s_cf[4 + d];
                float4 o = make_float4(fv.x * pd, fv.y * pd, fv.z * pd, fv.w * pd);
#pragma unroll
                for (int s = 0; s < kHcMult; ++s) {
                    const float csd = s_cf[8 + s * 4 + d];
                    o.x = fmaf(xs[s].x, csd, o.x);
                    o.y = fmaf(xs[s].y, csd, o.y);
                    o.z = fmaf(xs[s].z, csd, o.z);
                    o.w = fmaf(xs[s].w, csd, o.w);
                }
                if (xot) xot[(size_t) d * n4 + i] = o;
                const float pr = s_cf[d];
                if (d == 0) {
                    acc = make_float4(o.x * pr, o.y * pr, o.z * pr, o.w * pr);
                } else {
                    acc.x = fmaf(o.x, pr, acc.x);
                    acc.y = fmaf(o.y, pr, acc.y);
                    acc.z = fmaf(o.z, pr, acc.z);
                    acc.w = fmaf(o.w, pr, acc.w);
                }
            }
            v[c] = acc;
            if (curt) curt[i] = acc;
            ss = fmaf(acc.x, acc.x, ss);
            ss = fmaf(acc.y, acc.y, ss);
            ss = fmaf(acc.z, acc.z, ss);
            ss = fmaf(acc.w, acc.w, ss);
        }
    }

    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) tot += red[i];
    const float scale = rsqrtf(tot / (float) n + eps);
    const int lane8 = (int) (threadIdx.x & 7);
    const size_t q8_row = out_q8 ? (size_t) t * (size_t) (n >> 5) : 0;
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
        const int i = (int) threadIdx.x + c * kThreads;
        float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            const float4 wv = make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
            y = make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z, v[c].w * scale * wv.w);
            outt[i] = y;
            if (copyt) copyt[i] = y;
            if (hostt) hostt[i] = y;
        }
        if (out_q8) q8_1_store_fm_f4(y, out_q8, q8_row + (size_t) (i >> 3), lane8, i < n4);
    }
}

void launch_hc8_split_chunk(const float* x, const int8_t* codes, const uint16_t* scales, const float* hc_scale,
                            const float* hc_base, int n_tokens, int flat, int n_slices, const HcArgs& a, float* ws,
                            unsigned* cnt, float* coef, cudaStream_t st) {
    if (n_tokens == 1) {
        launch_pdl(hc8_mixes_split_kernel<1>, dim3(n_slices, kMixGroups, 1), dim3(kThreads), 0, st, codes, scales,
                   hc_scale, hc_base, x, flat, n_tokens, n_slices, a.rms_eps, a.hc_eps, a.sinkhorn_iters, ws, cnt,
                   coef);
    } else if (n_tokens == 2) {
        launch_pdl(hc8_mixes_split_kernel<2>, dim3(n_slices, kMixGroups, 1), dim3(kThreads), 0, st, codes, scales,
                   hc_scale, hc_base, x, flat, n_tokens, n_slices, a.rms_eps, a.hc_eps, a.sinkhorn_iters, ws, cnt,
                   coef);
    } else if (n_tokens <= 4) {
        launch_pdl(hc8_mixes_split_kernel<4>, dim3(n_slices, kMixGroups, 1), dim3(kThreads), 0, st, codes, scales,
                   hc_scale, hc_base, x, flat, n_tokens, n_slices, a.rms_eps, a.hc_eps, a.sinkhorn_iters, ws, cnt,
                   coef);
    } else {
        const int n_tiles = (n_tokens + kMaxTileTok - 1) / kMaxTileTok;
        launch_pdl(hc8_mixes_split_kernel<kMaxTileTok>, dim3(n_slices, kMixGroups, n_tiles), dim3(kThreads), 0, st,
                   codes, scales, hc_scale, hc_base, x, flat, n_tokens, n_slices, a.rms_eps, a.hc_eps, a.sinkhorn_iters,
                   ws, cnt, coef);
    }
}

}  // namespace

void hc8_repack_q8_0(const void* q8_0, void* hc8_dst, int64_t n_blocks, void* stream) {
    if (n_blocks <= 0) return;
    const unsigned blocks = (unsigned) ((n_blocks + kWarps - 1) / kWarps);
    hc8_repack_q8_0_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(q8_0),
                                                                           static_cast<uint8_t*>(hc8_dst), n_blocks);
    if (!stream) cudaStreamSynchronize(nullptr);
}

bool hc8_repack_q8_0_inplace(const std::pair<void*, int64_t>* items, size_t count, std::string& err) {
    if (count == 0) return true;
    int64_t max_blocks = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!items[i].first || items[i].second <= 0) {
            err = "hc8 repack: invalid item";
            return false;
        }
        if (items[i].second > max_blocks) max_blocks = items[i].second;
    }
    void* tmp = nullptr;
    const size_t tmp_bytes = (size_t) max_blocks * kHc8BlockBytes;
    if (cudaMalloc(&tmp, tmp_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "hc8 repack: out of device memory";
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < count; ++i) {
        const size_t bytes = (size_t) items[i].second * kHc8BlockBytes;
        const unsigned blocks = (unsigned) ((items[i].second + kWarps - 1) / kWarps);
        hc8_repack_q8_0_kernel<<<blocks, kThreads>>>(static_cast<const uint8_t*>(items[i].first),
                                                     static_cast<uint8_t*>(tmp), items[i].second);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(items[i].first, tmp, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            ok = false;
            break;
        }
    }
    if (ok && cudaStreamSynchronize(nullptr) != cudaSuccess) ok = false;
    cudaFree(tmp);
    if (!ok) {
        (void) cudaGetLastError();
        err = "hc8 repack: CUDA failure";
        return false;
    }
    return true;
}

void hc_mixes_hc8(const float* x, const void* hc_fn_hc8, const float* hc_scale, const float* hc_base, int n_tokens,
                  const HcArgs& a, float* workspace, float* coef, void* stream) {
    if (n_tokens <= 0) return;
    const int flat = kHcMult * a.n_embd;
    if (flat % kSlice != 0 || flat / kSlice > kMaxSlices || a.sinkhorn_iters < 1)
        throw std::invalid_argument("hc_mixes_hc8: geometry");
    if (!workspace) throw std::invalid_argument("hc_mixes_hc8: null workspace");
    const int n_slices = flat / kSlice;
    const auto* codes = static_cast<const int8_t*>(hc_fn_hc8);
    const auto* scales = reinterpret_cast<const uint16_t*>(codes + (size_t) kHcCoef * flat);
    unsigned* cnt = reinterpret_cast<unsigned*>(workspace);
    float* partials = workspace + kHc8CounterPadFloats;
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tokens >= 128 && (n_slices % kHcSplits) == 0) {
        const int sp_len = n_slices / kHcSplits;
        launch_pdl(hc8_mixes_prompt_partial_kernel, dim3(kHcSplits, (n_tokens + kMaxTileTok - 1) / kMaxTileTok),
                   dim3(kThreads), 0, st, codes, scales, x, flat, n_tokens, sp_len, partials);
        launch_pdl(hc8_coef_splits_kernel, dim3((n_tokens + 3) / 4), dim3(128), 0, st, partials, hc_scale, hc_base,
                   flat, n_tokens, a.rms_eps, a.hc_eps, a.sinkhorn_iters, coef);
    } else {
        for (int off = 0; off < n_tokens; off += kMaxSplitTok) {
            const int chunk = (n_tokens - off < kMaxSplitTok) ? (n_tokens - off) : kMaxSplitTok;
            launch_hc8_split_chunk(x + (size_t) off * flat, codes, scales, hc_scale, hc_base, chunk, flat, n_slices, a,
                                   partials, cnt, coef + (size_t) off * kHcCoef, st);
        }
    }
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_mixes_hc8_prompt(const float* x, const void* hc_fn_hc8, const float* hc_scale, const float* hc_base,
                         int n_tokens, const HcArgs& a, float* workspace, float* coef, void* stream) {
    hc_mixes_hc8(x, hc_fn_hc8, hc_scale, hc_base, n_tokens, a, workspace, coef, stream);
}

void hc_post_pre_rms_norm(const float* f, const float* x, const float* coef, int coef_stride, const float* w,
                          int n_tokens, int n, float eps, float* x_out, float* cur, float* out, void* stream) {
    if (n_tokens <= 0) return;
    if (n % 4 || n > 4 * kNormMaxVec * kThreads) throw std::invalid_argument("hc_post_pre_rms_norm: unsupported width");
    launch_pdl(hc_post_pre_rms_norm_kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, w, n, eps, f, x,
               coef, coef_stride, x_out, cur, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_post_pre_rms_norm_fused(const float* f, const float* x, const float* coef, int coef_stride, const float* w,
                                int n_tokens, int n, float eps, float* x_out, float* cur, float* out,
                                const HcNormSinks& sinks, const HcPostDevWsum& wsum, void* stream) {
    if (n_tokens <= 0) return;
    if (n % 4 || n > 4 * kNormMaxVec * kThreads)
        throw std::invalid_argument("hc_post_pre_rms_norm_fused: unsupported width");
    if (sinks.out_q8 && (n % 32) != 0)
        throw std::invalid_argument("hc_post_pre_rms_norm_fused: out_q8 requires n % 32 == 0");
    const bool has_wsum = wsum.d_n_misses != nullptr;
    if (has_wsum && (!wsum.ex_rows || !wsum.w || !wsum.ids || wsum.n_rows < 1 || wsum.n_rows > 8))
        throw std::invalid_argument("hc_post_pre_rms_norm_fused: invalid deferred wsum descriptor");
    if (!has_wsum && !sinks.out_q8 && !sinks.out_copy && !sinks.out_host) {
        hc_post_pre_rms_norm(f, x, coef, coef_stride, w, n_tokens, n, eps, x_out, cur, out, stream);
        return;
    }
    if (n == 5120) {
        const auto kernel =
            has_wsum ? hc_post_pre_rms_norm_fused_kernel<5, true> : hc_post_pre_rms_norm_fused_kernel<5, false>;
        launch_pdl(kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, w, n, eps, f, x, coef, coef_stride,
                   x_out, cur, out, sinks, wsum);
    } else {
        const auto kernel = has_wsum ? hc_post_pre_rms_norm_fused_kernel<kNormMaxVec, true>
                                     : hc_post_pre_rms_norm_fused_kernel<kNormMaxVec, false>;
        launch_pdl(kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, w, n, eps, f, x, coef, coef_stride,
                   x_out, cur, out, sinks, wsum);
    }
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
