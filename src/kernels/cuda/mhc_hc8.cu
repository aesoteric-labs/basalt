// src/kernels/cuda/mhc_hc8.cu - repacked 8-bit hyper-connection mixes (hc8) with fused Sinkhorn epilogue and
// PDL pre-wait weight prefetch, plus fused hc_post + hc_pre + rms_norm_rows.
//
// The planar hc8 layout (16-byte aligned int8 codes followed by one fp16 scale per 32 codes) and branchless i8x4
// byte_perm conversion are adapted from Strata (MIT License).
// The mHC Sinkhorn and stream collapse/expansion formulas are adapted from llama.cpp (MIT License,
// Copyright (c) 2023-2026 The ggml authors).
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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
constexpr int kMaxSlots = 256;
constexpr int kMaxSlices = 64;           // flat <= 32768 (n_embd <= 8192)
constexpr int kNormMaxVec = 8;           // float4 per thread: n <= 4 * kNormMaxVec * kThreads = 8192

static_assert(kHcCoef == kMixGroups * kWarps, "kHcCoef must equal kMixGroups * kWarps");
static_assert(kSlice == 32 * 16 && kSlice % kHc8Group == 0, "hc8 slice geometry");

// Per-(device, stream) arrival counters for fused single-launch hc8_mixes_split_kernel; CUDA zero-initializes them
// at module load and each winning CTA resets its tile counter to 0 before exiting.
__device__ unsigned g_hc8_cnt[kMaxSlots][kMaxTiles];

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

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoidf_hc(float v) { return 1.f / (1.f + expf(-v)); }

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
    v = v / sm + hc_eps;
    for (int it = 0; it < iters; ++it) {
        if (it > 0) {
            float r = v + __shfl_xor_sync(0xffffffffu, v, 1);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            v = v / (r + hc_eps);
        }
        float c = v + __shfl_xor_sync(0xffffffffu, v, 4);
        c += __shfl_xor_sync(0xffffffffu, c, 8);
        v = v / (c + hc_eps);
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
// Constant hc8 weights are prefetched and decoded before pdl_wait(); producer activations `x`, workspace `ws`, and
// arrival counter `cnt` are accessed strictly after pdl_wait(). The last arriving CTA per tile runs Sinkhorn for all
// tokens in the tile (1 warp/token) and resets its counter to 0.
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

    // Pre-wait constant weight prefetch (5 regs live across pdl_wait; decoded while x loads are in flight).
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

    for (int k = k0; k < nt; k += 2) {
        const float4 a = reinterpret_cast<const float4*>(x + (size_t) (t0 + k) * flat + col0)[i4];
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
    float wf[16];
    i8x4(wq.x, wf);
    i8x4(wq.y, wf + 4);
    i8x4(wq.z, wf + 8);
    i8x4(wq.w, wf + 12);
    const float sc = h2f(wsc);
    __syncthreads();

    if (grp == 0 && tid < nt) {
        const int w0 = (tid & 1) * 4;
        const float ss = __fadd_rn(__fadd_rn(__fadd_rn(red_ss[w0][tid], red_ss[w0 + 1][tid]), red_ss[w0 + 2][tid]),
                                   red_ss[w0 + 3][tid]);
        ws[((size_t) (t0 + tid) * n_slices + slice) * kSlots + kHcCoef] = ss;
    }

    for (int k = 0; k < nt; ++k) {
        const float4 x0 = xs4[k][lane];
        const float4 x1 = xs4[k][kXsStride4 + lane];
        const float4 x2 = xs4[k][2 * kXsStride4 + lane];
        const float4 x3 = xs4[k][3 * kXsStride4 + lane];
        float v = __fmul_rn(sc, dot16(wf, x0, x1, x2, x3));
        v = warp_sum_rn(v);
        if (lane == 0) ws[((size_t) (t0 + k) * n_slices + slice) * kSlots + mix] = v;
    }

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
    float ss = 0.f;
    for (int s = 0; s < n_slices; ++s) ss = __fadd_rn(ss, __ldcg(tok_ws + (size_t) s * kSlots + kHcCoef));
    float dot_lane = 0.f;
    if (lane < kHcCoef) {
        for (int s = 0; s < n_slices; ++s) dot_lane = __fadd_rn(dot_lane, __ldcg(tok_ws + (size_t) s * kSlots + lane));
    }
    hc_coef_from_sums(dot_lane, ss, hc_scale, hc_base, flat, rms_eps, hc_eps, iters, coef + (size_t) tok * kHcCoef,
                      mix_s[warp]);
}

// Single-pass prompt hc8 mixes: 1 CTA per 8 tokens, 0 workspace, looping slices 0..n_slices-1 in exact order so
// outputs are bitwise identical to hc8_mixes_split_kernel across all widths and token positions.
__global__ void __launch_bounds__(kThreads)
hc8_mixes_prompt_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                        const float* __restrict__ hc_scale, const float* __restrict__ hc_base, const float* x, int flat,
                        int n_tokens, int n_slices, float rms_eps, float hc_eps, int iters, float* coef) {
    pdl_wait();
    pdl_launch_dependents();

    __shared__ __align__(16) float4 xs4[kMaxTileTok][4 * kXsStride4];
    __shared__ float red_ss[kWarps][kMaxTileTok];
    __shared__ float dot_s[kMaxTileTok][kHcCoef];
    __shared__ float ss_s[kMaxTileTok];
    __shared__ float mix_s[kMaxTileTok][32];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int t0 = (int) blockIdx.x * kMaxTileTok;
    const int nt = min(kMaxTileTok, n_tokens - t0);
    const int i4 = tid & 127, k0 = tid >> 7;
    const int dst_idx = (i4 & 3) * kXsStride4 + (i4 >> 2);
    const int n_groups = flat / kHc8Group;

    if (tid < kMaxTileTok * kHcCoef) dot_s[tid / kHcCoef][tid % kHcCoef] = 0.f;
    if (tid < kMaxTileTok) ss_s[tid] = 0.f;
    __syncthreads();

    for (int slice = 0; slice < n_slices; ++slice) {
        const int col0 = slice * kSlice;
        for (int k = k0; k < nt; k += 2) {
            const float4 a = reinterpret_cast<const float4*>(x + (size_t) (t0 + k) * flat + col0)[i4];
            xs4[k][dst_idx] = a;
            float q = __fmul_rn(a.x, a.x);
            q = __fmaf_rn(a.y, a.y, q);
            q = __fmaf_rn(a.z, a.z, q);
            q = __fmaf_rn(a.w, a.w, q);
            q = warp_sum_rn(q);
            if (lane == 0) red_ss[warp][k] = q;
        }
        __syncthreads();

        if (tid < nt) {
            const int w0 = (tid & 1) * 4;
            const float ss = __fadd_rn(__fadd_rn(__fadd_rn(red_ss[w0][tid], red_ss[w0 + 1][tid]), red_ss[w0 + 2][tid]),
                                       red_ss[w0 + 3][tid]);
            ss_s[tid] = __fadd_rn(ss_s[tid], ss);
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
            for (int k = 0; k < nt; ++k) {
                const float4 x0 = xs4[k][lane];
                const float4 x1 = xs4[k][kXsStride4 + lane];
                const float4 x2 = xs4[k][2 * kXsStride4 + lane];
                const float4 x3 = xs4[k][3 * kXsStride4 + lane];
                float v = __fmul_rn(sc, dot16(wf, x0, x1, x2, x3));
                v = warp_sum_rn(v);
                if (lane == 0) dot_s[k][mix] = __fadd_rn(dot_s[k][mix], v);
            }
        }
        __syncthreads();
    }

    if (warp >= nt) return;
    const float dot_lane = (lane < kHcCoef) ? dot_s[warp][lane] : 0.f;
    hc_coef_from_sums(dot_lane, ss_s[warp], hc_scale, hc_base, flat, rms_eps, hc_eps, iters,
                      coef + (size_t) (t0 + warp) * kHcCoef, mix_s[warp]);
}

// Fused hc_post + hc_pre + rms_norm_rows: prefetches constant norm weight `w` before pdl_wait(), then computes
// updated streams `x_out` (optional), collapsed row `cur` (optional), and normed row `out` in one pass with the
// exact arithmetic and reduction order of hc_post + hc_pre_rms_norm.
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

unsigned* hc8_counters(cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        throw std::runtime_error("hc_mixes_hc8: invalid CUDA device");
    }
    static std::mutex mu;
    static void* base[64] = {};
    static std::vector<cudaStream_t> streams[64];
    std::lock_guard<std::mutex> lk(mu);
    if (base[dev] == nullptr) {
        if (cudaGetSymbolAddress(&base[dev], g_hc8_cnt) != cudaSuccess || base[dev] == nullptr) {
            (void) cudaGetLastError();
            base[dev] = nullptr;
            throw std::runtime_error("hc_mixes_hc8: cannot resolve counter symbol");
        }
        streams[dev].push_back(nullptr);  // slot 0 reserved for the default stream
    }
    auto& v = streams[dev];
    size_t idx = 0;
    while (idx < v.size() && v[idx] != st) ++idx;
    if (idx == v.size()) {
        if (v.size() >= (size_t) kMaxSlots) throw std::runtime_error("hc_mixes_hc8: too many concurrent streams");
        v.push_back(st);
    }
    return reinterpret_cast<unsigned*>(base[dev]) + idx * kMaxTiles;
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
    // Warm counter symbol address on this device before any graph capture runs.
    try {
        (void) hc8_counters(nullptr);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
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
    const int n_slices = flat / kSlice;
    const auto* codes = static_cast<const int8_t*>(hc_fn_hc8);
    const auto* scales = reinterpret_cast<const uint16_t*>(codes + (size_t) kHcCoef * flat);
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tokens >= 128) {
        launch_pdl(hc8_mixes_prompt_kernel, dim3((n_tokens + kMaxTileTok - 1) / kMaxTileTok), dim3(kThreads), 0, st,
                   codes, scales, hc_scale, hc_base, x, flat, n_tokens, n_slices, a.rms_eps, a.hc_eps, a.sinkhorn_iters,
                   coef);
    } else if (n_tokens <= kMaxSplitTok) {
        unsigned* cnt = hc8_counters(st);
        launch_hc8_split_chunk(x, codes, scales, hc_scale, hc_base, n_tokens, flat, n_slices, a, workspace, cnt, coef,
                               st);
    } else {
        // 65..127 tokens: two split-slice chunks of <= 64 tokens (fits existing hc_mixes_workspace_floats and
        // saturates all SMs while staying bitwise identical to every other width).
        unsigned* cnt = hc8_counters(st);
        launch_hc8_split_chunk(x, codes, scales, hc_scale, hc_base, kMaxSplitTok, flat, n_slices, a, workspace, cnt,
                               coef, st);
        launch_hc8_split_chunk(x + (size_t) kMaxSplitTok * flat, codes, scales, hc_scale, hc_base,
                               n_tokens - kMaxSplitTok, flat, n_slices, a, workspace, cnt,
                               coef + (size_t) kMaxSplitTok * kHcCoef, st);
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

}  // namespace basalt::kernels
