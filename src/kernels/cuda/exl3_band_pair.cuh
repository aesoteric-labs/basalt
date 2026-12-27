// src/kernels/cuda/exl3_band_pair.cuh - fused band-pair cp.async.cg multi-rate PAIR1 kernel for exl3_kernels.cu.
// Processes contiguous even/odd band pairs (2k, 2k+1) in one block, streams 16-byte chunks into warp-private SMEM
// with a 2-stage cp.async.cg pipeline, reuses transformed activations 2x across both bands, and stays zero-spill
// (STACK:0) across both NARROW (nc <= 4) and 1-pass WIDE (nc = 5..8) paths.
#pragma once

#include "exl3_rows.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint4*) smem_ptr = __ldg((const uint4*) glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Block-uniform + lane-private PAIR1 window parameters computed once per group (prevents LICM from hoisting
// 12 separate FastPairLaneWin tables out of the switch and spilling ~176 B to local stack).
struct SharedPairWin {
    int idx[4];
    int sh[2];
    uint32_t d[3];
    __device__ __forceinline__ SharedPairWin(int lane, int n) {
        const int W = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        if (n <= 42) {
            const int e = e0 + e7;
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            idx[2] = 0;
            idx[3] = 0;
            sh[0] = ((hi + 1) << 5) - e;
            sh[1] = 0;
            d[0] = (uint32_t) (e7 - e1);
            d[1] = (uint32_t) (e7 - e3);
            d[2] = (uint32_t) (e7 - e5);
        } else {
            const int ea = e0 + e3, eb = e0 + e7;
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            idx[3] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            d[0] = (uint32_t) (e3 - e1);
            d[1] = (uint32_t) (e7 - e5);
            d[2] = 0;
        }
    }
    static __device__ __forceinline__ uint32_t ext16(uint32_t v, int o) {
        if (o == 0) return v & 0xffffu;
        if (o == 8) return __byte_perm(v, 0u, 0x4421);
        if (o == 16) return v >> 16;
        return (v >> o) & 0xffffu;
    }
    template<int N>
    __device__ __forceinline__ void states_static(const uint32_t (&w)[LaneWin<0, N>::NW], uint32_t (&st)[8]) const {
        if constexpr (LaneWin<0, N>::kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
#pragma unroll
            for (int i = 1; i < 8; i += 2) st[i] = ext16(v, pair_step_end(N, 7) - pair_step_end(N, i));
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
                st[4 * g + 1] = ext16(v, pair_step_end(N, 4 * g + 3) - pair_step_end(N, 4 * g + 1));
                st[4 * g + 3] = v & 0xffffu;
            }
        }
    }
    template<int KIND>
    __device__ __forceinline__ void frag_dyn(const uint32_t (&w)[KIND == 1 ? 2 : 4], uint32_t mult, uint32_t mask0,
                                             uint32_t mask1, uint32_t (&a)[4]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3(bfe16(v, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v, d[2]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(bfe16(v, d[1]), mult, mask0, mask1);
            a[3] = pair_bits_rot3(v & 0xffffu, mult, mask0, mask1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3(bfe16(v0, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v1, d[1]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(v0 & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v1 & 0xffffu, mult, mask0, mask1);
        }
    }
};

// 2-stage cp.async.cg band-pair inner loop (NARROW: nc <= 4, compile-time rate N).
template<int N>
__device__ __forceinline__ void band_pair_cpasync_narrow_static(
    const uint32_t* __restrict__ pair_tiles, const SharedPairWin& lw, int b0, int b1,
    const uint2* __restrict__ xh, const float* __restrict__ inv0, const float* __restrict__ inv1,
    uint32_t (*wsmem)[256], int lane, bool preloaded_stage0, float (&rh0)[4], float (&rh1)[4]) {
    constexpr int W = N >> 1;
    constexpr int NW = LaneWin<0, N>::NW;

    if (b0 < b1) {
        auto issue_half = [&](int stage, int hidx) {
            const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) N);
            uint4* dst4 = (uint4*) wsmem[stage];
            if (lane < N) cp_async_cg_16(dst4 + lane, src4 + lane);
            if constexpr (N > 32) {
                if (lane + 32 < N) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            }
            cp_async_commit();
        };
        if (!preloaded_stage0) issue_half(0, 2 * b0);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[stage];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur + i * N;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[NW], st[8], a[4];
#pragma unroll
                    for (int j = 0; j < NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.states_static<N>(w0, st);
                    tile_frag<0, N>(st, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
#pragma unroll
                    for (int j = 0; j < NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.states_static<N>(w0, st);
                    tile_frag<0, N>(st, a);
                    mma16816(dh1, a, h[i].x, h[i].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
}

// 2-stage cp.async.cg band-pair inner loop (NARROW: nc <= 4, dynamic rate N for non-specialized rates).
template<int KIND>
__device__ __forceinline__ void band_pair_cpasync_narrow_dyn(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    const SharedPairWin& lw, int b0, int b1, const uint2* __restrict__ xh, const float* __restrict__ inv0,
    const float* __restrict__ inv1, uint32_t (*wsmem)[256], int lane, bool preloaded_stage0,
    float (&rh0)[4], float (&rh1)[4]) {
    constexpr int NW = KIND == 1 ? 2 : 4;
    const int W = n >> 1;

    if (b0 < b1) {
        auto issue_half = [&](int stage, int hidx) {
            const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
            uint4* dst4 = (uint4*) wsmem[stage];
            if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
        };
        if (!preloaded_stage0) issue_half(0, 2 * b0);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[stage];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[NW], a[4];
#pragma unroll
                    for (int j = 0; j < NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag_dyn<KIND>(w0, mult, mask0, mask1, a);
                    mma16816(dh0, a, hv.x, hv.y);
#pragma unroll
                    for (int j = 0; j < NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag_dyn<KIND>(w0, mult, mask0, mask1, a);
                    mma16816(dh1, a, hv.x, hv.y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
}

// 2-stage cp.async.cg band-pair inner loop (WIDE: nc = 5..8, compile-time rate N in {40, 48, 56}).
// Stashes band-1 running sums rh1/rl1 in p0/p1 (8 floats/lane, bank-conflict-free) across b iterations
// so live register count stays strictly STACK:0 with zero extra shared memory.
template<int N>
__device__ __forceinline__ void band_pair_cpasync_wide_static_loop(
    const uint32_t* __restrict__ pair_tiles, const SharedPairWin& lw, int b0, int b1,
    const uint2* __restrict__ xh, const uint2* __restrict__ xl, const float* __restrict__ x_inv, size_t inv_off0,
    size_t inv_off1, float* p0, float* p1, uint32_t (*wsmem)[256], int lane, bool preloaded_stage0,
    float (&rh0)[4], float (&rl0)[4]) {
    constexpr int W = N >> 1;
    constexpr int NW = LaneWin<0, N>::NW;
    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) N);
        uint4* dst4 = (uint4*) wsmem[stage];
        if (lane < N) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (N > 32) {
            if (lane + 32 < N) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (!preloaded_stage0) issue_half(0, 2 * b0);
    int stage = 0;
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        float dh0[4] = {0.f, 0.f, 0.f, 0.f};
        float dl0[4] = {0.f, 0.f, 0.f, 0.f};
        float dh1[4] = {0.f, 0.f, 0.f, 0.f};
        float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const bool has_next = (half == 0) || (b + 1 < b1);
            if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
            if (has_next) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncwarp();
            const uint32_t* cur = wsmem[stage];
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                const uint2 lv = __ldg(xl + 32 * b + 16 * half + 4 * i);
                const uint32_t* t0 = cur + i * N;
                const uint32_t* t1 = t0 + W;
                uint32_t w0[NW], st[8], a[4];
#pragma unroll
                for (int j = 0; j < NW; ++j) w0[j] = t0[lw.idx[j]];
                lw.states_static<N>(w0, st);
                tile_frag<0, N>(st, a);
                mma16816(dh0, a, hv.x, hv.y);
                mma16816(dl0, a, lv.x, lv.y);
#pragma unroll
                for (int j = 0; j < NW; ++j) w0[j] = t1[lw.idx[j]];
                lw.states_static<N>(w0, st);
                tile_frag<0, N>(st, a);
                mma16816(dh1, a, hv.x, hv.y);
                mma16816(dl1, a, lv.x, lv.y);
            }
            __syncwarp();
            stage ^= 1;
        }
        const float s0 = __ldg(x_inv + inv_off0 + b), s1 = __ldg(x_inv + inv_off1 + b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sc = j & 1 ? s1 : s0;
            rh0[j] = fmaf(dh0[j], sc, rh0[j]);
            rl0[j] = fmaf(dl0[j], sc, rl0[j]);
            p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
            p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
        }
    }
}

// 2-stage cp.async.cg band-pair inner loop (WIDE: nc = 5..8, dynamic rate N for non-specialized PAIR1 rates).
template<int KIND>
__device__ __forceinline__ void band_pair_cpasync_wide_dyn_loop(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    const SharedPairWin& lw, int b0, int b1, const uint2* __restrict__ xh, const uint2* __restrict__ xl,
    const float* __restrict__ x_inv, size_t inv_off0, size_t inv_off1, float* p0, float* p1, uint32_t (*wsmem)[256],
    int lane, bool preloaded_stage0, float (&rh0)[4], float (&rl0)[4]) {
    constexpr int NW = KIND == 1 ? 2 : 4;
    const int W = n >> 1;
    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        cp_async_commit();
    };
    if (!preloaded_stage0) issue_half(0, 2 * b0);
    int stage = 0;
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        float dh0[4] = {0.f, 0.f, 0.f, 0.f};
        float dl0[4] = {0.f, 0.f, 0.f, 0.f};
        float dh1[4] = {0.f, 0.f, 0.f, 0.f};
        float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const bool has_next = (half == 0) || (b + 1 < b1);
            if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
            if (has_next) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncwarp();
            const uint32_t* cur = wsmem[stage];
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                const uint2 lv = __ldg(xl + 32 * b + 16 * half + 4 * i);
                const uint32_t* t0 = cur + i * n;
                const uint32_t* t1 = t0 + W;
                uint32_t w0[NW], a[4];
#pragma unroll
                for (int j = 0; j < NW; ++j) w0[j] = t0[lw.idx[j]];
                lw.frag_dyn<KIND>(w0, mult, mask0, mask1, a);
                mma16816(dh0, a, hv.x, hv.y);
                mma16816(dl0, a, lv.x, lv.y);
#pragma unroll
                for (int j = 0; j < NW; ++j) w0[j] = t1[lw.idx[j]];
                lw.frag_dyn<KIND>(w0, mult, mask0, mask1, a);
                mma16816(dh1, a, hv.x, hv.y);
                mma16816(dl1, a, lv.x, lv.y);
            }
            __syncwarp();
            stage ^= 1;
        }
        const float s0 = __ldg(x_inv + inv_off0 + b), s1 = __ldg(x_inv + inv_off1 + b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sc = j & 1 ? s1 : s0;
            rh0[j] = fmaf(dh0[j], sc, rh0[j]);
            rl0[j] = fmaf(dl0[j], sc, rl0[j]);
            p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
            p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
        }
    }
}

// 2-stage cp.async.cg band-pair WIDE dispatcher (nc = 5..8): shares activation pointer setup and post-loop writeback
// across static specializations (N in {40, 48, 56}) and the dynamic fallback covering all 21 PAIR1 rates.
template<typename DynParamsFn>
__device__ __forceinline__ void band_pair_cpasync_wide(
    const uint32_t* __restrict__ pair_tiles, int n, DynParamsFn&& get_dyn_params, const SharedPairWin& lw, int b0,
    int b1, const ActRef& x, size_t row0, int nc, int n_in, float (*part0)[16], float (*part1)[16],
    uint32_t (*wsmem)[256], int lane, bool preloaded_stage0) {
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) (x.hi + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const size_t inv_off0 = (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const size_t inv_off1 = (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f};
        float rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part0[0][0];
        float* p1 = &part1[0][0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j * 32 + lane] = 0.f;
            p1[j * 32 + lane] = 0.f;
        }
        switch (n) {
            case 40:
                band_pair_cpasync_wide_static_loop<40>(pair_tiles, lw, b0, b1, xh, xl, x.inv, inv_off0, inv_off1, p0,
                                                       p1, wsmem, lane, preloaded_stage0, rh0, rl0);
                break;
            case 48:
                band_pair_cpasync_wide_static_loop<48>(pair_tiles, lw, b0, b1, xh, xl, x.inv, inv_off0, inv_off1, p0,
                                                       p1, wsmem, lane, preloaded_stage0, rh0, rl0);
                break;
            case 56:
                band_pair_cpasync_wide_static_loop<56>(pair_tiles, lw, b0, b1, xh, xl, x.inv, inv_off0, inv_off1, p0,
                                                       p1, wsmem, lane, preloaded_stage0, rh0, rl0);
                break;
            default: {
                uint32_t mult = 0, mask0 = 0, mask1 = 0;
                get_dyn_params(mult, mask0, mask1);
                if (n <= 42)
                    band_pair_cpasync_wide_dyn_loop<1>(pair_tiles, n, mult, mask0, mask1, lw, b0, b1, xh, xl, x.inv,
                                                       inv_off0, inv_off1, p0, p1, wsmem, lane, preloaded_stage0, rh0,
                                                       rl0);
                else
                    band_pair_cpasync_wide_dyn_loop<2>(pair_tiles, n, mult, mask0, mask1, lw, b0, b1, xh, xl, x.inv,
                                                       inv_off0, inv_off1, p0, p1, wsmem, lane, preloaded_stage0, rh0,
                                                       rl0);
                break;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run0[j] = rh0[j] + rl0[j];
            run1[j] = p0[j * 32 + lane] + p1[j * 32 + lane];
        }
        __syncwarp();
    }
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// Band-pair multi-rate NARROW kernel (nc <= 4): compile-time shifts & masks for core PAIR1 rates (with dynamic
// cp.async fallback covering all 21 PAIR1 rates), 2-stage cp.async.cg into warp-private SMEM aliased with the
// warp's post-loop reduction slice (`NarrowWarpSmem`), 2x activation reuse, and strictly zero register spills
// (`STACK:0` on both sm_86 and sm_120 across all NWARP). Splitting WIDE (nc = 5..8) into its own kernel and
// sharing `SharedPairWin` + activation pointers across the rate switch eliminates all LDL/STL spills inside the
// hot HMMA loops and shrinks NWARP=6 SMEM from 18 KiB to 12 KiB (50% occupancy).
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3)))
exl3_pair_bands_v8_narrow_kernel(PairV8Args a, bool skip_wide) {
    union NarrowWarpSmem {
        uint32_t wsmem[2][256];   // 2048 B: 2-stage cp.async buffer used only inside the b-loop
        float part[2][4][16];     //  512 B: nc <= 4 reduction buffer written only after the b-loop
    };
    alignas(16) __shared__ NarrowWarpSmem ws[NWARP];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int gid = lane >> 2, tig = lane & 3, eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) blockIdx.y < a.total_groups && b0 < b1) {
        int b_i = 0;
        while (b_i + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b_i].end) ++b_i;
        const PairV8Bucket& bk0 = a.buckets[b_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        const int cnt0 = a.grp_start[g0 + 1] - a.grp_start[g0];
        if (cnt0 > 0 && (!skip_wide || cnt0 <= 4)) {
            const int n0 = bk0.n;
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                                 (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
            const uint4* src4 = (const uint4*) t0;
            uint4* dst4 = (uint4*) ws[warp].wsmem[0];
            if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
            preloaded = true;
        }
    }
    pdl_wait();
    const int step = skip_wide ? 8 : 4;
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        const SharedPairWin lw(lane, n);
        for (int e = e0; e < e1; e += step) {
            const int rem = e1 - e;
            if (skip_wide && rem > 4) continue;
            const int nc = min(4, rem);
            const bool pre = preloaded && (gi == (int) blockIdx.y) && (e == e0);
            const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
            const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? xm.lo : xm.hi) + xrow) + tig;
            const float* __restrict__ inv0 = xm.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
            const float* __restrict__ inv1 = xm.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
            float rh0[4] = {0.f, 0.f, 0.f, 0.f};
            float rh1[4] = {0.f, 0.f, 0.f, 0.f};
            switch (n) {
                case 24: band_pair_cpasync_narrow_static<24>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 26: band_pair_cpasync_narrow_static<26>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 32: band_pair_cpasync_narrow_static<32>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 40: band_pair_cpasync_narrow_static<40>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 42: band_pair_cpasync_narrow_static<42>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 44: band_pair_cpasync_narrow_static<44>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 46: band_pair_cpasync_narrow_static<46>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 48: band_pair_cpasync_narrow_static<48>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 52: band_pair_cpasync_narrow_static<52>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 54: band_pair_cpasync_narrow_static<54>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 56: band_pair_cpasync_narrow_static<56>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 64: band_pair_cpasync_narrow_static<64>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                default:
                    if (n <= 42) band_pair_cpasync_narrow_dyn<1>(tiles, n, bk.mult, bk.mask0, bk.mask1, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1);
                    else band_pair_cpasync_narrow_dyn<2>(tiles, n, bk.mult, bk.mask0, bk.mask1, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1);
                    break;
            }
            float run0[4], run1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
                run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
            }
            if (tig < 2) {
                if (ec0 < nc) {
                    ws[warp].part[0][ec0][gid] = run0[0]; ws[warp].part[0][ec0][gid + 8] = run0[2];
                    ws[warp].part[1][ec0][gid] = run1[0]; ws[warp].part[1][ec0][gid + 8] = run1[2];
                }
                if (ec1 < nc) {
                    ws[warp].part[0][ec1][gid] = run0[1]; ws[warp].part[0][ec1][gid + 8] = run0[3];
                    ws[warp].part[1][ec1][gid] = run1[1]; ws[warp].part[1][ec1][gid + 8] = run1[3];
                }
            }
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = ws[0].part[s2][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += ws[w].part[s2][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + step < e1 || more_groups) __syncthreads();
        }
    }
}

// Band-pair multi-rate WIDE kernel (nc = 5..8, 1-pass for all 21 PAIR1 rates): dedicated instantiation so WIDE
// accumulators stay zero-spill (STACK:0) without inflating register pressure in the hot NARROW kernel.
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 4 : (NWARP == 5 ? 3 : (NWARP == 6 ? 3 : 2)))
exl3_pair_bands_v8_wide_kernel(PairV8Args a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) blockIdx.y < a.total_groups && b0 < b1) {
        int b_i = 0;
        while (b_i + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b_i].end) ++b_i;
        const PairV8Bucket& bk0 = a.buckets[b_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        if (a.grp_start[g0 + 1] - a.grp_start[g0] > 4) {
            const int n0 = bk0.n;
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                                 (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
            const uint4* src4 = (const uint4*) t0;
            uint4* dst4 = (uint4*) wsmem[warp][0];
            if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
            preloaded = true;
        }
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e1 - e0 <= 4) continue;
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        const SharedPairWin lw(lane, n);
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            if (nc <= 4) break;
            const bool pre = preloaded && (gi == (int) blockIdx.y) && (e == e0);
            band_pair_cpasync_wide(
                tiles, n,
                [&](uint32_t& mult, uint32_t& mask0, uint32_t& mask1) {
                    mult = bk.mult;
                    mask0 = bk.mask0;
                    mask1 = bk.mask1;
                },
                lw, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

// Device-planned band-pair multi-rate NARROW kernel (nc <= 4) for exl3_expert_grouped_v8_dev: reads per-group
// descriptor from `a.descs[a.ent_expert_ids[a.ent_dst[e0]]]` with zero host sync and zero register spills (`STACK:0`).
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3)))
exl3_pair_bands_v8_dev_narrow_kernel(PairV8DevArgs a, bool skip_wide) {
    union NarrowWarpSmem {
        uint32_t wsmem[2][256];
        float part[2][4][16];
    };
    alignas(16) __shared__ NarrowWarpSmem ws[NWARP];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int gid = lane >> 2, tig = lane & 3, eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    const int ng0 = *a.n_groups;
    if ((int) blockIdx.y < ng0 && b0 < b1) {
        const int e0 = a.grp_start[blockIdx.y];
        const int cnt0 = a.grp_start[blockIdx.y + 1] - e0;
        if (cnt0 > 0 && (!skip_wide || cnt0 <= 4)) {
            const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
            if (ex0 >= 0) {
                const Exl3ExpertDesc& d0 = a.descs[ex0];
                const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                const uint4* src4 = (const uint4*) t0;
                uint4* dst4 = (uint4*) ws[warp].wsmem[0];
                if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
                if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
                cp_async_commit();
                preloaded = true;
            }
        }
    }
    pdl_wait();
    const int step = skip_wide ? 8 : 4;
    for (int g = (int) blockIdx.y; g < *a.n_groups; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const int n = a.is_down ? (int) a.descs[ex].d_n : (int) a.descs[ex].gu_n;
        const size_t moff = a.is_down ? (size_t) a.descs[ex].down_off : (size_t) m * (size_t) a.descs[ex].up_off;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const SharedPairWin lw(lane, n);
        for (int e = e0; e < e1; e += step) {
            const int rem = e1 - e;
            if (skip_wide && rem > 4) continue;
            const int nc = min(4, rem);
            const bool pre = preloaded && (g == (int) blockIdx.y) && (e == e0);
            const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
            const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? xm.lo : xm.hi) + xrow) + tig;
            const float* __restrict__ inv0 = xm.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
            const float* __restrict__ inv1 = xm.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
            float rh0[4] = {0.f, 0.f, 0.f, 0.f};
            float rh1[4] = {0.f, 0.f, 0.f, 0.f};
            switch (n) {
                case 24: band_pair_cpasync_narrow_static<24>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 26: band_pair_cpasync_narrow_static<26>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 32: band_pair_cpasync_narrow_static<32>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 40: band_pair_cpasync_narrow_static<40>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 42: band_pair_cpasync_narrow_static<42>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 44: band_pair_cpasync_narrow_static<44>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 46: band_pair_cpasync_narrow_static<46>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 48: band_pair_cpasync_narrow_static<48>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 52: band_pair_cpasync_narrow_static<52>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 54: band_pair_cpasync_narrow_static<54>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 56: band_pair_cpasync_narrow_static<56>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                case 64: band_pair_cpasync_narrow_static<64>(tiles, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1); break;
                default: {
                    const Exl3ExpertDesc& dd = a.descs[a.ent_expert_ids[a.ent_dst[e0]]];
                    const uint32_t mult = a.is_down ? dd.d_mult : dd.gu_mult;
                    const uint32_t mask0 = a.is_down ? dd.d_mask0 : dd.gu_mask0;
                    const uint32_t mask1 = a.is_down ? dd.d_mask1 : dd.gu_mask1;
                    if (n <= 42) band_pair_cpasync_narrow_dyn<1>(tiles, n, mult, mask0, mask1, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1);
                    else band_pair_cpasync_narrow_dyn<2>(tiles, n, mult, mask0, mask1, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1);
                    break;
                }
            }
            float run0[4], run1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
                run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
            }
            if (tig < 2) {
                if (ec0 < nc) {
                    ws[warp].part[0][ec0][gid] = run0[0]; ws[warp].part[0][ec0][gid + 8] = run0[2];
                    ws[warp].part[1][ec0][gid] = run1[0]; ws[warp].part[1][ec0][gid + 8] = run1[2];
                }
                if (ec1 < nc) {
                    ws[warp].part[0][ec1][gid] = run0[1]; ws[warp].part[0][ec1][gid + 8] = run0[3];
                    ws[warp].part[1][ec1][gid] = run1[1]; ws[warp].part[1][ec1][gid + 8] = run1[3];
                }
            }
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = ws[0].part[s2][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += ws[w].part[s2][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + step < e1 || g + (int) gridDim.y < *a.n_groups) __syncthreads();
        }
    }
}

// Device-planned band-pair multi-rate WIDE kernel (nc = 5..8, 1-pass for all 21 PAIR1 rates) for
// exl3_expert_grouped_v8_dev.
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 4 : (NWARP == 5 ? 3 : (NWARP == 6 ? 3 : 2)))
exl3_pair_bands_v8_dev_wide_kernel(PairV8DevArgs a) {
    if (a.d_max_group_rows && *a.d_max_group_rows <= 4) {
        pdl_launch_dependents();
        pdl_wait();
        return;
    }
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    const int ng0 = *a.n_groups;
    if ((int) blockIdx.y < ng0 && b0 < b1) {
        const int e0 = a.grp_start[blockIdx.y];
        if (a.grp_start[blockIdx.y + 1] - e0 > 4) {
            const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
            if (ex0 >= 0) {
                const Exl3ExpertDesc& d0 = a.descs[ex0];
                const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                const uint4* src4 = (const uint4*) t0;
                uint4* dst4 = (uint4*) wsmem[warp][0];
                if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
                if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
                cp_async_commit();
                preloaded = true;
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e1 - e0 <= 4) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const int n = a.is_down ? (int) a.descs[ex].d_n : (int) a.descs[ex].gu_n;
        const size_t moff = a.is_down ? (size_t) a.descs[ex].down_off : (size_t) m * (size_t) a.descs[ex].up_off;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const bool more_groups = g + (int) gridDim.y < ng;
        const SharedPairWin lw(lane, n);
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            if (nc <= 4) break;
            const bool pre = preloaded && (g == (int) blockIdx.y) && (e == e0);
            band_pair_cpasync_wide(
                tiles, n,
                [&](uint32_t& mult, uint32_t& mask0, uint32_t& mask1) {
                    const Exl3ExpertDesc& dd = a.descs[a.ent_expert_ids[a.ent_dst[e0]]];
                    mult = a.is_down ? dd.d_mult : dd.gu_mult;
                    mask0 = a.is_down ? dd.d_mask0 : dd.gu_mask0;
                    mask1 = a.is_down ? dd.d_mask1 : dd.gu_mask1;
                },
                lw, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
