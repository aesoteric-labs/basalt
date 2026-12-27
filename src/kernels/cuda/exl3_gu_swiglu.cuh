// src/kernels/cuda/exl3_gu_swiglu.cuh - fused gate+up band-pair cp.async.cg + Hadamard + clamped SwiGLU +
// Hadamard + split128 epilogue kernels for exl3_expert_grouped_v8 and exl3_expert_grouped_v8_dev.
// Each block owns one 128-output block (4 band-pairs of gate and 4 band-pairs of up) for a group, computes both
// inner products into shared memory with 4x transformed-activation reuse, and runs the full exl3_mid epilogue
// in-place into `ha` — eliminating the `gu` global round-trip and the separate `exl3_mid` kernel launch.
#pragma once

#include "exl3_band_pair.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

struct PairV8GuMidArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* grp_idx;
    const uint32_t* grp_vec_off;
    ActRef x;
    ActRef ha;
    long long cap;
    int n_in, n_out;
    float swiglu_limit;
    int total_groups;
    int n_buckets;
    PairV8Bucket buckets[kMaxPairV8Buckets];
};

struct PairV8DevGuMidArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3ExpertDesc* descs;
    ActRef x;
    ActRef ha;
    long long cap;
    int n_in, n_out;
    float swiglu_limit;
    const int32_t* d_max_group_rows;
};

// Block-uniform per-group metadata held in shared memory so the hot HMMA loops keep group pointers, strides,
// and chunk counters out of registers.
struct GuMidGroupSmem {
    unsigned long long blob;
    size_t up_off;
    uint32_t vec_off;
    uint32_t mult;
    uint32_t mask0;
    uint32_t mask1;
    int e;
    int e0;
    int e1;
    int n;
    int pre_group;
    int more_groups;
};

// Block-safe 128-point normalized Sylvester-Hadamard transform for blocks with 32 * NWARP >= 128 threads:
// warps 0..3 execute the exact butterflies of fwht128; all threads hit every __syncthreads() in lockstep.
template<int NWARP>
__device__ __forceinline__ float fwht128_blk(float v, float* sm, int tx) {
    if (NWARP == 4 || tx < kHad) {
#pragma unroll
        for (int len = 1; len < 32; len <<= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, v, len);
            v = (tx & len) ? o - v : v + o;
        }
    }
#pragma unroll
    for (int len = 32; len < kHad; len <<= 1) {
        if (NWARP == 4 || tx < kHad) sm[tx] = v;
        __syncthreads();
        if (NWARP == 4 || tx < kHad) {
            const float o = sm[tx ^ len];
            v = (tx & len) ? o - v : v + o;
        }
        __syncthreads();
    }
    return v * 0.08838834764831845f;
}

// Block-safe split128 for blocks with 32 * NWARP >= 128 threads (identical bit output to split128).
template<int NWARP>
__device__ __forceinline__ void split128_blk(float v, float* smax, const ActRef& a, size_t row, int n, int blk,
                                             int tx) {
    if (NWARP == 4 || tx < kHad) {
        const int warp = tx >> 5, lane = tx & 31;
        float m = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) smax[warp] = m;
    }
    __syncthreads();
    if (NWARP == 4 || tx < kHad) {
        const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        const bool live = amax >= 0x1p-100f;
        const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
        const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
        const float x = v * s;
        const __half h = __float2half_rn(x);
        const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos(tx);
        a.hi[p] = h;
        a.lo[p] = __float2half_rn(x - __half2float(h));
        if (tx == 0) a.inv[row * (size_t) (n / kHad) + blk] = live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
    }
}

// Shared epilogue: transforms gu_buf[0/1][0..nc-1][0..127] through fwht128 + svh + optional SwiGLU clamp +
// silu(g) * u + suh_d + fwht128 + split128 directly into `ha`. `sm` (128 floats) and `smax` (4 floats) are
// disjoint slices of dead cp.async SMEM. Caller synchronizes before reusing SMEM in a subsequent chunk/group.
template<int NWARP, int MAX_NC>
__device__ __forceinline__ void gu_mid_epilogue_blk(const float (&gu_buf)[2][MAX_NC][kHad], float* sm, float* smax,
                                                    const __half* vec, const ActRef& ha, size_t e, int nc, int n_in,
                                                    int n_out, int ob, float swiglu_limit, int tx) {
    float svh_g = 0.f, svh_u = 0.f, suh_d = 0.f;
    if (NWARP == 4 || tx < kHad) {
        const int i = ob * kHad + tx;
        svh_g = __half2float(vec[n_in + i]);
        svh_u = __half2float(vec[2 * n_in + n_out + i]);
        suh_d = __half2float(vec[2 * (n_in + n_out) + i]);
    }
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        const float raw_g = (NWARP == 4 || tx < kHad) ? gu_buf[0][c][tx] : 0.f;
        const float raw_u = (NWARP == 4 || tx < kHad) ? gu_buf[1][c][tx] : 0.f;
        float gv = fwht128_blk<NWARP>(raw_g, sm, tx);
        float uv = fwht128_blk<NWARP>(raw_u, sm, tx);
        float h_in = 0.f;
        if (NWARP == 4 || tx < kHad) {
            gv *= svh_g;
            uv *= svh_u;
            if (swiglu_limit > 0.f) {
                gv = fminf(gv, swiglu_limit);
                uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
            }
            h_in = ((gv / (1.f + expf(-gv))) * uv) * suh_d;
        }
        const float dh = fwht128_blk<NWARP>(h_in, sm, tx);
        split128_blk<NWARP>(dh, smax, ha, e + (size_t) c, n_out, ob, tx);
    }
}

union GuMidNarrowWarpSmem {
    uint32_t wsmem[2][256];   // 2048 B: 2-stage cp.async buffer used inside each band-pair b-loop
    float part[2][4][16];     //  512 B: nc <= 4 reduction buffer written after each band-pair b-loop
};

// Runs one group's narrow chunks (nc <= 4) from `sg` into `ha`.
// When skip_wide is true, the caller jumps sg.e directly to the unique tail chunk (if cnt % 8 in 1..4) or sets
// sg.e = sg.e1, so this loop advances sg.e in SMEM with zero live chunk counters across the 12-case switch.
template<int NWARP>
__device__ __forceinline__ void gu_mid_narrow_group(
    GuMidGroupSmem& sg, const ActRef& x, const ActRef& ha, long long cap, int n_in, int n_out, int ob,
    float swiglu_limit, GuMidNarrowWarpSmem (&ws)[NWARP], float (&gu_buf)[2][4][kHad]) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nb = n_in / kHad, kt_n = n_in / 16;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    const int gid = lane >> 2, tig = lane & 3, eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
#pragma unroll 1
    while (sg.e < sg.e1) {
        {
            const int n = sg.n;
            const SharedPairWin lw(lane, n);
#pragma unroll 1
            for (int ms = 0; ms < 8; ++ms) {
                const int e = sg.e;
                const int nc = min(4, sg.e1 - e);
                const int m = ms >> 2, sub = ms & 3;
                const size_t m_in = (size_t) m * (size_t) cap * (size_t) n_in;
                const size_t m_inv = (size_t) m * (size_t) cap * (size_t) nb;
                const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) n_in;
                const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + m_in + xrow) + tig;
                const float* __restrict__ inv0 = x.inv + m_inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
                const float* __restrict__ inv1 = x.inv + m_inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
                const uint32_t* tiles = (const uint32_t*) (sg.blob + (size_t) m * sg.up_off) +
                                        (size_t) (4 * ob + sub) * (size_t) kt_n * (size_t) n;
                const bool pre = (sg.pre_group != 0) && (e == sg.e0) && (ms == 0);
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
                        if (n <= 42) band_pair_cpasync_narrow_dyn<1>(tiles, n, sg.mult, sg.mask0, sg.mask1, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1);
                        else band_pair_cpasync_narrow_dyn<2>(tiles, n, sg.mult, sg.mask0, sg.mask1, lw, b0, b1, xh, inv0, inv1, ws[warp].wsmem, lane, pre, rh0, rh1);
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
                    gu_buf[m][c][32 * sub + o] = v;
                }
                __syncthreads();
            }
        }
        const int e = sg.e;
        const int nc = min(4, sg.e1 - e);
        float* sm_fwht = (float*) ws[0].wsmem[0];
        const __half* vec = (const __half*) (sg.blob + (size_t) sg.vec_off);
        gu_mid_epilogue_blk<NWARP, 4>(gu_buf, sm_fwht, sm_fwht + kHad, vec, ha, (size_t) e, nc, n_in, n_out, ob,
                                      swiglu_limit, (int) threadIdx.x);
        __syncthreads();
        if (threadIdx.x == 0) sg.e = e + 4;
        __syncthreads();
    }
}

// Runs one group's wide chunks (nc = 5..8) from `sg` into `ha`.
template<int NWARP>
__device__ __forceinline__ void gu_mid_wide_group(
    GuMidGroupSmem& sg, const ActRef& x, const ActRef& ha, long long cap, int n_in, int n_out, int ob,
    float swiglu_limit, float (&part)[2][NWARP][8][16], uint32_t (&wsmem)[NWARP][2][256],
    float (&gu_buf)[2][8][kHad]) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nb = n_in / kHad, kt_n = n_in / 16;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
#pragma unroll 1
    while (sg.e1 - sg.e > 4) {
        {
            const int n = sg.n;
            const SharedPairWin lw(lane, n);
#pragma unroll 1
            for (int ms = 0; ms < 8; ++ms) {
                const int e = sg.e;
                const int nc = min(8, sg.e1 - e);
                const int m = ms >> 2, sub = ms & 3;
                const ActRef xm{x.hi + (size_t) m * cap * n_in, x.lo + (size_t) m * cap * n_in,
                                x.inv + (size_t) m * cap * nb};
                const uint32_t* tiles = (const uint32_t*) (sg.blob + (size_t) m * sg.up_off) +
                                        (size_t) (4 * ob + sub) * (size_t) kt_n * (size_t) n;
                const bool pre = (sg.pre_group != 0) && (e == sg.e0) && (ms == 0);
                band_pair_cpasync_wide(
                    tiles, n,
                    [&](uint32_t& mult, uint32_t& mask0, uint32_t& mask1) {
                        mult = sg.mult;
                        mask0 = sg.mask0;
                        mask1 = sg.mask1;
                    },
                    lw, b0, b1, xm, (size_t) e, nc, n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
                __syncthreads();
                for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                    const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                    float v = part[s2][0][c][o16];
#pragma unroll
                    for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                    gu_buf[m][c][32 * sub + o] = v;
                }
                __syncthreads();
            }
        }
        const int e = sg.e;
        const int nc = min(8, sg.e1 - e);
        float* sm_fwht = (float*) wsmem[0][0];
        const __half* vec = (const __half*) (sg.blob + (size_t) sg.vec_off);
        gu_mid_epilogue_blk<NWARP, 8>(gu_buf, sm_fwht, sm_fwht + kHad, vec, ha, (size_t) e, nc, n_in, n_out, ob,
                                      swiglu_limit, (int) threadIdx.x);
        __syncthreads();
        if (threadIdx.x == 0) sg.e = e + 8;
        __syncthreads();
    }
}

__device__ __forceinline__ int narrow_start_entry(int e0, int e1, bool skip_wide) {
    if (!skip_wide) return e0;
    const int cnt = e1 - e0;
    const int tail = cnt & 7;
    return (cnt > 0 && tail >= 1 && tail <= 4) ? (e1 - tail) : e1;
}

// Host-planned multi-rate PAIR1 fused GU + SwiGLU/Hadamard/split128 NARROW stage & kernel (nc <= 4).
template<int NWARP>
__device__ __forceinline__ void exl3_pair_gu_mid_v8_narrow_stage(
    const PairV8GuMidArgs& a, bool skip_wide, unsigned bx, unsigned by, unsigned gy_stride,
    GuMidNarrowWarpSmem (&ws)[NWARP], float (&gu_buf)[2][4][kHad], GuMidGroupSmem& sg) {
    const int ob = (int) bx;
    pdl_launch_dependents();
    {
        const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
        const int nb = a.n_in / kHad, b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
        int pre_ok = 0;
        if ((int) by < a.total_groups) {
            int b_i = 0;
            while (b_i + 1 < a.n_buckets && (int) by >= a.buckets[b_i].end) ++b_i;
            const PairV8Bucket& bk0 = a.buckets[b_i];
            const int g0 = a.grp_idx[bk0.idx_off + ((int) by - bk0.off)];
            const int cnt0 = a.grp_start[g0 + 1] - a.grp_start[g0];
            if (cnt0 > 0 && (!skip_wide || cnt0 <= 4)) {
                pre_ok = 1;
                if (b0 < b1) {
                    const int n0 = bk0.n, kt_n = a.n_in / 16;
                    const uint32_t* t0 = (const uint32_t*) a.grp_ptr[g0] +
                                         (size_t) (4 * ob) * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                    const uint4* src4 = (const uint4*) t0;
                    uint4* dst4 = (uint4*) ws[warp].wsmem[0];
                    if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
                    if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
                    cp_async_commit();
                }
            }
        }
        if (threadIdx.x == 0) sg.pre_group = pre_ok;
    }
    pdl_wait();
    for (int gi = (int) by; gi < a.total_groups; gi += (int) gy_stride) {
        if (threadIdx.x == 0) {
            int bi = 0;
            while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
            const PairV8Bucket& bk = a.buckets[bi];
            const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
            const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
            sg.blob = a.grp_ptr[g];
            sg.up_off = bk.up_off;
            sg.vec_off = a.grp_vec_off[g];
            sg.mult = bk.mult;
            sg.mask0 = bk.mask0;
            sg.mask1 = bk.mask1;
            sg.e0 = e0;
            sg.e1 = e1;
            sg.e = narrow_start_entry(e0, e1, skip_wide);
            sg.n = bk.n;
            if (gi != (int) by) sg.pre_group = 0;
            sg.more_groups = (gi + (int) gy_stride < a.total_groups) ? 1 : 0;
        }
        __syncthreads();
        gu_mid_narrow_group<NWARP>(sg, a.x, a.ha, a.cap, a.n_in, a.n_out, ob, a.swiglu_limit, ws, gu_buf);
        if (sg.more_groups != 0) __syncthreads();
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3)))
exl3_pair_gu_mid_v8_narrow_kernel(PairV8GuMidArgs a, bool skip_wide) {
    alignas(16) __shared__ GuMidNarrowWarpSmem ws[NWARP];
    __shared__ float gu_buf[2][4][kHad];
    __shared__ GuMidGroupSmem sg;
    exl3_pair_gu_mid_v8_narrow_stage<NWARP>(a, skip_wide, blockIdx.x, blockIdx.y, gridDim.y, ws, gu_buf, sg);
}

// Host-planned multi-rate PAIR1 fused GU + SwiGLU/Hadamard/split128 WIDE stage & kernel (nc = 5..8).
template<int NWARP>
__device__ __forceinline__ void exl3_pair_gu_mid_v8_wide_stage(
    const PairV8GuMidArgs& a, unsigned bx, unsigned by, unsigned gy_stride,
    float (&part)[2][NWARP][8][16], uint32_t (&wsmem)[NWARP][2][256], float (&gu_buf)[2][8][kHad],
    GuMidGroupSmem& sg) {
    const int ob = (int) bx;
    pdl_launch_dependents();
    {
        const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
        const int nb = a.n_in / kHad, b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
        int pre_ok = 0;
        if ((int) by < a.total_groups) {
            int b_i = 0;
            while (b_i + 1 < a.n_buckets && (int) by >= a.buckets[b_i].end) ++b_i;
            const PairV8Bucket& bk0 = a.buckets[b_i];
            const int g0 = a.grp_idx[bk0.idx_off + ((int) by - bk0.off)];
            if (a.grp_start[g0 + 1] - a.grp_start[g0] > 4) {
                pre_ok = 1;
                if (b0 < b1) {
                    const int n0 = bk0.n, kt_n = a.n_in / 16;
                    const uint32_t* t0 = (const uint32_t*) a.grp_ptr[g0] +
                                         (size_t) (4 * ob) * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                    const uint4* src4 = (const uint4*) t0;
                    uint4* dst4 = (uint4*) wsmem[warp][0];
                    if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
                    if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
                    cp_async_commit();
                }
            }
        }
        if (threadIdx.x == 0) sg.pre_group = pre_ok;
    }
    pdl_wait();
    for (int gi = (int) by; gi < a.total_groups; gi += (int) gy_stride) {
        if (threadIdx.x == 0) {
            int bi = 0;
            while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
            const PairV8Bucket& bk = a.buckets[bi];
            const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
            const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
            sg.blob = a.grp_ptr[g];
            sg.up_off = bk.up_off;
            sg.vec_off = a.grp_vec_off[g];
            sg.mult = bk.mult;
            sg.mask0 = bk.mask0;
            sg.mask1 = bk.mask1;
            sg.e0 = e0;
            sg.e1 = e1;
            sg.e = e0;
            sg.n = bk.n;
            if (gi != (int) by) sg.pre_group = 0;
            sg.more_groups = (gi + (int) gy_stride < a.total_groups) ? 1 : 0;
        }
        __syncthreads();
        gu_mid_wide_group<NWARP>(sg, a.x, a.ha, a.cap, a.n_in, a.n_out, ob, a.swiglu_limit, part, wsmem, gu_buf);
        if (sg.more_groups != 0) __syncthreads();
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 4 : (NWARP == 5 ? 3 : (NWARP == 6 ? 3 : 2)))
exl3_pair_gu_mid_v8_wide_kernel(PairV8GuMidArgs a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    __shared__ float gu_buf[2][8][kHad];
    __shared__ GuMidGroupSmem sg;
    exl3_pair_gu_mid_v8_wide_stage<NWARP>(a, blockIdx.x, blockIdx.y, gridDim.y, part, wsmem, gu_buf, sg);
}

// Device-planned multi-rate PAIR1 fused GU + SwiGLU/Hadamard/split128 NARROW stage & kernel (nc <= 4).
template<int NWARP>
__device__ __forceinline__ void exl3_pair_gu_mid_v8_dev_narrow_stage(
    const PairV8DevGuMidArgs& a, bool skip_wide, unsigned bx, unsigned by, unsigned gy_stride,
    GuMidNarrowWarpSmem (&ws)[NWARP], float (&gu_buf)[2][4][kHad], GuMidGroupSmem& sg) {
    const int ob = (int) bx;
    pdl_launch_dependents();
    {
        const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
        const int nb = a.n_in / kHad, b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
        const int ng0 = *a.n_groups;
        int pre_ok = 0;
        if ((int) by < ng0) {
            const int e0 = a.grp_start[by];
            const int cnt0 = a.grp_start[by + 1] - e0;
            if (cnt0 > 0 && (!skip_wide || cnt0 <= 4)) {
                const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex0 >= 0) {
                    pre_ok = 1;
                    if (b0 < b1) {
                        const int n0 = (int) a.descs[ex0].gu_n, kt_n = a.n_in / 16;
                        const uint32_t* t0 = (const uint32_t*) a.grp_ptr[by] +
                                             (size_t) (4 * ob) * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                        const uint4* src4 = (const uint4*) t0;
                        uint4* dst4 = (uint4*) ws[warp].wsmem[0];
                        if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
                        if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
                        cp_async_commit();
                    }
                }
            }
        }
        if (threadIdx.x == 0) sg.pre_group = pre_ok;
    }
    pdl_wait();
    for (int g = (int) by; g < *a.n_groups; g += (int) gy_stride) {
        if (threadIdx.x == 0) {
            const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
            sg.e0 = e0;
            sg.e1 = e1;
            sg.e = e1;
            if (g != (int) by) sg.pre_group = 0;
            sg.more_groups = (g + (int) gy_stride < *a.n_groups) ? 1 : 0;
            if (e0 < e1) {
                const int ex = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex >= 0) {
                    const Exl3ExpertDesc& dd = a.descs[ex];
                    sg.blob = a.grp_ptr[g];
                    sg.up_off = (size_t) dd.up_off;
                    sg.vec_off = dd.vec_off;
                    sg.mult = dd.gu_mult;
                    sg.mask0 = dd.gu_mask0;
                    sg.mask1 = dd.gu_mask1;
                    sg.n = (int) dd.gu_n;
                    sg.e = narrow_start_entry(e0, e1, skip_wide);
                }
            }
        }
        __syncthreads();
        gu_mid_narrow_group<NWARP>(sg, a.x, a.ha, a.cap, a.n_in, a.n_out, ob, a.swiglu_limit, ws, gu_buf);
        if (sg.more_groups != 0) __syncthreads();
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3)))
exl3_pair_gu_mid_v8_dev_narrow_kernel(PairV8DevGuMidArgs a, bool skip_wide) {
    alignas(16) __shared__ GuMidNarrowWarpSmem ws[NWARP];
    __shared__ float gu_buf[2][4][kHad];
    __shared__ GuMidGroupSmem sg;
    exl3_pair_gu_mid_v8_dev_narrow_stage<NWARP>(a, skip_wide, blockIdx.x, blockIdx.y, gridDim.y, ws, gu_buf, sg);
}

// Device-planned multi-rate PAIR1 fused GU + SwiGLU/Hadamard/split128 WIDE stage & kernel (nc = 5..8).
template<int NWARP>
__device__ __forceinline__ void exl3_pair_gu_mid_v8_dev_wide_stage(
    const PairV8DevGuMidArgs& a, unsigned bx, unsigned by, unsigned gy_stride,
    float (&part)[2][NWARP][8][16], uint32_t (&wsmem)[NWARP][2][256], float (&gu_buf)[2][8][kHad],
    GuMidGroupSmem& sg) {
    if (a.d_max_group_rows && *a.d_max_group_rows <= 4) {
        pdl_launch_dependents();
        pdl_wait();
        return;
    }
    const int ob = (int) bx;
    pdl_launch_dependents();
    {
        const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
        const int nb = a.n_in / kHad, b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
        const int ng0 = *a.n_groups;
        int pre_ok = 0;
        if ((int) by < ng0) {
            const int e0 = a.grp_start[by];
            if (a.grp_start[by + 1] - e0 > 4) {
                const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex0 >= 0) {
                    pre_ok = 1;
                    if (b0 < b1) {
                        const int n0 = (int) a.descs[ex0].gu_n, kt_n = a.n_in / 16;
                        const uint32_t* t0 = (const uint32_t*) a.grp_ptr[by] +
                                             (size_t) (4 * ob) * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                        const uint4* src4 = (const uint4*) t0;
                        uint4* dst4 = (uint4*) wsmem[warp][0];
                        if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
                        if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
                        cp_async_commit();
                    }
                }
            }
        }
        if (threadIdx.x == 0) sg.pre_group = pre_ok;
    }
    pdl_wait();
    for (int g = (int) by; g < *a.n_groups; g += (int) gy_stride) {
        if (threadIdx.x == 0) {
            const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
            sg.e0 = e0;
            sg.e1 = e1;
            sg.e = e1;
            if (g != (int) by) sg.pre_group = 0;
            sg.more_groups = (g + (int) gy_stride < *a.n_groups) ? 1 : 0;
            if (e1 - e0 > 4) {
                const int ex = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex >= 0) {
                    const Exl3ExpertDesc& dd = a.descs[ex];
                    sg.blob = a.grp_ptr[g];
                    sg.up_off = (size_t) dd.up_off;
                    sg.vec_off = dd.vec_off;
                    sg.mult = dd.gu_mult;
                    sg.mask0 = dd.gu_mask0;
                    sg.mask1 = dd.gu_mask1;
                    sg.n = (int) dd.gu_n;
                    sg.e = e0;
                }
            }
        }
        __syncthreads();
        gu_mid_wide_group<NWARP>(sg, a.x, a.ha, a.cap, a.n_in, a.n_out, ob, a.swiglu_limit, part, wsmem, gu_buf);
        if (sg.more_groups != 0) __syncthreads();
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 4 : (NWARP == 5 ? 3 : (NWARP == 6 ? 3 : 2)))
exl3_pair_gu_mid_v8_dev_wide_kernel(PairV8DevGuMidArgs a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    __shared__ float gu_buf[2][8][kHad];
    __shared__ GuMidGroupSmem sg;
    exl3_pair_gu_mid_v8_dev_wide_stage<NWARP>(a, blockIdx.x, blockIdx.y, gridDim.y, part, wsmem, gu_buf, sg);
}

}  // namespace
}  // namespace basalt::kernels
