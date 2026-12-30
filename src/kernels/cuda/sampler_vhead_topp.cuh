// src/kernels/cuda/sampler_vhead_topp.cuh - compact single-launch certified top-p / min-p sampler for two-stage
// verify-head logits (`q6k_vhead` / `q80_vhead`). Extracts the top 64 candidates per row with bitonic warp merges,
// checks the conservative empirical-moment two-sided tail-mass sufficiency certificate (`vhead_cert.hpp`), and
// either draws using `sampler_wide.cuh`'s pass-2 arithmetic over the exact-rescored nucleus or writes `-1` so the
// caller lazily promotes the row via `ensure_exact_head()`.
#pragma once

#include "sampler_sort.cuh"

#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/vhead_cert.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kVheadTopPSpan = kVheadTopPCandMax;   // 64 exact candidates kept per row (2 x 32-lane warp lists)
constexpr int kVheadTopPMaxQ = 64;

// Given two sorted 32-element lists (a, b) in selection order, splits their union into exact sorted top-32 (`hi`) and
// sorted bottom-32 (`lo`) via one Batcher bitonic merge of length 64.
__device__ __forceinline__ void warp_split_merge32(const Cand& a, const Cand& b, Cand& hi, Cand& lo) {
    const int lane = (int) (threadIdx.x & 31);
    const Cand rb = {__shfl_sync(kFullMask, b.v, 31 - lane), __shfl_sync(kFullMask, b.id, 31 - lane)};
    const bool take_rb = cand_first(rb, a);
    hi = take_rb ? rb : a;
    lo = take_rb ? a : rb;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const bool keep_first = (lane & stride) == 0;
        hi = cand_exchange(hi, stride, keep_first);
        lo = cand_exchange(lo, stride, keep_first);
    }
}

// Given two sorted 64-element lists (a_hi, a_lo) and (b_hi, b_lo) in selection order, computes their exact top-64
// (out_hi, out_lo): top-32 of (a_hi U b_hi) is exact ranks 0..31, and top-32 of (rem U a_lo U b_lo) is ranks 32..63.
__device__ __forceinline__ void warp_merge64(const Cand& a_hi, const Cand& a_lo, const Cand& b_hi, const Cand& b_lo,
                                             Cand& out_hi, Cand& out_lo) {
    Cand rem;
    warp_split_merge32(a_hi, b_hi, out_hi, rem);
    out_lo = warp_merge32(warp_merge32(rem, a_lo), b_lo);
}

// One warp's exact top-64 of its 8 x 32 candidates (256 logits).
__device__ __forceinline__ void warp_top64_of_256(Cand (&c)[kSortPer], Cand& out_hi, Cand& out_lo) {
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) c[j] = warp_sort32(c[j]);
    Cand h0, l0, h1, l1, h2, l2, h3, l3;
    warp_split_merge32(c[0], c[1], h0, l0);
    warp_split_merge32(c[2], c[3], h1, l1);
    warp_split_merge32(c[4], c[5], h2, l2);
    warp_split_merge32(c[6], c[7], h3, l3);
    Cand a_hi, a_lo, b_hi, b_lo;
    warp_merge64(h0, l0, h1, l1, a_hi, a_lo);
    warp_merge64(h2, l2, h3, l3, b_hi, b_lo);
    warp_merge64(a_hi, a_lo, b_hi, b_lo, out_hi, out_lo);
}

// Parallel 16-warp tree reduction of `wl[16][64]` in shared memory into `wl[0][0..63]`.
__device__ __forceinline__ void block_merge16_64(Cand (&wl)[kSortWarps][kVheadTopPSpan], int warp, int lane) {
    if (warp < 8) {
        Cand hi, lo;
        warp_merge64(wl[2 * warp][lane], wl[2 * warp][32 + lane], wl[2 * warp + 1][lane], wl[2 * warp + 1][32 + lane],
                     hi, lo);
        wl[2 * warp][lane] = hi;
        wl[2 * warp][32 + lane] = lo;
    }
    __syncthreads();
    if (warp < 4) {
        Cand hi, lo;
        warp_merge64(wl[4 * warp][lane], wl[4 * warp][32 + lane], wl[4 * warp + 2][lane], wl[4 * warp + 2][32 + lane],
                     hi, lo);
        wl[4 * warp][lane] = hi;
        wl[4 * warp][32 + lane] = lo;
    }
    __syncthreads();
    if (warp < 2) {
        Cand hi, lo;
        warp_merge64(wl[8 * warp][lane], wl[8 * warp][32 + lane], wl[8 * warp + 4][lane], wl[8 * warp + 4][32 + lane],
                     hi, lo);
        wl[8 * warp][lane] = hi;
        wl[8 * warp][32 + lane] = lo;
    }
    __syncthreads();
    if (warp == 0) {
        Cand hi, lo;
        warp_merge64(wl[0][lane], wl[0][32 + lane], wl[8][lane], wl[8][32 + lane], hi, lo);
        wl[0][lane] = hi;
        wl[0][32 + lane] = lo;
    }
    __syncthreads();
}

// Single-warp inclusive scan over 32 doubles, matching `sampler_wide_scan_kernel`'s exact shuffle tree.
__device__ __forceinline__ double warp_scan_excl_d(double v, int lane, double& warp_total) {
    double incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double o = __shfl_up_sync(kFullMask, incl, off);
        if (lane >= off) incl = incl + o;
    }
    const double excl = __shfl_up_sync(kFullMask, incl, 1);
    warp_total = __shfl_sync(kFullMask, incl, 31);
    return lane > 0 ? excl : 0.0;
}

struct VheadTopPTailShared {
    double e[kVheadTopPSpan];
    double pre[kVheadTopPSpan];
    float x[kVheadTopPSpan];
    int id[kVheadTopPSpan];
    int qpos[kVheadTopPMaxQ];
};

// One-warp certified top-p / min-p tail over the row's sorted top-64 exact candidates. Writes the exact sampled token
// id to `out[t]` when the certificate holds, or `-1` when exact full-vocab fallback is required.
__device__ __forceinline__ void vhead_topp_tail_warp(VheadTopPTailShared& ts, const VheadColCert& cert,
                                                     const SamplerParams& p, int t, int* __restrict__ out) {
    const int lane = (int) (threadIdx.x & 31);
    const float m_cand = ts.x[0];
    const float ninf = __int_as_float(0xff800000);
    ts.e[lane] = ts.x[lane] > ninf ? exp((double) ts.x[lane] - (double) m_cand) : 0.0;
    ts.e[32 + lane] = ts.x[32 + lane] > ninf ? exp((double) ts.x[32 + lane] - (double) m_cand) : 0.0;
    __syncwarp();

    int n_keep = 0;
    if (lane == 0) {
        double z_cand = 0.0, z_tail_ub = 0.0;
        float max_pruned_ub = ninf;
        const bool ok_bounds = vhead_cert_bounds(cert, m_cand, z_cand, max_pruned_ub, z_tail_ub);
        if (ok_bounds && vhead_topp_certify(ts.x, ts.e, kVheadTopPSpan, z_cand, z_tail_ub, max_pruned_ub, p.top_p,
                                            p.min_p, p.min_keep, n_keep)) {
            if (n_keep <= 0 || n_keep > kVheadTopPSpan) n_keep = 0;
        } else {
            n_keep = 0;
        }
    }
    n_keep = __shfl_sync(kFullMask, n_keep, 0);
    if (n_keep <= 0) {
        if (lane == 0) out[t] = -1;
        return;
    }

    // Pass 2: temperature scaling + exact sampler_wide_scan_kernel 32-lane shuffle prefix scan over 0..n_keep-1.
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    const float smx = ts.x[0] * inv_t;
    const double e0 = lane < n_keep ? exp((double) (ts.x[lane] * inv_t) - (double) smx) : 0.0;
    const double e1 = (32 + lane) < n_keep ? exp((double) (ts.x[32 + lane] * inv_t) - (double) smx) : 0.0;
    ts.e[lane] = e0;
    ts.e[32 + lane] = e1;
    double w0 = 0.0, w1 = 0.0;
    ts.pre[lane] = warp_scan_excl_d(e0, lane, w0);
    ts.pre[32 + lane] = w0 + warp_scan_excl_d(e1, lane, w1);
    const double total2 = w0 + w1;
    __syncwarp();

    if (lane != 0) return;
    if (!(total2 > 0.0) || !isfinite(total2)) {
        out[t] = -1;
        return;
    }

    const double thr = (double) philox_uniform(p.seed, row_counter(p, t)) * total2;
    int pi = n_keep - 1;
    for (int i = 0; i < n_keep; ++i) {
        if (thr < ts.pre[i] + ts.e[i]) { pi = i; break; }
    }
    int pick_id = ts.id[pi];

    // Drawn drafts (speculative sampling), matching sampler_wide_out_kernel's acceptance & residual draw.
    if (t < p.n_drawn && p.drafts != nullptr && p.q_ids != nullptr && p.q_p != nullptr && p.q_n > 0) {
        const int d = p.drafts[t];
        const int qn = p.q_n < kVheadTopPMaxQ ? p.q_n : kVheadTopPMaxQ;
        const int* qi = p.q_ids + (size_t) t * p.q_n;
        const float* qp = p.q_p + (size_t) t * p.q_n;
        int dpos = n_keep;
        double qd = 0.0;
        for (int j = 0; j < qn; ++j) {
            ts.qpos[j] = -1;
            if (qi[j] == d) qd = (double) qp[j];
        }
        for (int i = 0; i < n_keep; ++i) {
            const int v = ts.id[i];
            if (v == d) dpos = i;
            for (int j = 0; j < qn; ++j)
                if (qi[j] == v) { ts.qpos[j] = i; break; }
        }
        const double pd = dpos < n_keep ? ts.e[dpos] / total2 : 0.0;
        if (p.drawn_alpha != nullptr) p.drawn_alpha[t] = drawn_accept_alpha(pd, qd);
        const float keep = philox_uniform(p.seed, row_counter(p, t), kPhiloxKeep);
        if (qd > 0.0 && dpos < n_keep && (pd >= qd || (double) keep * qd < pd)) {
            pick_id = ts.id[dpos];
        } else {
            double overlap = 0.0;
            for (int j = 0; j < qn; ++j) {
                const int pos = ts.qpos[j];
                if (pos >= 0 && pos < n_keep) overlap += fmin(ts.e[pos] / total2, (double) qp[j]);
            }
            const double mass = 1.0 - overlap;
            if (mass > 0.0) {
                const double rthr = (double) philox_uniform(p.seed, row_counter(p, t)) * mass;
                double cum = 0.0;
                int last_i = -1;
                for (int i = 0; i < n_keep; ++i) {
                    const double pi_v = ts.e[i] / total2;
                    double qi_v = 0.0;
                    for (int j = 0; j < qn; ++j)
                        if (ts.qpos[j] == i) { qi_v = (double) qp[j]; break; }
                    const double rv = fmax(pi_v - qi_v, 0.0);
                    if (rv <= 0.0) continue;
                    cum += rv;
                    last_i = i;
                    if (rthr < cum) { pick_id = ts.id[i]; last_i = -2; break; }
                }
                if (last_i >= 0) pick_id = ts.id[last_i];
            }
        }
    }
    out[t] = pick_id;
}

/// Single-launch compact certified top-p / min-p sampler: grid (n_blocks, n_tokens), 512 threads (16 warps).
/// Each block finds the exact top-64 of its 4,096 logits via bitonic merges and publishes it to `cand`; the row's
/// last block merges the block lists into the global top-64, checks `vhead_cert_bounds` + `vhead_topp_certify`, and
/// writes either the exact sampled token id or `-1` (sentinel requesting lazy `ensure_exact_head()` fallback).
__global__ void __launch_bounds__(kSortWarps * 32)
sampler_vhead_topp_kernel(const float* __restrict__ logits, int n_vocab, const SamplerParams p,
                          const VheadColCert* __restrict__ certs, int cert_offset, int n_blocks,
                          int2* __restrict__ cand, unsigned* __restrict__ done, int* __restrict__ out) {
    const int t = blockIdx.y;
    const float* l = logits + (size_t) t * n_vocab;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kSortBlockSpan;
    const int lo = blo + warp * 32 * kSortPer;
    const float ninf = __int_as_float(0xff800000);

    Cand c[kSortPer];
#pragma unroll
    for (int j = 0; j < kSortPer; ++j) {
        const int v = lo + 32 * j + lane;
        const float s = v < n_vocab ? l[v] : ninf;
        c[j] = s > ninf ? Cand{s, v} : Cand{ninf, n_vocab};
    }

    __shared__ Cand wl[kSortWarps][kVheadTopPSpan];
    __shared__ Cand lists[kSplitMaxBlocks * kVheadTopPSpan];
    __shared__ VheadTopPTailShared ts;
    __shared__ int last;

    Cand bh, bl;
    warp_top64_of_256(c, bh, bl);
    wl[warp][lane] = bh;
    wl[warp][32 + lane] = bl;
    __syncthreads();
    block_merge16_64(wl, warp, lane);
    if (warp == 0) {
        int2* dst = cand + ((size_t) t * n_blocks + blockIdx.x) * kVheadTopPSpan;
        dst[lane] = make_int2(wl[0][lane].id, __float_as_int(wl[0][lane].v));
        dst[32 + lane] = make_int2(wl[0][32 + lane].id, __float_as_int(wl[0][32 + lane].v));
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prior = atomicAdd(&done[t], 1u);
        last = prior == (unsigned) (n_blocks - 1);
        if (last) done[t] = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    const int2* src = cand + (size_t) t * n_blocks * kVheadTopPSpan;
    for (int e = threadIdx.x; e < kSplitMaxBlocks * kVheadTopPSpan; e += blockDim.x) {
        const int2 x = e < n_blocks * kVheadTopPSpan ? __ldcg(src + e) : make_int2(n_vocab, (int) 0xff800000u);
        lists[e] = Cand{__int_as_float(x.y), x.x};
    }
    __syncthreads();
    {
        const int b0 = warp * 4;
        Cand a_hi, a_lo, b_hi, b_lo, r_hi, r_lo;
        warp_merge64(lists[(b0 + 0) * kVheadTopPSpan + lane], lists[(b0 + 0) * kVheadTopPSpan + 32 + lane],
                     lists[(b0 + 1) * kVheadTopPSpan + lane], lists[(b0 + 1) * kVheadTopPSpan + 32 + lane], a_hi, a_lo);
        warp_merge64(lists[(b0 + 2) * kVheadTopPSpan + lane], lists[(b0 + 2) * kVheadTopPSpan + 32 + lane],
                     lists[(b0 + 3) * kVheadTopPSpan + lane], lists[(b0 + 3) * kVheadTopPSpan + 32 + lane], b_hi, b_lo);
        warp_merge64(a_hi, a_lo, b_hi, b_lo, r_hi, r_lo);
        wl[warp][lane] = r_hi;
        wl[warp][32 + lane] = r_lo;
    }
    __syncthreads();
    block_merge16_64(wl, warp, lane);
    if (warp != 0) return;
    ts.x[lane] = wl[0][lane].v;
    ts.id[lane] = wl[0][lane].id < n_vocab ? wl[0][lane].id : 0;
    ts.x[32 + lane] = wl[0][32 + lane].v;
    ts.id[32 + lane] = wl[0][32 + lane].id < n_vocab ? wl[0][32 + lane].id : 0;
    __syncwarp();
    vhead_topp_tail_warp(ts, certs[cert_offset + t], p, t, out);
}

}  // namespace
}  // namespace basalt::kernels
