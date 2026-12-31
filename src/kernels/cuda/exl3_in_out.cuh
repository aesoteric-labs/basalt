// src/kernels/cuda/exl3_in_out.cuh - the activation kernels of exl3_kernels.cu: the copies, the grouped expert input,
// middle and output stages with their kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_common.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__global__ void exl3_copy_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}

__global__ void exl3_copy_f4_kernel(const float4* __restrict__ x, float4* __restrict__ y, long long n4) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) y[i] = x[i];
}

// The group whose entries [grp_start[g], grp_start[g + 1]) hold e, or -1.
__device__ __forceinline__ int group_of(const int32_t* __restrict__ grp_start, int ng, int e) {
    if (ng <= 0 || e < grp_start[0] || e >= grp_start[ng]) return -1;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// An activation as the tensor cores read it: per 128-value block a power-of-two scale s (the block's largest
// magnitude to [2^13, 2^14)), and v s = hi + lo as two fp16 values, so hi + lo carries about 22 bits of v.  Each
// 16-value tile is stored in mma B-fragment order: position 4 t + j holds input 2 t + {0, 1, 8, 9}[j].
struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;   // 1 / s per block
};

__device__ __forceinline__ int frag_pos(int i) {   // the stored position of input i of a block
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Over a block of 128 threads: thread i's value v of block `blk` of row `row` (n values a row) into the split form.
__device__ __forceinline__ void split128(float v, float* smax, const ActRef& a, size_t row, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    // amax = f 2^ex, f in [0.5, 1); the scales are powers of two built from the exponent bits.  A block below 2^-100
    // (zero, subnormal, or too small for 2^(14 - ex) to be finite) is stored as exact zeros.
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

// x[m][e] = H (suh_m * x[tok[e]]) for the gate (m = 0) and the up (m = 1) matrix of entry e's expert, split.
// Grid (2 n_embd / 128, cap), 128 threads.
__device__ __forceinline__ void exl3_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                              const unsigned long long* __restrict__ grp_ptr,
                                              const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups,
                                              const int32_t* __restrict__ ent_tok, const float* __restrict__ x, ActRef xa,
                                              size_t vec_off, const uint32_t* __restrict__ grp_vec_off, int n_embd,
                                              int n_ff, long long cap,
                                              const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                              const int32_t* __restrict__ ent_expert_ids = nullptr,
                                              const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int nb = n_embd / kHad, m = bx / nb, b = bx % nb, i = b * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* suh = (const __half*) (grp_ptr[g] + vo) + (m ? n_embd + n_ff : 0);
    const float v = fwht128(x[(size_t) ent_tok[e] * n_embd + i] * __half2float(suh[i]), sm, tx);
    split128(v, smax, xa, (size_t) m * cap + e, n_embd, b, tx);
}

__global__ void __launch_bounds__(kHad) exl3_in_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok, const float* __restrict__ x,
                                                       ActRef xa, size_t vec_off,
                                                       const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                       long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                  vec_off, grp_vec_off, n_embd, n_ff, cap);
}

struct InV8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_tok;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3ExpertDesc* descs;
    const float* x;
    ActRef xa;
    int n_embd, n_ff;
    long long cap;
};

// Group-strided, PDL-chained input transform for exl3_expert_grouped_v8_dev:
// Grid (2 n_embd / 128, grid_groups), 128 threads. Each block strides over active groups g, loads suh[i] once per
// group (eliminating per-block group_of() binary search and duplicate suh loads across multi-token groups), and
// transforms all entries [grp_start[g], grp_start[g + 1]) into xa.
__device__ __forceinline__ void exl3_in_v8_dev_stage(unsigned bx, unsigned by, unsigned gy_stride, unsigned tx,
                                                     float* sm, float* smax, const InV8DevArgs& a) {
    pdl_launch_dependents();
    pdl_wait();
    const int nb = a.n_embd / kHad, m = (int) bx / nb, b = (int) bx % nb, i = b * kHad + (int) tx;
    const int ng = *a.n_groups;
    for (int g = (int) by; g < ng; g += (int) gy_stride) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const size_t vo = (size_t) a.descs[ex].vec_off;
        const __half* suh = (const __half*) (a.grp_ptr[g] + vo) + (m ? a.n_embd + a.n_ff : 0);
        const float suh_v = __half2float(suh[i]);
        for (int e = e0; e < e1; ++e) {
            const float v = fwht128(a.x[(size_t) a.ent_tok[e] * (size_t) a.n_embd + i] * suh_v, sm, (int) tx);
            split128(v, smax, a.xa, (size_t) m * (size_t) a.cap + (size_t) e, a.n_embd, b, tx);
        }
    }
}

__global__ void __launch_bounds__(kHad) exl3_in_v8_dev_kernel(InV8DevArgs a) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_v8_dev_stage(blockIdx.x, blockIdx.y, gridDim.y, threadIdx.x, sm, smax, a);
}

constexpr int kDevPlanMaxEntries = 512;
constexpr int kDevPlanMaxExperts = 512;
constexpr int kDevPlanSortBins = 32;

__device__ __forceinline__ int dev_plan_count_bin(int cnt) {
    return cnt >= kDevPlanSortBins ? 0 : (kDevPlanSortBins - cnt);
}

struct PlanInV8DevArgs {
    const int32_t* ids;
    int n_entries, k, n_expert, n_embd, n_ff;
    long long cap;
    const uint64_t* ptab;
    const Exl3ExpertDesc* descs;
    const float* x;
    ActRef xa;
    unsigned long long* grp_ptr;
    int32_t* grp_start;
    int32_t* ent_dst;
    int32_t* ent_tok;
    int32_t* out_meta;
    int32_t* d_ids_host;
    const uint32_t* d_gen;
    uint64_t* d_status;
    uint64_t wide_cond_gu, wide_cond_dn;
};

// Fused device-side MoE planner + exl3_in_v8_dev:
// Grid (2 * n_embd / 128, gy), 128 threads. Each CTA builds the compact resident plan in shared memory (zero
// inter-CTA spin/sync) with a 32-bin stable descending-count sort so heavy straggler experts launch first in the
// wave; CTA (0, 0) writes the global plan, d_ids_host, conditional handles, and d_status immediately after the sort
// before transforming its own (m, b) slice. Bitwise identical to separate plan + exl3_in_v8_dev.
__global__ void __launch_bounds__(kHad) exl3_dev_moe_plan_in_kernel(PlanInV8DevArgs a) {
    __shared__ int32_t s_ids[kDevPlanMaxEntries];
    __shared__ uint8_t s_hit[kDevPlanMaxEntries];
    __shared__ uint16_t s_rank[kDevPlanMaxEntries];
    __shared__ int32_t s_cnt[kDevPlanMaxExperts];
    __shared__ int32_t s_first[kDevPlanMaxExperts];
    __shared__ int32_t s_ent[kDevPlanMaxExperts];
    __shared__ int32_t s_ord_eid[kDevPlanMaxEntries];
    __shared__ uint16_t s_bin_rank[kDevPlanMaxEntries];
    __shared__ int32_t s_bin_cnt[kDevPlanSortBins];
    __shared__ int32_t s_bin_off[kDevPlanSortBins];
    __shared__ int32_t s_grp_eid[kDevPlanMaxEntries];
    __shared__ int32_t s_grp_start[kDevPlanMaxEntries + 1];
    __shared__ int32_t s_ent_tok[kDevPlanMaxEntries];
    __shared__ int32_t s_wg[4];
    __shared__ int32_t s_we[4];
    __shared__ int32_t s_n_misses;
    __shared__ int32_t s_n_dropped;
    __shared__ int32_t s_max_rows;
    __shared__ float sm[kHad];
    __shared__ float smax[4];

    const int tx = (int) threadIdx.x;
    const bool leader = (blockIdx.x == 0 && blockIdx.y == 0);

    for (int e = tx; e < a.n_expert; e += kHad) {
        s_cnt[e] = 0;
        s_first[e] = -1;
    }
    if (tx < kDevPlanSortBins) s_bin_cnt[tx] = 0;
    if (tx == 0) {
        s_n_misses = 0;
        s_n_dropped = 0;
        s_max_rows = 0;
    }
    __syncthreads();

    for (int j = tx; j < a.n_entries; j += kHad) {
        const int32_t eid = a.ids[j];
        s_ids[j] = eid;
        if (leader && a.d_ids_host != nullptr) a.d_ids_host[j] = eid;
        uint8_t hit = 0;
        if (eid == -1) {
            if (leader) atomicAdd(&s_n_dropped, 1);
        } else if (eid >= 0 && eid < a.n_expert && a.ptab[eid] != 0ull) {
            hit = 1;
        } else {
            if (leader) atomicAdd(&s_n_misses, 1);
        }
        s_hit[j] = hit;
    }
    __syncthreads();

    if (tx < 32) {
        for (int c = 0; c < a.n_entries; c += 32) {
            const int j = c + tx;
            const bool active = (j < a.n_entries) && (s_hit[j] != 0);
            const int x = active ? s_ids[j] : -1;
            unsigned same = __ballot_sync(0xffffffffu, active);
#pragma unroll
            for (int bit = 0; bit < 9; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, active && (((x >> bit) & 1) != 0));
                same &= ((x >> bit) & 1) ? set : ~set;
            }
            if (active) {
                const int base = s_cnt[x];
                const int r = base + __popc(same & ((1u << tx) - 1u));
                s_rank[j] = (uint16_t) r;
                if (r == 0) s_first[x] = j;
                __syncwarp(same);
                if (tx == __ffs(same) - 1) s_cnt[x] = base + __popc(same);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Compact unique active experts in ascending first-occurrence order.
    const int lane = tx & 31;
    const int warp = tx >> 5;
    int run_g = 0;
    for (int base = 0; base < a.n_entries; base += kHad) {
        const int j = base + tx;
        int x_first = -1, ig = 0;
        if (j < a.n_entries && s_hit[j] != 0) {
            const int eid = s_ids[j];
            if (s_first[eid] == j) {
                x_first = eid;
                ig = 1;
            }
        }
        const int ig0 = ig;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int vg = __shfl_up_sync(0xffffffffu, ig, o);
            if (lane >= o) ig += vg;
        }
        if (lane == 31) s_wg[warp] = ig;
        __syncthreads();
        int wg_excl = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) wg_excl += s_wg[w];
        }
        const int tot_g = s_wg[0] + s_wg[1] + s_wg[2] + s_wg[3];
        if (x_first >= 0) {
            const int fo = run_g + wg_excl + ig - ig0;
            s_ord_eid[fo] = x_first;
            if (leader) atomicMax(&s_max_rows, s_cnt[x_first]);
        }
        run_g += tot_g;
        __syncthreads();
    }

    // Stable 32-bin counting sort descending by row count (warp 0, 5-bit ballot + single-warp prefix scan).
    if (tx < 32) {
        for (int c = 0; c < run_g; c += 32) {
            const int g0 = c + tx;
            const bool active = g0 < run_g;
            const int b = active ? dev_plan_count_bin(s_cnt[s_ord_eid[g0]]) : -1;
            unsigned same = __ballot_sync(0xffffffffu, active);
#pragma unroll
            for (int bit = 0; bit < 5; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, active && (((b >> bit) & 1) != 0));
                same &= ((b >> bit) & 1) ? set : ~set;
            }
            if (active) {
                const int base = s_bin_cnt[b];
                s_bin_rank[g0] = (uint16_t) (base + __popc(same & ((1u << tx) - 1u)));
                __syncwarp(same);
                if (tx == __ffs(same) - 1) s_bin_cnt[b] = base + __popc(same);
            }
            __syncwarp();
        }
        int bc = s_bin_cnt[tx];
        const int bc0 = bc;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, bc, o);
            if (tx >= o) bc += v;
        }
        s_bin_off[tx] = bc - bc0;
    }
    __syncthreads();

    for (int g0 = tx; g0 < run_g; g0 += kHad) {
        const int eid = s_ord_eid[g0];
        const int b = dev_plan_count_bin(s_cnt[eid]);
        s_grp_eid[s_bin_off[b] + (int) s_bin_rank[g0]] = eid;
    }
    __syncthreads();

    // Exclusive prefix scan of sorted group counts -> grp_start and per-expert entry base.
    int run_e = 0;
    for (int base = 0; base < run_g; base += kHad) {
        const int g = base + tx;
        const int eid = g < run_g ? s_grp_eid[g] : -1;
        int ie = eid >= 0 ? s_cnt[eid] : 0;
        const int ie0 = ie;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int ve = __shfl_up_sync(0xffffffffu, ie, o);
            if (lane >= o) ie += ve;
        }
        if (lane == 31) s_we[warp] = ie;
        __syncthreads();
        int we_excl = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) we_excl += s_we[w];
        }
        const int tot_e = s_we[0] + s_we[1] + s_we[2] + s_we[3];
        if (eid >= 0) {
            const int eoff = run_e + we_excl + ie - ie0;
            s_ent[eid] = eoff;
            s_grp_start[g] = eoff;
            if (leader) {
                a.grp_ptr[g] = (unsigned long long) a.ptab[eid];
                a.grp_start[g] = eoff;
            }
        }
        run_e += tot_e;
        __syncthreads();
    }

    for (int j = tx; j < a.n_entries; j += kHad) {
        if (s_hit[j] != 0) {
            const int at = s_ent[s_ids[j]] + (int) s_rank[j];
            const int tok = j / a.k;
            s_ent_tok[at] = tok;
            if (leader) {
                a.ent_dst[at] = j;
                a.ent_tok[at] = tok;
            }
        }
    }
    if (tx == 0) s_grp_start[run_g] = run_e;
    __syncthreads();

    if (leader && tx == 0) {
        a.grp_start[run_g] = run_e;
        a.out_meta[0] = run_g;
        a.out_meta[1] = run_e;
        a.out_meta[2] = s_n_misses;
        a.out_meta[3] = s_n_dropped;
        a.out_meta[4] = s_max_rows;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        const unsigned int run_wide = (s_max_rows > 4) ? 1u : 0u;
        if (a.wide_cond_gu != 0ull)
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(a.wide_cond_gu), run_wide);
        if (a.wide_cond_dn != 0ull)
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(a.wide_cond_dn), run_wide);
#endif
        if (a.d_status != nullptr && a.d_gen != nullptr) {
            __threadfence_system();
            const uint32_t gen = *a.d_gen;
            *a.d_status = (static_cast<uint64_t>(gen) << 32) |
                          (static_cast<uint64_t>(static_cast<uint32_t>(s_n_misses) & 0xffffu) << 16) |
                          static_cast<uint64_t>(static_cast<uint32_t>(run_g) & 0xffffu);
        }
    }

    const int nb = a.n_embd / kHad, m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb, i = b * kHad + tx;
    for (int g = (int) blockIdx.y; g < run_g; g += (int) gridDim.y) {
        const int e0 = s_grp_start[g], e1 = s_grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = s_grp_eid[g];
        const size_t vo = (size_t) a.descs[ex].vec_off;
        const __half* suh = (const __half*) (a.ptab[ex] + vo) + (m ? a.n_embd + a.n_ff : 0);
        const float suh_v = __half2float(suh[i]);
        for (int e = e0; e < e1; ++e) {
            const float v = fwht128(a.x[(size_t) s_ent_tok[e] * (size_t) a.n_embd + i] * suh_v, sm, tx);
            split128(v, smax, a.xa, (size_t) m * (size_t) a.cap + (size_t) e, a.n_embd, b, (unsigned) tx);
        }
    }
}

// h[e] = H (suh_d * silu(g) * u), split,  g = H (gate inner) * svh_g,  u = H (up inner) * svh_u.
// Grid (n_ff / 128, cap).  When swiglu_limit > 0: g capped at limit, u clamped to [-limit, limit].
__device__ __forceinline__ void exl3_mid_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                               ActRef ha, size_t vec_off, const uint32_t* __restrict__ grp_vec_off,
                                               int n_embd, int n_ff, long long cap, float swiglu_limit,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr,
                                               const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* vec = (const __half*) (grp_ptr[g] + vo);
    float gv = fwht128(gu[(size_t) e * n_ff + i], sm, tx) * __half2float(vec[n_embd + i]);
    float uv = fwht128(gu[((size_t) cap + e) * n_ff + i], sm, tx) * __half2float(vec[2 * n_embd + n_ff + i]);
    if (swiglu_limit > 0.f) {
        gv = fminf(gv, swiglu_limit);
        uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
    }
    const float h = (gv / (1.f + expf(-gv))) * uv;
    split128(fwht128(h * __half2float(vec[2 * (n_embd + n_ff) + i]), sm, tx), smax, ha, (size_t) e, n_ff, bx, tx);
}

__global__ void __launch_bounds__(kHad) exl3_mid_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                                        ActRef ha, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                        long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   vec_off, grp_vec_off, n_embd, n_ff, cap, swiglu_limit);
}

__global__ void __launch_bounds__(kHad) exl3_mid_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ gu, ActRef ha, int n_embd,
                                                               int n_ff, long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   0, nullptr, n_embd, n_ff, cap, swiglu_limit, descs, ent_expert_ids, ent_dst);
}

// out[dst[e]] = H (down inner) * svh_d.  Grid (n_embd / 128, cap).
__device__ __forceinline__ void exl3_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups,
                                               const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                               float* __restrict__ out, size_t vec_off,
                                               const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr) {
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* svh = (const __half*) (grp_ptr[g] + vo) + 2 * (n_embd + n_ff) + n_ff;
    out[(size_t) ent_dst[e] * n_embd + i] = fwht128(dn[(size_t) e * n_embd + i], sm, tx) * __half2float(svh[i]);
}

__global__ void __launch_bounds__(kHad) exl3_out_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                                        float* __restrict__ out, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   vec_off, grp_vec_off, n_embd, n_ff);
}

__global__ void __launch_bounds__(kHad) exl3_out_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ dn, float* __restrict__ out,
                                                               int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   0, nullptr, n_embd, n_ff, descs, ent_expert_ids);
}

}  // namespace
}  // namespace basalt::kernels
