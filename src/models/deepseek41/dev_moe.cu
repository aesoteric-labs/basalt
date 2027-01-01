// src/models/deepseek41/dev_moe.cu - device-side routed STQ MoE planner and conditional all-hit weighted sum.
#include "models/deepseek41/dev_moe.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kDevPlanThreads = 512;
static_assert(kDevMoeMaxEntries <= kDevPlanThreads, "one thread per routed entry");
static_assert(kDevMoeMaxExperts <= kDevPlanThreads, "one thread per expert");
static_assert(kDevMoeMaxExperts <= 512, "9 ballot bits cover 0..511");

__device__ __forceinline__ void ds41_dev_moe_plan_stage(int tid, const int32_t* ids, int n_entries, int k,
                                                        const uint64_t* ptab, int n_expert, Ds41DevMoePlan* plan,
                                                        int32_t* d_ids_host, const uint32_t* d_gen,
                                                        uint64_t* d_status, uint64_t wide_cond_gu,
                                                        uint64_t wide_cond_dn) {
    __shared__ int32_t s_ids[kDevMoeMaxEntries];
    __shared__ uint8_t s_hit[kDevMoeMaxEntries];
    __shared__ uint16_t s_rank[kDevMoeMaxEntries];
    __shared__ int32_t s_cnt[kDevMoeMaxExperts];
    __shared__ int32_t s_first[kDevMoeMaxExperts];
    __shared__ int32_t s_ent[kDevMoeMaxExperts];
    __shared__ int32_t s_ord_eid[kDevMoeMaxEntries];
    __shared__ int32_t s_sorted_eid[kDevMoeMaxEntries];
    __shared__ uint16_t s_bin_rank[kDevMoeMaxEntries];
    __shared__ int32_t s_bin_cnt[kDevMoeSortBins];
    __shared__ int32_t s_bin_off[kDevMoeSortBins];
    __shared__ int32_t s_wg[16];
    __shared__ int32_t s_we[16];
    __shared__ int32_t s_n_groups;
    __shared__ int32_t s_n_hits;
    __shared__ int32_t s_n_misses;
    __shared__ int32_t s_n_dropped;
    __shared__ int32_t s_max_rows;

    s_cnt[tid] = 0;
    s_first[tid] = -1;
    if (tid < kDevMoeSortBins) s_bin_cnt[tid] = 0;
    if (tid == 0) {
        s_n_groups = 0;
        s_n_hits = 0;
        s_n_misses = 0;
        s_n_dropped = 0;
        s_max_rows = 0;
    }
    __syncthreads();

    if (tid < n_entries) {
        const int32_t eid = ids[tid];
        s_ids[tid] = eid;
        if (d_ids_host != nullptr) d_ids_host[tid] = eid;
        uint8_t hit = 0;
        if (eid == -1) {
            atomicAdd(&s_n_dropped, 1);
        } else if (eid >= 0 && eid < n_expert && ptab[eid] != 0ull) {
            hit = 1;
        } else {
            atomicAdd(&s_n_misses, 1);
        }
        s_hit[tid] = hit;
    }
    __syncthreads();

    // Rank hit entries per expert in ascending entry order (warp 0 walks 32 entries at a time).
    if (tid < 32) {
        for (int c = 0; c < n_entries; c += 32) {
            const int j = c + tid;
            const bool active = (j < n_entries) && (s_hit[j] != 0);
            const int x = active ? s_ids[j] : -1;
            unsigned same = __ballot_sync(0xffffffffu, active);
#pragma unroll
            for (int bit = 0; bit < 9; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, active && (((x >> bit) & 1) != 0));
                same &= ((x >> bit) & 1) ? set : ~set;
            }
            if (active) {
                const int base = s_cnt[x];
                const int r = base + __popc(same & ((1u << tid) - 1u));
                s_rank[j] = (uint16_t) r;
                if (r == 0) s_first[x] = j;
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s_cnt[x] = base + __popc(same);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Compact unique active experts in ascending first-occurrence order.
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int x_first = -1;
    int ig = 0;
    int ie = 0;
    if (tid < n_entries && s_hit[tid] != 0) {
        const int eid = s_ids[tid];
        if (s_first[eid] == tid) {
            x_first = eid;
            ig = 1;
            ie = s_cnt[eid];
        }
    }
    const int ig0 = ig;
    const int ie0 = ie;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vg = __shfl_up_sync(0xffffffffu, ig, o);
        const int ve = __shfl_up_sync(0xffffffffu, ie, o);
        if (lane >= o) {
            ig += vg;
            ie += ve;
        }
    }
    if (lane == 31) {
        s_wg[warp] = ig;
        s_we[warp] = ie;
    }
    __syncthreads();

    if (warp == 0) {
        int g = lane < 16 ? s_wg[lane] : 0;
        int e = lane < 16 ? s_we[lane] : 0;
        const int g_in = g;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int vg = __shfl_up_sync(0xffffffffu, g, o);
            const int ve = __shfl_up_sync(0xffffffffu, e, o);
            if (lane >= o) {
                g += vg;
                e += ve;
            }
        }
        if (lane < 16) s_wg[lane] = g - g_in;
        if (lane == 15) {
            s_n_groups = g;
            s_n_hits = e;
        }
    }
    __syncthreads();

    if (x_first >= 0) {
        s_ord_eid[s_wg[warp] + ig - ig0] = x_first;
        atomicMax(&s_max_rows, ie0);
    }
    __syncthreads();

    // Stable 32-bin counting sort descending by row count (warp 0, 5-bit ballot + single-warp prefix scan) so
    // heavy straggler experts always occupy the lowest group indices and launch first in the wave.
    if (tid < 32) {
        const int ng = s_n_groups;
        for (int c = 0; c < ng; c += 32) {
            const int g0 = c + tid;
            const bool active = g0 < ng;
            const int b = active ? dev_moe_count_sort_bin(s_cnt[s_ord_eid[g0]]) : -1;
            unsigned same = __ballot_sync(0xffffffffu, active);
#pragma unroll
            for (int bit = 0; bit < 5; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, active && (((b >> bit) & 1) != 0));
                same &= ((b >> bit) & 1) ? set : ~set;
            }
            if (active) {
                const int base = s_bin_cnt[b];
                s_bin_rank[g0] = (uint16_t) (base + __popc(same & ((1u << tid) - 1u)));
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s_bin_cnt[b] = base + __popc(same);
            }
            __syncwarp();
        }
        int bc = s_bin_cnt[tid];
        const int bc0 = bc;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, bc, o);
            if (tid >= o) bc += v;
        }
        s_bin_off[tid] = bc - bc0;
    }
    __syncthreads();

    if (tid < s_n_groups) {
        const int eid = s_ord_eid[tid];
        const int b = dev_moe_count_sort_bin(s_cnt[eid]);
        s_sorted_eid[s_bin_off[b] + (int) s_bin_rank[tid]] = eid;
    }
    __syncthreads();

    // Exclusive prefix scan of sorted group counts -> grp_start and per-expert entry base.
    int se = (tid < s_n_groups) ? s_cnt[s_sorted_eid[tid]] : 0;
    const int se0 = se;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, se, o);
        if (lane >= o) se += v;
    }
    if (lane == 31) s_we[warp] = se;
    __syncthreads();
    if (warp == 0) {
        int e = lane < 16 ? s_we[lane] : 0;
        const int e_in = e;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, e, o);
            if (lane >= o) e += v;
        }
        if (lane < 16) s_we[lane] = e - e_in;
    }
    __syncthreads();

    if (tid < s_n_groups) {
        const int eid = s_sorted_eid[tid];
        const int eoff = s_we[warp] + se - se0;
        s_ent[eid] = eoff;
        plan->grp_ptr[tid] = (unsigned long long) ptab[eid];
        plan->grp_start[tid] = eoff;
    }
    __syncthreads();
    if (tid < n_entries && s_hit[tid] != 0) {
        const int at = s_ent[s_ids[tid]] + (int) s_rank[tid];
        plan->ent_dst[at] = tid;
        plan->ent_tok[at] = tid / k;
    }
    if (tid == 0) {
        plan->grp_start[s_n_groups] = s_n_hits;
        plan->n_groups = s_n_groups;
        plan->n_hits = s_n_hits;
        plan->n_misses = s_n_misses;
        plan->n_dropped = s_n_dropped;
        plan->max_group_rows = s_max_rows;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        const unsigned int run_wide = (s_max_rows > 4) ? 1u : 0u;
        if (wide_cond_gu != 0ull)
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(wide_cond_gu), run_wide);
        if (wide_cond_dn != 0ull)
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(wide_cond_dn), run_wide);
#else
        (void) wide_cond_gu;
        (void) wide_cond_dn;
#endif
    }
    __syncthreads();

    if (tid == 0 && d_status != nullptr && d_gen != nullptr) {
        __threadfence_system();
        const uint32_t gen = *d_gen;
        *d_status = (static_cast<uint64_t>(gen) << 32) |
                    (static_cast<uint64_t>(static_cast<uint32_t>(s_n_misses) & 0xffffu) << 16) |
                    static_cast<uint64_t>(static_cast<uint32_t>(s_n_groups) & 0xffffu);
    }
}

__global__ void __launch_bounds__(kDevPlanThreads)
ds41_dev_moe_plan_kernel(const int32_t* ids, int n_entries, int k, const uint64_t* ptab, int n_expert,
                         Ds41DevMoePlan* plan, int32_t* d_ids_host, const uint32_t* d_gen, uint64_t* d_status,
                         uint64_t wide_cond_gu, uint64_t wide_cond_dn) {
    ds41_dev_moe_plan_stage((int) threadIdx.x, ids, n_entries, k, ptab, n_expert, plan, d_ids_host, d_gen, d_status,
                            wide_cond_gu, wide_cond_dn);
}

__device__ __forceinline__ uint32_t ds41_pred_weight_q(float w) {
    if (!isfinite(w) || w <= 0.0f) return 0u;
    if (w >= 16.0f) return 16u << 16;
    return static_cast<uint32_t>(w * 65536.0f + 0.5f);
}

__device__ __forceinline__ void ds41_pred_filter_stage(int tid, const int32_t* pred_ids, const float* pred_rw,
                                                       int n_entries, const uint64_t* ptab, int n_expert,
                                                       int32_t* d_pred_ids_host, int max_out, const uint32_t* d_gen,
                                                       uint64_t* d_pred_status) {
    __shared__ int32_t s_cnt[kDevMoeMaxExperts];
    __shared__ uint32_t s_wsum[kDevMoeMaxExperts];
    __shared__ int32_t s_first[kDevMoeMaxExperts];
    __shared__ int32_t s_list_id[kDevMoeMaxExperts];
    __shared__ int32_t s_list_cnt[kDevMoeMaxExperts];
    __shared__ uint32_t s_list_wsum[kDevMoeMaxExperts];
    __shared__ int32_t s_list_first[kDevMoeMaxExperts];
    __shared__ int32_t s_n_miss;

    s_cnt[tid] = 0;
    s_wsum[tid] = 0u;
    s_first[tid] = 0x7fffffff;
    if (tid == 0) s_n_miss = 0;
    __syncthreads();

    if (tid < n_entries) {
        const int32_t eid = pred_ids[tid];
        if (eid >= 0 && eid < n_expert && ptab[eid] == 0ull) {
            atomicAdd(&s_cnt[eid], 1);
            if (pred_rw != nullptr) atomicAdd(&s_wsum[eid], ds41_pred_weight_q(pred_rw[tid]));
            atomicMin(&s_first[eid], tid);
        }
    }
    __syncthreads();

    if (tid < n_expert && s_cnt[tid] > 0) {
        const int pos = atomicAdd(&s_n_miss, 1);
        s_list_id[pos] = tid;
        s_list_cnt[pos] = s_cnt[tid];
        s_list_wsum[pos] = s_wsum[tid];
        s_list_first[pos] = s_first[tid];
    }
    __syncthreads();

    if (tid == 0) {
        const int total = s_n_miss;
        const int out_n = total < max_out ? total : max_out;
        for (int o = 0; o < out_n; ++o) {
            int best = o;
            int best_cnt = s_list_cnt[o];
            uint32_t best_wsum = s_list_wsum[o];
            int best_first = s_list_first[o];
            for (int j = o + 1; j < total; ++j) {
                const int c = s_list_cnt[j];
                const uint32_t ws = s_list_wsum[j];
                const int f = s_list_first[j];
                if (c > best_cnt || (c == best_cnt && (ws > best_wsum || (ws == best_wsum && f < best_first)))) {
                    best = j;
                    best_cnt = c;
                    best_wsum = ws;
                    best_first = f;
                }
            }
            if (best != o) {
                const int32_t id = s_list_id[best];
                const int32_t cnt = s_list_cnt[best];
                const uint32_t ws = s_list_wsum[best];
                const int32_t fst = s_list_first[best];
                s_list_id[best] = s_list_id[o];
                s_list_cnt[best] = s_list_cnt[o];
                s_list_wsum[best] = s_list_wsum[o];
                s_list_first[best] = s_list_first[o];
                s_list_id[o] = id;
                s_list_cnt[o] = cnt;
                s_list_wsum[o] = ws;
                s_list_first[o] = fst;
            }
            if (d_pred_ids_host != nullptr) d_pred_ids_host[o] = s_list_id[o];
        }
        if (d_pred_status != nullptr && d_gen != nullptr) {
            __threadfence_system();
            const uint32_t gen = *d_gen;
            *d_pred_status = (static_cast<uint64_t>(gen) << 32) |
                             (static_cast<uint64_t>(static_cast<uint32_t>(out_n) & 0xffffu) << 16) |
                             static_cast<uint64_t>(static_cast<uint32_t>(total) & 0xffffu);
        }
    }
}

__global__ void __launch_bounds__(kDevPlanThreads)
ds41_pred_filter_kernel(const int32_t* pred_ids, const float* pred_rw, int n_entries, const uint64_t* ptab,
                        int n_expert, int32_t* d_pred_ids_host, int max_out, const uint32_t* d_gen,
                        uint64_t* d_pred_status) {
    ds41_pred_filter_stage((int) threadIdx.x, pred_ids, pred_rw, n_entries, ptab, n_expert, d_pred_ids_host, max_out,
                           d_gen, d_pred_status);
}

constexpr int kFoldPrepThreads = 256;

__device__ __forceinline__ void ds41_folded_lookahead_prep_stage(int tid, int tok, const float* __restrict__ x,
                                                                 const float* __restrict__ sh_out,
                                                                 const float* __restrict__ norm_w, int n_embd,
                                                                 float eps, float shared_scale, float* __restrict__ out) {
    __shared__ float s_warp[kFoldPrepThreads / 32];
    __shared__ float s_inv;
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
    const float* xt = x + base;
    const float* st = (sh_out != nullptr && shared_scale != 0.0f) ? (sh_out + base) : nullptr;
    float* ot = out + base;
    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += kFoldPrepThreads) {
        const float v = st ? fmaf(shared_scale, st[i], xt[i]) : xt[i];
        ss = fmaf(v, v, ss);
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < (kFoldPrepThreads / 32) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = (kFoldPrepThreads / 64); off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < n_embd; i += kFoldPrepThreads) {
        const float v = st ? fmaf(shared_scale, st[i], xt[i]) : xt[i];
        ot[i] = v * inv * (norm_w != nullptr ? norm_w[i] : 1.0f);
    }
}

__global__ void __launch_bounds__(kFoldPrepThreads)
ds41_folded_lookahead_prep_kernel(const float* __restrict__ x, const float* __restrict__ sh_out,
                                  const float* __restrict__ norm_w, int n_embd, float eps, float shared_scale,
                                  float* __restrict__ out) {
    ds41_folded_lookahead_prep_stage((int) threadIdx.x, (int) blockIdx.x, x, sh_out, norm_w, n_embd, eps, shared_scale,
                                     out);
}

__device__ __forceinline__ void ds41_wsum_dev_all_hits_stage(int i, int t, const float* ex_rows, const float* w,
                                                             const int32_t* ids, const Ds41DevMoePlan* plan,
                                                             const float* add, int n_rows, int n, float* out) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    if (plan->n_misses != 0) return;
    if (i >= n) return;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = t * n_rows + k;
        v[k] = (k < n_rows && ids[r] >= 0) ? ex_rows[(size_t) r * n + i] : 0.f;
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[t * n_rows + k] * v[k];
    out[(size_t) t * n + i] = add ? s + add[(size_t) t * n + i] : s;
}

__global__ void ds41_wsum_dev_all_hits_kernel(const float* ex_rows, const float* w, const int32_t* ids,
                                              const Ds41DevMoePlan* plan, const float* add, int n_rows, int n,
                                              float* out) {
    ds41_wsum_dev_all_hits_stage((int) (blockIdx.x * blockDim.x + threadIdx.x), (int) blockIdx.y, ex_rows, w, ids,
                                 plan, add, n_rows, n, out);
}

__device__ __forceinline__ unsigned long long ds41_globaltimer_ns() {
    unsigned long long t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void ds41_dev_moe_miss_wait_stage(const Ds41DevMoePlan* plan, const uint32_t* d_gen,
                                                             uint32_t layer_local, uint32_t* d_miss_ready,
                                                             const uint32_t* d_miss_done,
                                                             const uint32_t* d_miss_abort,
                                                             unsigned long long* d_wait_abort,
                                                             unsigned long long bound_ns) {
    if (plan->n_misses == 0) return;
    const uint32_t gen = *d_gen;
    __threadfence_system();
    kernels::doorbell_store_release(d_miss_ready, gen);
    const unsigned long long t0 = ds41_globaltimer_ns();
    int check_cd = 64;
    for (;;) {
        if (kernels::doorbell_load_relaxed(d_miss_done) == gen) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
            return;
        }
        if (--check_cd == 0) {
            check_cd = 64;
            if (d_miss_abort != nullptr && kernels::doorbell_load_relaxed(d_miss_abort) == gen) {
                cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
                return;
            }
            const unsigned long long elapsed = ds41_globaltimer_ns() - t0;
            if (elapsed >= kernels::kWaitPollNs &&
                kernels::wait_give_up(d_wait_abort, elapsed, bound_ns,
                                      kernels::wait_abort_code_of(kernels::kWaitHostRelease, 0u, layer_local, 0u))) {
                return;
            }
        }
        spin_pause();
    }
}

__global__ void ds41_dev_moe_miss_wait_kernel(const Ds41DevMoePlan* plan, const uint32_t* d_gen, uint32_t layer_local,
                                              uint32_t* d_miss_ready, const uint32_t* d_miss_done,
                                              const uint32_t* d_miss_abort, unsigned long long* d_wait_abort,
                                              unsigned long long bound_ns) {
    ds41_dev_moe_miss_wait_stage(plan, d_gen, layer_local, d_miss_ready, d_miss_done, d_miss_abort, d_wait_abort,
                                 bound_ns);
}

__device__ __forceinline__ void ds41_dev_moe_signal_done_stage(uint32_t* d_miss_done, uint32_t gen) {
    __threadfence_system();
    kernels::doorbell_store_release(d_miss_done, gen);
}

__global__ void ds41_dev_moe_signal_done_kernel(uint32_t* d_miss_done, uint32_t gen) {
    ds41_dev_moe_signal_done_stage(d_miss_done, gen);
}

#if !defined(BASALT_CUDA_CC) || BASALT_CUDA_CC >= 100
__device__ __forceinline__ void ds41_wait_until_ns(uint64_t due) {
    for (;;) {
        const uint64_t t = ds41_globaltimer_ns();
        if (t >= due) return;
        const uint64_t left = due - t;
        __nanosleep(static_cast<unsigned>(left > 2000u ? 1000u : (left > 64u ? left / 2u : 32u)));
    }
}

// GPU router-picked paced cp.async.bulk.prefetch.L2 on sm_100 / sm_120 (Blackwell):
// reads resident expert blobs [grp_ptr[g], grp_ptr[g] + bytes) into L2 in paced 32 KiB chunks while shared_impl runs
// concurrently on stream_. Writes nothing — 100% exactness-preserving.
__global__ void __launch_bounds__(32)
ds41_dev_moe_l2_prefetch_kernel(const Ds41DevMoePlan* __restrict__ plan, const int32_t* __restrict__ ids,
                                const kernels::Exl3ExpertDesc* __restrict__ descs, int n_expert, int max_groups,
                                uint32_t chunk_bytes, uint32_t max_bytes_per_expert, uint64_t ns_per_piece) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (threadIdx.x != 0) return;
    const int ng_raw = plan->n_groups;
    const int ng = ng_raw < max_groups ? ng_raw : max_groups;
    if (ng <= 0) return;
    const uint64_t c = (uint64_t) blockIdx.x;
    const uint64_t gdim = (uint64_t) gridDim.x;
    const uint64_t t0 = ds41_globaltimer_ns();
    uint64_t piece = 0;
    for (int g = 0; g < ng; ++g) {
        const int e0 = plan->grp_start[g];
        const int e1 = plan->grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = ids[plan->ent_dst[e0]];
        if (ex < 0 || ex >= n_expert) continue;
        const unsigned long long ptr = plan->grp_ptr[g];
        if (ptr == 0ull || (ptr & 15ull) != 0ull) continue;
        const uint32_t bytes = dev_moe_l2_prefetch_bytes(descs[ex].down_off, max_bytes_per_expert);
        const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
        for (uint32_t off = 0; off < bytes; off += chunk_bytes, ++piece) {
            if (piece % gdim != c) continue;
            if (ns_per_piece > 0ull) ds41_wait_until_ns(t0 + piece * ns_per_piece);
            const uint32_t left = bytes - off;
            const uint32_t sz = left < chunk_bytes ? left : chunk_bytes;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p + off), "r"(sz) : "memory");
        }
    }
#else
    (void) plan; (void) ids; (void) descs; (void) n_expert; (void) max_groups; (void) chunk_bytes;
    (void) max_bytes_per_expert; (void) ns_per_piece;
#endif
}
#endif

}  // namespace

void launch_ds41_dev_moe_plan(const int32_t* ids, int n_entries, int k, const uint64_t* ptab, int n_expert,
                              Ds41DevMoePlan* plan, int32_t* d_ids_host, const uint32_t* d_gen,
                              uint64_t* d_status, void* stream, uint64_t wide_cond_gu, uint64_t wide_cond_dn) {
    if (n_entries <= 0 || n_entries > kDevMoeMaxEntries || n_expert <= 0 || n_expert > kDevMoeMaxExperts || k <= 0) {
        basalt::log::error("basalt deepseek41", "ds41_dev_moe_plan: invalid dims entries=%d k=%d n_expert=%d",
                           n_entries, k, n_expert);
        std::exit(1);
    }
    ds41_dev_moe_plan_kernel<<<1, kDevPlanThreads, 0, (cudaStream_t) stream>>>(
        ids, n_entries, k, ptab, n_expert, plan, d_ids_host, d_gen, d_status, wide_cond_gu, wide_cond_dn);
}

void launch_ds41_folded_lookahead_prep(const float* x, const float* sh_out, const float* norm_w, int n_tokens,
                                       int n_embd, float eps, float shared_scale, float* out, void* stream) {
    if (!x || !out || n_tokens <= 0 || n_embd <= 0) return;
    ds41_folded_lookahead_prep_kernel<<<dim3((unsigned) n_tokens), dim3(kFoldPrepThreads), 0, (cudaStream_t) stream>>>(
        x, sh_out, norm_w, n_embd, eps, shared_scale, out);
}

void launch_ds41_pred_filter(const int32_t* pred_ids, int n_entries, const uint64_t* ptab, int n_expert,
                             int32_t* d_pred_ids_host, int max_out, const uint32_t* d_gen,
                             uint64_t* d_pred_status, void* stream, const float* pred_rw) {
    if (n_entries <= 0 || n_entries > kDevMoeMaxEntries || n_expert <= 0 || n_expert > kDevMoeMaxExperts ||
        max_out < 0 || max_out > kDevMoeMaxExperts) {
        basalt::log::error("basalt deepseek41",
                           "ds41_pred_filter: invalid dims entries=%d n_expert=%d max_out=%d",
                           n_entries, n_expert, max_out);
        std::exit(1);
    }
    ds41_pred_filter_kernel<<<1, kDevPlanThreads, 0, (cudaStream_t) stream>>>(
        pred_ids, pred_rw, n_entries, ptab, n_expert, d_pred_ids_host, max_out, d_gen, d_pred_status);
}

void launch_ds41_wsum_dev_all_hits(const float* ex_rows, const float* w, const int32_t* ids,
                                   const Ds41DevMoePlan* plan, const float* add, int n_tokens, int n_rows, int n,
                                   float* out, void* stream) {
    if (n_tokens <= 0 || n <= 0) return;
    kernels::launch_pdl(ds41_wsum_dev_all_hits_kernel, dim3((unsigned) ((n + 255) / 256), (unsigned) n_tokens),
                        dim3(256), 0, (cudaStream_t) stream, ex_rows, w, ids, plan, add, n_rows, n, out);
}

void launch_ds41_dev_moe_miss_wait(const Ds41DevMoePlan* plan, const uint32_t* d_gen, uint32_t layer_local,
                                   uint32_t* d_miss_ready, const uint32_t* d_miss_done,
                                   const uint32_t* d_miss_abort, unsigned long long* d_wait_abort, void* stream,
                                   unsigned long long bound_ns) {
    ds41_dev_moe_miss_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(plan, d_gen, layer_local, d_miss_ready,
                                                                      d_miss_done, d_miss_abort, d_wait_abort,
                                                                      bound_ns);
}

void launch_ds41_dev_moe_signal_done(uint32_t* d_miss_done, uint32_t gen, void* stream) {
    ds41_dev_moe_signal_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_miss_done, gen);
}

bool ds41_dev_moe_l2_prefetch_supported() noexcept {
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
    return false;
#else
    static std::atomic<signed char> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    signed char k = known[dev].load(std::memory_order_acquire);
    if (k == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        k = major >= 10 ? 1 : -1;
        known[dev].store(k, std::memory_order_release);
    }
    return k > 0;
#endif
}

void launch_ds41_dev_moe_l2_prefetch(const Ds41DevMoePlan* plan, const int32_t* ids,
                                     const kernels::Exl3ExpertDesc* descs, int n_expert, void* stream) {
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
    (void) plan; (void) ids; (void) descs; (void) n_expert; (void) stream;
#else
    if (!plan || !ids || !descs || n_expert <= 0 || !ds41_dev_moe_l2_prefetch_supported()) return;
    ds41_dev_moe_l2_prefetch_kernel<<<kDevMoeL2PrefetchCtas, 32, 0, (cudaStream_t) stream>>>(
        plan, ids, descs, n_expert, kDevMoeL2PrefetchMaxGroups, kDevMoeL2PrefetchChunkBytes,
        kDevMoeL2PrefetchMaxBytesPerExpert, kDevMoeL2PrefetchNsPerPiece);
#endif
}

void preload_ds41_dev_moe_kernels() {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, ds41_dev_moe_plan_kernel);
    (void) cudaFuncGetAttributes(&attr, ds41_folded_lookahead_prep_kernel);
    (void) cudaFuncGetAttributes(&attr, ds41_pred_filter_kernel);
    (void) cudaFuncGetAttributes(&attr, ds41_wsum_dev_all_hits_kernel);
    (void) cudaFuncGetAttributes(&attr, ds41_dev_moe_miss_wait_kernel);
    (void) cudaFuncGetAttributes(&attr, ds41_dev_moe_signal_done_kernel);
#if !defined(BASALT_CUDA_CC) || BASALT_CUDA_CC >= 100
    (void) cudaFuncGetAttributes(&attr, ds41_dev_moe_l2_prefetch_kernel);
#endif
    (void) cudaGetLastError();
}

}  // namespace basalt::models::deepseek41
