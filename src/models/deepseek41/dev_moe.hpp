// src/models/deepseek41/dev_moe.hpp - CUDA-graph-capturable device-side STQ MoE planner and conditional all-hit sum.
#pragma once

#include "basalt/kernels/exl3_kernels.hpp"
#include "models/deepseek41/dev_moe_policy.hpp"

#include <cstdint>

namespace basalt::models::deepseek41 {

/// Device-resident hit plan written by `launch_ds41_dev_moe_plan` and read by `exl3_expert_grouped_v8_dev` and
/// `launch_ds41_wsum_dev_all_hits` inside the same CUDA graph.
struct alignas(16) Ds41DevMoePlan {
    unsigned long long grp_ptr[kDevMoeMaxEntries];
    int32_t grp_start[kDevMoeMaxEntries + 1];
    int32_t ent_dst[kDevMoeMaxEntries];
    int32_t ent_tok[kDevMoeMaxEntries];
    int32_t n_groups;
    int32_t n_hits;
    int32_t n_misses;
    int32_t n_dropped;
    int32_t max_group_rows;
    int32_t pad_[3];
};
static_assert(sizeof(Ds41DevMoePlan) % 16 == 0, "Ds41DevMoePlan keeps 16-byte alignment");

/// Plain launch (waits for preceding router and `row_ev_[1]`): builds the resident hit plan from `ids[0..n_entries)`
/// and `ptab[0..n_expert)`, copies `ids` into mapped host `d_ids_host` (when non-null), issues a system fence,
/// publishes `(gen << 32) | (n_misses << 16) | n_groups` into mapped host `*d_status` (when `d_status && d_gen`), and
/// sets optional CUDA graph conditional handles `wide_cond_gu` / `wide_cond_dn` to `max_group_rows > 4 ? 1 : 0`.
void launch_ds41_dev_moe_plan(const int32_t* ids, int n_entries, int k, const uint64_t* ptab, int n_expert,
                              Ds41DevMoePlan* plan, int32_t* d_ids_host, const uint32_t* d_gen,
                              uint64_t* d_status, void* stream, uint64_t wide_cond_gu = 0,
                              uint64_t wide_cond_dn = 0);

/// Plain launch on `br_[1]` for 2-layer folded lookahead (`il -> il + 2`): combines layer `il`'s FFN input `x` with
/// optional shared-expert output `sh_out` (`v = x + shared_scale * sh_out`), applies RMSNorm (`eps`), and folds
/// target layer's `norm_w` (`ffn_norm[il + 2].weight`, or unit gain when null) into `out` in a single multi-CTA pass.
void launch_ds41_folded_lookahead_prep(const float* x, const float* sh_out, const float* norm_w, int n_tokens,
                                       int n_embd, float eps, float shared_scale, float* out, void* stream);

/// Plain launch (waits for preceding lookahead router on `row_st_`): filters `pred_ids[0..n_entries)` against the
/// current device residency table `ptab[0..n_expert)`, ranks unique off-card predicted misses (`ptab[eid] == 0`) by
/// descending occurrence count, descending quantized `pred_rw` weight sum (when non-null), then ascending first
/// occurrence, writes up to `max_out` expert IDs into mapped host `d_pred_ids_host`, issues a system fence, and
/// publishes `(gen << 32) | (n_written << 16) | n_unique_misses` into mapped host `*d_pred_status`.
void launch_ds41_pred_filter(const int32_t* pred_ids, int n_entries, const uint64_t* ptab, int n_expert,
                             int32_t* d_pred_ids_host, int max_out, const uint32_t* d_gen,
                             uint64_t* d_pred_status, void* stream, const float* pred_rw = nullptr);

/// PDL-dependent conditional weighted sum + shared-expert add: when `plan->n_misses == 0`, computes
/// `out[t][i] = sum_{k=0}^{n_rows-1} w[t * n_rows + k] * (ids[t * n_rows + k] < 0 ? 0 : ex_rows[(t * n_rows + k) * n + i])
/// + (add ? add[t][i] : 0)` in the exact summation order of `weighted_sum_window`. No-op when `plan->n_misses != 0`.
void launch_ds41_wsum_dev_all_hits(const float* ex_rows, const float* w, const int32_t* ids,
                                   const Ds41DevMoePlan* plan, const float* add, int n_tokens, int n_rows, int n,
                                   float* out, void* stream);

/// Default device wait watchdog bound for `launch_ds41_dev_moe_miss_wait` (15 seconds, strictly below the 20 s host
/// poll timeout so any stall triggers `wait_abort_code()` cleanly before host abort teardown).
inline constexpr unsigned long long kDevMoeMissWaitBoundNs = 15000000000ull;

/// Plain launch inside a whole-stage CUDA graph after `exl3_expert_grouped_v8_dev` + `launch_ds41_wsum_dev_all_hits`:
/// - All-hit fast path (`plan->n_misses == 0`): returns immediately with zero atomics and zero host round-trip.
/// - Miss path (`plan->n_misses > 0`): flushes device writes, signals `*d_miss_ready = *d_gen` (mapped host word so
///   the host may safely launch miss kernels on its side stream without racing `ex_scr_`/`ex_rows_`/`sh_out_`), and
///   spins until `*d_miss_done == *d_gen`, `*d_miss_abort == *d_gen`, or `wait_abort` fires (`bound_ns` timeout).
void launch_ds41_dev_moe_miss_wait(const Ds41DevMoePlan* plan, const uint32_t* d_gen, uint32_t layer_local,
                                   uint32_t* d_miss_ready, const uint32_t* d_miss_done,
                                   const uint32_t* d_miss_abort, unsigned long long* d_wait_abort, void* stream,
                                   unsigned long long bound_ns = kDevMoeMissWaitBoundNs);

/// Plain launch on the miss side stream right after `weighted_sum_window`: flushes writes to `ffn_sum_` and stores
/// `gen` into `*d_miss_done` with system release semantics to wake `launch_ds41_dev_moe_miss_wait` GPU-to-GPU.
void launch_ds41_dev_moe_signal_done(uint32_t* d_miss_done, uint32_t gen, void* stream);

/// True when the active device and build target support router-picked paced `cp.async.bulk.prefetch.L2` (sm_100+ /
/// sm_120+). Always false on sm_86 / sm_90 (compile-time no-op).
bool ds41_dev_moe_l2_prefetch_supported() noexcept;

/// GPU router-picked paced `cp.async.bulk.prefetch.L2` for resident STQ PAIR1 experts in `plan` (read-only L2 hint,
/// writes nothing). Launches on `stream` (typically an idle side stream overlapping `shared_impl`) only on sm_100+.
void launch_ds41_dev_moe_l2_prefetch(const Ds41DevMoePlan* plan, const int32_t* ids,
                                     const kernels::Exl3ExpertDesc* descs, int n_expert, void* stream);

/// Eagerly load all device-MoE doorbell kernels onto the current device so CUDA lazy module loading cannot stall
/// waiting for the GPU to idle while `launch_ds41_dev_moe_miss_wait` is spinning inside a whole-stage CUDA graph.
void preload_ds41_dev_moe_kernels();

}  // namespace basalt::models::deepseek41
