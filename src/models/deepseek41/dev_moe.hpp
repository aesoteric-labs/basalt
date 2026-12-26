// src/models/deepseek41/dev_moe.hpp - CUDA-graph-capturable device-side STQ MoE planner and conditional all-hit sum.
#pragma once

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

/// Plain launch (waits for preceding lookahead router on `row_st_`): filters `pred_ids[0..n_entries)` against the
/// current device residency table `ptab[0..n_expert)`, ranks unique off-card predicted misses (`ptab[eid] == 0`) by
/// descending occurrence count (tie-breaking by first occurrence), writes up to `max_out` expert IDs into mapped host
/// `d_pred_ids_host`, issues a system fence, and publishes `(gen << 32) | (n_written << 16) | n_unique_misses` into
/// mapped host `*d_pred_status`.
void launch_ds41_pred_filter(const int32_t* pred_ids, int n_entries, const uint64_t* ptab, int n_expert,
                             int32_t* d_pred_ids_host, int max_out, const uint32_t* d_gen,
                             uint64_t* d_pred_status, void* stream);

/// PDL-dependent conditional weighted sum + shared-expert add: when `plan->n_misses == 0`, computes
/// `out[t][i] = sum_{k=0}^{n_rows-1} w[t * n_rows + k] * (ids[t * n_rows + k] < 0 ? 0 : ex_rows[(t * n_rows + k) * n + i])
/// + (add ? add[t][i] : 0)` in the exact summation order of `weighted_sum_window`. No-op when `plan->n_misses != 0`.
void launch_ds41_wsum_dev_all_hits(const float* ex_rows, const float* w, const int32_t* ids,
                                   const Ds41DevMoePlan* plan, const float* add, int n_tokens, int n_rows, int n,
                                   float* out, void* stream);

}  // namespace basalt::models::deepseek41
