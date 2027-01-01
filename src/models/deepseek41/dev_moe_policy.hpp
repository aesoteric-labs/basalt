// src/models/deepseek41/dev_moe_policy.hpp - pure CPU policy, status encoding, and reference planner for
// DeepSeek-V4.1 device-side routed STQ MoE inside CUDA graphs. Free of CUDA so CPU unit tests cover every edge case.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::models::deepseek41 {

inline constexpr int kDevMoeMaxEntries = 512;   ///< max R * K routed entries per window (64 * 8)
inline constexpr int kDevMoeMaxExperts = 512;   ///< max experts per layer (DeepSeek-V4.1 = 384)
inline constexpr int kDevMoeSortBins = 32;      ///< 32-bin descending-count sort bins (1 warp)
inline constexpr int kDevMoeMaxGridGroups = 128;

/// Descending row-count bin for 32-bin stable counting sort: heavy straggler experts (`cnt >= 32`) land in bin 0
/// and counts 31..1 map to bins 1..31 so wide experts always launch first in the wave.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int dev_moe_count_sort_bin(int cnt) noexcept {
    return cnt >= kDevMoeSortBins ? 0 : (kDevMoeSortBins - cnt);
}
inline constexpr int kDevStatusStride = 8;      ///< uint64_t stride per card-local layer (64 B cache line)
inline constexpr int kDevDoorbellStride = 16;   ///< uint32_t stride per card-local layer (64 B cache line)
inline constexpr int kDevPredMaxMisses = 64;    ///< max unique predicted off-card expert IDs published per layer
inline constexpr int kDevStageMaxSpans = 8;     ///< max whole-stage CUDA graph spans cached per card bucket
inline constexpr int kDevMoeStagePumpMaxPieces = 32; ///< max 1 MiB background promotion pieces pumped at stage/window end
inline constexpr int kDevLookaheadFarDepth = 2; ///< 2-layer folded lookahead jump (`il -> il + 2`)
inline constexpr float kDevLookaheadSharedScale = 1.0f; ///< shared-expert residual fold scale for lookahead input
inline constexpr double kDevLookaheadDefaultBusMsPerMib = 0.025; ///< fallback PCIe ms/MiB before first measured fetch
inline constexpr double kDevLookaheadOverlapRatio = 0.75; ///< fire `il -> il + 2` when miss transfer exceeds ratio * 1-layer window

/// Paced L2 bulk prefetch policy for router-picked STQ PAIR1 experts on sm_100 / sm_120 (Blackwell):
/// streams the gate/up prefix of up to `kDevMoeL2PrefetchMaxGroups` resident experts in 32 KiB pieces paced so
/// prefetch overlaps `shared_impl` without starving shared-expert HBM or interconnect traffic.
inline constexpr uint32_t kDevMoeL2PrefetchChunkBytes = 32768u;
inline constexpr uint32_t kDevMoeL2PrefetchMaxBytesPerExpert = 2u * 1024u * 1024u;
inline constexpr int kDevMoeL2PrefetchMaxGroups = 8;
inline constexpr int kDevMoeL2PrefetchCtas = 4;
inline constexpr uint64_t kDevMoeL2PrefetchNsPerPiece = 40ull;

/// Returns the 16-byte-aligned byte prefix to prefetch for an expert whose gate+up spans `down_off` bytes.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr uint32_t dev_moe_l2_prefetch_bytes(uint32_t down_off, uint32_t cap_bytes) noexcept {
    const uint32_t raw = down_off < cap_bytes ? down_off : cap_bytes;
    return raw & ~15u;
}

/// Piece budget (1 MiB/piece) for stage-end background promotion pumping: caps copy-stream H2D bursts so
/// background promotions fit inside the draft gap without contending with the next window's miss fetches.
inline constexpr int dev_moe_stage_pump_pieces(int n_layers, int n_tokens) noexcept {
    if (n_layers <= 0 || n_tokens <= 0) return 0;
    const int raw = n_layers * (2 + n_tokens);
    return raw < kDevMoeStagePumpMaxPieces ? raw : kDevMoeStagePumpMaxPieces;
}

/// Contiguous layer range `[lo, hi)` captured into a single whole-stage CUDA graph with per-layer miss doorbells.
struct DevMoeStageSpan {
    int lo = 0;
    int hi = 0;
};

/// Partitions card layer range `[il_lo, il_hi)` into maximal contiguous whole-stage CUDA graph spans.
/// Every layer inside a span is attention-capturable and device-MoE-eligible; Engram layers may only start a span
/// (so host PLE reads and per-segment Engram apply run on `stream_` immediately before launching the span graph).
/// Returns the number of spans written to `out[0..max_spans)` (0 when `!stage_ready` or no eligible layers exist).
template <class CapFn, class DevMoeFn, class EngramFn>
inline int plan_dev_moe_stage_spans(int il_lo, int il_hi, bool stage_ready, CapFn&& capturable, DevMoeFn&& dev_moe,
                                    EngramFn&& has_engram, DevMoeStageSpan* out, int max_spans) noexcept {
    if (!stage_ready || !out || max_spans <= 0 || il_lo >= il_hi) return 0;
    int n = 0;
    int il = il_lo;
    while (il < il_hi && n < max_spans) {
        if (!capturable(il) || !dev_moe(il)) {
            ++il;
            continue;
        }
        const int lo = il;
        ++il;
        while (il < il_hi && !has_engram(il) && capturable(il) && dev_moe(il)) ++il;
        out[n++] = {lo, il};
    }
    return n;
}

inline constexpr uint32_t dev_moe_next_gen(uint32_t cur) noexcept {
    const uint32_t next = cur + 1u;
    return next == 0u ? 1u : next;
}

inline constexpr uint64_t dev_moe_pack_status(uint32_t gen, uint32_t n_misses, uint32_t n_groups) noexcept {
    return (static_cast<uint64_t>(gen) << 32) |
           (static_cast<uint64_t>(n_misses & 0xffffu) << 16) |
           static_cast<uint64_t>(n_groups & 0xffffu);
}

inline constexpr uint32_t dev_moe_status_gen(uint64_t word) noexcept {
    return static_cast<uint32_t>(word >> 32);
}

inline constexpr uint32_t dev_moe_status_misses(uint64_t word) noexcept {
    return static_cast<uint32_t>((word >> 16) & 0xffffu);
}

inline constexpr uint32_t dev_moe_status_groups(uint64_t word) noexcept {
    return static_cast<uint32_t>(word & 0xffffu);
}

/// Grid Y width for `exl3_expert_grouped_v8_dev`: keeps 1:1 group mapping for small/medium windows and caps
/// grid launch width at `kDevMoeMaxGridGroups` on wide batches (blocks stride cleanly when n_groups exceeds grid Y).
inline constexpr int dev_moe_grid_groups(int n_entries, int n_expert) noexcept {
    if (n_entries <= 0 || n_expert <= 0) return 0;
    const int cap = n_entries < n_expert ? n_entries : n_expert;
    return cap < kDevMoeMaxGridGroups ? cap : kDevMoeMaxGridGroups;
}

/// True when a DeepSeek-V4.1 layer and window width can run device-planned STQ PAIR1 MoE inside the CUDA graph.
inline constexpr bool dev_moe_layer_eligible(bool all_pair1, int n_embd, int n_ff_exp, int n_expert, int n_used,
                                             int n_rows, int batch_rows, bool dev_ready, bool ptab_ready) noexcept {
    if (!all_pair1 || !dev_ready || !ptab_ready) return false;
    if (n_embd <= 0 || n_ff_exp <= 0 || (n_embd % 128) != 0 || (n_ff_exp % 128) != 0) return false;
    if (n_expert <= 0 || n_expert > kDevMoeMaxExperts) return false;
    if (n_used <= 0 || n_used > 8) return false;
    if (n_rows <= 0 || n_rows > batch_rows) return false;
    return n_rows * n_used <= kDevMoeMaxEntries;
}

/// CPU reference output of `ds41_dev_moe_plan`: 32-bin descending row-count group ordering (stable first-occurrence
/// within each bin) and ascending entry order per expert.
struct DevMoeRefPlan {
    uint64_t grp_ptr[kDevMoeMaxEntries] = {};
    int32_t grp_start[kDevMoeMaxEntries + 1] = {};
    int32_t ent_dst[kDevMoeMaxEntries] = {};
    int32_t ent_tok[kDevMoeMaxEntries] = {};
    int32_t n_groups = 0;
    int32_t n_hits = 0;
    int32_t n_misses = 0;
    int32_t n_dropped = 0;
    int32_t max_group_rows = 0;
};

/// Pure CPU reference implementation of `ds41_dev_moe_plan_stage`: groups resident hit entries (`ptab[eid] != 0`)
/// ordered by 32-bin descending row count (stable ascending first-occurrence within each bin) with ascending entry
/// indices, counts misses (`eid >= 0 && ptab[eid] == 0` or out-of-range invalid IDs) and dropped entries (`eid == -1`).
inline void dev_moe_build_ref_plan(const int32_t* ids, int n_entries, int k, const uint64_t* ptab, int n_expert,
                                   DevMoeRefPlan& out) noexcept {
    out = DevMoeRefPlan{};
    if (!ids || !ptab || n_entries <= 0 || n_entries > kDevMoeMaxEntries || k <= 0 ||
        n_expert <= 0 || n_expert > kDevMoeMaxExperts) {
        out.grp_start[0] = 0;
        return;
    }
    int32_t exp_to_fo[kDevMoeMaxExperts];
    int32_t fo_exp[kDevMoeMaxEntries];
    int32_t fo_cnt[kDevMoeMaxEntries];
    for (int e = 0; e < n_expert; ++e) exp_to_fo[e] = -1;
    int ng = 0;
    for (int j = 0; j < n_entries; ++j) {
        const int32_t eid = ids[j];
        if (eid == -1) {
            ++out.n_dropped;
            continue;
        }
        if (eid < 0 || eid >= n_expert || ptab[eid] == 0ull) {
            ++out.n_misses;
            continue;
        }
        ++out.n_hits;
        int g = exp_to_fo[eid];
        if (g < 0) {
            g = ng++;
            exp_to_fo[eid] = g;
            fo_exp[g] = eid;
            fo_cnt[g] = 0;
        }
        ++fo_cnt[g];
    }
    // Stable 32-bin counting sort descending by row count (tie-broken by first-occurrence order).
    int32_t bin_cnt[kDevMoeSortBins] = {};
    int32_t bin_off[kDevMoeSortBins] = {};
    for (int g = 0; g < ng; ++g) ++bin_cnt[dev_moe_count_sort_bin(fo_cnt[g])];
    int acc = 0;
    for (int b = 0; b < kDevMoeSortBins; ++b) {
        bin_off[b] = acc;
        acc += bin_cnt[b];
    }
    int32_t grp_exp[kDevMoeMaxEntries];
    int32_t grp_cnt[kDevMoeMaxEntries];
    int32_t exp_to_grp[kDevMoeMaxExperts];
    for (int e = 0; e < n_expert; ++e) exp_to_grp[e] = -1;
    for (int g0 = 0; g0 < ng; ++g0) {
        const int b = dev_moe_count_sort_bin(fo_cnt[g0]);
        const int g = bin_off[b]++;
        grp_exp[g] = fo_exp[g0];
        grp_cnt[g] = fo_cnt[g0];
        exp_to_grp[fo_exp[g0]] = g;
    }
    int off = 0;
    int32_t fill[kDevMoeMaxEntries];
    for (int g = 0; g < ng; ++g) {
        out.grp_ptr[g] = ptab[grp_exp[g]];
        out.grp_start[g] = off;
        fill[g] = off;
        if (grp_cnt[g] > out.max_group_rows) out.max_group_rows = grp_cnt[g];
        off += grp_cnt[g];
    }
    out.grp_start[ng] = off;
    out.n_groups = ng;
    for (int j = 0; j < n_entries; ++j) {
        const int32_t eid = ids[j];
        if (eid < 0 || eid >= n_expert || ptab[eid] == 0ull) continue;
        const int g = exp_to_grp[eid];
        const int at = fill[g]++;
        out.ent_dst[at] = j;
        out.ent_tok[at] = j / k;
    }
}

/// True when a DeepSeek-V4.1 layer and window width can run pre-attention lookahead expert prefetch inside the graph.
inline constexpr bool dev_moe_pred_eligible(int n_embd, int n_expert, int n_used, int n_rows, int batch_rows,
                                            bool pred_ready, bool ptab_ready, bool has_ram_experts,
                                            bool has_peers, bool frozen) noexcept {
    if (!pred_ready || !ptab_ready || !has_ram_experts || has_peers || frozen) return false;
    if (n_embd <= 0 || n_expert <= 0 || n_expert > kDevMoeMaxExperts) return false;
    if (n_used <= 0 || n_used > 8) return false;
    if (n_rows <= 0 || n_rows > batch_rows) return false;
    return n_rows * n_used <= kDevMoeMaxEntries;
}

/// Deterministic fixed-point quantization of a non-negative router weight (`[0, 16]` -> `[0, 16 << 16]`) so
/// integer atomic accumulation across threads matches the CPU reference bit-for-bit without overflow up to 512 entries.
inline uint32_t dev_moe_pred_weight_q(float w) noexcept {
    if (!std::isfinite(w) || w <= 0.0f) return 0u;
    if (w >= 16.0f) return 16u << 16;
    return static_cast<uint32_t>(w * 65536.0f + 0.5f);
}

/// Pure CPU reference for `ds41_pred_filter_stage`: extracts unique off-card predicted experts (`ptab[eid] == 0`),
/// ranks them by descending occurrence count, descending quantized router-weight sum (when `pred_rw` is non-null),
/// then ascending first occurrence, writes up to `max_out` IDs into `out_ids`, and returns `(out_written, total)`.
inline void dev_moe_filter_pred_misses(const int32_t* pred_ids, int n_entries, const uint64_t* ptab, int n_expert,
                                       int32_t* out_ids, int max_out, int& out_written, int& out_total,
                                       const float* pred_rw = nullptr) noexcept {
    out_written = 0;
    out_total = 0;
    if (!pred_ids || !ptab || n_entries <= 0 || n_entries > kDevMoeMaxEntries || n_expert <= 0 ||
        n_expert > kDevMoeMaxExperts || max_out < 0)
        return;
    int32_t cnt[kDevMoeMaxExperts] = {};
    uint32_t wsum[kDevMoeMaxExperts] = {};
    int32_t first[kDevMoeMaxExperts];
    for (int e = 0; e < n_expert; ++e) first[e] = 0x7fffffff;
    for (int j = 0; j < n_entries; ++j) {
        const int32_t eid = pred_ids[j];
        if (eid >= 0 && eid < n_expert && ptab[eid] == 0ull) {
            ++cnt[eid];
            if (pred_rw != nullptr) wsum[eid] += dev_moe_pred_weight_q(pred_rw[j]);
            if (j < first[eid]) first[eid] = j;
        }
    }
    int32_t list_id[kDevMoeMaxExperts];
    int32_t list_cnt[kDevMoeMaxExperts];
    uint32_t list_wsum[kDevMoeMaxExperts];
    int32_t list_first[kDevMoeMaxExperts];
    int total = 0;
    for (int e = 0; e < n_expert; ++e) {
        if (cnt[e] > 0) {
            list_id[total] = e;
            list_cnt[total] = cnt[e];
            list_wsum[total] = wsum[e];
            list_first[total] = first[e];
            ++total;
        }
    }
    const int n_out = total < max_out ? total : max_out;
    for (int o = 0; o < n_out; ++o) {
        int best = o;
        for (int j = o + 1; j < total; ++j) {
            if (list_cnt[j] > list_cnt[best] ||
                (list_cnt[j] == list_cnt[best] &&
                 (list_wsum[j] > list_wsum[best] ||
                  (list_wsum[j] == list_wsum[best] && list_first[j] < list_first[best]))))
                best = j;
        }
        if (best != o) {
            std::swap(list_id[best], list_id[o]);
            std::swap(list_cnt[best], list_cnt[o]);
            std::swap(list_wsum[best], list_wsum[o]);
            std::swap(list_first[best], list_first[o]);
        }
        if (out_ids != nullptr) out_ids[o] = list_id[o];
    }
    out_written = n_out;
    out_total = total;
}

/// True when layer `il` can capture/run 2-layer folded lookahead targeting `il + kDevLookaheadFarDepth` (`il + 2`).
inline constexpr bool dev_moe_lookahead2_eligible(int il, int il_lo, int nl_card, int n_embd, int n_expert, int n_used,
                                                  int n_rows, int batch_rows, bool la2_ready, bool ptab_ready,
                                                  bool has_ram_experts, bool has_peers, bool frozen,
                                                  bool target_all_on_main) noexcept {
    if (il < il_lo || il + kDevLookaheadFarDepth >= il_lo + nl_card || target_all_on_main) return false;
    return dev_moe_pred_eligible(n_embd, n_expert, n_used, n_rows, batch_rows, la2_ready, ptab_ready, has_ram_experts,
                                 has_peers, frozen);
}

/// True when the 1-layer attention/shared-FFN overlap window is too short to hide PCIe miss transfer latency,
/// so 2-layer folded lookahead (`il -> il + 2`) should prefetch into the standby scratch bank.
inline bool dev_moe_use_lookahead2(double bus_ms_per_mib, uint64_t max_blob_bytes, double overlap_window_ms,
                                   int expected_misses = 1) noexcept {
    if (max_blob_bytes == 0ull || expected_misses <= 0) return false;
    if (overlap_window_ms <= 0.0) return true;
    const double rate = bus_ms_per_mib > 0.0 ? bus_ms_per_mib : kDevLookaheadDefaultBusMsPerMib;
    const double blob_mib = static_cast<double>(max_blob_bytes) / (1024.0 * 1024.0);
    const double pcie_ms = rate * blob_mib * static_cast<double>(expected_misses);
    return pcie_ms > overlap_window_ms * kDevLookaheadOverlapRatio;
}

/// Pure CPU reference for `ds41_folded_lookahead_prep_stage`: forms `v = x + shared_scale * sh_out`, applies
/// RMSNorm (`eps`) and multiplies by optional `norm_w` (`ffn_norm[il + 2]`) so downstream router runs in one pass.
inline void dev_moe_folded_lookahead_prep_ref(const float* x, const float* sh_out, const float* norm_w, int n_tokens,
                                              int n_embd, float eps, float shared_scale, float* out) noexcept {
    if (!x || !out || n_tokens <= 0 || n_embd <= 0) return;
    const bool use_sh = sh_out != nullptr && shared_scale != 0.0f;
    for (int t = 0; t < n_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(n_embd);
        const float* st = use_sh ? (sh_out + static_cast<size_t>(t) * static_cast<size_t>(n_embd)) : nullptr;
        float* ot = out + static_cast<size_t>(t) * static_cast<size_t>(n_embd);
        double ss = 0.0;
        for (int i = 0; i < n_embd; ++i) {
            const float v = st ? (xt[i] + shared_scale * st[i]) : xt[i];
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
        for (int i = 0; i < n_embd; ++i) {
            const float v = st ? (xt[i] + shared_scale * st[i]) : xt[i];
            ot[i] = v * inv * (norm_w ? norm_w[i] : 1.0f);
        }
    }
}

/// Byte split of an expert blob for progressive `[gate+up+tail]` / `[down]` PCIe miss overlap.
using DevMoeProgressiveSplit = kernels::cpu::ProgressiveBlobSplit;

/// Shared progressive split planner delegating to `kernels::cpu::plan_progressive_blob_split`.
inline constexpr DevMoeProgressiveSplit dev_moe_plan_progressive_split(uint64_t total_bytes, uint64_t down_off,
                                                                       uint64_t tail_bytes) noexcept {
    return kernels::cpu::plan_progressive_blob_split(total_bytes, down_off, tail_bytes);
}

}  // namespace basalt::models::deepseek41
