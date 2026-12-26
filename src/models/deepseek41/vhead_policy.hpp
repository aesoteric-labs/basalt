// src/models/deepseek41/vhead_policy.hpp - Q6_K/Q8_0 two-stage verify-head dispatch guards and lazy exact-recompute
// state. Free of CUDA so a CPU unit test drives the exact predicates and fallback transitions directly.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::deepseek41 {

/// True for output.weight GGML types backed by a two-stage verify head (Q6_K=14 external proxy, Q8_0=8 in-place q80p).
inline bool vhead_type_supported(int head_type) { return head_type == 14 || head_type == 8; }
/// True when the verify head packs output.weight in place with zero external proxy VRAM (Q8_0 bit-planed q80p).
inline bool vhead_type_in_place(int head_type) { return head_type == 8; }

/// Exact top-k list length `keep` passed to in-place `q80p_vhead` (1 for greedy/argmax, top_k clamped to [1, max_keep]).
inline int vhead_keep_len(bool draw_kernel, bool greedy, int top_k, int n_vocab, int max_keep = 64) {
    if (!draw_kernel || greedy) return 1;
    const int k = (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab;
    return std::clamp(k, 1, std::max(1, max_keep));
}

struct VheadEligibility {
    bool want_logits = false;
    bool has_proxy = false;
    bool has_ws = false;
    bool has_q8 = false;
    bool shape_supported = false;
    bool draw_kernel = false;
    bool bias_on = false;
    bool has_penalties = false;
    bool has_allow_mask = false;
    bool has_extra_filters = false;
    bool greedy = false;
    bool narrow_top_k = false;
    bool cert_top_p = false;
    bool supports_cert_top_p = true;
};

/// True when a session's head pass may run through the two-stage verify head (external 2-bit Q6_K proxy or in-place
/// bit-planed Q8_0 q80p) rather than full-vocab exact head projection.
inline bool vhead_eligible(const VheadEligibility& e) {
    if (e.want_logits || !e.has_proxy || !e.has_ws || !e.has_q8 || !e.shape_supported) return false;
    if (!e.draw_kernel) return true;
    if (e.bias_on || e.has_penalties || e.has_allow_mask) return false;
    if (e.greedy || e.narrow_top_k) return true;
    return e.supports_cert_top_p && e.cert_top_p && !e.has_extra_filters;
}

struct VheadBatchSlot {
    int head_rows = 0;
    bool eligible = false;
};

/// True when a batched head launch over `R` total rows may use the two-stage verify head: requires shared proxy,
/// workspace, batch Q8 buffer, supported batch geometry, and every slot with `head_rows > 0` individually eligible.
inline bool vhead_batch_eligible(bool has_proxy, bool has_ws, bool has_q8, bool shape_supported,
                                 const VheadBatchSlot* slots, int n_slots) {
    if (!has_proxy || !has_ws || !has_q8 || !shape_supported) return false;
    for (int i = 0; i < n_slots; ++i)
        if (slots[i].head_rows > 0 && !slots[i].eligible) return false;
    return true;
}

/// True when `Session::batch_take` can skip the D2D copy from shared `blogits_` into per-session `logits_` and let
/// `batch_draw` read directly from `blogits_ + row0_h * V`: requires the two-stage verify head to have saved `head_q8_`
/// for lazy exact recompute (`resample_row` / `row_logprobs` / `copy_logits`) and no caller `r.logits` copy.
inline bool vhead_can_skip_batch_take_copy(bool batch_head_approx, bool has_head_q8, bool has_lead_q8,
                                           bool want_logits) {
    return batch_head_approx && has_head_q8 && has_lead_q8 && !want_logits;
}

/// Tracks whether a session's current logits buffer holds approximate non-candidate entries from the two-stage verify
/// head and lazily promotes it to full-vocab exact `native_mmvq` logits once before `resample_row`, `row_logprobs`, or
/// `copy_logits`.
struct VheadLazyState {
    bool approx = false;
    int rows = 0;

    void record(bool used_vhead, int n_rows) {
        approx = used_vhead;
        rows = n_rows;
    }

    template <class RecomputeFn>
    bool ensure_exact(RecomputeFn&& recompute, std::string& err) {
        if (!approx) return true;
        if (rows <= 0) {
            err = "deepseek41: cannot recompute exact head logits";
            return false;
        }
        if (!recompute(rows, err)) return false;
        approx = false;
        return true;
    }
};

struct VheadPreallocBudget {
    bool has_vhead_head = false;     ///< output.weight is supported Q6_K/Q8_0 and shape_supported
    bool explicit_tier_cap = false;  ///< caller capped VRAM tier (--expert-cache or --diag-tier-vram)
    uint64_t free_bytes = 0;         ///< free device memory on head card right after make_session_impl()
    uint64_t free_floor = 0;         ///< --vram-reserve-mib in bytes
    uint64_t homes_reserve = 0;      ///< tier_reserve(head_card).homes (prompt + KV + modules + vision)
    uint64_t need_bytes = 0;         ///< proxy + main ws + optional DSpark ws + sessions * q8 scratch
};

/// True when pre-allocating the 2-bit verify-head proxy on the head card during DsModel::plan() (before
/// kv_pool_.set_budget() and ExpertTier::open()) costs <= 2% of head-card expert VRAM headroom
/// (`avail_expert_bytes >= 50 * need_bytes`) while staying strictly above `free_floor + homes_reserve + need_bytes`.
/// Returns false when `explicit_tier_cap` is set (defers to the post-tier `vhead_proxy_fits()` check).
inline bool vhead_prealloc_fits(const VheadPreallocBudget& b) {
    if (!b.has_vhead_head || b.explicit_tier_cap || b.need_bytes == 0) return false;
    if (b.free_bytes <= b.free_floor) return false;
    const uint64_t above_floor = b.free_bytes - b.free_floor;
    if (above_floor <= b.homes_reserve) return false;
    const uint64_t avail_expert_bytes = above_floor - b.homes_reserve;
    if (avail_expert_bytes <= b.need_bytes) return false;
    return (avail_expert_bytes / 50u) >= b.need_bytes;
}

struct VheadProxyBudget {
    bool has_vhead_head = false;     ///< output.weight is supported Q6_K/Q8_0 and shape_supported
    bool explicit_tier_cap = false;  ///< caller capped VRAM tier (--expert-cache or --diag-tier-vram)
    bool all_experts_on_gpu = false; ///< every expert of this card's layers is already GPU-resident
    uint64_t free_bytes = 0;         ///< free device memory on this card AFTER ExpertTier::attach()
    uint64_t free_floor = 0;         ///< tier->free_floor() (--vram-reserve-mib)
    uint64_t headroom_bytes = 0;     ///< safety margin kept free above free_floor for modules, graphs, and KV
    uint64_t proxy_bytes = 0;        ///< vproxy_bytes(...) + optional workspace / per-session scratch
};

/// True when allocating the 2-bit verify-head proxy on a card AFTER ExpertTier::attach() displaces zero
/// expert slots and preserves `free_floor + headroom_bytes` of free VRAM.
inline bool vhead_proxy_fits(const VheadProxyBudget& b) {
    if (!b.has_vhead_head || b.proxy_bytes == 0) return false;
    if (!b.all_experts_on_gpu && !b.explicit_tier_cap) return false;
    if (b.free_bytes < b.free_floor) return false;
    const uint64_t above_floor = b.free_bytes - b.free_floor;
    if (above_floor < b.headroom_bytes) return false;
    return (above_floor - b.headroom_bytes) >= b.proxy_bytes;
}

}  // namespace basalt::models::deepseek41
