// src/models/deepseek41/vhead_policy.hpp - Q6_K/Q8_0 two-stage verify-head dispatch guards and lazy exact-recompute
// state. Free of CUDA so a CPU unit test drives the exact predicates and fallback transitions directly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::deepseek41 {

/// True for output.weight GGML types backed by a 2-bit proxy two-stage verify head (Q6_K=14, Q8_0=8).
inline bool vhead_type_supported(int head_type) { return head_type == 14 || head_type == 8; }

/// True when `head_type` may use the two-stage verify head under the Q8_0 enable flag (`BASALT_NO_Q80_VHEAD`).
inline bool vhead_type_enabled(int head_type, bool allow_q80) {
    return head_type == 14 || (head_type == 8 && allow_q80);
}

/// Exact device bytes of the 2-bit proxy table (`q6k_vproxy_bytes` / `q80_vproxy_bytes`) for supported shapes
/// (`n_in` in {2560, 5120}, `n_out > 0` divisible by 16), or 0 for unsupported shapes.
inline size_t vhead_proxy_bytes_estimate(int n_in, int64_t n_out) {
    if ((n_in != 2560 && n_in != 5120) || n_out <= 0 || (n_out % 16) != 0) return 0;
    const size_t tiles = (size_t) (n_out / 16);
    const size_t quads = (size_t) (n_in / 128);
    return tiles * quads * (32 + 8) * 16;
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
    bool greedy = false;
    bool narrow_top_k = false;
};

/// True when a session's head pass may run through the two-stage verify head (2-bit proxy screening + exact Q6_K or
/// Q8_0 rescoring of top candidates) rather than full-vocab exact native_mmvq.
inline bool vhead_eligible(const VheadEligibility& e) {
    if (e.want_logits || !e.has_proxy || !e.has_ws || !e.has_q8 || !e.shape_supported) return false;
    if (!e.draw_kernel) return true;
    if (e.bias_on || e.has_penalties) return false;
    return e.greedy || e.narrow_top_k;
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
