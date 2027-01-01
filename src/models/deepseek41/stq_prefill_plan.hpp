// src/models/deepseek41/stq_prefill_plan.hpp - STQ/EXL3 prefill staging ring sizing, slot-tag state machine,
// VRAM-first batch ordering, and blind cross-layer prefetch eligibility. Free of CUDA so CPU tests drive it directly.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

constexpr int kStqRingMinSlots = 2;       // baseline ping-pong staging slots (already covered by fixed_bytes)
constexpr int kStqRingMaxSlots = 16;      // upper bound on STQ prefill staging ring slots when VRAM permits
constexpr int kStqAheadMinSlots = 4;      // minimum ring slots required to run cross-layer blind RAM prefetch
constexpr int kStqAheadMinTokens = 256;   // minimum tokens for blind cross-layer RAM prefetch (P(active) > 99.5%)

struct StqStagePlan {
    int dq_batch = 1;
    int ring_slots = kStqRingMinSlots;
};

/// Sizes `(dq_batch, ring_slots)` cleanly inside `avail_extra_bytes` (free VRAM above remaining prefill workspaces,
/// margin, free floor, and split peer headroom) without cutting chunk size or taking decode tier slots.
/// Always preserves `ring_slots >= 2 * dq_batch` and an even `ring_slots` in `[kStqRingMinSlots, kStqRingMaxSlots]`
/// so multi-expert dequant batches and fused small-row waves double-buffer cleanly.
/// When `prefer_ring` is true (short chunks where most experts run the fused small-row path), widens `ring_slots`
/// up to `kStqRingMaxSlots` before allocating extra FP16 dequant batch slots.
inline StqStagePlan plan_stq_stage_ring(uint64_t avail_extra_bytes, uint64_t dq_pair_bytes, uint64_t slot_bytes,
                                        int max_dq_batch = 4, bool prefer_ring = false) {
    StqStagePlan out;
    if (slot_bytes == 0 || avail_extra_bytes == 0) return out;
    const int max_b = std::clamp(max_dq_batch, 1, kStqRingMaxSlots / 2);

    auto extra_cost = [&](int dq_batch, int ring_slots, uint64_t& cost) -> bool {
        const uint64_t extra_dq_n = (uint64_t) std::max(0, dq_batch - 1);
        const uint64_t extra_ring_n = (uint64_t) std::max(0, ring_slots - kStqRingMinSlots);
        if (extra_dq_n > 0 && dq_pair_bytes > std::numeric_limits<uint64_t>::max() / extra_dq_n) return false;
        if (extra_ring_n > 0 && slot_bytes > std::numeric_limits<uint64_t>::max() / extra_ring_n) return false;
        const uint64_t dq_b = extra_dq_n * dq_pair_bytes;
        const uint64_t rg_b = extra_ring_n * slot_bytes;
        if (dq_b > std::numeric_limits<uint64_t>::max() - rg_b) return false;
        cost = dq_b + rg_b;
        return true;
    };

    auto max_even_ring = [&](uint64_t budget_bytes, int min_slots) -> int {
        const int base = std::max(kStqRingMinSlots, min_slots);
        const uint64_t max_extra = (uint64_t) (kStqRingMaxSlots - kStqRingMinSlots);
        const uint64_t extra_slots = std::min<uint64_t>(budget_bytes / slot_bytes, max_extra);
        const int capped = kStqRingMinSlots + (int) extra_slots;
        const int even = capped & ~1;
        return std::max(base, even);
    };

    const int cands[4] = {max_b, 4, 2, 1};
    if (prefer_ring) {
        out.ring_slots = max_even_ring(avail_extra_bytes, kStqRingMinSlots);
        uint64_t ring_cost = 0;
        if (!extra_cost(1, out.ring_slots, ring_cost) || ring_cost > avail_extra_bytes) {
            out.ring_slots = kStqRingMinSlots;
            return out;
        }
        for (int cand : cands) {
            if (cand <= 1 || cand > max_b || 2 * cand > out.ring_slots) continue;
            uint64_t total = 0;
            if (extra_cost(cand, out.ring_slots, total) && total <= avail_extra_bytes) {
                out.dq_batch = cand;
                break;
            }
        }
        return out;
    }

    for (int cand : cands) {
        if (cand < 1 || cand > max_b) continue;
        const int min_ring = std::max(kStqRingMinSlots, 2 * cand);
        uint64_t min_cost = 0;
        if (!extra_cost(cand, min_ring, min_cost) || min_cost > avail_extra_bytes) continue;
        const uint64_t dq_only = (uint64_t) (cand - 1) * dq_pair_bytes;
        const uint64_t ring_budget = avail_extra_bytes - dq_only;
        out.dq_batch = cand;
        out.ring_slots = max_even_ring(ring_budget, min_ring);
        return out;
    }
    return out;
}

/// True when cross-layer blind RAM prefetch should stage experts of global layer `next_il` into the STQ ring.
inline bool stq_ahead_eligible(int next_il, int tier_lo, int run_layers, int next_tokens, int ring_slots,
                               bool next_is_stq, bool has_tier) {
    if (!has_tier || !next_is_stq || ring_slots < kStqAheadMinSlots || run_layers <= 0) return false;
    const int next_tl = next_il - tier_lo;
    if (next_tl < 0 || next_tl >= run_layers) return false;
    return next_tokens >= kStqAheadMinTokens;
}

/// Host-side metadata for one STQ staging ring slot.
struct StqRingSlot {
    int layer = -1;
    int expert = -1;
    bool pinned = false;
    uint64_t stamp = 0;
};

/// Multi-slot STQ staging ring state machine: tracks `(layer, expert)` ownership per slot, prevents stale cross-layer
/// matches, protects in-flight batch/wave slots via `pinned`, and reuses released slots in FIFO order so `copy_`
/// waits on the oldest `free_ev`.
class StqStageRing {
public:
    void init(int n_slots) {
        slots_.assign((size_t) std::max(0, n_slots), StqRingSlot{});
        stamp_ = 0;
    }

    void reset() {
        for (StqRingSlot& s : slots_) s = StqRingSlot{};
        stamp_ = 0;
    }

    int capacity() const { return (int) slots_.size(); }

    const StqRingSlot& slot(int idx) const { return slots_[(size_t) idx]; }

    bool has_any_valid() const {
        for (const StqRingSlot& s : slots_)
            if (s.layer >= 0 || s.pinned) return true;
        return false;
    }

    bool contains(int layer, int expert) const {
        if (layer < 0 || expert < 0) return false;
        for (const StqRingSlot& s : slots_)
            if (s.layer == layer && s.expert == expert) return true;
        return false;
    }

    int find_ready(int layer, int expert) const {
        if (layer < 0 || expert < 0) return -1;
        for (size_t i = 0; i < slots_.size(); ++i)
            if (!slots_[i].pinned && slots_[i].layer == layer && slots_[i].expert == expert) return (int) i;
        return -1;
    }

    int count_layer(int layer) const {
        if (layer < 0) return 0;
        int n = 0;
        for (const StqRingSlot& s : slots_)
            if (s.layer == layer) ++n;
        return n;
    }

    /// Claims an unpinned slot already staged for `(layer, expert)` and pins it until `release()`.
    int claim(int layer, int expert) {
        const int idx = find_ready(layer, expert);
        if (idx < 0) return -1;
        slots_[(size_t) idx].pinned = true;
        return idx;
    }

    /// Acquires and pins a victim slot for an active batch/wave miss `(layer, expert)`.
    /// Priority: empty slots (oldest stamp), then stale-layer slots (oldest stamp), then unpinned same-layer slots
    /// (furthest stamp, preserving soonest-needed prefetched slots). Never evicts a pinned slot.
    int acquire_active(int layer, int expert) {
        if (layer < 0 || expert < 0) return -1;
        const int dup = find_ready(layer, expert);
        if (dup >= 0) {
            slots_[(size_t) dup].pinned = true;
            slots_[(size_t) dup].stamp = ++stamp_;
            return dup;
        }
        int empty_best = -1, stale_best = -1, same_best = -1;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const StqRingSlot& s = slots_[i];
            if (s.pinned) continue;
            if (s.layer < 0) {
                if (empty_best < 0 || s.stamp < slots_[(size_t) empty_best].stamp) empty_best = (int) i;
            } else if (s.layer != layer) {
                if (stale_best < 0 || s.stamp < slots_[(size_t) stale_best].stamp) stale_best = (int) i;
            } else {
                if (same_best < 0 || s.stamp > slots_[(size_t) same_best].stamp) same_best = (int) i;
            }
        }
        const int pick = empty_best >= 0 ? empty_best : (stale_best >= 0 ? stale_best : same_best);
        if (pick < 0) return -1;
        StqRingSlot& dst = slots_[(size_t) pick];
        dst.layer = layer;
        dst.expert = expert;
        dst.pinned = true;
        dst.stamp = ++stamp_;
        return pick;
    }

    /// Acquires an unpinned empty or stale slot for non-blocking prefetch of `(target_layer, target_expert)`.
    /// Never evicts pinned slots or slots belonging to `keep_layer` or `target_layer`.
    int acquire_prefetch(int keep_layer, int target_layer, int target_expert) {
        if (target_layer < 0 || target_expert < 0) return -1;
        if (contains(target_layer, target_expert)) return -1;
        int empty_best = -1, stale_best = -1;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const StqRingSlot& s = slots_[i];
            if (s.pinned) continue;
            if (s.layer < 0) {
                if (empty_best < 0 || s.stamp < slots_[(size_t) empty_best].stamp) empty_best = (int) i;
            } else if (s.layer != keep_layer && s.layer != target_layer) {
                if (stale_best < 0 || s.stamp < slots_[(size_t) stale_best].stamp) stale_best = (int) i;
            }
        }
        const int pick = empty_best >= 0 ? empty_best : stale_best;
        if (pick < 0) return -1;
        StqRingSlot& dst = slots_[(size_t) pick];
        dst.layer = target_layer;
        dst.expert = target_expert;
        dst.pinned = false;
        dst.stamp = ++stamp_;
        return pick;
    }

    /// Releases a pinned slot once the consumer stream has recorded its `free_ev`, marking it empty in FIFO order.
    void release(int idx) {
        if (idx < 0 || idx >= (int) slots_.size()) return;
        StqRingSlot& s = slots_[(size_t) idx];
        s.layer = -1;
        s.expert = -1;
        s.pinned = false;
        s.stamp = ++stamp_;
    }

    /// Clears unpinned slots tagged with `layer` (e.g., unused or peer-offloaded prefetched slots at layer end).
    /// Resets `stamp = 0` because an unconsumed slot has no in-flight consumer `free_ev`, so it can be reused first.
    void invalidate_layer(int layer) {
        if (layer < 0) return;
        for (StqRingSlot& s : slots_) {
            if (!s.pinned && s.layer == layer) {
                s.layer = -1;
                s.expert = -1;
                s.stamp = 0;
            }
        }
    }

    /// Clears unpinned slots tagged with `layer` whose expert id is not marked needed in `needed`.
    void invalidate_unused(int layer, const std::vector<uint8_t>& needed) {
        if (layer < 0) return;
        for (StqRingSlot& s : slots_) {
            if (!s.pinned && s.layer == layer) {
                const bool keep = s.expert >= 0 && (size_t) s.expert < needed.size() && needed[(size_t) s.expert] != 0;
                if (!keep) {
                    s.layer = -1;
                    s.expert = -1;
                    s.stamp = 0;
                }
            }
        }
    }

private:
    std::vector<StqRingSlot> slots_;
    uint64_t stamp_ = 0;
};

/// Schedules VRAM-resident (`true`) and non-resident (`false`) large-expert batches in `other_large`:
/// - When all non-resident experts fit in the ring at once (`total_nonres_experts <= ring_slots`), runs all VRAM
///   batches first while `copy_` asynchronously transfers every non-resident expert behind VRAM compute.
/// - When more non-resident experts exist than ring slots, leads with VRAM batches (2 on a cold ring, 1 on a warm
///   prefetched ring) so `dq_st_` never stalls on batch 0, then proportionally interleaves remaining VRAM and
///   non-resident batches so ring slots drain continuously without stalling `copy_` behind a full ring.
inline std::vector<bool> order_stq_large_batches(size_t n_vram_batches, size_t n_nonres_batches,
                                                 size_t total_nonres_experts, int ring_slots,
                                                 size_t prefetched_hits) {
    std::vector<bool> out;
    out.reserve(n_vram_batches + n_nonres_batches);
    if (n_nonres_batches == 0) {
        out.assign(n_vram_batches, true);
        return out;
    }
    if (n_vram_batches == 0) {
        out.assign(n_nonres_batches, false);
        return out;
    }
    if (ring_slots > 0 && total_nonres_experts <= (size_t) ring_slots) {
        out.insert(out.end(), n_vram_batches, true);
        out.insert(out.end(), n_nonres_batches, false);
        return out;
    }
    const size_t lead = std::min(n_vram_batches, prefetched_hits == 0 ? size_t(2) : size_t(1));
    out.insert(out.end(), lead, true);
    const size_t rem_v = n_vram_batches - lead;
    const size_t rem_r = n_nonres_batches;
    size_t vi = 0, ri = 0;
    while (vi < rem_v || ri < rem_r) {
        // Emit non-resident batch first after the VRAM lead so ring slots free immediately for copy_.
        if (vi == rem_v || (ri < rem_r && (ri + 1) * rem_v <= (vi + 1) * rem_r)) {
            out.push_back(false);
            ++ri;
        } else {
            out.push_back(true);
            ++vi;
        }
    }
    return out;
}

/// Deterministic ordering key for blind cross-layer prefetch and non-resident expert grouping: ascending
/// `(gu_type, d_type, expert)` keeps consecutive prefetched experts on identical layouts for batched dequant.
struct StqPrefetchKey {
    int gu_type = 0;
    int d_type = 0;
    int expert = 0;

    bool operator<(const StqPrefetchKey& o) const {
        if (gu_type != o.gu_type) return gu_type < o.gu_type;
        if (d_type != o.d_type) return d_type < o.d_type;
        return expert < o.expert;
    }
};

}  // namespace basalt::models::deepseek41::prefillp
