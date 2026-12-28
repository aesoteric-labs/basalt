// src/models/deepseek41/dspark_policy.hpp - pure-C++ DSpark slab layout, dynamic GPU expert LRU cache policy,
// auto-cache sizing, and exact VRAM budget accounting. Free of CUDA so CPU unit tests verify all logic directly.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace basalt::models::deepseek41 {

/// Contiguous device slab builder with 256-byte sub-allocation alignment, optional mutually exclusive overlay
/// branches (e.g. body-only vs head-only scratch), and a 256-byte tail guard for vectorized reads.
struct DsparkSlabBuilder {
    static constexpr size_t kAlign = 256;
    static constexpr size_t kTailGuard = 256;

    size_t offset = 0;
    size_t overlay_base = 0;
    size_t overlay_max = 0;
    bool in_overlay = false;

    static constexpr size_t align_up(size_t n) {
        return n == 0 ? 0 : ((n + kAlign - 1) & ~(kAlign - 1));
    }

    size_t reserve(size_t bytes) {
        const size_t off = offset;
        offset += align_up(bytes);
        return off;
    }

    void begin_overlay() {
        overlay_base = offset;
        overlay_max = offset;
        in_overlay = true;
    }

    void next_overlay_branch() {
        if (!in_overlay) return;
        if (offset > overlay_max) overlay_max = offset;
        offset = overlay_base;
    }

    void end_overlay() {
        if (!in_overlay) return;
        if (offset > overlay_max) overlay_max = offset;
        offset = overlay_max;
        in_overlay = false;
    }

    size_t total_bytes() const {
        const size_t used = in_overlay ? std::max(offset, overlay_max) : offset;
        return used > 0 ? used + kTailGuard : 0;
    }
};

/// Rounds a single `cudaMalloc` allocation size to the driver's physical page granule (2 MiB pages past 1 MiB,
/// 512-byte steps below, matching `core::cuda_malloc_bytes`).
inline constexpr uint64_t dspark_cuda_granule(uint64_t bytes) {
    if (bytes == 0) return 0;
    constexpr uint64_t kPage = 2ull << 20;
    constexpr uint64_t kSmall = 512;
    return bytes > (1ull << 20) ? ((bytes + kPage - 1) / kPage) * kPage
                                : ((bytes + kSmall - 1) / kSmall) * kSmall;
}

/// Automatic per-stage GPU LRU cache slot count for DSpark's 128 routed MXFP4 experts given `avail_vram_bytes`
/// free on the drafter card after main-model dense weights and VRAM reserve.
/// - >= 128 GiB free: full 128/128 VRAM residency (abundant VRAM)
/// - >=  48 GiB free: 10/128 LRU slots per stage (~538 MiB VRAM, lossless via mapped host fallback)
/// -  <  48 GiB free:  8/128 LRU slots per stage (~430 MiB VRAM, leaves maximum VRAM for main model)
inline constexpr int dspark_auto_cache(uint64_t avail_vram_bytes, int n_experts = 128) {
    int cap = 8;
    if (avail_vram_bytes >= (128ull << 30)) cap = n_experts;
    else if (avail_vram_bytes >= (48ull << 30)) cap = 10;
    return cap > n_experts ? n_experts : cap;
}

/// Minimum main-model routed-expert VRAM floor (60% of the drafter card's full stage experts + 2 GiB KV/graph
/// headroom) preserved before expanding DSpark's GPU expert cache beyond `dspark_auto_cache`.
inline constexpr uint64_t dspark_stage_main_vram_floor(uint64_t stage_full_expert_bytes) {
    return (stage_full_expert_bytes / 100ull) * 60ull + ((stage_full_expert_bytes % 100ull) * 60ull) / 100ull +
           (2ull << 30);
}

/// Stage-aware automatic GPU LRU cache capacity for DSpark. Single-GPU and tight-VRAM hosts keep `dspark_auto_cache`
/// unchanged; multi-GPU split stages that already hold >= 60% of their local layers' main-model experts + 2 GiB
/// headroom spend surplus VRAM on DSpark experts (up to full `n_experts` residency) to avoid PCIe draft stalls.
inline constexpr int dspark_auto_cache_for_stage(uint64_t avail_vram_bytes, uint64_t stage_full_expert_bytes,
                                                 uint64_t dspark_full_expert_bytes, int n_experts = 128) {
    const int base = dspark_auto_cache(avail_vram_bytes, n_experts);
    if (base >= n_experts || stage_full_expert_bytes == 0 || dspark_full_expert_bytes == 0 || n_experts <= 0)
        return base;
    const uint64_t floor_b = dspark_stage_main_vram_floor(stage_full_expert_bytes);
    if (avail_vram_bytes <= floor_b) return base;
    const uint64_t surplus = avail_vram_bytes - floor_b;
    if (surplus >= dspark_full_expert_bytes) return n_experts;
    const uint64_t per_slot = (dspark_full_expert_bytes + (uint64_t) n_experts - 1ull) / (uint64_t) n_experts;
    if (per_slot == 0) return base;
    const uint64_t fit = surplus / per_slot;
    const int cap = fit >= (uint64_t) n_experts ? n_experts : (int) fit;
    return cap > base ? cap : base;
}

/// True when DSpark Markov tables (`markov_w1` + `markov_w2`, ~126 MiB) should live in device VRAM rather than
/// zero-copy mapped host memory (only when all `n_experts` are already VRAM-resident and surplus VRAM covers them).
inline constexpr bool dspark_keep_markov_in_vram(int cache_cap, int n_experts, uint64_t avail_vram_bytes,
                                                 uint64_t stage_full_expert_bytes, uint64_t dspark_full_expert_bytes,
                                                 uint64_t markov_bytes) {
    if (n_experts <= 0 || cache_cap < n_experts) return false;
    if (avail_vram_bytes >= (128ull << 30)) return true;
    if (stage_full_expert_bytes == 0) return false;
    const uint64_t floor_b = dspark_stage_main_vram_floor(stage_full_expert_bytes);
    if (avail_vram_bytes <= floor_b) return false;
    const uint64_t surplus = avail_vram_bytes - floor_b;
    return surplus >= dspark_full_expert_bytes && (surplus - dspark_full_expert_bytes) >= markov_bytes;
}

/// Resolves `--draft-experts` (`requested`) against available drafter-card VRAM and local stage expert footprint:
/// - `requested == 0`: full `n_experts` VRAM residency (preserves existing `--draft-experts 0` meaning "all")
/// - `requested < 0`: automatic GPU LRU cache sizing via `dspark_auto_cache_for_stage`
/// - `requested > 0`: explicit LRU cache capacity clamped to `1..n_experts`
inline constexpr int dspark_resolve_cache_cap(int requested, uint64_t avail_vram_bytes, int n_experts = 128,
                                              uint64_t stage_full_expert_bytes = 0,
                                              uint64_t dspark_full_expert_bytes = 0) {
    if (n_experts <= 0) return 0;
    if (requested == 0) return n_experts;
    if (requested < 0)
        return dspark_auto_cache_for_stage(avail_vram_bytes, stage_full_expert_bytes, dspark_full_expert_bytes,
                                           n_experts);
    return requested > n_experts ? n_experts : requested;
}

/// Static fallback expert count when pinned mapped host RAM allocation is declined by the OS/driver.
/// Rounded up to a multiple of 32 in `[32, n_experts]` to satisfy the router kernel's warp width.
inline constexpr int dspark_static_fallback_keep(int cache_cap, int n_experts = 128) {
    if (n_experts <= 0) return 0;
    const int base = cache_cap > 0 ? cache_cap : 32;
    const int rounded = ((base + 31) / 32) * 32;
    return rounded > n_experts ? n_experts : rounded;
}

/// One asynchronous promotion emitted by `DsparkExpertLru::process_block`.
struct DsparkExpertPromotion {
    int32_t expert = -1;   ///< cold expert id promoted into VRAM
    int32_t slot = -1;     ///< destination VRAM slot index [0, capacity)
    int32_t evicted = -1;  ///< previous expert id in `slot`, or -1 if slot was empty
};

/// Per-stage lossless GPU LRU cache policy for DSpark routed MXFP4 experts.
/// All `n_experts` remain routable at every step (cache misses execute via mapped pinned host RAM);
/// cold experts seen at least `admit_threshold` times are promoted asynchronously into the LRU victim slot,
/// capped at `max_promote_per_block` promotions per draft block.
struct DsparkExpertLru {
    int capacity = 0;
    int n_experts = 0;
    uint32_t admit_threshold = 2;
    int max_promote_per_block = 2;

    std::vector<int32_t> slot_of;    ///< [n_experts] -> VRAM slot index or -1
    std::vector<int32_t> owner;      ///< [capacity] -> expert id or -1
    std::vector<uint64_t> last_use;  ///< [capacity] -> monotonic LRU tick
    std::vector<uint32_t> miss_cnt;  ///< [n_experts] -> misses since last resident
    uint64_t tick = 0;

    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t promotions = 0;
    uint64_t evictions = 0;

    void init(int cap, int n_exp, uint32_t admit_thresh = 2, int max_prom = 2) {
        n_experts = n_exp > 0 ? n_exp : 0;
        capacity = std::clamp(cap, 0, n_experts);
        admit_threshold = admit_thresh > 0 ? admit_thresh : 1u;
        max_promote_per_block = std::min(max_prom > 0 ? max_prom : 0, capacity);
        slot_of.assign((size_t) n_experts, -1);
        owner.assign((size_t) capacity, -1);
        last_use.assign((size_t) capacity, 0);
        miss_cnt.assign((size_t) n_experts, 0);
        tick = 0;
        hits = misses = promotions = evictions = 0;
    }

    int slot(int e) const {
        if (e < 0 || e >= n_experts) return -1;
        return slot_of[(size_t) e];
    }

    /// Pre-warms up to `capacity` slots from `ranked_hot` (most-routed expert first).
    /// Assigns the highest initial ticks to the hottest experts so the coldest pre-warmed slot is evicted first.
    void seed(const std::vector<int>& ranked_hot) {
        if (capacity <= 0) return;
        std::vector<int> chosen;
        chosen.reserve((size_t) capacity);
        std::vector<uint8_t> seen((size_t) n_experts, 0);
        for (int e : ranked_hot) {
            if ((int) chosen.size() >= capacity) break;
            if (e < 0 || e >= n_experts || seen[(size_t) e]) continue;
            seen[(size_t) e] = 1;
            chosen.push_back(e);
        }
        for (int e = 0; e < n_experts && (int) chosen.size() < capacity; ++e) {
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                chosen.push_back(e);
            }
        }
        const uint64_t n = (uint64_t) chosen.size();
        for (size_t i = 0; i < chosen.size(); ++i) {
            const int e = chosen[i];
            owner[i] = e;
            slot_of[(size_t) e] = (int32_t) i;
            last_use[i] = n - (uint64_t) i;   // rank 0 gets highest tick; rank n-1 gets tick 1
        }
        tick = n;
    }

    /// Processes all routed expert IDs from one completed draft block (ignoring `< 0` / out-of-range entries),
    /// updates LRU recency for all hits first, then emits up to `max_promote_per_block` promotions for misses
    /// that reached `admit_threshold`.
    void process_block(const int32_t* routed_ids, int count, std::vector<DsparkExpertPromotion>& out_promos) {
        out_promos.clear();
        if (!routed_ids || count <= 0 || n_experts <= 0) return;

        // Deduplicate distinct valid expert IDs in order of first appearance within this block.
        std::vector<int32_t> distinct;
        distinct.reserve((size_t) std::min(count, n_experts));
        for (int i = 0; i < count; ++i) {
            const int32_t e = routed_ids[i];
            if (e < 0 || e >= n_experts) continue;
            if (std::find(distinct.begin(), distinct.end(), e) == distinct.end()) distinct.push_back(e);
        }

        // Pass 1: touch all hits first so experts hit in this block carry the newest ticks and are protected
        // from eviction during pass 2 whenever an older untouched slot exists.
        std::vector<int32_t> missed;
        missed.reserve(distinct.size());
        for (int32_t e : distinct) {
            const int32_t sl = slot_of[(size_t) e];
            if (sl >= 0) {
                ++hits;
                last_use[(size_t) sl] = ++tick;
                miss_cnt[(size_t) e] = 0;
            } else {
                ++misses;
                missed.push_back(e);
            }
        }

        // Pass 2: increment miss counters and promote qualifying cold experts up to max_promote_per_block.
        if (capacity <= 0 || max_promote_per_block <= 0) return;
        for (int32_t e : missed) {
            const uint32_t m = ++miss_cnt[(size_t) e];
            if (m < admit_threshold || (int) out_promos.size() >= max_promote_per_block) continue;

            int victim = -1;
            uint64_t best_t = std::numeric_limits<uint64_t>::max();
            for (int i = 0; i < capacity; ++i) {
                if (owner[(size_t) i] < 0) {
                    victim = i;
                    break;
                }
                if (last_use[(size_t) i] < best_t) {
                    best_t = last_use[(size_t) i];
                    victim = i;
                }
            }
            if (victim < 0) break;

            const int32_t ev = owner[(size_t) victim];
            if (ev >= 0) {
                slot_of[(size_t) ev] = -1;
                miss_cnt[(size_t) ev] = 0;
                ++evictions;
            }
            owner[(size_t) victim] = e;
            slot_of[(size_t) e] = victim;
            last_use[(size_t) victim] = ++tick;
            miss_cnt[(size_t) e] = 0;
            ++promotions;
            out_promos.push_back(DsparkExpertPromotion{e, victim, ev});
        }
    }
};

struct DsparkVramBudgetInput {
    uint64_t dense_weight_slab_bytes = 0;   ///< aligned slab bytes for dense weights (excl. Markov & routed experts)
    uint64_t markov_total_bytes = 0;        ///< markov_w1 + markov_w2 payload bytes (aligned)
    uint64_t expert_mat_bytes = 0;          ///< one routed expert's single matrix bytes (gate == up == down)
    uint64_t mxfp4_pad_bytes = 16;          ///< kMxfp4Pad
    uint64_t head_copy_bytes = 0;           ///< output.weight bytes when !head_on_main
    uint64_t scratch_slab_bytes = 0;        ///< contiguous scratch slab bytes (with body/head overlay)
    uint64_t graph_overhead_bytes = 64ull << 20;   ///< CUDA graph executables + vhead_ws headroom
    int n_stages = 3;
    int n_experts = 128;
    int cache_cap = 20;
    bool markov_mapped = true;
    bool head_on_main = true;
};

struct DsparkVramBreakdown {
    uint64_t weight_slab_bytes = 0;
    uint64_t expert_cache_slab_bytes = 0;
    uint64_t scratch_slab_bytes = 0;
    uint64_t vram_weights_bytes = 0;   ///< CUDA-granule-rounded weight_slab + expert_cache_slab
    uint64_t vram_total_bytes = 0;     ///< vram_weights_bytes + rounded scratch_slab + graph overhead
    uint64_t host_mapped_bytes = 0;    ///< pinned mapped host RAM (Markov tables + host expert pool if cache_cap < n_experts)
};

inline DsparkVramBreakdown dspark_compute_vram_breakdown(const DsparkVramBudgetInput& in) {
    DsparkVramBreakdown out;
    const int cap = std::clamp(in.cache_cap, 0, in.n_experts);

    DsparkSlabBuilder wb;
    if (in.dense_weight_slab_bytes > 0) wb.reserve(in.dense_weight_slab_bytes);
    if (!in.markov_mapped && in.markov_total_bytes > 0) wb.reserve(in.markov_total_bytes);
    if (!in.head_on_main && in.head_copy_bytes > 0) wb.reserve(in.head_copy_bytes);
    out.weight_slab_bytes = wb.total_bytes();

    if (cap > 0 && in.n_stages > 0 && in.expert_mat_bytes > 0) {
        if (cap >= in.n_experts) {
            const uint64_t full_mat =
                DsparkSlabBuilder::align_up((uint64_t) in.n_experts * in.expert_mat_bytes + in.mxfp4_pad_bytes);
            out.expert_cache_slab_bytes =
                (uint64_t) in.n_stages * 3ull * full_mat + DsparkSlabBuilder::kTailGuard;
        } else {
            const uint64_t mat_stride = DsparkSlabBuilder::align_up(in.expert_mat_bytes + in.mxfp4_pad_bytes);
            out.expert_cache_slab_bytes =
                (uint64_t) in.n_stages * (uint64_t) cap * 3ull * mat_stride + DsparkSlabBuilder::kTailGuard;
        }
    }

    out.scratch_slab_bytes = in.scratch_slab_bytes;
    out.vram_weights_bytes =
        dspark_cuda_granule(out.weight_slab_bytes) + dspark_cuda_granule(out.expert_cache_slab_bytes);
    out.vram_total_bytes =
        out.vram_weights_bytes + dspark_cuda_granule(out.scratch_slab_bytes) + in.graph_overhead_bytes;

    if (in.markov_mapped) out.host_mapped_bytes += in.markov_total_bytes;
    if (cap < in.n_experts && in.n_stages > 0 && in.expert_mat_bytes > 0) {
        const uint64_t full_mat =
            DsparkSlabBuilder::align_up((uint64_t) in.n_experts * in.expert_mat_bytes + in.mxfp4_pad_bytes);
        out.host_mapped_bytes += (uint64_t) in.n_stages * 3ull * full_mat;
    }
    return out;
}

/// Static DSpark pack geometry extracted once from the GGUF header so split planners can evaluate per-candidate
/// stage residency and VRAM budgets in O(1) without re-reading the pack.
struct DsparkPackSizes {
    uint64_t dense_weight_slab_bytes = 0;
    uint64_t markov_total_bytes = 0;
    uint64_t expert_mat_bytes = 0;
    uint64_t head_copy_bytes = 0;
    uint64_t scratch_slab_lru_bytes = 0;
    uint64_t scratch_slab_full_bytes = 0;
    uint64_t graph_overhead_bytes = 64ull << 20;
    uint64_t mxfp4_pad_bytes = 16;
    int n_stages = 3;
    int n_experts = 128;

    uint64_t full_expert_bytes() const {
        if (expert_mat_bytes == 0 || n_stages <= 0 || n_experts <= 0) return 0;
        return (uint64_t) n_stages * 3ull *
               DsparkSlabBuilder::align_up((uint64_t) n_experts * expert_mat_bytes + mxfp4_pad_bytes);
    }
};

struct DsparkStageSizing {
    int cache_cap = 0;
    bool markov_in_vram = false;
    uint64_t weights_bytes = 0;
    uint64_t total_bytes = 0;
};

/// Evaluates DSpark's exact resolved GPU expert cache capacity, Markov residency, and VRAM footprint for a
/// specific candidate drafter stage (`avail_vram`, `stage_full_expert_bytes`, `head_on_main`).
inline DsparkStageSizing dspark_vram_for_stage(const DsparkPackSizes& sz, int draft_experts, uint64_t avail_vram,
                                               uint64_t stage_full_expert_bytes, bool head_on_main) {
    DsparkStageSizing out;
    if (sz.n_experts <= 0 || sz.dense_weight_slab_bytes == 0) return out;
    const uint64_t full_exp = sz.full_expert_bytes();
    out.cache_cap =
        dspark_resolve_cache_cap(draft_experts, avail_vram, sz.n_experts, stage_full_expert_bytes, full_exp);
    out.markov_in_vram = dspark_keep_markov_in_vram(out.cache_cap, sz.n_experts, avail_vram, stage_full_expert_bytes,
                                                    full_exp, sz.markov_total_bytes);
    DsparkVramBudgetInput in;
    in.dense_weight_slab_bytes = sz.dense_weight_slab_bytes;
    in.markov_total_bytes = sz.markov_total_bytes;
    in.expert_mat_bytes = sz.expert_mat_bytes;
    in.mxfp4_pad_bytes = sz.mxfp4_pad_bytes;
    in.head_copy_bytes = sz.head_copy_bytes;
    in.scratch_slab_bytes = out.cache_cap < sz.n_experts ? sz.scratch_slab_lru_bytes : sz.scratch_slab_full_bytes;
    in.graph_overhead_bytes = sz.graph_overhead_bytes;
    in.n_stages = sz.n_stages;
    in.n_experts = sz.n_experts;
    in.cache_cap = out.cache_cap;
    in.markov_mapped = !out.markov_in_vram;
    in.head_on_main = head_on_main;
    const DsparkVramBreakdown b = dspark_compute_vram_breakdown(in);
    out.weights_bytes = b.vram_weights_bytes;
    out.total_bytes = b.vram_total_bytes;
    return out;
}

}  // namespace basalt::models::deepseek41
