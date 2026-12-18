// src/models/deepseek41/context_policy.hpp - how long a context the compressed caches can hold, free of CUDA so a CPU
// test can drive it. The caches grow with the position; this sizes the address range they may grow into and refuses
// a context the card cannot back.
#pragma once

#include "basalt/models/deepseek41/attn_index.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::ctxp {

/// --kv's values: fp8 (the default) the packed rows, fp16 plain rows (attn_index.hpp's CacheFormat). An empty or other
/// name gives false.
inline bool cache_format(const std::string& name, CacheFormat& f) {
    if (name == "fp8") f = CacheFormat::Fp8;
    else if (name == "fp16") f = CacheFormat::Fp16;
    else return false;
    return true;
}
/// One compressed latent's and one index key's bytes.
inline uint64_t latent_row_bytes(CacheFormat f) { return (uint64_t) comp_row_bytes(f); }
inline uint64_t index_row_bytes(CacheFormat f) { return (uint64_t) idx_row_bytes(f); }
/// The format tag of saved caches: 1 the packed rows, 0 fp16 rows.
inline int cell_format(CacheFormat f) { return f == CacheFormat::Fp8 ? 1 : 0; }
constexpr int kDecodeTokens = 8;                // tokens one decode call scores at once (indexer workspace rows)
constexpr int64_t kLegacyContext = 8192;        // the maximum of a pack that names no context length
constexpr int64_t kMinContext = 1024;

/// Single source of truth for the kv-source layers (shared by owns_cache, split_cuts, and ops_kernels_internal.hpp's kv_source).
inline constexpr int kSplitCuts[] = {2, 8, 14, 20};

/// The kv-source layers: the ones that own compressed caches (ratio != 0 and one of the source layer indices).
inline bool owns_cache(int layer, int ratio) {
    if (ratio == 0) return false;
    for (int b : kSplitCuts)
        if (layer == b) return true;
    return false;
}

/// The layer split's valid cuts (gpu-mode split): every layer reads its kv source's caches through device pointers, and
/// those stand on the card that runs the layer that owns them, so the cut can only fall ON a kv-source layer - and it
/// must leave the second card a layer. The only exception-free 50/50 cut of a 40-layer pack is 20: the first card keeps
/// the caches of layers 2, 8 and 14, the second runs layers 20..39 over layer 20's.
inline std::vector<int> split_cuts(int n_layers) {
    std::vector<int> cuts;
    for (int b : kSplitCuts)
        if (b < n_layers) cuts.push_back(b);
    return cuts;
}

/// Rows a cache holds for `positions` positions at a compression ratio.
inline uint64_t cache_rows(int64_t positions, int ratio) { return (uint64_t) positions / (uint64_t) ratio + 1; }

/// The card the drafter of a two-card split runs on: 0 (so 2-stage concurrent SplitPipe activates automatically when
/// card 0 fits the drafter without starving its expert tier), or 1 (the head card, sharing its output matrix in place)
/// when `same_device` is true, there is no drafter, or card 0 is significantly tighter than card 1. `room` is what each
/// card had for the model at the cut, `base_no_drafter` the mandatory non-expert bytes it would hold without the drafter
/// (the head card's with its output matrix), `expert_slot_bytes` one expert across each card's routed layers, and the
/// drafter's own bytes `drafter_on_head` (sharing that matrix) or `drafter_on_card0` (carrying a copy of it).
inline int choose_drafter_card(const uint64_t room[2], const uint64_t base_no_drafter[2], const uint64_t expert_slot_bytes[2],
                               uint64_t drafter_on_head, uint64_t drafter_on_card0, bool same_device,
                               uint64_t expert_floor = 8, uint64_t max_expert_slots = UINT64_MAX) {
    if (same_device || drafter_on_head == 0) return 1;   // one card backs both parts, or there is no drafter to move
    const uint64_t need[2][2] = {
        {base_no_drafter[0] + drafter_on_card0, base_no_drafter[1]},   // card 0: the drafter and its copy of the matrix
        {base_no_drafter[0], base_no_drafter[1] + drafter_on_head},    // card 1: the drafter beside the head
    };
    const auto fits = [&](int c) { return need[c][0] <= room[0] && need[c][1] <= room[1]; };
    const auto min_slots = [&](int c) {   // the expert slots per layer the tighter card would still back
        uint64_t least = max_expert_slots;
        for (int k = 0; k < 2; ++k)
            if (expert_slot_bytes[k] > 0) least = std::min(least, (room[k] - need[c][k]) / expert_slot_bytes[k]);
        return least;
    };
    if (!fits(0)) return 1;                                    // card 0 cannot take it: the head card keeps it whatever it costs
    if (!fits(1)) return 0;                                    // card 1 would starve under the drafter
    const uint64_t s0 = min_slots(0), s1 = min_slots(1);
    if (s0 > s1 || (s0 == s1 && s0 >= expert_floor)) return 0;   // wins (and ties at or above expert_floor) go to card 0 so 2-stage SplitPipe activates
    // Prefer card 0 for SplitPipe when card 0 keeps at least `expert_floor` slots per layer and trails card 1 by at
    // most the output-matrix copy overhead (and within 10% of card 1's bottleneck slots).
    const uint64_t copy_bytes = drafter_on_card0 > drafter_on_head ? drafter_on_card0 - drafter_on_head : 0;
    const uint64_t copy_slots =
        expert_slot_bytes[0] > 0 ? (copy_bytes + expert_slot_bytes[0] - 1) / expert_slot_bytes[0] : 0;
    if (s0 >= expert_floor && (s1 - s0) <= copy_slots && (s1 - s0) <= s1 / 10) return 0;
    return 1;
}

/// Per-tier peer VRAM budgets when a 2-card layer split shares one or more peer expert-store GPUs (`gpus[2..N-1]`).
/// Each peer GPU `p` starts with `peer_free[p]` free bytes (before either split tier opens on it), keeps physical
/// reserve `peer_reserve[p]`, and spends `per_tier_overhead` fixed bytes of PeerExperts / PeerShare buffers for EACH
/// split tier. The remaining usable bytes are partitioned proportionally to `tier_weight[0]` : `tier_weight[1]`
/// (defaulting to 50/50 when both weights are zero). Returns each tier's `ExpertTierSpec::peer_max_bytes` cap
/// (`share + peer_reserve[p]`), since each tier subtracts `peer_reserve[p]` from its capped room when sizing slots,
/// fetch scratch, and prefill reserve.
struct SplitPeerBudgets {
    std::vector<uint64_t> cap[2];   ///< [split_card][peer_idx]
};

inline SplitPeerBudgets split_peer_budgets(const std::vector<uint64_t>& peer_free,
                                           const std::vector<uint64_t>& peer_reserve,
                                           uint64_t per_tier_overhead,
                                           const uint64_t tier_weight[2]) {
    SplitPeerBudgets out;
    const size_t np = peer_free.size();
    out.cap[0].assign(np, 0);
    out.cap[1].assign(np, 0);
    if (np == 0) return out;
    uint64_t w0 = tier_weight[0], w1 = tier_weight[1];
    if (w0 == 0 && w1 == 0) {
        w0 = 1;
        w1 = 1;
    }
    const double frac0 = (double) w0 / (double) (w0 + w1);
    for (size_t p = 0; p < np; ++p) {
        const uint64_t res = p < peer_reserve.size() ? peer_reserve[p] : 0;
        const uint64_t fixed = res + 2 * per_tier_overhead;
        if (peer_free[p] <= fixed) continue;
        const uint64_t usable = peer_free[p] - fixed;
        const uint64_t u0 = std::min<uint64_t>(usable, (uint64_t) ((double) usable * frac0));
        const uint64_t u1 = usable - u0;
        out.cap[0][p] = u0 + res;
        out.cap[1][p] = u1 + res;
    }
    return out;
}

/// Sums each layer's mean routed-expert blob size onto its split card for `choose_drafter_card`.
inline void mean_expert_slot_bytes(const std::vector<uint64_t>& layer_avg_blob, int cut, uint64_t out[2]) {
    out[0] = 0;
    out[1] = 0;
    for (int l = 0; l < (int) layer_avg_blob.size(); ++l) out[l >= cut] += layer_avg_blob[(size_t) l];
}

/// Device bytes of the compressed latents and index keys of every kv-source layer at `positions`.
inline uint64_t cache_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f) {
    uint64_t b = 0;
    for (int r : ratios)
        if (r > 0) b += cache_rows(positions, r) * (latent_row_bytes(f) + index_row_bytes(f));
    return b;
}

/// Device bytes of the decode indexer's score workspace (scores, block scores, block flags) at `positions`.
inline uint64_t workspace_bytes(int64_t positions) { return (uint64_t) kDecodeTokens * ((uint64_t) positions + 1) * 9; }

/// Everything that grows with the context.
inline uint64_t context_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f) {
    return cache_bytes(positions, ratios, f) + workspace_bytes(positions);
}

struct Plan {
    int64_t context = 0;   ///< the context the engine runs with; 0 when refused
    std::string error;     ///< set when refused
    std::string note;      ///< a warning to print
};

/// The context from --max-context (`requested`, the shared default when not given), the model's native maximum and the
/// free device memory once the dense weights are resident: below kMinContext or past the native maximum is refused, so
/// are buffers that need more than half the free memory; a quarter or more gives a warning (the expert tier needs the
/// rest).
inline Plan plan_context(int64_t requested, int64_t native, uint64_t free_bytes, const std::vector<int>& ratios, CacheFormat f) {
    Plan p;
    if (native <= 0) native = kLegacyContext;
    const uint64_t quarter = free_bytes / 4, half = free_bytes / 2;
    if (requested < kMinContext) {
        p.error = "--max-context " + std::to_string(requested) + " is below the least DeepSeek context, " +
                  std::to_string(kMinContext);
        return p;
    }
    if (requested > native) {
        p.error = "--max-context " + std::to_string(requested) + " is past the model's maximum context of " +
                  std::to_string(native) + " tokens";
        return p;
    }
    const uint64_t need = context_bytes(requested, ratios, f);
    if (need > half) {
        p.error = "--max-context " + std::to_string(requested) + " needs " + std::to_string(need >> 20) +
                  " MiB of compressed caches, more than half of the " + std::to_string(free_bytes >> 20) +
                  " MiB free after the weights (a smaller --max-context makes them smaller)";
        return p;
    }
    if (need > quarter)
        p.note = "--max-context " + std::to_string(requested) + " can take up to " + std::to_string(need >> 20) +
                 " MiB for the caches of a full context, a quarter or more of the free memory; a prompt that fills it leaves the expert tier smaller";
    p.context = requested;
    return p;
}

}  // namespace basalt::models::deepseek41::ctxp
