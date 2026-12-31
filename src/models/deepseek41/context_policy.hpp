// src/models/deepseek41/context_policy.hpp - how long a context the compressed caches can hold, free of CUDA so a CPU
// test can drive it. The caches grow with the position; this sizes the address range they may grow into and refuses
// a context the card cannot back.
#pragma once

#include "basalt/models/deepseek41/attn_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::ctxp {

/// Maximum compute cards in a layer split (gpu-mode split). Extra cards past these act as shared peer expert stores.
inline constexpr int kMaxSplitCards = 4;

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
/// Single source of truth for the index-source layers (shared by layer_ops.hpp's index_source and 3+ stage split planning).
/// Every cut in kIndexCuts avoids transferring top-k `ids_` across cards; cuts > 20 replicate only L20's ratio-1 KV + `cand_`.
inline constexpr int kIndexCuts[] = {2, 8, 14, 20, 24, 28, 32, 36};

/// The kv-source layer whose compressed rows layer `il` reads (-1 before the first kv source).
inline int kv_source(int il) {
    int s = -1;
    for (int b : kSplitCuts)
        if (b <= il) s = b;
    return s;
}

/// The kv-source layers: the ones that own compressed caches (ratio != 0 and one of the source layer indices).
inline bool owns_cache(int layer, int ratio) {
    if (ratio == 0) return false;
    for (int b : kSplitCuts)
        if (layer == b) return true;
    return false;
}

/// The layer split's valid clean cuts (zero cross-card KV traffic): every layer reads its kv source's caches through device
/// pointers, and those stand on the card that runs the layer that owns them, so a zero-replication cut falls ON a kv-source
/// layer and leaves the upper card at least one layer.
inline std::vector<int> split_cuts(int n_layers) {
    std::vector<int> cuts;
    for (int b : kSplitCuts)
        if (b < n_layers) cuts.push_back(b);
    return cuts;
}

/// Index-source boundaries below `n_layers` (zero cross-card `ids_` traffic; cuts > 20 replicate L20's ratio-1 KV + `cand_`).
inline std::vector<int> index_cuts(int n_layers) {
    std::vector<int> cuts;
    for (int b : kIndexCuts)
        if (b < n_layers) cuts.push_back(b);
    return cuts;
}

/// Returns the kv-source layer a stage covering `[cut_lo, cut_hi)` must replicate (read-only) from an earlier card,
/// or -1 if every layer in `[cut_lo, cut_hi)` reads only caches owned within `[cut_lo, cut_hi)`.
/// Only ratio-1 L20 cuts (`cut_lo > 20`) replicate L20; cuts in `kSplitCuts` (`<= 20`) replicate nothing.
inline int replicated_kv_source(int cut_lo, int cut_hi) {
    if (cut_lo <= 0 || cut_lo >= cut_hi) return -1;
    const int ks = kv_source(cut_lo);
    return (ks >= 0 && ks < cut_lo) ? ks : -1;
}

/// Hardware summary of one chosen GPU for deciding compute-stage count vs split+peer fallback.
struct SplitCardInfo {
    uint64_t mem_bytes = 0;   ///< free VRAM if known, else total VRAM (0 = unknown)
    double mem_gbps = 0.0;    ///< peak memory bandwidth in GB/s (0 = unknown)
    int cc_major = 0;         ///< compute capability major (0 = unknown)
    int cc_minor = 0;         ///< compute capability minor
};

/// Decides how many leading cards act as compute stages in `--gpu-mode split` (remaining cards become shared peer stores).
/// Selects the largest `nc` in `2..min(cards.size(), kMaxSplitCards)` whose head card (`nc - 1`) matches card 0's
/// compute capability, whose interior cards (`1..nc - 2`) match card 0's compute capability (or are sm_75 when
/// `allow_turing_stage` is true), and whose cards all keep >= 50% of the reference main-arch VRAM and bandwidth.
/// Falls back to 2 stages when `--diag-gpu-same` / `--diag-gpu-cut` constrains the split, provided card 1 matches
/// card 0's compute capability; returns 0 if no valid split count keeps the head card on card 0's architecture.
inline int split_compute_count(const std::vector<SplitCardInfo>& cards, bool diag_same = false, int diag_cut = 0,
                               bool allow_turing_stage =
#if defined(BASALT_PEER_TURING)
                                   true
#else
                                   false
#endif
) {
    if (cards.size() <= 1) return (int) cards.size();
    const SplitCardInfo& c0 = cards[0];
    const auto same_cc = [&](const SplitCardInfo& c) {
        return c0.cc_major == 0 || c.cc_major == 0 || (c.cc_major == c0.cc_major && c.cc_minor == c0.cc_minor);
    };
    if (cards.size() == 2) return same_cc(cards[1]) ? 2 : 0;
    if (diag_same || diag_cut > 0) return same_cc(cards[1]) ? 2 : 0;
    const auto is_turing = [](const SplitCardInfo& c) { return c.cc_major == 7 && c.cc_minor == 5; };
    const int max_nc = std::min((int) cards.size(), kMaxSplitCards);
    for (int nc = max_nc; nc >= 3; --nc) {
        if (!same_cc(cards[(size_t) (nc - 1)])) continue;   // head card is never an older architecture
        bool cc_ok = true;
        for (int k = 1; k < nc - 1; ++k) {
            if (!same_cc(cards[(size_t) k]) && !(allow_turing_stage && is_turing(cards[(size_t) k]))) {
                cc_ok = false;
                break;
            }
        }
        if (!cc_ok) continue;
        // Reference VRAM and bandwidth from the first two main-arch compute cards (matching 3-stage behavior).
        uint64_t ref_mem = c0.mem_bytes;
        double ref_bw = c0.mem_gbps;
        for (int k = 1; k < nc; ++k) {
            if (!same_cc(cards[(size_t) k])) continue;
            if (ref_mem > 0 && cards[(size_t) k].mem_bytes > 0) ref_mem = std::min(ref_mem, cards[(size_t) k].mem_bytes);
            if (ref_bw > 0.0 && cards[(size_t) k].mem_gbps > 0.0) ref_bw = std::min(ref_bw, cards[(size_t) k].mem_gbps);
            break;
        }
        bool hw_ok = true;
        for (int k = 1; k < nc; ++k) {
            const SplitCardInfo& ck = cards[(size_t) k];
            if (ref_mem > 0 && ck.mem_bytes > 0 && ck.mem_bytes * 2 < ref_mem) { hw_ok = false; break; }
            if (ref_bw > 0.0 && ck.mem_gbps > 0.0 && ck.mem_gbps * 2.0 < ref_bw) { hw_ok = false; break; }
        }
        if (hw_ok) return nc;
    }
    return same_cc(cards[1]) ? 2 : 0;
}

/// Effective main-layer equivalents added to a split stage when scoring multi-stage compute balance:
/// VRAM-resident DSpark drafting (three drafter stages plus Markov head), extra PCIe stall penalty when DSpark's
/// routed experts run in a partial LRU + mapped-host cache, and the final 129,280-vocab LM head + sampling.
inline constexpr double kDsparkStageLayerWeight = 2.75;
inline constexpr double kDsparkPcieMissLayerPenalty = 8.0;
inline constexpr double kHeadStageLayerWeight = 1.25;

/// Effective main-layer equivalents for DSpark drafting given its resolved VRAM expert cache capacity `cache_cap`
/// out of `n_experts`. Full VRAM residency (`cache_cap >= n_experts`) uses `kDsparkStageLayerWeight`; partial LRU
/// caches (including `cache_cap <= 0`, 100% PCIe misses) add a power-law PCIe miss penalty proportional to
/// `1 - sqrt(cache_cap / n_experts)` so tight-VRAM hosts automatically offload extra main layers away from a
/// PCIe-bound drafter stage. Callers guard `has_dspark` before calling.
inline double dspark_stage_layer_weight(int cache_cap, int n_experts = 128) {
    if (n_experts <= 0 || cache_cap >= n_experts) return kDsparkStageLayerWeight;
    if (cache_cap <= 0) return kDsparkStageLayerWeight + kDsparkPcieMissLayerPenalty;
    const double ratio = std::clamp((double) cache_cap / (double) n_experts, 0.0, 1.0);
    return kDsparkStageLayerWeight + kDsparkPcieMissLayerPenalty * (1.0 - std::sqrt(ratio));
}

/// Optional per-stage compute balance parameters for `snap_split_cuts`:
/// - `extra_layers[k]`: static non-layer work on stage `k` expressed in main-layer equivalents (e.g. head + drafter).
/// - `card_extra_layers(k, lo, hi)`: optional per-candidate override computing stage `k`'s exact extra work from its
///   own layer range `[lo, hi)` (e.g. stage-aware DSpark residency), eliminating planner-vs-runtime feedback loops.
/// - `bw[k]`: relative memory bandwidth of stage `k` (all positive to weight by bandwidth, else treated as equal).
struct SplitStageBalance {
    double extra_layers[kMaxSplitCards] = {};
    double bw[kMaxSplitCards] = {};
    std::function<double(int card, int lo, int hi)> card_extra_layers;
    bool active = false;
};

/// Normalized effective compute load per stage for candidate cut `first`, returning the bottleneck (max stage load).
inline double split_cut_stage_loads(int n_layers, int nc, const std::vector<int>& first,
                                    const SplitStageBalance& bal, double* out_loads = nullptr) {
    bool use_bw = nc > 0;
    double mean_bw = 0.0;
    for (int k = 0; k < nc; ++k) {
        if (!(bal.bw[k] > 0.0) || !std::isfinite(bal.bw[k])) {
            use_bw = false;
            break;
        }
        mean_bw += bal.bw[k];
    }
    if (use_bw) mean_bw /= (double) nc;
    double bottleneck = 0.0;
    for (int k = 0; k < nc; ++k) {
        const int lo = first[(size_t) k];
        const int hi = k + 1 < nc ? first[(size_t) k + 1] : n_layers;
        const double extra = bal.card_extra_layers ? bal.card_extra_layers(k, lo, hi) : bal.extra_layers[k];
        const double work = (double) std::max(0, hi - lo) + extra;
        const double rel_bw = use_bw ? (bal.bw[k] / mean_bw) : 1.0;
        const double load = work / rel_bw;
        if (out_loads) out_loads[k] = load;
        if (load > bottleneck) bottleneck = load;
    }
    return bottleneck;
}

/// Snaps `wanted` stage start layers (`wanted.size() == nc`, `wanted[0] == 0`) to valid boundaries for `nc` stages
/// (`2 <= nc <= kMaxSplitCards`):
/// - `nc == 2`: `first[1]` in `split_cuts(n_layers)` (zero KV replication, identical to 2-card behavior).
/// - `nc >= 3`: `first[1]` in `split_cuts(n_layers)` (clean KV boundary) and `first[2..nc-1]` in `index_cuts(n_layers)`
///   (zero `ids_` traffic; any cut > 20 replicates only ratio-1 L20 KV + `cand_`, e.g. `14 | 14 | 12` -> `{0, 14, 28}`
///   for 3 stages and `8 | 12 | 12 | 8` -> `{0, 8, 20, 32}` for 4 stages).
/// When `balance` is active, ranks valid candidates by minimax effective stage load (including head and drafter
/// compute weights) and load variance before L1 distance to `wanted`; otherwise minimizes L1 distance to `wanted`.
/// Returns true with `out` populated for the best-ranked cut that satisfies `fits(first)` (strictly respecting
/// VRAM capacity); otherwise sets `out` to the best-ranked valid cut (or empty if none exist) and returns false.
inline bool snap_split_cuts(int n_layers, int nc, const std::vector<int>& wanted,
                            const std::function<bool(const std::vector<int>&)>& fits, std::vector<int>& out,
                            bool allow_l20_rep = true, const SplitStageBalance* balance = nullptr) {
    out.clear();
    if (nc < 2 || nc > kMaxSplitCards || (int) wanted.size() != nc) return false;
    const std::vector<int> kv_c = split_cuts(n_layers);
    const std::vector<int> idx_c = allow_l20_rep ? index_cuts(n_layers) : kv_c;
    if (kv_c.empty() || (int) idx_c.size() < nc - 1) return false;
    std::vector<std::vector<int>> candidates;
    std::vector<int> cur((size_t) nc, 0);
    const std::function<void(int, int)> gen = [&](int k, int min_l) {
        if (k == nc) {
            candidates.push_back(cur);
            return;
        }
        const std::vector<int>& pool = (nc >= 3 && k >= 2) ? idx_c : kv_c;
        for (int b : pool) {
            if (b <= min_l) continue;
            cur[(size_t) k] = b;
            gen(k + 1, b);
        }
    };
    gen(1, 0);
    if (candidates.empty()) return false;
    const auto dist = [&](const std::vector<int>& c) {
        int d = 0;
        for (int k = 1; k < nc; ++k) d += std::abs(c[(size_t) k] - wanted[(size_t) k]);
        return d;
    };
    const auto spread = [&](const std::vector<int>& c) {
        double loads[kMaxSplitCards] = {};
        split_cut_stage_loads(n_layers, nc, c, *balance, loads);
        double mean = 0.0;
        for (int k = 0; k < nc; ++k) mean += loads[k];
        mean /= (double) nc;
        double var = 0.0;
        for (int k = 0; k < nc; ++k) {
            const double diff = loads[k] - mean;
            var += diff * diff;
        }
        return var;
    };
    const bool use_balance = balance != nullptr && balance->active;
    struct RankedCand {
        int64_t bottleneck_q = 0;
        int64_t spread_q = 0;
        int l1_dist = 0;
        std::vector<int> cuts;
    };
    std::vector<RankedCand> ranked;
    ranked.reserve(candidates.size());
    for (auto& c : candidates) {
        RankedCand rc;
        rc.l1_dist = dist(c);
        if (use_balance) {
            rc.bottleneck_q = std::llround(split_cut_stage_loads(n_layers, nc, c, *balance) * 1e6);
            rc.spread_q = std::llround(spread(c) * 1e6);
        }
        rc.cuts = std::move(c);
        ranked.push_back(std::move(rc));
    }
    std::sort(ranked.begin(), ranked.end(), [&](const RankedCand& a, const RankedCand& b) {
        if (use_balance) {
            if (a.bottleneck_q != b.bottleneck_q) return a.bottleneck_q < b.bottleneck_q;
            if (a.spread_q != b.spread_q) return a.spread_q < b.spread_q;
        }
        if (a.l1_dist != b.l1_dist) return a.l1_dist < b.l1_dist;
        return a.cuts < b.cuts;
    });
    for (const auto& rc : ranked) {
        if (fits(rc.cuts)) {
            out = rc.cuts;
            return true;
        }
    }
    out = ranked.front().cuts;
    return false;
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

/// Generalized drafter card selector for `nc` split compute cards (`2 <= nc <= kMaxSplitCards`).
/// For `nc == 2`, delegates directly to `choose_drafter_card()`.
/// For `nc >= 3`, prefers `head = nc - 1` when it fits and keeps all DSpark taps + output.weight local without starving
/// (especially when `stage_layers[head]` is smaller than earlier stages, e.g. `14 | 14 | 12` where `12L + head + draft ~= 14.1L`).
/// When `drafter_on_card` is non-null, candidate `cand` is priced with `drafter_on_card[cand]` (each card's own
/// post-snap DSpark footprint) instead of the scalar `drafter_on_head` / `drafter_on_other` pair.
/// When `card_eligible` is non-null, only cards with `card_eligible[c] == true` are considered for the drafter.
inline int choose_drafter_card_n(int nc, const uint64_t* room, const uint64_t* base_no_drafter,
                                 const uint64_t* expert_slot_bytes, const int* stage_layers,
                                 uint64_t drafter_on_head, uint64_t drafter_on_other, bool same_device,
                                 uint64_t expert_floor = 8, uint64_t max_expert_slots = UINT64_MAX,
                                 const uint64_t* drafter_on_card = nullptr,
                                 const bool* card_eligible = nullptr) {
    if (nc <= 1) return 0;
    const auto card_dsp = [&](int cand) -> uint64_t {
        if (drafter_on_card) return drafter_on_card[cand];
        return cand == nc - 1 ? drafter_on_head : drafter_on_other;
    };
    if (nc == 2) {
        if (card_eligible && !card_eligible[0] && card_eligible[1]) return 1;
        if (card_eligible && !card_eligible[1] && card_eligible[0]) return 0;
        return choose_drafter_card(room, base_no_drafter, expert_slot_bytes, card_dsp(1), card_dsp(0),
                                   same_device, expert_floor, max_expert_slots);
    }
    const int head = nc - 1;
    if (same_device || card_dsp(head) == 0) return head;
    const auto need_on = [&](int cand, int k) -> uint64_t {
        uint64_t b = base_no_drafter[k];
        if (k == cand) b += card_dsp(cand);
        return b;
    };
    const auto fits = [&](int cand) -> bool {
        if (card_eligible && !card_eligible[cand]) return false;
        for (int k = 0; k < nc; ++k)
            if (need_on(cand, k) > room[k]) return false;
        return true;
    };
    const auto min_slots = [&](int cand) -> uint64_t {
        uint64_t least = max_expert_slots;
        for (int k = 0; k < nc; ++k)
            if (expert_slot_bytes[k] > 0) least = std::min(least, (room[k] - need_on(cand, k)) / expert_slot_bytes[k]);
        return least;
    };
    int max_other_layers = 0;
    for (int k = 0; k < head; ++k) max_other_layers = std::max(max_other_layers, stage_layers ? stage_layers[k] : 0);
    const bool head_lighter = stage_layers != nullptr && stage_layers[head] < max_other_layers;
    if (fits(head)) {
        const uint64_t sh = min_slots(head);
        if (head_lighter && sh >= expert_floor) return head;
        int best = head;
        uint64_t best_s = sh;
        for (int c = 0; c < head; ++c) {
            if (!fits(c)) continue;
            const uint64_t sc = min_slots(c);
            if (sc > best_s) {
                best_s = sc;
                best = c;
            }
        }
        return best;
    }
    int best = -1;
    uint64_t best_s = 0;
    for (int c = 0; c < head; ++c) {
        if (!fits(c)) continue;
        const uint64_t sc = min_slots(c);
        if (best < 0 || sc > best_s) {
            best = c;
            best_s = sc;
        }
    }
    return best >= 0 ? best : head;
}

/// Per-tier peer VRAM budgets when an `nc`-card layer split shares one or more peer expert-store GPUs (`gpus[nc..N-1]`).
/// Each peer GPU `p` starts with `peer_free[p]` free bytes (before any split tier opens on it), keeps physical
/// reserve `peer_reserve[p]`, and spends `per_tier_overhead` fixed bytes of PeerExperts / PeerShare buffers for EACH
/// split tier. The remaining usable bytes are partitioned proportionally to `tier_weight[0..nc-1]`
/// (defaulting to equal weights when all weights are zero). Returns each tier's `ExpertTierSpec::peer_max_bytes` cap
/// (`share + peer_reserve[p]`), since each tier subtracts `peer_reserve[p]` from its capped room when sizing slots,
/// fetch scratch, and prefill reserve.
struct SplitPeerBudgets {
    std::vector<uint64_t> cap[kMaxSplitCards];   ///< [split_card][peer_idx]
};

inline SplitPeerBudgets split_peer_budgets_n(const std::vector<uint64_t>& peer_free,
                                             const std::vector<uint64_t>& peer_reserve,
                                             uint64_t per_tier_overhead,
                                             int nc, const uint64_t* tier_weight) {
    SplitPeerBudgets out;
    const int n_cards = std::clamp(nc, 1, kMaxSplitCards);
    const size_t np = peer_free.size();
    for (int c = 0; c < n_cards; ++c) out.cap[c].assign(np, 0);
    if (np == 0) return out;
    uint64_t wsum = 0;
    uint64_t w[kMaxSplitCards] = {};
    for (int c = 0; c < n_cards; ++c) {
        w[c] = tier_weight ? tier_weight[c] : 0;
        wsum += w[c];
    }
    if (wsum == 0) {
        for (int c = 0; c < n_cards; ++c) w[c] = 1;
        wsum = (uint64_t) n_cards;
    }
    for (size_t p = 0; p < np; ++p) {
        const uint64_t res = p < peer_reserve.size() ? peer_reserve[p] : 0;
        const uint64_t fixed = res + (uint64_t) n_cards * per_tier_overhead;
        if (peer_free[p] <= fixed) continue;
        const uint64_t usable = peer_free[p] - fixed;
        uint64_t used = 0;
        for (int c = 0; c < n_cards; ++c) {
            const uint64_t share =
                (c + 1 == n_cards)
                    ? (usable - used)
                    : std::min<uint64_t>(usable - used, (uint64_t) ((double) usable * ((double) w[c] / (double) wsum)));
            used += share;
            out.cap[c][p] = share + res;
        }
    }
    return out;
}

inline SplitPeerBudgets split_peer_budgets(const std::vector<uint64_t>& peer_free,
                                           const std::vector<uint64_t>& peer_reserve,
                                           uint64_t per_tier_overhead,
                                           const uint64_t tier_weight[2]) {
    return split_peer_budgets_n(peer_free, peer_reserve, per_tier_overhead, 2, tier_weight);
}

/// Sums each layer's mean routed-expert blob size onto its split card for `choose_drafter_card`.
inline void mean_expert_slot_bytes(const std::vector<uint64_t>& layer_avg_blob, int cut, uint64_t out[2]) {
    out[0] = 0;
    out[1] = 0;
    for (int l = 0; l < (int) layer_avg_blob.size(); ++l) out[l >= cut] += layer_avg_blob[(size_t) l];
}

/// Sums each layer's mean routed-expert blob size onto each of `first.size()` split cards.
inline void mean_expert_slot_bytes_n(const std::vector<uint64_t>& layer_avg_blob, const std::vector<int>& first,
                                     std::vector<uint64_t>& out) {
    const size_t nc = first.size();
    out.assign(nc, 0);
    const int n_layers = (int) layer_avg_blob.size();
    for (size_t c = 0; c < nc; ++c) {
        const int lo = first[c];
        const int hi = c + 1 < nc ? first[c + 1] : n_layers;
        for (int l = std::max(0, lo); l < std::min(hi, n_layers); ++l) out[c] += layer_avg_blob[(size_t) l];
    }
}

/// Device bytes of the compressed latents and index keys of every kv-source layer at `positions`.
inline uint64_t cache_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f) {
    uint64_t b = 0;
    for (int r : ratios)
        if (r > 0) b += cache_rows(positions, r) * (latent_row_bytes(f) + index_row_bytes(f));
    return b;
}

/// FP16-partial sparse MQA workspace capacity (`mws_cap` rows passed to `sparse_mqa_workspace_floats`).
/// FP16 TC partials take 258 floats/chunk vs 514 for FP32, so half-sized `mws_cap` covers up to 2x rows per launch
/// (min 5 covers all kMaxT = 8 solo rows in one pass; max 16 halves 32-row batch workspace from 40.2 MiB to 20.1 MiB).
inline int mws_cap_rows(int batch_rows) { return std::clamp((batch_rows + 1) / 2, kDecodeTokens / 2 + 1, 16); }

/// Per-bank PCIe fetch-scratch slot count for DeepSeek-V4.1. Multi-GPU and standard PCIe hosts keep the 80 MiB
/// ([6, 12]) baseline; single-GPU high-bandwidth PCIe (< 64 GiB VRAM) uses 96 MiB/bank ([7, 14], strictly above
/// baseline); single-GPU high-VRAM (>= 64 GiB) high-bandwidth PCIe scales to 180 MiB/bank ([12, 14] slots) so
/// wide miss bursts complete in one scratch bank without two-chunk bank serialization.
inline int fetch_scratch_slots(uint64_t max_blob_bytes, bool single_gpu, double link_bytes,
                               uint64_t vram_bytes = 0) {
    if (max_blob_bytes == 0) return 0;
    const int base = (int) std::clamp<uint64_t>((80ull << 20) / max_blob_bytes, 6ull, 12ull);
    if (!single_gpu || link_bytes < 40.0e9) return base;
    if (vram_bytes >= (64ull << 30)) {
        const int wide = (int) std::clamp<uint64_t>((180ull << 20) / max_blob_bytes, 12ull, 14ull);
        return std::max(wide, base + 1);
    }
    const int fast = (int) std::clamp<uint64_t>((96ull << 20) / max_blob_bytes, 7ull, 14ull);
    return std::max(fast, base + 1);
}

/// Device bytes of the decode indexer's score workspace at `positions` (full Fp16 layout).
inline uint64_t workspace_bytes(int64_t positions) { return (uint64_t) kDecodeTokens * ((uint64_t) positions + 1) * 9; }

/// Device bytes of the decode indexer's score workspace at `positions` for `f`: Fp8 tiles rows inside a <= 16 MiB
/// workspace (at least one full row at any context); Fp16 retains the full un-tiled layout.
inline uint64_t workspace_bytes(int64_t positions, CacheFormat f) {
    const uint64_t full = workspace_bytes(positions);
    if (f == CacheFormat::Fp16) return full;
    const uint64_t n_comp = (uint64_t) std::max<int64_t>(positions, 0) + 1;
    const uint64_t n_blk = (n_comp + 7) / 8;
    const uint64_t one_row = ((n_comp * 4 + 255) & ~255ull) + ((n_blk * 4 + 255) & ~255ull) + 98560ull;
    constexpr uint64_t kFp8Budget = 16ull << 20;
    const uint64_t rows = std::clamp<uint64_t>((kFp8Budget - 256) / std::max<uint64_t>(one_row, 1), 1, (uint64_t) kDecodeTokens);
    return std::min(full, rows * one_row + 256);
}

/// Everything that grows with the context.
inline uint64_t context_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f) {
    return cache_bytes(positions, ratios, f) + workspace_bytes(positions, f);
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
