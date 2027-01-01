// src/models/deepseek41/prefill_joined_plan.hpp - pure MoE prefill scheduling planners:
// 1. Readiness-tier + ascending row-count expert sorting (VRAM -> pinned RAM -> peer -> file, tight MMQ max_rows).
// 2. Joined-chunk MoE prefill planning (2+ sequential attention sub-chunks reusing compact AttnBatch VRAM,
//    joined into 1 wider MoE FFN sweep to double M/expert without extra fixed attention VRAM).
// Free of CUDA so CPU unit tests drive every rule directly.
#pragma once

#include "models/deepseek41/prefill_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

// ---- 1. Readiness-tier + ascending row-count expert sorting (mmq_resident_sort) ----

enum class ExpertReadinessTier : uint8_t {
    Vram = 0,
    PinnedRam = 1,
    Peer = 2,
    File = 3,
};

inline ExpertReadinessTier expert_readiness_tier(bool on_dev, bool on_pinned, bool on_peer = false) {
    if (on_dev) return ExpertReadinessTier::Vram;
    if (on_pinned) return ExpertReadinessTier::PinnedRam;
    if (on_peer) return ExpertReadinessTier::Peer;
    return ExpertReadinessTier::File;
}

/// Sorts active routed expert IDs in-place by readiness tier (VRAM -> pinned RAM -> peer -> file), then ascending
/// token-row count within each tier so MMQ launch groups keep `max_rows` tight, breaking ties by expert ID.
template <class TierFn, class RowsFn>
inline void sort_prefill_experts_by_readiness(std::vector<int>& used, TierFn&& tier_of, RowsFn&& rows_of) {
    if (used.size() <= 1) return;
    std::sort(used.begin(), used.end(), [&](int a, int b) {
        const auto ta = static_cast<uint8_t>(tier_of(a));
        const auto tb = static_cast<uint8_t>(tier_of(b));
        if (ta != tb) return ta < tb;
        const int64_t ra = rows_of(a);
        const int64_t rb = rows_of(b);
        if (ra != rb) return ra < rb;
        return a < b;
    });
}

// ---- 2. Joined-chunk MoE prefill ----

/// One attention sub-chunk inside a joined MoE prefill chunk.
struct JoinedSubChunk {
    int offset = 0;   ///< starting token index inside the active joined chunk [0, total_tokens)
    int tokens = 0;   ///< number of tokens in this attention sub-chunk (<= attn_cap)
};

/// Splits `total_tokens` into balanced sequential attention sub-chunks of at most `attn_cap` tokens
/// (splitting two-sub-chunk tails evenly via `even_tail_chunk` so both sub-chunks saturate dense MMQ/MQA).
inline std::vector<JoinedSubChunk> plan_joined_moe_chunks(int total_tokens, int attn_cap, int align = 128) {
    std::vector<JoinedSubChunk> out;
    if (total_tokens <= 0 || attn_cap <= 0) return out;
    for (int off = 0; off < total_tokens;) {
        const int step = even_tail_chunk(total_tokens - off, attn_cap, align);
        if (step <= 0) break;
        out.push_back({off, step});
        off += step;
    }
    return out;
}

/// Fixed workspace bytes when AttnBatch fixed scratch (`sub_`, `index_budget_`) is sized for `attn_cap`
/// while MoE FFN and layer scratch hold `moe_cap` joined tokens (`attn_cap <= moe_cap`).
inline uint64_t joined_fixed_bytes(const Dims& d, int moe_cap, int attn_cap) {
    const int eff_attn = (attn_cap > 0 && attn_cap < moe_cap) ? attn_cap : moe_cap;
    const uint64_t full_fixed = fixed_bytes(d, moe_cap);
    const uint64_t full_attn = attn_fixed_for_chunk(d.attn_fixed_bytes, moe_cap);
    const uint64_t compact_attn = attn_fixed_for_chunk(d.attn_fixed_bytes, eff_attn);
    return full_fixed >= full_attn ? (full_fixed - full_attn + compact_attn) : full_fixed;
}

/// Total device workspace bytes (excluding optional MMQ read-ahead ring) for a joined chunk (`moe_cap`, `attn_cap`).
inline uint64_t joined_workspace_bytes(const Dims& d, int moe_cap, int attn_cap) {
    return joined_fixed_bytes(d, moe_cap, attn_cap) + per_token_bytes(d) * (uint64_t) moe_cap;
}

/// Total device bytes (workspace + MMQ read-ahead ring if applicable) for a joined chunk on a prompt of `tokens`.
inline uint64_t joined_chunk_bytes(const Dims& d, int moe_cap, int attn_cap, int tokens) {
    const int64_t pairs = (int64_t) (moe_cap < tokens ? moe_cap : tokens) * d.n_used;
    return joined_workspace_bytes(d, moe_cap, attn_cap) +
           (d.stq_dq_bytes == 0 && pairs >= kAheadPairs ? ahead_bytes(d) : 0);
}

struct JoinedWorkspacePlan {
    int moe_cap = 0;    ///< joined MoE chunk capacity (tokens per MoE FFN sweep); 0 if joined upgrade does not apply
    int attn_cap = 0;   ///< compact AttnBatch sub-chunk cap (< moe_cap when joined)
    bool joined = false;
};

/// Evaluates whether reusing a compact `AttnBatch` (`attn_cap <= kAttnBatchShortSub`) across 2+ sequential
/// attention sub-chunks lets a VRAM-constrained prompt upgrade its MoE chunk capacity strictly above `base_chunk`
/// (up to `target_chunk(tokens, max_chunk, min_chunk)`), doubling M/expert without increasing fixed attention VRAM.
/// Returns `joined = false` whenever `base_chunk` already reaches the target chunk or joined workspaces do not fit.
inline JoinedWorkspacePlan plan_joined_moe_workspace(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens,
                                                     int base_chunk, int max_chunk = kMaxChunk,
                                                     int min_chunk = kMinChunk) {
    JoinedWorkspacePlan out;
    if (tokens <= 0 || max_chunk < min_chunk || min_chunk <= 0) return out;
    const int want = target_chunk(tokens, max_chunk, min_chunk);
    if (base_chunk >= want) return out;
    if (d.attn_fixed_bytes <= kAttnIndexBudget) return out;
    const int floor_moe = std::max(min_chunk, base_chunk > 0 ? base_chunk * 2 : min_chunk);
    const int attn_cands[2] = {kAttnBatchShortSub, kMinChunk};
    for (int c = want; c >= floor_moe; c /= 2) {
        for (int attn_cap : attn_cands) {
            if (attn_cap <= 0 || attn_cap >= c) continue;
            if (joined_fixed_bytes(d, c, attn_cap) >= fixed_bytes(d, c)) continue;
            if (joined_chunk_bytes(d, c, attn_cap, tokens) + margin <= free_bytes) {
                out.moe_cap = c;
                out.attn_cap = attn_cap;
                out.joined = true;
                return out;
            }
        }
    }
    return out;
}

}  // namespace basalt::models::deepseek41::prefillp
