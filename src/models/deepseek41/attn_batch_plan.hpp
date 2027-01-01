// src/models/deepseek41/attn_batch_plan.hpp - pure-CPU planners for batched prefill attention:
// deferred full-chunk wo_b projection, stride-8 exact shortlist indexer workspace budgeting, and
// per-layer solo decoder suffix pruning / final-layer KV-only eligibility. Free of CUDA so CPU
// unit tests drive every invariant directly.
#pragma once

#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

// ---- 1. Deferred full-chunk wo_b planning ---------------------------------------------------------------------

constexpr uint64_t kWoBDeferHeadroom = 1ull << 30;     // 1 GiB free VRAM left untouched after optional oa_defer_ alloc
constexpr size_t kWoBRowBytes = (size_t) kAttnGroups * kAttnOutRank * sizeof(float);   // 32 KiB per token

enum class WoBScratch {
    PerSlab,    // write oa_ [sub, 8192] and run wo_b inside each sub-chunk slab
    AliasIws,   // accumulate [B, 8192] across slabs in idle indexer workspace iws_ (non-indexer layers, 0 extra VRAM)
    Dedicated,  // accumulate [B, 8192] across slabs in optional oa_defer_ buffer
};

struct WoBDeferPlan {
    int batch_rows = 0;   // tokens accumulated before one wo_b GEMM (<= T)
    WoBScratch scratch = WoBScratch::PerSlab;
};

/// Largest multiple of `sub` in `[2 * sub, min(cap, xq_cap)]` (or `min(cap, xq_cap)` when it fits) whose FP32
/// `[rows, 8192]` accumulation buffer leaves at least `headroom` free VRAM. Returns 0 when per-slab / iws-alias
/// should be used instead of allocating a dedicated buffer.
inline int plan_wob_defer_alloc_rows(int cap, int sub, int xq_cap, uint64_t free_bytes,
                                     uint64_t headroom = kWoBDeferHeadroom) {
    const int limit = std::min(cap, xq_cap);
    if (sub <= 0 || limit <= sub || free_bytes <= headroom) return 0;
    const uint64_t avail = free_bytes - headroom;
    const int max_fit = (int) std::min<uint64_t>((uint64_t) limit, avail / (uint64_t) kWoBRowBytes);
    if (max_fit <= sub) return 0;
    if (max_fit >= limit) return limit;
    const int aligned = (max_fit / sub) * sub;
    return aligned > sub ? aligned : 0;
}

/// Selects how many tokens `batch_rows` of a `T`-token layer call accumulate `wo_a` output before running one
/// deferred `wo_b` projection, and which scratch buffer backs the accumulation.
/// Non-indexer layers (`!uses_indexer`) may alias the idle `iws_` buffer for zero-VRAM deferral; indexer layers
/// require `oa_defer_cap > sub` and fall back cleanly to `PerSlab` when VRAM is tight.
inline WoBDeferPlan plan_wob_defer(int T, int sub, bool uses_indexer, int oa_defer_cap, int iws_wob_cap,
                                   int xq_wob_cap) {
    WoBDeferPlan out;
    if (T <= 0 || sub <= 0) return out;
    if (T <= sub || xq_wob_cap <= sub) {
        out.batch_rows = std::min(T, sub);
        out.scratch = WoBScratch::PerSlab;
        return out;
    }
    const int cap_t = std::min(T, xq_wob_cap);
    const int ded_rows = oa_defer_cap > sub ? std::min(cap_t, oa_defer_cap) : 0;
    const int iws_rows = (!uses_indexer && iws_wob_cap > sub) ? std::min(cap_t, iws_wob_cap) : 0;
    if (ded_rows <= sub && iws_rows <= sub) {
        out.batch_rows = sub;
        out.scratch = WoBScratch::PerSlab;
        return out;
    }
    if (ded_rows >= iws_rows) {
        out.batch_rows = ded_rows;
        out.scratch = WoBScratch::Dedicated;
    } else {
        out.batch_rows = iws_rows;
        out.scratch = WoBScratch::AliasIws;
    }
    return out;
}

// ---- 2. Stride-8 exact shortlist indexer invariants (pure-CPU reference) --------------------------------------

/// Order-preserving float -> uint32 mapping matching `attn_index_topk.cuh::order_key`, canonicalizing -0.0f/+0.0f.
inline uint32_t idx_order_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) == 0u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct ShortlistRefResult {
    std::vector<int32_t> ids;   // top-K row indices ascending (ties broken to lower index)
    uint32_t tau_ord = 0;       // stride-8 sampled-bound threshold
    int shortlisted = 0;        // rows passing ord >= tau_ord
    bool overflowed = false;    // true when shortlisted > shortlist_cap (exact dense fallback used)
};

/// Pure-CPU reference implementation of the exact two-stage stride-S coarse-filtered shortlist algorithm used by
/// `attn_index_shortlist.cuh`, including exact tie-breaking and overflow fallback.
inline ShortlistRefResult shortlist_select_ref(const std::vector<float>& scores, int nv, int K,
                                               int stride = kIdxShortlistStride,
                                               int shortlist_cap = kIdxShortlistCap) {
    ShortlistRefResult res;
    if (nv <= 0 || K <= 0 || stride < 1) return res;
    const int n = std::min<int>(nv, (int) scores.size());

    // Stage 1: stride-S subsample -> exact K-th largest order_key threshold tau_ord (0 if < K finite samples).
    std::vector<uint32_t> coarse;
    coarse.reserve((size_t) ((n + stride - 1) / stride));
    for (int j = 0; j < n; j += stride) {
        if (scores[(size_t) j] > -std::numeric_limits<float>::infinity())
            coarse.push_back(idx_order_key(scores[(size_t) j]));
    }
    if ((int) coarse.size() >= K) {
        std::nth_element(coarse.begin(), coarse.begin() + (K - 1), coarse.end(), std::greater<uint32_t>());
        res.tau_ord = coarse[(size_t) (K - 1)];
    } else {
        res.tau_ord = 0u;
    }

    // Stage 2: emit all finite rows with order_key(score) >= tau_ord into compact shortlist (track overflow).
    struct Cand {
        uint32_t key;
        int32_t id;
    };
    std::vector<Cand> cands;
    cands.reserve((size_t) std::min(n, shortlist_cap));
    for (int j = 0; j < n; ++j) {
        const float v = scores[(size_t) j];
        if (!(v > -std::numeric_limits<float>::infinity())) continue;
        const uint32_t k = idx_order_key(v);
        if (k >= res.tau_ord) {
            ++res.shortlisted;
            if ((int) cands.size() < shortlist_cap) cands.push_back({k, j});
            else res.overflowed = true;
        }
    }

    // Stage 3: if overflowed, fall back to exact dense scan over all [0..n).
    if (res.overflowed) {
        cands.clear();
        cands.reserve((size_t) n);
        for (int j = 0; j < n; ++j) {
            const float v = scores[(size_t) j];
            if (v > -std::numeric_limits<float>::infinity()) cands.push_back({idx_order_key(v), j});
        }
    }

    auto better = [](const Cand& a, const Cand& b) { return a.key != b.key ? a.key > b.key : a.id < b.id; };
    const int take = std::min<int>(K, (int) cands.size());
    if (take > 0) {
        if ((int) cands.size() > take) std::nth_element(cands.begin(), cands.begin() + take, cands.end(), better);
        res.ids.resize((size_t) take);
        for (int i = 0; i < take; ++i) res.ids[(size_t) i] = cands[(size_t) i].id;
        std::sort(res.ids.begin(), res.ids.end());
    }
    return res;
}

/// Exact dense top-K reference (highest finite score, ties to lower index, returned sorted ascending by index).
inline std::vector<int32_t> dense_topk_ref(const std::vector<float>& scores, int nv, int K) {
    struct Cand {
        uint32_t key;
        int32_t id;
    };
    const int n = std::min<int>(std::max(0, nv), (int) scores.size());
    std::vector<Cand> cands;
    cands.reserve((size_t) n);
    for (int j = 0; j < n; ++j) {
        const float v = scores[(size_t) j];
        if (v > -std::numeric_limits<float>::infinity()) cands.push_back({idx_order_key(v), j});
    }
    auto better = [](const Cand& a, const Cand& b) { return a.key != b.key ? a.key > b.key : a.id < b.id; };
    const int take = std::min<int>(std::max(0, K), (int) cands.size());
    std::vector<int32_t> ids((size_t) take);
    if (take > 0) {
        if ((int) cands.size() > take) std::nth_element(cands.begin(), cands.begin() + take, cands.end(), better);
        for (int i = 0; i < take; ++i) ids[(size_t) i] = cands[(size_t) i].id;
        std::sort(ids.begin(), ids.end());
    }
    return ids;
}

}  // namespace basalt::models::deepseek41::prefillp
