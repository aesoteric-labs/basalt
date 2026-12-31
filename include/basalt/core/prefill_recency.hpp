// include/basalt/core/prefill_recency.hpp - exponential prompt-end recency weighting (pe128) for prefill routing histograms.
// Free of CUDA so CPU unit tests and every model's prefill path share one implementation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core::policy {

/// Half-life in prompt tokens for prompt-end recency weighting (2^{-(T - 1 - t) / 128}).
constexpr double kPrefillRecencyHalfLife = 128.0;

/// Minimum retained histogram weight; smaller stale residuals flush to 0.0f so ancient tokens cannot pollute warm swaps.
constexpr float kPrefillRecencyFloor = 1e-6f;

/// Distance horizon in tokens (32 half-lives: 2^{-32} ~= 2.3e-10) beyond which even a saturated expert decays below floor.
constexpr int64_t kPrefillRecencyHorizon = 4096;

/// Exponential prompt-end recency weight 2^{-dist / 128} for a token `dist = (T - 1 - t)` positions before the
/// end of the prompt. Returns 1.0f for dist <= 0 and 0.0f past `kPrefillRecencyHorizon`.
inline float prefill_recency_weight(int64_t dist) {
    if (dist <= 0) return 1.0f;
    if (dist >= kPrefillRecencyHorizon) return 0.0f;
    return static_cast<float>(std::exp2(-static_cast<double>(dist) / kPrefillRecencyHalfLife));
}

/// Decays an existing per-layer histogram row `row[0..n_expert)` forward across `n_tokens` newly processed tokens
/// by multiplying by 2^{-n_tokens / 128}, flushing entries below `kPrefillRecencyFloor` to 0.0f.
/// Memoryless composition guarantees that multi-chunk prompts match a single full-prompt pass.
inline void decay_pe128_hist_row(float* row, int n_expert, int n_tokens) {
    if (!row || n_expert <= 0 || n_tokens <= 0) return;
    if (n_tokens >= kPrefillRecencyHorizon) {
        for (int e = 0; e < n_expert; ++e) row[e] = 0.0f;
        return;
    }
    const double factor = std::exp2(-static_cast<double>(n_tokens) / kPrefillRecencyHalfLife);
    for (int e = 0; e < n_expert; ++e) {
        const float v = static_cast<float>(static_cast<double>(row[e]) * factor);
        row[e] = (std::isfinite(v) && v >= kPrefillRecencyFloor) ? v : 0.0f;
    }
}

/// Accumulates one layer's routed `(token, slot)` pairs (`pair = t * k + slot`, `0 <= t < n_tokens`) into
/// `row[0..n_expert)` with exponential prompt-end recency decay 2^{-(n_tokens - 1 - t) / 128}:
/// first decays prior chunks' weights in `row` by 2^{-n_tokens / 128}, then adds each active token's weight.
inline void accumulate_pe128_hist_row(float* row, int n_expert, int n_tokens, int k,
                                      const std::vector<std::vector<int32_t>>& by) {
    if (!row || n_expert <= 0 || n_tokens <= 0 || k <= 0) return;
    decay_pe128_hist_row(row, n_expert, n_tokens);
    const int active_start =
        n_tokens > (int) kPrefillRecencyHorizon ? (n_tokens - (int) kPrefillRecencyHorizon) : 0;
    const int active_len = n_tokens - active_start;
    std::vector<double> tok_w((size_t) active_len, 0.0);
    const double step = std::exp2(-1.0 / kPrefillRecencyHalfLife);
    double w = 1.0;
    for (int i = active_len - 1; i >= 0; --i) {
        tok_w[(size_t) i] = w;
        w *= step;
    }
    const size_t ne = std::min<size_t>((size_t) n_expert, by.size());
    for (size_t e = 0; e < ne; ++e) {
        double sum = 0.0;
        for (int32_t pair : by[e]) {
            if (pair < 0) continue;
            const int t = pair / k;
            if (t >= active_start && t < n_tokens) sum += tok_w[(size_t) (t - active_start)];
        }
        if (sum > 0.0) {
            const float v = static_cast<float>(static_cast<double>(row[e]) + sum);
            row[e] = (std::isfinite(v) && v >= kPrefillRecencyFloor) ? v : 0.0f;
        }
    }
}

/// Multi-segment variant of `accumulate_pe128_hist_row` for coalesced multi-prompt batches where `seg_lens[0..n_segs)`
/// are packed contiguously into `[0, sum seg_lens)`: each token decays relative to its own segment's end so every
/// prompt entering decode keeps weight 1.0 at its own end token rather than crushing earlier prompts in the batch.
inline void accumulate_pe128_hist_segments(float* row, int n_expert, int n_tokens, int k,
                                           const std::vector<std::vector<int32_t>>& by, const int* seg_lens,
                                           int n_segs) {
    if (!row || n_expert <= 0 || n_tokens <= 0 || k <= 0) return;
    if (!seg_lens || n_segs <= 1) {
        accumulate_pe128_hist_row(row, n_expert, n_tokens, k, by);
        return;
    }
    int total = 0, max_seg = 0;
    for (int s = 0; s < n_segs; ++s) {
        if (seg_lens[s] < 0) continue;
        total += seg_lens[s];
        max_seg = std::max(max_seg, seg_lens[s]);
    }
    if (total != n_tokens || max_seg <= 0) {
        accumulate_pe128_hist_row(row, n_expert, n_tokens, k, by);
        return;
    }
    decay_pe128_hist_row(row, n_expert, max_seg);
    std::vector<double> tok_w((size_t) n_tokens, 0.0);
    const double step = std::exp2(-1.0 / kPrefillRecencyHalfLife);
    int base = 0;
    for (int s = 0; s < n_segs; ++s) {
        const int len = seg_lens[s];
        if (len <= 0) continue;
        const int active_start = len > (int) kPrefillRecencyHorizon ? (len - (int) kPrefillRecencyHorizon) : 0;
        double w = 1.0;
        for (int i = len - 1; i >= active_start; --i) {
            tok_w[(size_t) (base + i)] = w;
            w *= step;
        }
        base += len;
    }
    const size_t ne = std::min<size_t>((size_t) n_expert, by.size());
    for (size_t e = 0; e < ne; ++e) {
        double sum = 0.0;
        for (int32_t pair : by[e]) {
            if (pair < 0) continue;
            const int t = pair / k;
            if (t >= 0 && t < n_tokens) sum += tok_w[(size_t) t];
        }
        if (sum > 0.0) {
            const float v = static_cast<float>(static_cast<double>(row[e]) + sum);
            row[e] = (std::isfinite(v) && v >= kPrefillRecencyFloor) ? v : 0.0f;
        }
    }
}

}  // namespace basalt::core::policy
