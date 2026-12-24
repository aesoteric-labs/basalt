// src/models/deepseek41/dspark_cand_policy.hpp - pure-C++ constants and helpers for candidate-scoped DSpark Markov
// dispatch and P2P feature-tap coalescing. Free of CUDA so CPU unit tests verify the predicates directly.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

/// Maximum exact-rescored candidates stored per column for candidate-scoped DSpark Markov bias and sampling.
/// Columns with 0 or > kDsparkCandCap rescored rows fall back on-GPU to full-vocab Markov + sample/argmax.
inline constexpr int kDsparkCandCap = 1024;

/// True when a column's candidate count cannot use the compact candidate buffer (empty or overflowed `cap`).
inline constexpr bool dspark_cand_overflowed(uint32_t count, int cap) {
    return count == 0u || cap <= 0 || count > (uint32_t) cap;
}

/// Contiguous range `[slot0, slot0 + count)` of DSpark feature slots resident on the same split compute card.
struct TapSpan {
    int card = -1;
    size_t slot0 = 0;
    size_t count = 0;
};

/// Coalesces adjacent feature slots belonging to the same compute card so P2P feature transfers issue one
/// contiguous copy per card per row instead of one copy per target layer.
template <class CardOfFn>
inline size_t coalesce_tap_spans(const int* feat_layers, size_t n_slots, CardOfFn&& card_of, TapSpan* out,
                                 size_t max_out) {
    size_t n_out = 0;
    for (size_t sl = 0; sl < n_slots; ) {
        if (feat_layers[sl] < 0) {
            ++sl;
            continue;
        }
        const int c = card_of(feat_layers[sl]);
        size_t sl_end = sl + 1;
        while (sl_end < n_slots && feat_layers[sl_end] >= 0 && card_of(feat_layers[sl_end]) == c) ++sl_end;
        if (n_out < max_out) out[n_out] = TapSpan{c, sl, sl_end - sl};
        ++n_out;
        sl = sl_end;
    }
    return n_out;
}

/// True when every target feature layer can reach the drafter card directly on GPU (already on `drafter_card`,
/// same physical CUDA device, or bidirectional P2P peer access enabled between the tap card and `drafter_card`).
template <class CardOfFn, class CardDevFn, class PeerFn>
inline bool can_p2p_tap_cards(int drafter_card, int drafter_dev, const int* feat_layers, size_t n_slots,
                              CardOfFn&& card_of, CardDevFn&& card_dev, PeerFn&& peer_pair) {
    if (drafter_card < 0 || drafter_dev < 0 || card_dev(drafter_card) != drafter_dev) return false;
    for (size_t sl = 0; sl < n_slots; ++sl) {
        if (feat_layers[sl] < 0) continue;
        const int c = card_of(feat_layers[sl]);
        if (c == drafter_card) continue;
        if (card_dev(c) == drafter_dev) continue;
        if (!(peer_pair(c, drafter_card) && peer_pair(drafter_card, c))) return false;
    }
    return true;
}

/// True when entering split-pipeline `stage` on `drafter_card` can overlap P2P gathering of all
/// remote feature-tap spans (every remote tap card `c != drafter_card` is an upstream stage `c < stage`
/// that has already finished writing its taps).
inline bool can_overlap_remote_tap_gather(int stage, int drafter_card, const TapSpan* spans, size_t n_spans) {
    if (stage != drafter_card || n_spans == 0) return false;
    bool has_remote = false;
    for (size_t i = 0; i < n_spans; ++i) {
        if (spans[i].card == drafter_card) continue;
        if (spans[i].card < 0 || spans[i].card >= stage) return false;
        has_remote = true;
    }
    return has_remote;
}

}  // namespace basalt::models::deepseek41
