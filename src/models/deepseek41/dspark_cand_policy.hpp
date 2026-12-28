// src/models/deepseek41/dspark_cand_policy.hpp - pure-C++ constants and helpers for candidate-scoped DSpark Markov
// dispatch and P2P feature-tap coalescing. Free of CUDA so CPU unit tests verify the predicates directly.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

/// Maximum exact-rescored candidates stored per column for candidate-scoped DSpark Markov bias and sampling.
/// Columns with 0 or > kDsparkCandCap rescored rows fall back on-GPU to full-vocab Markov + sample/argmax.
inline constexpr int kDsparkCandCap = 4096;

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

/// 2-of-32 adaptive draft vocabulary prefixing constants: most English and code BPE merges live in the leading
/// `kDsparkVocabPrefix` rows; switching back to the full vocabulary once `kDsparkVocabMissLimit` non-delimiter tokens
/// in the trailing `kDsparkVocabWindow` tokens fall at or above the prefix keeps multilingual acceptance intact.
/// The main verifier always scores the full vocabulary (100% lossless).
inline constexpr int kDsparkVocabPrefix = 98304;
inline constexpr int kDsparkVocabWindow = 32;
inline constexpr int kDsparkVocabMissLimit = 2;
inline constexpr int kDsparkSpecialTokenStart = 128000;

/// True when `token` is a chat/control delimiter carrying no language information for the 2-of-32 prefix rule.
inline constexpr bool dspark_is_vocab_delimiter(int32_t token, int32_t mask_id, int n_vocab) {
    if (token < 0 || token == mask_id || token >= n_vocab) return true;
    return n_vocab > kDsparkSpecialTokenStart && token >= kDsparkSpecialTokenStart;
}

/// True when the active DSpark head path stores rows independently in row-major order and can score a leading
/// `[0, n_out)` vocabulary prefix in place without re-packing weights. External 2-bit proxies (`q6k_vhead` /
/// `q80_vhead`) pack scales after all `V` rows of levels and must keep full `V`.
inline constexpr bool dspark_head_supports_vocab_prefix(bool use_q80p_vhead, bool use_ext_vhead) {
    return use_q80p_vhead || !use_ext_vhead;
}

/// Per-window fixed-size ring tracking the trailing `kDsparkVocabWindow` tokens for the 2-of-32 prefix rule.
struct DsparkVocabTracker {
    static constexpr int kMaxDraftSave = 8;

    struct Entry {
        int64_t pos = -1;
        int32_t token = -1;
    };

    Entry hist[kDsparkVocabWindow] = {};
    int count = 0;
    int64_t last_draft_pos = -1;
    int last_draft_n = 0;
    int32_t last_draft_toks[kMaxDraftSave] = {};

    void reset() {
        count = 0;
        last_draft_pos = -1;
        last_draft_n = 0;
    }

    void forget_from(int64_t pos) {
        int dst = 0;
        for (int i = 0; i < count; ++i) {
            if (hist[i].pos < pos) hist[dst++] = hist[i];
        }
        count = dst;
        if (last_draft_pos >= pos) {
            last_draft_pos = -1;
            last_draft_n = 0;
        }
    }

    void push(int64_t pos, int32_t token) {
        if (count > 0 && hist[count - 1].pos >= pos) forget_from(pos);
        if (count == kDsparkVocabWindow) {
            for (int i = 1; i < kDsparkVocabWindow; ++i) hist[i - 1] = hist[i];
            --count;
        }
        hist[count++] = Entry{pos, token};
    }

    /// Record the next draft block's anchor token at `pos`, also capturing any contiguously accepted draft tokens
    /// from the immediately preceding block on this window.
    void observe_anchor(int64_t pos, int32_t anchor) {
        if (last_draft_n > 0 && pos > last_draft_pos && pos <= last_draft_pos + last_draft_n + 1) {
            const int accepted = (int) (pos - last_draft_pos) - 1;
            for (int i = 0; i < accepted && i < last_draft_n; ++i)
                push(last_draft_pos + 1 + i, last_draft_toks[i]);
        }
        last_draft_pos = -1;
        last_draft_n = 0;
        push(pos, anchor);
    }

    void note_draft(int64_t pos, const int32_t* tokens, int n) {
        last_draft_pos = pos;
        last_draft_n = (tokens && n > 0) ? (n < kMaxDraftSave ? n : kMaxDraftSave) : 0;
        for (int i = 0; i < last_draft_n; ++i) last_draft_toks[i] = tokens[i];
    }

    /// Return `kDsparkVocabPrefix` when fewer than `kDsparkVocabMissLimit` non-delimiter tokens in the trailing window
    /// fall at or above `kDsparkVocabPrefix`, else full `n_vocab`.
    int head_vocab(int n_vocab, int32_t mask_id) const {
        if (n_vocab <= kDsparkVocabPrefix) return n_vocab;
        int misses = 0;
        for (int i = count - 1; i >= 0; --i) {
            const int32_t tok = hist[i].token;
            if (dspark_is_vocab_delimiter(tok, mask_id, n_vocab)) continue;
            if (tok >= kDsparkVocabPrefix && ++misses >= kDsparkVocabMissLimit) return n_vocab;
        }
        return kDsparkVocabPrefix;
    }
};

}  // namespace basalt::models::deepseek41
