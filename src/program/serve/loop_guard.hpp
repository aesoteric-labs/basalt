// src/program/serve/loop_guard.hpp - host-side logit NaN/Inf guard and high-threshold degenerate repetition detector.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace basalt::program::serve {

struct LogitGuardResult {
    size_t nonfinite = 0;        ///< count of NaN or +Inf logits sanitized to -Inf
    bool all_nonfinite = false;  ///< true when no finite logit remained in the row
};

/// Replaces NaN and +Inf entries with -Inf while preserving legitimate -Inf masks.
/// Reports whether any NaN/+Inf entries were sanitized and whether zero finite logits remain.
inline LogitGuardResult sanitize_logits(float* logits, size_t n) {
    LogitGuardResult r;
    if (logits == nullptr || n == 0) {
        r.all_nonfinite = true;
        return r;
    }
    const float ninf = -std::numeric_limits<float>::infinity();
    size_t finite_count = 0;
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (std::isfinite(v)) {
            ++finite_count;
        } else if (std::isnan(v) || v > 0.0f) {
            logits[i] = ninf;
            ++r.nonfinite;
        }
    }
    r.all_nonfinite = (finite_count == 0);
    return r;
}

/// High-threshold, strictly-lossless-when-normal detector for runaway verbatim repetition loops
/// in both thinking and answer phases. Window-size invariant across speculative decode widths.
class DegenerateLoopGuard {
public:
    static constexpr size_t kWarmIn = 64;
    static constexpr size_t kShortMaxPeriod = 8;
    static constexpr size_t kThinkShortMinRun = 256;
    static constexpr size_t kAnswerShortMinRun = 512;
    static constexpr size_t kGram = 32;
    static constexpr size_t kLongMinPeriod = 9;
    static constexpr size_t kLongMinRepeat = 1024;
    static constexpr size_t kMaxHashWalk = 16;

    struct Match {
        int cut = -1;       ///< 0-based index within the candidate window where the loop fired (-1: none)
        uint32_t period = 0;
        bool in_think = false;
    };

    DegenerateLoopGuard(int32_t think_close = -1, const int32_t* think_close_seq = nullptr,
                        int32_t think_close_seq_n = 0, bool starts_in_think = false)
        : think_close_(think_close),
          think_close_seq_n_(think_close_seq != nullptr && think_close_seq_n > 0
                                 ? std::min<int32_t>(think_close_seq_n, 4)
                                 : 0),
          starts_in_think_(starts_in_think && (think_close >= 0 || think_close_seq_n_ > 0)),
          think_open_(starts_in_think_) {
        for (int32_t i = 0; i < think_close_seq_n_; ++i) think_close_seq_[i] = think_close_seq[i];
    }

    void reset() {
        tokens_.clear();
        think_idx_.reset();
        answer_idx_.reset();
        think_open_ = starts_in_think_;
        answer_start_ = 0;
        seq_match_ = 0;
    }

    /// Inspects candidate tokens `[cand, cand + count)` against committed tokens without mutating state.
    /// Returns the first candidate index that completes a degenerate cycle, or `cut == -1`.
    Match check_window(const int32_t* cand, int count) const {
        if (cand == nullptr || count <= 0) return {};
        bool sim_think = think_open_;
        size_t sim_ans_start = answer_start_;
        int32_t sim_seq = seq_match_;
        const size_t base = tokens_.size();

        for (int i = 0; i < count; ++i) {
            const int32_t tok = cand[i];
            const size_t em_len = base + (size_t) i + 1;
            if (sim_think && closes_think(tok, sim_seq)) {
                sim_think = false;
                sim_ans_start = em_len;
                continue;
            }
            if (sim_think) {
                if (const uint32_t p = short_cycle(tokens_.data(), base, cand, (size_t) count, em_len,
                                                   kThinkShortMinRun, kWarmIn);
                    p > 0) {
                    return {i, p, true};
                }
                if (const uint32_t p = think_idx_.cycle_at(tokens_.data(), base, cand, (size_t) count, em_len,
                                                           kLongMinRepeat);
                    p > 0) {
                    return {i, p, true};
                }
            } else if (em_len > sim_ans_start) {
                const size_t ans_n = em_len - sim_ans_start;
                const int32_t* ans_head = sim_ans_start <= base ? tokens_.data() + sim_ans_start : nullptr;
                const size_t ans_head_len = sim_ans_start <= base ? (base - sim_ans_start) : 0;
                const size_t tail_off = sim_ans_start > base ? (sim_ans_start - base) : 0;
                const int32_t* ans_tail = cand + tail_off;
                const size_t ans_tail_len = (size_t) count - tail_off;
                if (const uint32_t p = short_cycle(ans_head, ans_head_len, ans_tail, ans_tail_len, ans_n,
                                                   kAnswerShortMinRun, kWarmIn);
                    p > 0) {
                    return {i, p, false};
                }
                if (sim_ans_start <= base) {
                    if (const uint32_t p = answer_idx_.cycle_at(ans_head, ans_head_len, ans_tail, ans_tail_len, ans_n,
                                                                kLongMinRepeat);
                        p > 0) {
                        return {i, p, false};
                    }
                }
            }
        }
        return {};
    }

    /// Commits emitted tokens into history and updates the 32-gram hash chains.
    void commit(const int32_t* toks, int count) {
        if (toks == nullptr || count <= 0) return;
        for (int i = 0; i < count; ++i) {
            const int32_t tok = toks[i];
            tokens_.push_back(tok);
            const size_t em_len = tokens_.size();
            if (think_open_) {
                if (closes_think(tok, seq_match_)) {
                    think_open_ = false;
                    answer_start_ = em_len;
                } else {
                    think_idx_.add_one(tokens_.data(), em_len);
                }
            } else if (em_len > answer_start_) {
                answer_idx_.add_one(tokens_.data() + answer_start_, em_len - answer_start_);
            }
        }
    }

    bool think_open() const { return think_open_; }
    size_t committed() const { return tokens_.size(); }

private:
    static int32_t at(const int32_t* head, size_t head_len, const int32_t* tail, size_t idx) {
        return idx < head_len ? head[idx] : tail[idx - head_len];
    }

    static uint64_t hash_gram(const int32_t* head, size_t head_len, const int32_t* tail, size_t end_pos) {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = end_pos - kGram; i < end_pos; ++i) {
            const uint32_t v = (uint32_t) at(head, head_len, tail, i);
            h ^= (uint64_t) v;
            h *= 1099511628211ull;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return h;
    }

    static uint32_t short_cycle(const int32_t* head, size_t head_len, const int32_t* tail, size_t /*tail_len*/,
                                size_t n, size_t min_run, size_t warm_in) {
        if (n < min_run + 1) return 0;
        for (size_t period = 1; period <= kShortMaxPeriod; ++period) {
            if (n < min_run + period) break;
            if (n - min_run - period < warm_in) break;
            bool match = true;
            for (size_t k = 1; k <= min_run; ++k) {
                const size_t right = n - k;
                const size_t left = right - period;
                if (at(head, head_len, tail, right) != at(head, head_len, tail, left)) {
                    match = false;
                    break;
                }
            }
            if (match) return (uint32_t) period;
        }
        return 0;
    }

    struct LongIndex {
        std::unordered_map<uint64_t, uint32_t> last;
        std::vector<uint32_t> prev;
        size_t upto = 0;

        void reset() {
            last.clear();
            prev.clear();
            upto = 0;
        }

        void add_one(const int32_t* toks, size_t len) {
            while (upto < len) {
                ++upto;
                prev.push_back(0);
                if (upto < kGram) continue;
                const uint64_t h = hash_gram(toks, len, nullptr, upto);
                auto [it, inserted] = last.emplace(h, (uint32_t) upto);
                if (!inserted) {
                    prev[upto - 1] = it->second;
                    it->second = (uint32_t) upto;
                }
            }
        }

        uint32_t cycle_at(const int32_t* head, size_t head_len, const int32_t* tail, size_t /*tail_len*/,
                          size_t n, size_t min_rep) const {
            if (n < kGram + kLongMinPeriod) return 0;
            const uint64_t h = hash_gram(head, head_len, tail, n);
            auto verify = [&](size_t q) -> uint32_t {
                if (q == 0 || q + kLongMinPeriod > n) return 0;
                const size_t p = n - q;
                const size_t need = std::max(p, min_rep);
                if (n < need + p) return 0;
                for (size_t k = 1; k <= need; ++k) {
                    if (at(head, head_len, tail, n - k) != at(head, head_len, tail, n - k - p)) return 0;
                }
                return (uint32_t) p;
            };
            // Check any unindexed tail positions first so detection stays invariant for wide candidate windows.
            if (n > head_len + kLongMinPeriod) {
                for (size_t q = n - kLongMinPeriod; q > head_len && q >= kGram; --q) {
                    if (hash_gram(head, head_len, tail, q) == h) {
                        if (const uint32_t p = verify(q); p > 0) return p;
                    }
                }
            }
            const auto it = last.find(h);
            if (it == last.end()) return 0;
            uint32_t q = it->second;
            size_t hops = 0;
            while (q > 0 && hops < kMaxHashWalk) {
                if ((size_t) q + kLongMinPeriod <= n) {
                    if (const uint32_t p = verify((size_t) q); p > 0) return p;
                    ++hops;
                }
                q = prev[(size_t) q - 1];
            }
            return 0;
        }
    };

    bool closes_think(int32_t tok, int32_t& seq_pos) const {
        if (think_close_ >= 0 && tok == think_close_) return true;
        if (think_close_seq_n_ <= 0) return false;
        if (tok == think_close_seq_[seq_pos]) {
            if (++seq_pos >= think_close_seq_n_) {
                seq_pos = 0;
                return true;
            }
            return false;
        }
        seq_pos = (tok == think_close_seq_[0]) ? 1 : 0;
        return false;
    }

    int32_t think_close_ = -1;
    int32_t think_close_seq_[4]{-1, -1, -1, -1};
    int32_t think_close_seq_n_ = 0;
    bool starts_in_think_ = false;
    bool think_open_ = false;
    size_t answer_start_ = 0;
    int32_t seq_match_ = 0;
    std::vector<int32_t> tokens_;
    LongIndex think_idx_;
    LongIndex answer_idx_;
};

}  // namespace basalt::program::serve
