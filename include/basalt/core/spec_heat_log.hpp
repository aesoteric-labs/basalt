// include/basalt/core/spec_heat_log.hpp - defer speculative decode heat/profile updates until rows are accepted.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// Buffers routed `(layer, expert, min_row)` picks observed during a speculative verify window `[pos0, pos0 + n_rows)`
/// so rejected speculative draft tokens (`row >= accepted`) never pollute expert cache heat (`looks_`) or persistent
/// learned profiles (`profile_looks_`).
class SpecHeatLog {
public:
    struct Entry {
        uint16_t layer = 0;
        uint16_t expert = 0;
        uint8_t min_row = 0;
    };

    void begin(int64_t pos0, int n_rows) {
        entries_.clear();
        layer_start_ = 0;
        layer_active_ = -1;
        started_ = false;
        if (n_rows <= 1) {
            pos0_ = 0;
            n_rows_ = 0;
            return;
        }
        pos0_ = pos0;
        n_rows_ = n_rows;
    }

    bool active() const { return n_rows_ > 1; }
    bool started() const { return started_; }
    void mark_started() { started_ = true; }
    int64_t pos0() const { return pos0_; }
    int n_rows() const { return n_rows_; }
    size_t size() const { return entries_.size(); }

    /// Records `(layer, expert)` first seen at row `row` (0-indexed within the window).
    /// Keeps the smallest row when the same `(layer, expert)` is recorded multiple times in the same layer.
    void record(int layer, int expert, int row) {
        if (!active() || layer < 0 || expert < 0 || layer > 65535 || expert > 65535) return;
        const uint8_t r = (uint8_t) std::clamp(row, 0, std::min(n_rows_ - 1, 255));
        if (layer != layer_active_) {
            layer_active_ = layer;
            layer_start_ = entries_.size();
        }
        for (size_t i = layer_start_; i < entries_.size(); ++i) {
            if (entries_[i].expert == (uint16_t) expert) {
                if (r < entries_[i].min_row) entries_[i].min_row = r;
                return;
            }
        }
        entries_.push_back({(uint16_t) layer, (uint16_t) expert, r});
    }

    /// Refines the minimum row for an existing `(layer, expert)` entry (e.g. when `start_cpu_rows` supplies exact `tok[]`).
    void set_exact_row(int layer, int expert, int exact_row) {
        if (!active() || layer < 0 || expert < 0 || layer != layer_active_) return;
        const uint8_t r = (uint8_t) std::clamp(exact_row, 0, std::min(n_rows_ - 1, 255));
        for (size_t i = layer_start_; i < entries_.size(); ++i) {
            if (entries_[i].expert == (uint16_t) expert) {
                entries_[i].min_row = r;
                return;
            }
        }
    }

    /// Tightens an existing `(layer, expert)` entry's upper bound on its first row using its row count across `n_rows_`.
    /// By pigeonhole, an expert appearing in `row_count` of `n_rows_` rows must first appear at or before `n_rows_ - row_count`.
    void refine_by_count(int layer, int expert, int row_count, int min_possible_row) {
        if (!active() || layer < 0 || expert < 0 || layer != layer_active_ || row_count <= 0) return;
        const int upper = std::max(min_possible_row, n_rows_ - row_count);
        const uint8_t r = (uint8_t) std::clamp(upper, 0, std::min(n_rows_ - 1, 255));
        for (size_t i = layer_start_; i < entries_.size(); ++i) {
            if (entries_[i].expert == (uint16_t) expert) {
                if (r < entries_[i].min_row) entries_[i].min_row = r;
                return;
            }
        }
    }

    int accepted_rows(int64_t next_pos) const {
        if (!active()) return 0;
        return (int) std::clamp<int64_t>(next_pos - pos0_, 0, (int64_t) n_rows_);
    }

    /// Commits every distinct `(layer, expert)` with `min_row < accepted` to `on_accept(layer, expert)` and clears the log.
    /// Returns the number of accepted rows (`[0, n_rows]`).
    template <class Fn>
    int commit(int64_t next_pos, Fn&& on_accept) {
        if (!active()) return 0;
        const int accepted = accepted_rows(next_pos);
        if (accepted > 0 && !entries_.empty()) {
            // Sort by (layer, expert, min_row) to deduplicate cleanly even if a layer was visited twice.
            std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) {
                if (a.layer != b.layer) return a.layer < b.layer;
                if (a.expert != b.expert) return a.expert < b.expert;
                return a.min_row < b.min_row;
            });
            uint32_t prev_key = ~uint32_t{0};
            for (const Entry& e : entries_) {
                if ((int) e.min_row >= accepted) continue;
                const uint32_t key = ((uint32_t) e.layer << 16) | (uint32_t) e.expert;
                if (key == prev_key) continue;
                prev_key = key;
                on_accept((int) e.layer, (int) e.expert);
            }
        }
        discard();
        return accepted;
    }

    void discard() {
        entries_.clear();
        pos0_ = 0;
        n_rows_ = 0;
        layer_start_ = 0;
        layer_active_ = -1;
        started_ = false;
    }

private:
    int64_t pos0_ = 0;
    int n_rows_ = 0;
    int layer_active_ = -1;
    size_t layer_start_ = 0;
    bool started_ = false;
    std::vector<Entry> entries_;
};

}  // namespace basalt::core
