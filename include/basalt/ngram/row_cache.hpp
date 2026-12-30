// include/basalt/ngram/row_cache.hpp - scan-resistant 2-choice 4-way TinyLFU row cache for n-gram / Engram tables.
//
// Each 4-way set occupies a single 64-byte cache line (`alignas(64)`). Every row hashes to two independent candidate
// sets `(s0, s1)`, giving 8 candidate ways across 2 cache lines while keeping each set within one cache line.
// Admission into a full candidate pair is gated by a 4-row 8-bit saturating conservative-update Count-Min Sketch that
// halves all counters every `10 * capacity` observations, protecting hot working sets from long cold prefill scans.
//
// Advisory pinning uses a monotonic generation counter per set way so lookahead rows can be protected against eviction
// and released either per-row (`unpin`) or in O(1) across the entire cache (`advance_pin_generation`).
//
// Not internally synchronized: callers (such as `PleReader`) serialize mutations under their own mutex.
#pragma once

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace basalt::ngram {

namespace detail {

inline uint64_t mix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline uint32_t next_pow2_u32(uint64_t v, uint32_t min_val, uint32_t max_val) noexcept {
    uint64_t p = min_val;
    while (p < v && p < max_val) p <<= 1;
    return (uint32_t) std::min<uint64_t>(p, max_val);
}

}  // namespace detail

/// 4-row 8-bit saturating conservative-update Count-Min Sketch with periodic halving.
class CountMinSketch {
public:
    static constexpr uint32_t kRows = 4;
    static constexpr uint32_t kMinWidth = 64;
    static constexpr uint32_t kMaxWidth = 1u << 26;   // 64M buckets/row cap (256 MiB max for multi-billion-row caches)
    static constexpr uint64_t kResetFactor = 10;

    void init(uint64_t capacity) {
        observations_ = 0;
        halvings_ = 0;
        if (capacity == 0) {
            width_ = 0;
            mask_ = 0;
            reset_threshold_ = 0;
            table_.clear();
            table_.shrink_to_fit();
            return;
        }
        const uint64_t target = capacity <= (UINT64_MAX / 2) ? capacity * 2 : UINT64_MAX;
        width_ = detail::next_pow2_u32(target, kMinWidth, kMaxWidth);
        mask_ = width_ - 1;
        reset_threshold_ = capacity <= (UINT64_MAX / kResetFactor) ? capacity * kResetFactor : UINT64_MAX;
        table_.assign((size_t) kRows * (size_t) width_, 0);
    }

    void clear() { init(0); }

    uint32_t width() const noexcept { return width_; }
    uint64_t observations() const noexcept { return observations_; }
    uint64_t halvings() const noexcept { return halvings_; }
    uint64_t reset_threshold() const noexcept { return reset_threshold_; }

    void prefetch(uint32_t key) const noexcept {
        if (width_ == 0) return;
        uint32_t idx[kRows];
        bucket_indices(key, idx);
        for (uint32_t r = 0; r < kRows; ++r) {
            platform::prefetch(&table_[(size_t) r * width_ + idx[r]], /*to_l1=*/false);
        }
    }

    uint8_t estimate(uint32_t key) const noexcept {
        if (width_ == 0) return 0;
        uint32_t idx[kRows];
        bucket_indices(key, idx);
        uint8_t m = 255;
        for (uint32_t r = 0; r < kRows; ++r) {
            const uint8_t v = table_[(size_t) r * width_ + idx[r]];
            if (v < m) m = v;
        }
        return m;
    }

    /// Conservative update: increments only the minimum counter(s), saturating at 255.
    /// Triggers halving of all counters once `observations_` reaches `10 * capacity`.
    uint8_t increment(uint32_t key) noexcept {
        if (width_ == 0) return 0;
        uint32_t idx[kRows];
        bucket_indices(key, idx);
        uint8_t m = 255;
        for (uint32_t r = 0; r < kRows; ++r) {
            const uint8_t v = table_[(size_t) r * width_ + idx[r]];
            if (v < m) m = v;
        }
        const uint8_t next = m < 255 ? (uint8_t) (m + 1) : (uint8_t) 255;
        if (m < 255) {
            for (uint32_t r = 0; r < kRows; ++r) {
                uint8_t& c = table_[(size_t) r * width_ + idx[r]];
                if (c == m) c = next;
            }
        }
        if (++observations_ >= reset_threshold_) {
            halve();
            return (uint8_t) (next >> 1);
        }
        return next;
    }

    void halve() noexcept {
        observations_ = 0;
        ++halvings_;
        for (uint8_t& c : table_) c >>= 1;
    }

private:
    void bucket_indices(uint32_t key, uint32_t (&idx)[kRows]) const noexcept {
        const uint64_t a = detail::mix64((uint64_t) key * 0x9E3779B97F4A7C15ull + 0x243F6A8885A308D3ull);
        const uint64_t b = detail::mix64((uint64_t) key * 0xBF58476D1CE4E5B9ull + 0x13198A2E03707344ull);
        idx[0] = (uint32_t) a & mask_;
        idx[1] = (uint32_t) (a >> 32) & mask_;
        idx[2] = (uint32_t) b & mask_;
        idx[3] = (uint32_t) (b >> 32) & mask_;
    }

    uint32_t width_ = 0;
    uint32_t mask_ = 0;
    uint64_t reset_threshold_ = 0;
    uint64_t observations_ = 0;
    uint64_t halvings_ = 0;
    std::vector<uint8_t> table_;
};

/// Scan-resistant 2-choice 4-way TinyLFU row cache with lazy payload block allocation and advisory pinning.
class RowCache {
public:
    static constexpr uint32_t kWays = 4;
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    static constexpr size_t kBlockRows = 4096;
    static constexpr size_t kPrefetchAhead = 16;

    /// One 4-way set packed into a single 64-byte cache line.
    /// Occupied ways are always packed in `[0, occ)`, with `kEmpty` filling `[occ, kWays)`.
    struct alignas(64) Set {
        uint32_t row[kWays] = {kEmpty, kEmpty, kEmpty, kEmpty};
        uint32_t slot[kWays] = {0, 0, 0, 0};
        uint32_t stamp[kWays] = {0, 0, 0, 0};
        uint32_t pin_gen[kWays] = {0, 0, 0, 0};
    };
    static_assert(sizeof(Set) == 64, "RowCache::Set must fit in one 64-byte cache line");
    static_assert(alignof(Set) == 64, "RowCache::Set must be 64-byte aligned");

    void init(uint64_t rows, uint32_t row_bytes = 90) {
        used_ = 0;
        clock_ = 0;
        active_pin_gen_ = 1;
        width_ = row_bytes;
        const uint64_t clamped = std::min<uint64_t>(rows, UINT32_MAX);
        sets_ = row_bytes == 0 ? 0 : clamped / kWays;
        const uint64_t cap = sets_ * kWays;
        pow2_sets_ = sets_ > 0 && (sets_ & (sets_ - 1)) == 0;
        sets_mask_ = pow2_sets_ ? (size_t) (sets_ - 1) : 0;
        if (sets_ == 0) {
            index_.clear();
            index_.shrink_to_fit();
            blocks_.clear();
            blocks_.shrink_to_fit();
            sketch_.clear();
            return;
        }
        index_.assign((size_t) sets_, Set{});
        blocks_.clear();
        blocks_.resize(((size_t) cap + kBlockRows - 1) / kBlockRows);
        sketch_.init(cap);
    }

    uint64_t capacity() const noexcept { return sets_ * kWays; }
    uint64_t size() const noexcept { return used_; }
    uint64_t set_count() const noexcept { return sets_; }
    size_t row_width() const noexcept { return width_; }
    uint32_t sketch_width() const noexcept { return sketch_.width(); }
    uint64_t sketch_observations() const noexcept { return sketch_.observations(); }
    uint64_t sketch_halvings() const noexcept { return sketch_.halvings(); }
    uint8_t estimate_frequency(uint32_t row) const noexcept { return sketch_.estimate(row); }
    const Set* set_ptr(size_t i) const noexcept { return i < index_.size() ? &index_[i] : nullptr; }

    /// Prefetches the two candidate tag sets and 4 Count-Min Sketch buckets for `row`.
    void prefetch_lookup(uint32_t row) const noexcept {
        if (!sets_ || row == kEmpty) return;
        prefetch_sets(row);
        sketch_.prefetch(row);
    }

    /// Prefetches only the two candidate tag sets for `row` (useful for pin/unpin passes).
    void prefetch_sets(uint32_t row) const noexcept {
        if (!sets_ || row == kEmpty) return;
        const auto [s0, s1] = candidate_sets(row);
        platform::prefetch(&index_[s0], /*to_l1=*/false);
        if (s1 != s0) platform::prefetch(&index_[s1], /*to_l1=*/false);
    }

    /// Looks up `row`. On hit: increments the sketch, promotes the way to MRU within its set, and optionally pins it.
    /// On miss: leaves the cache and sketch untouched and returns `nullptr`.
    const uint8_t* find(uint32_t row, bool pin = false) noexcept {
        if (!sets_ || row == kEmpty) return nullptr;
        const auto [s0, s1] = candidate_sets(row);
        size_t hit_set = 0;
        uint32_t hit_way = kWays;
        if (!locate_in_candidates(row, s0, s1, hit_set, hit_way)) return nullptr;

        sketch_.increment(row);
        Set& st = index_[hit_set];
        const uint32_t sl = st.slot[hit_way];
        const uint32_t pg = pin ? active_pin_gen_ : st.pin_gen[hit_way];
        promote_way(st, hit_way, row, sl, next_clock(), pg);
        return address(sl);
    }

    /// Inserts `row` with TinyLFU admission filtering. Never evicts an actively pinned way.
    /// Returns the cached payload pointer if admitted/updated, or `nullptr` if rejected or on allocation failure.
    uint8_t* insert(uint32_t row, const uint8_t* src) noexcept { return insert_impl(row, src, /*advisory=*/false); }

    /// Inserts `row` with advisory pin protection, bypassing TinyLFU frequency rejection when an unpinned way exists.
    uint8_t* insert_advisory(uint32_t row, const uint8_t* src) noexcept {
        return insert_impl(row, src, /*advisory=*/true);
    }

    /// Marks `row` as actively pinned if currently resident in the cache.
    bool pin_if_present(uint32_t row) noexcept {
        if (!sets_ || row == kEmpty) return false;
        const auto [s0, s1] = candidate_sets(row);
        size_t hit_set = 0;
        uint32_t hit_way = kWays;
        if (!locate_in_candidates(row, s0, s1, hit_set, hit_way)) return false;
        Set& st = index_[hit_set];
        st.pin_gen[hit_way] = active_pin_gen_;
        st.stamp[hit_way] = next_clock();
        return true;
    }

    /// Clears advisory pin protection on `row` if present.
    bool unpin(uint32_t row) noexcept {
        if (!sets_ || row == kEmpty) return false;
        const auto [s0, s1] = candidate_sets(row);
        size_t hit_set = 0;
        uint32_t hit_way = kWays;
        if (!locate_in_candidates(row, s0, s1, hit_set, hit_way)) return false;
        index_[hit_set].pin_gen[hit_way] = 0;
        return true;
    }

    /// Reports whether `row` is resident and actively pinned in the current generation.
    bool is_pinned(uint32_t row) const noexcept {
        if (!sets_ || row == kEmpty) return false;
        const auto [s0, s1] = candidate_sets(row);
        size_t hit_set = 0;
        uint32_t hit_way = kWays;
        if (!locate_in_candidates(row, s0, s1, hit_set, hit_way)) return false;
        return index_[hit_set].pin_gen[hit_way] == active_pin_gen_;
    }

    /// Releases all active advisory pins in O(1) by advancing the active generation.
    void advance_pin_generation() noexcept {
        if (++active_pin_gen_ == 0) {
            for (Set& st : index_) {
                for (uint32_t w = 0; w < kWays; ++w) st.pin_gen[w] = 0;
            }
            active_pin_gen_ = 1;
        }
    }

private:
    uint8_t* address(uint32_t slot) const noexcept {
        return blocks_[slot / kBlockRows].get() + (size_t) (slot % kBlockRows) * width_;
    }

    std::pair<size_t, size_t> candidate_sets(uint32_t row) const noexcept {
        const uint64_t h1 = detail::mix64((uint64_t) row + 0x9E3779B97F4A7C15ull);
        if (pow2_sets_) {
            const size_t s0 = (size_t) (h1 & sets_mask_);
            if (sets_ <= 1) return {s0, s0};
            const uint64_t h2 = detail::mix64(h1 ^ 0xD6E8FEB86659FD93ull);
            size_t s1 = (size_t) (h2 & sets_mask_);
            if (s1 == s0) s1 = (s0 + 1) & sets_mask_;
            return {s0, s1};
        }
        const size_t s0 = (size_t) (h1 % sets_);
        if (sets_ <= 1) return {s0, s0};
        const uint64_t h2 = detail::mix64(h1 ^ 0xD6E8FEB86659FD93ull);
        const size_t step = 1 + (size_t) (h2 % (sets_ - 1));
        size_t s1 = s0 + step;
        if (s1 >= sets_) s1 -= (size_t) sets_;
        return {s0, s1};
    }

    bool locate_in_candidates(uint32_t row, size_t s0, size_t s1, size_t& out_set, uint32_t& out_way) const noexcept {
        const Set& a = index_[s0];
        for (uint32_t w = 0; w < kWays; ++w) {
            const uint32_t r = a.row[w];
            if (r == row) { out_set = s0; out_way = w; return true; }
            if (r == kEmpty) break;
        }
        if (s1 != s0) {
            const Set& b = index_[s1];
            for (uint32_t w = 0; w < kWays; ++w) {
                const uint32_t r = b.row[w];
                if (r == row) { out_set = s1; out_way = w; return true; }
                if (r == kEmpty) break;
            }
        }
        return false;
    }

    static uint32_t occupancy(const Set& st) noexcept {
        uint32_t n = 0;
        while (n < kWays && st.row[n] != kEmpty) ++n;
        return n;
    }

    static void promote_way(Set& st, uint32_t idx, uint32_t row, uint32_t slot, uint32_t stamp,
                            uint32_t pin_gen) noexcept {
        for (uint32_t w = idx; w > 0; --w) {
            st.row[w] = st.row[w - 1];
            st.slot[w] = st.slot[w - 1];
            st.stamp[w] = st.stamp[w - 1];
            st.pin_gen[w] = st.pin_gen[w - 1];
        }
        st.row[0] = row;
        st.slot[0] = slot;
        st.stamp[0] = stamp;
        st.pin_gen[0] = pin_gen;
    }

    uint32_t next_clock() noexcept {
        if (++clock_ == 0) {
            // Preserve relative recency order across wraparound (occurs once every 2^31 operations).
            for (Set& st : index_) {
                for (uint32_t w = 0; w < kWays; ++w) {
                    st.stamp[w] = st.row[w] != kEmpty ? (st.stamp[w] >> 1) : 0;
                }
            }
            clock_ = 0x80000000u;
        }
        return clock_;
    }

    bool alloc_slot(uint32_t& out_slot) noexcept {
        const uint32_t slot = (uint32_t) used_;
        const size_t b = slot / kBlockRows;
        if (!blocks_[b]) {
            const size_t count = std::min(kBlockRows, (size_t) capacity() - b * kBlockRows);
            blocks_[b].reset(new (std::nothrow) uint8_t[count * width_]);
            if (!blocks_[b]) return false;
        }
        ++used_;
        out_slot = slot;
        return true;
    }

    uint8_t* insert_impl(uint32_t row, const uint8_t* src, bool advisory) noexcept {
        if (!sets_ || !src || row == kEmpty) return nullptr;
        const auto [s0, s1] = candidate_sets(row);
        const uint8_t cand_freq = sketch_.increment(row);

        // Already resident in either candidate set: refresh payload, promote to MRU, and preserve/apply pin.
        size_t hit_set = 0;
        uint32_t hit_way = kWays;
        if (locate_in_candidates(row, s0, s1, hit_set, hit_way)) {
            Set& st = index_[hit_set];
            const uint32_t sl = st.slot[hit_way];
            std::memcpy(address(sl), src, width_);
            const uint32_t pg = advisory ? active_pin_gen_ : st.pin_gen[hit_way];
            promote_way(st, hit_way, row, sl, next_clock(), pg);
            return address(sl);
        }

        // Empty way available: pick the less-occupied set (power of two choices).
        const uint32_t occ0 = occupancy(index_[s0]);
        const uint32_t occ1 = s1 != s0 ? occupancy(index_[s1]) : kWays;
        if (occ0 < kWays || occ1 < kWays) {
            const size_t target_set = (occ1 < occ0) ? s1 : s0;
            const uint32_t empty_way = (occ1 < occ0) ? occ1 : occ0;
            uint32_t sl = 0;
            if (!alloc_slot(sl)) return nullptr;
            std::memcpy(address(sl), src, width_);
            promote_way(index_[target_set], empty_way, row, sl, next_clock(), advisory ? active_pin_gen_ : 0u);
            return address(sl);
        }

        // Both candidate sets are full: choose lowest-priority victim by (frequency, recency).
        bool have_unpinned = false;
        size_t vic_set = s0;
        uint32_t vic_way = 0;
        uint8_t vic_freq = 255;
        uint32_t vic_stamp = 0xFFFFFFFFu;

        bool have_pinned = false;
        size_t pin_set = s0;
        uint32_t pin_way = 0;
        uint8_t pin_freq = 255;
        uint32_t pin_stamp = 0xFFFFFFFFu;

        const size_t cands[2] = {s0, s1};
        const size_t n_cands = s1 != s0 ? 2 : 1;
        for (size_t c = 0; c < n_cands; ++c) {
            const size_t cs = cands[c];
            const Set& st = index_[cs];
            for (uint32_t w = 0; w < kWays; ++w) {
                const uint8_t f = sketch_.estimate(st.row[w]);
                const uint32_t tm = st.stamp[w];
                const bool pinned = st.pin_gen[w] == active_pin_gen_;
                if (!pinned) {
                    if (!have_unpinned || f < vic_freq || (f == vic_freq && tm < vic_stamp)) {
                        have_unpinned = true;
                        vic_set = cs;
                        vic_way = w;
                        vic_freq = f;
                        vic_stamp = tm;
                    }
                } else if (advisory) {
                    if (!have_pinned || f < pin_freq || (f == pin_freq && tm < pin_stamp)) {
                        have_pinned = true;
                        pin_set = cs;
                        pin_way = w;
                        pin_freq = f;
                        pin_stamp = tm;
                    }
                }
            }
        }

        if (have_unpinned) {
            if (!advisory && cand_freq < vic_freq) return nullptr;   // TinyLFU reject: preserve hotter working set
            Set& st = index_[vic_set];
            const uint32_t sl = st.slot[vic_way];
            std::memcpy(address(sl), src, width_);
            promote_way(st, vic_way, row, sl, next_clock(), advisory ? active_pin_gen_ : 0u);
            return address(sl);
        }

        // All candidate ways are actively pinned: normal inserts never evict them; advisory inserts fall back to
        // lowest-priority pinned way so lookahead batches stay bounded and make forward progress.
        if (!advisory || !have_pinned) return nullptr;
        Set& st = index_[pin_set];
        const uint32_t sl = st.slot[pin_way];
        std::memcpy(address(sl), src, width_);
        promote_way(st, pin_way, row, sl, next_clock(), active_pin_gen_);
        return address(sl);
    }

    std::vector<Set> index_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
    CountMinSketch sketch_;
    size_t width_ = 0;
    uint64_t sets_ = 0;
    size_t sets_mask_ = 0;
    bool pow2_sets_ = false;
    uint64_t used_ = 0;
    uint32_t clock_ = 0;
    uint32_t active_pin_gen_ = 1;
};

}  // namespace basalt::ngram
