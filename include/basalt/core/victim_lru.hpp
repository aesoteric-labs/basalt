// include/basalt/core/victim_lru.hpp - O(1) bucketed LRU victim selector per (layer, region, size_class, look_score).
#pragma once

#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace basalt::core {

/// O(1) intrusive bucketed LRU index for ExpertTier's per-layer VRAM slots (`base` + `ext`).
///
/// Each live slot belongs to a `(layer, region, size_class)` partition sorted ascending by slot capacity,
/// and within that partition sits in either the `kFreeBucket` list (empty slots, `owner < 0`) or one of
/// `0 .. kMaxLook` (`policy::kLookCap`) intrusive doubly-linked lists ordered by ascending `stamp_`.
///
/// Because `policy::look_score(b, st, tick, recent_span)` is monotonically non-decreasing in `st` for any
/// fixed bucket `b`, the first eligible (non-busy, `st != tick`, fitting `max_out_bytes`) slot from `head`
/// in each `(region, size_class, b)` bucket is provably the exact minimum `(look_score, stamp)` in that bucket,
/// yielding 100% parity with linear scan while checking O(classes) bucket heads instead of O(slots).
class VictimLru {
public:
    static constexpr int kMaxLook = (int) policy::kLookCap;
    static constexpr int kFreeBucket = kMaxLook + 1;
    static constexpr int kBucketsPerClass = kMaxLook + 2;

    void clear() {
        ready_ = false;
        n_layers_ = 0;
        slot_count_ = 0;
        use_looks_ = false;
        regions_.clear();
        caps_.clear();
        slot_bkt_.clear();
        slot_base_bkt_.clear();
        prev_.clear();
        next_.clear();
        head_.clear();
        tail_.clear();
    }

    bool ready() const { return ready_; }
    size_t slot_count() const { return slot_count_; }

    /// Rebuilds the entire index over live `base` and `ext` slots of `n_layers` layers.
    /// `base_lo[l]`, `base_live[l]`, `ext_lo_fn(l)`, `ext_live_fn(l)` define live slot ranges.
    template <class SlotCapFn>
    void rebuild(int n_layers, int n_expert, size_t total_slots, bool use_looks,
                 const std::vector<int64_t>& base_lo, const std::vector<int64_t>& base_live,
                 int64_t base_total, int64_t ext_per_layer, const std::vector<int64_t>& ext_live,
                 const std::vector<int32_t>& owner, const std::vector<uint64_t>& stamp,
                 const std::vector<uint16_t>& looks, SlotCapFn&& slot_cap) {
        clear();
        if (n_layers <= 0 || total_slots == 0) return;
        n_layers_ = n_layers;
        slot_count_ = total_slots;
        use_looks_ = use_looks && !looks.empty();
        regions_.assign((size_t) n_layers * 2u, {});
        slot_bkt_.assign(total_slots, -1);
        slot_base_bkt_.assign(total_slots, -1);
        prev_.assign(total_slots, -1);
        next_.assign(total_slots, -1);

        int total_buckets = 0;
        std::vector<int32_t> ord;
        for (int l = 0; l < n_layers; ++l) {
            const size_t ebase = (size_t) l * (size_t) n_expert;
            for (int r = 0; r < 2; ++r) {
                const int64_t lo = r == 0 ? base_lo[(size_t) l] : (base_total + (int64_t) l * ext_per_layer);
                const int64_t cnt = r == 0 ? base_live[(size_t) l]
                                           : (ext_per_layer > 0 ? ext_live[(size_t) l] : 0);
                RegionInfo& ri = regions_[(size_t) l * 2u + (size_t) r];
                ri.cap_off = (int) caps_.size();
                ri.cap_cnt = 0;
                ri.bkt_off = total_buckets;
                if (cnt <= 0) continue;

                // Collect distinct sorted capacities for this (layer, region).
                const size_t cap_start = caps_.size();
                for (int64_t s = lo; s < lo + cnt; ++s) {
                    const uint64_t c = slot_cap(l, (int32_t) s);
                    bool found = false;
                    for (size_t k = cap_start; k < caps_.size(); ++k) {
                        if (caps_[k] == c) { found = true; break; }
                    }
                    if (!found) caps_.push_back(c);
                }
                std::sort(caps_.begin() + (ptrdiff_t) cap_start, caps_.end());
                ri.cap_cnt = (int) (caps_.size() - cap_start);
                total_buckets += ri.cap_cnt * kBucketsPerClass;
                head_.resize((size_t) total_buckets, -1);
                tail_.resize((size_t) total_buckets, -1);

                ord.clear();
                ord.reserve((size_t) cnt);
                for (int64_t s = lo; s < lo + cnt; ++s) ord.push_back((int32_t) s);
                std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
                    const int32_t oa = owner[(size_t) a], ob = owner[(size_t) b];
                    const uint64_t sa = oa >= 0 ? stamp[ebase + (size_t) oa] : 0;
                    const uint64_t sb = ob >= 0 ? stamp[ebase + (size_t) ob] : 0;
                    return sa != sb ? sa < sb : a < b;
                });

                for (int32_t s : ord) {
                    const uint64_t c = slot_cap(l, s);
                    const auto it = std::lower_bound(caps_.begin() + (ptrdiff_t) cap_start, caps_.end(), c);
                    const int ci = (int) (it - (caps_.begin() + (ptrdiff_t) cap_start));
                    const int base_bkt = ri.bkt_off + ci * kBucketsPerClass;
                    slot_base_bkt_[(size_t) s] = base_bkt;
                    const int32_t o = owner[(size_t) s];
                    const int sub = o < 0 ? kFreeBucket
                                          : (use_looks_ ? std::min<int>((int) looks[ebase + (size_t) o], kMaxLook) : 0);
                    push_back(s, base_bkt + sub);
                }
            }
        }
        ready_ = true;
    }

    /// O(1) amortized: place occupied slot `s` into its score bucket in strict ascending `(stamp, slot)` order.
    /// Keeps `head_` as the exact minimum `(look_score, stamp, slot)` even when `looks_` changes without bumping
    /// `stamp_` (deferred speculative commits), when an in-flight `claim()` lands in `apply()`, or when multiple
    /// resident hits share the same `tick_`.
    void touch(int32_t s, uint16_t look_val, int layer, int n_expert,
               const std::vector<int32_t>& owner, const std::vector<uint64_t>& stamp) {
        if (!ready_ || s < 0 || (size_t) s >= slot_count_ || layer < 0 || layer >= n_layers_) return;
        const int base_bkt = slot_base_bkt_[(size_t) s];
        if (base_bkt < 0) return;
        const int32_t o = owner[(size_t) s];
        if (o < 0) {
            mark_empty(s);
            return;
        }
        const int sub = use_looks_ ? std::min<int>((int) look_val, kMaxLook) : 0;
        const int b = base_bkt + sub;
        const size_t ebase = (size_t) layer * (size_t) n_expert;
        auto slot_stamp = [&](int32_t x) -> uint64_t {
            const int32_t ox = owner[(size_t) x];
            return ox >= 0 ? stamp[ebase + (size_t) ox] : 0;
        };
        auto comes_before = [](int32_t a, uint64_t sa, int32_t x, uint64_t sx) -> bool {
            return sa != sx ? sa < sx : a < x;
        };
        const uint64_t st = stamp[ebase + (size_t) o];
        if (slot_bkt_[(size_t) s] == b) {
            const int32_t p = prev_[(size_t) s];
            const int32_t n = next_[(size_t) s];
            if ((p < 0 || comes_before(p, slot_stamp(p), s, st)) &&
                (n < 0 || comes_before(s, st, n, slot_stamp(n)))) {
                return;
            }
        }
        unlink(s);
        int32_t cur = tail_[(size_t) b];
        while (cur >= 0 && comes_before(s, st, cur, slot_stamp(cur))) cur = prev_[(size_t) cur];
        insert_after(s, cur, b);
    }

    /// O(1): move slot `s` into its free (empty) bucket.
    void mark_empty(int32_t s) {
        if (!ready_ || s < 0 || (size_t) s >= slot_count_) return;
        const int base_bkt = slot_base_bkt_[(size_t) s];
        if (base_bkt < 0) return;
        const int b = base_bkt + kFreeBucket;
        if (slot_bkt_[(size_t) s] == b) return;
        unlink(s);
        push_back(s, b);
    }

    /// O(classes): tightest-fitting empty, non-busy slot of `layer` with capacity >= `need_bytes`, or -1.
    int32_t empty_slot_for(int layer, bool allow_base, bool allow_ext, uint64_t need_bytes,
                           const std::vector<uint8_t>& busy) const {
        if (!ready_ || layer < 0 || layer >= n_layers_) return -1;
        int32_t best = -1;
        uint64_t best_cap = ~uint64_t{0};
        for (int r = 0; r < 2; ++r) {
            if (r == 0 ? !allow_base : !allow_ext) continue;
            const RegionInfo& ri = regions_[(size_t) layer * 2u + (size_t) r];
            for (int ci = 0; ci < ri.cap_cnt; ++ci) {
                const uint64_t cap = caps_[(size_t) (ri.cap_off + ci)];
                if (cap < need_bytes) continue;
                if (best >= 0 && cap > best_cap) break;
                const int b = ri.bkt_off + ci * kBucketsPerClass + kFreeBucket;
                int32_t pick = -1;
                for (int32_t s = head_[(size_t) b]; s >= 0; s = next_[(size_t) s]) {
                    if (busy[(size_t) s]) continue;
                    if (pick < 0 || s < pick) pick = s;
                }
                if (pick >= 0 && (best < 0 || cap < best_cap || (cap == best_cap && pick < best))) {
                    best = pick;
                    best_cap = cap;
                }
                if (pick >= 0) break;   // caps are strictly ascending within a region
            }
        }
        return best;
    }

    /// O(1) amortized victim selection matching ExpertTier::oldest_slot bit-for-bit.
    template <class BlobBytesFn>
    int32_t oldest_slot(int layer, int n_expert, bool allow_base, bool base_check_out_cap, bool allow_ext,
                        uint64_t& best, uint64_t need_bytes, uint64_t max_out_bytes, uint64_t recent_span,
                        uint64_t tick, const std::vector<uint8_t>& busy, const std::vector<int32_t>& owner,
                        const std::vector<uint64_t>& stamp, const std::vector<uint16_t>& looks,
                        BlobBytesFn&& blob_bytes_at) const {
        best = ~uint64_t{0};
        if (!ready_ || layer < 0 || layer >= n_layers_) return -1;

        // 1. Empty slots always beat occupied slots (tightest fit >= need_bytes).
        const int32_t empty_s = empty_slot_for(layer, allow_base, allow_ext, need_bytes, busy);
        if (empty_s >= 0) {
            best = 0;
            return empty_s;
        }

        // 2. Occupied slots: iterate score buckets ascending; early-exit once b > best_looks.
        int32_t slot = -1;
        uint16_t best_looks = 0;
        uint64_t best_cap = ~uint64_t{0};
        const size_t ebase = (size_t) layer * (size_t) n_expert;
        const int max_b = use_looks_ ? kMaxLook : 0;

        for (int b_idx = 0; b_idx <= max_b; ++b_idx) {
            if (use_looks_ && slot >= 0 && (uint16_t) b_idx > best_looks) break;
            for (int r = 0; r < 2; ++r) {
                if (r == 0 ? !allow_base : !allow_ext) continue;
                const bool check_out = (r == 0) && base_check_out_cap && max_out_bytes > 0;
                const RegionInfo& ri = regions_[(size_t) layer * 2u + (size_t) r];
                for (int ci = 0; ci < ri.cap_cnt; ++ci) {
                    const uint64_t cap = caps_[(size_t) (ri.cap_off + ci)];
                    if (need_bytes > 0 && cap < need_bytes) continue;
                    const int b = ri.bkt_off + ci * kBucketsPerClass + b_idx;
                    int32_t s = head_[(size_t) b];
                    while (s >= 0) {
                        if (!busy[(size_t) s]) {
                            const int32_t o = owner[(size_t) s];
                            if (o >= 0 &&
                                (!check_out || blob_bytes_at(layer, o) <= max_out_bytes) &&
                                (!use_looks_ || stamp[ebase + (size_t) o] != tick)) {
                                break;
                            }
                        }
                        s = next_[(size_t) s];
                    }
                    if (s < 0) continue;
                    const int32_t o = owner[(size_t) s];
                    const uint64_t st = stamp[ebase + (size_t) o];
                    if (use_looks_) {
                        const uint16_t lk = policy::look_score(looks[ebase + (size_t) o], st, tick, recent_span);
                        bool take = false;
                        if (slot < 0) take = true;
                        else if (lk != best_looks) take = lk < best_looks;
                        else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                        else if (st != best) take = st < best;
                        else if (cap != best_cap) take = cap < best_cap;
                        else take = s < slot;
                        if (take) {
                            best = st;
                            best_looks = lk;
                            best_cap = cap;
                            slot = s;
                        }
                    } else {
                        bool take = false;
                        if (slot < 0) take = true;
                        else if (st != best) take = st < best;
                        else if (cap != best_cap) take = cap < best_cap;
                        else take = s < slot;
                        if (take) {
                            best = st;
                            best_cap = cap;
                            slot = s;
                        }
                    }
                }
            }
        }
        if (slot < 0 && use_looks_) best = tick;
        return slot;
    }

private:
    struct RegionInfo {
        int cap_off = 0;
        int cap_cnt = 0;
        int bkt_off = 0;
    };

    void unlink(int32_t s) {
        const int b = slot_bkt_[(size_t) s];
        if (b < 0) return;
        const int32_t p = prev_[(size_t) s], n = next_[(size_t) s];
        if (p >= 0) next_[(size_t) p] = n;
        else head_[(size_t) b] = n;
        if (n >= 0) prev_[(size_t) n] = p;
        else tail_[(size_t) b] = p;
        prev_[(size_t) s] = next_[(size_t) s] = -1;
        slot_bkt_[(size_t) s] = -1;
    }

    void push_back(int32_t s, int b) {
        const int32_t t = tail_[(size_t) b];
        prev_[(size_t) s] = t;
        next_[(size_t) s] = -1;
        if (t >= 0) next_[(size_t) t] = s;
        else head_[(size_t) b] = s;
        tail_[(size_t) b] = s;
        slot_bkt_[(size_t) s] = b;
    }

    void insert_after(int32_t s, int32_t after, int b) {
        if (after < 0) {
            const int32_t h = head_[(size_t) b];
            prev_[(size_t) s] = -1;
            next_[(size_t) s] = h;
            if (h >= 0) prev_[(size_t) h] = s;
            else tail_[(size_t) b] = s;
            head_[(size_t) b] = s;
        } else {
            const int32_t nxt = next_[(size_t) after];
            prev_[(size_t) s] = after;
            next_[(size_t) s] = nxt;
            next_[(size_t) after] = s;
            if (nxt >= 0) prev_[(size_t) nxt] = s;
            else tail_[(size_t) b] = s;
        }
        slot_bkt_[(size_t) s] = b;
    }

    bool ready_ = false;
    int n_layers_ = 0;
    size_t slot_count_ = 0;
    bool use_looks_ = false;
    std::vector<RegionInfo> regions_;
    std::vector<uint64_t> caps_;
    std::vector<int> slot_bkt_;
    std::vector<int> slot_base_bkt_;
    std::vector<int32_t> prev_, next_;
    std::vector<int32_t> head_, tail_;
};

}  // namespace basalt::core
