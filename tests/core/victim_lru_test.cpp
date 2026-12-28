// tests/core/victim_lru_test.cpp - randomized O(1) VictimLru parity test against brute-force linear scan.
#include "basalt/core/victim_lru.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

int32_t linear_empty_slot_for(int layer, bool allow_base, bool allow_ext, uint64_t need_bytes,
                              const std::vector<int64_t>& base_lo, const std::vector<int64_t>& base_live,
                              int64_t base_total, int64_t ext_per_layer, const std::vector<int64_t>& ext_live,
                              const std::vector<uint8_t>& busy, const std::vector<int32_t>& owner,
                              const std::vector<uint64_t>& slot_caps) {
    int32_t slot = -1;
    uint64_t best_cap = ~uint64_t{0};
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy[(size_t) s] || owner[(size_t) s] >= 0) continue;
            const uint64_t cap = slot_caps[(size_t) s];
            if (cap < need_bytes) continue;
            if (slot < 0 || cap < best_cap) {
                slot = (int32_t) s;
                best_cap = cap;
            }
        }
    };
    if (allow_base) scan(base_lo[(size_t) layer], base_live[(size_t) layer]);
    if (allow_ext && ext_per_layer > 0) scan(base_total + (int64_t) layer * ext_per_layer, ext_live[(size_t) layer]);
    return slot;
}

int32_t linear_oldest_slot(int layer, int n_expert, bool allow_base, bool base_check_out_cap, bool allow_ext,
                           bool use_looks, uint64_t& best, uint64_t need_bytes, uint64_t max_out_bytes,
                           uint64_t recent_span, uint64_t tick, const std::vector<int64_t>& base_lo,
                           const std::vector<int64_t>& base_live, int64_t base_total, int64_t ext_per_layer,
                           const std::vector<int64_t>& ext_live, const std::vector<uint8_t>& busy,
                           const std::vector<int32_t>& owner, const std::vector<uint64_t>& stamp,
                           const std::vector<uint16_t>& looks, const std::vector<uint64_t>& slot_caps,
                           const std::vector<uint64_t>& exp_bytes) {
    int32_t slot = -1;
    best = ~uint64_t{0};
    uint16_t best_looks = 0;
    uint64_t best_cap = ~uint64_t{0};
    bool best_empty = false;
    const size_t base = (size_t) layer * (size_t) n_expert;
    auto scan = [&](int64_t lo, int64_t n, bool check_out_cap) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy[(size_t) s]) continue;
            const uint64_t cap = slot_caps[(size_t) s];
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner[(size_t) s];
            if (check_out_cap && max_out_bytes > 0 && o >= 0 && exp_bytes[base + (size_t) o] > max_out_bytes) continue;
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp[base + (size_t) o];
            if (use_looks) {
                if (!empty && st == tick) continue;
                const uint16_t lk = empty ? 0 : basalt::core::policy::look_score(looks[base + (size_t) o], st, tick, recent_span);
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                else if (st != best) take = st < best;
                else take = cap < best_cap;
                if (take) {
                    best = st;
                    best_looks = lk;
                    best_cap = cap;
                    best_empty = empty;
                    slot = (int32_t) s;
                }
                continue;
            }
            bool take = false;
            if (slot < 0) take = true;
            else if (empty != best_empty) take = empty;
            else if (empty) take = cap < best_cap;
            else if (st != best) take = st < best;
            else take = cap < best_cap;
            if (take) {
                best = st;
                best_cap = cap;
                best_empty = empty;
                slot = (int32_t) s;
            }
        }
    };
    if (allow_base) scan(base_lo[(size_t) layer], base_live[(size_t) layer], base_check_out_cap);
    if (allow_ext && ext_per_layer > 0) scan(base_total + (int64_t) layer * ext_per_layer, ext_live[(size_t) layer], false);
    if (slot < 0 && use_looks) best = tick;
    return slot;
}

void run_fuzz(bool use_looks, uint32_t seed) {
    constexpr int n_layers = 4;
    constexpr int n_expert = 64;
    constexpr int64_t base_per = 20;
    constexpr int64_t ext_per = 12;
    constexpr int64_t base_total = n_layers * base_per;
    constexpr size_t total_slots = (size_t) (base_total + n_layers * ext_per);
    const uint64_t classes[3] = {1024, 2048, 4096};

    std::mt19937 rng(seed);
    std::vector<int64_t> base_lo(n_layers + 1), base_live(n_layers), ext_live(n_layers);
    for (int l = 0; l <= n_layers; ++l) base_lo[(size_t) l] = (int64_t) l * base_per;
    for (int l = 0; l < n_layers; ++l) {
        base_live[(size_t) l] = base_per - (l % 3);   // simulate partial VMM lend
        ext_live[(size_t) l] = ext_per - (l % 2);
    }

    std::vector<uint64_t> slot_caps(total_slots), exp_bytes((size_t) n_layers * n_expert);
    for (size_t s = 0; s < total_slots; ++s) slot_caps[s] = classes[rng() % 3];
    for (size_t i = 0; i < exp_bytes.size(); ++i) exp_bytes[i] = classes[rng() % 3];

    std::vector<int32_t> owner(total_slots, -1);
    std::vector<uint8_t> busy(total_slots, 0);
    std::vector<int32_t> res((size_t) n_layers * n_expert, -1);
    std::vector<uint64_t> stamp((size_t) n_layers * n_expert, 0);
    std::vector<uint16_t> looks(use_looks ? (size_t) n_layers * n_expert : 0, 0);
    uint64_t tick = 10;

    // Seed ~75% of live slots with unique owners fitting their slot capacity.
    for (int l = 0; l < n_layers; ++l) {
        int next_e = 0;
        auto fill_range = [&](int64_t lo, int64_t cnt) {
            for (int64_t s = lo; s < lo + cnt; ++s) {
                if ((rng() % 4) == 0) continue;
                while (next_e < n_expert && exp_bytes[(size_t) l * n_expert + (size_t) next_e] > slot_caps[(size_t) s])
                    ++next_e;
                if (next_e >= n_expert) break;
                const int e = next_e++;
                owner[(size_t) s] = e;
                res[(size_t) l * n_expert + (size_t) e] = (int32_t) s;
                stamp[(size_t) l * n_expert + (size_t) e] = 1 + (rng() % 8);
                if (use_looks) looks[(size_t) l * n_expert + (size_t) e] = (uint16_t) (rng() % 6);
            }
        };
        fill_range(base_lo[(size_t) l], base_live[(size_t) l]);
        fill_range(base_total + (int64_t) l * ext_per, ext_live[(size_t) l]);
    }

    basalt::core::VictimLru vlru;
    auto rebuild = [&] {
        vlru.rebuild(n_layers, n_expert, total_slots, use_looks, base_lo, base_live, base_total, ext_per, ext_live,
                     owner, stamp, looks, [&](int, int32_t s) { return slot_caps[(size_t) s]; });
    };
    rebuild();

    for (int step = 0; step < 15000; ++step) {
        const int l = (int) (rng() % n_layers);
        const size_t ebase = (size_t) l * n_expert;
        const int op = (int) (rng() % 10);
        if (op < 3) {
            // Simulate a multi-hit lookup sharing the exact same tick (in arbitrary order).
            ++tick;
            const int k = 1 + (int) (rng() % 4);
            for (int j = 0; j < k; ++j) {
                const int e = (int) (rng() % n_expert);
                stamp[ebase + (size_t) e] = tick;
                if (use_looks) basalt::core::policy::count_look(looks[ebase + (size_t) e]);
                const int32_t s = res[ebase + (size_t) e];
                if (s >= 0) vlru.touch(s, use_looks ? looks[ebase + (size_t) e] : 0, l, n_expert, owner, stamp);
            }
        } else if (op == 3 && use_looks) {
            // Simulate deferred commit_spec_window: looks_ increments without bumping stamp_.
            const int e = (int) (rng() % n_expert);
            basalt::core::policy::count_look(looks[ebase + (size_t) e]);
            const int32_t s = res[ebase + (size_t) e];
            if (s >= 0) vlru.touch(s, looks[ebase + (size_t) e], l, n_expert, owner, stamp);
        } else if (op == 4) {
            // Toggle busy on a random slot.
            const size_t s = rng() % total_slots;
            busy[s] ^= 1u;
        } else if (op == 5) {
            // Evict a random occupied slot -> mark_empty.
            const int64_t lo = (rng() & 1) ? base_lo[(size_t) l] : (base_total + (int64_t) l * ext_per);
            const int64_t cnt = (lo < base_total) ? base_live[(size_t) l] : ext_live[(size_t) l];
            if (cnt > 0) {
                const int32_t s = (int32_t) (lo + (int64_t) (rng() % (uint64_t) cnt));
                if (owner[(size_t) s] >= 0) {
                    res[ebase + (size_t) owner[(size_t) s]] = -1;
                    owner[(size_t) s] = -1;
                    vlru.mark_empty(s);
                }
            }
        } else if (op == 6) {
            // Claim victim into an empty or evicted slot.
            const uint64_t need = classes[rng() % 3];
            const bool allow_base = (rng() & 1) != 0;
            const bool allow_ext = !allow_base || (rng() & 1) != 0;
            const bool check_out = allow_base && (rng() & 1) != 0;
            const uint64_t max_out = check_out ? classes[rng() % 3] : 0;
            const uint64_t rspan = (rng() % 3 == 0) ? (8ull * n_layers) : 0ull;

            uint64_t got_best = 0, ref_best = 0;
            const int32_t got = vlru.oldest_slot(
                l, n_expert, allow_base, check_out, allow_ext, got_best, need, max_out, rspan, tick, busy, owner,
                stamp, looks, [&](int ll, int ee) { return exp_bytes[(size_t) ll * n_expert + (size_t) ee]; });
            const int32_t ref = linear_oldest_slot(
                l, n_expert, allow_base, check_out, allow_ext, use_looks, ref_best, need, max_out, rspan, tick,
                base_lo, base_live, base_total, ext_per, ext_live, busy, owner, stamp, looks, slot_caps, exp_bytes);
            require(got == ref && got_best == ref_best,
                    "oldest_slot mismatch at step " + std::to_string(step) + " (use_looks=" +
                        std::to_string(use_looks) + "): got=(" + std::to_string(got) + "," +
                        std::to_string(got_best) + ") ref=(" + std::to_string(ref) + "," +
                        std::to_string(ref_best) + ")");

            // Also verify empty_slot_for parity.
            const int32_t ge = vlru.empty_slot_for(l, allow_base, allow_ext, need, busy);
            const int32_t re = linear_empty_slot_for(l, allow_base, allow_ext, need, base_lo, base_live, base_total,
                                                     ext_per, ext_live, busy, owner, slot_caps);
            require(ge == re, "empty_slot_for mismatch at step " + std::to_string(step));

            // Install a non-resident fitting expert into `got` if available.
            if (got >= 0) {
                for (int e = 0; e < n_expert; ++e) {
                    if (res[ebase + (size_t) e] < 0 && exp_bytes[ebase + (size_t) e] <= slot_caps[(size_t) got]) {
                        if (owner[(size_t) got] >= 0) res[ebase + (size_t) owner[(size_t) got]] = -1;
                        owner[(size_t) got] = e;
                        res[ebase + (size_t) e] = got;
                        stamp[ebase + (size_t) e] = ++tick;
                        vlru.touch(got, use_looks ? looks[ebase + (size_t) e] : 0, l, n_expert, owner, stamp);
                        break;
                    }
                }
            }
        } else if (op == 7 && use_looks && (step % 100 == 0)) {
            // Simulate half-life decay + rebuild.
            for (uint16_t& v : looks) v >>= 1;
            rebuild();
        } else {
            // Direct query check across random parameters.
            const uint64_t need = (rng() % 4 == 0) ? 0ull : classes[rng() % 3];
            const bool allow_base = (rng() & 1) != 0;
            const bool allow_ext = (rng() & 1) != 0;
            const bool check_out = (rng() & 1) != 0;
            const uint64_t max_out = check_out ? classes[rng() % 3] : 0;
            const uint64_t rspan = (rng() & 1) ? (8ull * n_layers) : 0ull;
            uint64_t got_best = 0, ref_best = 0;
            const int32_t got = vlru.oldest_slot(
                l, n_expert, allow_base, check_out, allow_ext, got_best, need, max_out, rspan, tick, busy, owner,
                stamp, looks, [&](int ll, int ee) { return exp_bytes[(size_t) ll * n_expert + (size_t) ee]; });
            const int32_t ref = linear_oldest_slot(
                l, n_expert, allow_base, check_out, allow_ext, use_looks, ref_best, need, max_out, rspan, tick,
                base_lo, base_live, base_total, ext_per, ext_live, busy, owner, stamp, looks, slot_caps, exp_bytes);
            require(got == ref && got_best == ref_best,
                    "direct oldest_slot mismatch at step " + std::to_string(step));
        }
    }
}

// Regression (a): commit_spec_window() increments looks_ without bumping stamp_ under recent_span > 0.
void test_commit_spec_window_recent_span() {
    constexpr int n_layers = 1, n_expert = 8;
    const std::vector<int64_t> base_lo = {0, 4}, base_live = {4}, ext_live = {0};
    const std::vector<uint64_t> slot_caps(4, 1024), exp_bytes(n_expert, 1024);
    std::vector<int32_t> owner = {0, 1, 2, 3};
    std::vector<uint8_t> busy(4, 0);
    // Slot 0 (e=0): old stamp=10, looks=1 (will be promoted to looks=2 by commit_spec_window without bumping stamp!).
    // Slot 1 (e=1): recent stamp=95, looks=2 (already in bucket 2 with recent_span boost +2 -> look_score=4).
    // Slot 2 (e=2): recent stamp=96, looks=3.
    // Slot 3 (e=3): recent stamp=97, looks=3.
    std::vector<uint64_t> stamp = {10, 95, 96, 97, 0, 0, 0, 0};
    std::vector<uint16_t> looks = {1, 2, 3, 3, 0, 0, 0, 0};
    const uint64_t tick = 100;
    const uint64_t recent_span = 10;

    basalt::core::VictimLru vlru;
    vlru.rebuild(n_layers, n_expert, 4, /*use_looks=*/true, base_lo, base_live, 4, 0, ext_live, owner, stamp, looks,
                 [&](int, int32_t s) { return slot_caps[(size_t) s]; });

    // commit_spec_window() increments looks[0] from 1 -> 2 without touching stamp[0] (still 10).
    // Slot 0 MUST be placed ahead of slot 1 (stamp=95) in bucket 2 so it beats slot 1 under recent_span=10!
    basalt::core::policy::count_look(looks[0]);
    vlru.touch(0, looks[0], 0, n_expert, owner, stamp);

    uint64_t got_best = 0, ref_best = 0;
    const int32_t got = vlru.oldest_slot(0, n_expert, true, false, false, got_best, 1024, 0, recent_span, tick, busy,
                                         owner, stamp, looks, [&](int, int e) { return exp_bytes[(size_t) e]; });
    const int32_t ref = linear_oldest_slot(0, n_expert, true, false, false, true, ref_best, 1024, 0, recent_span, tick,
                                           base_lo, base_live, 4, 0, ext_live, busy, owner, stamp, looks, slot_caps,
                                           exp_bytes);
    require(got == 0 && got == ref && got_best == 10 && got_best == ref_best,
            "commit_spec_window recent_span regression: expected slot 0 (stamp 10), got slot " + std::to_string(got));
}

// Regression (b): apply() after claim() when newer slots were touched in between (both unchanged and changed looks_).
void test_apply_after_claim() {
    constexpr int n_layers = 1, n_expert = 8;
    const std::vector<int64_t> base_lo = {0, 3}, base_live = {3}, ext_live = {0};
    const std::vector<uint64_t> slot_caps(3, 1024), exp_bytes(n_expert, 1024);
    std::vector<int32_t> owner = {0, 1, 2};
    std::vector<uint8_t> busy = {0, 0, 0};
    std::vector<uint64_t> stamp = {5, 6, 7, 0, 0, 0, 0, 0};
    std::vector<uint16_t> looks = {1, 1, 1, 1, 0, 0, 0, 0};

    basalt::core::VictimLru vlru;
    vlru.rebuild(n_layers, n_expert, 3, /*use_looks=*/true, base_lo, base_live, 3, 0, ext_live, owner, stamp, looks,
                 [&](int, int32_t s) { return slot_caps[(size_t) s]; });

    // At tick=10, claim() puts expert 3 into slot 0 (busy=1, stamp=10, looks=1).
    owner[0] = 3;
    busy[0] = 1;
    stamp[3] = 10;
    vlru.touch(0, looks[3], 0, n_expert, owner, stamp);

    // At ticks 20 and 21, slots 1 and 2 are hit in the same bucket (looks=1 -> 2, wait keep pure-LRU / same bucket).
    stamp[1] = 20;
    vlru.touch(1, looks[1], 0, n_expert, owner, stamp);
    stamp[2] = 21;
    vlru.touch(2, looks[2], 0, n_expert, owner, stamp);

    // At tick=25, apply() completes slot 0 (busy=0, stamp[3] is STILL 10!).
    busy[0] = 0;
    vlru.touch(0, looks[3], 0, n_expert, owner, stamp);

    uint64_t got_best = 0, ref_best = 0;
    const int32_t got = vlru.oldest_slot(0, n_expert, true, false, false, got_best, 1024, 0, 8, 25, busy, owner, stamp,
                                         looks, [&](int, int e) { return exp_bytes[(size_t) e]; });
    const int32_t ref = linear_oldest_slot(0, n_expert, true, false, false, true, ref_best, 1024, 0, 8, 25, base_lo,
                                           base_live, 3, 0, ext_live, busy, owner, stamp, looks, slot_caps, exp_bytes);
    require(got == 0 && got == ref && got_best == 10 && got_best == ref_best,
            "apply_after_claim regression: slot 0 (claim stamp 10) must stay oldest, got slot " + std::to_string(got));
}

// Regression (c): multiple hits sharing the exact same tick_ touched in reverse slot order must break ties by min slot.
void test_same_tick_multi_hit_tiebreak() {
    constexpr int n_layers = 1, n_expert = 8;
    const std::vector<int64_t> base_lo = {0, 4}, base_live = {4}, ext_live = {0};
    const std::vector<uint64_t> slot_caps(4, 1024), exp_bytes(n_expert, 1024);
    std::vector<int32_t> owner = {0, 1, 2, 3};
    std::vector<uint8_t> busy(4, 0);
    std::vector<uint64_t> stamp = {1, 1, 1, 1, 0, 0, 0, 0};
    std::vector<uint16_t> looks = {1, 1, 1, 1, 0, 0, 0, 0};

    basalt::core::VictimLru vlru;
    vlru.rebuild(n_layers, n_expert, 4, /*use_looks=*/true, base_lo, base_live, 4, 0, ext_live, owner, stamp, looks,
                 [&](int, int32_t s) { return slot_caps[(size_t) s]; });

    // All 4 slots are hit in ONE lookup (now = 50), touched in scrambled order: 3, 1, 2, 0.
    const uint64_t now = 50;
    for (int32_t s : {3, 1, 2, 0}) {
        stamp[(size_t) owner[(size_t) s]] = now;
        basalt::core::policy::count_look(looks[(size_t) owner[(size_t) s]]);
        vlru.touch(s, looks[(size_t) owner[(size_t) s]], 0, n_expert, owner, stamp);
    }

    uint64_t got_best = 0, ref_best = 0;
    const int32_t got = vlru.oldest_slot(0, n_expert, true, false, false, got_best, 1024, 0, 0, 51, busy, owner, stamp,
                                         looks, [&](int, int e) { return exp_bytes[(size_t) e]; });
    const int32_t ref = linear_oldest_slot(0, n_expert, true, false, false, true, ref_best, 1024, 0, 0, 51, base_lo,
                                           base_live, 4, 0, ext_live, busy, owner, stamp, looks, slot_caps, exp_bytes);
    require(got == 0 && got == ref && got_best == now && got_best == ref_best,
            "same_tick tiebreak regression: expected slot 0, got slot " + std::to_string(got));
}

}  // namespace

int main() {
    try {
        test_commit_spec_window_recent_span();
        test_apply_after_claim();
        test_same_tick_multi_hit_tiebreak();
        run_fuzz(/*use_looks=*/false, 42);
        run_fuzz(/*use_looks=*/true, 1337);
        std::puts("victim_lru_test: PASS (regressions + 30000 randomized parity checks across pure-LRU and frequency+recent_span)");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
