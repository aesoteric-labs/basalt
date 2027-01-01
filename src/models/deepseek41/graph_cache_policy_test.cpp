// src/models/deepseek41/graph_cache_policy_test.cpp - CPU unit test for DeepSeek-V4.1 bounded CUDA graph policies.
#include "models/deepseek41/graph_cache_policy.hpp"

#include <cstdio>
#include <set>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

struct MockSession {
    int id = 0;
    int live_graphs_card0 = 0;
    int live_graphs_card1 = 0;
    int release_calls = 0;
    int total_destroyed = 0;

    int live_total() const { return live_graphs_card0 + live_graphs_card1; }

    void release() {
        ++release_calls;
        total_destroyed += live_graphs_card0 + live_graphs_card1;
        live_graphs_card0 = 0;
        live_graphs_card1 = 0;
    }
};

enum class MockErr { Ok, Oom, Invalid };

}  // namespace

int main() {
    // 1. SoloGraphOwner: single-session ownership transfer, destruction counts, and destructor relinquish
    {
        SoloGraphOwner<MockSession> owner;
        std::vector<MockSession> sessions(16);
        for (int i = 0; i < 16; ++i) sessions[(size_t) i].id = i;

        int callback_count = 0;
        bool current_cleared_during_release = true;
        const auto acquire_session = [&](MockSession& s, int add_c0, int add_c1) {
            const bool evicted = owner.acquire(&s, [&](MockSession* prev) {
                if (owner.current != nullptr) current_cleared_during_release = false;
                ++callback_count;
                prev->release();
            });
            s.live_graphs_card0 += add_c0;
            s.live_graphs_card1 += add_c1;
            return evicted;
        };

        // First owner acquires without eviction
        CHECK(!acquire_session(sessions[0], 40, 40));
        CHECK(owner.current == &sessions[0]);
        CHECK(callback_count == 0);
        CHECK(sessions[0].live_total() == 80);

        // Same owner re-acquiring is a no-op
        CHECK(!acquire_session(sessions[0], 10, 10));
        CHECK(callback_count == 0);
        CHECK(sessions[0].live_total() == 100);

        // Rotate solo execution across all 16 sessions: at most 1 session holds live graphs at any time
        for (int i = 1; i < 16; ++i) {
            CHECK(acquire_session(sessions[(size_t) i], 32, 24));
            CHECK(owner.current == &sessions[(size_t) i]);
            int owners_with_graphs = 0;
            for (const MockSession& s : sessions)
                if (s.live_total() > 0) ++owners_with_graphs;
            CHECK(owners_with_graphs == 1);
        }
        CHECK(callback_count == 15);
        CHECK(current_cleared_during_release);
        CHECK(sessions[0].release_calls == 1 && sessions[0].total_destroyed == 100);
        for (int i = 1; i < 15; ++i) {
            CHECK(sessions[(size_t) i].release_calls == 1);
            CHECK(sessions[(size_t) i].total_destroyed == 56);
        }
        CHECK(sessions[15].release_calls == 0 && sessions[15].live_total() == 56);

        // Relinquish by a non-owner does nothing; relinquish by the current owner clears without callback
        owner.relinquish(&sessions[3]);
        CHECK(owner.current == &sessions[15]);
        owner.relinquish(&sessions[15]);
        CHECK(owner.current == nullptr);
        CHECK(!acquire_session(sessions[2], 12, 0));
        CHECK(callback_count == 15);
        CHECK(owner.current == &sessions[2]);

        // clear(...) releases the current owner (e.g., on /sleep, /v1/vram, or dynamic vision load) and is idempotent
        bool cleared_before_cb = true;
        CHECK(owner.clear([&](MockSession* prev) {
            if (owner.current != nullptr) cleared_before_cb = false;
            ++callback_count;
            prev->release();
        }));
        CHECK(cleared_before_cb);
        CHECK(owner.current == nullptr);
        CHECK(callback_count == 16);
        CHECK(sessions[2].live_total() == 0 && sessions[2].release_calls == 2);
        CHECK(!owner.clear([&](MockSession*) { ++callback_count; }));
        CHECK(callback_count == 16);
    }

    // 2. BatchGraphLru<kDsparkMaxCachedBatchSizes> (cap=4): LRU eviction order, touch-on-hit, erase, pop_lru_other
    {
        CHECK(kDsparkMaxCachedBatchSizes == 4);
        BatchGraphLru<kDsparkMaxCachedBatchSizes> lru;
        CHECK(lru.size() == 0);
        CHECK(!lru.contains(2));

        // Fill up to cap=4: S = 2, 3, 4, 5 -> MRU-to-LRU [5, 4, 3, 2]
        CHECK(lru.touch(2) == -1);
        CHECK(lru.touch(3) == -1);
        CHECK(lru.touch(4) == -1);
        CHECK(lru.touch(5) == -1);
        CHECK(lru.size() == 4);
        CHECK(lru.keys[0] == 5 && lru.keys[1] == 4 && lru.keys[2] == 3 && lru.keys[3] == 2);

        // Touch-on-hit moves 2 to MRU without evicting -> [2, 5, 4, 3]
        CHECK(lru.touch(2) == -1);
        CHECK(lru.size() == 4);
        CHECK(lru.keys[0] == 2 && lru.keys[1] == 5 && lru.keys[2] == 4 && lru.keys[3] == 3);

        // Inserting 6 evicts LRU victim 3 (not 2) -> [6, 2, 5, 4]
        CHECK(lru.touch(6) == 3);
        CHECK(lru.size() == 4);
        CHECK(!lru.contains(3) && lru.contains(6) && lru.contains(2));
        CHECK(lru.keys[0] == 6 && lru.keys[1] == 2 && lru.keys[2] == 5 && lru.keys[3] == 4);

        // Sweep S = 7..16: size never exceeds 4 and victims leave in strict LRU order
        const int expected_victims[] = {4, 5, 2, 6, 7, 8, 9, 10, 11, 12};
        for (int s = 7; s <= 16; ++s) {
            const int v = lru.touch(s);
            CHECK(v == expected_victims[s - 7]);
            CHECK(lru.size() == 4);
        }
        // Remaining cached sizes: [16, 15, 14, 13]
        CHECK(lru.keys[0] == 16 && lru.keys[1] == 15 && lru.keys[2] == 14 && lru.keys[3] == 13);

        // erase removes an interior entry cleanly and ignores absent entries
        CHECK(!lru.erase(99));
        CHECK(lru.erase(15));
        CHECK(lru.size() == 3);
        CHECK(lru.keys[0] == 16 && lru.keys[1] == 14 && lru.keys[2] == 13);

        // pop_lru_other(14) evicts 13 then 16, preserving 14
        CHECK(lru.pop_lru_other(14) == 13);
        CHECK(lru.pop_lru_other(14) == 16);
        CHECK(lru.pop_lru_other(14) == -1);
        CHECK(lru.size() == 1 && lru.contains(14));

        // pop_lru_other(-1) evicts everything (used by solo drafter OOM eviction)
        CHECK(lru.pop_lru_other(-1) == 14);
        CHECK(lru.pop_lru_other(-1) == -1);
        CHECK(lru.size() == 0);

        lru.touch(2);
        lru.touch(3);
        lru.clear();
        CHECK(lru.size() == 0);
    }

    // 3. instantiate_with_oom_fallback state machine
    {
        const auto is_ok = [](MockErr e) { return e == MockErr::Ok; };
        const auto is_oom = [](MockErr e) { return e == MockErr::Oom; };

        // (a) Immediate success
        {
            bool warned = true;
            MockErr st = MockErr::Invalid;
            int inst_calls = 0, evict_calls = 0;
            const GraphInstantiateResult r = instantiate_with_oom_fallback(
                warned, st,
                [&]() { ++inst_calls; return MockErr::Ok; },
                is_ok, is_oom,
                [&]() { ++evict_calls; return true; });
            CHECK(r.outcome == GraphInstantiateOutcome::Ready);
            CHECK(!r.evicted && !r.retried && !r.warn_eager);
            CHECK(!warned && st == MockErr::Ok);
            CHECK(inst_calls == 1 && evict_calls == 0);
        }

        // (b) Non-OOM failure does not evict or retry
        {
            bool warned = false;
            MockErr st = MockErr::Ok;
            int inst_calls = 0, evict_calls = 0;
            const GraphInstantiateResult r = instantiate_with_oom_fallback(
                warned, st,
                [&]() { ++inst_calls; return MockErr::Invalid; },
                is_ok, is_oom,
                [&]() { ++evict_calls; return true; });
            CHECK(r.outcome == GraphInstantiateOutcome::Failed);
            CHECK(!r.evicted && !r.retried && !r.warn_eager);
            CHECK(!warned && st == MockErr::Invalid);
            CHECK(inst_calls == 1 && evict_calls == 0);
        }

        // (c) OOM -> eviction frees graphs -> single retry succeeds
        {
            bool warned = true;
            MockErr st = MockErr::Ok;
            int inst_calls = 0, evict_calls = 0;
            const GraphInstantiateResult r = instantiate_with_oom_fallback(
                warned, st,
                [&]() { return ++inst_calls == 1 ? MockErr::Oom : MockErr::Ok; },
                is_ok, is_oom,
                [&]() { ++evict_calls; return true; });
            CHECK(r.outcome == GraphInstantiateOutcome::Ready);
            CHECK(r.evicted && r.retried && !r.warn_eager);
            CHECK(!warned && st == MockErr::Ok);
            CHECK(inst_calls == 2 && evict_calls == 1);
        }

        // (d) Persistent OOM: first call evicts, retries once, warns once; second call with nothing to evict
        // skips redundant retry and suppresses duplicate warning; later success re-arms the warning.
        {
            bool warned = false;
            bool has_cached = true;
            MockErr st = MockErr::Ok;
            int inst_calls = 0, evict_calls = 0;

            const GraphInstantiateResult r1 = instantiate_with_oom_fallback(
                warned, st,
                [&]() { ++inst_calls; return MockErr::Oom; },
                is_ok, is_oom,
                [&]() {
                    ++evict_calls;
                    if (!has_cached) return false;
                    has_cached = false;
                    return true;
                });
            CHECK(r1.outcome == GraphInstantiateOutcome::FallbackEager);
            CHECK(r1.evicted && r1.retried && r1.warn_eager);
            CHECK(warned && st == MockErr::Oom);
            CHECK(inst_calls == 2 && evict_calls == 1);

            const GraphInstantiateResult r2 = instantiate_with_oom_fallback(
                warned, st,
                [&]() { ++inst_calls; return MockErr::Oom; },
                is_ok, is_oom,
                [&]() {
                    ++evict_calls;
                    return has_cached;
                });
            CHECK(r2.outcome == GraphInstantiateOutcome::FallbackEager);
            CHECK(!r2.evicted && !r2.retried && !r2.warn_eager);
            CHECK(warned && inst_calls == 3 && evict_calls == 2);

            // Recovery resets `warned`
            const GraphInstantiateResult r3 = instantiate_with_oom_fallback(
                warned, st,
                [&]() { ++inst_calls; return MockErr::Ok; },
                is_ok, is_oom,
                [&]() { ++evict_calls; return false; });
            CHECK(r3.outcome == GraphInstantiateOutcome::Ready && !warned);

            // Subsequent OOM episode warns once again
            const GraphInstantiateResult r4 = instantiate_with_oom_fallback(
                warned, st,
                [&]() { ++inst_calls; return MockErr::Oom; },
                is_ok, is_oom,
                [&]() { ++evict_calls; return false; });
            CHECK(r4.outcome == GraphInstantiateOutcome::FallbackEager && r4.warn_eager && warned);
        }

        // (e) OOM -> eviction -> retry hits non-OOM failure -> returns Failed with retry status
        {
            bool warned = false;
            MockErr st = MockErr::Ok;
            int inst_calls = 0;
            const GraphInstantiateResult r = instantiate_with_oom_fallback(
                warned, st,
                [&]() { return ++inst_calls == 1 ? MockErr::Oom : MockErr::Invalid; },
                is_ok, is_oom,
                [&]() { return true; });
            CHECK(r.outcome == GraphInstantiateOutcome::Failed);
            CHECK(r.evicted && r.retried && !r.warn_eager);
            CHECK(!warned && st == MockErr::Invalid && inst_calls == 2);
        }

        // (f) PDL + OOM ordering (mirrors Session::run_graph):
        //   - OOM with PDL on evicts/retries or falls back eagerly WITHOUT disabling PDL (`pdl_force_off` stays false).
        //   - Non-OOM failure with PDL on disables PDL (`pdl_force_off = true`) and recaptures without PDL.
        {
            auto run_pdl_loop = [&](auto&& instantiate_for_pdl, bool& pdl_force_off, bool& warned, bool& has_graphs,
                                    int& eager_runs) {
                for (;;) {
                    const bool pdl_try = !pdl_force_off;
                    MockErr st = MockErr::Ok;
                    const GraphInstantiateResult r = instantiate_with_oom_fallback(
                        warned, st,
                        [&]() { return instantiate_for_pdl(pdl_try); },
                        is_ok, is_oom,
                        [&]() {
                            if (!has_graphs) return false;
                            has_graphs = false;
                            return true;
                        });
                    if (r.outcome == GraphInstantiateOutcome::Ready) {
                        has_graphs = true;
                        return true;
                    }
                    if (r.outcome == GraphInstantiateOutcome::FallbackEager) {
                        ++eager_runs;
                        return true;
                    }
                    if (pdl_try) {
                        pdl_force_off = true;
                        continue;
                    }
                    return false;
                }
            };

            // OOM recovered by eviction keeps PDL enabled
            {
                bool pdl_off = false, warned = false, has_graphs = true;
                int eager = 0, calls = 0;
                CHECK(run_pdl_loop([&](bool pdl) {
                    CHECK(pdl);
                    return ++calls == 1 ? MockErr::Oom : MockErr::Ok;
                }, pdl_off, warned, has_graphs, eager));
                CHECK(!pdl_off && has_graphs && eager == 0 && calls == 2);
            }

            // Persistent OOM falls back eagerly without disabling PDL
            {
                bool pdl_off = false, warned = false, has_graphs = true;
                int eager = 0, calls = 0;
                CHECK(run_pdl_loop([&](bool pdl) {
                    CHECK(pdl);
                    ++calls;
                    return MockErr::Oom;
                }, pdl_off, warned, has_graphs, eager));
                CHECK(!pdl_off && !has_graphs && warned && eager == 1 && calls == 2);
            }

            // Non-OOM failure with PDL on disables PDL and recaptures cleanly without PDL
            {
                bool pdl_off = false, warned = false, has_graphs = true;
                int eager = 0, calls = 0;
                CHECK(run_pdl_loop([&](bool pdl) {
                    ++calls;
                    return pdl ? MockErr::Invalid : MockErr::Ok;
                }, pdl_off, warned, has_graphs, eager));
                CHECK(pdl_off && has_graphs && !warned && eager == 0 && calls == 2);
            }
        }
    }

    // 4. Main-model batch CUDA graph LRU policy (kBatchMaxCachedBuckets = 16) & (R, lossy) key packing
    {
        CHECK(kBatchMaxCachedBuckets == 16);
        CHECK(batch_graph_key(1, false) != batch_graph_key(1, true));
        CHECK(batch_graph_key(8, false) == 16 && batch_graph_key(8, true) == 17);
        BatchGraphLru<kBatchMaxCachedBuckets> lru;
        for (int r = 1; r <= kBatchMaxCachedBuckets; ++r) CHECK(lru.touch(batch_graph_key(r, false)) == -1);
        CHECK(lru.size() == kBatchMaxCachedBuckets);
        // Touch R=1 (normal) so R=2 becomes LRU victim; inserting R=1 (lossy) must evict R=2 (normal)
        CHECK(lru.touch(batch_graph_key(1, false)) == -1);
        CHECK(lru.touch(batch_graph_key(1, true)) == batch_graph_key(2, false));
        CHECK(lru.size() == kBatchMaxCachedBuckets);
        CHECK(lru.contains(batch_graph_key(1, false)) && lru.contains(batch_graph_key(1, true)));
        CHECK(!lru.contains(batch_graph_key(2, false)));
        // Sweep past kBatchMaxCachedBuckets: size never exceeds kBatchMaxCachedBuckets
        for (int r = kBatchMaxCachedBuckets + 1; r <= kBatchMaxCachedBuckets + 16; ++r) {
            const int v = lru.touch(batch_graph_key(r, (r & 1) != 0));
            CHECK(v >= 0);
            CHECK(lru.size() == kBatchMaxCachedBuckets);
        }
    }

    // 5. batch_window_rows_class quantization: exact 1..6, canonical high-C widths, <= kBatchMaxCachedBuckets across 1..64
    {
        CHECK(batch_window_rows_class(0) == 0);
        CHECK(batch_window_rows_class(-1) == -1);
        std::set<int> distinct;
        int prev = 0;
        for (int r = 1; r <= 64; ++r) {
            const int q = batch_window_rows_class(r);
            CHECK(q >= 1 && q <= r);
            CHECK(q >= prev);
            CHECK(batch_window_rows_class(q) == q);
            if (r <= 6) CHECK(q == r);
            distinct.insert(q);
            prev = q;
        }
        CHECK((int) distinct.size() <= kBatchMaxCachedBuckets);
        CHECK((int) distinct.size() == 16);
        // Key operating points across C=1, 2, 4, 8, 16, 32 are preserved exactly
        for (int exact : {1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64})
            CHECK(batch_window_rows_class(exact) == exact);
        // Sweeping all R = 1..64 through BatchGraphLru<kBatchMaxCachedBuckets> produces zero evictions
        BatchGraphLru<kBatchMaxCachedBuckets> lru;
        for (int pass = 0; pass < 3; ++pass) {
            for (int r = 1; r <= 64; ++r) {
                const int key = batch_graph_key(batch_window_rows_class(r), false);
                CHECK(lru.touch(key) == -1);
            }
        }
        CHECK(lru.size() == (int) distinct.size());
    }

    if (g_fail) return 1;
    std::printf("ds41_graph_cache_policy_test: ok\n");
    return 0;
}
