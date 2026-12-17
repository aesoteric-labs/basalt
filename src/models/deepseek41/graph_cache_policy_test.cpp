// src/models/deepseek41/graph_cache_policy_test.cpp - CPU unit test for DeepSeek-V4.1 bounded CUDA graph policies.
#include "models/deepseek41/graph_cache_policy.hpp"

#include <cstdio>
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
    }

    if (g_fail) return 1;
    std::printf("ds41_graph_cache_policy_test: ok\n");
    return 0;
}
