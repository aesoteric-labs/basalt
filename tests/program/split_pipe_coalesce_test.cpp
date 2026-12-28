// tests/program/split_pipe_coalesce_test.cpp - SplitPipeStageCost effective observation, bounded m=2 probing,
// and zero-drain pending_coalesce merging ((1,1,1,1) -> (2,1,1), (1,1,1,1,1) -> (2,2,1)) with edge cases (CPU only).
#include "split_pipe_fixture.hpp"

using namespace basalt::program::serve;
using namespace basalt::program::serve::test_split_pipe;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// 1. Effective bottleneck observation includes final-stage post-processing + drafting:
//    stages take 1.0 ms each, drafting takes 3.0 ms (m=1) / 3.2 ms (m=2). SplitPipeStageCost must observe
//    ~4.0 ms (stage2 + draft) rather than 1.0 ms, and C=4 settles into coalesced K=3 ((2,1,1)).
void test_effective_stage2_plus_draft_observation() {
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    mdl.stage_delay_us = [](int, int) { return 1000; };
    mdl.draft_delay_us = [](int n) { return n <= 1 ? 3000 : 3200; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, 4, opts, mf, err_s, nv, pv);
    for (int b = 0; b < 4; ++b) rt.activate_slot(b, 48, 100 + b * 1000);

    CHECK(run_to_completion(rt));
    const SplitPipeStageCost* sc = rt.pipe_stage_cost();
    CHECK(sc != nullptr);
    CHECK(sc->seen[1] >= 2 && sc->seen[2] >= 2);
    CHECK(sc->ewma[1] >= 3.2 && sc->ewma[2] >= 3.4);
    // Steady-state batches must include m=2 jobs (K=3 (2,1,1) beats K=4 (1,1,1,1): 3*4.2 < 4*4.0).
    int m2_count = 0;
    for (int sz : mdl.stage0_batch_sizes)
        if (sz == 2) ++m2_count;
    CHECK(m2_count >= 6);
    CHECK(mdl.stage_overlap_violations.load() == 0);
    CHECK(mdl.slot_overlap_violations.load() == 0);
    CHECK(mdl.handoff_parity_violations.load() == 0);
}

// 2. Dynamic zero-drain coalescing via pending_coalesce:
//    Start in an under-coalesced all-m=1 regime (steep m=2 phase), then switch to weight-bound m=2 cost
//    mid-flight WITHOUT draining. Verify (1,1,1,1) -> (2,1,1) for C=4 and (1,1,1,1,1) -> (2,2,1) for C=5.
void test_dynamic_coalesce_without_drain(int C) {
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    std::atomic<bool> weight_bound{false};
    mdl.stage_delay_us = [&](int, int n) {
        if (!weight_bound.load(std::memory_order_acquire)) {
            return n <= 1 ? 1000 : 3200;   // steep: forces K = C all-m=1 steady state after probe
        }
        return n <= 1 ? 3000 : 3100;       // weight-bound: optimal K = 3 ((2,1,1) for C=4, (2,2,1) for C=5)
    };
    mdl.draft_delay_us = [](int) { return 200; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, C, opts, mf, err_s, nv, pv);
    const int64_t target_tokens = 180;   // 30 full windows per slot so both phases reach steady state
    for (int b = 0; b < C; ++b) rt.activate_slot(b, target_tokens, 200 + b * 1000);

    // Phase 1: run until the ring has un-coalesced into C separate m=1 jobs (inflight_jobs == C - 1).
    bool reached_all_m1 = false;
    for (int r = 0; r < 24; ++r) {
        CHECK(rt.batch_round());
        sync_completed_slot_flags(rt);
        if (rt.pipe_inflight_jobs() == C - 1) {
            reached_all_m1 = true;
            if (r >= 10) break;
        }
    }
    CHECK(reached_all_m1);
    CHECK(rt.pipeline_async_active());

    // Phase 2: switch cost profile mid-flight with ZERO drain.
    size_t phase2_start = 0;
    {
        std::lock_guard<std::mutex> lk(mdl.log_mu);
        phase2_start = mdl.stage0_batch_sizes.size();
    }
    weight_bound.store(true, std::memory_order_release);

    bool saw_pending_hold = false;
    bool reached_coalesced_k3 = false;
    for (int r = 0; r < 400; ++r) {
        bool any = false;
        for (const auto& sl : rt.bs)
            if (sl.active) any = true;
        if (!any && !rt.pipeline_async_active()) break;
        CHECK(rt.batch_round());
        sync_completed_slot_flags(rt);
        if (rt.pipe_pending_coalesce_count() > 0) saw_pending_hold = true;
        int active_cnt = 0;
        for (const auto& sl : rt.bs)
            if (sl.active) ++active_cnt;
        if (active_cnt == C && rt.pipe_inflight_jobs() == 2 && rt.pipe_pending_coalesce_count() == 0) {
            reached_coalesced_k3 = true;
        }
    }
    CHECK(saw_pending_hold);
    CHECK(reached_coalesced_k3);
    int phase2_m2 = 0;
    {
        std::lock_guard<std::mutex> lk(mdl.log_mu);
        for (size_t i = phase2_start; i < mdl.stage0_batch_sizes.size(); ++i)
            if (mdl.stage0_batch_sizes[i] == 2) ++phase2_m2;
    }
    CHECK(phase2_m2 >= (C == 4 ? 6 : 12));
    for (int b = 0; b < C; ++b) {
        CHECK(!rt.bs[(size_t) b].active);
        CHECK(rt.bs[(size_t) b].produced == target_tokens);
    }
    CHECK(mdl.stage_overlap_violations.load() == 0);
    CHECK(mdl.slot_overlap_violations.load() == 0);
    CHECK(mdl.handoff_parity_violations.load() == 0);
    CHECK(mdl.stage_order_violations.load() == 0);
}

// 3. Edge cases while pending_coalesce is active:
//    (a) another slot finishes (max_new reached) during the hold tick -> held slot flushes on next tick (no starvation);
//    (b) BSTOP cancels a slot while pending_coalesce holds a slot -> clean cancel and completion;
//    (c) drain_split_pipeline() while pending_coalesce is non-empty -> clears pending_coalesce and finishes all slots.
void test_pending_coalesce_edge_cases() {
    for (int mode = 0; mode < 3; ++mode) {
        SharedPipeModel mdl;
        mdl.n_stages = 3;
        mdl.draft_stage = 2;
        std::atomic<bool> weight_bound{false};
        mdl.stage_delay_us = [&](int, int n) {
            if (!weight_bound.load(std::memory_order_acquire)) return n <= 1 ? 800 : 2800;
            return n <= 1 ? 2600 : 2700;
        };
        mdl.draft_delay_us = [](int) { return 150; };

        basalt::program::CommonOptions opts{};
        basalt::core::ModelFile mf{};
        std::string err_s;
        int64_t nv = 32000;
        std::optional<basalt::program::grammar::PackVocab> pv{};
        TestSplitRuntime rt(mdl, 4, opts, mf, err_s, nv, pv);
        const int64_t target = 144;
        for (int b = 0; b < 4; ++b) rt.activate_slot(b, target, 400 + b * 1000);

        // Drive into all-m=1 first, then flip to weight-bound until pending_coalesce holds a slot.
        for (int r = 0; r < 14; ++r) {
            CHECK(rt.batch_round());
            sync_completed_slot_flags(rt);
        }
        weight_bound.store(true, std::memory_order_release);
        bool triggered_hold = false;
        for (int r = 0; r < 60; ++r) {
            CHECK(rt.batch_round());
            sync_completed_slot_flags(rt);
            if (rt.pipe_pending_coalesce_count() > 0) {
                triggered_hold = true;
                break;
            }
        }
        CHECK(triggered_hold);

        if (mode == 0) {
            // (a) Make all currently in-flight slots finish on their next window while 1 slot is held.
            for (int b = 0; b < 4; ++b) {
                if (rt.pipeline_slot_inflight(b)) rt.bs[(size_t) b].max_new = rt.bs[(size_t) b].produced + 6;
            }
            CHECK(run_to_completion(rt));
            for (int b = 0; b < 4; ++b) {
                CHECK(!rt.bs[(size_t) b].active);
                CHECK(rt.bs[(size_t) b].produced == rt.bs[(size_t) b].max_new);
            }
        } else if (mode == 1) {
            // (b) BSTOP the held slot (not in flight) while pending_coalesce holds it.
            int held_b = -1;
            for (int b = 0; b < 4; ++b)
                if (!rt.pipeline_slot_inflight(b) && rt.bs[(size_t) b].active) held_b = b;
            CHECK(held_b >= 0);
            rt.bs[(size_t) held_b].stop = true;
            CHECK(run_to_completion(rt));
            CHECK(!rt.bs[(size_t) held_b].active);
            CHECK(rt.bs[(size_t) held_b].produced < target);
            for (int b = 0; b < 4; ++b)
                if (b != held_b) CHECK(rt.bs[(size_t) b].produced == target);
        } else {
            // (c) Drain immediately while pending_coalesce is non-empty, then resume and finish all 4 slots.
            CHECK(rt.drain_split_pipeline());
            sync_completed_slot_flags(rt);
            CHECK(!rt.pipeline_async_active());
            CHECK(rt.pipe_pending_coalesce_count() == 0);
            CHECK(run_to_completion(rt));
            for (int b = 0; b < 4; ++b) {
                CHECK(!rt.bs[(size_t) b].active);
                CHECK(rt.bs[(size_t) b].produced == target);
            }
        }
        CHECK(rt.pipe_pending_coalesce_count() == 0);
        CHECK(mdl.stage_overlap_violations.load() == 0);
        CHECK(mdl.slot_overlap_violations.load() == 0);
        CHECK(mdl.handoff_parity_violations.load() == 0);
        CHECK(mdl.stage_order_violations.load() == 0);
    }
}

// 4. Regression for C=6 joining a 6th slot into steady-state 5-slot (2,2,1) ring -> (2,2,1,1):
//    must wait until the two m=1 jobs are adjacent in FIFO order instead of oscillating against m=2 jobs,
//    and converge cleanly to (2,2,2) with zero drains.
void test_c6_join_into_221_converges_without_oscillation() {
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    mdl.stage_delay_us = [](int, int n) { return n <= 1 ? 1500 : 1600; };
    mdl.draft_delay_us = [](int) { return 200; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, 6, opts, mf, err_s, nv, pv);
    const int64_t target = 120;
    for (int b = 0; b < 5; ++b) rt.activate_slot(b, target, 600 + b * 1000);

    // Prime and run steady-state C=5 (2,2,1) until an m=2 job is next to return (creating [1] | [2,2,1] on join).
    for (int r = 0; r < 6; ++r) {
        CHECK(rt.batch_round());
        sync_completed_slot_flags(rt);
    }
    // Activate the 6th slot mid-flight without draining.
    rt.activate_slot(5, target, 6600);

    int pending_holds = 0;
    bool converged_222 = false;
    for (int r = 0; r < 240; ++r) {
        bool any = false;
        for (const auto& sl : rt.bs)
            if (sl.active) any = true;
        if (!any && !rt.pipeline_async_active()) break;
        CHECK(rt.batch_round());
        sync_completed_slot_flags(rt);
        if (rt.pipe_pending_coalesce_count() > 0) ++pending_holds;
        int active_cnt = 0;
        for (const auto& sl : rt.bs)
            if (sl.active) ++active_cnt;
        if (active_cnt == 6 && rt.pipe_inflight_jobs() == 2 && rt.pipe_pending_coalesce_count() == 0) {
            converged_222 = true;
        }
    }
    CHECK(converged_222);
    // Must converge with at most a tiny bounded number of holds (never oscillating every few ticks).
    CHECK(pending_holds <= 3);
    for (int b = 0; b < 6; ++b) {
        CHECK(!rt.bs[(size_t) b].active);
        CHECK(rt.bs[(size_t) b].produced == target);
    }
    CHECK(mdl.stage_overlap_violations.load() == 0);
    CHECK(mdl.slot_overlap_violations.load() == 0);
    CHECK(mdl.handoff_parity_violations.load() == 0);
    CHECK(mdl.stage_order_violations.load() == 0);
}

// 5. Async m=1 draft_begin + draft_end parity:
//    Reproduces real Session::draft_batch(count==1) returning immediately while draft_end() waits for the GPU,
//    whereas count>=2 runs synchronously in draft_batch(). Verifies SplitPipeStageCost captures the full
//    stage + draft_end duration for m=1 (no 3-4x m=2/m=1 distortion), decode_busy_s includes draft_end, and
//    C=5 coalesces cleanly into K=3 ((2,2,1)).
void test_async_m1_draft_end_coalesces_c5() {
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    mdl.async_m1_draft = true;
    mdl.stage_delay_us = [](int st, int n) {
        if (n <= 1) return st == 2 ? 1100 : 1200;
        return st == 2 ? 1500 : 1600;
    };
    mdl.draft_delay_us = [](int n) { return n <= 1 ? 2200 : 2800; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, 5, opts, mf, err_s, nv, pv);
    const int64_t target = 72;   // 12 full windows per slot
    for (int b = 0; b < 5; ++b) rt.activate_slot(b, target, 500 + b * 1000);

    CHECK(run_to_completion(rt));
    const SplitPipeStageCost* sc = rt.pipe_stage_cost();
    CHECK(sc != nullptr);
    CHECK(sc->seen[1] >= 2 && sc->seen[2] >= 2);
    // m=1 effective stage cost must include the 2.2 ms async draft_end wait (~3.3 ms total, not ~1.2 ms).
    CHECK(sc->ewma[1] >= 2.7);
    CHECK(sc->ewma[2] < sc->ewma[1] * 1.65);
    CHECK(sc->rt_seen[1] >= 2 && sc->rt_seen[2] >= 2);
    CHECK(sc->rt_ewma[1] > sc->ewma[1]);
    // C=5 must sustain coalesced K=3 ((2,2,1)) rather than de-coalescing into all-m=1.
    int m2_count = 0;
    for (int sz : mdl.stage0_batch_sizes)
        if (sz == 2) ++m2_count;
    CHECK(m2_count >= 16);
    // decode_busy_s excludes drafting symmetrically for both m=1 (async draft_end) and m>=2 (sync draft_batch),
    // while gap_work_ms includes drafting for both -> gap_work_ms must exceed decode_busy_s by the drafting work.
    CHECK(rt.decode_busy_s * 1000.0 <= rt.gap_work_ms + 1e-3);
    CHECK(rt.gap_work_ms - rt.decode_busy_s * 1000.0 >= 40.0);
    CHECK(mdl.stage_overlap_violations.load() == 0);
    CHECK(mdl.slot_overlap_violations.load() == 0);
    CHECK(mdl.handoff_parity_violations.load() == 0);
    CHECK(mdl.stage_order_violations.load() == 0);

    // Paired m=1-only check (C=3, S=3): async draft_end must NOT inflate decode_busy_s relative to sync draft_batch.
    auto run_c3_busy = [](bool async_m1) {
        SharedPipeModel m3;
        m3.n_stages = 3;
        m3.draft_stage = 2;
        m3.async_m1_draft = async_m1;
        m3.stage_delay_us = [](int, int) { return 800; };
        m3.draft_delay_us = [](int) { return 2400; };
        basalt::program::CommonOptions o3{};
        basalt::core::ModelFile mf3{};
        std::string e3;
        int64_t nv3 = 32000;
        std::optional<basalt::program::grammar::PackVocab> pv3{};
        TestSplitRuntime r3(m3, 3, o3, mf3, e3, nv3, pv3);
        for (int b = 0; b < 3; ++b) r3.activate_slot(b, 36, 700 + b * 1000);
        CHECK(run_to_completion(r3));
        CHECK(r3.gap_work_ms - r3.decode_busy_s * 1000.0 >= 30.0);
        return r3.decode_busy_s * 1000.0;
    };
    const double busy_async = run_c3_busy(true);
    const double busy_sync = run_c3_busy(false);
    // Async m=1 decode_busy_s must exclude the 2.4 ms draft_end just like sync m=1 excludes draft_batch.
    CHECK(busy_async < busy_sync * 1.6 + 15.0);
}

// 6. Measured round-trip work (`rt_ewma`) avoids overestimating cycle latency when stages are asymmetric,
//    while preserving symmetric-stage behavior and anchor-scaled rt_estimate before m=2 is observed.
void test_asymmetric_stage_rt_cost_unlocks_coalesce() {
    SplitPipeStageCost asym{};
    asym.observe(1, 30.0, 55.0);
    asym.observe(2, 42.0, 77.0);
    CHECK(split_pipe_ring_cycle_cost(4, 3, 3, asym) < 103.0);
    CHECK(split_pipe_ring_cycle_cost(4, 3, 4, asym) > 119.0);
    CHECK(split_pipeline_ring_groups_count(4, 3, asym) == 3);
    CHECK(split_pipeline_ring_groups_count(5, 3, asym) == 3);
    CHECK(split_pipeline_ring_groups_count(6, 3, asym) == 3);

    // Symmetric stages with rt_ewma (3x stage time): C=4 still picks K=4 (120 ms < 126 ms).
    SplitPipeStageCost sym{};
    sym.observe(1, 30.0, 90.0);
    sym.observe(2, 42.0, 126.0);
    CHECK(split_pipe_ring_cycle_cost(4, 3, 3, sym) > 125.0);
    CHECK(split_pipe_ring_cycle_cost(4, 3, 4, sym) < 121.0);
    CHECK(split_pipeline_ring_groups_count(4, 3, sym) == 4);

    // Anchor-scaled rt_estimate when rt_seen[1] > 0 && rt_seen[2] == 0: scales by prior_scale(2)/prior_scale(1) = 1.5.
    SplitPipeStageCost anchor_only{};
    anchor_only.observe(1, 30.0, 55.0);
    CHECK(anchor_only.rt_seen[1] == 1 && anchor_only.rt_seen[2] == 0);
    const double rt2 = anchor_only.rt_estimate(2, 3);
    CHECK(rt2 > 82.0 && rt2 < 83.0);   // 55.0 * 1.5 = 82.5 >= estimate(2) (45.0)
    CHECK(rt2 >= anchor_only.estimate(2));

    // Without rt observations (2-arg observe), falls back to n_stages * estimate(hi) (backward-compatible).
    SplitPipeStageCost no_rt{};
    no_rt.observe(1, 30.0);
    no_rt.observe(2, 42.0);
    CHECK(split_pipe_ring_cycle_cost(4, 3, 3, no_rt) > 125.0);
    CHECK(split_pipeline_ring_groups_count(4, 3, no_rt) == 4);
}

}  // namespace

int main() {
    test_effective_stage2_plus_draft_observation();
    test_dynamic_coalesce_without_drain(4);
    test_dynamic_coalesce_without_drain(5);
    test_pending_coalesce_edge_cases();
    test_c6_join_into_221_converges_without_oscillation();
    test_async_m1_draft_end_coalesces_c5();
    test_asymmetric_stage_rt_cost_unlocks_coalesce();
    if (g_fail) {
        std::printf("split_pipe_coalesce_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("split_pipe_coalesce_test: all passed\n");
    return 0;
}
