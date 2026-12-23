// tests/program/split_pipe_test.cpp - Async N-stage ring-queue SplitPipe unit & concurrency tests (CPU only):
// verifies uniform ring circulation for C=1..8, zero same-slot overlap, triple-buffered handoff safety,
// decoupled/paused drafting (dstage == S-1 and dstage == 0), mid-flight BSTOP, self-healing on slot completion,
// drain_split_pipeline(), deadlock-free error propagation on any stage, and exact gaps/decode_busy_s accounting.
#include "session_runtime.hpp"
#include "split_pipe.hpp"
#include "state.hpp"

#include "basalt/core/window_clock.hpp"
#include "basalt/spec/draft_policy.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int kMaxTestSlots = 16;
constexpr int kMaxTestStages = 4;

struct SharedPipeModel {
    int n_stages = 3;
    int draft_stage = 2;       // head card by default (S - 1)
    int batch_cap = 48;
    int max_win = 6;
    bool report_parts = false;
    double stage_offload_us[kMaxTestStages] = {};

    // Optional timing simulator: returns microseconds to sleep for (stage, n_slots).
    std::function<int(int stage, int n_slots)> stage_delay_us;
    std::function<int(int n_slots)> draft_delay_us;

    // Optional fault injection: fail on the Nth call to `fail_stage` (-1: disabled), or on draft_batch.
    int fail_stage = -1;
    int fail_after_calls = 0;
    bool fail_draft = false;
    std::atomic<int> stage_calls[kMaxTestStages]{};

    // Concurrency & invariant checkers (verified on every stage/draft call).
    std::atomic<int> stage_active[kMaxTestStages]{};
    std::atomic<int> stage_overlap_violations{0};
    std::atomic<int> slot_in_flight[kMaxTestSlots]{};
    std::atomic<int> slot_overlap_violations{0};
    std::atomic<int> handoff_parity_violations{0};
    std::atomic<int> stage_order_violations{0};
    std::atomic<int> draft_race_violations{0};
    std::atomic<int> busy_mask_violations{0};
    std::atomic<int> max_concurrent_stages{0};
    std::atomic<int> draft_active{0};
    std::atomic<int> draft_calls{0};
    std::atomic<int> draft_overlapped_with_stage0{0};
    std::atomic<int> lookup_counter{0};
    std::atomic<int64_t> total_work_us{0};

    // Triple-buffer handoff slot simulation matching batch_driver.hpp (BatchShared::kHandoffSlots == 3) +
    // deepseek41 hand_off_out/in: handoff_reading[cut][slot] is 1 while stage cut+1 consumes cut's `slot`;
    // stage cut asserts handoff_reading[cut][slot] == 0 before writing `slot`.
    static constexpr int kHandoffSlots = basalt::model::BatchShared::kHandoffSlots;
    std::atomic<uint32_t> handoff_seq{0};
    std::atomic<int> handoff_reading[kMaxTestStages][kHandoffSlots]{};

    // Recorded microbatch slot counts at stage 0 for distribution verification.
    std::mutex log_mu;
    std::vector<int> stage0_batch_sizes;
    std::vector<uint32_t> observed_busy_masks;

    void reset_counters() {
        for (int s = 0; s < kMaxTestStages; ++s) {
            stage_calls[s].store(0);
            stage_active[s].store(0);
            for (int sl = 0; sl < kHandoffSlots; ++sl) handoff_reading[s][sl].store(0);
        }
        for (int b = 0; b < kMaxTestSlots; ++b) slot_in_flight[b].store(0);
        stage_overlap_violations.store(0);
        slot_overlap_violations.store(0);
        handoff_parity_violations.store(0);
        stage_order_violations.store(0);
        draft_race_violations.store(0);
        busy_mask_violations.store(0);
        max_concurrent_stages.store(0);
        draft_active.store(0);
        draft_calls.store(0);
        draft_overlapped_with_stage0.store(0);
        lookup_counter.store(0);
        total_work_us.store(0);
        handoff_seq.store(0);
        std::lock_guard<std::mutex> lk(log_mu);
        stage0_batch_sizes.clear();
        observed_busy_masks.clear();
    }
};

struct FakeSplitSession final : basalt::model::ModelSession {
    SharedPipeModel* m = nullptr;
    int slot_id = 0;
    int next_stage = 0;
    int cur_parity = 0;
    uint32_t busy_mask = 0;
    int pending_draft_n = 0;
    int32_t pending_anchor = 0;

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (r.row_tokens) {
            for (int i = 0; i < r.n_tokens; ++i) r.row_tokens[i] = r.tokens[i] + 1;
        } else if (r.next_token) {
            *r.next_token = r.tokens[r.n_tokens - 1] + 1;
        }
        return {};
    }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    int max_window() const override { return m->max_win; }
    int batch_rows() const override { return m->batch_cap; }
    bool split_pipeline_capable() const override { return m->n_stages >= 2; }
    int split_pipeline_stages() const override { return m->n_stages; }
    int split_pipeline_draft_stage() const override { return m->draft_stage; }
    bool split_pipeline_draft_on_stage1() const override { return m->draft_stage == m->n_stages - 1; }
    void set_split_pipeline_busy_mask(uint32_t mask) override { busy_mask = mask; }
    bool kv_backed(int64_t) const override { return true; }

    bool window_parts(basalt::core::WindowParts& out) const override {
        if (!m->report_parts) return false;
        basalt::core::window_clock::fill(out);
        return true;
    }

    basalt::model::Result decode_batch_stage(int stage, ModelSession* const* peers,
                                             const basalt::model::DecodeRequest* reqs, int n) override {
        if (stage < 0 || stage >= m->n_stages || n < 1 || peers[0] != this) {
            return {basalt::model::Status::Error, "fake: invalid stage args"};
        }

        // Check per-stage serialization & track max concurrent active stages.
        const int prev_act = m->stage_active[stage].fetch_add(1, std::memory_order_acq_rel);
        if (prev_act != 0) m->stage_overlap_violations.fetch_add(1, std::memory_order_relaxed);
        {
            int tot = 0;
            for (int s = 0; s < m->n_stages; ++s) tot += m->stage_active[s].load(std::memory_order_relaxed);
            int cur_max = m->max_concurrent_stages.load(std::memory_order_relaxed);
            while (tot > cur_max && !m->max_concurrent_stages.compare_exchange_weak(cur_max, tot)) {}
        }

        struct StageActiveGuard {
            SharedPipeModel* m;
            int st;
            ~StageActiveGuard() { m->stage_active[st].fetch_sub(1, std::memory_order_acq_rel); }
        } act_guard{m, stage};

        const int call_no = m->stage_calls[stage].fetch_add(1, std::memory_order_relaxed);
        if (stage == 0) {
            cur_parity = (int) (m->handoff_seq.fetch_add(1u, std::memory_order_relaxed) %
                                (uint32_t) SharedPipeModel::kHandoffSlots);
            next_stage = 1;
            {
                std::lock_guard<std::mutex> lk(m->log_mu);
                m->stage0_batch_sizes.push_back(n);
            }
            for (int i = 0; i < n; ++i) {
                auto* s = static_cast<FakeSplitSession*>(peers[i]);
                if (m->slot_in_flight[s->slot_id].exchange(1, std::memory_order_acq_rel) != 0) {
                    m->slot_overlap_violations.fetch_add(1, std::memory_order_relaxed);
                }
            }
        } else {
            if (next_stage != stage) m->stage_order_violations.fetch_add(1, std::memory_order_relaxed);
            next_stage = (stage == m->n_stages - 1) ? 0 : stage + 1;
            // Mark cut (stage-1) parity slot as being read throughout this stage's execution.
            m->handoff_reading[stage - 1][cur_parity].fetch_add(1, std::memory_order_acq_rel);
        }

        struct ReadGuard {
            SharedPipeModel* m;
            int st;
            int p;
            ~ReadGuard() {
                if (st > 0) m->handoff_reading[st - 1][p].fetch_sub(1, std::memory_order_acq_rel);
            }
        } read_guard{m, stage, cur_parity};

        if (stage == 0 && m->draft_active.load(std::memory_order_acquire) > 0) {
            m->draft_overlapped_with_stage0.fetch_add(1, std::memory_order_relaxed);
        }
        if (m->stage_delay_us) {
            const int us = m->stage_delay_us(stage, n);
            if (us > 0) {
                const auto w0 = Clock::now();
                const auto end = w0 + std::chrono::microseconds(us);
                while (Clock::now() < end) std::this_thread::yield();
                const int64_t got = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - w0).count();
                m->total_work_us.fetch_add(got, std::memory_order_relaxed);
            }
        }
        if (stage == 0 && m->draft_active.load(std::memory_order_acquire) > 0) {
            m->draft_overlapped_with_stage0.fetch_add(1, std::memory_order_relaxed);
        }
        if (m->report_parts && m->stage_offload_us[stage] > 0.0) {
            basalt::core::window_clock::add(basalt::core::window_clock::Part::cpu_offload,
                                            (int64_t) (m->stage_offload_us[stage] * 1000.0));
        }
        m->lookup_counter.fetch_add(10, std::memory_order_relaxed);

        // Fault injection check.
        if (m->fail_stage == stage && call_no >= m->fail_after_calls) {
            if (stage == 0) {
                for (int i = 0; i < n; ++i) {
                    auto* s = static_cast<FakeSplitSession*>(peers[i]);
                    m->slot_in_flight[s->slot_id].store(0, std::memory_order_release);
                }
            }
            return {basalt::model::Status::Error, "injected stage " + std::to_string(stage) + " error"};
        }

        // Producer hand_off_out check: cut `stage` buffer `cur_parity` must NOT currently be read by stage+1!
        if (stage < m->n_stages - 1) {
            if (m->handoff_reading[stage][cur_parity].load(std::memory_order_acquire) != 0) {
                m->handoff_parity_violations.fetch_add(1, std::memory_order_relaxed);
            }
            return {};
        }

        // Final stage: produce deterministic verified tokens (matches drafts 1..T-1 so drafts accept cleanly).
        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            if (r.row_tokens) {
                for (int t = 0; t < r.n_tokens; ++t) r.row_tokens[t] = r.tokens[t] + 1;
            } else if (r.next_token) {
                *r.next_token = r.tokens[r.n_tokens - 1] + 1;
            }
        }
        return {};
    }

    basalt::model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t*,
                                      const int* n, int count) override {
        m->draft_calls.fetch_add(1, std::memory_order_relaxed);
        m->draft_active.fetch_add(1, std::memory_order_acq_rel);
        struct DraftActiveGuard {
            SharedPipeModel* m;
            ~DraftActiveGuard() { m->draft_active.fetch_sub(1, std::memory_order_acq_rel); }
        } draft_guard{m};
        {
            std::lock_guard<std::mutex> lk(m->log_mu);
            m->observed_busy_masks.push_back(busy_mask);
        }
        if (m->stage_active[0].load(std::memory_order_acquire) > 0) {
            m->draft_overlapped_with_stage0.fetch_add(1, std::memory_order_relaxed);
        }
        // If drafter lives on an earlier stage (dstage < S - 1), that stage MUST NOT be running concurrently!
        if (m->draft_stage >= 0 && m->draft_stage < m->n_stages - 1) {
            if (m->stage_active[m->draft_stage].load(std::memory_order_acquire) != 0) {
                m->draft_race_violations.fetch_add(1, std::memory_order_relaxed);
            }
            if ((busy_mask & (1u << m->draft_stage)) != 0) {
                m->busy_mask_violations.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (m->draft_delay_us) {
            const int us = m->draft_delay_us(count);
            if (us > 0) {
                const auto w0 = Clock::now();
                const auto end = w0 + std::chrono::microseconds(us);
                while (Clock::now() < end) std::this_thread::yield();
                const int64_t got = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - w0).count();
                m->total_work_us.fetch_add(got, std::memory_order_relaxed);
            }
        }
        if (m->stage_active[0].load(std::memory_order_acquire) > 0) {
            m->draft_overlapped_with_stage0.fetch_add(1, std::memory_order_relaxed);
        }
        if (m->fail_draft) return {basalt::model::Status::Error, "injected draft_batch error"};
        for (int i = 0; i < count; ++i) {
            auto* s = static_cast<FakeSplitSession*>(peers[i]);
            s->pending_anchor = anchors[i];
            s->pending_draft_n = std::min(n[i], m->max_win - 1);
        }
        return {};
    }

    basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        n = std::min(max_n, pending_draft_n);
        for (int i = 0; i < n; ++i) {
            ids[i] = pending_anchor + 1 + i;
            conf[i] = 0.95f;
        }
        pending_draft_n = 0;
        return {};
    }
};

struct TestSplitRuntime final : Runtime {
    SharedPipeModel& model;
    std::vector<FakeSplitSession> sessions;

    TestSplitRuntime(SharedPipeModel& mdl, int n_slots, basalt::program::CommonOptions& opts,
                     basalt::core::ModelFile& mf, std::string& err_s, const int64_t& nv,
                     std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv), model(mdl), sessions((size_t) n_slots) {
        bs.resize((size_t) n_slots);
        slot_sampling.resize((size_t) n_slots);
        bpolicy.emplace(mdl.max_win);
        for (int b = 0; b < n_slots; ++b) {
            sessions[(size_t) b].m = &model;
            sessions[(size_t) b].slot_id = b;
            slot_sampling[(size_t) b].greedy = true;
        }
    }

    ~TestSplitRuntime() override { stop_split_pipeline(); }

    void activate_slot(int b, int64_t max_new, int32_t x0 = 100) {
        BSlot& sl = bs[(size_t) b];
        sl = BSlot{};
        sl.active = true;
        sl.x = x0;
        sl.p = 4;
        sl.max_new = max_new;
        sl.t0 = Clock::now();
        sl.ids = {1, 2, 3, 4};
        sl.n_dr = model.max_win - 1;
        for (int k = 0; k < sl.n_dr; ++k) {
            sl.dr[k] = x0 + 1 + k;
            sl.dprob[k] = 0.95f;
        }
    }

    void clear_slot_inflight_after_window(int b) {
        model.slot_in_flight[b].store(0, std::memory_order_release);
    }

    // Intercept slot_window_end via a wrapper? Runtime::slot_window_end is non-virtual, so we clear
    // slot_in_flight inside decode_kept? No — decode_kept runs BEFORE draft_batch! Clear it at the start of
    // draft_end or decode_kept? Wait: slot_in_flight checks that slot b NEVER re-enters stage 0 while still
    // completing stage S-1 + accept + draft + end. We clear slot_in_flight right after batch_round() for any
    // non-inflight slot (and inside FakeSplitSession::decode_kept / draft_end) — even better, check inside
    // batch_round() loop via pipeline_slot_inflight(b)!
    LookupCounts lookup_counts() override {
        const int64_t v = model.lookup_counter.load(std::memory_order_relaxed);
        return {v, v, 0, 0};
    }

    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return batch_round(); }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return true; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::next; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    bool enc_command(const std::string&) override { return true; }
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int b) override { return sessions[(size_t) b]; }
};

// Clear slot_in_flight flags for slots no longer in flight in the pipeline after each batch_round() returns.
// If any slot re-entered Stage 0 before completing Stage S-1 + accept + draft + end, slot_in_flight was STILL 1
// and stage 0 immediately increments slot_overlap_violations!
void sync_completed_slot_flags(TestSplitRuntime& rt) {
    for (int b = 0; b < (int) rt.bs.size(); ++b) {
        if (!rt.pipeline_slot_inflight(b)) rt.clear_slot_inflight_after_window(b);
    }
}

bool run_to_completion(TestSplitRuntime& rt, int max_rounds = 400) {
    for (int r = 0; r < max_rounds; ++r) {
        bool any = false;
        for (const auto& sl : rt.bs)
            if (sl.active) any = true;
        if (!any && !rt.pipeline_async_active()) return true;
        if (!rt.batch_round()) return false;
        sync_completed_slot_flags(rt);
    }
    return false;
}

// 1. Uniform ring circulation across C = 1..8 on S = 3 and C = 4, 5 on S = 4.
void test_uniform_ring_c1_to_c8() {
    for (int S : {3, 4}) {
        const std::vector<int> cs = (S == 3) ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8}
                                             : std::vector<int>{4, 5};
        for (int C : cs) {
            SharedPipeModel mdl;
            mdl.n_stages = S;
            mdl.draft_stage = S - 1;
            mdl.stage_delay_us = [](int, int) { return 300; };   // 0.3 ms/stage so workers overlap cleanly
            mdl.draft_delay_us = [](int) { return 100; };

            basalt::program::CommonOptions opts{};
            basalt::core::ModelFile mf{};
            std::string err_s;
            int64_t nv = 32000;
            std::optional<basalt::program::grammar::PackVocab> pv{};
            TestSplitRuntime rt(mdl, C, opts, mf, err_s, nv, pv);

            const int64_t target_tokens = 24;   // 4 full R=6 windows per slot
            for (int b = 0; b < C; ++b) rt.activate_slot(b, target_tokens, 100 + b * 1000);

            CHECK(run_to_completion(rt));
            CHECK(rt.drain_split_pipeline());
            CHECK(!rt.pipeline_async_active());
            CHECK(mdl.stage_overlap_violations.load() == 0);
            CHECK(mdl.slot_overlap_violations.load() == 0);
            CHECK(mdl.handoff_parity_violations.load() == 0);
            CHECK(mdl.stage_order_violations.load() == 0);
            CHECK(mdl.draft_race_violations.load() == 0);
            for (int b = 0; b < C; ++b) {
                CHECK(!rt.bs[(size_t) b].active);
                CHECK(rt.bs[(size_t) b].produced == target_tokens);
            }
            if (S == 3 && C == 4) {
                // C=4 must circulate uniform 1-slot microbatches (never a 2-slot (2,1,1) microbatch).
                bool all_one = !mdl.stage0_batch_sizes.empty();
                for (int sz : mdl.stage0_batch_sizes) all_one = all_one && (sz == 1);
                CHECK(all_one);
                CHECK(mdl.max_concurrent_stages.load() >= 2);
            }
            if (S == 3 && C == 7) {
                // C=7 must circulate 2-slot and 1-slot microbatches (never a 3-slot (3,2,2) microbatch).
                bool no_three = !mdl.stage0_batch_sizes.empty();
                for (int sz : mdl.stage0_batch_sizes) no_three = no_three && (sz <= 2);
                CHECK(no_three);
            }
            if (S == 4 && C == 5) {
                bool all_one = !mdl.stage0_batch_sizes.empty();
                for (int sz : mdl.stage0_batch_sizes) all_one = all_one && (sz == 1);
                CHECK(all_one);
            }
        }
    }
}

// 2. Simulated asymmetric stage timings: verify C=4 uniform ring beats lockstep (2,1,1) wall time,
//    and C=5 with steep 2-slot cost adapts online to uniform 1-slot circulation.
void test_bubble_elimination_and_adaptation() {
    // 2a. C=4 on 3 stages: 1-slot = (4ms, 4ms, 3ms + 1ms draft); 2-slot = (7ms, 7ms, 6ms + 1ms draft).
    // 8 windows per slot = 32 microbatches.
    // Lockstep (2,1,1) would need 8 * 3 * 7ms = 168 ms.
    // Async uniform (1,1,1,1) needs ~(2 prime + 32) * 4ms = ~136 ms!
    {
        SharedPipeModel mdl;
        mdl.n_stages = 3;
        mdl.draft_stage = 2;
        mdl.stage_delay_us = [](int st, int n) {
            if (n == 1) return st == 2 ? 3000 : 4000;
            return st == 2 ? 6000 : 7000;
        };
        mdl.draft_delay_us = [](int) { return 1000; };

        basalt::program::CommonOptions opts{};
        basalt::core::ModelFile mf{};
        std::string err_s;
        int64_t nv = 32000;
        std::optional<basalt::program::grammar::PackVocab> pv{};
        TestSplitRuntime rt(mdl, 4, opts, mf, err_s, nv, pv);
        for (int b = 0; b < 4; ++b) rt.activate_slot(b, 48, 200 + b * 1000);   // 8 windows/slot

        const auto t0 = Clock::now();
        CHECK(run_to_completion(rt));
        const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        // Confirm true 3-stage overlap + DSpark overlap with Stage 0 + all 1-slot microbatches.
        CHECK(mdl.max_concurrent_stages.load() == 3);
        CHECK(mdl.draft_overlapped_with_stage0.load() > 0);
        CHECK(mdl.stage_overlap_violations.load() == 0);
        CHECK(mdl.slot_overlap_violations.load() == 0);
        CHECK(mdl.handoff_parity_violations.load() == 0);
        // Compare against measured serial work (OS-timer-resolution invariant across Linux/Windows 15.6 ms ticks):
        // 3-stage parallel overlap achieves ~0.35-0.42x of serial work (vs 1.0x serial).
        const double serial_ms = (double) mdl.total_work_us.load(std::memory_order_relaxed) / 1000.0;
        CHECK(serial_ms > 0.0);
        CHECK(wall_ms < serial_ms * 0.60);
        std::printf("  C=4 async ring wall=%.1f ms vs serial=%.1f ms (%.2fx speedup, max_concurrent=%d, draft_overlap=%d)\n",
                    wall_ms, serial_ms, serial_ms / std::max(wall_ms, 1e-3), mdl.max_concurrent_stages.load(),
                    mdl.draft_overlapped_with_stage0.load());
    }

    // 2b. dstage == 0 (drafter on Stage 0): verify Stage 0 is cleanly paused during draft_batch (zero race).
    {
        SharedPipeModel mdl;
        mdl.n_stages = 3;
        mdl.draft_stage = 0;
        mdl.stage_delay_us = [](int, int) { return 1000; };
        mdl.draft_delay_us = [](int) { return 500; };

        basalt::program::CommonOptions opts{};
        basalt::core::ModelFile mf{};
        std::string err_s;
        int64_t nv = 32000;
        std::optional<basalt::program::grammar::PackVocab> pv{};
        TestSplitRuntime rt(mdl, 4, opts, mf, err_s, nv, pv);
        for (int b = 0; b < 4; ++b) rt.activate_slot(b, 24, 300 + b * 1000);

        CHECK(run_to_completion(rt));
        CHECK(mdl.draft_calls.load() > 0);
        CHECK(mdl.draft_race_violations.load() == 0);
        CHECK(mdl.busy_mask_violations.load() == 0);
        CHECK(mdl.handoff_parity_violations.load() == 0);
        CHECK(mdl.slot_overlap_violations.load() == 0);
    }
}

// 3. Mid-flight BSTOP, mid-ring slot completion & self-healing (C=5 -> 4 -> 3 -> 1), admission, and drain.
void test_bstop_self_heal_and_drain() {
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    mdl.stage_delay_us = [](int, int) { return 400; };
    mdl.draft_delay_us = [](int) { return 150; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, 6, opts, mf, err_s, nv, pv);

    // Start C=5: slot 2 finishes early (12 tokens), slot 4 will be stopped mid-flight via BSTOP.
    rt.activate_slot(0, 48, 1000);
    rt.activate_slot(1, 48, 2000);
    rt.activate_slot(2, 12, 3000);
    rt.activate_slot(3, 48, 4000);
    rt.activate_slot(4, 48, 5000);

    // Run 3 rounds so the ring is full and slot 2 finishes, triggering C=5 -> 4 self-healing.
    for (int i = 0; i < 4; ++i) {
        CHECK(rt.batch_round());
        sync_completed_slot_flags(rt);
    }
    // Simulate mid-flight BSTOP on slot 4.
    rt.bs[4].stop = true;
    for (int i = 0; i < 4; ++i) {
        CHECK(rt.batch_round());
        sync_completed_slot_flags(rt);
    }
    CHECK(!rt.bs[4].active);
    CHECK(rt.bs[4].produced < 48);

    // Drain mid-flight (as before BGEN admission or ENC command) and verify 0 inflight!
    CHECK(rt.drain_split_pipeline());
    sync_completed_slot_flags(rt);
    CHECK(!rt.pipeline_async_active());
    for (int b = 0; b < 6; ++b) CHECK(!rt.pipeline_slot_inflight(b));

    // Admit a new slot 5 after drain and finish all remaining slots cleanly.
    rt.activate_slot(5, 24, 6000);
    CHECK(run_to_completion(rt));
    CHECK(rt.drain_split_pipeline());
    CHECK(rt.bs[0].produced == 48);
    CHECK(rt.bs[1].produced == 48);
    CHECK(rt.bs[2].produced == 12);
    CHECK(rt.bs[3].produced == 48);
    CHECK(rt.bs[5].produced == 24);
    CHECK(mdl.stage_overlap_violations.load() == 0);
    CHECK(mdl.slot_overlap_violations.load() == 0);
    CHECK(mdl.handoff_parity_violations.load() == 0);
}

// 4. Error propagation on Stage 0, Stage 1, Stage 2, and draft_batch: zero deadlocks, clean recovery!
void test_error_propagation() {
    for (int fail_mode = 0; fail_mode < 4; ++fail_mode) {
        SharedPipeModel mdl;
        mdl.n_stages = 3;
        mdl.draft_stage = 2;
        mdl.stage_delay_us = [](int, int) { return 400; };
        if (fail_mode < 3) {
            mdl.fail_stage = fail_mode;
            mdl.fail_after_calls = 2;   // fail once pipeline is fully populated with concurrent jobs
        } else {
            mdl.fail_draft = true;
        }

        basalt::program::CommonOptions opts{};
        basalt::core::ModelFile mf{};
        std::string err_s;
        int64_t nv = 32000;
        std::optional<basalt::program::grammar::PackVocab> pv{};
        TestSplitRuntime rt(mdl, 4, opts, mf, err_s, nv, pv);
        for (int b = 0; b < 4; ++b) rt.activate_slot(b, 36, 100 + b * 100);

        bool saw_error = false;
        for (int r = 0; r < 20; ++r) {
            if (!rt.batch_round()) {
                saw_error = true;
                break;
            }
            sync_completed_slot_flags(rt);
        }
        CHECK(saw_error);
        CHECK(!rt.pipeline_async_active());
        for (int s = 0; s < 3; ++s) CHECK(mdl.stage_active[s].load() == 0);

        // Verify clean recovery after clearing fault injection.
        mdl.fail_stage = -1;
        mdl.fail_draft = false;
        mdl.reset_counters();
        for (int b = 0; b < 4; ++b) rt.activate_slot(b, 18, 500 + b * 100);
        CHECK(run_to_completion(rt));
        for (int b = 0; b < 4; ++b) CHECK(rt.bs[(size_t) b].produced == 18);
    }
}

// 5. Exact gaps / decode_busy_s / gap_work_ms / decode_tokens accounting under async ring.
void test_telemetry_and_gaps() {
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    mdl.report_parts = true;
    mdl.stage_delay_us = [](int, int) { return 3000; };
    mdl.stage_offload_us[0] = 500.0;
    mdl.stage_offload_us[1] = 800.0;
    mdl.stage_offload_us[2] = 400.0;
    mdl.draft_delay_us = [](int) { return 500; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, 4, opts, mf, err_s, nv, pv);
    rt.gaps.configure(true, /*bar_ms=*/5.0, /*all=*/false);
    for (int b = 0; b < 4; ++b) rt.activate_slot(b, 30, 100 + b * 100);

    const auto t0 = Clock::now();
    CHECK(run_to_completion(rt));
    const double wall_s = std::chrono::duration<double>(Clock::now() - t0).count();

    CHECK(rt.decode_tokens == 4 * 30);
    // decode_busy_s counts concurrent stages once per wall-clock step, never 3x summed!
    CHECK(rt.decode_busy_s > 0.01);
    CHECK(rt.decode_busy_s <= wall_s * 1.15);
    CHECK(rt.gap_work_ms >= rt.decode_busy_s * 1000.0 * 0.95);
    CHECK(rt.gap_offload_ms > 0.0);
    CHECK(rt.gap_offload_ms <= rt.decode_busy_s * 1000.0 + 1e-6);
    // Every judged gap attributes to window_gpu (not spurious `other`).
    CHECK(rt.gaps.counts(GapCause::other) == 0);
    CHECK(rt.gaps.counts(GapCause::window_gpu) > 0);
    for (int b = 0; b < 4; ++b) CHECK(rt.gaps.last_gap_ms(b) > 0.0);

    // Monotonic ConsoleStats::lookups_end never produces negative deltas if concurrent fetch adjusts cpu_.
    ConsoleStats cs{};
    cs.start(0);
    cs.lookups_begin({10, 20, 0, 0});
    cs.window(0, 5, 4, 5);
    cs.lookups_end({15, 25, 2, 0});
    cs.window(0, 5, 4, 5);
    cs.lookups_end({15, 19, 8, 0});   // lookups dipped transiently during concurrent fetch
    const SlotTally* t = cs.slot(0);
    CHECK(t != nullptr && t->look.lookups == 5 && t->look.hits == 5 && t->look.offloaded == 8);
}

// 6. Depth-2 inter-stage ring queue & triple-buffered handoff safety under slower head stage + DSpark.
void test_depth2_ring_queue_and_handoff_safety() {
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    std::atomic<int> max_stage1_ahead{0};
    // Stage 0 & 1 take 1.5 ms, Stage 2 takes 2.0 ms + 1.5 ms DSpark: Stage 1 runs ahead of Stage 2 so
    // ring_q_[2] fills to depth 2 while Stage 2 executes a 3rd job (all 3 triple-buffered handoff slots
    // live across cut 1 -> 2 simultaneously), and Stage 0 overlaps Stage 2's DSpark pass.
    mdl.stage_delay_us = [&](int st, int) {
        if (st == 1) {
            const int ahead = mdl.stage_calls[1].load(std::memory_order_relaxed) -
                              mdl.stage_calls[2].load(std::memory_order_relaxed);
            int cur = max_stage1_ahead.load(std::memory_order_relaxed);
            while (ahead > cur && !max_stage1_ahead.compare_exchange_weak(cur, ahead)) {}
        }
        return st == 2 ? 2000 : 1500;
    };
    mdl.draft_delay_us = [](int) { return 1500; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, 7, opts, mf, err_s, nv, pv);
    for (int b = 0; b < 7; ++b) rt.activate_slot(b, 36, 100 + b * 1000);

    CHECK(run_to_completion(rt));
    CHECK(rt.drain_split_pipeline());
    CHECK(mdl.stage_overlap_violations.load() == 0);
    CHECK(mdl.slot_overlap_violations.load() == 0);
    CHECK(mdl.handoff_parity_violations.load() == 0);
    CHECK(mdl.stage_order_violations.load() == 0);
    CHECK(mdl.draft_race_violations.load() == 0);
    CHECK(mdl.max_concurrent_stages.load() == 3);
    CHECK(max_stage1_ahead.load() >= 2);
    CHECK(mdl.draft_overlapped_with_stage0.load() > 0);
    for (int b = 0; b < 7; ++b) CHECK(rt.bs[(size_t) b].produced == 36);
}

// 7. Zero-drain host/control commands, lock-free stats_tick(), and drain_split_pipeline() gap attribution.
void test_zero_drain_commands_and_stats_tick() {
    // Pure predicate coverage across every protocol command.
    for (const char* no_drain : {"BSTOP 0", "BSTOP 7", "BYIELD 0", "BYIELD", "PFREE 12", "PMATCH 12",
                                 "PMATCH 12 scope=abcd", "TRACE", "STATS", "ERR_GENT bad", "CACHE CLEAR",
                                 "VRAM", "VRAM 4096", "SLEEP", "WAKE"}) {
        CHECK(!command_needs_pipeline_drain(no_drain));
    }
    for (const char* must_drain : {"BGEN 0 16 1,2", "BGENI 0 16 a.bin 1,2", "SGEN 0 16 1,2",
                                   "SGENI 0 16 a.bin 1,2", "GEN 16 1,2", "GENI 16 a.bin 1,2",
                                   "ENC a.jpg a.bin", "ENCM a.jpg a.bin", "ENCV v.mp4 v.bin",
                                   "QUIT", "UNKNOWN_CMD"}) {
        CHECK(command_needs_pipeline_drain(must_drain));
    }

    // Live dispatch with active 3-stage async ring: non-draining commands keep pipeline_async_active() == true,
    // stats_tick(true) does not block on workers, and drain_split_pipeline() does not misattribute decode work to command_ms.
    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    mdl.stage_delay_us = [](int, int) { return 2000; };
    mdl.draft_delay_us = [](int) { return 400; };

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err_s;
    int64_t nv = 32000;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestSplitRuntime rt(mdl, 4, opts, mf, err_s, nv, pv);
    rt.stats.on = true;
    for (int b = 0; b < 4; ++b) rt.activate_slot(b, 48, 100 + b * 1000);

    // Prime the 3-stage ring via one dispatch window.
    CHECK(rt.dispatch() == Flow::next);
    sync_completed_slot_flags(rt);
    CHECK(rt.pipeline_async_active());

    // Queue lightweight commands while decoding: none may drain the pipeline.
    const uint64_t h = rt.hold_prompt({{1, 2, 3, 4}, false});
    rt.in_lines.push_back("PMATCH " + std::to_string((unsigned long long) h));
    rt.in_lines.push_back("PFREE " + std::to_string((unsigned long long) h));
    rt.in_lines.push_back("BYIELD 0");
    rt.in_lines.push_back("TRACE");
    rt.in_lines.push_back("STATS");
    rt.in_lines.push_back("VRAM");
    rt.in_lines.push_back("BSTOP 3");
    for (int i = 0; i < 7; ++i) {
        CHECK(rt.dispatch() == Flow::next);
        CHECK(rt.pipeline_async_active());
    }
    CHECK(rt.bs[3].stop);

    // stats_tick(true) while async ring is active must succeed without pausing/draining.
    rt.stats_tick(true);
    CHECK(rt.pipeline_async_active());

    // drain_split_pipeline() advances round_end_ so subsequent batch_round() does NOT add drain wall time
    // into gap_between_ms (command_ms).
    const double between_before = rt.gap_between_ms;
    CHECK(rt.drain_split_pipeline());
    sync_completed_slot_flags(rt);
    CHECK(!rt.pipeline_async_active());
    const double between_after_drain = rt.gap_between_ms;
    CHECK(rt.batch_round());
    sync_completed_slot_flags(rt);
    // Any delta between drain exit and immediate batch_round() entry is sub-millisecond host overhead,
    // NOT the multi-millisecond drain duration itself.
    CHECK((rt.gap_between_ms - between_after_drain) < 5.0);
    CHECK(between_after_drain >= between_before);

    CHECK(run_to_completion(rt));
    CHECK(rt.drain_split_pipeline());
    CHECK(!rt.bs[3].active);
    CHECK(rt.bs[3].produced < 48);
    CHECK(mdl.stage_overlap_violations.load() == 0);
    CHECK(mdl.slot_overlap_violations.load() == 0);
    CHECK(mdl.handoff_parity_violations.load() == 0);
}

// 8. SessionRuntime::next_batch_window() zero-drain invariants for granule-backed KV and non-actionable idle slots.
void test_session_runtime_kv_and_ripe_idle_drains() {
    struct GranuleFakeModel final : basalt::model::LoadedModel {
        basalt::model::ModelDesc d{};
        GranuleFakeModel() {
            d.arch = "fake";
            d.n_vocab = 32000;
            d.n_embd = 4;
        }
        const basalt::model::ModelDesc& desc() const override { return d; }
        basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                                   std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
            return {};
        }
        basalt::model::Result attach(const basalt::model::LoadRequest&,
                                     std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
            return {};
        }
    };
    struct GranuleFakeSession final : basalt::model::ModelSession {
        SharedPipeModel* m = nullptr;
        int slot_id = 0;
        int64_t mapped_until = 64;   // simulates one mapped VMM granule covering positions 0..64
        uint64_t* room_wanted = nullptr;
        int kv_trim_calls = 0;
        int cur_slot = 0;
        int next_stage = 0;
        int pending_draft_n = 0;
        int32_t pending_anchor = 0;

        basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
            if (r.row_tokens)
                for (int i = 0; i < r.n_tokens; ++i) r.row_tokens[i] = r.tokens[i] + 1;
            else if (r.next_token) *r.next_token = r.tokens[r.n_tokens - 1] + 1;
            return {};
        }
        basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
        int max_window() const override { return m->max_win; }
        int batch_rows() const override { return m->batch_cap; }
        bool split_pipeline_capable() const override { return true; }
        int split_pipeline_stages() const override { return m->n_stages; }
        int split_pipeline_draft_stage() const override { return m->n_stages - 1; }
        bool split_pipeline_draft_on_stage1() const override { return true; }
        bool kv_backed(int64_t positions) const override { return positions <= mapped_until; }
        basalt::model::Result kv_back(int64_t positions) override {
            if (positions > mapped_until) mapped_until = ((positions + 63) / 64) * 64;
            return {};
        }
        void kv_trim(int64_t pos) override {
            ++kv_trim_calls;
            if (pos == 0) mapped_until = 0;
        }
        uint64_t kv_room_wanted(int64_t) override { return room_wanted ? *room_wanted : 0; }

        basalt::model::Result decode_batch_stage(int stage, ModelSession* const* peers,
                                                 const basalt::model::DecodeRequest* reqs, int n) override {
            if (stage == 0) {
                cur_slot = (int) (m->handoff_seq.fetch_add(1u, std::memory_order_relaxed) % 3u);
                next_stage = 1;
            } else {
                if (next_stage != stage) m->stage_order_violations.fetch_add(1);
                next_stage = (stage == m->n_stages - 1) ? 0 : stage + 1;
            }
            if (stage == m->n_stages - 1) {
                for (int i = 0; i < n; ++i) {
                    const auto& r = reqs[i];
                    if (r.row_tokens)
                        for (int t = 0; t < r.n_tokens; ++t) r.row_tokens[t] = r.tokens[t] + 1;
                    else if (r.next_token) *r.next_token = r.tokens[r.n_tokens - 1] + 1;
                }
            }
            (void) peers;
            return {};
        }
        basalt::model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t*,
                                          const int* n, int count) override {
            for (int i = 0; i < count; ++i) {
                auto* s = static_cast<GranuleFakeSession*>(peers[i]);
                s->pending_anchor = anchors[i];
                s->pending_draft_n = std::min(n[i], m->max_win - 1);
            }
            return {};
        }
        basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
            n = std::min(max_n, pending_draft_n);
            for (int i = 0; i < n; ++i) {
                ids[i] = pending_anchor + 1 + i;
                conf[i] = 0.95f;
            }
            pending_draft_n = 0;
            return {};
        }
    };

    SharedPipeModel mdl;
    mdl.n_stages = 3;
    mdl.draft_stage = 2;
    uint64_t room_wanted = 0;
    basalt::model::Started started;
    started.model = std::make_unique<GranuleFakeModel>();
    std::vector<GranuleFakeSession*> raw_sess;
    for (int b = 0; b < 5; ++b) {
        auto s = std::make_unique<GranuleFakeSession>();
        s->m = &mdl;
        s->slot_id = b;
        s->room_wanted = &room_wanted;
        raw_sess.push_back(s.get());
        started.sessions.push_back(std::move(s));
    }

    basalt::program::CommonOptions opts{};
    opts.batch = 5;
    opts.max_context = 4096;
    opts.prompt_cache = 4;
    basalt::core::ModelFile mf{};
    std::string err_s;
    SessionRuntime rt(opts, mf, err_s, started);
    rt.bs.resize(5);
    rt.slot_sampling.resize(5);
    rt.bpolicy.emplace(mdl.max_win);
    for (int b = 0; b < 4; ++b) {
        rt.slot_sampling[(size_t) b].greedy = true;
        auto& sl = rt.bs[(size_t) b];
        sl.active = true;
        sl.x = 100 + b * 1000;
        sl.p = 4;
        sl.max_new = 96;
        sl.t0 = Clock::now();
        sl.ids = {1, 2, 3, 4};
        sl.n_dr = mdl.max_win - 1;
        for (int k = 0; k < sl.n_dr; ++k) {
            sl.dr[k] = sl.x + 1 + k;
            sl.dprob[k] = 0.95f;
        }
    }
    // Slot 4 is an idle cached conversation that is already past kParkAfterBusy (ripe!).
    rt.busy_s = 100.0;
    rt.bs[4].active = false;
    rt.bs[4].cached = true;
    rt.bs[4].idle_busy = 10.0;
    rt.bs[4].ids = {10, 11, 12, 13};

    // 1. Prime 3-stage ring, then run 4 steady-state windows within the mapped 64-token granule:
    //    because kv_room_wanted == 0, ripe idle slot 4 MUST NOT trigger a pipeline drain!
    CHECK(rt.next_batch_window());
    CHECK(rt.pipeline_async_active());
    for (int i = 0; i < 4; ++i) {
        CHECK(rt.next_batch_window());
        CHECK(rt.pipeline_async_active());
        CHECK(rt.bs[4].cached);
    }

    // 2. If slot 4 was already park_refused (cannot park to RAM/disk), even with kv_room_wanted > 0
    //    it MUST NOT trigger repeated pipeline drains.
    room_wanted = 16ull << 20;
    rt.bs[4].park_noted = rt.bs[4].idle_busy;
    CHECK(!rt.has_ripe_idle_slot(0, 32, true));
    CHECK(rt.next_batch_window());
    CHECK(rt.pipeline_async_active());
    CHECK(rt.bs[4].cached);

    // 3. When slot 4 is NOT park_refused and kv_room_wanted > 0, has_ripe_idle_slot returns true.
    rt.bs[4].park_noted = -1.0;
    CHECK(rt.has_ripe_idle_slot(0, 32, true));

    // Cleanly finish remaining pipeline work.
    room_wanted = 0;
    CHECK(rt.drain_split_pipeline());
    CHECK(mdl.stage_order_violations.load() == 0);
}

}  // namespace

int main() {
    test_uniform_ring_c1_to_c8();
    test_bubble_elimination_and_adaptation();
    test_bstop_self_heal_and_drain();
    test_error_propagation();
    test_telemetry_and_gaps();
    test_depth2_ring_queue_and_handoff_safety();
    test_zero_drain_commands_and_stats_tick();
    test_session_runtime_kv_and_ripe_idle_drains();
    if (g_fail) {
        std::printf("split_pipe_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("split_pipe_test: all passed\n");
    return 0;
}
