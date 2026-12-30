// tests/program/split_pipe_fixture.hpp - shared fake multi-stage SplitPipe model, session, and runtime for CPU tests.
#pragma once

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

namespace basalt::program::serve::test_split_pipe {

constexpr int kMaxTestSlots = 16;
constexpr int kMaxTestStages = 4;

struct SharedPipeModel {
    int n_stages = 3;
    int draft_stage = 2;       // head card by default (S - 1)
    int batch_cap = 48;
    int max_win = 6;
    bool report_parts = false;
    bool async_m1_draft = false;   // when true, count == 1 defers draft_delay_us(1) to draft_end() like Session::draft_begin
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

    // Triple-buffer handoff slot simulation matching batch_driver.hpp (BatchShared::kHandoffSlots == 3).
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
    float test_alpha = -1.0f;   // when >= 0, last_draft_alpha() reports this continuous alpha for drawn drafts
    int last_alpha_n = 0;
    int cur_parity = 0;
    uint32_t busy_mask = 0;
    int pending_draft_n = 0;
    int pending_draft_us = 0;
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

        if (m->fail_stage == stage && call_no >= m->fail_after_calls) {
            if (stage == 0) {
                for (int i = 0; i < n; ++i) {
                    auto* s = static_cast<FakeSplitSession*>(peers[i]);
                    m->slot_in_flight[s->slot_id].store(0, std::memory_order_release);
                }
            }
            return {basalt::model::Status::Error, "injected stage " + std::to_string(stage) + " error"};
        }

        if (stage < m->n_stages - 1) {
            if (m->handoff_reading[stage][cur_parity].load(std::memory_order_acquire) != 0) {
                m->handoff_parity_violations.fetch_add(1, std::memory_order_relaxed);
            }
            return {};
        }

        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            auto* s = static_cast<FakeSplitSession*>(peers[i]);
            s->last_alpha_n = (s->test_alpha >= 0.0f && r.drawn_drafts && r.n_tokens > 1) ? (r.n_tokens - 1) : 0;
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
            if (m->async_m1_draft && count == 1) {
                static_cast<FakeSplitSession*>(peers[0])->pending_draft_us = us;
            } else if (us > 0) {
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
        if (pending_draft_us > 0) {
            const int us = pending_draft_us;
            pending_draft_us = 0;
            const auto w0 = Clock::now();
            const auto end = w0 + std::chrono::microseconds(us);
            while (Clock::now() < end) std::this_thread::yield();
            const int64_t got = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - w0).count();
            m->total_work_us.fetch_add(got, std::memory_order_relaxed);
        }
        n = std::min(max_n, pending_draft_n);
        for (int i = 0; i < n; ++i) {
            ids[i] = pending_anchor + 1 + i;
            conf[i] = 0.95f;
        }
        pending_draft_n = 0;
        return {};
    }

    int last_draft_alpha(float* out, int max_n) const override {
        if (!out || max_n <= 0 || test_alpha < 0.0f || last_alpha_n <= 0) return 0;
        const int n = std::min(max_n, last_alpha_n);
        for (int i = 0; i < n; ++i) out[i] = test_alpha;
        return n;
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

    const SplitPipeStageCost* pipe_stage_cost() const { return split_pipe_ ? &split_pipe_->stage_cost() : nullptr; }
    size_t pipe_pending_coalesce_count() const { return split_pipe_ ? split_pipe_->pending_coalesce.size() : 0; }
    int pipe_inflight_jobs() const { return split_pipe_ ? split_pipe_->inflight_job_count() : 0; }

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

inline void sync_completed_slot_flags(TestSplitRuntime& rt) {
    for (int b = 0; b < (int) rt.bs.size(); ++b) {
        if (!rt.pipeline_slot_inflight(b)) rt.clear_slot_inflight_after_window(b);
    }
}

inline bool run_to_completion(TestSplitRuntime& rt, int max_rounds = 400) {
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

}  // namespace basalt::program::serve::test_split_pipe
