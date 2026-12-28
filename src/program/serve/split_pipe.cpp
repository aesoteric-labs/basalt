// src/program/serve/split_pipe.cpp - multi-card SplitPipe worker pool, async N-stage ring-queue, and telemetry.
#include "split_pipe.hpp"

#include "basalt/core/spin_wait.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"

#include <cstdio>

namespace basalt::program::serve {

void run_pipe_stage(SplitPipeJob& j, int st, bool trace_scope) {
    basalt::core::WindowParts wp0{}, wp1{};
    const bool have_parts = j.ss[0]->window_parts(wp0);
    double stage_ms = 0;
    const Clock::time_point t0 = Clock::now();
    if (st == 0) j.tw0 = t0;
    {
        const basalt::core::window_clock::Owner owner;
        if (trace_scope) {
            const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &stage_ms);
            j.res = j.ss[0]->decode_batch_stage(st, j.ss.data(), j.rq.data(), (int) j.ss.size());
        } else {
            j.res = j.ss[0]->decode_batch_stage(st, j.ss.data(), j.rq.data(), (int) j.ss.size());
            stage_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        j.stage_end = j.tw1 = Clock::now();
        if (have_parts) j.ss[0]->window_parts(wp1);
    }
    j.last_stage_ms = stage_ms;
    j.max_stage_ms = std::max(j.max_stage_ms, stage_ms);
    j.win_ms += stage_ms;
    if (have_parts) {
        const basalt::core::WindowParts dp = parts_diff(wp1, wp0);
        j.last_stage_offload_ms = std::min(stage_ms, std::max(0.0, dp.cpu_offload_ms));
        j.have_parts = true;
        parts_add(j.parts, dp);
    } else {
        j.last_stage_offload_ms = 0.0;
    }
}

void rebind_win_ptrs(SlotWin& w) {
    w.d.tokens = w.win.data();
    if (w.reading) {
        w.d.row_tokens = nullptr;
        w.d.next_token = &w.out[(size_t) w.T - 1];
    } else if (w.T > 1) {
        w.d.row_tokens = w.out.data();
        w.d.next_token = nullptr;
    } else {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.out.data();
    }
    w.d.history = w.history.empty() ? nullptr : w.history.data();
}

void record_pipe_tick(Runtime& rt, const SplitPipeTickMetrics& m, bool busy) {
    if (busy) rt.decode_busy_s += m.decode_busy_ms / 1000.0;
    rt.gap_work_ms += m.gap_work_ms;
    rt.gap_offload_ms += m.gap_offload_ms;
}

bool job_has_decoding(const SplitPipeJob& job) {
    for (const SlotWin& w : job.wins)
        if (!w.reading) return true;
    return false;
}

void Runtime::SplitPipe::StageWorker::ensure() {
    if (th.joinable()) return;
    stop = false;
    sync_wake_locked();
    th = std::thread([this] {
        for (;;) {
            SplitPipeJob* j = nullptr;
            int st = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                basalt::core::spin_wait_cv(
                    lk, cv, [this] { return (wake_state.load(std::memory_order_acquire) & 5u) != 0u; },
                    [this] { return pending || stop; });
                if (stop && !pending) return;
                pending = false;
                sync_wake_locked();
                j = job;
                st = stage;
            }
            run_pipe_stage(*j, st, /*trace_scope=*/false);
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
                sync_wake_locked();
            }
            cv.notify_one();
        }
    });
}

void Runtime::SplitPipe::StageWorker::launch(int st, SplitPipeJob* j) {
    ensure();
    {
        std::lock_guard<std::mutex> lk(mu);
        stage = st;
        job = j;
        done = false;
        pending = true;
        sync_wake_locked();
    }
    cv.notify_one();
}

void Runtime::SplitPipe::StageWorker::wait() {
    std::unique_lock<std::mutex> lk(mu);
    if (!job) return;
    basalt::core::spin_wait_cv(
        lk, cv, [this] { return (wake_state.load(std::memory_order_acquire) & 2u) != 0u; }, [this] { return done; });
    job = nullptr;
    done = false;
    sync_wake_locked();
}

void Runtime::SplitPipe::StageWorker::shutdown() {
    if (!th.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
        sync_wake_locked();
    }
    cv.notify_one();
    th.join();
}

void Runtime::SplitPipe::sync_ring_atomics_locked() {
    for (int s = 0; s < kMaxStages; ++s) {
        ring_q_sz_[s].store((uint32_t) ring_q_[s].size(), std::memory_order_release);
        ring_active_flag_[s].store(ring_active_[s] != nullptr ? 1u : 0u, std::memory_order_release);
        ring_pause_flag_[s].store(ring_pause_[s] ? 1u : 0u, std::memory_order_release);
    }
    const uint8_t ctrl = (ring_stop_ ? 1u : 0u) | (ring_err_ ? 2u : 0u);
    ring_ctrl_.store(ctrl, std::memory_order_release);
}

bool Runtime::SplitPipe::has_ring_work_locked() const {
    for (int s = 0; s < n_stages; ++s) {
        if (!ring_q_[s].empty()) return true;
        if (s < n_stages - 1 && ring_active_[s]) return true;
    }
    return false;
}

bool Runtime::SplitPipe::has_inflight() const {
    if (cur) return true;
    if (n_stages < 3) return false;
    std::lock_guard<std::mutex> lk(ring_mu_);
    return ring_err_ || has_ring_work_locked();
}

bool Runtime::SplitPipe::has_ring_error() const {
    if (n_stages < 3) return false;
    std::lock_guard<std::mutex> lk(ring_mu_);
    return ring_err_;
}

int Runtime::SplitPipe::inflight_slot_count() const {
    if (n_stages < 3) return cur ? (int) cur->slots.size() : 0;
    std::lock_guard<std::mutex> lk(ring_mu_);
    int n = 0;
    for (int s = 0; s < n_stages; ++s) {
        for (const auto& j : ring_q_[s]) n += (int) j->slots.size();
        if (s < n_stages - 1 && ring_active_[s]) n += (int) ring_active_[s]->slots.size();
    }
    return n;
}

int Runtime::SplitPipe::inflight_job_count() const {
    if (n_stages < 3) return cur ? 1 : 0;
    std::lock_guard<std::mutex> lk(ring_mu_);
    int n = 0;
    for (int s = 0; s < n_stages; ++s) {
        n += (int) ring_q_[s].size();
        if (s < n_stages - 1 && ring_active_[s]) ++n;
    }
    return n;
}

int Runtime::SplitPipe::next_final_slot_count() const {
    if (n_stages < 3) return cur ? (int) cur->slots.size() : 0;
    std::lock_guard<std::mutex> lk(ring_mu_);
    for (int s = n_stages - 1; s >= 0; --s) {
        if (!ring_q_[s].empty()) return (int) ring_q_[s].front()->slots.size();
        if (s > 0 && ring_active_[s - 1]) return (int) ring_active_[s - 1]->slots.size();
    }
    return 0;
}

bool Runtime::SplitPipe::slot_inflight(int b) const {
    const auto has = [b](const std::unique_ptr<SplitPipeJob>& j) {
        return j && std::find(j->slots.begin(), j->slots.end(), b) != j->slots.end();
    };
    if (has(cur)) return true;
    if (n_stages < 3) return false;
    std::lock_guard<std::mutex> lk(ring_mu_);
    for (int s = 0; s < n_stages; ++s) {
        for (const auto& j : ring_q_[s])
            if (has(j)) return true;
        if (s < n_stages - 1 && has(ring_active_[s])) return true;
    }
    return false;
}

void Runtime::SplitPipe::ring_worker_loop(int s) {
    for (;;) {
        SplitPipeJob* j = nullptr;
        {
            std::unique_lock<std::mutex> lk(ring_mu_);
            basalt::core::spin_wait_cv(
                lk, ring_cv_,
                [this, s] {
                    const uint8_t ctrl = ring_ctrl_.load(std::memory_order_acquire);
                    if (ctrl & 1u) return true;
                    if ((ctrl & 2u) || ring_pause_flag_[s].load(std::memory_order_acquire) != 0u) return false;
                    return ring_q_sz_[s].load(std::memory_order_acquire) > 0u &&
                           ring_q_sz_[s + 1].load(std::memory_order_acquire) < kRingQueueDepth;
                },
                [this, s] {
                    if (ring_stop_) return true;
                    if (ring_err_ || ring_pause_[s]) return false;
                    return !ring_q_[s].empty() && ring_q_[s + 1].size() < kRingQueueDepth;
                });
            if (ring_stop_) return;
            ring_active_[s] = std::move(ring_q_[s].front());
            ring_q_[s].pop_front();
            sync_ring_atomics_locked();
            j = ring_active_[s].get();
            ring_cv_.notify_all();
        }
        run_pipe_stage(*j, s, /*trace_scope=*/false);
        {
            std::lock_guard<std::mutex> lk(ring_mu_);
            std::unique_ptr<SplitPipeJob> done_job = std::move(ring_active_[s]);
            ring_offload_ms_[s] = std::max(ring_offload_ms_[s], done_job->last_stage_offload_ms);
            if (!done_job->res.ok()) {
                ring_err_ = true;
                if (ring_err_msg_.empty()) ring_err_msg_ = done_job->res.message;
            } else if (!ring_err_ && !ring_stop_) {
                ring_q_[s + 1].push_back(std::move(done_job));
            }
            sync_ring_atomics_locked();
        }
        ring_cv_.notify_all();
    }
}

void Runtime::SplitPipe::ensure_ring_workers() {
    if (n_stages < 3) return;
    if (ring_started_stages_ == n_stages) return;
    shutdown_ring();
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        ring_stop_ = false;
        ring_err_ = false;
        ring_err_msg_.clear();
        for (int s = 0; s < kMaxStages; ++s) {
            ring_pause_[s] = false;
            ring_offload_ms_[s] = 0.0;
        }
        sync_ring_atomics_locked();
    }
    for (int s = 0; s < n_stages - 1; ++s) {
        ring_th_[s] = std::thread([this, s] { ring_worker_loop(s); });
    }
    ring_started_stages_ = n_stages;
}

void Runtime::SplitPipe::enqueue_ring_jobs(std::vector<std::unique_ptr<SplitPipeJob>> jobs) {
    if (jobs.empty()) return;
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        if (ring_err_ || ring_stop_) return;
        for (auto& j : jobs)
            if (j) ring_q_[0].push_back(std::move(j));
        sync_ring_atomics_locked();
    }
    ring_cv_.notify_all();
}

bool Runtime::SplitPipe::pop_final_stage(std::unique_ptr<SplitPipeJob>& out) {
    out.reset();
    const int last = n_stages - 1;
    bool err = false;
    {
        std::unique_lock<std::mutex> lk(ring_mu_);
        basalt::core::spin_wait_cv(
            lk, ring_cv_,
            [this, last] {
                if ((ring_ctrl_.load(std::memory_order_acquire) & 2u) != 0u) return true;
                if (ring_q_sz_[last].load(std::memory_order_acquire) > 0u) return true;
                for (int s = 0; s < last; ++s) {
                    if (ring_q_sz_[s].load(std::memory_order_acquire) > 0u ||
                        ring_active_flag_[s].load(std::memory_order_acquire) != 0u)
                        return false;
                }
                return true;
            },
            [this, last] { return ring_err_ || !ring_q_[last].empty() || !has_ring_work_locked(); });
        if (ring_err_) {
            err = true;
        } else if (!ring_q_[last].empty()) {
            out = std::move(ring_q_[last].front());
            ring_q_[last].pop_front();
            sync_ring_atomics_locked();
        }
    }
    if (err) {
        abort_ring(/*print_err=*/true);
        return false;
    }
    if (out) ring_cv_.notify_all();
    return true;
}

double Runtime::SplitPipe::take_max_worker_offload_ms() {
    std::lock_guard<std::mutex> lk(ring_mu_);
    double m = 0.0;
    for (int s = 0; s < n_stages - 1; ++s) {
        m = std::max(m, ring_offload_ms_[s]);
        ring_offload_ms_[s] = 0.0;
    }
    return m;
}

void Runtime::SplitPipe::pause_stage(int s) {
    if (s < 0 || s >= n_stages - 1) return;
    std::unique_lock<std::mutex> lk(ring_mu_);
    ring_pause_[s] = true;
    sync_ring_atomics_locked();
    basalt::core::spin_wait_cv(
        lk, ring_cv_, [this, s] { return ring_active_flag_[s].load(std::memory_order_acquire) == 0u; },
        [this, s] { return ring_active_[s] == nullptr; });
}

void Runtime::SplitPipe::resume_stage(int s) {
    if (s < 0 || s >= n_stages - 1) return;
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        ring_pause_[s] = false;
        sync_ring_atomics_locked();
    }
    ring_cv_.notify_all();
}

void Runtime::SplitPipe::pause_all_workers() {
    if (n_stages < 3) return;
    std::unique_lock<std::mutex> lk(ring_mu_);
    for (int s = 0; s < n_stages - 1; ++s) ring_pause_[s] = true;
    sync_ring_atomics_locked();
    basalt::core::spin_wait_cv(
        lk, ring_cv_,
        [this] {
            for (int s = 0; s < n_stages - 1; ++s)
                if (ring_active_flag_[s].load(std::memory_order_acquire) != 0u) return false;
            return true;
        },
        [this] {
            for (int s = 0; s < n_stages - 1; ++s)
                if (ring_active_[s] != nullptr) return false;
            return true;
        });
}

void Runtime::SplitPipe::resume_all_workers() {
    if (n_stages < 3) return;
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        for (int s = 0; s < n_stages - 1; ++s) ring_pause_[s] = false;
        sync_ring_atomics_locked();
    }
    ring_cv_.notify_all();
}

void Runtime::SplitPipe::abort_ring(bool print_err) {
    std::string msg;
    {
        std::unique_lock<std::mutex> lk(ring_mu_);
        ring_err_ = true;
        for (int s = 0; s < kMaxStages; ++s) ring_q_[s].clear();
        sync_ring_atomics_locked();
        ring_cv_.notify_all();
        ring_cv_.wait(lk, [&] {
            for (int s = 0; s < n_stages - 1; ++s)
                if (ring_active_[s] != nullptr) return false;
            return true;
        });
        for (int s = 0; s < kMaxStages; ++s) {
            ring_q_[s].clear();
            ring_pause_[s] = false;
            ring_offload_ms_[s] = 0.0;
        }
        msg = std::move(ring_err_msg_);
        ring_err_msg_.clear();
        ring_err_ = false;
        ring_lookups_open_ = false;
        pending_coalesce.clear();
        sync_ring_atomics_locked();
    }
    ring_cv_.notify_all();
    if (print_err && !msg.empty()) std::printf("ERR %s\n", msg.c_str());
}

void Runtime::SplitPipe::shutdown_ring() {
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        ring_stop_ = true;
        for (int s = 0; s < kMaxStages; ++s) ring_q_[s].clear();
        sync_ring_atomics_locked();
    }
    ring_cv_.notify_all();
    for (int s = 0; s < kMaxStages; ++s) {
        if (ring_th_[s].joinable()) ring_th_[s].join();
    }
    for (int s = 0; s < kMaxStages; ++s) {
        ring_q_[s].clear();
        ring_active_[s].reset();
        ring_pause_[s] = false;
        ring_offload_ms_[s] = 0.0;
    }
    ring_stop_ = false;
    ring_err_ = false;
    ring_err_msg_.clear();
    ring_started_stages_ = 0;
    ring_lookups_open_ = false;
    pending_coalesce.clear();
    sync_ring_atomics_locked();
}

void Runtime::SplitPipeDeleter::operator()(SplitPipe* p) const { delete p; }

bool Runtime::pipeline_slot_inflight(int b) const { return split_pipe_ && split_pipe_->slot_inflight(b); }

bool Runtime::pipeline_async_active() const {
    return split_pipe_ && split_pipe_->n_stages >= 3 && split_pipe_->has_inflight();
}

void Runtime::pipeline_quiesce_begin() {
    if (split_pipe_ && split_pipe_->n_stages >= 3) split_pipe_->pause_all_workers();
}

void Runtime::pipeline_quiesce_end() {
    if (split_pipe_ && split_pipe_->n_stages >= 3) split_pipe_->resume_all_workers();
}

void Runtime::stop_split_pipeline() {
    if (split_pipe_) {
        split_pipe_->shutdown();
        split_pipe_.reset();
    }
}

namespace {

struct DraftPlan {
    std::vector<basalt::model::ModelSession*> ds;
    std::vector<int32_t> anchors;
    std::vector<int64_t> dpos;
    std::vector<int> dn;
};

// Phase A of completing a finished final-stage job (runs on the head card's thread).
// `end_lookups` is false when lookup sampling is performed at the end of the step.
bool accept_pipe_job(Runtime& rt, SplitPipeJob& job, DraftPlan& dp, bool end_lookups = true, bool account_work = true) {
    if (!job.res.ok()) {
        std::printf("ERR %s\n", job.res.message.c_str());
        return false;
    }
    std::vector<int> kept;
    kept.reserve(job.slots.size());
    for (size_t k = 0; k < job.slots.size(); ++k) {
        const int b = job.slots[k];
        job.wins[k].round0 = job.t0;
        job.wins[k].tw0 = job.tw0;
        job.wins[k].tw1 = job.tw1;
        job.wins[k].win_ms = job.win_ms;
        job.wins[k].have_parts = job.have_parts;
        if (job.have_parts) job.wins[k].parts = job.parts;
        job.wins[k].solo = job.n_act == 1;
        if (!rt.slot_window_accept(b, job.wins[k])) return false;
        kept.push_back(job.wins[k].kept);
        if (job.confident && job.wins[k].want > 0) job.wins[k].want = kSpecMax;
        else
            job.wins[k].want = std::min(
                job.wins[k].want, std::min(job.per_slot_cap - 1, std::max(0, (job.spec_cap + job.share - 1) / job.share - 1)));
        if (job.wins[k].want > 0) {
            const Runtime::BSlot& sl = rt.bs[(size_t) b];
            dp.ds.push_back(&rt.slot_session(b));
            dp.anchors.push_back(sl.x);
            dp.dpos.push_back(sl.p);
            dp.dn.push_back(job.wins[k].want);
        }
    }
    const Clock::time_point kept0 = Clock::now();
    if (const basalt::model::Result r = job.ss[0]->decode_kept(job.ss.data(), kept.data(), (int) job.ss.size()); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    if (account_work) rt.gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - kept0).count();
    if (end_lookups) rt.stats_lookups_end();
    return true;
}

// Phase B1: emits accepted tokens and runs draft_batch with `busy_mask` naming cards executing earlier stages.
bool draft_pipe_job(Runtime& rt, SplitPipeJob& job, DraftPlan& dp, uint32_t busy_mask, bool account_work = true) {
    for (size_t k = 0; k < job.slots.size(); ++k) rt.slot_window_emit(job.slots[k], job.wins[k]);
    if (!dp.ds.empty()) {
        for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_busy_mask(busy_mask);
        const Clock::time_point draft0 = Clock::now();
        const basalt::model::Result r =
            dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), (int) dp.ds.size());
        if (account_work) rt.gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_busy_mask(0u);
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        for (size_t k = 0; k < job.slots.size(); ++k) job.wins[k].drafting = r.ok() && job.wins[k].want > 0;
    }
    return true;
}

// Phase B2: reads drafts and finishes each slot (including end_slot/drop_slot/kv_trim(0) when a slot completes).
bool end_pipe_job(Runtime& rt, SplitPipeJob& job) {
    for (size_t k = 0; k < job.slots.size(); ++k)
        if (!rt.slot_window_end(job.slots[k], job.wins[k])) return false;
    return true;
}

bool draft_and_end_pipe_job(Runtime& rt, SplitPipeJob& job, DraftPlan& dp, uint32_t busy_mask) {
    return draft_pipe_job(rt, job, dp, busy_mask, /*account_work=*/true) && end_pipe_job(rt, job);
}

struct RingPauseGuard {
    Runtime::SplitPipe& pipe;
    bool all = false;
    int stage = -1;

    explicit RingPauseGuard(Runtime::SplitPipe& p) : pipe(p) {}
    void pause_one(int s) {
        if (all || stage == s) return;
        pipe.pause_stage(s);
        stage = s;
    }
    void pause_all() {
        if (all) return;
        pipe.pause_all_workers();
        all = true;
        stage = -1;
    }
    ~RingPauseGuard() {
        if (all) pipe.resume_all_workers();
        else if (stage >= 0) pipe.resume_stage(stage);
    }
};

}  // namespace

bool step_2stage_pipe(Runtime& rt, Runtime::SplitPipe& pipe, std::unique_ptr<SplitPipeJob> next_job) {
    const Clock::time_point tick0 = Clock::now();
    const double overlap_work = std::max(0.0, rt.gap_work_ms - pipe.stage1_work0);
    const double overlap_emit = std::max(0.0, rt.gap_emit_ms - pipe.stage1_emit0);
    run_pipe_stage(*next_job, 0, /*trace_scope=*/true);
    std::unique_ptr<SplitPipeJob> prev = pipe.wait_stage1();
    const Clock::time_point tick1 = Clock::now();
    const double tick_ms = std::chrono::duration<double, std::milli>(tick1 - tick0).count();
    const double pre_s1_ms =
        prev ? std::max(0.0, std::chrono::duration<double, std::milli>(std::min(prev->stage_end, tick0) - pipe.stage1_t0).count())
             : 0.0;
    const bool busy = job_has_decoding(*next_job) || (prev && job_has_decoding(*prev));
    record_pipe_tick(rt,
                     split_pipe_2stage_metrics(tick_ms, pre_s1_ms, overlap_work, overlap_emit,
                                               next_job->last_stage_offload_ms, prev ? prev->last_stage_offload_ms : 0.0),
                     busy);
    if (!next_job->res.ok()) {
        std::printf("ERR %s\n", next_job->res.message.c_str());
        return false;
    }
    DraftPlan dp;
    if (!accept_pipe_job(rt, *prev, dp, /*end_lookups=*/true, /*account_work=*/true)) return false;
    bool prev_any_fin = false;
    for (const SlotWin& w : prev->wins)
        if (w.fin != nullptr) {
            prev_any_fin = true;
            break;
        }
    if (prev->ss[0]->split_pipeline_draft_on_stage1() || prev_any_fin) {
        if (!draft_and_end_pipe_job(rt, *prev, dp, /*busy_mask=*/0u)) return false;
        rt.stats_lookups_begin();
        pipe.launch(std::move(next_job), rt.gap_work_ms, rt.gap_emit_ms);
        return true;
    }
    rt.stats_lookups_begin();
    pipe.launch(std::move(next_job), rt.gap_work_ms, rt.gap_emit_ms);
    return draft_and_end_pipe_job(rt, *prev, dp, /*busy_mask=*/1u << 1);
}

bool step_nstage_ring(Runtime& rt, Runtime::SplitPipe& pipe,
                      std::vector<std::unique_ptr<SplitPipeJob>> new_jobs) {
    const int S = pipe.n_stages;
    pipe.ensure_ring_workers();
    if (!pipe.ring_lookups_open_) {
        rt.stats_lookups_begin();
        pipe.ring_lookups_open_ = true;
    }
    if (!new_jobs.empty()) pipe.enqueue_ring_jobs(std::move(new_jobs));

    const Clock::time_point tick0 = Clock::now();
    const double emit0 = rt.gap_emit_ms;

    std::unique_ptr<SplitPipeJob> fin;
    if (!pipe.pop_final_stage(fin)) return false;
    if (!fin) {
        pipe.ring_lookups_open_ = false;
        return true;
    }

    run_pipe_stage(*fin, S - 1, /*trace_scope=*/true);
    const Clock::time_point stage_end = fin->stage_end;

    if (!fin->res.ok()) {
        std::printf("ERR %s\n", fin->res.message.c_str());
        pipe.abort_ring(/*print_err=*/false);
        return false;
    }

    const bool any_other_inflight = pipe.has_inflight();
    const int dstage = fin->ss[0]->split_pipeline_draft_stage();
    const bool need_pause_draft = dstage >= 0 && dstage < S - 1;
    uint32_t busy_mask = any_other_inflight ? ((1u << (S - 1)) - 1u) : 0u;

    DraftPlan dp;
    if (!accept_pipe_job(rt, *fin, dp, /*end_lookups=*/false, /*account_work=*/false)) {
        pipe.abort_ring(/*print_err=*/false);
        return false;
    }

    bool any_fin = false;
    for (const SlotWin& w : fin->wins)
        if (w.fin != nullptr) {
            any_fin = true;
            break;
        }

    RingPauseGuard pause_guard(pipe);
    if (need_pause_draft && any_other_inflight) {
        pause_guard.pause_one(dstage);
        busy_mask &= ~(1u << dstage);
    }

    const bool draft_ok = draft_pipe_job(rt, *fin, dp, busy_mask, /*account_work=*/false);

    const Clock::time_point tick1 = Clock::now();
    const double emit_ms = std::max(0.0, rt.gap_emit_ms - emit0);
    const double post_ms =
        std::max(0.0, std::chrono::duration<double, std::milli>(tick1 - stage_end).count() - emit_ms);
    const double stage_wall_ms = std::chrono::duration<double, std::milli>(std::min(stage_end, tick1) - tick0).count();
    const double tick_wall_ms = std::chrono::duration<double, std::milli>(tick1 - tick0).count();
    const double max_off = std::max(fin->last_stage_offload_ms, pipe.take_max_worker_offload_ms());
    record_pipe_tick(rt, split_pipe_tick_metrics(stage_wall_ms, tick_wall_ms, max_off, emit_ms),
                     job_has_decoding(*fin) || any_other_inflight);
    rt.stats_lookups_end();
    if (!any_other_inflight) pipe.ring_lookups_open_ = false;

    if (!draft_ok) {
        pipe.abort_ring(/*print_err=*/false);
        return false;
    }

    if (any_fin && any_other_inflight) {
        const Clock::time_point q0 = Clock::now();
        pause_guard.pause_all();
        const double pause_ms = std::chrono::duration<double, std::milli>(Clock::now() - q0).count();
        rt.gap_work_ms += pause_ms;
        rt.decode_busy_s += pause_ms / 1000.0;
    }
    // Capture async draft_end() wait inside end_pipe_job() so m=1 (async draft_begin + sync draft_end) and
    // m>=2 (sync draft_batch) report identical end-to-end stage costs in SplitPipeStageCost (decode_busy_s
    // excludes drafting symmetrically for both, matching batch_round.cpp and decode_loop.hpp).
    const double work_before_end = rt.gap_work_ms;
    if (!end_pipe_job(rt, *fin)) {
        pipe.abort_ring(/*print_err=*/false);
        return false;
    }
    const double end_draft_ms = std::max(0.0, rt.gap_work_ms - work_before_end);
    const double effective_stage_ms = std::max(fin->max_stage_ms, fin->last_stage_ms + post_ms + end_draft_ms);
    const double rt_ms = fin->win_ms + post_ms + end_draft_ms;
    if (!any_fin && !fin->ss.empty() && !fin->ss[0]->window_cold() && effective_stage_ms > 0.0) {
        pipe.observe_stage_ms((int) fin->slots.size(), effective_stage_ms, rt_ms);
    }
    return true;
}

bool Runtime::drain_split_pipeline() {
    if (split_pipe_) split_pipe_->clear_pending_coalesce();
    if (!split_pipe_ || !split_pipe_->has_inflight()) return true;
    // Account only the time before the drain as between-rounds command work; the drain's own ticks are
    // GPU decode work (`gap_work_ms`) and advance `round_end_` on exit so they are never double-counted.
    if (round_end_.time_since_epoch().count() != 0)
        gap_between_ms += std::chrono::duration<double, std::milli>(Clock::now() - round_end_).count();
    struct DrainRoundOut {
        Runtime& rt;
        ~DrainRoundOut() {
            if (rt.round_end_.time_since_epoch().count() != 0) rt.round_end_ = Clock::now();
        }
    } const drain_out{*this};
    if (split_pipe_->n_stages >= 3) {
        while (split_pipe_->has_inflight()) {
            if (!step_nstage_ring(*this, *split_pipe_)) return false;
        }
        return true;
    }
    const Clock::time_point w0 = Clock::now();
    const double overlap_work = std::max(0.0, gap_work_ms - split_pipe_->stage1_work0);
    const double overlap_emit = std::max(0.0, gap_emit_ms - split_pipe_->stage1_emit0);
    std::unique_ptr<SplitPipeJob> job = split_pipe_->wait_stage1();
    if (!job) return true;
    const double wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    const double pre_s1_ms =
        std::max(0.0, std::chrono::duration<double, std::milli>(std::min(job->stage_end, w0) - split_pipe_->stage1_t0).count());
    record_pipe_tick(*this,
                     split_pipe_2stage_metrics(wait_ms, pre_s1_ms, overlap_work, overlap_emit, 0.0,
                                               job->last_stage_offload_ms),
                     job_has_decoding(*job));
    DraftPlan dp;
    return accept_pipe_job(*this, *job, dp) && draft_and_end_pipe_job(*this, *job, dp, /*busy_mask=*/0u);
}

}  // namespace basalt::program::serve
