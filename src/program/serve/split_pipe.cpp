// src/program/serve/split_pipe.cpp - multi-card SplitPipe worker pool, stage execution, and decode-gap telemetry.
#include "split_pipe.hpp"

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
    th = std::thread([this] {
        for (;;) {
            SplitPipeJob* j = nullptr;
            int st = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this] { return pending || stop; });
                if (stop && !pending) return;
                pending = false;
                j = job;
                st = stage;
            }
            run_pipe_stage(*j, st, /*trace_scope=*/false);
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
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
    }
    cv.notify_one();
}

void Runtime::SplitPipe::StageWorker::wait() {
    std::unique_lock<std::mutex> lk(mu);
    if (!job) return;
    cv.wait(lk, [this] { return done; });
    job = nullptr;
    done = false;
}

void Runtime::SplitPipe::StageWorker::shutdown() {
    if (!th.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
    }
    cv.notify_one();
    th.join();
}

void Runtime::SplitPipeDeleter::operator()(SplitPipe* p) const { delete p; }

bool Runtime::pipeline_slot_inflight(int b) const { return split_pipe_ && split_pipe_->slot_inflight(b); }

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

// Phase A of completing a finished final-stage job (runs while the head card is idle on this thread).
// `end_lookups` is false when earlier pipeline stages are still running concurrently on other cards, so
// non-atomic per-card lookup counters are only sampled after those workers join.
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
    if (prev->ss[0]->split_pipeline_draft_on_stage1()) {
        if (!draft_and_end_pipe_job(rt, *prev, dp, /*busy_mask=*/0u)) return false;
        rt.stats_lookups_begin();
        pipe.launch(std::move(next_job), rt.gap_work_ms, rt.gap_emit_ms);
        return true;
    }
    rt.stats_lookups_begin();
    pipe.launch(std::move(next_job), rt.gap_work_ms, rt.gap_emit_ms);
    return draft_and_end_pipe_job(rt, *prev, dp, /*busy_mask=*/1u << 1);
}

bool run_nstage_pipe_tick(Runtime& rt, Runtime::SplitPipe& pipe, std::unique_ptr<SplitPipeJob> job0, bool* finished_any) {
    const int S = pipe.n_stages;
    std::unique_ptr<SplitPipeJob> launched[Runtime::SplitPipe::kMaxStages];
    std::unique_ptr<SplitPipeJob> fin = std::move(pipe.waiting[S - 1]);
    if (finished_any) *finished_any = (fin != nullptr);
    launched[0] = std::move(job0);
    for (int s = 1; s < S - 1; ++s) launched[s] = std::move(pipe.waiting[s]);

    if (fin) rt.stats_lookups_begin();
    const Clock::time_point tick0 = Clock::now();
    const double emit0 = rt.gap_emit_ms;
    uint32_t busy_mask = 0;
    bool tick_busy = fin && job_has_decoding(*fin);
    for (int s = 0; s < S - 1; ++s) {
        if (launched[s]) {
            busy_mask |= (1u << s);
            tick_busy = tick_busy || job_has_decoding(*launched[s]);
            pipe.workers[s].launch(s, launched[s].get());
        }
    }

    bool ok = true;
    bool defer_finish = false;
    Clock::time_point stage_end = tick0;
    double max_off = 0.0;
    if (fin) {
        run_pipe_stage(*fin, S - 1, /*trace_scope=*/true);
        stage_end = std::max(stage_end, fin->stage_end);
        max_off = std::max(max_off, fin->last_stage_offload_ms);
        const int dstage = fin->ss[0]->split_pipeline_draft_stage();
        defer_finish = dstage >= 0 && dstage < S - 1 && (busy_mask & (1u << dstage)) != 0;
        if (!defer_finish) {
            DraftPlan dp;
            ok = accept_pipe_job(rt, *fin, dp, /*end_lookups=*/false, /*account_work=*/false) &&
                 draft_pipe_job(rt, *fin, dp, busy_mask, /*account_work=*/false);
        }
    }

    for (int s = 0; s < S - 1; ++s) {
        if (launched[s]) {
            pipe.workers[s].wait();
            stage_end = std::max(stage_end, launched[s]->stage_end);
            max_off = std::max(max_off, launched[s]->last_stage_offload_ms);
        }
    }
    const Clock::time_point tick1 = Clock::now();
    const double stage_wall_ms = std::chrono::duration<double, std::milli>(std::min(stage_end, tick1) - tick0).count();
    const double tick_wall_ms = std::chrono::duration<double, std::milli>(tick1 - tick0).count();
    record_pipe_tick(rt, split_pipe_tick_metrics(stage_wall_ms, tick_wall_ms, max_off, rt.gap_emit_ms - emit0), tick_busy);
    if (!ok) {
        pipe.clear_waiting();
        return false;
    }
    if (fin) {
        if (defer_finish) {
            DraftPlan dp;
            if (!accept_pipe_job(rt, *fin, dp, /*end_lookups=*/true, /*account_work=*/true) ||
                !draft_and_end_pipe_job(rt, *fin, dp, /*busy_mask=*/0u)) {
                pipe.clear_waiting();
                return false;
            }
        } else {
            rt.stats_lookups_end();
            if (!end_pipe_job(rt, *fin)) {
                pipe.clear_waiting();
                return false;
            }
        }
    }
    for (int s = 0; s < S - 1; ++s) {
        if (launched[s] && !launched[s]->res.ok()) {
            std::printf("ERR %s\n", launched[s]->res.message.c_str());
            pipe.clear_waiting();
            return false;
        }
    }
    for (int s = S - 2; s >= 0; --s) pipe.waiting[s + 1] = std::move(launched[s]);
    return true;
}

bool Runtime::drain_split_pipeline() {
    if (!split_pipe_ || !split_pipe_->has_inflight()) return true;
    if (split_pipe_->n_stages >= 3) {
        while (split_pipe_->has_inflight()) {
            if (!run_nstage_pipe_tick(*this, *split_pipe_, nullptr)) return false;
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
