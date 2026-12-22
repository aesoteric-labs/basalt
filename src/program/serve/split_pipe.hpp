// src/program/serve/split_pipe.hpp - multi-card SplitPipe state, async N-stage ring-queue workers, and stage helpers.
#pragma once

#include "batch_plan.hpp"
#include "slot_window.hpp"
#include "state.hpp"

#include "basalt/core/window_parts.hpp"
#include "basalt/model/batch_driver.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::program::serve {

struct SplitPipeJob {
    std::vector<int> slots;
    std::vector<SlotWin> wins;
    std::vector<basalt::model::ModelSession*> ss;
    std::vector<basalt::model::DecodeRequest> rq;
    Clock::time_point t0{}, tw0{}, tw1{}, stage_end{};
    double win_ms = 0;
    double last_stage_ms = 0;
    double max_stage_ms = 0;
    double last_stage_offload_ms = 0;
    bool have_parts = false;
    basalt::core::WindowParts parts{};
    int spec_cap = 0;
    int per_slot_cap = 0;
    int n_act = 0;
    int share = 0;   // the slots that share the job's rows (pipeline_share_slots): its drafts' cap, not n_act
    bool confident = false;
    basalt::model::Result res{};
};

void run_pipe_stage(SplitPipeJob& j, int st, bool trace_scope);
void rebind_win_ptrs(SlotWin& w);
void record_pipe_tick(Runtime& rt, const SplitPipeTickMetrics& m, bool busy);
bool job_has_decoding(const SplitPipeJob& job);

struct Runtime::SplitPipe {
    static constexpr int kMaxStages = 4;

    struct StageWorker {
        std::mutex mu;
        std::condition_variable cv;
        std::thread th;
        bool stop = false;
        bool pending = false;
        bool done = false;
        int stage = 0;
        SplitPipeJob* job = nullptr;

        void ensure();
        void launch(int st, SplitPipeJob* j);
        void wait();
        void shutdown();
    };

    int n_stages = 2;
    StageWorker workers[kMaxStages];                    // 2-stage: background stage-1 worker (workers[1])
    std::unique_ptr<SplitPipeJob> cur;                  // 2-stage: in-flight stage-1 job
    Clock::time_point stage1_t0{};                      // 2-stage: launch timestamp of `cur`
    double stage1_work0 = 0;                            // 2-stage: gap_work_ms at `stage1_t0`
    double stage1_emit0 = 0;                            // 2-stage: gap_emit_ms at `stage1_t0`
    int last_nonbatch_slot = -1;

    // Async N-stage (N >= 3) ring-queue state:
    // - Background worker `ring_th_[s]` owns stage `s` for `0 <= s < n_stages - 1`.
    // - Main thread owns stage `n_stages - 1` (head), accept, emit, draft, end, and Runtime state.
    // - `ring_q_[0]` holds ready microbatches feeding stage 0; `ring_q_[s]` (1 <= s < n_stages) is a
    //   1-slot handoff queue from stage s-1 to stage s. Checking `ring_q_[s+1].empty()` before stage s
    //   starts guarantees double-buffered `handoff_slot` parity (0/1) never collides across cuts.
    mutable std::mutex ring_mu_;
    std::condition_variable ring_cv_;
    std::thread ring_th_[kMaxStages];
    std::deque<std::unique_ptr<SplitPipeJob>> ring_q_[kMaxStages];
    std::unique_ptr<SplitPipeJob> ring_active_[kMaxStages];
    bool ring_pause_[kMaxStages] = {};
    double ring_offload_ms_[kMaxStages] = {};
    bool ring_stop_ = false;
    bool ring_err_ = false;
    std::string ring_err_msg_;
    int ring_started_stages_ = 0;
    bool ring_lookups_open_ = false;
    SplitPipeStageCost stage_cost_{};

    ~SplitPipe() { shutdown(); }

    void configure(int stages) {
        const int next = std::clamp(stages, 2, kMaxStages);
        if (next != n_stages) {
            shutdown_ring();
            stage_cost_.reset();
            n_stages = next;
        }
    }

    const SplitPipeStageCost& stage_cost() const { return stage_cost_; }
    void observe_stage_ms(int slots, double stage_ms) { stage_cost_.observe(slots, stage_ms); }

    bool has_inflight() const;
    bool has_ring_error() const;
    int inflight_slot_count() const;
    int inflight_job_count() const;
    bool slot_inflight(int b) const;

    void ensure_ring_workers();
    void enqueue_ring_jobs(std::vector<std::unique_ptr<SplitPipeJob>> jobs);
    bool pop_final_stage(std::unique_ptr<SplitPipeJob>& out);
    double take_max_worker_offload_ms();
    void pause_stage(int s);
    void resume_stage(int s);
    void pause_all_workers();
    void resume_all_workers();
    void abort_ring(bool print_err);
    void shutdown_ring();

    void launch(std::unique_ptr<SplitPipeJob> job, double work0 = 0, double emit0 = 0) {
        stage1_t0 = Clock::now();
        stage1_work0 = work0;
        stage1_emit0 = emit0;
        cur = std::move(job);
        workers[1].launch(1, cur.get());
    }

    std::unique_ptr<SplitPipeJob> wait_stage1() {
        if (!cur) return nullptr;
        workers[1].wait();
        return std::move(cur);
    }

    void shutdown() {
        shutdown_ring();
        for (int s = 0; s < kMaxStages; ++s) workers[s].shutdown();
    }

private:
    bool has_ring_work_locked() const;
    void ring_worker_loop(int s);
};

bool step_2stage_pipe(Runtime& rt, Runtime::SplitPipe& pipe, std::unique_ptr<SplitPipeJob> next_job);
bool step_nstage_ring(Runtime& rt, Runtime::SplitPipe& pipe,
                      std::vector<std::unique_ptr<SplitPipeJob>> new_jobs = {});

}  // namespace basalt::program::serve
