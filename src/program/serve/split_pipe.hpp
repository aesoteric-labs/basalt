// src/program/serve/split_pipe.hpp - multi-card SplitPipe state, async N-stage ring-queue workers, and stage helpers.
#pragma once

#include "batch_plan.hpp"
#include "slot_window.hpp"
#include "state.hpp"

#include "basalt/core/window_parts.hpp"
#include "basalt/model/batch_driver.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace basalt::program::serve {

/// True when stdin command `line` received while batch slots are actively decoding requires draining the
/// split pipeline before dispatch. Lightweight host/control commands (BSTOP, BYIELD, PFREE, PMATCH, TRACE,
/// STATS, ERR_GENT, CACHE CLEAR, and commands refused while batching such as VRAM/SLEEP/WAKE) keep all
/// pipeline stages running continuously with zero drain stall.
inline bool command_needs_pipeline_drain(std::string_view line) {
    if (line.rfind("BSTOP ", 0) == 0 || line.rfind("BYIELD", 0) == 0 || line.rfind("PFREE ", 0) == 0 ||
        line.rfind("PMATCH ", 0) == 0 || line == "TRACE" || line == "STATS" || line.rfind("ERR_GENT ", 0) == 0 ||
        line == "CACHE CLEAR" || line.rfind("VRAM", 0) == 0 || line == "SLEEP" || line == "WAKE")
        return false;
    return true;
}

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
        // Lock-free wake bitmask mirrored under `mu` for bounded spin-poll handoff:
        // bit 0 = pending, bit 1 = done, bit 2 = stop.
        std::atomic<uint32_t> wake_state{0};
        int stage = 0;
        SplitPipeJob* job = nullptr;

        void sync_wake_locked() {
            const uint32_t bits = (pending ? 1u : 0u) | (done ? 2u : 0u) | (stop ? 4u : 0u);
            wake_state.store(bits, std::memory_order_release);
        }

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
    //   depth-2 handoff queue from stage s-1 to stage s (`kRingQueueDepth = 2`) so upstream stages stay
    //   fed while the head stage runs DSpark drafting. Checking `ring_q_[s+1].size() < kRingQueueDepth`
    //   guarantees at most 3 jobs span any cut simultaneously, matching triple-buffered `handoff_slot`
    //   (`BatchShared::kHandoffSlots == 3`) with zero aliasing across cuts.
    static constexpr size_t kRingQueueDepth = 2;
    mutable std::mutex ring_mu_;
    std::condition_variable ring_cv_;
    std::thread ring_th_[kMaxStages];
    std::deque<std::unique_ptr<SplitPipeJob>> ring_q_[kMaxStages];
    std::unique_ptr<SplitPipeJob> ring_active_[kMaxStages];
    bool ring_pause_[kMaxStages] = {};
    double ring_offload_ms_[kMaxStages] = {};
    bool ring_stop_ = false;
    bool ring_err_ = false;
    // Lock-free mirrors of ring queue/active/pause/control state updated under `ring_mu_`
    // so stage workers and pop_final_stage can spin-poll without mutex contention.
    std::atomic<uint32_t> ring_q_sz_[kMaxStages]{};
    std::atomic<uint8_t> ring_active_flag_[kMaxStages]{};
    std::atomic<uint8_t> ring_pause_flag_[kMaxStages]{};
    std::atomic<uint8_t> ring_ctrl_{0};   // bit 0 = ring_stop_, bit 1 = ring_err_
    std::string ring_err_msg_;
    int ring_started_stages_ = 0;
    bool ring_lookups_open_ = false;
    SplitPipeStageCost stage_cost_{};
    std::vector<int> pending_coalesce;   // slots held for at most 1 ring tick to coalesce under-batched m=1 jobs

    ~SplitPipe() { shutdown(); }

    void configure(int stages) {
        const int next = std::clamp(stages, 2, kMaxStages);
        if (next != n_stages) {
            shutdown_ring();
            stage_cost_.reset();
            pending_coalesce.clear();
            n_stages = next;
        }
    }

    const SplitPipeStageCost& stage_cost() const { return stage_cost_; }
    void observe_stage_ms(int slots, double stage_ms, double rt_ms = 0.0) { stage_cost_.observe(slots, stage_ms, rt_ms); }
    void note_m2_launch() { stage_cost_.note_m2_launch(); }
    void clear_pending_coalesce() { pending_coalesce.clear(); }

    bool has_inflight() const;
    bool has_ring_error() const;
    int inflight_slot_count() const;
    int inflight_job_count() const;
    int next_final_slot_count() const;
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
    void sync_ring_atomics_locked();
    bool has_ring_work_locked() const;
    void ring_worker_loop(int s);
};

bool step_2stage_pipe(Runtime& rt, Runtime::SplitPipe& pipe, std::unique_ptr<SplitPipeJob> next_job);
bool step_nstage_ring(Runtime& rt, Runtime::SplitPipe& pipe,
                      std::vector<std::unique_ptr<SplitPipeJob>> new_jobs = {});

}  // namespace basalt::program::serve
