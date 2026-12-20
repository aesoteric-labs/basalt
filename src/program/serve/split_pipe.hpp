// src/program/serve/split_pipe.hpp - multi-card SplitPipe state and stage-execution helpers for batch_round.cpp.
#pragma once

#include "slot_window.hpp"
#include "state.hpp"

#include "basalt/core/window_parts.hpp"
#include "basalt/model/batch_driver.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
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
    StageWorker workers[kMaxStages];
    std::unique_ptr<SplitPipeJob> cur;                  // 2-stage: in-flight stage-1 job
    Clock::time_point stage1_t0{};                      // 2-stage: launch timestamp of `cur`
    double stage1_work0 = 0;                            // 2-stage: gap_work_ms at `stage1_t0`
    double stage1_emit0 = 0;                            // 2-stage: gap_emit_ms at `stage1_t0`
    std::unique_ptr<SplitPipeJob> waiting[kMaxStages];  // N-stage (N >= 3): job queued for stage s (1 <= s < n_stages)
    int last_nonbatch_slot = -1;

    ~SplitPipe() { shutdown(); }

    void configure(int stages) { n_stages = std::clamp(stages, 2, kMaxStages); }

    bool has_inflight() const {
        if (cur) return true;
        for (int s = 1; s < n_stages; ++s)
            if (waiting[s]) return true;
        return false;
    }

    int inflight_slot_count() const {
        int n = cur ? (int) cur->slots.size() : 0;
        for (int s = 1; s < n_stages; ++s)
            if (waiting[s]) n += (int) waiting[s]->slots.size();
        return n;
    }

    bool slot_inflight(int b) const {
        const auto has = [b](const std::unique_ptr<SplitPipeJob>& j) {
            return j && std::find(j->slots.begin(), j->slots.end(), b) != j->slots.end();
        };
        if (has(cur)) return true;
        for (int s = 1; s < n_stages; ++s)
            if (has(waiting[s])) return true;
        return false;
    }

    void clear_waiting() {
        for (int s = 0; s < kMaxStages; ++s) waiting[s].reset();
    }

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
        for (int s = 0; s < kMaxStages; ++s) workers[s].shutdown();
    }
};

bool step_2stage_pipe(Runtime& rt, Runtime::SplitPipe& pipe, std::unique_ptr<SplitPipeJob> next_job);
bool run_nstage_pipe_tick(Runtime& rt, Runtime::SplitPipe& pipe, std::unique_ptr<SplitPipeJob> job0,
                          bool* finished_any = nullptr);

}  // namespace basalt::program::serve
