// src/program/serve/batch_round.cpp - the batch slots' rounds, for every model (docs/architecture/batching.md): the split pipeline
// across two or more cards, then each round: the windows, the rows they share, the groups that run as one batch through the model's sessions,
// then each slot's accepted drafts, grammar, logprobs, tokens out and next drafts.
#include "slot_window.hpp"
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "prompt_parts.hpp"
#include "split_pipe.hpp"
#include "state.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/protocol.hpp"

#include <cstdlib>
#include <iterator>

namespace basalt::program::serve {

// A/B switch while the draft cost model is measured: BASALT_EXP_DRAFT_COST=1 prices a round's draft rows (DraftCost)
static bool draft_cost_on() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_EXP_DRAFT_COST");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// One window of every ready active slot.  A model that does not batch decodes them one session at a time: the slot's drafts
// as a solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does
// packs the windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the
// weights, a lone window as a solo one; each group's sessions learn the rows they keep, then draft as one pass, and every
// slot then finishes as above.  On a 2-card split model that supports stage0/stage1 pipelining, >= 2 active decoding slots
// split into two balanced microbatches so card 0 (stage 0 + drafting) overlaps card 1 (stage 1) continuously across rounds.
bool Runtime::batch_round() {
    if (o.conversation_cache_prefault_mib > 0) {
        int largest = -1;
        for (int b = 0; b < (int) bs.size(); ++b)
            if (bs[(size_t) b].active && !bs[(size_t) b].swapped &&
                (largest < 0 || bs[(size_t) b].p > bs[(size_t) largest].p)) largest = b;
        if (largest >= 0) set_park_prefault_target(bs[(size_t) largest].p, false, largest);
    }
    // the command thread's work between two rounds (decode_gaps.hpp): the span from the last round's end to here;
    // counted here rather than in dispatch(), so the prompt reads' next_batch_window rounds are counted too
    if (round_end_.time_since_epoch().count() != 0) {
        gap_between_ms += std::chrono::duration<double, std::milli>(Clock::now() - round_end_).count();
        round_end_ = {};   // consumed here so any fallback drain_split_pipeline() inside this round does not double-count it
    }
    struct RoundOut {
        Runtime& rt;
        ~RoundOut() { rt.round_end_ = Clock::now(); }   // the round ends on the way out, at any return point
    } const round_out{*this};
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        return false;
    };
    const auto use_draft_cost = [&](const basalt::model::ModelSession& s, int active_slots) {
        return should_use_draft_cost(o.reproducible, s.max_window(), s.split_pipeline_capable(),
                                     s.full_draft_windows(), s.measured_rounds(), s.routed_experts().first,
                                     s.off_card_expert_share(), draft_cost_on(), active_slots);
    };
    const auto plan_windows = [&](const std::vector<int>& slots_in, int total_act, int cap, std::vector<SlotWin>& wins,
                                  std::vector<int>& rows, int& spec_cap, int& per_slot_cap, bool& confident, int share_slots) {
        constexpr int kShortSpecCap = 16;
        constexpr int kLongSpecCap = 96;
        const int n_local = (int) slots_in.size();
        const int slot_cap_by_n = total_act >= 24 ? 2 : total_act >= 6 ? 3 : total_act >= 2 ? 5 : cap;
        spec_cap = cap;
        per_slot_cap = std::min(cap, slot_cap_by_n);
        wins.resize(slots_in.size());
        rows.resize(slots_in.size());
        confident = false;
        const BSlot& s0 = bs[(size_t) slots_in[0]];
        if (use_draft_cost(slot_session(slots_in[0]), total_act)) {
            // the draft rows the windows' cost model prices best, taken in order of their calibrated chance
            const int most = std::max(1, slot_session(slots_in[0]).max_window());
            std::vector<const float*> chs(slots_in.size());
            std::vector<int> nds(slots_in.size());
            std::vector<const basalt::spec::RequestSpecCalibration*> cals(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const BSlot& sl = bs[(size_t) slots_in[(size_t) i]];
                chs[(size_t) i] = sl.dprob;
                nds[(size_t) i] = sl.n_dr;
                cals[(size_t) i] = &sl.spec_cal;
            }
            const std::vector<std::vector<double>> joint = calibrated_batch_joint(*bpolicy, chs, nds, most - 1, cals);
            const std::vector<int> share = dcost.shares(joint, most, cap);
            per_slot_cap = most;
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = true;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        } else if (slot_session(slots_in[0]).full_draft_windows()) {   // every slot its whole window, within the round's rows
            per_slot_cap = full_window_rows(cap, share_slots);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const int fair_cap =
                share_slots <= n_local ? std::max(n_local, cap * ((n_local + std::max(1, share_slots) - 1) / std::max(1, share_slots)))
                                       : std::max(n_local, cap * n_local / std::max(1, total_act));
            const std::vector<int> share = batch_fair_shares(rows, fair_cap);
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else if (slot_session(slots_in[0]).own_window(s0.dprob, s0.n_dr) > 0) {
            int64_t max_pos = 0;
            for (int i = 0; i < n_local; ++i) max_pos = std::max(max_pos, bs[(size_t) slots_in[(size_t) i]].p);
            spec_cap = max_pos >= 4096 ? std::min(cap, kLongSpecCap) : std::min(cap, kShortSpecCap);
            const int row_cap = std::min(cap, std::max(n_local, spec_cap));
            per_slot_cap = std::min(row_cap, slot_cap_by_n);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const std::vector<int> share = batch_fair_shares(rows, row_cap);
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else {
            confident = total_act > 1;
            if (confident) per_slot_cap = std::min(cap, kSpecMax + 1);
            std::vector<const float*> chs(slots_in.size());
            std::vector<int> nds(slots_in.size());
            std::vector<const basalt::spec::RequestSpecCalibration*> cals(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const BSlot& sl = bs[(size_t) slots_in[(size_t) i]];
                chs[(size_t) i] = sl.dprob;
                nds[(size_t) i] = sl.n_dr;
                cals[(size_t) i] = &sl.spec_cal;
            }
            const std::vector<std::vector<double>> joint =
                calibrated_batch_joint(*bpolicy, chs, nds, std::max(0, per_slot_cap - 1), cals);
            const std::vector<int> share =
                confident ? batch_confident_shares(joint, (int) bs.size(), cap, total_act) : batch_shares(joint, cap);
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = confident;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], std::min(share[(size_t) i], per_slot_cap));
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        }
    };
    // Each group's rows down to a canonical graph width: the longest decoding windows give up their last draft rows
    // first (a slot keeps its own row; a slot reading its prompt is not trimmed). Non-SplitPipe solo groups run
    // decode_window() rather than decode_batch(), so `include_solo` is false on that path.
    const auto trim_group_rows = [&](const std::vector<int>& slots_in, std::vector<SlotWin>& wins_in,
                                     std::vector<int>& rows_in, const std::vector<std::vector<size_t>>& groups_in,
                                     bool include_solo) {
        if (slots_in.empty()) return;
        for (const std::vector<size_t>& group : groups_in) {
            if (!include_solo && group.size() <= 1) continue;
            int total = 0;
            for (const size_t i : group) total += rows_in[i];
            const int target = slot_session(slots_in[0]).window_rows_class(total);
            if (target >= total) continue;
            std::vector<int> want(rows_in);
            for (int over = total - target; over > 0; --over) {
                size_t best = SIZE_MAX;
                for (const size_t i : group)
                    if (want[i] > 1 && bs[(size_t) slots_in[i]].pend.empty() &&
                        (best == SIZE_MAX || want[i] >= want[best]))
                        best = i;
                if (best == SIZE_MAX) break;
                --want[best];
            }
            for (const size_t i : group)
                if (want[i] < rows_in[i]) {
                    slot_window_begin(slots_in[i], wins_in[i], want[i]);
                    rows_in[i] = wins_in[i].T;
                }
        }
    };
    const auto make_job = [&](const std::vector<int>& slots_in, std::vector<SlotWin>& wins_in, const std::vector<size_t>& group,
                              int spec_cap, int per_slot_cap, int n_act, bool confident) {
        auto job = std::make_unique<SplitPipeJob>();
        job->t0 = Clock::now();
        job->spec_cap = spec_cap;
        job->per_slot_cap = per_slot_cap;
        job->n_act = n_act;
        job->share = n_act;
        job->confident = confident;
        job->slots.reserve(group.size());
        job->wins.reserve(group.size());
        job->ss.reserve(group.size());
        job->rq.reserve(group.size());
        for (const size_t i : group) {
            job->slots.push_back(slots_in[i]);
            job->wins.push_back(std::move(wins_in[i]));
            job->ss.push_back(&slot_session(slots_in[i]));
        }
        for (size_t k = 0; k < job->wins.size(); ++k) {
            rebind_win_ptrs(job->wins[k]);
            job->rq.push_back(job->wins[k].d);
        }
        return job;
    };
    // Steady-state split-pipeline continuation: earlier microbatches are already in flight across the split stages.
    if (split_pipe_ && split_pipe_->has_inflight()) {
        if (split_pipe_->n_stages >= 3 && split_pipe_->has_ring_error()) {
            split_pipe_->abort_ring(/*print_err=*/true);
            return false;
        }
        std::vector<int> avail;
        bool any_reading = false;
        bool any_unready = false;
        for (int b = 0; b < (int) bs.size(); ++b) {
            if (split_pipe_->slot_inflight(b)) continue;
            if (bs[(size_t) b].active && bs[(size_t) b].stop) {
                const bool paused = pipeline_async_active();
                if (paused) {
                    const Clock::time_point q0 = Clock::now();
                    pipeline_quiesce_begin();
                    const double qms = std::chrono::duration<double, std::milli>(Clock::now() - q0).count();
                    gap_work_ms += qms;
                    decode_busy_s += qms / 1000.0;
                }
                end_slot(b, "cancel");
                std::fflush(stdout);
                if (paused) pipeline_quiesce_end();
                continue;
            }
            if (bs[(size_t) b].active) {
                if (slot_ready(b)) {
                    avail.push_back(b);
                    if (!bs[(size_t) b].pend.empty()) any_reading = true;
                } else {
                    any_unready = true;
                }
            }
        }
        const auto all_pipe_ok = [&](const std::vector<int>& ss) {
            return !ss.empty() && std::all_of(ss.begin(), ss.end(), [&](int b) { return slot_session(b).split_pipeline_capable(); });
        };
        if (split_pipe_->n_stages >= 3) {
            if (avail.empty() && !any_reading && !any_unready) {
                split_pipe_->clear_pending_coalesce();
                return step_nstage_ring(*this, *split_pipe_);
            }
            const int cap = !avail.empty() ? slot_session(avail[0]).batch_rows() : 0;
            if (!avail.empty() && !any_reading && all_pipe_ok(avail)) {
                if (cap <= 0) {
                    split_pipe_->clear_pending_coalesce();
                    std::vector<int> ord;
                    ord.reserve(avail.size());
                    for (int b : avail)
                        if (b > split_pipe_->last_nonbatch_slot) ord.push_back(b);
                    for (int b : avail)
                        if (b <= split_pipe_->last_nonbatch_slot) ord.push_back(b);
                    std::vector<std::unique_ptr<SplitPipeJob>> jobs;
                    jobs.reserve(ord.size());
                    for (int next_b : ord) {
                        std::vector<int> one_slot{next_b};
                        std::vector<SlotWin> one_win(1);
                        slot_window_begin(next_b, one_win[0], 1 << 20);
                        jobs.push_back(make_job(one_slot, one_win, {0}, 1 << 20, 1 << 20, 1, false));
                        split_pipe_->last_nonbatch_slot = next_b;
                    }
                    return step_nstage_ring(*this, *split_pipe_, std::move(jobs));
                }
                const int total_act = (int) avail.size() + split_pipe_->inflight_slot_count();
                const int inflight_jobs = split_pipe_->inflight_job_count();
                const int max_win = std::max(1, slot_session(avail[0]).max_window());
                const int max_slots_per_grp = std::max(1, cap / max_win);
                const int target_k = split_pipeline_ring_groups_count(
                    total_act, split_pipe_->n_stages, split_pipe_->stage_cost(), max_slots_per_grp,
                    /*allow_probe=*/true);
                const int target_max_slots = (total_act + target_k - 1) / target_k;
                const bool had_pending = !split_pipe_->pending_coalesce.empty();
                split_pipe_->clear_pending_coalesce();
                // If the ring is under-coalesced (launching `avail` now would keep more than `target_k` jobs in
                // flight) and both `avail` and the next job to return from the ring are smaller than
                // `target_max_slots`, hold `avail` for at most 1 ring tick so the two under-sized jobs merge into
                // a wider microbatch without draining the ring (or oscillating against an already full-sized job).
                const int next_pop_slots = split_pipe_->next_final_slot_count();
                if (!had_pending && total_act > split_pipe_->n_stages && inflight_jobs >= target_k &&
                    inflight_jobs > 0 && (int) avail.size() < target_max_slots && next_pop_slots > 0 &&
                    next_pop_slots < target_max_slots && max_slots_per_grp >= 2) {
                    split_pipe_->pending_coalesce = avail;
                    return step_nstage_ring(*this, *split_pipe_);
                }
                const int make_k = std::clamp(target_k - inflight_jobs, 1, (int) avail.size());
                const size_t seg_cap =
                    std::min<size_t>(basalt::kernels::kWindowSegsMax, (size_t) std::max(1, target_max_slots));
                std::vector<SlotWin> wins;
                std::vector<int> rows;
                int spec_cap = 0, per_slot_cap = 0;
                bool confident = false;
                const bool full = slot_session(avail[0]).full_draft_windows();
                const int micro_cap = pipeline_job_cap(cap, (int) avail.size(), total_act, full);
                const int plan_share =
                    full ? std::clamp(((int) avail.size() + make_k - 1) / make_k, 1, std::max(1, target_max_slots))
                         : total_act;
                plan_windows(avail, total_act, micro_cap, wins, rows, spec_cap, per_slot_cap, confident, plan_share);
                const std::vector<std::vector<size_t>> groups =
                    make_k > 1 ? split_pipeline_groups(rows, cap, make_k, seg_cap) : batch_groups(rows, cap, seg_cap);
                if (!groups.empty()) {
                    trim_group_rows(avail, wins, rows, groups, /*include_solo=*/true);
                    std::vector<std::unique_ptr<SplitPipeJob>> jobs;
                    jobs.reserve(groups.size());
                    for (const auto& grp : groups) {
                        if (grp.size() == 2) split_pipe_->note_m2_launch();
                        auto job = make_job(avail, wins, grp, spec_cap, per_slot_cap, total_act, confident);
                        job->share = pipeline_share_slots((int) grp.size(), total_act, full);
                        jobs.push_back(std::move(job));
                    }
                    return step_nstage_ring(*this, *split_pipe_, std::move(jobs));
                }
            }
            if (!drain_split_pipeline()) return false;
        } else {
            const int cap = !avail.empty() ? slot_session(avail[0]).batch_rows() : 0;
            if (!avail.empty() && !any_reading && all_pipe_ok(avail)) {
                if (cap <= 0) {
                    // Non-batching split model: pick the next slot round-robin after the in-flight one.
                    const int prev_slot = split_pipe_->cur->slots[0];
                    int next_b = avail[0];
                    for (int b : avail)
                        if (b > prev_slot) {
                            next_b = b;
                            break;
                        }
                    std::vector<int> one_slot{next_b};
                    std::vector<SlotWin> one_win(1);
                    slot_window_begin(next_b, one_win[0], 1 << 20);
                    auto next_job = make_job(one_slot, one_win, {0}, 1 << 20, 1 << 20, 1, false);
                    return step_2stage_pipe(*this, *split_pipe_, std::move(next_job));
                }
                const int total_act = (int) avail.size() + (int) split_pipe_->cur->slots.size();
                std::vector<SlotWin> wins;
                std::vector<int> rows;
                int spec_cap = 0, per_slot_cap = 0;
                bool confident = false;
                const bool full = slot_session(avail[0]).full_draft_windows();
                const int micro_cap = pipeline_job_cap(cap, (int) avail.size(), total_act, full);
                const int share = pipeline_share_slots((int) avail.size(), total_act, full);
                plan_windows(avail, total_act, micro_cap, wins, rows, spec_cap, per_slot_cap, confident, share);
                const std::vector<std::vector<size_t>> groups = batch_groups(rows, cap);
                if (groups.size() == 1) {
                    trim_group_rows(avail, wins, rows, groups, /*include_solo=*/true);
                    auto next_job = make_job(avail, wins, groups[0], spec_cap, per_slot_cap, total_act, confident);
                    next_job->share = share;
                    return step_2stage_pipe(*this, *split_pipe_, std::move(next_job));
                }
            }
            // Fallback / drain: finish the in-flight microbatch cleanly, then handle remaining slots normally below.
            if (!drain_split_pipeline()) return false;
        }
    }

    std::vector<int> act;
    bool any_reading = false;
    for (int b = 0; b < (int) bs.size(); ++b) {
        // a stopped request ends before another window feeds a token: the solo loop ends at the window boundary the same
        // way, so what the slot keeps is the tokens its client saw (the client continues the conversation from there)
        if (bs[(size_t) b].active && bs[(size_t) b].stop) {
            end_slot(b, "cancel");
            std::fflush(stdout);
            continue;
        }
        if (bs[(size_t) b].active) {
            if (slot_ready(b)) {
                act.push_back(b);
                if (!bs[(size_t) b].pend.empty()) any_reading = true;
            } else {
                bs[(size_t) b].gap_armed = false;   // a KV wait is not a judged gap: its next window starts fresh
            }
        }
    }
    if (act.empty()) return true;
    lone_round = act.size() == 1;
    const auto all_act_pipe_ok = [&] {
        return std::all_of(act.begin(), act.end(), [&](int b) { return slot_session(b).split_pipeline_capable(); });
    };
    const auto ms_since = [](const Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    const int batch_cap = slot_session(act[0]).batch_rows();
    const int pstages = std::min(SplitPipe::kMaxStages, slot_session(act[0]).split_pipeline_stages());
    if (batch_cap <= 0) {
        if (act.size() >= 2 && !any_reading && all_act_pipe_ok()) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            split_pipe_->configure(pstages);
            if (pstages >= 3) {
                std::vector<std::unique_ptr<SplitPipeJob>> jobs;
                jobs.reserve(act.size());
                for (int b : act) {
                    std::vector<int> s{b};
                    std::vector<SlotWin> w(1);
                    slot_window_begin(b, w[0], 1 << 20);
                    jobs.push_back(make_job(s, w, {0}, 1 << 20, 1 << 20, 1, false));
                    split_pipe_->last_nonbatch_slot = b;
                }
                return step_nstage_ring(*this, *split_pipe_, std::move(jobs));
            }
            std::vector<int> sa{act[0]}, sb{act[1]};
            std::vector<SlotWin> wa(1), wb(1);
            slot_window_begin(act[0], wa[0], 1 << 20);
            slot_window_begin(act[1], wb[0], 1 << 20);
            auto job_a = make_job(sa, wa, {0}, 1 << 20, 1 << 20, 1, false);
            auto job_b = make_job(sb, wb, {0}, 1 << 20, 1 << 20, 1, false);
            stats_lookups_begin();
            run_pipe_stage(*job_a, 0, /*trace_scope=*/true);
            record_pipe_tick(*this, split_pipe_tick_metrics(job_a->last_stage_ms, job_a->last_stage_ms, job_a->last_stage_offload_ms),
                             job_has_decoding(*job_a));
            if (!job_a->res.ok()) return failed(job_a->res.message);
            split_pipe_->launch(std::move(job_a), gap_work_ms, gap_emit_ms);
            return step_2stage_pipe(*this, *split_pipe_, std::move(job_b));
        }
        // the model's work between rounds (an adaptive tier follows what the slots route), as before a batch round's windows
        if (const basalt::model::Result r = slot_session(act[0]).round_begin((int) act.size()); !r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        for (const int b : act) {
            SlotWin w;   // each slot's own record: a window's marks (its emit, its reading) are not the next slot's
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            stats_lookups_begin();
            basalt::core::WindowParts wp0{}, wp1{};
            w.have_parts = slot_session(b).window_parts(wp0);
            double win_ms = 0;
            w.tw0 = Clock::now();
            {
                const basalt::core::window_clock::Owner owner;   // this thread owns the window: its timers fill the parts
                {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = slot_session(b).decode_window(w.d); !r.ok()) return failed(r.message);
                }
                w.tw1 = Clock::now();
                if (w.have_parts) slot_session(b).window_parts(wp1);   // while the window is still owned: the parts are this thread's own
            }
            if (!w.reading) decode_busy_s += win_ms / 1000;
            gap_work_ms += win_ms;   // once per decode_window call
            w.win_ms = win_ms;
            if (w.have_parts) {
                w.parts = parts_diff(wp1, wp0);
                gap_offload_ms += std::min(win_ms, std::max(0.0, w.parts.cpu_offload_ms));   // the offload inside gap_work_ms
            }
            if (!slot_window_finish(b, w)) return false;
            stats_lookups_end();
        }
        return true;
    }
    const int n_act = (int) act.size();
    if (const basalt::model::Result r = slot_session(act[0]).round_begin(n_act); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    const Clock::time_point round0 = Clock::now();
    // `cap`: the drafts' rows (round_rows, past batch_cap when the round runs several full windows), or one row a slot when
    // the rounds measured more without drafts; the groups take up to batch_cap rows, so a slot reading its prompt's forced
    // rows is not held to a draft share
    const bool measured = slot_session(act[0]).measured_rounds() && !o.reproducible;   // --reproducible: the fixed rules
    const bool dcost_on = use_draft_cost(slot_session(act[0]), n_act);
    if (dcost_on) {
        const std::pair<int, int> ex = slot_session(act[0]).routed_experts();
        dcost.set_experts(ex.first, ex.second);
        dcost.set_can_skip_draft(slot_session(act[0]).can_skip_draft_batch());
        bool all_fresh = true;
        for (int b : act)
            if (bs[(size_t) b].windows > 0) { all_fresh = false; break; }
        if (all_fresh) dcost.note_fresh_batch();
    }
    // DraftCost prices each draft row against a single-window t(R) = a + b R + c U(R) model (pruning down to 1 row/slot
    // whenever drafts do not pay), so it supersedes both the coarse SpecPolicy on/off switch and GroupPolicy splitting.
    const bool bandits = measured && !dcost_on;
    const bool spec = !bandits || slot_session(act[0]).full_draft_windows() || spolicy.draft(n_act);
    const int cap = spec ? slot_session(act[0]).round_rows(n_act) : std::min(batch_cap, n_act);
    std::vector<SlotWin> wins;
    std::vector<int> rows;
    int spec_cap = 0, per_slot_cap = 0;
    bool confident = false;
    plan_windows(act, n_act, cap, wins, rows, spec_cap, per_slot_cap, confident, n_act);

    // Prime the N-stage split pipeline when >= 2 decoding slots split into balanced microbatches.
    if (n_act >= 2 && !any_reading && all_act_pipe_ok()) {
        if (pstages >= 3) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            split_pipe_->configure(pstages);
            split_pipe_->clear_pending_coalesce();
            int max_row = 1;
            for (int r : rows) max_row = std::max(max_row, r);
            const int max_slots_per_grp = std::max(1, batch_cap / max_row);
            const int want_groups = split_pipeline_ring_groups_count(
                n_act, pstages, split_pipe_->stage_cost(), max_slots_per_grp, /*allow_probe=*/true);
            const std::vector<std::vector<size_t>> pgroups = split_pipeline_groups(rows, batch_cap, want_groups);
            if (pgroups.size() >= 2) {
                trim_group_rows(act, wins, rows, pgroups, /*include_solo=*/true);
                const bool full = slot_session(act[0]).full_draft_windows();
                std::vector<std::unique_ptr<SplitPipeJob>> jobs;
                jobs.reserve(pgroups.size());
                for (const auto& grp : pgroups) {
                    if (grp.size() == 2) split_pipe_->note_m2_launch();
                    auto job = make_job(act, wins, grp, spec_cap, per_slot_cap, n_act, confident);
                    job->share = pipeline_share_slots((int) grp.size(), n_act, full);
                    jobs.push_back(std::move(job));
                }
                return step_nstage_ring(*this, *split_pipe_, std::move(jobs));
            }
        } else {
            const std::vector<std::vector<size_t>> pgroups = split_pipeline_groups(rows, batch_cap, 2);
            if (pstages == 2 && pgroups.size() == 2) {
                trim_group_rows(act, wins, rows, pgroups, /*include_solo=*/true);
                if (!split_pipe_) split_pipe_.reset(new SplitPipe());
                split_pipe_->configure(2);
                auto job_a = make_job(act, wins, pgroups[0], spec_cap, per_slot_cap, n_act, confident);
                auto job_b = make_job(act, wins, pgroups[1], spec_cap, per_slot_cap, n_act, confident);
                stats_lookups_begin();
                run_pipe_stage(*job_a, 0, /*trace_scope=*/true);
                record_pipe_tick(*this, split_pipe_tick_metrics(job_a->last_stage_ms, job_a->last_stage_ms, job_a->last_stage_offload_ms),
                                 job_has_decoding(*job_a));
                if (!job_a->res.ok()) return failed(job_a->res.message);
                split_pipe_->launch(std::move(job_a), gap_work_ms, gap_emit_ms);
                return step_2stage_pipe(*this, *split_pipe_, std::move(job_b));
            }
        }
    }

    std::vector<std::vector<size_t>> groups =
        bandits ? gpolicy.groups(rows, batch_cap, basalt::kernels::kWindowSegsMax) : batch_groups(rows, batch_cap);
    if (any_reading) {
        // Forced rows ignore draft shares. Above the model's preferred width the expert plan can change.
        const int prefix_cap = slot_session(act[0]).round_rows(1);
        if (prefix_cap < batch_cap)
            limit_turn_groups(groups, rows, prefix_cap, [&](size_t i) -> const BSlot& { return bs[(size_t) act[i]]; });
    }
    trim_group_rows(act, wins, rows, groups, /*include_solo=*/false);
    last_round_rows = 0;
    for (const int r : rows) last_round_rows += r;
    if (bandits && n_act > 1 && ++gp_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "round groups: %s; tokens a ms by slot class with drafts and without:%s",
                          gpolicy.describe().c_str(), spolicy.describe().c_str());
    if (dcost_on && ++dc_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "draft cost: %s", dcost.describe().c_str());
    int round_tokens = 0, round_fin = 0;
    const bool full_windows = slot_session(act[0]).full_draft_windows();
    double round_win_ms = 0.0, round_draft_ms = 0.0;
    int round_win_rows = 0;
    const auto group_busy_reading = [&](const std::vector<size_t>& group) {
        for (const size_t i : group)
            if (wins[i].reading) return true;
        return false;
    };
    for (const std::vector<size_t>& group : groups) {
        const Clock::time_point t0 = Clock::now();
        stats_lookups_begin();
        std::vector<basalt::model::ModelSession*> ss;
        for (const size_t i : group) ss.push_back(&slot_session(act[i]));
        basalt::core::WindowParts wp0{}, wp1{};
        const bool have_parts = ss[0]->window_parts(wp0);
        double win_ms = 0;
        int group_rows = 0;
        for (const size_t i : group) group_rows += rows[i];
        const Clock::time_point tw0 = Clock::now();
        Clock::time_point tw1;   // set inside the Owner block below: the per-slot loop after it reads it
        {
            const basalt::core::window_clock::Owner owner;   // this thread owns the group's window: its timers fill the parts
            {
                if (group.size() == 1) {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_window(wins[group[0]].d); !r.ok()) return failed(r.message);
                } else {
                    std::vector<basalt::model::DecodeRequest> rq;
                    for (const size_t i : group) rq.push_back(wins[i].d);
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_batch(ss.data(), rq.data(), (int) group.size()); !r.ok()) return failed(r.message);
                }
            }
            tw1 = Clock::now();
            if (have_parts) ss[0]->window_parts(wp1);   // while the window is still owned: the parts are this thread's own
        }
        bool group_busy = false;
        for (const size_t i : group) group_busy = group_busy || !wins[i].reading;
        if (group_busy) decode_busy_s += win_ms / 1000;
        gap_work_ms += win_ms;   // once per call: a group counts once, not once per slot
        basalt::core::WindowParts gp{};   // the group's parts: one difference for all of its slots
        if (have_parts) gp = parts_diff(wp1, wp0);
        for (const size_t i : group) {
            wins[i].win_ms = win_ms;
            wins[i].have_parts = have_parts;
            if (have_parts) wins[i].parts = gp;
        }
        // the group's offload, clamped to its window as pick_cause clamps it: it sits inside gap_work_ms too
        if (have_parts) gap_offload_ms += std::min(win_ms, std::max(0.0, gp.cpu_offload_ms));
        round_win_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        round_win_rows += group_rows;
        if (dcost_on && !group.empty() && !group_busy_reading(group) && !ss[0]->window_cold()) {
            const double obs_ms = win_ms - ss[0]->window_capture_ms();
            if (obs_ms > 0.0) dcost.observe((int) group.size(), group_rows, obs_ms);
        }
        // every slot's tokens and the rows each keeps, then the group's drafts as one pass, then each slot's tokens out
        // and drafts read
        std::vector<int> kept;
        std::vector<uint8_t> had_drafts(act.size(), 0);
        std::vector<basalt::model::ModelSession*> ds;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            had_drafts[i] = bs[(size_t) act[i]].n_dr > 0 ? 1 : 0;
            wins[i].round0 = t0;
            wins[i].tw0 = tw0;
            wins[i].tw1 = tw1;
            wins[i].solo = group.size() == 1;
            if (!slot_window_accept(act[i], wins[i])) return false;
            kept.push_back(wins[i].kept);
            if (!wins[i].reading) round_tokens += wins[i].kept;
            if (wins[i].fin != nullptr) ++round_fin;
        }
        // full draft windows: a slot that drafts asks for the drafts the next round's window can take, its share at the
        // slots that did not finish (a ceiling: admissions and the round's split can leave it less)
        const int n_next = std::max(1, n_act - round_fin);
        const int next_most = std::min(full_window_rows(slot_session(act[0]).round_rows(n_next), n_next),
                                       slot_session(act[0]).max_window()) - 1;
        for (const size_t i : group) {
            // bound drafted tokens to what a slot's share of the batch window can verify next round; a confident round's
            // slots draft the most the rule may take, or, when every slot's least drafts pass the cap, the even share
            // batch_confident_shares leaves each
            if (confident && wins[i].want > 0)
                wins[i].want = n_act * (kSpecMin + 1) > cap ? std::max(0, (cap + n_act - 1) / n_act - 1) : kSpecMax;
            else wins[i].want = std::min(wins[i].want, std::min(per_slot_cap - 1, std::max(0, (spec_cap + n_act - 1) / n_act - 1)));
            // (with no draft row next round the slot keeps this round's ask: its chain still advances its draft K/V)
            if (wins[i].want > 0 && full_windows && !dcost_on && next_most > 0) wins[i].want = next_most;
            if (wins[i].want > 0) {
                // Under DraftCost, trim drafter steps dynamically on calibrated steady rounds while keeping full
                // supply during calibration, concurrency shifts, and probe/refresh rounds. Returning 0 skips
                // drafting this slot completely so zero-draft rounds pay no drafter latency.
                int want_i = wins[i].want;
                if (dcost_on) {
                    const int max_drafts = slot_session(act[i]).max_window() - 1;
                    const int slot_taken = (had_drafts[i] && !wins[i].from_sfx) ? std::max(0, rows[i] - 1) : -1;
                    want_i = dcost.next_draft_cap(n_next, slot_taken, max_drafts);
                    if (!slot_session(act[i]).can_skip_draft_batch() && max_drafts > 0) want_i = std::max(1, want_i);
                    wins[i].want = want_i;
                }
                if (want_i > 0) {
                    const BSlot& sl = bs[(size_t) act[i]];
                    ds.push_back(&slot_session(act[i]));
                    anchors.push_back(sl.x);
                    dpos.push_back(sl.p);
                    dn.push_back(want_i);
                }
            }
        }
        const Clock::time_point kept0 = Clock::now();
        if (const basalt::model::Result r = ss[0]->decode_kept(ss.data(), kept.data(), (int) ss.size()); !r.ok()) return failed(r.message);
        gap_work_ms += ms_since(kept0);
        // the drafts and their reads are many short launches: a prompt chunk reading beside holds its next layers meanwhile
        basalt::model::beside_yield().store(true, std::memory_order_release);
        struct Resume {
            ~Resume() { basalt::model::beside_yield().store(false, std::memory_order_release); }
        } resume;
        // the tokens go out while the drafter runs (a model whose drafts are read lazily leaves it running to here)
        for (const size_t i : group) slot_window_emit(act[i], wins[i]);
        if (!ds.empty()) {
            const Clock::time_point draft0 = Clock::now();
            const basalt::model::Result r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
            const double draft_ms = ms_since(draft0);
            gap_work_ms += draft_ms;
            round_draft_ms += draft_ms;
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        stats_lookups_end();
        for (const size_t i : group)
            if (!slot_window_end(act[i], wins[i])) return false;
        basalt::model::beside_yield().store(false, std::memory_order_release);
    }
    // (a round that reads prompt rows is not the steady state the group means follow: they stay out of them)
    if (bandits && n_act > 1 && !any_reading) gpolicy.observe_round(round_win_rows, round_win_ms);
    const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
    if (bandits) spolicy.observe(round_tokens, round_ms);
    if (dcost_on && !any_reading && round_draft_ms > 0.0) dcost.observe_draft(n_act, round_draft_ms);
    return true;
}

}  // namespace basalt::program::serve
