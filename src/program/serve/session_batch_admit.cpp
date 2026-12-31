// src/program/serve/session_batch_admit.cpp - coalesced multi-prompt batch admission (BGENM).
//
// Admits M text-only batch requests in one pass: validates, backs KV (individually BWAITing any slot the KV pool
// cannot back without aborting siblings), restores per-slot prefix cache, runs coalesced `ModelSession::prefill_batch()`
// over ready segments so off-card expert weights are swept once across all M prompts, takes per-slot checkpoints,
// activates each slot with `batch_first = true` (`BADM <slot> 2`), and emits ordered per-member protocol blocks.
#include "batch_admit_plan.hpp"
#include "prompt_parts.hpp"
#include "session_runtime.hpp"

#include <cstdio>
#include <cstring>

namespace basalt::program::serve {
namespace {

struct ParsedBgen {
    bool ok = false;
    int slot = -1;
    long long max_new = 0;
    bool more = false;
    std::string rest;
    std::string err;
};

ParsedBgen parse_bgen_subline(const std::string& raw, int n_slots) {
    ParsedBgen out;
    if (raw.rfind("BGENI ", 0) == 0) {
        out.err = "BGENM: image requests are not supported in multi-prompt batches";
        return out;
    }
    if (raw.rfind("BGEN ", 0) != 0) {
        out.err = "BGENM: expected BGEN <slot> <max_new> ...";
        return out;
    }
    char* e1 = nullptr;
    const long b = std::strtol(raw.c_str() + 5, &e1, 10);
    char* e2 = nullptr;
    const long long mn = std::strtoll(e1, &e2, 10);
    if (b < 0 || b >= n_slots || mn < 1 || e1 == raw.c_str() + 5 || e2 == e1) {
        out.err = "BGEN: no such free slot or bad max_new";
        return out;
    }
    std::string rest(e2);
    for (size_t mp = 0; (mp = rest.find(" more=1", mp)) != std::string::npos;) {
        if (mp + 7 == rest.size() || rest[mp + 7] == ' ') {
            out.more = true;
            rest.erase(mp, 7);
            break;
        }
        mp += 7;
    }
    out.ok = true;
    out.slot = (int) b;
    out.max_new = mn;
    out.rest = std::move(rest);
    return out;
}

}  // namespace

Flow SessionRuntime::run_batch_admit(const std::vector<std::string>& lines) {
    if (lines.empty()) return Flow::next;
    int last_prompt_slot = -1;
    struct BatchGuard {
        SessionRuntime& rt;
        int& prompt_slot;
        ~BatchGuard() {
            rt.ckd_finish();
            if (prompt_slot >= 0) {
                rt.slot_session(prompt_slot).end_prompt();
                prompt_slot = -1;
            }
            rt.batch_admit_slots_.clear();
            rt.admit_slot = -1;
            rt.solo_slot = -1;
            rt.solo_out = nullptr;
            rt.solo_busy = false;
            rt.park_keep = -1;
            rt.set_active(0);
        }
    } guard{*this, last_prompt_slot};

    struct Member {
        enum class State { Ready, Wait, Error };
        int slot = -1;
        long long max_new = 0;
        State state = State::Ready;
        std::string err_msg;
        std::unique_ptr<SessionRequest> req;
        std::vector<ConvCheckpoint> checks;
        bool cvec_cached = true;
        std::string live_scope;
        uint64_t live_ts = 0;
        bool restored = false;
        bool cancelled = false;
        int sf_leader = -1;
        int64_t sf_join_at = 0;
        std::vector<int64_t> sf_stops;
    };

    const int M = (int) lines.size();
    std::vector<Member> members((size_t) M);
    batch_admit_slots_.assign(bs.size(), 0);
    std::vector<ParsedBgen> parsed((size_t) M);
    for (int i = 0; i < M; ++i) {
        parsed[(size_t) i] = parse_bgen_subline(lines[(size_t) i], (int) bs.size());
        Member& m = members[(size_t) i];
        if (!parsed[(size_t) i].ok) {
            m.state = Member::State::Error;
            m.err_msg = parsed[(size_t) i].err;
            continue;
        }
        const int b = parsed[(size_t) i].slot;
        m.slot = b;
        m.max_new = parsed[(size_t) i].max_new;
        if (parsed[(size_t) i].more) admit_hold = true;
        if (bs[(size_t) b].active || batch_admit_slots_[(size_t) b]) {
            m.state = Member::State::Error;
            m.err_msg = "BGEN: slot " + std::to_string(b) + " is busy or duplicated in BGENM";
            continue;
        }
        batch_admit_slots_[(size_t) b] = 1;
    }

    // Clear stale inter-request stop flags once at batch start; preserve any STOP arriving during Phase 1 restores.
    stop_req.store(false);
    ram_stop.store(false);
    bool stop_seen = false;
    bool ram_seen = false;
    int prior_admitted = 0;

    // Phase 1: parse, validate, back KV (individually BWAITing on pool refusal), and restore cached prefixes.
    for (int i = 0; i < M; ++i) {
        Member& m = members[(size_t) i];
        if (m.state != Member::State::Ready) continue;
        m.req = std::make_unique<SessionRequest>(*this);
        SessionRequest& q = *m.req;
        q.batch_admit = true;
        q.batch_prior_admitted = prior_admitted;
        admit_slot = m.slot;
        admit_max_new = m.max_new;
        solo_slot = -1;
        line = "GEN 1" + parsed[(size_t) i].rest;

        const bool had_stop = stop_seen || stop_req.load();
        const bool had_ram = ram_seen || ram_stop.load();
        Flow f = q.parse();
        if (had_stop) stop_req.store(true);
        if (had_ram) ram_stop.store(true);
        stop_seen = stop_seen || stop_req.load();
        ram_seen = ram_seen || ram_stop.load();

        if (f == Flow::error) return Flow::error;
        if (f != Flow::proceed) {
            m.state = Member::State::Error;
            m.err_msg = q.batch_err.empty() ? "bad request" : q.batch_err;
            batch_admit_slots_[(size_t) m.slot] = 0;
            continue;
        }
        if (q.geni || q.req_ppl >= 0 || q.req_score >= 0) {
            m.state = Member::State::Error;
            m.err_msg = "BGENM: only text generation requests are supported";
            batch_admit_slots_[(size_t) m.slot] = 0;
            continue;
        }

        f = q.prepare_prompt();
        if (f == Flow::error) return Flow::error;
        if (f != Flow::proceed) {
            if (q.batch_wait) {
                m.state = Member::State::Wait;
            } else {
                m.state = Member::State::Error;
                m.err_msg = q.batch_err.empty() ? "prompt rejected" : q.batch_err;
            }
            batch_admit_slots_[(size_t) m.slot] = 0;
            continue;
        }
        m.max_new = admit_max_new;   // clip=1 or respell may adjust max_new

        const auto cleanup_failed_member = [&](int slot) {
            slot_session(slot).kv_trim(0);
            slot_session(slot).kv_room_take();
            if (slot == 0 && slot0_solo()) {
                live.clear();
                live_imgs.clear();
                live_scope.clear();
                live_ts = 0;
                live_ok = false;
                checks.clear();
                solo_busy = false;
            }
        };

        f = q.restore();
        if (f == Flow::error) {
            (void) q.leave_in_slot();
            return Flow::error;
        }
        if (f != Flow::proceed) {
            (void) q.leave_in_slot();
            cleanup_failed_member(m.slot);
            if (slot0_solo() && m.slot != 0 && slot_in_batch_admit(0)) solo_busy = true;
            m.state = Member::State::Error;
            m.err_msg = q.batch_err.empty() ? "restore failed" : q.batch_err;
            batch_admit_slots_[(size_t) m.slot] = 0;
            continue;
        }
        ++prior_admitted;
        m.restored = true;
        m.max_new = admit_max_new;

        // Configure per-request sampling (mirroring Request::read_prompt).
        q.req_sp.greedy = q.req_temperature <= 0.0f;
        q.req_sp.temperature = q.req_temperature;
        q.req_sp.think_temperature = q.req_think_close >= 0 ? q.req_think_temperature : -1.0f;
        q.req_sp.think_close_id = q.req_think_close;
        q.req_sp.think_close_seq_n = q.req_think_close_seq_n;
        for (int k = 0; k < 4; ++k) q.req_sp.think_close_seq[k] = q.req_think_close_seq[k];
        q.req_sp.top_p = q.req_top_p;
        q.req_sp.top_k = q.req_top_k;
        q.req_sp.seed = q.req_seed_given ? q.req_seed
                                         : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
        q.req_sp.draw_drafts = !q.req_seed_given;
        q.req_sp.min_p = q.req_min_p;
        q.req_sp.penalty_last_n = q.req_penalty_last_n;
        q.req_sp.penalty_repeat = q.req_penalty_repeat;
        q.req_sp.penalty_freq = q.req_penalty_freq;
        q.req_sp.penalty_present = q.req_penalty_present;
        q.req_sp.tfs_z = q.req_tfs;
        q.req_sp.typical_p = q.req_typical;
        q.req_sp.top_a = q.req_top_a;
        q.req_sp.xtc_prob = q.req_xtc_prob;
        q.req_sp.xtc_thresh = q.req_xtc_thresh;
        q.req_sp.dyna_low = q.req_dyna_low;
        q.req_sp.dyna_high = q.req_dyna_high;
        q.req_sp.dyna_exp = q.req_dyna_exp;
        q.req_sp.smooth_factor = q.req_smooth_factor;
        q.req_sp.smooth_curve = q.req_smooth_curve;
        q.req_sp.counter = 0;

        if (q.set_sampling() != Flow::proceed) {
            (void) q.leave_in_slot();
            cleanup_failed_member(m.slot);
            if (slot0_solo() && m.slot != 0 && slot_in_batch_admit(0)) solo_busy = true;
            m.state = Member::State::Error;
            m.err_msg = q.batch_err.empty() ? "sampling setup failed" : q.batch_err;
            batch_admit_slots_[(size_t) m.slot] = 0;
            --prior_admitted;
            continue;
        }

        const bool cache_on = o.prompt_cache > 0 && !q.req_no_store;
        const int64_t turn_end = q.req_reply > 0 && q.req_reply < q.n ? q.req_reply : q.n;
        q.turn_at = cache_on ? turn_boundary(q.ids, turn_end, q.resume, o.turn_token, o.reply_role_token,
                                             q.turn_checkpoint_at_last_token())
                             : -1;
        if (q.turn_at > 0 && o.tail_role_token >= 0) {
            for (int64_t t = q.turn_at - 1; t > q.resume; --t) {
                if (q.ids[(size_t) t] == o.turn_token) {
                    if (q.ids[(size_t) t + 1] == o.tail_role_token) q.turn_at = t;
                    break;
                }
            }
        }
        q.root_at = cache_on && (q.read_from == 0 || q.resumed_from0)
                        ? root_boundary(q.ids, q.turn_at, o.turn_token, o.reply_role_token, o.prompt_cache_root,
                                        o.system_role_token)
                        : -1;
        q.media_at = -1;
        q.media_prefix_at = -1;
        q.at = q.read_from;
        q.fold_p0 = q.n - 1;
        q.defer_read = -1;
        q.counts0_ = slot_session(m.slot).expert_counts();

        m.checks = std::move(checks);
        m.cvec_cached = cvec_cached;
        m.live_scope = live_scope;
        m.live_ts = live_ts;

        if (!q.leave_in_slot()) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            return Flow::error;
        }
        if (slot0_solo() && slot_in_batch_admit(0)) solo_busy = true;
    }

    // Helper: take a checkpoint on member `m`'s own slot without disturbing other slots or solo_book.
    // Finishes the deferred DMA before moving `checks` back to the local vector so no async copy targets stack storage.
    const auto take_member_checkpoint = [&](Member& m, int64_t to) -> bool {
        SessionRequest& q = *m.req;
        if (q.req_no_store) return true;
        const bool sf_stop = std::find(m.sf_stops.begin(), m.sf_stops.end(), to) != m.sf_stops.end();
        if (!q.part_checkpoint(to) && !sf_stop) return true;
        const int prev_active = active_;
        set_active(m.slot);
        std::vector<ConvCheckpoint> saved_checks = std::move(checks);
        std::string saved_scope = std::move(live_scope);
        std::vector<ImgKey> saved_imgs = std::move(req_imgs);
        checks = std::move(m.checks);
        live_scope = m.live_scope;
        req_imgs.clear();
        const bool ok = checkpoint_at(to, to == q.root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, q.ids);
        ckd_finish();
        if (ok && to == q.turn_at && to != q.root_at && q.turn_anchor) mark_turn_anchor(checks, to);
        m.checks = std::move(checks);
        checks = std::move(saved_checks);
        live_scope = std::move(saved_scope);
        req_imgs = std::move(saved_imgs);
        set_active(prev_active);
        return ok;
    };

    // Plan single-flight in-flight prefix joins across ready BGENM members (strictly isolated by scope/no_store/cvec).
    {
        std::vector<SingleFlightInput> sf_in((size_t) M);
        for (int i = 0; i < M; ++i) {
            const Member& m = members[(size_t) i];
            SingleFlightInput& s = sf_in[(size_t) i];
            s.member = i;
            s.slot = m.slot;
            s.eligible = (m.state == Member::State::Ready && m.req != nullptr && !m.cancelled);
            if (s.eligible) {
                const SessionRequest& q = *m.req;
                s.tokens = q.ids32.data();
                s.n_tokens = q.n;
                s.at = q.at;
                s.root_at = q.root_at;
                s.turn_at = q.turn_at;
                s.scope = q.req_scope;
                s.no_store = q.req_no_store;
                s.cvec = m.cvec_cached;
            }
        }
        const bool sf_cache_on = o.prompt_cache > 0 && sessions_[0]->running_bytes() > 0;
        const SingleFlightPlan sf = plan_single_flight(sf_in, sf_cache_on, slots_copy_checkpoints());
        for (int i = 0; i < M; ++i) {
            members[(size_t) i].sf_leader = sf.joins[(size_t) i].leader;
            members[(size_t) i].sf_join_at = sf.joins[(size_t) i].join_at;
            members[(size_t) i].sf_stops = sf.leader_stops[(size_t) i];
        }
    }

    // Helper: handle a single member whose prefill_chunk returned Status::Refused (after idle eviction exhausted).
    const auto refuse_member_room = [&](Member& m, int64_t at_pos, const std::string& msg) {
        ckd_finish();
        slot_session(m.slot).end_prompt();
        slot_session(m.slot).kv_trim(0);
        slot_session(m.slot).kv_room_take();
        if (m.slot == 0 && slot0_solo()) {
            live.clear();
            live_imgs.clear();
            live_scope.clear();
            live_ts = 0;
            live_ok = false;
            checks.clear();
        }
        m.checks.clear();
        int other_ready = 0;
        for (const Member& o_m : members)
            if (&o_m != &m && o_m.state == Member::State::Ready) ++other_ready;
        if (decide_admit_refusal(batch_running(), other_ready) == AdmitRefusalKind::Wait) {
            basalt::log::info("basalt serve", "a batched request of %lld tokens waits for room at %lld (%s)",
                              (long long) m.req->n, (long long) at_pos, msg.c_str());
            m.state = Member::State::Wait;
        } else {
            basalt::log::warn("basalt serve", "%s", msg.c_str());
            std::string full = basalt::protocol::context_kv_room_line((long long) m.req->n, msg);
            while (!full.empty() && (full.back() == '\n' || full.back() == '\r')) full.pop_back();
            if (full.rfind("ERR ", 0) == 0) full.erase(0, 4);
            m.state = Member::State::Error;
            m.err_msg = std::move(full);
        }
        batch_admit_slots_[(size_t) m.slot] = 0;
    };

    // Phase 2: coalesced multi-prompt prefill waves with 2-feature cost pacing, even tail splitting, and single-flight join.
    const int pb_cap_max = effective_prefill_batch_rows();
    const Clock::time_point batch_t0 = Clock::now();
    double live_ms = -1e9;
    int64_t total_work = 0;
    for (const Member& m : members)
        if (m.state == Member::State::Ready && m.req->at < m.req->n - 1) total_work += m.req->n - 1 - m.req->at;
    int64_t done_work = 0;
    ServePrefillCost cost_model;

    const auto decode_gap_budget_ms = [&]() -> double { return prefill_pacer_.target_ms(active_decoders()); };

    // Joins any follower whose leader has reached `sf_join_at` and saved a verified same-scope checkpoint; fails open
    // cleanly if a leader is cancelled, refused, or fails to copy.
    const auto try_join_single_flight = [&]() -> bool {
        bool joined_any = false;
        bool progress = true;
        while (progress) {
            progress = false;
            for (int i = 0; i < M; ++i) {
                Member& m = members[(size_t) i];
                if (m.state != Member::State::Ready || m.cancelled || m.sf_leader < 0) continue;
                const Member& ldr = members[(size_t) m.sf_leader];
                const int64_t join_at = m.sf_join_at;
                if (ldr.state != Member::State::Ready || ldr.cancelled) {
                    m.sf_leader = -1;
                    m.sf_join_at = 0;
                    joined_any = true;
                    progress = true;
                    continue;
                }
                if (ldr.req->at < join_at) continue;
                const ConvCheckpoint* ck = nullptr;
                int64_t copy_pos = 0;
                const SessionRequest& fq = *m.req;
                const SessionRequest& lq = *ldr.req;
                if (!fq.req_no_store && !lq.req_no_store && fq.req_scope == lq.req_scope &&
                    m.cvec_cached == ldr.cvec_cached) {
                    for (const ConvCheckpoint& c : ldr.checks) {
                        const int64_t clen = (int64_t) c.ids.size();
                        if (clen > fq.at && clen <= join_at && clen > copy_pos && c.scope == fq.req_scope &&
                            basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), fq.ids32.data()) &&
                            slot_copy_possible(ldr.slot, clen)) {
                            ck = &c;
                            copy_pos = clen;
                        }
                    }
                }
                if (!ck) {
                    m.sf_leader = -1;
                    m.sf_join_at = 0;
                    joined_any = true;
                    progress = true;
                    continue;
                }
                const int prev_active = active_;
                set_active(m.slot);
                std::string cerr;
                const bool copied = copy_from_slot(ldr.slot, ck, cerr) &&
                                    slot_session(m.slot).set_history(fq.ids32.data(), copy_pos).ok();
                set_active(prev_active);
                if (copied) {
                    for (const ConvCheckpoint& c : ldr.checks) {
                        if (c.ids.empty() || (int64_t) c.ids.size() > copy_pos || c.scope != fq.req_scope) continue;
                        if (!basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), fq.ids32.data())) continue;
                        const bool dup = std::any_of(m.checks.begin(), m.checks.end(), [&](const ConvCheckpoint& e) {
                            return e.ids.size() == c.ids.size();
                        });
                        if (!dup) m.checks.push_back(c);
                    }
                    std::stable_sort(m.checks.begin(), m.checks.end(),
                                     [](const ConvCheckpoint& a, const ConvCheckpoint& b) { return a.ids.size() < b.ids.size(); });
                    const int64_t saved = copy_pos - m.req->at;
                    m.req->at = copy_pos;
                    m.req->resume = copy_pos;
                    m.req->read_from = copy_pos;
                    m.req->turn_anchor = true;
                    char rbuf[128];
                    std::snprintf(rbuf, sizeof rbuf, "RESUME %lld %lld %lld\n", (long long) m.req->resume,
                                  (long long) m.req->n, m.max_new);
                    m.req->batch_resume_line = rbuf;
                    done_work += saved;
                    basalt::log::info("basalt batch", "single-flight prefix join: slot %d copied %lld tokens from slot %d",
                                      m.slot, (long long) copy_pos, ldr.slot);
                } else {
                    basalt::log::warn("basalt batch",
                                      "single-flight prefix join failed on slot %d (%s); prefilling independently",
                                      m.slot, cerr.empty() ? "history sync failed" : cerr.c_str());
                    if (m.req->at > 0) {
                        total_work += m.req->at;
                        m.req->at = 0;
                        m.req->resume = 0;
                        m.req->read_from = 0;
                        m.checks.clear();
                        char rbuf[128];
                        std::snprintf(rbuf, sizeof rbuf, "RESUME 0 %lld %lld\n", (long long) m.req->n, m.max_new);
                        m.req->batch_resume_line = rbuf;
                    }
                }
                m.sf_leader = -1;
                m.sf_join_at = 0;
                joined_any = true;
                progress = true;
            }
        }
        return joined_any;
    };

    // Close the previous leader's prompt workspace before switching to a different slot so workspaces never stack in VRAM.
    const auto switch_prompt_leader = [&](int slot) {
        if (last_prompt_slot >= 0 && last_prompt_slot != slot) {
            slot_session(last_prompt_slot).end_prompt();
            last_prompt_slot = -1;
        }
    };

    const auto interleave_decode_windows = [&](Clock::time_point chunk_start) -> Flow {
        if (!batch_running()) return Flow::proceed;
        if (!prompt_decode_windows(chunk_start, [&] { return read_window_ready(); },
                                   [&] { return next_batch_window(); }, active_decoders()))
            return Flow::error;
        if (!drain_split_pipeline()) return Flow::error;
        return halted() ? Flow::quit : Flow::proceed;
    };

    // Sequential fallback for one member up to `stop_at`, preserving idle-eviction retry and isolated refusal.
    const auto run_single_member = [&](Member& m, int64_t stop_at, bool more_on_same,
                                       Clock::time_point& last_chunk_t0) -> Flow {
        SessionRequest& q = *m.req;
        basalt::model::ModelSession& ses = slot_session(m.slot);
        switch_prompt_leader(m.slot);
        last_prompt_slot = m.slot;
        while (q.at < stop_at) {
            const int64_t rem = stop_at - q.at;
            const int fallback_cap =
                pb_cap_max > 0 ? prefill_pacer_.slice_cap(pb_cap_max, active_decoders()) : (int) rem;
            const int step = pb_cap_max > 0
                                 ? cost_model.slice_for(q.at, rem, pb_cap_max,
                                                        prefill_pacer_.min_cap(pb_cap_max),
                                                        decode_gap_budget_ms(), fallback_cap)
                                 : (int) rem;
            basalt::model::PrefillRequest pr;
            pr.tokens = q.ids32.data() + q.at;
            pr.n_tokens = step;
            pr.pos = q.at;
            pr.total_tokens = (int) (q.n - 1 - q.at);
            pr.rows_after = -1;
            pr.more = (q.at + step < stop_at) || more_on_same;
            pr.between = batch_running();
            pr.others = batch_running();
            pr.grow_workspace = prefill_pacer_.custom_pacing();
            pr.stop = [this] { return halted(); };
            pr.live = [&, base = done_work](int k) {
                basalt::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - batch_t0).count();
                if (ms - live_ms < 500.0 && ms >= live_ms) return;
                live_ms = ms;
                const int64_t cur = base + k;
                basalt::protocol::emit("PL %lld %lld %.0f %.1f\n", (long long) cur, (long long) std::max<int64_t>(1, total_work),
                                       ms, ms > 0.0 ? 1000.0 * (double) cur / ms : 0.0);
            };
            last_chunk_t0 = Clock::now();
            basalt::model::Result r;
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                r = ses.prefill_chunk(pr);
            }
            if (r.status == basalt::model::Status::Refused) {
                ses.end_prompt();
                if (halted()) {
                    m.cancelled = true;
                    return Flow::quit;
                }
                const auto idle = pool_idle(m.slot, !slot_in_batch_admit(0));
                if (!idle.empty()) {
                    bool beside_failed = false;
                    pool_park(idle.front().second, false, &beside_failed);
                    if (beside_failed) return Flow::error;
                    continue;
                }
                refuse_member_room(m, q.at, r.message);
                return Flow::proceed;
            }
            if (!r.ok()) {
                basalt::log::error("basalt serve", "%s", r.message.c_str());
                std::printf("ERR %s\n", r.message.c_str());
                std::fflush(stdout);
                return Flow::error;
            }
            if (halted()) {
                m.cancelled = true;
                return Flow::quit;
            }
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - last_chunk_t0).count();
            prefill_pacer_.observe(step, elapsed_ms);
            cost_model.observe(step, prefill_attention_pairs(q.at, step), elapsed_ms);
            q.at += step;
            done_work += step;
            basalt::core::progress_beat();
            if (q.at < stop_at) {
                const Flow df = interleave_decode_windows(last_chunk_t0);
                if (df == Flow::error) return Flow::error;
                if (df == Flow::quit) {
                    m.cancelled = true;
                    return Flow::quit;
                }
            }
        }
        if (!take_member_checkpoint(m, stop_at)) {
            std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
            std::fflush(stdout);
            return Flow::error;
        }
        return Flow::proceed;
    };

    while (!halted()) {
        (void) try_join_single_flight();
        std::vector<BatchAdmitItem> items;
        std::vector<int64_t> member_stop((size_t) M, -1);
        for (int i = 0; i < M; ++i) {
            Member& m = members[(size_t) i];
            if (m.state != Member::State::Ready || m.cancelled || m.sf_leader >= 0) continue;
            SessionRequest& q = *m.req;
            if (q.at >= q.n - 1) continue;
            // Defer a tiny post-turn header into BSlot::pend so it runs in the next batch decode window instead of a second sweep.
            if (q.turn_at > 0 && q.at == q.turn_at && q.n - 1 - q.at <= Request::kWindowReadMax && q.ppl == nullptr &&
                slot_session(m.slot).prompt_fold_window() > 1) {
                q.defer_read = q.at;
                q.fold_p0 = q.at;
                q.at = q.n - 1;
                continue;
            }
            int64_t stop_at = q.n - 1;
            for (const int64_t bnd : {q.root_at, q.turn_at, q.n - 1})
                if (bnd > q.at && bnd < stop_at) stop_at = bnd;
            for (const int64_t bnd : m.sf_stops)
                if (bnd > q.at && bnd < stop_at) stop_at = bnd;
            member_stop[(size_t) i] = stop_at;
            items.push_back({i, m.slot, stop_at - q.at, q.at});
        }
        if (items.empty()) {
            bool released = false;
            for (Member& m : members) {
                if (m.state == Member::State::Ready && !m.cancelled && m.sf_leader >= 0) {
                    m.sf_leader = -1;
                    m.sf_join_at = 0;
                    released = true;
                }
            }
            if (released) continue;
            break;
        }

        const int wave_cap = pb_cap_max > 0 ? prefill_pacer_.slice_cap(pb_cap_max, active_decoders()) : 0;
        const int min_wave = active_decoders() > 0 && prefill_pacer_.min_slice > 0
                                 ? std::min(wave_cap, prefill_pacer_.min_slice)
                                 : 0;
        const auto waves = plan_prefill_waves(items, wave_cap, &cost_model, decode_gap_budget_ms(), min_wave);
        for (size_t wi = 0; wi < waves.size() && !halted(); ++wi) {
            const std::vector<int>& wave = waves[wi];
            int64_t wave_tokens = 0;
            for (const int idx : wave) wave_tokens += member_stop[(size_t) idx] - members[(size_t) idx].req->at;
            const int leader_slot = members[(size_t) wave[0]].slot;
            if (!pool_yield_read(leader_slot, wave_tokens)) return Flow::error;
            const bool next_same_leader =
                (wi + 1 < waves.size())
                    ? (members[(size_t) waves[wi + 1][0]].slot == leader_slot)
                    : (member_stop[(size_t) wave[0]] < members[(size_t) wave[0]].req->n - 1 && wave[0] == items[0].member);
            Clock::time_point last_chunk_t0 = Clock::now();

            if (!should_coalesce_wave(wave.size(), wave_tokens, wave_cap)) {
                Member& m = members[(size_t) wave[0]];
                const Flow sf = run_single_member(m, member_stop[(size_t) wave[0]], next_same_leader, last_chunk_t0);
                if (sf == Flow::error) return Flow::error;
                if (sf == Flow::quit) break;
            } else {
                // Coalesced wave: 2+ distinct prompts running in ONE `prefill_batch()` sweep.
                switch_prompt_leader(leader_slot);
                last_prompt_slot = leader_slot;
                bool wave_done = false;
                bool fallback_seq = false;
                while (!wave_done && !fallback_seq) {
                    std::vector<basalt::model::ModelSession*> sess;
                    std::vector<basalt::model::PrefillRequest> reqs;
                    sess.reserve(wave.size());
                    reqs.reserve(wave.size());
                    for (const int idx : wave) {
                        Member& m = members[(size_t) idx];
                        SessionRequest& q = *m.req;
                        const int64_t stop_at = member_stop[(size_t) idx];
                        basalt::model::PrefillRequest pr;
                        pr.tokens = q.ids32.data() + q.at;
                        pr.n_tokens = (int) (stop_at - q.at);
                        pr.pos = q.at;
                        pr.total_tokens = (int) (q.n - 1 - q.at);
                        pr.rows_after = -1;
                        pr.more = next_same_leader;
                        pr.between = batch_running();
                        pr.others = batch_running();
                        pr.grow_workspace = prefill_pacer_.custom_pacing();
                        sess.push_back(&slot_session(m.slot));
                        reqs.push_back(std::move(pr));
                    }
                    reqs[0].stop = [this] { return halted(); };
                    reqs[0].live = [&, base = done_work](int k) {
                        basalt::core::progress_beat();
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - batch_t0).count();
                        if (ms - live_ms < 500.0 && ms >= live_ms) return;
                        live_ms = ms;
                        const int64_t cur = base + k;
                        basalt::protocol::emit("PL %lld %lld %.0f %.1f\n", (long long) cur,
                                               (long long) std::max<int64_t>(1, total_work), ms,
                                               ms > 0.0 ? 1000.0 * (double) cur / ms : 0.0);
                    };
                    last_chunk_t0 = Clock::now();
                    basalt::model::Result r;
                    {
                        const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                        r = sess[0]->prefill_batch(sess.data(), reqs.data(), (int) sess.size());
                    }
                    if (r.status == basalt::model::Status::Refused) {
                        sess[0]->end_prompt();
                        last_prompt_slot = -1;
                        if (halted()) break;
                        const auto idle = pool_idle(leader_slot, !slot_in_batch_admit(0));
                        if (!idle.empty()) {
                            basalt::log::info("basalt serve",
                                              "KV/workspace short for %zu-prompt prefill batch (%lld tokens); evicting idle conversation",
                                              wave.size(), (long long) wave_tokens);
                            bool beside_failed = false;
                            pool_park(idle.front().second, false, &beside_failed);
                            if (beside_failed) return Flow::error;
                            continue;
                        }
                        basalt::log::info("basalt serve",
                                          "prefill_batch refused (%s); falling back to sequential per-slot prefill",
                                          r.message.c_str());
                        fallback_seq = true;
                        break;
                    }
                    if (!r.ok()) {
                        basalt::log::error("basalt serve", "%s", r.message.c_str());
                        std::printf("ERR %s\n", r.message.c_str());
                        std::fflush(stdout);
                        return Flow::error;
                    }
                    if (halted()) break;
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(Clock::now() - last_chunk_t0).count();
                    double wave_pairs = 0.0;
                    for (const int idx : wave) {
                        const Member& m = members[(size_t) idx];
                        wave_pairs += prefill_attention_pairs(m.req->at, member_stop[(size_t) idx] - m.req->at);
                    }
                    prefill_pacer_.observe(wave_tokens, elapsed_ms);
                    cost_model.observe(wave_tokens, wave_pairs, elapsed_ms);
                    for (const int idx : wave) {
                        Member& m = members[(size_t) idx];
                        const int64_t stop_at = member_stop[(size_t) idx];
                        done_work += stop_at - m.req->at;
                        m.req->at = stop_at;
                        if (!take_member_checkpoint(m, stop_at)) {
                            std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
                            std::fflush(stdout);
                            return Flow::error;
                        }
                    }
                    basalt::core::progress_beat();
                    wave_done = true;
                }
                if (fallback_seq) {
                    for (size_t mi = 0; mi < wave.size() && !halted(); ++mi) {
                        Member& m = members[(size_t) wave[mi]];
                        if (m.state != Member::State::Ready || m.cancelled) continue;
                        const Flow sf = run_single_member(m, member_stop[(size_t) wave[mi]], false, last_chunk_t0);
                        if (sf == Flow::error) return Flow::error;
                        if (sf == Flow::quit) break;
                        if (mi + 1 < wave.size()) {
                            const Flow df = interleave_decode_windows(last_chunk_t0);
                            if (df == Flow::error) return Flow::error;
                            if (df == Flow::quit) break;
                        }
                    }
                }
            }
            if (halted()) break;
            const bool sf_released = try_join_single_flight();
            bool more_work = (wi + 1 < waves.size());
            if (!more_work) {
                for (const Member& mm : members) {
                    if (mm.state == Member::State::Ready && !mm.cancelled &&
                        (mm.sf_leader >= 0 || mm.req->at < mm.req->n - 1)) {
                        more_work = true;
                        break;
                    }
                }
            }
            if (more_work) {
                const Flow df = interleave_decode_windows(last_chunk_t0);
                if (df == Flow::error) return Flow::error;
                if (df == Flow::quit) break;
                const bool replan_wider =
                    wave_cap < pb_cap_max &&
                    (active_decoders() == 0 ||
                     (prefill_pacer_.custom_pacing() &&
                      prefill_pacer_.slice_cap(pb_cap_max, active_decoders()) > wave_cap));
                if (sf_released || replan_wider) break;
            } else if (sf_released) {
                break;
            }
        }
    }

    if (last_prompt_slot >= 0) {
        slot_session(last_prompt_slot).admissions_follow(admit_hold);
        slot_session(last_prompt_slot).end_prompt();
        slot_session(last_prompt_slot).admissions_follow(false);
        last_prompt_slot = -1;
    }

    const bool was_halted = halted();
    const bool ram_out = ram_stop.load();
    std::string ram_msg;
    if (ram_out) {
        uint64_t avail = 0, floor = 0;
        basalt::platform::MemoryStalls stalls;
        (void) basalt::platform::ram_guard_level(&avail, &floor, &stalls);
        const uint64_t footprint = (uint64_t) basalt::platform::process_memory().footprint_mib << 20;
        const uint64_t own = ready_footprint > 0 && footprint > ready_footprint ? footprint - ready_footprint : 0;
        const uint64_t drop = ready_avail > avail ? ready_avail - avail : 0;
        ram_msg = basalt::platform::ram_stop_message(avail, floor, basalt::platform::ram_hard_floor(floor), stalls,
                                                     drop > own ? drop - own : 0, own);
        basalt::log::error("basalt", "%s", ram_msg.c_str());
    }
    if (was_halted) {
        for (Member& m : members)
            if (m.state == Member::State::Ready) m.cancelled = true;
    }

    // Phase 3: activate admitted slots and emit ordered per-member protocol blocks.
    ckd_finish();
    const Clock::time_point t_end = Clock::now();
    for (int i = 0; i < M; ++i) {
        Member& m = members[(size_t) i];
        if (m.state == Member::State::Error) {
            std::printf("BERR %d %s\n", m.slot, m.err_msg.c_str());
            continue;
        }
        if (m.state == Member::State::Wait) {
            std::printf("BWAIT %d\n", m.slot);
            continue;
        }
        SessionRequest& q = *m.req;
        if (ram_out) {
            slot_session(m.slot).kv_trim(0);
            slot_session(m.slot).kv_room_take();
            if (m.slot == 0 && slot0_solo()) clear_solo_book();
            std::printf("BERR %d %s\n", m.slot, ram_msg.c_str());
            continue;
        }

        const double prompt_ms = std::chrono::duration<double, std::milli>(t_end - q.r0).count();
        const double read_ms = std::chrono::duration<double, std::milli>(t_end - q.read_t0).count();
        const int64_t fresh = q.n - q.resume;
        const int64_t read_n = m.cancelled ? std::clamp<int64_t>(q.at - q.resume, 0, fresh) : fresh;
        const auto c_now = slot_session(m.slot).expert_counts();
        const int64_t hits = c_now.hits - q.counts0_.hits;
        const int64_t lookups = c_now.lookups - q.counts0_.lookups;
        const int64_t offloaded = c_now.offloaded - q.counts0_.offloaded;
        const int64_t file_blobs = c_now.files - q.counts0_.files;

        std::fputs(q.batch_resume_line.c_str(), stdout);
        if (q.at > q.read_from) {
            basalt::protocol::emit("PP %lld %lld %.0f %.1f\n", (long long) q.at, (long long) q.n, prompt_ms,
                                   prompt_ms > 0.0 ? 1000.0 * (double) (q.at - q.resume) / prompt_ms : 0.0);
        }
        std::printf("REUSED %lld\n", (long long) q.resume);

        char read_txt[64]{};
        if (m.cancelled) std::snprintf(read_txt, sizeof read_txt, "%lld of %lld", (long long) read_n, (long long) fresh);
        else std::snprintf(read_txt, sizeof read_txt, "%lld", (long long) fresh);
        char prompt_txt[256];
        std::snprintf(prompt_txt, sizeof prompt_txt,
                      "prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), net read in %.0f ms (%.1f tok/s)",
                      (long long) q.n, (long long) q.resume, read_txt, prompt_ms,
                      prompt_ms > 0.0 ? 1000.0 * (double) read_n / prompt_ms : 0.0, read_ms,
                      read_ms > 0.0 ? 1000.0 * (double) read_n / read_ms : 0.0);

        const char* fin = m.cancelled ? "cancel" : "length";
        std::printf("DONE 0 %lld %.1f 0.0 %s 0 0 %lld %lld %lld 0 %lld 0.0 %lld %lld 0 %.1f\n",
                    (long long) q.n, prompt_ms, fin, (long long) q.resume, (long long) hits, (long long) lookups,
                    (long long) file_blobs, (long long) read_n, (long long) offloaded, read_ms);

        if (!m.cancelled) {
            const int64_t p0 = q.fold_p0;
            std::vector<int32_t> consumed(q.ids32.begin(), q.ids32.begin() + p0);
            if (slot0_solo() && m.slot == 0) {
                live_ok = false;
                if (q.req_no_store) {
                    live.clear();
                    live_imgs.clear();
                    live_scope.clear();
                    live_ts = 0;
                    checks.clear();
                }
            }
            set_slot_sampling(m.slot, q.req_sp);
            BSlot& sl = bs[(size_t) m.slot];
            auto sfx_keep = std::move(sl.sfx);
            sl = BSlot{};
            sl.sfx = std::move(sfx_keep);
            sl.active = true;
            sl.pen_n = q.req_sp.penalty_last_n;
            sl.x = q.ids32[(size_t) p0];
            sl.p = p0;
            if (q.defer_read >= 0) {
                sl.pend.assign(q.ids32.begin() + q.defer_read + 1, q.ids32.begin() + q.n);
                if (!q.req_no_store && q.turn_at > q.defer_read) sl.pend_check = q.turn_at;
                sl.pend_anchor = sl.pend_check >= 0 && q.turn_anchor;
            }
            sl.produced = 0;
            sl.drawn0 = q.reply_drawn();
            sl.max_new = m.max_new;
            sl.t0 = Clock::now();
            if (basalt::core::diagnostics().decode_timing) {
                sl.decode_timing.emplace();
                sl.decode_timing->adapt0 = slot_session(m.slot).decode_adapt_stats();
                sl.decode_timing->first_tokens = 0;
            }
            sl.sum_prompt = prompt_txt;
            sl.sum_hits = hits;
            sl.sum_lookups = lookups;
            sl.sum_offloaded = offloaded;
            sl.ids = std::move(consumed);
            sl.cvec = m.cvec_cached;
            sl.no_store = q.req_no_store;
            if (q.req_no_store) {
                sl.scope.clear();
                sl.last_used_ns = 0;
            } else {
                sl.scope = q.req_scope;
                sl.last_used_ns = m.live_ts ? m.live_ts : basalt::core::conversation_monotonic_ns();
                select_slot_checkpoints(
                    m.checks, sl.ids,
                    [](const int32_t* a, size_t n_ids, const int32_t* b) {
                        return basalt::core::conversation_ids_equal(a, n_ids, b);
                    },
                    sl.checks);
            }
            if (slot0_solo() && m.slot == 0 && !q.req_no_store) checks = std::move(m.checks);
            sl.lp_top = q.req_logprobs;
            sl.guard = std::move(q.gguard);
            sl.script_guard = q.script_guard;
            sl.bias = q.req_bias_present ? q.req_bias : std::vector<float>{};
            if (lookup_on()) {
                if (!sl.sfx)
                    sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, o.suffix_draft), 64,
                                                                           (size_t) o.max_context + 4096);
                sl.sfx->sync_and_append(sl.ids.data(), sl.ids.size(), sl.x, nullptr);
            }
            basalt::log::info("basalt batch", "slot %d takes %lld tokens (coalesced)", m.slot, (long long) sl.ids.size());
            std::printf("BADM %d 2\n", m.slot);
        } else {
            // Stopped mid-read: mount any completed checkpoint on this slot, else drop its prefix cleanly.
            bool mounted = false;
            if (!q.req_no_store && o.prompt_cache > 0) {
                if (const ConvCheckpoint* c = stopped_prompt_checkpoint(m.checks)) {
                    set_active(m.slot);
                    const basalt::model::Result mr = restore_running_from(c->state_a, (int64_t) c->ids.size());
                    set_active(0);
                    if (mr.ok()) {
                        mounted = true;
                        BSlot& sb = bs[(size_t) m.slot];
                        auto sfx_keep = std::move(sb.sfx);
                        sb = BSlot{};
                        sb.sfx = std::move(sfx_keep);
                        sb.ids = c->ids;
                        sb.cvec = m.cvec_cached;
                        sb.scope = c->scope;
                        sb.last_used_ns = c->last_used_ns ? c->last_used_ns : basalt::core::conversation_monotonic_ns();
                        sb.cached = true;
                        sb.idle_busy = busy_now();
                        sb.idle_wall = Clock::now();
                        sb.checks = std::move(m.checks);
                        if (slot0_solo() && m.slot == 0) {
                            live = sb.ids;
                            live_imgs.clear();
                            live_scope = sb.scope;
                            live_ts = sb.last_used_ns;
                            live_ok = true;
                            checks = sb.checks;
                            sb.cached = false;
                        }
                    }
                }
            }
            if (!mounted) {
                slot_session(m.slot).kv_trim(0);
                slot_session(m.slot).kv_room_take();
                if (slot0_solo() && m.slot == 0) clear_solo_book();
            }
            if (const std::string sum = gaps.take_request_summary(m.slot); !sum.empty()) basalt::log::raw_text(sum);
            std::printf("BADM %d 0\n", m.slot);
        }
    }

    std::fflush(stdout);
    stats_tick(true);
    batch_admit_slots_.clear();
    solo_busy = false;
    release_unheld_slots();
    return Flow::next;
}

}  // namespace basalt::program::serve
