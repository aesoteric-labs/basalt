// src/models/deepseek41/session_prefill_batch.cpp - multi-prompt coalesced prefill on Session.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

model::Result Session::prefill_batch(ModelSession* const* sessions, const model::PrefillRequest* reqs, int n) {
    if (n <= 0) return {};
    if (!sessions || !reqs) return {model::Status::Error, "deepseek41: null prefill_batch arguments"};
    if (n == 1) return sessions[0]->prefill_chunk(reqs[0]);

    // Validate all segments up front before mutating any session or GPU state.
    std::vector<Session*> segs((size_t) n, nullptr);
    int64_t total64 = 0;
    bool any_more = false;
    bool any_between = false;
    for (int i = 0; i < n; ++i) {
        if (!sessions[i]) return {model::Status::Error, "deepseek41: null session in prefill_batch"};
        auto* s = static_cast<Session*>(sessions[i]);
        if (&s->m_ != &m_) return {model::Status::Error, "deepseek41: mixed models in prefill_batch"};
        for (int j = 0; j < i; ++j)
            if (segs[(size_t) j] == s) return {model::Status::Error, "deepseek41: duplicate session in prefill_batch"};
        const model::PrefillRequest& r = reqs[i];
        if (!r.tokens || r.n_tokens < 1 || r.pos < 0)
            return {model::Status::Error, "deepseek41: invalid request in prefill_batch"};
        if (r.images || r.n_images > 0 || r.yield)
            return {model::Status::Error, "deepseek41: prefill_batch accepts text-only non-yielding requests"};
        if (r.pos > 0 && !s->running_guard_.can_save())
            return {model::Status::Error, kStoppedState};
        if (!prefillp::may_resume(r.pos, (int64_t) s->hist_.size(), s->whole_from_))
            return {model::Status::Error, kSkippedRows};
        if (r.pos + r.n_tokens > m_.context())
            return {model::Status::Refused, "deepseek41: positions past the context"};
        segs[(size_t) i] = s;
        total64 += r.n_tokens;
        any_more = any_more || r.more;
        any_between = any_between || r.between;
    }
    if (segs[0] != this) return {model::Status::Error, "deepseek41: prefill_batch leader must be sessions[0]"};
    if (total64 > prefillp::kMaxChunk)
        return {model::Status::Refused, "deepseek41: prefill_batch token total exceeds maximum chunk"};
    const int total_tokens = (int) total64;

    // Pre-back KV for every segment atomically before mutating any session's guard, rewind, or drafter state.
    std::string err;
    std::vector<int64_t> prev_keep((size_t) n, 0);
    for (int i = 0; i < n; ++i)
        prev_keep[(size_t) i] = std::max(segs[(size_t) i]->kv_valid_, (int64_t) segs[(size_t) i]->hist_.size());
    const auto rollback_kv = [&](int upto) {
        for (int j = 0; j < upto; ++j) segs[(size_t) j]->kv_trim(prev_keep[(size_t) j]);
    };
    const auto any_seg_kv_short = [&]() {
        for (Session* s : segs)
            if (s->any_kv_pool_short()) return true;
        return false;
    };

    settle_tier();
    for (int i = 0; i < n; ++i) {
        Session* s = segs[(size_t) i];
        const model::PrefillRequest& r = reqs[i];
        if (!s->ensure_positions(r.pos + r.n_tokens, err)) {
            if (s->any_kv_pool_short()) {
                m_.release_held_prompt();
                if (prefill_) drop_prefill();
                err.clear();
                if (s->ensure_positions(r.pos + r.n_tokens, err)) continue;
            }
            const bool refused = s->any_kv_pool_short();
            rollback_kv(i);
            return {refused ? model::Status::Refused : model::Status::Error, err};
        }
    }

    // Tiny combined batches step directly through decode windows beside the warm VRAM tier (KV is already backed).
    if (total_tokens <= prefillp::kStepPrompt) {
        for (int i = 0; i < n; ++i)
            if (model::Result r = segs[(size_t) i]->prefill_chunk(reqs[i]); !r.ok()) return r;
        return {};
    }

    // Multi-prompt batches preserve warm tier history gently (never wiping active/recent topic use).
    decay_tier_use();
    reopen_plan_ = 0;
    in_prompt_ = any_more;

    // Open or reuse the leader's prompt workspace sized for `total_tokens` BEFORE mutating any session state,
    // so a VRAM refusal returns cleanly with zero mutated guards/histories and rolled-back KV backing.
    const int plan_tokens = total_tokens;
    const prefillp::Dims pdims = m_.prompt_dims();
    const bool bounded_lend = can_bounded_lend();
    const int first_min = prefillp::min_prefill_chunk(pdims, plan_tokens, bounded_lend);
    if (prefill_ && !prefillp::reuse_prompt_workspace(pdims, prefill_->capacity(), plan_tokens, short_prompt_,
                                                      between_hold_, any_between, prefill_planned_)) {
        if (short_prompt_) {
            release_held_prompt();
        } else {
            drop_prefill();
        }
    }
    open_prompt_path(plan_tokens);
    if (!prefill_ && plan_tokens >= kLendTierTokens) lend_tiers(prefill_lend_bytes(plan_tokens));
    if (!prefill_ && !make_prefill_fit(plan_tokens, err, first_min)) {
        // When KV occupancy leaves no room beside the VRAM tier, step short combined turns through decode windows
        // rather than lending tier slots and evicting hot decode experts.
        if (prefillp::use_step_tail_no_lend(pdims, total_tokens)) {
            if (short_prompt_) {
                short_prompt_ = false;
                m_.held_prompt().clear_if(this);
                if (!any_more) in_prompt_ = false;
            } else {
                close_prompt_path(/*reset_prompt=*/!any_more, /*warm_for_decode=*/false, /*restore_lent=*/true);
            }
            const auto& shared_stop = reqs[0].stop;
            for (int i = 0; i < n; ++i) {
                const model::PrefillRequest& r = reqs[i];
                if ((shared_stop && shared_stop()) || (r.stop && r.stop())) {
                    in_prompt_ = false;
                    break;
                }
                const auto& seg_stop = r.stop ? r.stop : shared_stop;
                Session* s = segs[(size_t) i];
                s->invalidate_dfly_tap();
                if (!s->running_guard_.begin_pos(r.pos)) return {model::Status::Error, kStoppedState};
                s->sync_rewind(r.pos, prefillp::prompt_keep_positions(r.pos, r.n_tokens, r.total_tokens, r.rows_after));
                if (!s->flush_features(r.pos, err)) return {model::Status::Error, err};
                if (!s->step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, seg_stop, err)) {
                    in_prompt_ = false;
                    return {s->any_kv_pool_short() ? model::Status::Refused : model::Status::Error, err};
                }
                s->kv_valid_ = (int64_t) s->hist_.size();
                if ((shared_stop && shared_stop()) || (r.stop && r.stop())) {
                    in_prompt_ = false;
                    break;
                }
            }
            return {};
        }
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(plan_tokens));
        if (!make_prefill_fit(plan_tokens, err, first_min)) {
            if (has_any_batch_graphs() || m_.solo_graph_owner().current != nullptr) {
                err.clear();
                release_any_solo_graphs();
                if (make_prefill_fit(plan_tokens, err, first_min)) goto batch_prefill_ready;
            }
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(plan_tokens, err, prefillp::kMinChunk)) {
                rollback_kv(n);
                return prompt_no_room(err);
            }
        }
    }
batch_prefill_ready:
    if (split_) {
        ensure_split_stq_headroom(plan_tokens);
        prefill_->open_split_shares(plan_tokens);
    }

    const int cap = prefill_->capacity();
    if (cap < 1) {
        rollback_kv(n);
        return prompt_failed("deepseek41: prefill workspace has zero capacity");
    }

    // Now that KV and workspace are both secured, prepare every segment's guard, rewind, and pending drafter features.
    for (int i = 0; i < n; ++i) {
        Session* s = segs[(size_t) i];
        const model::PrefillRequest& r = reqs[i];
        s->invalidate_dfly_tap();
        if (!s->running_guard_.begin_pos(r.pos)) return {model::Status::Error, kStoppedState};
        s->sync_rewind(r.pos, prefillp::prompt_keep_positions(r.pos, r.n_tokens, r.total_tokens, r.rows_after));
        if (!s->flush_features(r.pos, err)) return {model::Status::Error, err};
    }

    // Order the leader's streams behind every follower's streams so prior restores/rewinds land before prefill reads them.
    for (int i = 1; i < n; ++i) {
        Session* s = segs[(size_t) i];
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (cudaEventRecord(s->stage_ev_on(c), s->stream_on(c)) != cudaSuccess ||
                cudaStreamWaitEvent(stream_on(c), s->stage_ev_on(c), 0) != cudaSuccess)
                return {model::Status::Error, "deepseek41: cannot synchronize follower stream for prefill_batch"};
        }
    }

    // Partition segments into waves of combined tokens <= cap. Usually 1 single wave containing all n segments;
    // under tight VRAM fallback where cap < total_tokens, slices any oversized individual segment cleanly too.
    struct SegSlice {
        int seg_idx = 0;
        int off = 0;
        int len = 0;
    };
    std::vector<std::vector<SegSlice>> waves;
    {
        std::vector<SegSlice> cur;
        int cur_sum = 0;
        for (int i = 0; i < n; ++i) {
            const int nt = reqs[i].n_tokens;
            if (nt > cap) {
                if (!cur.empty()) {
                    waves.push_back(std::move(cur));
                    cur.clear();
                    cur_sum = 0;
                }
                for (int off = 0; off < nt;) {
                    const int step = prefillp::even_tail_chunk(nt - off, cap);
                    waves.push_back({{i, off, step}});
                    off += step;
                }
            } else {
                if (cur_sum + nt > cap && !cur.empty()) {
                    waves.push_back(std::move(cur));
                    cur.clear();
                    cur_sum = 0;
                }
                cur.push_back({i, 0, nt});
                cur_sum += nt;
            }
        }
        if (!cur.empty()) waves.push_back(std::move(cur));
    }

    struct CallbackGuard {
        std::shared_ptr<Prefill>& pf;
        ~CallbackGuard() {
            if (pf) {
                pf->progress = nullptr;
                pf->stop = nullptr;
                pf->live = nullptr;
            }
        }
    } cb_guard{prefill_};

    prefill_->progress = nullptr;
    bool any_stop = false;
    for (int i = 0; i < n; ++i)
        if (reqs[i].stop) any_stop = true;
    if (any_stop) {
        prefill_->stop = [reqs, n]() {
            for (int i = 0; i < n; ++i)
                if (reqs[i].stop && reqs[i].stop()) return true;
            return false;
        };
    } else {
        prefill_->stop = nullptr;
    }
    int done_tokens = 0;
    for (const auto& wave : waves) {
        if (reqs[0].live) {
            const int base = done_tokens;
            prefill_->live = [fn = reqs[0].live, base](int k) { fn(base + k); };
        } else {
            prefill_->live = nullptr;
        }
        std::vector<Prefill::BatchSegment> bsegs;
        bsegs.reserve(wave.size());
        int wave_tokens = 0;
        for (const SegSlice& sl : wave) {
            Session* s = segs[(size_t) sl.seg_idx];
            const model::PrefillRequest& r = reqs[sl.seg_idx];
            Prefill::BatchSegment bs;
            bs.tokens = r.tokens + sl.off;
            bs.n_tokens = sl.len;
            bs.pos0 = r.pos + sl.off;
            bs.hist = &s->hist_;
            for (int c = 0; c < nc_; ++c) bs.ops[c] = s->op_[(size_t) c].get();
            s->tap_rows_ = 0;
            if (s->drafter_) {
                bs.layer_tap = [s](int il, const float* x, int T, void* st) {
                    const int card = s->m_.card_of(il);
                    if (il == s->feat_first_on_[(size_t) card]) s->drafter_->after_staging(st);
                    const int slot = s->drafter_->feature_slot(il);
                    if (slot < 0) return;
                    s->tap_rows_ = std::min(T, kDsparkWindow);
                    const size_t n_e = (size_t) s->g_.n_embd;
                    dspark_hc_mean(x + (size_t) (T - s->tap_rows_) * kHcMult * n_e, s->tap_rows_, (int) n_e,
                                   s->dfeat_on(card) + (size_t) slot * n_e, s->drafter_->feature_floats(), st);
                    if (il == s->feat_last_on_[(size_t) card]) {
                        (void) cudaEventRecord(s->feat_ev_on(card), (cudaStream_t) st);
                        s->feat_ev_ready_[(size_t) card] = true;
                    }
                };
                bs.chunk_done = [s](int T, int64_t pos0, std::string& ferr) {
                    s->clear_feat_stage_state();
                    s->feat_pos0_ = pos0 + T - s->tap_rows_;
                    s->feat_n_ = s->tap_rows_;
                    s->tap_rows_ = 0;
                    return s->flush_features(pos0 + T, ferr);
                };
            }
            bsegs.push_back(std::move(bs));
            wave_tokens += sl.len;
        }
        if (!prefill_->run_batch(bsegs.data(), (int) bsegs.size(), err)) {
            bool any_warm = false;
            for (const SegSlice& sl : wave) {
                segs[(size_t) sl.seg_idx]->tap_rows_ = 0;
                segs[(size_t) sl.seg_idx]->running_guard_.mark_invalid();
                if (reqs[sl.seg_idx].pos > 0) any_warm = true;
            }
            const bool kv_short = any_seg_kv_short();
            close_prompt_path(/*reset_prompt=*/true, /*warm_for_decode=*/false, /*restore_lent=*/!short_prompt_);
            return {(kv_short && !any_warm) ? model::Status::Refused : model::Status::Error, err};
        }
        if (prefill_->stopped()) {
            for (const SegSlice& sl : wave) {
                segs[(size_t) sl.seg_idx]->tap_rows_ = 0;
                segs[(size_t) sl.seg_idx]->running_guard_.mark_invalid();
            }
            close_prompt_path(/*reset_prompt=*/true, /*warm_for_decode=*/false, /*restore_lent=*/!short_prompt_);
            return {};
        }
        for (const SegSlice& sl : wave) {
            Session* s = segs[(size_t) sl.seg_idx];
            s->kv_valid_ = (int64_t) s->hist_.size();
            if (prefill_->left_rows() && sl.len > kWindowSlots) {
                const model::PrefillRequest& r = reqs[sl.seg_idx];
                const int64_t seg_whole =
                    prefillp::batch_pruned_whole_from(r.pos + sl.off + sl.len, kWindow, kWindowSlots);
                s->whole_from_ = std::max(s->whole_from_, seg_whole);
            }
        }
        done_tokens += wave_tokens;
    }

    for (int i = 0; i < n; ++i)
        if (reqs[i].progress) reqs[i].progress(reqs[i].n_tokens);

    if (!any_more) {
        close_prompt_path(/*reset_prompt=*/true, /*warm_for_decode=*/true);
    } else if (any_between) {
        if (prefillp::keep_between_workspace(short_prompt_, any_tier_empty())) {
            if (!short_prompt_) {
                between_hold_ = true;
                prefill_planned_ = std::max(prefill_planned_, prefillp::target_chunk(plan_tokens));
                m_.held_prompt().set(this, /*is_between_hold=*/true, [this] { release_held_prompt(); });
            }
            pause_between_chunks();
        } else {
            reopen_plan_ = plan_tokens;
            close_prompt_path(/*reset_prompt=*/false, /*warm_for_decode=*/false, /*restore_lent=*/true);
        }
    } else if (!short_prompt_) {
        prefill_planned_ = std::max(prefill_planned_, prefillp::target_chunk(plan_tokens));
    }
    return {};
}

}  // namespace basalt::models::deepseek41
