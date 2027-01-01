// src/models/deepseek41/session_batch.cpp - Session batch windows: reserve, stage, take and draw, and the batch layer passes.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

namespace {

template <class F>
struct CaptureFlushGuard {
    F fn;
    ~CaptureFlushGuard() { fn(); }
};
template <class F>
CaptureFlushGuard(F) -> CaptureFlushGuard<F>;

}  // namespace

// a decode window with tensor dumps runs in turn
bool Session::batch_ready() const {
    std::string e;
    if (!dump_dir_.empty()) return false;
    for (int c = 0; c < nc_; ++c) {
        const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (!t || !op_[(size_t) c]->graph_capable()) return false;
    }
    return true;
}

// What step() does before the layers, on this session's stream: the draw, the drafter's rows of the last window, the
// history, the positions staged (the last window's compressor commit), the rows' embeddings and their Engram reads.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (!running_guard_.begin_pos(r.pos)) {
        err = kStoppedState;
        return false;
    }
    const int T = r.n_tokens;
    if (T > kMaxWindow || (!r.row_tokens && T > 1)) {
        err = "a batch window of " + std::to_string(T) + " rows without row picks";
        return false;
    }
    if (!prepare_draw(r, err)) return false;
    err_.clear();
    if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/false)) {
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    return true;
}

bool Session::batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) {
    return batch_reserve_stage(0, r, err);
}

bool Session::batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) {
    return batch_reserve_stage(head_, r, err);
}

bool Session::batch_reserve_stage(int stage, const model::DecodeRequest& r, std::string& err) {
    if (stage == 0) {
        if (!running_guard_.begin_pos(r.pos)) {
            err = kStoppedState;
            return false;
        }
        const int T = r.n_tokens;
        if (T > kMaxWindow || (!r.row_tokens && T > 1)) {
            err = "a batch window of " + std::to_string(T) + " rows without row picks";
            return false;
        }
        core::OnDevice on0(cs_[0].dev);
        err_.clear();
        const bool touch_drafter = !drafter_ || drafter_card_ == 0;
        if ((touch_drafter && !flush_features(r.pos, err_)) ||
            !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/true, /*reset_drafter=*/touch_drafter)) {
            err = err_.empty() ? "deepseek41: the batch window failed" : err_;
            return false;
        }
        return true;
    }
    core::OnDevice ons(cs_[(size_t) stage].dev);
    if (r.pos == 0) {
        op_[(size_t) stage]->reset();
        if (drafter_ && drafter_card_ == stage) {
            drafter_->reset(dwin_);
            feat_n_ = 0;
            clear_feat_stage_state();
        }
    }
    if (drafter_ && drafter_card_ == stage && !flush_features(r.pos, err)) return false;
    if (stage == head_ && !prepare_draw(r, err)) return false;
    std::string se;
    if (!op_[(size_t) stage]->stage_token(r.pos, r.n_tokens, stream_on(stage), se)) {
        err = se.empty() ? "deepseek41: stage " + std::to_string(stage) + " token staging failed" : se;
        return false;
    }
    if (cudaEventRecord(stage_ev_on(stage), stream_on(stage)) != cudaSuccess) {
        err = "deepseek41: stage " + std::to_string(stage) + " reserve event record failed";
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) {
    const size_t n = (size_t) g_.n_embd;
    ToCard c0(*this, 0);   // the rows feed layer 0, which the first card runs: with a split they ride its stream
    const cudaStream_t st = split_ ? stream_ : (cudaStream_t) v.stream;
    for (int i = 0; i < v.n; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (cudaMemcpyAsync(cur_ + (size_t) sg.row0 * n, s->h_emb_, (size_t) sg.rows * n * sizeof(float), cudaMemcpyHostToDevice,
                            st) != cudaSuccess) {
            err = "the embeddings' copy failed";
            return false;
        }
    }
    if (need_x0()) broadcast_streams(cur_, x_, v.w.rows, (int) n, st);
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    err_.clear();
    for (int i = 0; i < v.n; ++i) {
        auto* s = static_cast<Session*>(v.ss[i]);
        s->window_cold_ = false;
        s->window_capture_ms_ = 0.0;
    }
    if (use_batch_graphs_ && m_.solo_graph_owner().current != nullptr)
        m_.solo_graph_owner().clear([](Session* prev) { prev->release_solo_graphs(); });
    LossyWindow lossy(*this);
    if (batch_layers(v)) return true;
    for (int c = 0; c < nc_; ++c) {
        ToCard there(*this, c);
        (void) cudaStreamSynchronize(stream_);
        (void) cudaStreamSynchronize(mix_st_);
        (void) cudaStreamSynchronize(eng_st_);
        (void) cudaStreamSynchronize(row_st_);
    }
    err = err_.empty() ? "deepseek41: the batch window failed" : err_;
    return false;
}

bool Session::batch_forward_stage0(const model::BatchView& v, std::string& err) {
    return batch_forward_stage(0, v, err);
}

bool Session::batch_forward_stage1(const model::BatchView& v, std::string& err) {
    return batch_forward_stage(head_, v, err);
}

bool Session::batch_forward_stage(int stage, const model::BatchView& v, std::string& err) {
    err_.clear();
    if (stage == 0) {
        for (int i = 0; i < v.n; ++i) {
            auto* s = static_cast<Session*>(v.ss[i]);
            s->window_cold_ = false;
            s->window_capture_ms_ = 0.0;
        }
    }
    LossyWindow lossy(*this, stage, stage + 1);
    if (batch_layers_stage(stage, v)) return true;
    {
        ToCard here(*this, stage);
        (void) cudaStreamSynchronize(stream_);
        (void) cudaStreamSynchronize(mix_st_);
        (void) cudaStreamSynchronize(eng_st_);
        (void) cudaStreamSynchronize(row_st_);
    }
    err = err_.empty() ? "deepseek41: stage " + std::to_string(stage) + " failed" : err_;
    return false;
}

// segment i's head rows into its logits, as its solo window leaves them (every row of a verify window), and its
// drafter rows' bookkeeping
void Session::batch_take(const model::BatchView& v, int i) {
    ToCard hc(*this, head_);   // the head rows stand with the head card
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const int h = v.head[i];
    const size_t V = (size_t) g_.n_vocab;
    if (drafter_) {
        feat_pos0_ = r.pos;
        feat_n_ = r.n_tokens;
    }
    if (h == 0) {
        batch_draw_logits_ = nullptr;
        return;
    }
    const int row0_h = sg.row0 + sg.rows - h;
    const float* src = lead->blogits_ + (size_t) row0_h * V;
    const bool has_lead_q8 = lead->rows_[(size_t) head_] != nullptr && lead->rows_[(size_t) head_]->q8 != nullptr;
    head_vstate_.record(lead->batch_head_approx_, h);
    batch_cert_row0_ = row0_h;
    batch_vhead_topp_rows_ = 0;
    if (head_vstate_.approx && head_q8_ && has_lead_q8) {
        const size_t qrow = kernels::native_q8_1_bytes((int) g_.n_embd, 1);
        const auto* qsrc = (const uint8_t*) lead->rows_[(size_t) head_]->q8 + (size_t) row0_h * qrow;
        cudaMemcpyAsync(head_q8_, qsrc, (size_t) h * qrow, cudaMemcpyDeviceToDevice, v.stream);
    }
    // Zero-copy fast path: when vhead saved head_q8_ for lazy exact recompute (resample_row / row_logprobs /
    // copy_logits) and the caller did not ask for r.logits, let batch_draw read directly from blogits_ + row0_h * V
    // (which stays untouched until the batch driver's stream sync completes).
    if (vhead_can_skip_batch_take_copy(lead->batch_head_approx_, head_q8_ != nullptr, has_lead_q8, r.logits != nullptr)) {
        batch_draw_logits_ = src;
    } else {
        cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
        batch_draw_logits_ = logits_;
        if (r.logits) cudaMemcpyAsync(r.logits, logits_, (size_t) (r.n_tokens > 1 ? h : 1) * V * 4, cudaMemcpyDeviceToHost, v.stream);
    }
}

// its draws, as step() draws a window's (every row) or one token's
const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    ToCard hc(*this, head_);   // the sampler reads the head card's logits
    const int h = v.head[i];
    void* st = v.stream;
    const float* draw_logits = batch_draw_logits_ ? batch_draw_logits_ : logits_;
    batch_draw_logits_ = nullptr;
    auto* lead = static_cast<Session*>(v.ss[0]);
    const DevTensor* head = m_.tensor("output.weight");
    const kernels::VheadColCert* certs =
        (head && use_vhead_topp_sampler()) ? vhead_certs(head->type, m_.head_is_q80p(), m_.vhead_ws()) : nullptr;
    if (h > 1) {
        if (draw_kernel_) {
            if (sampling_.n_drawn > 0 &&
                cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, (cudaStream_t) st) !=
                    cudaSuccess) {
                err = "the drawn drafts upload failed";
                return nullptr;
            }
            if (certs &&
                kernels::sample_vhead_topp(draw_logits, h, g_.n_vocab, sampling_, certs, batch_cert_row0_, am_dev_, st)) {
                batch_vhead_topp_rows_ = h;
                lead->batch_vhead_topp_sessions_.push_back(this);
            } else {
                const bool promoted = use_vhead_topp_sampler();
                if (promoted && !ensure_exact_head_on((cudaStream_t) st, err)) return nullptr;
                kernels::sample_tokens(promoted ? logits_ : draw_logits, h, g_.n_vocab,
                                       history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
            }
        } else {
            kernels::PdlScope pdl(!pdl_force_off_, /*first_plain=*/true);
            argmax_rows(draw_logits, h, g_.n_vocab, am_dev_, am_ws_, st);
        }
    } else if (draw_kernel_) {
        kernels::SamplerParams sp = sampling_;
        sp.n_drawn = 0;
        sp.drafts = nullptr;
        sp.q_ids = nullptr;
        sp.q_p = nullptr;
        sp.drawn_alpha = nullptr;
        sp.q_n = 0;
        if (certs &&
            kernels::sample_vhead_topp(draw_logits, 1, g_.n_vocab, sp, certs, batch_cert_row0_, am_dev_, st)) {
            batch_vhead_topp_rows_ = 1;
            lead->batch_vhead_topp_sessions_.push_back(this);
        } else {
            const bool promoted = use_vhead_topp_sampler();
            if (promoted && !ensure_exact_head_on((cudaStream_t) st, err)) return nullptr;
            kernels::sample_tokens(promoted ? logits_ : draw_logits, 1, g_.n_vocab,
                                   history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, am_dev_, st);
        }
    } else {
        argmax_index(draw_logits, g_.n_vocab, am_dev_, am_ws_, st);
    }
    if (cudaMemcpyAsync(h_next_, am_dev_, (size_t) h * sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) st) != cudaSuccess) {
        err = "the picks' copy failed";
        return nullptr;
    }
    if (h > 1 && draw_kernel_ && sampling_.n_drawn > 0 && sampling_.drawn_alpha != nullptr) {
        if (cudaMemcpyAsync(h_drawn_->alpha, d_drawn_->alpha, (size_t) sampling_.n_drawn * sizeof(float),
                            cudaMemcpyDeviceToHost, (cudaStream_t) st) != cudaSuccess) {
            err = "the drawn alpha copy failed";
            return nullptr;
        }
        last_alpha_n_ = sampling_.n_drawn;
    }
    return h_next_;
}

// Batched draw for multi-slot windows:
// - All-greedy windows run one 2D argmax_rows launch over blogits_ + one D2H pick copy.
// - All-sampled windows (top_k <= 64, no per-slot penalties/bias/allow_mask, including speculative drawn drafts) pack
//   any active drawn proposals into one contiguous H2D transfer, run one sample_rows_sorted launch (matching per-slot
//   sample_tokens bit-for-bit), and copy all picks + drawn alphas back in one D2H transfer each.
bool Session::batch_draw_together(const model::BatchView& v) {
    if (v.n < 2 || v.w.rows <= 0 || v.w.rows > kMaxRows || v.w.rows > m_.batch_rows()) return false;
    WindowRows* wr = rows_[(size_t) head_].get();
    if (!wr || !wr->h_batch_pick || !wr->blogits || !wr->am_dev) return false;
    wr->batch_drawn_count = 0;
    wr->batch_draw_greedy = false;
    bool all_greedy = true, all_sampled = true;
    for (int i = 0; i < v.n; ++i) {
        const auto* s = static_cast<const Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (v.head[i] != sg.rows || sg.row0 < 0 || sg.row0 + sg.rows > v.w.rows) return false;
        all_greedy = all_greedy && !s->draw_kernel_;
        all_sampled = all_sampled && s->draw_kernel_;
    }
    if (all_greedy) {
        if (!wr->am_ws) return false;
        wr->batch_draw_greedy = true;
        return true;
    }
    if (!all_sampled) return false;
    int drawn_off = 0;
    for (int i = 0; i < v.n; ++i) {
        const auto* s = static_cast<const Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (s->history_len_ > 0 || s->draws_.bias_on() || !kernels::sampler_rows_batchable(s->sampling_)) return false;
        const int nd = sg.rows > 1 ? s->sampling_.n_drawn : 0;
        if (nd > 0) {
            if (nd >= sg.rows || s->sampling_.q_n != kDsparkQMax || !s->h_drawn_ || !wr->h_batch_drawn ||
                !wr->d_batch_drawn || !wr->h_batch_alpha || !wr->d_batch_alpha || drawn_off + nd > kMaxRows)
                return false;
        }
        for (int j = 0; j < sg.rows; ++j) {
            if (j < nd) {
                const int d_idx = drawn_off + j;
                WindowRows::BatchDrawnRow& dst = wr->h_batch_drawn[d_idx];
                dst.id = s->h_drawn_->ids[j];
                std::memcpy(dst.q_ids, s->h_drawn_->q_ids + (size_t) j * kDsparkQMax,
                            (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(dst.q_p, s->h_drawn_->q_p + (size_t) j * kDsparkQMax,
                            (size_t) kDsparkQMax * sizeof(float));
                float* d_alpha = s->sampling_.drawn_alpha ? (wr->d_batch_alpha + d_idx) : nullptr;
                kernels::sampler_slice_drawn_row(wr->batch_row_p[sg.row0 + j], s->sampling_, j, sg.rows,
                                                 &wr->d_batch_drawn[d_idx].id, wr->d_batch_drawn[d_idx].q_ids,
                                                 wr->d_batch_drawn[d_idx].q_p, d_alpha);
            } else {
                kernels::sampler_slice_drawn_row(wr->batch_row_p[sg.row0 + j], s->sampling_, j, sg.rows, nullptr,
                                                 nullptr, nullptr, nullptr);
            }
        }
        drawn_off += nd;
    }
    wr->batch_drawn_count = drawn_off;
    return kernels::sample_rows_supported(wr->batch_row_p, v.w.rows, g_.n_vocab, v.stream);
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    ToCard hc(*this, head_);
    WindowRows& wr = *rows_[(size_t) head_];
    batch_drawn_alpha_n_ = 0;
    for (int i = 0; i < v.n; ++i) static_cast<Session*>(v.ss[i])->batch_draw_logits_ = nullptr;
    if (wr.batch_draw_greedy) {
        kernels::PdlScope pdl(!pdl_force_off_, /*first_plain=*/true);
        argmax_rows(wr.blogits, v.w.rows, g_.n_vocab, wr.am_dev, wr.am_ws, v.stream);
    } else {
        if (wr.batch_drawn_count > 0 &&
            cudaMemcpyAsync(wr.d_batch_drawn, wr.h_batch_drawn,
                            (size_t) wr.batch_drawn_count * sizeof(WindowRows::BatchDrawnRow), cudaMemcpyHostToDevice,
                            (cudaStream_t) v.stream) != cudaSuccess) {
            err = "the batch drawn drafts upload failed";
            return false;
        }
        kernels::sample_rows_sorted(wr.blogits, v.w.rows, g_.n_vocab, nullptr, 0, wr.batch_row_p, wr.am_dev, v.stream);
    }
    if (cudaMemcpyAsync(wr.h_batch_pick, wr.am_dev, (size_t) v.w.rows * sizeof(int32_t), cudaMemcpyDeviceToHost,
                        (cudaStream_t) v.stream) != cudaSuccess) {
        err = "the batch picks' copy failed";
        return false;
    }
    if (!wr.batch_draw_greedy && wr.batch_drawn_count > 0) {
        int alpha_off = 0;
        for (int i = 0; i < v.n; ++i) {
            auto* s = static_cast<Session*>(v.ss[i]);
            const int nd = v.w.segs[(size_t) i].rows > 1 ? s->sampling_.n_drawn : 0;
            if (nd > 0 && s->sampling_.drawn_alpha != nullptr)
                batch_drawn_alpha_[batch_drawn_alpha_n_++] = {s, alpha_off, nd};
            alpha_off += nd;
        }
        if (batch_drawn_alpha_n_ > 0 &&
            cudaMemcpyAsync(wr.h_batch_alpha, wr.d_batch_alpha, (size_t) wr.batch_drawn_count * sizeof(float),
                            cudaMemcpyDeviceToHost, (cudaStream_t) v.stream) != cudaSuccess) {
            batch_drawn_alpha_n_ = 0;
            err = "the batch drawn alpha copy failed";
            return false;
        }
    }
    for (int i = 0; i < v.n; ++i) picks[i] = wr.h_batch_pick + v.w.segs[(size_t) i].row0;
    return true;
}

model::Result Session::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    // When the drafter lives on head_ in a multi-card split, flush each slot's kept target features immediately after
    // accept so slots that skip drafting (want == 0) never re-enter stage 0 with stale unflushed feat_n_.
    if (!split_ || !drafter_ || drafter_card_ != head_) return {};
    std::string err;
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<Session*>(sessions[i]);
        if (!s || !s->drafter_ || s->drafter_card_ != s->head_ || !s->feat_n_) continue;
        if (!s->flush_features(s->feat_pos0_ + std::max(0, kept[i]), err))
            return {model::Status::Error, err};
    }
    return {};
}

// The batch leaves its leader on the head card, where its last layers ran: end every batch back on the first,
// where the engine is served. Also resolves any rare certified-top-p fallback rows (`h_next_[r] < 0`) on head_
// before the driver copies picks back to callers.
bool Session::batch_end(std::optional<cudaError_t> synced) {
    bool ok = synced == cudaSuccess;
    if (ok && !batch_vhead_topp_sessions_.empty()) {
        set_card(head_);   // peers' batch_draw ~ToCard() may have left the thread on card 0 in split mode
        bool any_fallback = false;
        std::string ferr;
        for (Session* s : batch_vhead_topp_sessions_) {
            const int h = s->batch_vhead_topp_rows_;
            bool need = false;
            for (int r = 0; r < h; ++r) {
                if (s->h_next_[r] < 0) { need = true; break; }
            }
            if (!need) continue;
            any_fallback = true;
            if (!s->enqueue_vhead_topp_fallback(h, h == 1, stream_, ferr)) {
                ok = false;
                break;
            }
        }
        if (any_fallback && core::window_sync::host_sync(stream_) != cudaSuccess) ok = false;
    }
    batch_vhead_topp_sessions_.clear();
    if (ok && batch_drawn_alpha_n_ > 0 && rows_[(size_t) head_] && rows_[(size_t) head_]->h_batch_alpha) {
        const float* src = rows_[(size_t) head_]->h_batch_alpha;
        for (int i = 0; i < batch_drawn_alpha_n_; ++i) {
            const BatchDrawnAlphaSpan& sp = batch_drawn_alpha_[i];
            std::copy(src + sp.off, src + sp.off + sp.n, sp.s->h_drawn_->alpha);
            sp.s->last_alpha_n_ = sp.n;
        }
    }
    batch_drawn_alpha_n_ = 0;
    // Harvest only head_: non-head stages (0..head_-1) already harvest inside end_window() after hand_off_out()'s
    // host_sync(), and in SplitPipe earlier stages may already be executing the next microbatch concurrently.
    if (ok && op_[(size_t) head_]) op_[(size_t) head_]->harvest_dev_moe_hits();
    set_card(0);
    return ok;
}

// A window's start before its layers, as step_impl's: the history, the positions staged, the rows' embeddings in the four
// streams (h_emb4_; row 0's may have been made while the drafter ran) and their Engram reads.
bool Session::batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only, bool reset_drafter) {
    const size_t n = (size_t) g_.n_embd;
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
    if (pos > 0 && (int64_t) hist_.size() < pos)
        return fail("positions must be consecutive from 0 (the session keeps one sequence)");
    const int c_end = card0_only ? 1 : nc_;
    if (pos == 0) {
        whole_from_ = 0;
        for (int c = 0; c < c_end; ++c) op_[(size_t) c]->reset();
        if (reset_drafter && drafter_) drafter_->reset(dwin_);
        invalidate_dfly_tap();
    }
    {
        // Record each card's stage event with that card's device active so both batch_driver (batch_reserve_event)
        // and enter_card (non-pipelined split) can order the leader stream via cudaStreamWaitEvent with no host sync.
        std::string se;
        for (int c = 0; c < c_end; ++c) {
            if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
            core::OnDevice here(cs_[(size_t) c].dev);
            DS_CUDA(cudaEventRecord(stage_ev_on(c), stream_on(c)));
        }
    }
    fused_ = true;
    clear_feat_stage_state();
    const int from = take_row0(tokens[0], pos) ? 1 : 0;
    for (int t = from; t < T; ++t) {
        float* row = h_emb_ + (size_t) t * n;
        std::string e;
        if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
    }
    hist_.resize((size_t) pos);
    hist_.insert(hist_.end(), tokens, tokens + T);
    kv_valid_ = (int64_t) hist_.size();
    if (!m_.pack().engram.layers.empty() && from < T) {
        engram_issue(tokens + from, T - from, pos + from, from, 1, true);
        engram_issue(tokens + from, T - from, pos + from, from, 1, false);
    }
    return true;
}

// Runs layers [il_lo, il_hi) of a batch window on the card that owns them. When `allow_cross_stage` is true
// (serial batch_layers), handles the mid-cut hand-off and cross-card drafter staging inline; when false
// (2-stage split pipeline), stage 0 and stage 1 run on separate threads without touching the other card.
bool Session::batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    void* st = stream_;
    const auto seg = [&](int i) { return static_cast<Session*>(v.ss[i]); };
    const auto row0 = [&](int i) { return (size_t) v.w.segs[(size_t) i].row0; };
    const auto rows = [&](int i) { return v.w.segs[(size_t) i].rows; };
    HcArgs hca;
    hca.n_embd = (int) n;
    hca.rms_eps = 1e-20f;
    hca.hc_eps = g_.hc_eps;
    hca.sinkhorn_iters = g_.sinkhorn_iters;
    RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = (int) n;
    ra.k = g_.n_used;
    ra.weight_scale = g_.weight_scale;
    std::string err;
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router on this card's stream
    const int32_t* wpos[kMaxSplitCards] = {};
    if (v.n < 1 || v.n > kMaxRows || R < 1 || R > kMaxRows)
        return fail("deepseek41: batch geometry exceeds kMaxRows");
    const bool graphed = use_batch_graphs_ && R >= 1 && R <= m_.batch_rows() && R <= kMaxRows;
    const bool allow_capture = !model::batch_capture_held().load(std::memory_order_relaxed);
    int32_t host_pos[kMaxRows];
    int r0[kMaxRows], nr[kMaxRows];
    for (int i = 0; i < v.n; ++i) {
        r0[i] = (int) row0(i);
        nr[i] = rows(i);
        for (int t = 0; t < nr[i]; ++t) host_pos[r0[i] + t] = (int32_t) (v.reqs[i].pos + t);
    }
    LayerOps* card_segs[kMaxRows];
    int staged_card = -1;
    int taps_waited_card = -1;
    CardBatchGraphs* cur_bg = nullptr;
    CardBatchGraphs::Bucket* cur_bucket = nullptr;
    int cur_key = -1;
    int card_cap_att0 = 0;
    double card_cap_ms0 = 0.0;
    DevMoeStageSpan stage_spans[kDevStageMaxSpans]{};
    int n_stage_spans = 0;
    const auto flush_card_capture = [&]() {
        if (!cur_bg) return;
        if (cur_bg->capture_attempts > card_cap_att0) {
            const double dms = std::max(0.0, cur_bg->capture_ms_total - card_cap_ms0);
            for (int i = 0; i < v.n; ++i) {
                Session* s = seg(i);
                s->window_cold_ = true;
                s->window_capture_ms_ += dms;
            }
        }
        card_cap_att0 = cur_bg->capture_attempts;
        card_cap_ms0 = cur_bg->capture_ms_total;
    };
    const CaptureFlushGuard cap_guard{flush_card_capture};
    const auto run_engram_layer = [&](int il, int c) -> bool { return run_batch_engram_layer(il, c, v, st); };
    const auto run_drafter_stage_tail = [&](int c) -> bool {
        Session* s = seg(v.n - 1);
        const bool crossed = allow_cross_stage && split_ && c != drafter_card_;
        if (crossed) {
            drafter_->after_staging(stream_on(drafter_card_));
            for (int sc = 0; sc < nc_; ++sc)
                if (sc != drafter_card_ && !carry_feature_slots(*s, rows(v.n - 1), sc, drafter_card_)) return false;
            kernels::pdl_state().plain = 1;
        }
        const bool local_stage =
            c == drafter_card_ && (allow_cross_stage || all_taps_on_drafter() || s->feat_p2p_gathered_);
        if (local_stage || crossed) {
            ToCard dc(*this, drafter_card_);
            kernels::PdlScope pdl_stage(false);
            std::string se;
            DS_CUDA(cudaEventRecord(s->feat_ev_on(drafter_card_), stream_));
            s->staged_ = drafter_->stage(s->dwin_, v.reqs[v.n - 1].pos, rows(v.n - 1), s->dfeat_on(drafter_card_),
                                         s->feat_ev_on(drafter_card_), se);
            if (!se.empty()) return fail(se);
        }
        return true;
    };
    const auto enter_card = [&](int c) -> bool {
        if (staged_card == c) return true;
        flush_card_capture();
        if (allow_cross_stage && split_) {
            for (int i = 1; i < v.n; ++i)
                DS_CUDA(cudaStreamWaitEvent(stream_, seg(i)->stage_ev_on(c), 0));
        }
        for (int i = 0; i < v.n; ++i) card_segs[i] = seg(i)->op_[(size_t) c].get();
        op_[(size_t) c]->begin_token(v.reqs[0].pos, R);
        pred_tier_ = nullptr;
        n_stage_spans = 0;
        taps_waited_card = -1;
        if (graphed) {
            if (!op_[(size_t) c]->stage_batch_attn(v.n, card_segs, r0, nr, host_pos, R, st, err_)) return false;
            op_[(size_t) c]->prepare_dev_moe_window(st);
            prepare_pred_window(c, st);
            cur_bg = bgraphs_[(size_t) c].get();
            card_cap_att0 = cur_bg->capture_attempts;
            card_cap_ms0 = cur_bg->capture_ms_total;
            cur_key = batch_graph_key(R, lossy_ != nullptr);
            cur_bucket = allow_capture ? &cur_bg->touch_bucket(cur_key, stream_) : cur_bg->find_bucket(cur_key);
            const int c_lo = std::max(il_lo, m_.split_at(c));
            const int c_hi = std::min(il_hi, m_.split_end(c));
            n_stage_spans = plan_dev_moe_stage_spans(
                c_lo, c_hi, op_[(size_t) c]->dev_moe_stage_ready() && cur_bucket != nullptr,
                [&](int il) { return op_[(size_t) c]->attn_layer_capturable(il); },
                [&](int il) { return op_[(size_t) c]->dev_moe_eligible(il, R); },
                [&](int il) { return engram_at(il); }, stage_spans, kDevStageMaxSpans);
            if (n_stage_spans > 0 && drafter_ && feat_first_on_[(size_t) c] >= 0 && rows_[(size_t) c] &&
                rows_[(size_t) c]->d_tap_dst) {
                if (c == drafter_card_) {
                    drafter_->after_staging(stream_);
                } else if (split_) {
                    if (allow_cross_stage) drafter_->after_staging(stream_);
                    for (int i = 0; i < v.n; ++i)
                        DS_CUDA(cudaStreamWaitEvent(stream_, seg(i)->feat_xfer_ev_on(drafter_card_), 0));
                }
                taps_waited_card = c;
                float* tap_ptrs[kMaxRows] = {};
                const size_t ff = (size_t) drafter_->feature_floats();
                for (int i = 0; i < v.n; ++i) {
                    float* base = seg(i)->dfeat_on(c);
                    for (int t = 0; t < nr[i]; ++t) tap_ptrs[r0[i] + t] = base ? base + (size_t) t * ff : nullptr;
                }
                kernels::pdl_state().plain = 1;
                static_assert(kMaxRows * sizeof(float*) / 4 <= (size_t) kPutWords, "tap pointers fit one put_words");
                put_words(tap_ptrs, rows_[(size_t) c]->d_tap_dst, (int) ((size_t) R * sizeof(float*) / 4), st);
            }
            kernels::pdl_state().plain = 1;
        }
        staged_card = c;
        return true;
    };
    kernels::PdlScope pdl(!pdl_force_off_, /*first_plain=*/true);
    for (int il = il_lo; il < il_hi; ++il) {
        const bool expand = il > 0 && !is_cut(il);   // the previous layer's expansion into x_, on its own card
        if (allow_cross_stage && is_cut(il)) {   // previous card's part ends here: last expansion, hand-off, taps
            const int dst_card = m_.card_of(il);
            const int src_card = dst_card - 1;
            hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
            if (!hand_off_rows_batch(src_card, v)) return false;
            if (drafter_ && drafter_card_ == dst_card) drafter_->after_staging(stream_on(dst_card));
            set_card(dst_card);
            st = stream_;
            if (lossy_) lossy_->publish_held(stream_);
            if (drafter_ && drafter_card_ == dst_card)
                for (int sc = 0; sc < dst_card; ++sc)
                    for (int i = 0; i < v.n; ++i)
                        if (!carry_feature_slots(*seg(i), rows(i), sc, dst_card)) return false;
            kernels::pdl_state().plain = 1;
        }
        const size_t card = m_.card_of(il);   // the follower sessions' rows on the card that runs this layer
        if (!enter_card((int) card)) return false;
        const bool has_engram = engram_at(il);
        bool pre_engram_done = false;
        if (graphed && n_stage_spans > 0) {
            const DevMoeStageSpan* span = nullptr;
            for (int si = 0; si < n_stage_spans; ++si) {
                if (stage_spans[si].lo == il) {
                    span = &stage_spans[si];
                    break;
                }
            }
            if (span != nullptr) {
                if (has_engram) {
                    if (expand) hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
                    if (!run_engram_layer(il, (int) card)) return false;
                    pre_engram_done = true;
                }
                const bool first_with_prev_tail = expand && !has_engram;
                const CardBatchGraphs::StageLaunchStatus sst = run_batch_stage_span(
                    span->lo, span->hi, R, first_with_prev_tail, hca, ra, *cur_bg, cur_bucket, cur_key, allow_capture,
                    /*allow_external_evict=*/allow_cross_stage);
                if (sst == CardBatchGraphs::StageLaunchStatus::Error) return false;
                if (sst == CardBatchGraphs::StageLaunchStatus::Launched) {
                    if (drafter_) {
                        if (feat_last_on_[(size_t) card] >= span->lo && feat_last_on_[(size_t) card] < span->hi) {
                            for (int i = 0; i < v.n; ++i) {
                                Session* s = seg(i);
                                DS_CUDA(cudaEventRecord(s->feat_ev_on((int) card), stream_));
                                s->feat_ev_ready_[(size_t) card] = true;
                            }
                        }
                        if (feat_last_ >= span->lo && feat_last_ < span->hi) {
                            if (!run_drafter_stage_tail((int) card)) return false;
                        }
                    }
                    il = span->hi - 1;
                    continue;
                }
            }
        }
        const bool has_tap = drafter_ && (il == feat_first_on_[(size_t) card] || drafter_->feature_slot(il) >= 0);
        const bool fuse_prev_tail = graphed && expand && !has_engram && !has_tap;
        if (!pre_engram_done) {
            if (expand && !fuse_prev_tail) hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
            if (has_engram && !run_engram_layer(il, (int) card)) return false;
        }
        if (drafter_) {
            // the batch's first taps on this card's rows wait for the last staging to have read them, and for the
            // last window's taps to have crossed the cut
            if (il == feat_first_on_[(size_t) card] && taps_waited_card != (int) card) {
                if (card == (size_t) drafter_card_) {
                    drafter_->after_staging(stream_);
                    kernels::pdl_state().plain = 1;
                } else if (split_) {
                    if (allow_cross_stage) drafter_->after_staging(stream_);
                    for (int i = 0; i < v.n; ++i)
                        DS_CUDA(cudaStreamWaitEvent(stream_, seg(i)->feat_xfer_ev_on(drafter_card_), 0));
                    kernels::pdl_state().plain = 1;
                }
            }
            if (const int slot = drafter_->feature_slot(il); slot >= 0) {
                for (int i = 0; i < v.n; ++i)
                    dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, seg(i)->dfeat_on((int) card) + (size_t) slot * n, drafter_->feature_floats(), st);
                if (il == feat_last_on_[(size_t) card]) {
                    for (int i = 0; i < v.n; ++i) {
                        Session* s = seg(i);
                        DS_CUDA(cudaEventRecord(s->feat_ev_on((int) card), stream_));
                        s->feat_ev_ready_[(size_t) card] = true;
                    }
                }
            }
        }
        const bool dev_moe = graphed && ops_->dev_moe_eligible(il, R);
        if (graphed) {
            if (!run_batch_layer_graphed(il, R, v, card_segs, r0, nr, fuse_prev_tail, dev_moe, hca, ra, *cur_bg,
                                         cur_bucket, cur_key, allow_capture, /*allow_external_evict=*/allow_cross_stage))
                return false;
        } else {
            const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
            float* coef_f = coef_f_[il & 1];
            DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
            if (pre_prev) {
                hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, cur_, normed_, st);
            } else {
                if (engram_at(0))
                    for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
                rms_norm(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, st);
            }
            {
                const kernels::PdlScope pdl_off(false);
                DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
                if (!pre_prev && !need_x0()) broadcast_streams(cur_, x_, R, (int) n, mix_st_);
                run_hc_mixes(x_, il, "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight", R, hca,
                             coef_a_, mix_st_);
                DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
            }
            if (!wpos[card]) wpos[card] = op_[card]->window_positions(host_pos, R, st);
            if (!op_[card]->attention_rows(il, v.n, card_segs, r0, nr, R, wpos[card], normed_, attn_out_, st, err_))
                return false;
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
            kernels::pdl_state().plain = 1;
            hc_post_pre_rms_norm(attn_out_, x_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps,
                                 x2_, cur_, normed_, st);
            {
                const kernels::PdlScope pdl_off(false);
                DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
                DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
                run_hc_mixes(x2_, il, "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight", R, hca, coef_f,
                             mix_st_);
                DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
            }
            {
                const kernels::PdlScope pdl_off(false);
                DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
                DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
                ops_->stage_rows(R, normed_, row_st_);
                DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
            }
            if (lossy_) {   // the lossy routing flags: the experts the GPUs hold, as a solo window routes
                ra.held = lossy_->held_tabs(il);
                ra.prior = lossy_->route_prior();
            }
            run_router(il, normed_, wf(il, "exp_probs_b.bias"), R, ra, st);
            if (lossy_ && lossy_->route_tail_skip() > 0)
                kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                         lossy_->route_counts(), st);
            DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
            kernels::pdl_state().plain = 1;
            ops_->stage_ids(R, ids_, st, rw_);
            if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_)) return false;
        }
        if (drafter_ && il == feat_last_) {
            if (!run_drafter_stage_tail((int) card)) return false;
        }
        if (dev_moe) {
            if (!ops_->finish_dev_moe_layer(il, R, rw_, ffn_sum_, sh_out_, st, err_)) return false;
        } else {
            if (!ops_->routed_shared_window(il, R, rw_, ffn_sum_, sh_out_, st, err_)) return false;
        }
        if (!graphed) {
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
            kernels::pdl_state().plain = 1;
        }
    }
    return true;
}

bool Session::compute_batch_use_vhead(const model::BatchView& v, int R) const {
    const int n = (int) g_.n_embd;
    VheadBatchSlot slots[kMaxRows];
    const int ns = std::min(v.n, kMaxRows);
    for (int i = 0; i < ns; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        slots[i] = {v.head[i], v.head[i] > 0 && s->can_use_vhead(v.head[i], v.reqs[i].logits != nullptr)};
    }
    const DevTensor* head = m_.tensor("output.weight");
    return v.n <= kMaxRows &&
           vhead_batch_eligible(m_.head_is_q80p() || m_.vhead_proxy() != nullptr, m_.vhead_ws() != nullptr,
                                q8_ != nullptr,
                                head && vhead_supported(head->type, m_.head_is_q80p(), n, g_.n_vocab, R), slots, ns);
}

bool Session::run_batch_head_body(int R, bool use_vhead, void* st, bool q8_ready) {
    const DevTensor* head = m_.tensor("output.weight");
    if (!head || !head->ptr) return fail("deepseek41: missing output.weight");
    const int n = (int) g_.n_embd;
    if (use_vhead) {
        if (!q8_ready) kernels::native_quantize_q8_1(normed_, q8_, n, R, st);
        vhead_run(head->type, m_.head_is_q80p(), m_.vhead_proxy(), head->ptr, q8_, blogits_, n, g_.n_vocab, R,
                  m_.vhead_ws(), st);
    } else if (q8_ready) {
        if (m_.head_is_q80p()) kernels::q80p_mmvq(head->ptr, q8_, blogits_, n, g_.n_vocab, R, st);
        else ds41_dense_proj(head->type, head->ptr, q8_, blogits_, n, g_.n_vocab, R, st);
    } else {
        head_exact_f32(*head, m_.head_is_q80p(), normed_, q8_, blogits_, n, g_.n_vocab, R, st);
    }
    return true;
}

bool Session::run_batch_head(const model::BatchView& v, int R, void* st) {
    batch_vhead_topp_sessions_.clear();
    const bool use_vhead = compute_batch_use_vhead(v, R);
    batch_head_approx_ = use_vhead;
    return run_batch_head_body(R, use_vhead, st);
}

bool Session::run_batch_final_head(const model::BatchView& v, int R, bool allow_external_evict) {
    batch_vhead_topp_sessions_.clear();
    const size_t n = (size_t) g_.n_embd;
    bool any_dfly = false;
    for (int i = 0; i < v.n; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        if (s->dfly_ && s->dfly_hid_) {
            any_dfly = true;
            break;
        }
    }
    const bool use_vhead = compute_batch_use_vhead(v, R);
    batch_head_approx_ = use_vhead;
    if (use_batch_graphs_ && !any_dfly && R >= 1 && R <= m_.batch_rows() && R <= kMaxRows) {
        CardBatchGraphs& bg = *bgraphs_[(size_t) head_];
        const int att0 = bg.capture_attempts;
        const double ms0 = bg.capture_ms_total;
        const bool ok = run_batch_final_head_graphed(R, use_vhead, allow_external_evict);
        if (bg.capture_attempts > att0) {
            const double dms = std::max(0.0, bg.capture_ms_total - ms0);
            for (int i = 0; i < v.n; ++i) {
                auto* s = static_cast<Session*>(v.ss[i]);
                s->window_cold_ = true;
                s->window_capture_ms_ += dms;
            }
        }
        return ok;
    }
    void* st = stream_;
    kernels::PdlScope pdl(!pdl_force_off_, /*first_plain=*/true);
    const bool fuse_q8 = q8_ != nullptr && (n % 32) == 0;
    hc_post_pre_rms_norm_fused(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef,
                               (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, nullptr,
                               nullptr, normed_, HcNormSinks{fuse_q8 ? q8_ : nullptr, nullptr, nullptr},
                               HcPostDevWsum{}, st);
    if (any_dfly) {
        for (int i = 0; i < v.n; ++i) {
            Session* s = static_cast<Session*>(v.ss[i]);
            if (s->dfly_ && s->dfly_hid_) {
                const int nr = v.w.segs[(size_t) i].rows;
                const size_t r0 = (size_t) v.w.segs[(size_t) i].row0;
                DS_CUDA(cudaMemcpyAsync(s->dfly_hid_, normed_ + r0 * n, (size_t) nr * n * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_));
                s->dfly_tap_pos0_ = v.reqs[i].pos;
                s->dfly_tap_n_ = nr;
                kernels::pdl_state().plain = 1;
            }
        }
    }
    return run_batch_head_body(R, use_vhead, st, fuse_q8);
}

// A batch window's layers and head on this session's scratch: every row through the mixes, norms, router, experts and
// head; each segment's attention through its own session's layer ops (its caches, ring and compressor state, the same
// calls as its solo window of that many rows), its Engram rows and drafter rows into its own buffers.
bool Session::batch_layers(const model::BatchView& v) {
    const int R = v.w.rows;
    set_card(0);
    if (!batch_layers_range(v, 0, g_.n_layers, /*allow_cross_stage=*/true)) return false;
    if (!run_batch_final_head(v, R, /*allow_external_evict=*/true)) return false;
    for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
    return true;   // the leader stays on the head card, where its take and draw are served from
}

// When entering the drafter's split-pipeline stage (e.g. Stage 2 on a 3-stage split), all upstream stages have
// already finished writing their target-layer taps and recorded `feat_ev_on(c)`. Queue each session's remote P2P
// tap copies asynchronously onto `drafter_->stream()` right at stage entry so DMA overlaps this stage's layer
// compute, allowing `drafter_->stage()` at `feat_last_` and `flush_features()` to run with zero serial P2P stall.
bool Session::overlap_remote_tap_gather(int stage, const model::BatchView& v) {
    if (!split_ || !drafter_ || stage != drafter_card_ || !can_p2p_all_taps()) return true;
    TapSpan spans[16];
    const size_t n_spans = coalesce_tap_spans(
        feat_layers_.data(), feat_layers_.size(), [this](int il) { return m_.card_of(il); }, spans, 16);
    if (n_spans > 16 || !can_overlap_remote_tap_gather(stage, drafter_card_, spans, n_spans)) return true;

    const int dst_card = drafter_card_;
    const int dst_dev = cs_[(size_t) dst_card].dev;
    const auto dst_st = static_cast<cudaStream_t>(drafter_->stream());
    const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
    core::OnDevice here(dst_dev);

    for (int i = 0; i < v.n; ++i) {
        auto* s = static_cast<Session*>(v.ss[i]);
        const int nr = v.w.segs[(size_t) i].rows;
        if (!s || !s->drafter_ || nr <= 0) continue;
        bool all_remote_ready = true;
        for (size_t sp = 0; sp < n_spans; ++sp) {
            const int sc = spans[sp].card;
            if (sc != dst_card && !s->feat_ev_ready_[(size_t) sc]) {
                all_remote_ready = false;
                break;
            }
        }
        if (!all_remote_ready) continue;
        bool waited[kMaxSplitCards] = {};
        for (size_t sp = 0; sp < n_spans; ++sp) {
            const int sc = spans[sp].card;
            if (sc == dst_card || waited[(size_t) sc]) continue;
            waited[(size_t) sc] = true;
            if (cudaStreamWaitEvent(dst_st, s->feat_ev_on(sc), 0) != cudaSuccess)
                return fail("deepseek41: cannot order overlapped remote feature gather");
        }
        float* dst_base = s->dfeat_on(dst_card);
        for (size_t sp = 0; sp < n_spans; ++sp) {
            const TapSpan& ts = spans[sp];
            if (ts.card == dst_card) continue;
            const int src_dev = cs_[(size_t) ts.card].dev;
            const float* src_base = s->dfeat_on(ts.card);
            const size_t bytes = ts.count * n * sizeof(float);
            const bool same_dev = (src_dev == dst_dev);
            for (int r = 0; r < nr; ++r) {
                const size_t off = (size_t) r * ff + ts.slot0 * n;
                const cudaError_t ce =
                    same_dev ? cudaMemcpyAsync(dst_base + off, src_base + off, bytes, cudaMemcpyDeviceToDevice, dst_st)
                             : cudaMemcpyPeerAsync(dst_base + off, dst_dev, src_base + off, src_dev, bytes, dst_st);
                if (ce != cudaSuccess) return fail("deepseek41: cannot P2P-copy overlapped drafter features");
            }
        }
        if (cudaEventRecord(s->feat_xfer_ev_on(dst_card), dst_st) != cudaSuccess)
            return fail("deepseek41: cannot record overlapped feature transfer event");
        s->feat_p2p_gathered_ = true;
    }
    return true;
}

// Split-pipeline stage `stage` (`0 .. nc_ - 1`): hand-off in (for stage > 0), this card's layers,
// hand-off out (for stage < nc_ - 1) or final head + output_norm (for stage == head_), and this card's tier pump.
bool Session::batch_layers_stage(int stage, const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    const int il_lo = m_.split_at(stage);
    const int il_hi = m_.split_end(stage);
    set_card(stage);
    if (stage > 0 && !hand_off_in_batch(stage - 1, v, v.handoff_slot)) return false;
    if (!overlap_remote_tap_gather(stage, v)) return false;
    if (!batch_layers_range(v, il_lo, il_hi, /*allow_cross_stage=*/false)) return false;
    void* st = stream_;
    if (stage < nc_ - 1) {
        hc_post(ffn_sum_, x2_, coef_f_[(il_hi - 1) & 1], kHcCoef, R, (int) n, x_, st);
        if (!hand_off_out_batch(stage, v, v.handoff_slot)) return false;
        op_[(size_t) stage]->end_window();
        return true;
    }
    if (!run_batch_final_head(v, R, /*allow_external_evict=*/false)) return false;
    op_[(size_t) head_]->end_window();
    return true;   // the leader stays on the head card, where its take and draw are served from
}

}  // namespace basalt::models::deepseek41
