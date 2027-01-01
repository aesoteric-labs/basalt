// src/models/deepseek41/session_batch_graphs.cpp - Whole-stage and per-layer/final-head CUDA graph capture/replay for
// batch decode, plus lossless pre-attention speculative decode expert prefetch.
#include "models/deepseek41/session_internal.hpp"

#include "basalt/kernels/wait_abort.hpp"

#include <atomic>

namespace basalt::models::deepseek41 {

void Session::prepare_pred_window(int card, void* st) {
    pred_tier_ = nullptr;
    if (!fused_ || card < 0 || card >= nc_ || !op_[(size_t) card] || !rows_[(size_t) card]) return;
    WindowRows& wr = *rows_[(size_t) card];
    if (!wr.d_pred_status || !wr.d_pred_gen || !wr.d_pred_ids_host || wr.pred_nl_card <= 0) return;
    std::string err;
    core::ExpertTier* t = op_[(size_t) card]->expert_tier(err);
    if (!t || !t->dev_ptab_ready() || !t->has_ram_experts() || !t->peers().empty() || t->frozen()) return;
    wr.pred_gen = dev_moe_next_gen(wr.pred_gen);
    kernels::pdl_state().plain = 1;
    put_words(&wr.pred_gen, wr.d_pred_gen, 1, st);
    kernels::pdl_state().plain = 1;
    pred_tier_ = t;
}

bool Session::can_capture_pred(int il, int R) const {
    if (!fused_ || !pred_tier_ || !rows_[(size_t) card_]) return false;
    const WindowRows& wr = *rows_[(size_t) card_];
    if (il < wr.pred_il_lo || il >= wr.pred_il_lo + wr.pred_nl_card) return false;
    const bool pred_ready = wr.pred_rlogits != nullptr && wr.pred_ids != nullptr && wr.pred_rw != nullptr &&
                            wr.d_pred_gen != nullptr && wr.d_pred_status != nullptr && wr.d_pred_ids_host != nullptr;
    return dev_moe_pred_eligible((int) g_.n_embd, g_.n_expert, g_.n_used, R, m_.batch_rows(), pred_ready,
                                 pred_tier_->dev_ptab_ready(), pred_tier_->has_ram_experts(),
                                 !pred_tier_->peers().empty(), pred_tier_->frozen());
}

bool Session::enqueue_pred_router(int il, int R, void* st) {
    (void) st;
    const WindowRows& wr = *rows_[(size_t) card_];
    const int li = il - wr.pred_il_lo;
    const int tl = il - m_.tier_lo(card_);
    const uint64_t* d_ptab_layer = pred_tier_->dev_ptab(tl);
    if (!d_ptab_layer) return true;
    const size_t n = (size_t) g_.n_embd;
    DS_CUDA(cudaEventRecord(pred_ev_[0], stream_));
    DS_CUDA(cudaStreamWaitEvent(row_st_, pred_ev_[0], 0));
    {
        // Plain launches on `row_st_` keep lookahead completely outside `stream_`'s PDL chain and avoid cross-stream
        // PDL ordering hazards; `moe_out_` is unused while `fused_` is true.
        kernels::PdlScope pdl_off(false);
        rms_norm(cur_, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps, moe_out_, row_st_);
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        ra.fuse_cnt = wr.pred_router_cnt;
        if (lossy_) {
            ra.held = lossy_->held_tabs(il);
            ra.prior = lossy_->route_prior();
        }
        const DevTensor* g = m_.tensor(il, "ffn_gate_inp.weight");
        if (g && g->type == 30)
            kernels::router_bf16(moe_out_, (const uint16_t*) g->ptr, wf(il, "exp_probs_b.bias"), R, ra,
                                 wr.pred_rlogits, wr.pred_ids, wr.pred_rw, row_st_);
        else
            router(moe_out_, g ? (const float*) g->ptr : nullptr, wf(il, "exp_probs_b.bias"), R, ra,
                   wr.pred_rlogits, wr.pred_ids, wr.pred_rw, row_st_);
        launch_ds41_pred_filter(wr.pred_ids, R * g_.n_used, d_ptab_layer, g_.n_expert,
                                wr.d_pred_ids_host + (size_t) li * (size_t) kDevPredMaxMisses, kDevPredMaxMisses,
                                wr.d_pred_gen, wr.d_pred_status + (size_t) li * (size_t) kDevStatusStride, row_st_,
                                wr.pred_rw);
    }
    DS_CUDA(cudaEventRecord(pred_ev_[1], row_st_));
    return true;
}

void Session::poll_and_prefetch_layer(int il) {
    if (!pred_tier_ || !rows_[(size_t) card_]) return;
    const int tl = il - m_.tier_lo(card_);
    if (!pred_tier_->prefetch_eligible(tl)) return;
    const WindowRows& wr = *rows_[(size_t) card_];
    const int li = il - wr.pred_il_lo;
    if (li < 0 || li >= wr.pred_nl_card || !wr.h_pred_status || !wr.h_pred_ids) return;
    (void) cudaStreamQuery(stream_);
    const uint32_t gen = wr.pred_gen;
    const volatile uint64_t* slot = wr.h_pred_status + (size_t) li * (size_t) kDevStatusStride;
    uint64_t word = 0;
    bool ready = false;
    {
        constexpr int kSpins = 1 << 20;
        core::window_sync::HostSpin spin;
        for (int s = 0; s < kSpins; ++s) {
            word = *slot;
            if (dev_moe_status_gen(word) == gen) {
                std::atomic_thread_fence(std::memory_order_acquire);
                ready = true;
                break;
            }
            platform::cpu_relax();
        }
    }
    if (!ready) return;
    const int n_pred = (int) dev_moe_status_misses(word);
    if (n_pred > 0)
        (void) pred_tier_->prefetch_predicted(tl, wr.h_pred_ids + (size_t) li * (size_t) kDevPredMaxMisses, n_pred);
}

bool Session::enqueue_batch_pre_attn(int il, int R, bool with_prev_tail, bool do_pred, int tap_slot,
                                     const HcArgs& hca, bool prev_deferred_wsum, bool fuse_attn_q8) {
    const size_t n = (size_t) g_.n_embd;
    void* st = stream_;
    const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
    void* attn_q8 = (fuse_attn_q8 && (n % 32) == 0) ? ops_->attn_input_q8_buf() : nullptr;
    if (with_prev_tail && pre_prev) {
        HcPostDevWsum wsum{};
        if (prev_deferred_wsum) {
            const float* ex_rows = nullptr;
            const int32_t* d_n_misses = nullptr;
            if (ops_->dev_moe_wsum_views(ex_rows, d_n_misses)) {
                wsum.ex_rows = ex_rows;
                wsum.w = rw_;
                wsum.ids = ids_;
                wsum.d_n_misses = d_n_misses;
                wsum.add = sh_out_;
                wsum.n_rows = g_.n_used;
            }
        }
        hc_post_pre_rms_norm_fused(ffn_sum_, x2_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps,
                                   x_, cur_, normed_, HcNormSinks{attn_q8, nullptr, nullptr}, wsum, st);
        DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
    } else {
        if (with_prev_tail) hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
        DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
        if (pre_prev) {
            hc_pre_rms_norm_q8(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, cur_, normed_,
                               attn_q8, st);
        } else {
            if (engram_at(0))
                for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
            rms_norm_rows_q8(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, attn_q8, st);
        }
    }
    if (do_pred && !enqueue_pred_router(il, R, st)) return false;
    {
        const kernels::PdlScope pdl_off(false);
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
        if (!pre_prev && !need_x0()) broadcast_streams(cur_, x_, R, (int) n, mix_st_);
        run_hc_mixes(x_, il, "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight", R, hca, coef_a_,
                     mix_st_);
        if (tap_slot >= 0 && rows_[(size_t) card_] && rows_[(size_t) card_]->d_tap_dst) {
            dspark_hc_mean_dev(x_, rows_[(size_t) card_]->d_tap_dst, tap_slot * (int) n, R, (int) n, mix_st_);
        }
        DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
    }
    return true;
}

bool Session::enqueue_batch_post_attn_ffn(int il, int R, bool dev_moe, bool stage_mode, const HcArgs& hca,
                                          const RouterArgs& ra_in, bool defer_wsum) {
    const size_t n = (size_t) g_.n_embd;
    void* st = stream_;
    float* coef_f = coef_f_[il & 1];
    void* sh_q1 = (n % 32) == 0 ? ops_->shared_input_q8_buf() : nullptr;
    float* ex_f32 = ops_->expert_input_f32_buf();
    float* ex_host = ops_->expert_input_host_buf();
    const bool fuse_stage_all = (ex_f32 != nullptr && ex_host != nullptr) && (stage_mode || R <= 8);
    const HcNormSinks sinks{sh_q1, fuse_stage_all ? ex_f32 : nullptr, fuse_stage_all ? ex_host : nullptr};
    hc_post_pre_rms_norm_fused(attn_out_, x_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps, x2_,
                               cur_, normed_, sinks, HcPostDevWsum{}, st);
    {
        const kernels::PdlScope pdl_off(false);
        DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
        run_hc_mixes(x2_, il, "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight", R, hca, coef_f, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
    }
    if (!fuse_stage_all) {
        const kernels::PdlScope pdl_off(false);
        DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
        DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
        if (stage_mode) ops_->stage_rows_mapped(R, normed_, row_st_);
        else ops_->stage_rows(R, normed_, row_st_);
        DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
    }
    RouterArgs ra = ra_in;
    if (lossy_) {
        ra.held = lossy_->held_tabs(il);
        ra.prior = lossy_->route_prior();
    }
    run_router(il, normed_, wf(il, "exp_probs_b.bias"), R, ra, st);
    if (lossy_ && lossy_->route_tail_skip() > 0)
        kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                 lossy_->route_counts(), st);
    if (!fuse_stage_all) DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
    kernels::pdl_state().plain = 1;
    const bool sh_q8_ready = sh_q1 != nullptr;
    if (dev_moe) {
        const bool ok = stage_mode ? ops_->enqueue_dev_moe_stage_layer(il, R, normed_, ids_, rw_, sh_out_, ffn_sum_, st,
                                                                       err_, sh_q8_ready, defer_wsum, cur_)
                                   : ops_->enqueue_dev_moe_graph(il, R, normed_, ids_, rw_, sh_out_, ffn_sum_, st, err_,
                                                                 sh_q8_ready, defer_wsum, cur_);
        if (!ok) return false;
    } else {
        ops_->stage_ids(R, ids_, st, rw_);
        if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_, sh_q8_ready)) return false;
    }
    // Join mix_st_ after FFN kernels so hc_mixes(ffn) overlaps router, shared expert, and device-side routed MoE
    // while keeping every forked child stream cleanly rejoined before miss handoff / cudaStreamEndCapture.
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
    if (dev_moe && stage_mode) ops_->enqueue_dev_moe_stage_wait(il, st);
    return true;
}

bool Session::enqueue_batch_layer_full(int il, int R, bool with_prev_tail, bool dev_moe, bool stage_mode, bool do_pred,
                                       int tap_slot, const HcArgs& hca, const RouterArgs& ra, bool prev_deferred_wsum,
                                       bool defer_wsum) {
    const bool fuse_attn_q8 = (g_.n_embd % 32) == 0 && ops_->attn_input_q8_buf() != nullptr;
    if (!enqueue_batch_pre_attn(il, R, with_prev_tail, do_pred, tap_slot, hca, prev_deferred_wsum, fuse_attn_q8))
        return false;
    if (!ops_->attention_rows_full_graph(il, R, normed_, attn_out_, stream_, err_, fuse_attn_q8)) return false;
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
    if (do_pred) DS_CUDA(cudaStreamWaitEvent(stream_, pred_ev_[1], 0));
    kernels::pdl_state().plain = 1;
    return enqueue_batch_post_attn_ffn(il, R, dev_moe, stage_mode, hca, ra, defer_wsum);
}

bool Session::enqueue_batch_layer_pre(int il, int R, bool with_prev_tail, bool do_pred, const HcArgs& hca) {
    const bool fuse_attn_q8 = (g_.n_embd % 32) == 0 && ops_->attn_input_q8_buf() != nullptr;
    if (!enqueue_batch_pre_attn(il, R, with_prev_tail, do_pred, /*tap_slot=*/-1, hca, false, fuse_attn_q8))
        return false;
    if (!ops_->attention_rows_pre_graph(il, R, normed_, stream_, err_, fuse_attn_q8)) return false;
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
    if (do_pred) DS_CUDA(cudaStreamWaitEvent(stream_, pred_ev_[1], 0));
    return true;
}

bool Session::enqueue_batch_layer_post(int il, int R, bool dev_moe, const HcArgs& hca, const RouterArgs& ra) {
    if (!ops_->attention_rows_post_graph(il, R, attn_out_, stream_, err_)) return false;
    return enqueue_batch_post_attn_ffn(il, R, dev_moe, /*stage_mode=*/false, hca, ra);
}

CardBatchGraphs::StageLaunchStatus Session::run_batch_stage_span(int s_lo, int s_hi, int R, bool first_with_prev_tail,
                                                                 const HcArgs& hca, const RouterArgs& ra,
                                                                 CardBatchGraphs& bg, CardBatchGraphs::Bucket* bucket,
                                                                 int key, bool allow_capture,
                                                                 bool allow_external_evict) {
    if (const unsigned long long ac = kernels::wait_abort_code(); ac != 0) {
        err_ = "deepseek41: a device wait timed out in an earlier window (" + kernels::wait_abort_text(ac) + ")";
        return CardBatchGraphs::StageLaunchStatus::Error;
    }
    if (!bucket || !ops_->dev_moe_stage_ready()) return CardBatchGraphs::StageLaunchStatus::FallbackPerLayer;
    bool any_pred = false;
    for (int il = s_lo; il < s_hi; ++il) {
        if (can_capture_pred(il, R)) {
            any_pred = true;
            break;
        }
    }
    const bool with_drafter = drafter_ != nullptr;
    CardBatchGraphs::StageSlot* ss =
        bg.find_or_alloc_stage(*bucket, s_lo, s_hi, first_with_prev_tail, any_pred, with_drafter, stream_);
    if (!ss) return CardBatchGraphs::StageLaunchStatus::FallbackPerLayer;
    const auto evict_external = [&]() -> bool {
        if (!allow_external_evict) return false;
        return m_.solo_graph_owner().clear([](Session* prev) { prev->release_solo_graphs(); });
    };
    const CardBatchGraphs::StageLaunchStatus st = bg.capture_and_launch_stage(
        *ss, key, stream_, allow_capture, err_,
        [&]() {
            for (int il = s_lo; il < s_hi; ++il) {
                const bool wpt = (il == s_lo) ? first_with_prev_tail : true;
                const bool lp = any_pred && can_capture_pred(il, R);
                const int tap_slot = with_drafter ? drafter_->feature_slot(il) : -1;
                const bool prev_deferred = (il > s_lo);
                const bool defer_wsum = (il + 1 < s_hi);
                if (!enqueue_batch_layer_full(il, R, wpt, /*dev_moe=*/true, /*stage_mode=*/true, lp, tap_slot, hca, ra,
                                              prev_deferred, defer_wsum))
                    return false;
            }
            return true;
        },
        evict_external);
    kernels::pdl_state().plain = 1;
    if (st != CardBatchGraphs::StageLaunchStatus::Launched) return st;
    LayerOps::DevMoeStagePred pred{};
    const LayerOps::DevMoeStagePred* pred_ptr = nullptr;
    if (any_pred && pred_tier_ && rows_[(size_t) card_]) {
        const WindowRows& wr = *rows_[(size_t) card_];
        pred.tier = pred_tier_;
        pred.h_status = wr.h_pred_status;
        pred.h_ids = wr.h_pred_ids;
        pred.gen = wr.pred_gen;
        pred.il_lo = wr.pred_il_lo;
        pred.nl_card = wr.pred_nl_card;
        pred_ptr = &pred;
    }
    if (!ops_->serve_dev_moe_stage(s_lo, s_hi, R, rw_, ffn_sum_, sh_out_, stream_, pred_ptr, err_))
        return CardBatchGraphs::StageLaunchStatus::Error;
    kernels::pdl_state().plain = 1;
    return CardBatchGraphs::StageLaunchStatus::Launched;
}

bool Session::run_batch_layer_graphed(int il, int R, const model::BatchView& v, LayerOps* const* segs, const int* r0,
                                      const int* nr, bool with_prev_tail, bool dev_moe, const HcArgs& hca,
                                      const RouterArgs& ra, CardBatchGraphs& bg, CardBatchGraphs::Bucket* bucket,
                                      int key, bool allow_capture, bool allow_external_evict) {
    const int li = il - bg.il_lo;
    if (li < 0 || li >= bg.nl_card) {
        return fail("deepseek41: batch graph layer " + std::to_string(il) + " out of card range");
    }
    const bool capturable = ops_->attn_layer_capturable(il);
    const bool do_pred = can_capture_pred(il, R);
    if (!bucket) {
        // !allow_capture cache miss: run eagerly without touching or evicting warm LRU buckets.
        kernels::PdlScope pdl(!bg.pdl_force_off && kernels::pdl_requested(), /*first_plain=*/true);
        if (capturable) {
            if (!enqueue_batch_layer_full(il, R, with_prev_tail, dev_moe, /*stage_mode=*/false, do_pred, /*tap_slot=*/-1,
                                          hca, ra))
                return false;
            kernels::pdl_state().plain = 1;
            if (do_pred) poll_and_prefetch_layer(il);
            return true;
        }
        if (!enqueue_batch_layer_pre(il, R, with_prev_tail, do_pred, hca)) return false;
        kernels::pdl_state().plain = 1;
        if (do_pred) poll_and_prefetch_layer(il);
        if (!ops_->attention_rows_mid_eager(il, v.n, segs, r0, nr, R, normed_, stream_, err_)) return false;
        if (!enqueue_batch_layer_post(il, R, dev_moe, hca, ra)) return false;
        kernels::pdl_state().plain = 1;
        return true;
    }
    const auto evict_external = [&]() -> bool {
        if (!allow_external_evict) return false;
        return m_.solo_graph_owner().clear([](Session* prev) { prev->release_solo_graphs(); });
    };
    CardBatchGraphs::LayerSlot& ls = bucket->layers[(size_t) li];
    if (ls.part[0] && ls.with_prev_tail != with_prev_tail) bg.reset_layer_part(*bucket, li, 0, stream_);
    ls.with_prev_tail = with_prev_tail;

    if (capturable) {
        const bool ok = bg.run_slot(
            ls.part[0], ls.oom_skip[0], key, stream_, allow_capture, err_,
            [&]() {
                return enqueue_batch_layer_full(il, R, with_prev_tail, dev_moe, /*stage_mode=*/false, do_pred,
                                                /*tap_slot=*/-1, hca, ra);
            },
            evict_external);
        kernels::pdl_state().plain = 1;
        if (ok && do_pred) poll_and_prefetch_layer(il);
        return ok;
    }
    if (!bg.run_slot(
            ls.part[0], ls.oom_skip[0], key, stream_, allow_capture, err_,
            [&]() { return enqueue_batch_layer_pre(il, R, with_prev_tail, do_pred, hca); }, evict_external))
        return false;
    kernels::pdl_state().plain = 1;
    if (do_pred) poll_and_prefetch_layer(il);
    if (!ops_->attention_rows_mid_eager(il, v.n, segs, r0, nr, R, normed_, stream_, err_)) return false;
    const bool ok = bg.run_slot(
        ls.part[1], ls.oom_skip[1], key, stream_, allow_capture, err_,
        [&]() { return enqueue_batch_layer_post(il, R, dev_moe, hca, ra); }, evict_external);
    kernels::pdl_state().plain = 1;
    return ok;
}

bool Session::run_batch_final_head_graphed(int R, bool use_vhead, bool allow_external_evict) {
    CardBatchGraphs& bg = *bgraphs_[(size_t) head_];
    const int key = batch_graph_key(R, lossy_ != nullptr);
    const bool allow_capture = !model::batch_capture_held().load(std::memory_order_relaxed);
    CardBatchGraphs::Bucket* bucket = allow_capture ? &bg.touch_bucket(key, stream_) : bg.find_bucket(key);
    const size_t n = (size_t) g_.n_embd;
    const auto head_body = [&]() {
        const bool fuse_q8 = q8_ != nullptr && (n % 32) == 0;
        hc_post_pre_rms_norm_fused(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef,
                                   (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, nullptr,
                                   nullptr, normed_, HcNormSinks{fuse_q8 ? q8_ : nullptr, nullptr, nullptr},
                                   HcPostDevWsum{}, stream_);
        return run_batch_head_body(R, use_vhead, stream_, fuse_q8);
    };
    if (!bucket) {
        kernels::PdlScope pdl(!bg.pdl_force_off && kernels::pdl_requested(), /*first_plain=*/true);
        if (!head_body()) return false;
        kernels::pdl_state().plain = 1;
        return true;
    }
    const auto evict_external = [&]() -> bool {
        if (!allow_external_evict) return false;
        return m_.solo_graph_owner().clear([](Session* prev) { prev->release_solo_graphs(); });
    };
    const int hi = use_vhead ? 1 : 0;
    const bool ok = bg.run_slot(bucket->head[hi], bucket->head_oom_skip[hi], key, stream_, allow_capture, err_,
                                head_body, evict_external);
    kernels::pdl_state().plain = 1;
    return ok;
}

}  // namespace basalt::models::deepseek41
