// src/models/deepseek41/session_batch_graphs.cpp - Per-layer and final-head CUDA graph capture/replay for batch decode,
// plus lossless pre-attention speculative decode expert prefetch.
#include "models/deepseek41/session_internal.hpp"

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
                                wr.d_pred_gen, wr.d_pred_status + (size_t) li * (size_t) kDevStatusStride, row_st_);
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

bool Session::enqueue_batch_pre_attn(int il, int R, bool with_prev_tail, bool do_pred, const HcArgs& hca) {
    const size_t n = (size_t) g_.n_embd;
    void* st = stream_;
    const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
    if (with_prev_tail && pre_prev) {
        hc_post_pre_rms_norm(ffn_sum_, x2_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps,
                             x_, cur_, normed_, st);
        DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
    } else {
        if (with_prev_tail) hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
        DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
        if (pre_prev) {
            hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, cur_, normed_, st);
        } else {
            if (engram_at(0))
                for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
            rms_norm(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, st);
        }
    }
    if (do_pred && !enqueue_pred_router(il, R, st)) return false;
    DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
    if (!pre_prev && !need_x0()) broadcast_streams(cur_, x_, R, (int) n, mix_st_);
    kernels::pdl_state().plain = 1;
    run_hc_mixes(x_, il, "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight", R, hca, coef_a_, mix_st_);
    DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
    return true;
}

bool Session::enqueue_batch_post_attn_ffn(int il, int R, bool dev_moe, const HcArgs& hca, const RouterArgs& ra_in) {
    const size_t n = (size_t) g_.n_embd;
    void* st = stream_;
    float* coef_f = coef_f_[il & 1];
    hc_post_pre_rms_norm(attn_out_, x_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps,
                         x2_, cur_, normed_, st);
    DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
    DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
    kernels::pdl_state().plain = 1;
    run_hc_mixes(x2_, il, "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight", R, hca, coef_f, mix_st_);
    DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
    DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
    DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
    kernels::pdl_state().plain = 1;
    ops_->stage_rows(R, normed_, row_st_);
    DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
    RouterArgs ra = ra_in;
    if (lossy_) {
        ra.held = lossy_->held_tabs(il);
        ra.prior = lossy_->route_prior();
    }
    run_router(il, normed_, wf(il, "exp_probs_b.bias"), R, ra, st);
    if (lossy_ && lossy_->route_tail_skip() > 0)
        kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                 lossy_->route_counts(), st);
    DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
    kernels::pdl_state().plain = 1;
    if (dev_moe) {
        if (!ops_->enqueue_dev_moe_graph(il, R, normed_, ids_, rw_, sh_out_, ffn_sum_, st, err_)) return false;
    } else {
        ops_->stage_ids(R, ids_, st);
        if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_)) return false;
    }
    // Join mix_st_ after FFN kernels so hc_mixes(ffn) overlaps router, shared expert, and device-side routed MoE
    // while keeping every forked child stream cleanly rejoined before cudaStreamEndCapture.
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
    return true;
}

bool Session::enqueue_batch_layer_full(int il, int R, bool with_prev_tail, bool dev_moe, bool do_pred,
                                       const HcArgs& hca, const RouterArgs& ra) {
    if (!enqueue_batch_pre_attn(il, R, with_prev_tail, do_pred, hca)) return false;
    if (!ops_->attention_rows_full_graph(il, R, normed_, attn_out_, stream_, err_)) return false;
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
    if (do_pred) DS_CUDA(cudaStreamWaitEvent(stream_, pred_ev_[1], 0));
    kernels::pdl_state().plain = 1;
    return enqueue_batch_post_attn_ffn(il, R, dev_moe, hca, ra);
}

bool Session::enqueue_batch_layer_pre(int il, int R, bool with_prev_tail, bool do_pred, const HcArgs& hca) {
    if (!enqueue_batch_pre_attn(il, R, with_prev_tail, do_pred, hca)) return false;
    if (!ops_->attention_rows_pre_graph(il, R, normed_, stream_, err_)) return false;
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
    if (do_pred) DS_CUDA(cudaStreamWaitEvent(stream_, pred_ev_[1], 0));
    return true;
}

bool Session::enqueue_batch_layer_post(int il, int R, bool dev_moe, const HcArgs& hca, const RouterArgs& ra) {
    if (!ops_->attention_rows_post_graph(il, R, attn_out_, stream_, err_)) return false;
    return enqueue_batch_post_attn_ffn(il, R, dev_moe, hca, ra);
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
            if (!enqueue_batch_layer_full(il, R, with_prev_tail, dev_moe, do_pred, hca, ra)) return false;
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
            [&]() { return enqueue_batch_layer_full(il, R, with_prev_tail, dev_moe, do_pred, hca, ra); },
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
        hc_post_pre_rms_norm(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef,
                             (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps,
                             nullptr, nullptr, normed_, stream_);
        return run_batch_head_body(R, use_vhead, stream_);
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
