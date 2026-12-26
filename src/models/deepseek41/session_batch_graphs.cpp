// src/models/deepseek41/session_batch_graphs.cpp - Per-layer and final-head CUDA graph capture/replay for batch decode.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

bool Session::enqueue_batch_pre_attn(int il, int R, bool with_prev_tail, const HcArgs& hca) {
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

bool Session::enqueue_batch_layer_full(int il, int R, bool with_prev_tail, bool dev_moe, const HcArgs& hca,
                                       const RouterArgs& ra) {
    if (!enqueue_batch_pre_attn(il, R, with_prev_tail, hca)) return false;
    if (!ops_->attention_rows_full_graph(il, R, normed_, attn_out_, stream_, err_)) return false;
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
    kernels::pdl_state().plain = 1;
    return enqueue_batch_post_attn_ffn(il, R, dev_moe, hca, ra);
}

bool Session::enqueue_batch_layer_pre(int il, int R, bool with_prev_tail, const HcArgs& hca) {
    if (!enqueue_batch_pre_attn(il, R, with_prev_tail, hca)) return false;
    if (!ops_->attention_rows_pre_graph(il, R, normed_, stream_, err_)) return false;
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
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
    if (!bucket) {
        // !allow_capture cache miss: run eagerly without touching or evicting warm LRU buckets.
        kernels::PdlScope pdl(!bg.pdl_force_off && kernels::pdl_requested(), /*first_plain=*/true);
        if (capturable) {
            if (!enqueue_batch_layer_full(il, R, with_prev_tail, dev_moe, hca, ra)) return false;
            kernels::pdl_state().plain = 1;
            return true;
        }
        if (!enqueue_batch_layer_pre(il, R, with_prev_tail, hca)) return false;
        kernels::pdl_state().plain = 1;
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
            [&]() { return enqueue_batch_layer_full(il, R, with_prev_tail, dev_moe, hca, ra); }, evict_external);
        kernels::pdl_state().plain = 1;
        return ok;
    }
    if (!bg.run_slot(
            ls.part[0], ls.oom_skip[0], key, stream_, allow_capture, err_,
            [&]() { return enqueue_batch_layer_pre(il, R, with_prev_tail, hca); }, evict_external))
        return false;
    kernels::pdl_state().plain = 1;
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
