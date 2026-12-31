// src/models/deepseek41/ops_kernels_dev_moe.cpp - Device-side STQ PAIR1 MoE planning, whole-stage CUDA graph
// doorbell handoff, and host poll/miss-dispatch loop for DeepSeek-V4.1 batch decode.
#include "models/deepseek41/ops_kernels_internal.hpp"

#include <bit>
#include <chrono>

namespace basalt::models::deepseek41 {

bool KernelOps::dev_moe_eligible(int il, int T) const {
    if (!tier_ || !sc_ || il < sc_->il_lo || il >= sc_->il_lo + sc_->nl_card) return false;
    const int li = il - sc_->il_lo;
    if ((size_t) li >= sc_->layer_dev_stq.size()) return false;
    return dev_moe_layer_eligible(sc_->layer_dev_stq[(size_t) li] != 0, g_.n_embd, g_.n_ff_exp, g_.n_expert, g_.n_used,
                                  T, m_.batch_rows(), sc_->dev_moe_ready, tier_->dev_ptab_ready());
}

bool KernelOps::dev_moe_stage_ready() const {
    return tier_ && sc_ && sc_->dev_moe_ready && sc_->stage_db_ready && tier_->dev_ptab_ready();
}

void KernelOps::ensure_stage_doorbell() {
    if (!sc_ || !sc_->dev_moe_ready || sc_->stage_db_attempted || sc_->nl_card <= 0) return;
    sc_->stage_db_attempted = true;
    core::OnDevice here(dev_);
    CardScratch& c = *sc_;
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    const size_t ids_bytes = (size_t) c.nl_card * (size_t) kLookupK * sizeof(int32_t);
    const size_t db_bytes = (size_t) c.nl_card * (size_t) kDevDoorbellStride * sizeof(uint32_t);
    int least = 0, greatest = 0;
    const bool ok =
        kernels::wait_abort_try_init() &&
        cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess &&
        cudaStreamCreateWithPriority(&c.miss_st, cudaStreamNonBlocking, greatest) == cudaSuccess &&
        c.host((void**) &c.h_ids_stage, ids_bytes, kMapped) &&
        cudaHostGetDevicePointer((void**) &c.d_ids_stage, c.h_ids_stage, 0) == cudaSuccess &&
        c.host((void**) &c.h_w_stage, ids_bytes, kMapped) &&
        cudaHostGetDevicePointer((void**) &c.d_w_stage, c.h_w_stage, 0) == cudaSuccess &&
        c.host((void**) &c.h_miss_ready, db_bytes, kMapped) &&
        cudaHostGetDevicePointer((void**) &c.d_miss_ready, c.h_miss_ready, 0) == cudaSuccess &&
        c.host((void**) &c.h_miss_abort, 64, kMapped) &&
        cudaHostGetDevicePointer((void**) &c.d_miss_abort, c.h_miss_abort, 0) == cudaSuccess &&
        c.alloc((void**) &c.d_miss_done, db_bytes);
    if (!ok) {
        (void) cudaGetLastError();
        if (c.miss_st) {
            (void) cudaStreamDestroy(c.miss_st);
            c.miss_st = nullptr;
        }
        basalt::log::warn("basalt deepseek41",
                          "whole-stage doorbell allocation failed on card %d: using per-layer batch graphs", card_);
        return;
    }
    std::memset(c.h_ids_stage, 0, ids_bytes);
    std::memset(c.h_w_stage, 0, ids_bytes);
    std::memset(c.h_miss_ready, 0, db_bytes);
    std::memset(c.h_miss_abort, 0, 64);
    // Eagerly load every kernel reachable from miss_st while the GPU is idle: under CUDA_MODULE_LOADING=LAZY,
    // first-time kernel loading on miss_st waits for the device to idle, which would deadlock against a spinning
    // ds41_dev_moe_miss_wait node on stream_.
    preload_ds41_dev_moe_kernels();
    preload_ds41_ops_miss_kernels();
    kernels::wait_word_preload();
    kernels::exl3_preload_v8_kernels(g_.n_embd, g_.n_ff_exp);
    ensure_la2_scratch();
    c.stage_db_ready = true;
}

void KernelOps::ensure_la2_scratch() {
    if (!sc_ || !tier_ || sc_->la2_ready || sc_->nl_card <= 0) return;
    if (!tier_->has_ram_experts() || !tier_->peers().empty() || tier_->frozen()) return;
    core::OnDevice here(dev_);
    CardScratch& c = *sc_;
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    const int R = m_.batch_rows();
    if (R <= 0 || g_.n_embd <= 0 || g_.n_expert <= 0 || g_.n_used <= 0) return;
    const size_t x_bytes = (size_t) R * (size_t) g_.n_embd * sizeof(float);
    const size_t rl_bytes = (size_t) R * (size_t) g_.n_expert * sizeof(float);
    const size_t rw_bytes = (size_t) R * (size_t) g_.n_used * sizeof(float);
    const size_t ids_bytes = (size_t) R * (size_t) g_.n_used * sizeof(int32_t);
    const size_t cnt_bytes = (size_t) ((R + 7) / 8 + 1) * sizeof(uint32_t);
    const size_t h_ids_bytes = (size_t) c.nl_card * (size_t) kDevPredMaxMisses * sizeof(int32_t);
    const size_t h_st_bytes = (size_t) c.nl_card * (size_t) kDevStatusStride * sizeof(uint64_t);
    const bool ok = c.alloc((void**) &c.d_la2_x, x_bytes) &&
                    c.alloc((void**) &c.d_la2_rlogits, rl_bytes) &&
                    c.alloc((void**) &c.d_la2_rw, rw_bytes) &&
                    c.alloc((void**) &c.d_la2_ids, ids_bytes) &&
                    c.alloc((void**) &c.d_la2_router_cnt, cnt_bytes) &&
                    c.host((void**) &c.h_la2_ids, h_ids_bytes, kMapped) &&
                    cudaHostGetDevicePointer((void**) &c.d_la2_ids_host, c.h_la2_ids, 0) == cudaSuccess &&
                    c.host((void**) &c.h_la2_status, h_st_bytes, kMapped) &&
                    cudaHostGetDevicePointer((void**) &c.d_la2_status, c.h_la2_status, 0) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        return;
    }
    std::memset(c.h_la2_ids, 0, h_ids_bytes);
    std::memset(c.h_la2_status, 0, h_st_bytes);
    c.la2_ready = true;
}

void KernelOps::try_fire_la2_target(int target_il, uint32_t gen, uint64_t& fired_mask) {
    if (!sc_ || !tier_ || !sc_->la2_ready) return;
    const int tli = target_il - sc_->il_lo;
    if (tli < 0 || tli >= sc_->nl_card || tli >= 64) return;
    const uint64_t bit = 1ull << tli;
    if ((fired_mask & bit) != 0ull) return;
    const int ttl = target_il - tier_lo_;
    if (!tier_->prefetch_eligible(ttl)) {
        fired_mask |= bit;
        return;
    }
    if (!dev_moe_use_lookahead2(tier_->bus_ms_per_mib(), tier_->max_blob_bytes(), sc_->la2_overlap_ms)) return;
    const volatile uint64_t* slot = sc_->h_la2_status + (size_t) tli * (size_t) kDevStatusStride;
    const uint64_t word = *slot;
    if (dev_moe_status_gen(word) != gen) return;
    std::atomic_thread_fence(std::memory_order_acquire);
    fired_mask |= bit;
    const int n_pred = (int) dev_moe_status_misses(word);
    if (n_pred > 0) {
        (void) tier_->prefetch_predicted(ttl, sc_->h_la2_ids + (size_t) tli * (size_t) kDevPredMaxMisses, n_pred,
                                         /*far_lookahead=*/true, sc_->la2_overlap_ms);
    }
}

void KernelOps::harvest_dev_moe_hits() {
    if (!tier_ || !sc_ || !sc_->dev_moe_ready || sc_->dev_all_main_mask == 0ull) return;
    const uint32_t gen = sc_->dev_all_main_gen;
    uint64_t rem = sc_->dev_all_main_mask;
    while (rem != 0ull) {
        const int li = std::countr_zero(rem);
        const uint64_t bit = 1ull << li;
        rem &= ~bit;
        if (li < 0 || li >= sc_->nl_card) {
            sc_->dev_all_main_mask &= ~bit;
            continue;
        }
        const volatile uint64_t* slot = sc_->h_dev_status + (size_t) li * (size_t) kDevStatusStride;
        const uint64_t word = *slot;
        if (dev_moe_status_gen(word) != gen) continue;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t misses = dev_moe_status_misses(word);
        const uint32_t groups = dev_moe_status_groups(word);
        if (misses != 0u) {
            basalt::log::error("basalt deepseek41",
                               "device MoE all-on-main layer %d reported %u unexpected miss(es)", sc_->il_lo + li,
                               misses);
        }
        tier_->note_dev_hit_count((int64_t) groups);
        sc_->dev_all_main_mask &= ~bit;
    }
}

void KernelOps::prepare_dev_moe_window(void* stream) {
    if (!tier_ || !sc_ || !sc_->dev_moe_ready || !tier_->dev_ptab_ready()) return;
    // Stage doorbell is initialized eagerly in ensure_tier() during single-threaded model load so concurrent
    // SplitPipe stages never invoke cudaHostAlloc / cudaMalloc while another card spins in ds41_dev_moe_miss_wait.
    harvest_dev_moe_hits();
    tier_->clear_prefetch();
    tier_->reap_and_publish_dev_ptab((cudaStream_t) stream);
    sc_->dev_moe_gen = dev_moe_next_gen(sc_->dev_moe_gen);
    sc_->dev_all_main_gen = sc_->dev_moe_gen;
    sc_->dev_all_main_mask = 0ull;
    kernels::pdl_state().plain = 1;
    put_words(&sc_->dev_moe_gen, sc_->d_dev_gen, 1, stream);
    kernels::pdl_state().plain = 1;
}

bool KernelOps::enqueue_dev_moe_graph_impl(int il, int T, const float* x, const int32_t* ids, const float* w,
                                           float* sh_out, float* ffn_sum, void* stream, bool stage_mode,
                                           bool x_q8_ready, bool defer_wsum, const float* residual, std::string& err) {
    if (!dev_moe_eligible(il, T)) {
        err = "deepseek41: layer " + std::to_string(il) + " is not eligible for device-side STQ MoE";
        return false;
    }
    const int tl = il - tier_lo_;
    const int li = il - sc_->il_lo;
    const int K = g_.n_used;
    const int n_entries = T * K;
    const uint64_t* d_ptab_layer = tier_->dev_ptab(tl);
    const kernels::Exl3ExpertDesc* layer_descs = sc_->dev_v8_descs + (size_t) li * (size_t) g_.n_expert;
    const int cap_groups = std::min(n_entries, g_.n_expert);
    const int grid_groups = dev_moe_grid_groups(n_entries, g_.n_expert);
    uint64_t wide_cond_gu = 0, wide_cond_dn = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    // Whole-stage doorbell graphs must not contain cudaGraphNodeTypeConditional nodes: on sm_86/CUDA 12.8,
    // conditional nodes execute via the GPU-side graph scheduler and deadlock external miss_st while
    // ds41_dev_moe_miss_wait spins. Per-layer graphs (stage_mode == false) have no spinning doorbell wait.
    const unsigned wide_mask =
        stage_mode ? 0u
                   : kernels::exl3_expert_grouped_v8_dev_wide_mask(g_.n_embd, g_.n_ff_exp, cap_groups, n_entries,
                                                                   grid_groups, T);
    if (wide_mask != 0u) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaGraph_t cap_graph = nullptr;
#if CUDART_VERSION >= 13000
        const cudaError_t ci =
            cudaStreamGetCaptureInfo((cudaStream_t) stream, &cap_st, nullptr, &cap_graph, nullptr, nullptr, nullptr);
#else
        const cudaError_t ci = cudaStreamGetCaptureInfo_v3((cudaStream_t) stream, &cap_st, nullptr, &cap_graph,
                                                           nullptr, nullptr, nullptr);
#endif
        if (ci == cudaSuccess && cap_st == cudaStreamCaptureStatusActive && cap_graph != nullptr) {
            static_assert(sizeof(cudaGraphConditionalHandle) == sizeof(uint64_t), "conditional handle width");
            auto make_cond = [&](uint64_t& out_h) {
                cudaGraphConditionalHandle h = 0;
                if (cudaGraphConditionalHandleCreate(&h, cap_graph, 0u, cudaGraphCondAssignDefault) == cudaSuccess) {
                    out_h = static_cast<uint64_t>(h);
                    return true;
                }
                (void) cudaGetLastError();
                return false;
            };
            bool ok = true;
            if ((wide_mask & 1u) != 0u) ok = make_cond(wide_cond_gu);
            if (ok && (wide_mask & 2u) != 0u) (void) make_cond(wide_cond_dn);
        } else if (ci != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#endif
    int32_t* ids_dst = stage_mode ? (sc_->d_ids_stage + (size_t) li * (size_t) kLookupK) : d_ids_host_;
    const bool want_peer_w = w != nullptr && !tier_->peers().empty();
    float* w_dst = want_peer_w ? (stage_mode ? (sc_->d_w_stage + (size_t) li * (size_t) kLookupK) : d_w_host_) : nullptr;
    if (w_dst != nullptr) {
        copy_words(w, w_dst, n_entries, stream);
        kernels::pdl_state().plain = 1;
    }
    static_assert(offsetof(Ds41DevMoePlan, n_hits) == offsetof(Ds41DevMoePlan, n_groups) + 4 &&
                      offsetof(Ds41DevMoePlan, n_misses) == offsetof(Ds41DevMoePlan, n_groups) + 8 &&
                      offsetof(Ds41DevMoePlan, n_dropped) == offsetof(Ds41DevMoePlan, n_groups) + 12 &&
                      offsetof(Ds41DevMoePlan, max_group_rows) == offsetof(Ds41DevMoePlan, n_groups) + 16,
                  "Ds41DevMoePlan meta fields must be contiguous for exl3_dev_moe_plan_and_in");
    // 1. Plain launch fusing ds41_dev_moe_plan + exl3_in_v8_dev: builds hit plan in d_dev_plan, copies ids -> ids_dst,
    //    publishes d_dev_status immediately from CTA (0, 0), and transforms all resident inputs into ex_scr_.
    kernels::Exl3DevPlanInArgs pia{};
    pia.ids = ids;
    pia.n_entries = n_entries;
    pia.k = K;
    pia.ptab = d_ptab_layer;
    pia.n_expert = g_.n_expert;
    pia.expert_descs = layer_descs;
    pia.x = static_cast<const float*>(ex_xf32_);
    pia.scratch = ex_scr_;
    pia.n_embd = g_.n_embd;
    pia.n_ff = g_.n_ff_exp;
    pia.grp_ptr = sc_->d_dev_plan->grp_ptr;
    pia.grp_start = sc_->d_dev_plan->grp_start;
    pia.ent_dst = sc_->d_dev_plan->ent_dst;
    pia.ent_tok = sc_->d_dev_plan->ent_tok;
    pia.out_meta = &sc_->d_dev_plan->n_groups;
    pia.d_ids_host = ids_dst;
    pia.d_gen = sc_->d_dev_gen;
    pia.d_status = sc_->d_dev_status + (size_t) li * (size_t) kDevStatusStride;
    pia.wide_cond_gu = wide_cond_gu;
    pia.wide_cond_dn = wide_cond_dn;
    kernels::exl3_dev_moe_plan_and_in(pia, stream);
    kernels::pdl_state().plain = 1;
    // 1b. On sm_100 / sm_120, fork idle attention branch br_[0] to stream router-picked expert weights into L2 via
    //     paced cp.async.bulk.prefetch.L2 while shared_impl runs on stream_ (compile-time no-op on sm_86 / sm_90).
    const bool do_l2pf = ds41_dev_moe_l2_prefetch_supported();
    if (do_l2pf) {
        if (!after((cudaStream_t) stream, br_[0], br_ev_[0])) {
            err = "deepseek41: dev_moe L2 prefetch branch failed";
            return false;
        }
        launch_ds41_dev_moe_l2_prefetch(sc_->d_dev_plan, ids, layer_descs, g_.n_expert, br_[0]);
    }
    // 2. Shared expert runs immediately inside the graph while the host wakes up from the status word.
    if (!shared_impl(il, T, x, sh_out, stream, err, x_q8_ready)) return false;
    // 2b. 2-layer folded lookahead (`il -> il + 2`): fork idle attention branch br_[1] after shared_impl so
    //     `(x + sh_out) * inv_rms * ffn_norm[il + 2]` + router[il + 2] + pred_filter[il + 2] overlap
    //     exl3_expert_grouped_v8_dev on stream_ with zero critical-path cost and 100% graph compatibility.
    const int la2_target_il = il + kDevLookaheadFarDepth;
    const int la2_target_tl = la2_target_il - tier_lo_;
    const int la2_target_li = la2_target_il - sc_->il_lo;
    const DevTensor* la2_fn = nullptr;
    const DevTensor* la2_rg = nullptr;
    const DevTensor* la2_rb = nullptr;
    const uint64_t* la2_ptab = nullptr;
    bool do_la2 = false;
    if (sc_->la2_ready && dev_moe_lookahead2_eligible(
                              il, sc_->il_lo, sc_->nl_card, g_.n_embd, g_.n_expert, g_.n_used, T, m_.batch_rows(),
                              sc_->la2_ready, tier_->dev_ptab_ready(), tier_->has_ram_experts(),
                              !tier_->peers().empty(), tier_->frozen(), tier_->layer_all_on_main(la2_target_tl))) {
        la2_fn = m_.tensor(la2_target_il, "ffn_norm.weight");
        la2_rg = m_.tensor(la2_target_il, "ffn_gate_inp.weight");
        la2_rb = m_.tensor(la2_target_il, "exp_probs_b.bias");
        la2_ptab = tier_->dev_ptab(la2_target_tl);
        do_la2 = la2_fn != nullptr && la2_rg != nullptr && la2_ptab != nullptr;
    }
    if (do_la2) {
        if (!after((cudaStream_t) stream, br_[1], br_ev_[1])) {
            err = "deepseek41: dev_moe 2-layer lookahead branch failed";
            return false;
        }
        kernels::PdlScope pdl_off(false);
        // Prefer the un-normed pre-FFN residual stream (`cur_`) so both residual and `sh_out` share residual scale.
        const float* la2_in = residual ? residual : x;
        launch_ds41_folded_lookahead_prep(la2_in, sh_out, (const float*) la2_fn->ptr, T, g_.n_embd, g_.rms_eps,
                                          kDevLookaheadSharedScale, sc_->d_la2_x, br_[1]);
        kernels::RouterArgs la_ra{};
        la_ra.n_expert = g_.n_expert;
        la_ra.n_embd = g_.n_embd;
        la_ra.k = g_.n_used;
        la_ra.weight_scale = g_.weight_scale;
        la_ra.fuse_cnt = sc_->d_la2_router_cnt;
        if (tier_->route_lossy()) {
            la_ra.held = tier_->held_tabs(la2_target_tl);
            la_ra.prior = tier_->route_prior();
        }
        const float* la_bias = la2_rb ? (const float*) la2_rb->ptr : nullptr;
        if (la2_rg->type == 30)
            kernels::router_bf16(sc_->d_la2_x, (const uint16_t*) la2_rg->ptr, la_bias, T, la_ra, sc_->d_la2_rlogits,
                                 sc_->d_la2_ids, sc_->d_la2_rw, br_[1]);
        else
            kernels::router(sc_->d_la2_x, (const float*) la2_rg->ptr, la_bias, T, la_ra, sc_->d_la2_rlogits,
                            sc_->d_la2_ids, sc_->d_la2_rw, br_[1]);
        launch_ds41_pred_filter(sc_->d_la2_ids, n_entries, la2_ptab, g_.n_expert,
                                sc_->d_la2_ids_host + (size_t) la2_target_li * (size_t) kDevPredMaxMisses,
                                kDevPredMaxMisses, sc_->d_dev_gen,
                                sc_->d_la2_status + (size_t) la2_target_li * (size_t) kDevStatusStride, br_[1],
                                sc_->d_la2_rw);
    }
    // 3. All VRAM-resident STQ PAIR1 hits run inside the graph via exl3_expert_grouped_v8_dev (skip_in=true since
    //    exl3_dev_moe_plan_and_in already wrote xa into ex_scr_).
    const int32_t* d_max_rows_guard =
        (wide_cond_gu == 0ull || wide_cond_dn == 0ull) ? &sc_->d_dev_plan->max_group_rows : nullptr;
    kernels::exl3_expert_grouped_v8_dev(g_.n_embd, g_.n_ff_exp, layer_descs, ids, sc_->d_dev_plan->grp_ptr,
                                        sc_->d_dev_plan->grp_start, &sc_->d_dev_plan->n_groups,
                                        sc_->d_dev_plan->ent_dst, sc_->d_dev_plan->ent_tok, cap_groups, n_entries,
                                        (const float*) ex_xf32_, ex_scr_, ex_rows_, stream, grid_groups,
                                        g_.clamp_exp[(size_t) il], /*max_group_rows=*/T, wide_cond_gu, wide_cond_dn,
                                        d_max_rows_guard, /*skip_in=*/true);
    if (do_l2pf) {
        if (!after(br_[0], (cudaStream_t) stream, br_ev_[4])) {
            err = "deepseek41: dev_moe L2 prefetch join failed";
            return false;
        }
        kernels::pdl_state().plain = 1;
    }
    if (do_la2) {
        if (!after(br_[1], (cudaStream_t) stream, br_ev_[5])) {
            err = "deepseek41: dev_moe 2-layer lookahead join failed";
            return false;
        }
        kernels::pdl_state().plain = 1;
    }
    // 4. Conditional all-hit weighted sum + shared add into ffn_sum_ (skipped when deferred to next layer's
    //    hc_post_pre_rms_norm_fused inside a whole-stage CUDA graph span).
    if (!defer_wsum)
        launch_ds41_wsum_dev_all_hits(ex_rows_, w, ids, sc_->d_dev_plan, sh_out, T, K, g_.n_embd, ffn_sum, stream);
    return true;
}

bool KernelOps::enqueue_dev_moe_graph(int il, int T, const float* x, const int32_t* ids, const float* w, float* sh_out,
                                      float* ffn_sum, void* stream, std::string& err, bool x_q8_ready,
                                      bool defer_wsum, const float* residual) {
    return enqueue_dev_moe_graph_impl(il, T, x, ids, w, sh_out, ffn_sum, stream, /*stage_mode=*/false, x_q8_ready,
                                      defer_wsum, residual, err);
}

bool KernelOps::enqueue_dev_moe_stage_layer(int il, int T, const float* x, const int32_t* ids, const float* w,
                                            float* sh_out, float* ffn_sum, void* stream, std::string& err,
                                            bool x_q8_ready, bool defer_wsum, const float* residual) {
    if (!dev_moe_stage_ready()) {
        err = "deepseek41: whole-stage doorbell is not ready";
        return false;
    }
    return enqueue_dev_moe_graph_impl(il, T, x, ids, w, sh_out, ffn_sum, stream, /*stage_mode=*/true, x_q8_ready,
                                      defer_wsum, residual, err);
}

void KernelOps::enqueue_dev_moe_stage_wait(int il, void* stream) {
    if (!dev_moe_stage_ready()) return;
    const int li = il - sc_->il_lo;
    if (li < 0 || li >= sc_->nl_card) return;
    const size_t off = (size_t) li * (size_t) kDevDoorbellStride;
    launch_ds41_dev_moe_miss_wait(sc_->d_dev_plan, sc_->d_dev_gen, (uint32_t) li, sc_->d_miss_ready + off,
                                  sc_->d_miss_done + off, sc_->d_miss_abort, kernels::wait_abort_device_word(), stream);
    kernels::pdl_state().plain = 1;
}

void KernelOps::abort_dev_moe_stage(uint32_t gen, cudaStream_t main_st) {
    if (!sc_ || !sc_->stage_db_ready) return;
    core::OnDevice here(dev_);
    if (sc_->h_miss_abort) {
        std::atomic_thread_fence(std::memory_order_release);
        platform::store_fence();
        *(volatile uint32_t*) sc_->h_miss_abort = gen;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    if (sc_->miss_st) (void) cudaStreamSynchronize(sc_->miss_st);
    if (main_st) (void) cudaStreamSynchronize(main_st);
}

bool KernelOps::serve_dev_moe_stage(int il_lo, int il_hi, int T, const float* w, float* out, float* shared_out,
                                    void* stream, const DevMoeStagePred* pred, std::string& err) {
    if (!dev_moe_stage_ready()) {
        err = "deepseek41: whole-stage device MoE doorbell not initialized";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t gen = sc_->dev_moe_gen;
    const int K = g_.n_used;
    const int n_entries = T * K;

    struct StageAbortGuard {
        KernelOps* ops = nullptr;
        cudaStream_t main_st = nullptr;
        uint32_t gen = 0;
        bool armed = true;
        ~StageAbortGuard() {
            if (armed && ops) ops->abort_dev_moe_stage(gen, main_st);
        }
    } abort_guard{this, st, gen, true};

    // Submit the launched stage graph immediately so the GPU begins layer il_lo right away.
    (void) cudaStreamQuery(st);
    uint64_t la2_fired_mask = 0ull;

    for (int il = il_lo; il < il_hi; ++il) {
        const int tl = il - tier_lo_;
        const int li = il - sc_->il_lo;
        // Zero-sync fast path when 100% of this layer's experts are resident on this card.
        if (tier_->layer_all_on_main(tl) && li >= 0 && li < 64) {
            try_fire_la2_target(il + 1, gen, la2_fired_mask);
            sc_->dev_all_main_mask |= (1ull << li);
            sc_->ids_read = true;
            continue;
        }
        const volatile uint64_t* dev_slot = sc_->h_dev_status + (size_t) li * (size_t) kDevStatusStride;
        const int pli = pred ? (il - pred->il_lo) : -1;
        const bool want_pred = pred && pred->tier && pred->h_status && pred->h_ids && pli >= 0 &&
                               pli < pred->nl_card && pred->tier->prefetch_eligible(tl);
        const volatile uint64_t* pred_slot =
            want_pred ? (pred->h_status + (size_t) pli * (size_t) kDevStatusStride) : nullptr;
        bool pred_fired = !want_pred;
        bool pred_ts_valid = false;
        auto pred_ts = std::chrono::steady_clock::now();
        // 2-layer folded lookahead produced by layer `il - 1` targeting `il + 1` (or `il - 2` targeting `il`).
        const bool use_la2 =
            sc_->la2_ready && dev_moe_use_lookahead2(tier_->bus_ms_per_mib(), tier_->max_blob_bytes(), sc_->la2_overlap_ms);
        const int la2_next_il = (il + 1 < il_hi) ? (il + 1) : -1;
        const int la2_next_li = la2_next_il >= 0 ? (la2_next_il - sc_->il_lo) : -1;
        const int la2_next_tl = la2_next_il >= 0 ? (la2_next_il - tier_lo_) : -1;
        bool la2_next_done = !use_la2 || la2_next_li < 0 || la2_next_li >= 64 ||
                             (la2_fired_mask & (1ull << la2_next_li)) != 0ull || !tier_->prefetch_eligible(la2_next_tl);
        const volatile uint64_t* la2_next_slot =
            la2_next_done ? nullptr : (sc_->h_la2_status + (size_t) la2_next_li * (size_t) kDevStatusStride);
        if (use_la2) try_fire_la2_target(il, gen, la2_fired_mask);
        uint64_t word = 0;
        bool ready = false;
        bool timed_out = false;
        cudaError_t query_err = cudaSuccess;
        bool stream_ended = false;
        const auto t0 = std::chrono::steady_clock::now();
        auto last_q = t0;
        uint32_t spins = 0;
        while (!ready) {
            bool do_pred_now = false;
            int n_pred_now = 0;
            bool do_la2_now = false;
            int n_la2_now = 0;
            {
                core::window_sync::HostSpin spin;
                for (;;) {
                    word = *dev_slot;
                    if (dev_moe_status_gen(word) == gen) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        ready = true;
                        break;
                    }
                    if (!pred_fired) {
                        const uint64_t pword = *pred_slot;
                        if (dev_moe_status_gen(pword) == pred->gen) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            pred_fired = true;
                            pred_ts = std::chrono::steady_clock::now();
                            pred_ts_valid = true;
                            n_pred_now = (int) dev_moe_status_misses(pword);
                            if (n_pred_now > 0) {
                                do_pred_now = true;
                                break;
                            }
                        }
                    }
                    if (!la2_next_done) {
                        const uint64_t lword = *la2_next_slot;
                        if (dev_moe_status_gen(lword) == gen) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            la2_next_done = true;
                            la2_fired_mask |= (1ull << la2_next_li);
                            n_la2_now = (int) dev_moe_status_misses(lword);
                            if (n_la2_now > 0) {
                                do_la2_now = true;
                                break;
                            }
                        }
                    }
                    if ((++spins & 1023u) == 0u) {
                        if (kernels::wait_abort_code() != 0) break;
                        const auto now = std::chrono::steady_clock::now();
                        if (now - last_q > std::chrono::milliseconds(2)) {
                            last_q = now;
                            const cudaError_t q = cudaStreamQuery(st);
                            if (q != cudaErrorNotReady) {
                                word = *dev_slot;
                                if (dev_moe_status_gen(word) == gen) {
                                    std::atomic_thread_fence(std::memory_order_acquire);
                                    ready = true;
                                } else {
                                    query_err = q;
                                    stream_ended = true;
                                }
                                break;
                            }
                        }
                        if (now - t0 > std::chrono::seconds(20)) {
                            timed_out = true;
                            break;
                        }
                    }
                    platform::cpu_relax();
                }
            }
            if (do_pred_now) {
                (void) pred->tier->prefetch_predicted(
                    tl, pred->h_ids + (size_t) pli * (size_t) kDevPredMaxMisses, n_pred_now,
                    /*far_lookahead=*/false, sc_->la2_overlap_ms);
                continue;
            }
            if (do_la2_now) {
                (void) tier_->prefetch_predicted(
                    la2_next_tl, sc_->h_la2_ids + (size_t) la2_next_li * (size_t) kDevPredMaxMisses, n_la2_now,
                    /*far_lookahead=*/true, sc_->la2_overlap_ms);
                continue;
            }
            if (!ready) break;
        }
        if (ready && pred_ts_valid) {
            const double dt_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pred_ts).count();
            if (dt_ms > 0.0 && dt_ms < 50.0)
                sc_->la2_overlap_ms = sc_->la2_overlap_ms <= 0.0 ? dt_ms : (0.75 * sc_->la2_overlap_ms + 0.25 * dt_ms);
        }
        if (!ready) {
            const unsigned long long ac = kernels::wait_abort_code();
            if (ac != 0) {
                err = "deepseek41: whole-stage device wait timed out at layer " + std::to_string(il) + " (" +
                      kernels::wait_abort_text(ac) + ")";
            } else if (stream_ended) {
                err = "deepseek41: whole-stage layer " + std::to_string(il) + " never published status (" +
                      (query_err == cudaSuccess ? std::string("graph finished")
                                                : std::string(cudaGetErrorString(query_err))) +
                      ")";
            } else if (timed_out) {
                err = "deepseek41: whole-stage status poll timed out at layer " + std::to_string(il);
            } else {
                err = "deepseek41: whole-stage status poll aborted at layer " + std::to_string(il);
            }
            basalt::log::error("basalt deepseek41", "%s", err.c_str());
            return false;
        }
        const int32_t* layer_ids = sc_->h_ids_stage + (size_t) li * (size_t) kLookupK;
        if (dev_moe_status_misses(word) == 0u) {
            // All-hit layer: GPU already ran exl3_expert_grouped_v8_dev + ds41_wsum_dev_all_hits and moved straight
            // to layer il + 1 without blocking. Update exact LRU/hit accounting; promotions pump once after the stage.
            tier_->note_dev_all_hits(tl, layer_ids, n_entries);
            try_fire_la2_target(il + kDevLookaheadFarDepth, gen, la2_fired_mask);
            sc_->ids_read = true;
            continue;
        }
        // Miss layer: GPU is running/finishing shared_impl + exl3_expert_grouped_v8_dev and will pause at
        // ds41_dev_moe_miss_wait(li). Run Phase A immediately, then dispatch misses + wsum + signal_done on miss_st.
        const size_t db_off = (size_t) li * (size_t) kDevDoorbellStride;
        StageMissHandoff handoff;
        handoff.ids_src = layer_ids;
        handoff.w_src = (!tier_->peers().empty() && sc_->h_w_stage) ? (sc_->h_w_stage + (size_t) li * (size_t) kLookupK)
                                                                    : nullptr;
        handoff.main_stream = st;
        handoff.miss_stream = sc_->miss_st;
        handoff.h_ready = sc_->h_miss_ready + db_off;
        handoff.d_done = sc_->d_miss_done + db_off;
        handoff.gen = gen;
        if (!routed_shared_window_impl(il, T, w, out, shared_out, stream, /*dev_hits_done=*/true, &handoff, err))
            return false;
        try_fire_la2_target(il + kDevLookaheadFarDepth, gen, la2_fired_mask);
    }

    if (const unsigned long long ac = kernels::wait_abort_code(); ac != 0) {
        err = "deepseek41: whole-stage device wait timed out (" + kernels::wait_abort_text(ac) + ")";
        basalt::log::error("basalt deepseek41", "%s", err.c_str());
        return false;
    }
    // Order queued promotions behind the whole-stage graph on `st` and cap background H2D pieces to fit the draft gap.
    tier_->mark_gap(st);
    tier_->pump(-1, dev_moe_stage_pump_pieces(il_hi - il_lo, T));
    abort_guard.armed = false;
    return true;
}

bool KernelOps::finish_dev_moe_layer(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                                     std::string& err) {
    const int tl = il - tier_lo_;
    const int li = il - sc_->il_lo;
    const int K = g_.n_used;
    const int n_entries = T * K;
    cudaStream_t st = (cudaStream_t) stream;
    // Zero-sync fast path when 100% of this layer's experts are resident on this card.
    if (tier_->layer_all_on_main(tl) && li >= 0 && li < 64) {
        sc_->dev_all_main_mask |= (1ull << li);
        // ds41_dev_moe_plan writes h_ids_ asynchronously without resetting it back to kIdPending; mark ids_read
        // so any subsequent non-dev_moe layer (mixed packs or eager fallback) does a safe host_sync in await_ids().
        sc_->ids_read = true;
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            if (!fn(ctx)) return false;
        }
        return true;
    }
    // Partial-tier path: wait for ds41_dev_moe_plan's status word (published right after router, BEFORE shared expert
    // and exl3_expert_grouped_v8_dev execute, so GPU stays busy while host inspects hit/miss status).
    (void) cudaStreamQuery(st);
    const uint32_t gen = sc_->dev_moe_gen;
    const volatile uint64_t* slot = sc_->h_dev_status + (size_t) li * (size_t) kDevStatusStride;
    uint64_t word = 0;
    {
        constexpr int kSpins = 1 << 22;
        core::window_sync::HostSpin spin;
        bool ready = false;
        for (int s = 0; s < kSpins; ++s) {
            word = *slot;
            if (dev_moe_status_gen(word) == gen) {
                std::atomic_thread_fence(std::memory_order_acquire);
                ready = true;
                break;
            }
            platform::cpu_relax();
        }
        if (!ready) {
            if (core::window_sync::host_sync(st) != cudaSuccess) {
                err = "deepseek41: device MoE status sync failed";
                return false;
            }
            word = *slot;
            if (dev_moe_status_gen(word) != gen) {
                err = "deepseek41: device MoE plan did not publish status";
                return false;
            }
        }
    }
    if (dev_moe_status_misses(word) == 0u) {
        // Every routed expert was a VRAM hit (or dropped by route_tail_skip): GPU graph already ran
        // exl3_expert_grouped_v8_dev and ds41_wsum_dev_all_hits. Update exact LRU/hits accounting and move on!
        tier_->note_dev_all_hits(tl, h_ids_, n_entries);
        uint64_t la2_once = 0ull;
        try_fire_la2_target(il + kDevLookaheadFarDepth, gen, la2_once);
        if (!sc_->all_layers_dev_stq) {
            for (int r = 0; r < n_entries; ++r) h_ids_[r] = kIdPending;
        } else {
            // h_ids_ stays populated for dev_moe-only packs; flag ids_read so any later non-dev_moe path
            // (e.g. non-graphed fallback or dump mode) safely syncs in await_ids().
            sc_->ids_read = true;
        }
        bool overlap_ok = true;
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            overlap_ok = fn(ctx);
        }
        tier_->mark_gap(st);
        tier_->pump(-1, 2 + T);
        return overlap_ok;
    }
    // Miss fallback: GPU graph already computed all hits with published_dev_ptr(tl, e) != 0 into ex_rows_.
    // Host handles ONLY misses (PCIe fetch / peer / CPU / newly-landed VRAM) + weighted_sum_window.
    if (!routed_shared_window_impl(il, T, w, out, shared_out, stream, /*dev_hits_done=*/true, nullptr, err))
        return false;
    uint64_t la2_once = 0ull;
    try_fire_la2_target(il + kDevLookaheadFarDepth, gen, la2_once);
    return true;
}

}  // namespace basalt::models::deepseek41
