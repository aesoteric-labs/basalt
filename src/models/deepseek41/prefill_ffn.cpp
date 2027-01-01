// src/models/deepseek41/prefill_ffn.cpp - PrefillFfnImpl setup, the routed and shared experts' main path and the dense matvec.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/core/pcie_d2h_fence.hpp"

namespace basalt::models::deepseek41 {

PrefillFfnImpl::~PrefillFfnImpl() {
    core::OnDevice here(device_);
    cancel_peer_prepared();
    for (auto& p : stq_peers_)
        if (p) p->close();
    stop_prefetch();
    if (copy_) cudaStreamSynchronize(copy_);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    stq_ring_.reset();
    if (cpu_hrows_pending_ && cpu_hrows_done_ev_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
    for (int i = 0; i < 2; ++i) {
        if (dq_done_[i]) cudaEventDestroy(dq_done_[i]);
        if (dq_free_[i]) cudaEventDestroy(dq_free_[i]);
    }
    for (cudaEvent_t e : stq_ring_ready_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : stq_ring_free_)
        if (e) cudaEventDestroy(e);
    if (dq_st_) cudaStreamDestroy(dq_st_);
    if (blas_) {
        (void) cublasSetWorkspace(blas_, nullptr, 0);
        cublasDestroy(blas_);
    }
    for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
    for (const auto& o : pf_out_) cudaEventDestroy(o.first);
    for (Stage& b : stage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (Stage& b : dstage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventDestroy(h_done_[i]);
    if (cpu_hrows_done_ev_) cudaEventDestroy(cpu_hrows_done_ev_);
    if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
    if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
    if (x_f16_ev_) cudaEventDestroy(x_f16_ev_);
    if (ids_st_) cudaStreamDestroy(ids_st_);
    if (copy_) cudaStreamDestroy(copy_);
    for (void* p : dev_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

bool PrefillFfnImpl::init(std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    all_stq_ = !m_.pack().experts.empty();
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) {
            has_stq_ = true;
            continue;
        }
        all_stq_ = false;
        if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
            err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
            return false;
        }
    }
    // the host buffers were allocated with the tier, before it took the free RAM
    tier_tried_ = true;
    tier_ = ops_->expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        return false;
    }
    PromptHost& host = m_.prompt_host();
    slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
    const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
    max_rows_ = prefillp::stage_rows(K, cap_);
    const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
    const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
    // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer.
    // For STQ/EXL3 packs xq1_/xq2_ also double as the FP16 activation buffers for stq_chunk_rows_ rows. When every
    // routed layer is STQ/EXL3, MMQ only runs on shared_rows_ sub-chunks (shared expert and dense_rows), avoiding
    // allocating R-row MMQ staging buffers that are never read.
    shared_rows_ = std::clamp(cap_, 1, kSharedRows);
    stq_chunk_rows_ = std::clamp(cap_, 1, kStqChunkRows);
    const int64_t nf_shared = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
    const int64_t engram_cols = (int64_t) m_.pack().engram.hash.n_cols() * 256;
    const int64_t q1_cols = std::max<int64_t>(g_.n_embd, engram_cols);
    const size_t xq1_bytes = all_stq_
        ? std::max<size_t>(mmq::q8_bytes(shared_rows_, q1_cols), (size_t) stq_chunk_rows_ * n * 2)
        : std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_embd), has_stq_ ? (size_t) stq_chunk_rows_ * n * 2 : 0);
    const size_t xq2_bytes = all_stq_
        ? std::max<size_t>(mmq::q8_bytes(shared_rows_, nf_shared), (size_t) stq_chunk_rows_ * ff * 2)
        : std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_ff_exp), has_stq_ ? (size_t) stq_chunk_rows_ * ff * 2 : 0);
    xq1_bytes_ = xq1_bytes;
    bool ok = dev(xq1_, xq1_bytes) && dev(xq2_, xq2_bytes) &&
              (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                        : (dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd)) &&
                           (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
    const size_t min_gu = cap_ <= prefillp::kStqShortChunk
        ? (size_t) prefillp::kStqShortMinGuBytes
        : (size_t) prefillp::kStqMinGuBytes;
    const size_t gu_bytes = (all_stq_ && has_stq_)
        ? std::max<size_t>({(size_t) stq_chunk_rows_ * 2 * ff * 4,
                            (size_t) shared_rows_ * 2 * (size_t) nf_shared * 4,
                            min_gu})
        : R * 2 * ff * 4;
    ok = ok && dev(gu_, gu_bytes);
    gu_bytes_ = gu_bytes;
    ok = ok && dev(ident_, E * 4) && dev(rows_, E * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
         dev(bnd_all_, bnd_cap * 4);
    if (has_stq_) {
        stq_v8_plan_words_ = (12 * (size_t) g_.n_expert + 16) & ~size_t(1);   // 8-byte aligned per buf
        // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `gu_` (zero extra VRAM).
        int64_t lo = 0, hi = std::min<int64_t>((int64_t) E, 65535);
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (kernels::exl3_expert_scratch_bytes(mid, g_.n_embd, g_.n_ff_exp) <= gu_bytes) lo = mid;
            else hi = mid - 1;
        }
        stq_v8_max_rows_ = lo;
        ok = ok && dev(tok_all_, E * 4) &&
             dev(x_scale_, (size_t) cap_ * sizeof(float)) &&
             dev(stq_row_scale_, (size_t) stq_chunk_rows_ * sizeof(float)) &&
             dev(stq_h_scale_, (size_t) stq_chunk_rows_ * sizeof(float)) &&
             dev(stq_fused_scr_, kernels::exl3_expert_scratch_bytes(kStqFusedRows, g_.n_embd, g_.n_ff_exp)) &&
             dev(stq_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             pin(h_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             dev(stq_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t)) &&
             pin(h_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t));
        for (int i = 0; i < 2; ++i) {
            ok = ok && dev(dq_gu_[i][0], 2 * ff * n * sizeof(uint16_t)) &&
                 dev(dq_dn_[i][0], n * ff * sizeof(uint16_t)) &&
                 cudaEventCreateWithFlags(&dq_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&dq_free_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        stq_dq_batch_ = 1;
        int want_ring = prefillp::kStqRingMinSlots;
        if (ok) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (core::device_memory(-1, free_b, total_b, why)) {
                const uint64_t total_ws = prefillp::chunk_bytes(m_.prompt_dims(), cap_, cap_);
                const uint64_t rem_ws = total_ws > dev_bytes_ ? total_ws - dev_bytes_ : 0;
                const uint64_t extra_mixed_stage =
                    all_stq_ ? 0ull
                             : (2ull * (uint64_t) (kStageExperts - 1) + (uint64_t) prefillp::kStqRingMinSlots) *
                                   (uint64_t) slot_;
                const uint64_t dq_pair_bytes = 2ull * 3ull * (uint64_t) ff * (uint64_t) n * sizeof(uint16_t);
                const uint64_t floor_b = tier_ ? tier_->free_floor() : 0;
                // Keep headroom above remaining prefill workspaces, make_prefill_fit's margin/free_floor check, and
                // (in split mode with distinct compute cards) the partner StqPeerPrefill footprint so opportunistic
                // dequant batching and ring widening never cut chunk size, trigger extra lending, or disable peers.
                bool has_split_partner = false;
                for (int c = 0; c < m_.cards(); ++c)
                    if (m_.card_device(c) != device_) {
                        has_split_partner = true;
                        break;
                    }
                const uint64_t peer_room =
                    has_split_partner ? floor_b + prefillp::split_stq_peer_headroom(m_.prompt_dims(), cap_) : 0ull;
                const uint64_t headroom = std::max<uint64_t>({prefillp::kMargin, floor_b, peer_room}) + (128ull << 20);
                const uint64_t base_need = rem_ws + extra_mixed_stage + headroom;
                const uint64_t avail_extra = free_b > base_need ? free_b - base_need : 0ull;
                const prefillp::StqStagePlan sp = prefillp::plan_stq_stage_ring(
                    avail_extra, dq_pair_bytes, (uint64_t) slot_, kStqDqBatch,
                    /*prefer_ring=*/cap_ <= prefillp::kStqShortChunk);
                want_ring = sp.ring_slots;
                if (sp.dq_batch > 1) {
                    const size_t dev_mark = dev_.size();
                    const uint64_t bytes_mark = dev_bytes_;
                    bool batch_ok = true;
                    for (int i = 0; i < 2 && batch_ok; ++i) {
                        for (int j = 1; j < sp.dq_batch && batch_ok; ++j) {
                            batch_ok = dev(dq_gu_[i][j], 2 * ff * n * sizeof(uint16_t)) &&
                                       dev(dq_dn_[i][j], n * ff * sizeof(uint16_t));
                        }
                    }
                    if (batch_ok) {
                        stq_dq_batch_ = sp.dq_batch;
                    } else {
                        (void) cudaGetLastError();
                        while (dev_.size() > dev_mark) {
                            cudaFree(dev_.back());
                            dev_.pop_back();
                        }
                        dev_bytes_ = bytes_mark;
                        for (int i = 0; i < 2; ++i)
                            for (int j = 1; j < sp.dq_batch; ++j) dq_gu_[i][j] = dq_dn_[i][j] = nullptr;
                    }
                }
            }
            bool ring_ok = dev(stq_ring_blobs_, slot_ * (size_t) want_ring);
            if (!ring_ok && want_ring > prefillp::kStqRingMinSlots) {
                (void) cudaGetLastError();
                want_ring = prefillp::kStqRingMinSlots;
                ring_ok = dev(stq_ring_blobs_, slot_ * (size_t) want_ring);
            }
            ok = ok && ring_ok;
            if (ok) {
                stq_ring_ready_.assign((size_t) want_ring, nullptr);
                stq_ring_free_.assign((size_t) want_ring, nullptr);
                for (int s = 0; s < want_ring && ok; ++s) {
                    ok = cudaEventCreateWithFlags(&stq_ring_ready_[(size_t) s], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&stq_ring_free_[(size_t) s], cudaEventDisableTiming) == cudaSuccess;
                }
                if (ok) stq_ring_.init(want_ring);
            }
        }
        ok = ok && dev(blas_ws_, prefillp::kStqCublasWorkspace) &&
             cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS &&
             cublasSetWorkspace(blas_, blas_ws_, prefillp::kStqCublasWorkspace) == CUBLAS_STATUS_SUCCESS;
    }
    ok = ok && pin(h_ids_, E * 4);
    for (int i = 0; i < 2; ++i) {
        ok = ok && pin(h_tok_[i], E * 4) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
             cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
    }
    for (int i = 0; i < 2; ++i) {
        Stage& b = stage_[i];
        b.host = host.stage[i];
        ok = ok && (all_stq_ || dev(b.blobs, slot_ * (size_t) kStageExperts)) && dev(b.tok, R * 4) &&
             dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
             pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&x_f16_ev_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&cpu_hrows_done_ev_, cudaEventDisableTiming) == cudaSuccess &&
         core::warm_pcie_d2h_fence(device_) == cudaSuccess;
    if (!ok) {
        err = "out of memory for the prefill expert buffers";
        return false;
    }
    mmq::iota(ident_, (int64_t) E, nullptr);
    cudaDeviceSynchronize();
    // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
    // for the expert copies queued on the card
    std::vector<std::pair<int, int64_t>> routed, all, pointers;
    auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
        if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
    };
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) continue;
        add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
        add(routed, e.d_type, g_.n_embd);
        if (mmq::read_past_bytes(e.gu_type, g_.n_embd) == 0 && mmq::read_past_bytes(e.d_type, g_.n_ff_exp) == 0) {
            add(pointers, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(pointers, e.d_type, g_.n_embd);
        }
    }
    all = routed;
    const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
    const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                     {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
    for (int il = 0; il < g_.n_layers; ++il)
        for (const auto& [name, rows] : shexp)
            if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
    auto pointer_weights = [&](int t, int64_t rows) {
        return std::find(pointers.begin(), pointers.end(), std::make_pair(t, rows)) != pointers.end();
    };
    for (const auto& [t, rows] : all) mmq::load(t, rows, pointer_weights(t, rows));
    if (tier_->peer_share())   // every second card runs its block's prompt products
        for (const auto& p : tier_->peers()) {
            const core::OnDevice od(p->device());
            for (const auto& [t, rows] : routed) mmq::load(t, rows, pointer_weights(t, rows));
        }
    // --gpu-mode peer / split+peer: every second card computes the STQ/EXL3 experts of the layers it holds beside the
    // owning compute card; a card whose buffers do not fit falls back to the compute card staging its experts.
    if (has_stq_ && tier_ && tier_->peer()) {
        uint64_t max_blob = 0;
        for (const ExpertLayer& e : m_.pack().experts) {
            if (!layer_is_exl3(e)) continue;
            for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
        }
        stq_peers_.resize(tier_->peers().size());
        for (size_t c = 0; c < tier_->peers().size(); ++c) {
            StqPeerPrefill::Dims dims;
            dims.main_device = device_;
            dims.peer_device = tier_->peers()[c]->device();
            dims.n_embd = g_.n_embd;
            dims.n_ff = g_.n_ff_exp;
            dims.max_tokens = cap_;
            dims.max_rows = (int64_t) cap_ * g_.n_used;
            dims.max_blob_bytes = max_blob;
            dims.peer_reserve_bytes = tier_->peer_reserve_bytes(c);
            // In split+peer, earlier compute cards open StqPeerPrefill before later cards on the same shared peer GPU:
            // hold back the remaining cards' minimum prefill footprints so earlier cards do not consume all headroom.
            const int my_card = m_.card_of(tier_lo_);
            if (m_.cards() > 1 && my_card + 1 < m_.cards())
                dims.peer_reserve_bytes += (uint64_t) (m_.cards() - 1 - my_card) * StqPeerPrefill::min_reserve_bytes(dims);
            dims.enable_reduce = (tier_->peer_homes() == 0);
            dims.allow_fp16_x = (x_f16_ != nullptr);
            dims.reproducible = m_.tiers().reproducible;
            auto sp = std::make_unique<StqPeerPrefill>();
            std::string pe;
            if (!sp->open(dims, pe)) {
                basalt::log::warn("basalt deepseek41",
                                  "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                                  dims.peer_device, pe.c_str());
                continue;
            }
            if (sp->fp16_x_only()) {
                basalt::log::info("basalt deepseek41",
                                  "peer STQ prefill on card %d opened in FP16-activation mode (tight peer VRAM)",
                                  dims.peer_device);
            }
            stq_peers_[c] = std::move(sp);
        }
    }
    return true;
}

void PrefillFfnImpl::chunk_layers(const std::vector<int>& tokens) {
    core::OnDevice here(device_);
    if (ids_staged_layer_ >= 0) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    }
    if (has_stq_) reset_stq_ring(/*sync_streams=*/stq_ring_.has_any_valid());
    run_layers_ = (int) tokens.size();
    layer_tokens_ = tokens;
    hist_segs_.clear();
    if (has_stq_ && run_layers_ > 0) prefetch_stq_layer(tier_lo_, /*keep_layer=*/-1);
}

void PrefillFfnImpl::cancel_peer_prepared() {
    if (split_share_) split_share_->cancel_prepared();
    if (tier_ && tier_->peer_share()) {
        std::vector<prefill::PeerShare*> seen;
        for (int tl = 0; tl < tier_n_; ++tl) {
            if (prefill::PeerShare* sh = tier_->share_for(tl)) {
                if (std::find(seen.begin(), seen.end(), sh) == seen.end()) {
                    seen.push_back(sh);
                    sh->cancel_prepared();
                }
            }
        }
    }
}

void PrefillFfnImpl::abort_chunk() {
    core::OnDevice here(device_);
    cancel_peer_prepared();
    stop_prefetch();
    ahead_ = false;
    ahead_primed_ = false;
    if (ids_staged_layer_ >= 0) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    }
    if (copy_) cudaStreamSynchronize(copy_);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    stq_ring_.reset();
    if (cpu_hrows_pending_ && cpu_hrows_done_ev_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
}

void PrefillFfnImpl::detach() {
    core::OnDevice here(device_);
    cancel_peer_prepared();
    stop_prefetch();
    if (copy_) cudaStreamSynchronize(copy_);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    if (cpu_hrows_pending_ && cpu_hrows_done_ev_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    for (int i = 0; i < 2; ++i) {
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
        if (dq_done_[i]) cudaEventSynchronize(dq_done_[i]);
        if (dq_free_[i]) cudaEventSynchronize(dq_free_[i]);
    }
    for (Stage& b : stage_) {
        if (b.copied) cudaEventSynchronize(b.copied);
        if (b.done) cudaEventSynchronize(b.done);
    }
    for (Stage& b : dstage_) {
        if (b.copied) cudaEventSynchronize(b.copied);
        if (b.done) cudaEventSynchronize(b.done);
    }
    for (cudaEvent_t e : stq_ring_ready_)
        if (e) cudaEventSynchronize(e);
    for (cudaEvent_t e : stq_ring_free_)
        if (e) cudaEventSynchronize(e);
    stq_ring_.reset();
    for (const auto& o : pf_out_) pf_events_.push_back(o.first);
    pf_out_.clear();
    pf_ready_ = 0;
    pf_released_ = 0;
    pf_failed_ = false;
    pf_stop_ = false;
    issued_ = 0;
    consumed_ = 0;
    ops_ = nullptr;
    tier_ = nullptr;
    tier_tried_ = false;
    split_share_ = nullptr;
    split_rates_ = {};
    split_stq_ = nullptr;
    split_stq_rates_ = {};
    ahead_ = false;
    ahead_primed_ = false;
    ids_staged_layer_ = -1;
    ids_staged_tokens_ = 0;
    ids_x_f16_ready_ = false;
    ids_x_f16_scaled_ = false;
    run_layers_ = 0;
    layer_tokens_.clear();
    on_peer_.clear();
    route_hist_.clear();
    hist_segs_.clear();
}

bool PrefillFfnImpl::rebind(LayerOps& ops, std::string& err) {
    detach();
    ops_ = &ops;
    tier_tried_ = true;
    tier_ = ops_->expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        ops_ = nullptr;
        tier_tried_ = false;
        return false;
    }
    return true;
}

void PrefillFfnImpl::prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x) {
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    if (ids_staged_layer_ >= 0) cudaEventSynchronize(ids_ev_out_);
    ids_x_f16_ready_ = false;
    ids_x_f16_scaled_ = false;
    cudaEventRecord(ids_ev_in_, st);
    cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0);
    const size_t ids_bytes = (size_t) T * (size_t) g_.n_used * sizeof(int32_t);
    cudaMemcpyAsync(h_ids_, ids, ids_bytes, cudaMemcpyDeviceToHost, ids_st_);
    (void) core::flush_d2h_tail(h_ids_, ids_bytes, ids_st_);
    cudaEventRecord(ids_ev_out_, ids_st_);
    if (x && has_stq_ && x_f16_ && T >= 64 && layer_is_exl3(m_.pack().experts[(size_t) il]) &&
        stq_peer_for(il - tier_lo_) != nullptr) {
        const auto path = prefill::stq_fp16::select_stq_prefill_path(
            g_.n_embd, g_.n_ff_exp, g_.clamp_exp[(size_t) il], m_.tiers().reproducible,
            prefill::stq_fp16::device_cc_cached(device_));
        if (path != prefill::stq_fp16::StqPrefillPath::CublasF32 && x_scale_) {
            prefill::stq_fp16::cast_f32_to_f16_rowscaled(x, x_f16_, x_scale_, T, g_.n_embd, st);
            ids_x_f16_scaled_ = true;
        } else {
            cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) g_.n_embd, st);
        }
        cudaEventRecord(x_f16_ev_, st);
        ids_x_f16_ready_ = true;
    }
    ids_staged_layer_ = il;
    ids_staged_tokens_ = T;
    if (has_stq_ && tier_ && il >= 0 && (size_t) il < m_.pack().experts.size() &&
        layer_is_exl3(m_.pack().experts[(size_t) il]) && T >= prefillp::kStqAheadMinTokens &&
        stq_ring_.capacity() >= prefillp::kStqAheadMinSlots && stq_ring_.count_layer(il) == 0) {
        prefetch_stq_layer(il, /*keep_layer=*/il, /*override_tokens=*/T);
    }
    if (il == tier_lo_) {
        stop_prefetch();
        ahead_ = false;
        ahead_primed_ = true;
        if (!has_stq_ && tier_ && (int64_t) T * g_.n_used >= prefillp::kAheadPairs) {
            ahead_ = start_ahead();
            if (ahead_) {
                const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
                const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
                std::string ignored;
                while (issued_ < target) {
                    if (!issue_next(ignored)) break;
                }
            }
        }
    }
}

bool PrefillFfnImpl::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
            std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    cudaStream_t st = (cudaStream_t) stream;
    if (!tier_ && !tier_tried_ && ops_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_->expert_tier(terr);
        if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
    }
    if (layer_is_exl3(el)) {
        ahead_primed_ = false;
        if (m_.cards() > 1 && (run_layers_ <= 0 || il == tier_lo_ + run_layers_ - 1) && !wait_cpu_rows(err))
            return false;
        return routed_stq(il, T, x, ids, w, out, st, err);
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    if (il == tier_lo_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
        stop_prefetch();
        ahead_ = false;
        if (!has_stq_ && tier_ && (int64_t) T * K >= prefillp::kAheadPairs) ahead_ = start_ahead();
    }
    ahead_primed_ = false;
    if (ahead_) return routed_ahead(il, T, x, ids, w, out, st, err);
    if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    } else {
        cudaStreamSynchronize(st);
        basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
    }
    const int buf = il & 1;
    cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = h_map_[buf];
    std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    record_route_hist(il, T, by);
    std::vector<int> used;
    for (int e = 0; e < g_.n_expert; ++e)
        if (!by[(size_t) e].empty()) used.push_back(e);
    Share share;
    if (tier_ && !plan_share(il, T, x, w, by, used, share, map_h, stream, err)) return false;
    std::vector<uint8_t> exp_tiers((size_t) g_.n_expert,
                                   static_cast<uint8_t>(prefillp::ExpertReadinessTier::File));
    if (used.size() > 1 && !m_.tiers().reproducible) {
        const int tl = il - tier_lo_;
        if (tier_) {
            for (int e : used) {
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                exp_tiers[(size_t) e] = static_cast<uint8_t>(
                    prefillp::expert_readiness_tier(src.dev != nullptr, src.pinned != nullptr, src.peer != nullptr));
            }
        }
        prefillp::sort_prefill_experts_by_readiness(
            used,
            [&](int e) { return static_cast<prefillp::ExpertReadinessTier>(exp_tiers[(size_t) e]); },
            [&](int e) { return (int64_t) by[(size_t) e].size(); });
    }

    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
    if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

    // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
    int64_t pos = 0;
    size_t bnd_off = 0;
    constexpr uint8_t kVramTier = static_cast<uint8_t>(prefillp::ExpertReadinessTier::Vram);
    for (size_t b0 = 0; b0 < used.size();) {
        // experts of this launch: up to kStageExperts, up to max_rows_ rows; keep VRAM-resident experts in their own
        // leading launch(es) so they start computing without waiting on RAM/file H2D staging
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        const bool vram_batch = exp_tiers[(size_t) used[b0]] == kVramTier;
        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
            const int cand = used[b0 + (size_t) nb];
            if (nb > 0 && vram_batch && exp_tiers[(size_t) cand] != kVramTier) break;
            const int64_t c = (int64_t) by[(size_t) cand].size();
            if (nb > 0 && rows + c > max_rows_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ & 1];
        cudaEventSynchronize(B.copied);                  // the pinned staging of the launch before last is free
        cudaStreamWaitEvent(copy_, B.done, 0);           // so is its device buffer
        std::vector<int> from_file;
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            uint8_t* dst = B.blobs + staged_stride(el) * (size_t) q;
            core::ExpertTier::Source src;
            if (tier_) src = tier_->locate(il - tier_lo_, e);
            if (src.dev && zero_copy) {
                B.h_w_gu[q] = src.dev;
                B.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
            } else if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, L.bytes, cudaMemcpyDeviceToDevice, copy_);
                B.h_w_gu[q] = dst;
                B.h_w_dn[q] = dst + L.down_off;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, L.bytes, cudaMemcpyHostToDevice, copy_);
                B.h_w_gu[q] = dst;
                B.h_w_dn[q] = dst + L.down_off;
            } else {
                from_file.push_back(q);
                B.h_w_gu[q] = dst;
                B.h_w_dn[q] = dst + L.down_off;
            }
        }
        if (!from_file.empty()) {
            std::atomic<bool> read_ok{true};
            std::atomic<size_t> next{0};
            auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1)) < from_file.size();) {
                    const int q = from_file[i];
                    const int e = used[b0 + (size_t) q];
                    const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                    if (!platform::pread_all(m_.experts_fd(), B.host + slot_ * (size_t) q, L.bytes, off)) read_ok = false;
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min<int>(kReadThreads, (int) from_file.size()); ++i) th.emplace_back(worker);
            worker();
            for (std::thread& t : th) t.join();
            if (!read_ok) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            for (int q : from_file)
                cudaMemcpyAsync(B.blobs + staged_stride(el) * (size_t) q, B.host + slot_ * (size_t) q, L.bytes,
                                cudaMemcpyHostToDevice, copy_);
        }
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.h_w_gu, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            cudaMemcpyAsync(B.w_dn, B.h_w_dn, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(B.copied, copy_);
        int32_t* const tok_h = h_tok_[buf] + pos;
        int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
        int32_t tok_n = 0;
        bnd_h[0] = 0;
        for (int q = 0; q < nb; ++q) {
            for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                map_h[(size_t) p] = (int32_t) (pos + tok_n);
                tok_h[tok_n++] = p / K;
            }
            bnd_h[q + 1] = tok_n;
        }
        cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        int32_t* const bnd_d = bnd_all_ + bnd_off;
        cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
        bnd_off += (size_t) (nb + 1);
        cudaStreamWaitEvent(st, B.copied, 0);
        mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
        mmq::Product p;
        p.w = zero_copy ? nullptr : B.blobs;
        p.w_ptrs = zero_copy ? B.w_gu : nullptr;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) g_.n_ff_exp;
        p.w_cols = g_.n_embd;
        p.expert_bytes = staged_stride(el);
        p.n = nb;
        p.xq = xq1_;
        p.bounds = bnd_d;
        p.ids = ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
        ctx_.run(p, st);
        const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
        mmq::Product d;
        d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
        d.w_ptrs = zero_copy ? B.w_dn : nullptr;
        d.type = el.d_type;
        d.w_rows = g_.n_embd;
        d.w_cols = g_.n_ff_exp;
        d.expert_bytes = staged_stride(el);
        d.n = nb;
        d.xq = xq2_;
        d.bounds = bnd_d;
        d.ids = ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = rows_;
        d.ld_dst = g_.n_embd;
        ctx_.run(d, st);
        cudaEventRecord(B.done, st);
        b0 += (size_t) nb;
        pos += rows;
    }
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1)   // the pinned staging is shared: the card's DMA out
        cudaStreamSynchronize(copy_);                         // of it must end before the other card stages into it
    if (!finish_share(share, stream, err)) return false;
    if (m_.cards() > 1 && (run_layers_ <= 0 || il == tier_lo_ + run_layers_ - 1) && !wait_cpu_rows(err))
        return false;
    cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, share.peer_acc);
    return true;
}

bool PrefillFfnImpl::shared(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    core::OnDevice here(device_);
    auto Tn = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
        err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
        return false;
    }
    float* sg = gu_;
    float* su = gu_ + (size_t) shared_rows_ * nf;
    namespace dtc = basalt::prefill::dense_tc;
    const bool rep = m_.tiers().reproducible;
    const size_t sg_su_off = ((size_t) shared_rows_ * 2 * (size_t) nf * sizeof(float) + 255u) & ~size_t(255u);
    void* const gu_tail = gu_bytes_ > sg_su_off ? (reinterpret_cast<uint8_t*>(gu_) + sg_su_off) : nullptr;
    const size_t gu_tail_bytes = gu_bytes_ > sg_su_off ? (gu_bytes_ - sg_su_off) : 0;
    void* const tc_scr_gu = gu_tail_bytes >= xq1_bytes_ ? gu_tail : xq1_;
    const size_t tc_scr_gu_bytes = gu_tail_bytes >= xq1_bytes_ ? gu_tail_bytes : xq1_bytes_;
    // the three dense products over sub-chunks of shared_rows_ tokens (native TC when eligible, else MMQ)
    for (int t0 = 0; t0 < T; t0 += shared_rows_) {
        const int nc = std::min(shared_rows_, T - t0);
        const float* const xt = x + (size_t) t0 * n;
        const int32_t b[2] = {0, nc};
        bool sbnd_set = false;
        auto ensure_sbnd = [&] {
            if (!sbnd_set) {
                put_words(b, sbnd_, 2, stream);
                sbnd_set = true;
            }
        };
        const bool gt_tc = dtc::try_dense_tc(dtc::ProjRole::SharedGateUp, il, gt->ptr, gt->type, xt, sg, nf, n, nc, rep,
                                             tc_scr_gu, tc_scr_gu_bytes, stream);
        bool xq1_has_gt = false;
        if (!gt_tc) {
            ensure_sbnd();
            mmq::quantize(xt, nullptr, xq1_, gt->type, n, n, nc, stream);
            dense(gt, nf, n, xq1_, nc, sg, stream);
            xq1_has_gt = true;
        }
        if (!dtc::try_dense_tc(dtc::ProjRole::SharedGateUp, il, up->ptr, up->type, xt, su, nf, n, nc, rep, tc_scr_gu,
                               tc_scr_gu_bytes, stream)) {
            ensure_sbnd();
            if (!xq1_has_gt || up->type != gt->type || tc_scr_gu == xq1_)
                mmq::quantize(xt, nullptr, xq1_, up->type, n, n, nc, stream);
            dense(up, nf, n, xq1_, nc, su, stream);
        }
        const int cc = basalt::prefill::stq_fp16::device_cc_cached(device_);
        const bool try_dn_tc =
            dtc::select_backend(dtc::ProjRole::SharedDown, il, dn->type, n, nf, nc, cc, rep) != dtc::DenseTcBackend::None;
        bool dn_done = false;
        if (try_dn_tc) {
            swiglu_separate_clamped(sg, su, sg, nc, nf, g_.clamp_shexp[(size_t) il], stream);
            // After in-place SwiGLU, only rows [0, nc) of `sg` are live (`su` and any unused tail of `sg` are dead);
            // mxfp8_transient_gemm only reads rows [0, nc) of `sg`, so `gu_ + sg_off` is disjoint transient scratch.
            const size_t sg_off = ((size_t) nc * (size_t) nf * sizeof(float) + 255u) & ~size_t(255u);
            const size_t gu_rem = gu_bytes_ > sg_off ? (gu_bytes_ - sg_off) : 0;
            void* const dn_scr = gu_rem >= xq1_bytes_ ? (reinterpret_cast<uint8_t*>(gu_) + sg_off) : xq1_;
            const size_t dn_scr_bytes = gu_rem >= xq1_bytes_ ? gu_rem : xq1_bytes_;
            dn_done = dtc::try_dense_tc(dtc::ProjRole::SharedDown, il, dn->ptr, dn->type, sg, out + (size_t) t0 * n, n,
                                        nf, nc, rep, dn_scr, dn_scr_bytes, stream);
            if (!dn_done) {
                ensure_sbnd();
                mmq::quantize(sg, nullptr, xq2_, dn->type, nf, nf, nc, stream);
                dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
                dn_done = true;
            }
        }
        if (!dn_done) {
            ensure_sbnd();
            mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
            dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
        }
        m_.apply_proj_edit(il, ProjEditSite::FfnSharedDown, out + (size_t) t0 * n, nc, stream);
    }
    return true;
}

void PrefillFfnImpl::set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) {
    split_share_ = share;
    split_rates_ = rates;
}

void PrefillFfnImpl::set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) {
    split_stq_ = peer;
    split_stq_rates_ = rates;
}

bool PrefillFfnImpl::dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(type, rows) || mmq::q8_bytes(shared_rows_, cols) > xq1_bytes_) return false;
    for (int t0 = 0; t0 < T; t0 += shared_rows_) {
        const int nc = std::min(shared_rows_, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
        basalt::prefill::mmq::Product p;
        p.w = w;
        p.type = type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
        p.n = 1;
        p.xq = xq1_;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = out + (size_t) t0 * rows;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }
    return true;
}

// y[nc][rows] = x . W^T over bounds {0, nc}
void PrefillFfnImpl::dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream) {
    basalt::prefill::mmq::Product p;
    p.w = w->ptr;
    p.type = w->type;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w->type, rows, cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = sbnd_;
    p.ids = ident_;
    p.total_rows = nc;
    p.max_rows = nc;
    p.dst = dst;
    p.ld_dst = rows;
    ctx_.run(p, stream);
}

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<PrefillFfnImpl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
