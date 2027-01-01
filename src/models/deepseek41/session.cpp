// src/models/deepseek41/session.cpp - Session construction, card setup, the drafter, the split hand-offs and the carried feature slots.
#include "models/deepseek41/session_internal.hpp"
#include "basalt/core/green_ctx.hpp"

namespace basalt::models::deepseek41 {

Session::~Session() {
    m_.solo_graph_owner().relinquish(this);
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        if (drafter_ && c == drafter_card_ && stream_) drafter_->after_staging(stream_);
        if (stream_) cudaStreamSynchronize(stream_);
        if (mix_st_) cudaStreamSynchronize(mix_st_);
        if (eng_st_) cudaStreamSynchronize(eng_st_);
        if (row_st_) cudaStreamSynchronize(row_st_);
    }
    set_card(0);
    for (auto& reads : eread_)   // reads still out land in eraw_ before it goes
        for (ngram::PleReader::Ticket& t : reads) finish_read(t);
    vis_.reset();
    const bool was_shared = (prefill_ && m_.is_shared_prefill(prefill_)) ||
                            (m_.held_prompt().owner == this && !m_.held_prompt().between_hold);
    m_.held_prompt().clear_if(this);
    if (prefill_) {
        prefill_->detach();
        prefill_.reset();
    }
    if (was_shared) m_.clear_shared_prefill();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        op_[(size_t) c].reset();
    }
    for (int c = 0; c < nc_; ++c) free_card(c);
    if (head_q8_) {
        core::OnDevice here(cs_[(size_t) head_].dev);
        cudaFree(head_q8_);
        head_q8_ = nullptr;
    }
    for (float* h : erow_h_) cudaFreeHost(h);
    if (h_next_) cudaFreeHost(h_next_);
    if (h_emb_) cudaFreeHost(h_emb_);
    if (h_drawn_) cudaFreeHost(h_drawn_);
}

// Releases every instantiated solo head/tail CUDA graph owned by this session across all cards, keeping
// vector sizes intact so future captures reuse the same slots. Synchronizes every stream that may still have
// an in-flight graph replay before calling cudaGraphExecDestroy, and restores both `card_` and the caller's
// current CUDA device.
void Session::release_solo_graphs() {
    if (!has_solo_graphs_) return;
    int prev_dev = -1;
    (void) cudaGetDevice(&prev_dev);
    const int prev_card = card_;
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        core::OnDevice here(cs_[(size_t) c].dev);
        if (stream_) (void) cudaStreamSynchronize(stream_);
        if (mix_st_) (void) cudaStreamSynchronize(mix_st_);
        if (eng_st_) (void) cudaStreamSynchronize(eng_st_);
        if (row_st_) (void) cudaStreamSynchronize(row_st_);
        for (cudaGraphExec_t& e : head_g_) {
            if (e) {
                (void) cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        for (cudaGraphExec_t& e : tail_g_) {
            if (e) {
                (void) cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
    }
    set_card(prev_card);
    if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    has_solo_graphs_ = false;
}

// One card's streams, graphs and buffers, freed with that card current: a graph belongs to the context of the
// card whose layer it replays, and a buffer to the device it was allocated on.
void Session::free_card(int c) {
    set_card(c);
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    for (cudaGraphExec_t e : head_g_)
        if (e) cudaGraphExecDestroy(e);
    head_g_.clear();
    for (cudaGraphExec_t e : tail_g_)
        if (e) cudaGraphExecDestroy(e);
    tail_g_.clear();
    has_solo_graphs_ = false;
    for (cudaEvent_t e : mix_ev_)
        if (e) cudaEventDestroy(e);
    if (mix_st_) cudaStreamDestroy(mix_st_);
    for (cudaEvent_t& e : eng_ev_)
        if (e) cudaEventDestroy(e);
    eng_ev_.clear();
    if (eng_go_) cudaEventDestroy(eng_go_);
    if (eng_st_) cudaStreamDestroy(eng_st_);
    if (feat_ev_) cudaEventDestroy(feat_ev_);
    if (feat_xfer_ev_) cudaEventDestroy(feat_xfer_ev_);
    if (stage_ev_) cudaEventDestroy(stage_ev_);
    if (c == head_ && dfly_ev_) { cudaEventDestroy(dfly_ev_); dfly_ev_ = nullptr; }
    for (cudaEvent_t e : row_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : pred_ev_)
        if (e) cudaEventDestroy(e);
    if (row_st_) cudaStreamDestroy(row_st_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    nc_ = m_.cards();
    split_ = nc_ > 1;
    head_ = m_.head_card();
    draws_.init((int) g_.n_vocab, [this](size_t bytes) -> void* {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return nullptr;
        allocs_.push_back(v);
        return v;
    });
    drafter_card_ = split_ ? m_.drafter_card() : 0;   // init_drafter lets an explicit --drafter-device override it
    for (int c = 0; c < nc_; ++c) cs_[(size_t) c].dev = m_.card_device(c);
    if (split_) {
        for (int a = 0; a < nc_; ++a) {
            for (int b = 0; b < nc_; ++b) {
                if (a == b || cs_[(size_t) a].dev == cs_[(size_t) b].dev) continue;
                peer_pair_[a][b] = core::peer_access_verified(cs_[(size_t) a].dev, cs_[(size_t) b].dev) &&
                                   core::peer_access_verified(cs_[(size_t) b].dev, cs_[(size_t) a].dev);
            }
        }
        for (int c = 0; c + 1 < nc_; ++c) peer_[c] = peer_pair_[c][c + 1];
    }
    dump_dir_ = m_.diag_dump();
    const char* no_bg = std::getenv("BASALT_NO_BATCH_GRAPHS");
    use_batch_graphs_ = dump_dir_.empty() && !(no_bg && no_bg[0] && no_bg[0] != '0');
    const EngramInfo& en = m_.pack().engram;
    constexpr int W = kMaxWindow;
    const size_t cols = (size_t) en.hash.n_cols() * 256;
    eids_.resize((size_t) en.hash.n_cols() * W);
    erows_.resize(eids_.size());
    eraw_.assign(en.layers.size(), std::vector<uint8_t>(eids_.size() * en.row_bytes));
    eread_.resize(en.layers.size());
    efirst_ = (size_t) (std::min_element(en.layers.begin(), en.layers.end()) - en.layers.begin());
    for (size_t k = 0; k < en.layers.size(); ++k) {   // the dequantized rows: one host piece both cards read
        float* h = nullptr;
        if (cudaHostAlloc((void**) &h, cols * W * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            err = "out of host memory for the Engram rows";
            return false;
        }
        erow_h_.push_back(h);
    }
    if (cudaHostAlloc((void**) &h_next_, (size_t) W * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_emb_, (size_t) g_.n_embd * W * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
        err = "out of pinned host memory for the session";
        return false;
    }
    // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second
    // builds card 1's, and the session is back on card 0 when they are done.
    if (!init_drafter(err)) return false;   // first: the cards' regions hold its feature rows
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        if (!init_card(c, err)) return false;
    }
    set_card(0);
    if (drafter_) {
        for (int c = 0; c < nc_; ++c) {
            set_card(c);
            if (cudaEventCreateWithFlags(&feat_ev_, cudaEventDisableTiming) != cudaSuccess ||
                (split_ && cudaEventCreateWithFlags(&feat_xfer_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "out of memory for the drafter's feature rows";
                return false;
            }
        }
        set_card(0);
    }
    // Shared host staging on card 0 (drafter features) and per-cut triple-buffered hand-off buffers on each producer card.
    WindowRows& wr0 = *rows_[0];
    if (drafter_ && !wr0.h_dfeat && !wr0.host(wr0.h_dfeat, (size_t) drafter_->feature_floats() * kDsparkWindow)) {
        err = "out of memory for the drafter's feature rows";
        return false;
    }
    if (split_ && drafter_ && !wr0.h_feat &&
        !wr0.host(wr0.h_feat, feat_layers_.size() * (size_t) m_.batch_rows() * (size_t) g_.n_embd)) {
        err = "out of pinned memory for the split feature hand-off";
        return false;
    }
    if (split_) {
        const size_t B = (size_t) m_.batch_rows();
        const size_t n = (size_t) g_.n_embd;
        const uint64_t lat_b = ctxp::latent_row_bytes(m_.cache_format());
        const uint64_t idx_b = ctxp::index_row_bytes(m_.cache_format());
        const auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
        for (int c = 0; c + 1 < nc_; ++c) {
            WindowRows& wrc = *rows_[(size_t) c];
            const bool has_rep = m_.replicated_kv_layer(c + 1) >= 0;
            const bool need_host = !peer_[c] && cs_[(size_t) c].dev != cs_[(size_t) c + 1].dev;
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!wrc.handoff_x[0]) {
                size_t hoff = 0;
                const auto hres = [&](size_t b) { const size_t o = hoff; hoff += al256(b); return o; };
                size_t ox[WindowRows::kHandoffSlots] = {}, ocf[WindowRows::kHandoffSlots] = {};
                size_t ocd[WindowRows::kHandoffSlots] = {}, ocdn[WindowRows::kHandoffSlots] = {};
                for (int slot = 0; slot < WindowRows::kHandoffSlots; ++slot) {
                    ox[slot] = hres(B * kHcMult * n * sizeof(float));
                    ocf[slot] = hres(B * kHcCoef * sizeof(float));
                    if (has_rep) {
                        ocd[slot] = hres(B * kMaxCandBlocks * sizeof(int32_t));
                        ocdn[slot] = hres(B * sizeof(int32_t));
                    }
                }
                uint8_t* hslab = nullptr;
                if (!wrc.buf(hslab, hoff + 256u)) {
                    err = "out of device memory for the split hand-off staging";
                    return false;
                }
                for (int slot = 0; slot < WindowRows::kHandoffSlots; ++slot) {
                    wrc.handoff_x[slot] = (float*) (hslab + ox[slot]);
                    wrc.handoff_coef[slot] = (float*) (hslab + ocf[slot]);
                    if (has_rep) {
                        wrc.handoff_cand[slot] = (int32_t*) (hslab + ocd[slot]);
                        wrc.handoff_cand_n[slot] = (int32_t*) (hslab + ocdn[slot]);
                    }
                }
            }
            for (int slot = 0; slot < WindowRows::kHandoffSlots; ++slot) {
                if (need_host && !wrc.h_handoff[slot]) {
                    if (!wrc.host(wrc.h_handoff[slot], B * kHcMult * n) || !wrc.host(wrc.h_coef[slot], B * kHcCoef)) {
                        err = "out of pinned memory for the split hand-off";
                        return false;
                    }
                    if (has_rep &&
                        (!wrc.host(wrc.h_cand[slot], B * kMaxCandBlocks) || !wrc.host(wrc.h_cand_n[slot], B) ||
                         !wrc.host(wrc.h_kv_rep[slot], B * lat_b) || !wrc.host(wrc.h_ik_rep[slot], B * idx_b))) {
                        err = "out of pinned memory for the split KV replication staging";
                        return false;
                    }
                }
            }
        }
    }
    h_dfeat_ = wr0.h_dfeat;
    h_feat_ = wr0.h_feat;
    return true;
}

// One card's streams, events, decode rows, Engram pieces, graphs and layer state, on that card's device.
bool Session::init_card(int card, std::string& err) {
    // Opt-in disjoint 2-way CUDA Green Contexts (--green-ctx / BASALT_GREEN_CTX=1, default off).
    if (core::green_ctx_enabled()) (void) core::maybe_device_green_ctx(cs_[(size_t) card].dev);
    // the layer's chain runs ahead of the mixes branch, one step below the attention's branches, which hold the chain
    // up on the compressor's layers (graph nodes keep their stream's priority)
    int least = 0, greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest < least ? greatest + 1 : greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&mix_st_, cudaStreamNonBlocking, least) != cudaSuccess) {
        err = "cannot create a CUDA stream";
        return false;
    }
    for (cudaEvent_t& e : mix_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create a CUDA event";
            return false;
        }
    const size_t n = (size_t) g_.n_embd;
    head_g_.assign((size_t) g_.n_layers * 2 * kMaxWindow * 2, nullptr);   // [lossy][T - 1][layer][with previous tail]
    tail_g_.assign((size_t) g_.n_layers * kMaxWindow, nullptr);
    constexpr int W = kMaxWindow;
    // the session's own rows that live with its conversation, in the card's region of it: the logits on the head card,
    // the drafter's feature rows on every card whose target layers tap them
    const uint64_t logits_b = m_.session_rows_bytes(card, true), dfeat_b = m_.session_rows_bytes(card) - logits_b;
    op_[card] = make_kernel_ops(m_, err, card, logits_b + dfeat_b);
    ops_ = op_[card].get();
    if (!ops_) return false;
    if (logits_b) logits_ = (float*) ops_->fixed_extra();
    if (dfeat_b) dfeat_ = (float*) ((uint8_t*) ops_->fixed_extra() + logits_b);
    if (dfly_ && card == head_) {
        if (!ops_->enable_dfly_tap(dfly_->config().target_index_layers, err)) return false;
        if (!buf(dfly_hid_, (size_t) W * n) ||
            cudaEventCreateWithFlags(&dfly_ev_, cudaEventDisableTiming) != cudaSuccess) {
            err = "out of device memory for DFly2 hidden tap";
            return false;
        }
    }
    const EngramInfo& en = m_.pack().engram;
    const size_t cols = (size_t) en.hash.n_cols() * 256;
    // the card's window rows, made by the first session on it (packed into one 256B-aligned slab)
    std::shared_ptr<void>& shared = m_.window_rows(card);
    if (!shared) {
        auto w = std::make_shared<WindowRows>();
        w->dev = cs_[(size_t) card].dev;
        const int B = m_.batch_rows();
        const auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
        size_t off = 0;
        const auto res = [&](size_t b) { const size_t o = off; off += al256(b); return o; };
        const size_t o_x = res(4 * n * B * sizeof(float)), o_x2 = res(4 * n * B * sizeof(float));
        const size_t o_cur = res(n * B * sizeof(float)), o_norm = res(n * B * sizeof(float));
        const size_t o_ao = res(n * B * sizeof(float)), o_mo = res(n * B * sizeof(float));
        const size_t o_so = res(n * B * sizeof(float)), o_fs = res(n * B * sizeof(float));
        const size_t o_ca = res((size_t) kHcCoef * B * sizeof(float));
        const size_t o_cf0 = res((size_t) kHcCoef * B * sizeof(float));
        const size_t o_cf1 = res((size_t) kHcCoef * B * sizeof(float));
        const size_t o_hcws = res(hc_mixes_workspace_floats(B) * sizeof(float));
        const size_t o_rl = res((size_t) g_.n_expert * B * sizeof(float));
        const size_t o_rw = res((size_t) 8 * B * sizeof(float)), o_ids = res((size_t) 8 * B * sizeof(int32_t));
        size_t o_blogits = 0, o_lp = 0, o_am = 0, o_amws = 0, o_bdrawn = 0, o_balpha = 0;
        const int draw_rows = std::max(W, B);
        const size_t am_ws_b = argmax_rows_workspace_bytes(draw_rows);
        if (card == head_) {   // the head and its draws stand on the card that runs the last layer
            o_blogits = res((size_t) g_.n_vocab * B * sizeof(float));
            o_lp = res((kernels::row_logprobs_scratch_floats(W, (int) g_.n_vocab) +
                        (size_t) W * (kernels::kLogprobStride + 1)) * sizeof(float));
            o_am = res((size_t) draw_rows * sizeof(int32_t));
            o_amws = res(am_ws_b);
            o_bdrawn = res((size_t) kMaxRows * sizeof(WindowRows::BatchDrawnRow));
            o_balpha = res((size_t) kMaxRows * sizeof(float));
        }
        std::vector<size_t> o_ekv(en.layers.size()), o_eq8(en.layers.size());
        const size_t eq8_b = kernels::native_q8_1_bytes((int) cols, W);
        for (size_t k = 0; k < en.layers.size(); ++k) {   // a segment's Engram rows at a time (at most W)
            o_ekv[k] = res(5 * n * W * sizeof(float));
            o_eq8[k] = res(eq8_b);
        }
        const int il_lo = m_.split_at(card);
        const int il_hi = m_.split_end(card);
        const int nl_card = std::max(0, il_hi - il_lo);
        w->engram_card_slot.assign(en.layers.size(), -1);
        int n_card_engram = 0;
        for (size_t k = 0; k < en.layers.size(); ++k)
            if (en.layers[k] >= il_lo && en.layers[k] < il_hi) w->engram_card_slot[k] = n_card_engram++;
        const int en_gpu_dq =
            (n_card_engram > 0 && en.row_values == 256 && en.type == kEngramMxfp8 &&
             en.row_bytes == engram_row_bytes(kEngramMxfp8, 256))
                ? 1
                : (n_card_engram > 0 && en.row_values == 256 && en.row_bytes == kernels::iq_row_bytes(en.type, 256) &&
                   kernels::embed_type_supported(en.type))
                      ? 2
                      : 0;
        const size_t tok_raw = (size_t) en.hash.n_cols() * en.row_bytes;
        size_t o_bekv = 0, o_berow = 0, o_beraw = 0;
        if (n_card_engram > 0 && cols > 0) {
            o_bekv = res(5 * n * (size_t) draw_rows * sizeof(float));
            o_berow = res(cols * (size_t) draw_rows * sizeof(float));
            if (en_gpu_dq != 0) o_beraw = res(tok_raw * (size_t) draw_rows);
        }
        const size_t o_q8 =
            res(std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), draw_rows), 1 << 16));
        w->pred_il_lo = il_lo;
        w->pred_nl_card = nl_card;
        const bool want_pred = nl_card > 0 && g_.n_expert > 0;
        size_t o_prl = 0, o_prw = 0, o_pids = 0, o_pgen = 0;
        if (want_pred) {
            o_prl = res((size_t) g_.n_expert * B * sizeof(float));
            o_prw = res((size_t) 8 * B * sizeof(float));
            o_pids = res((size_t) 8 * B * sizeof(int32_t));
            o_pgen = res(sizeof(uint32_t));
        }
        const size_t o_tap_dst = res((size_t) kMaxRows * sizeof(float*));
        const size_t o_rcnt = res(16 * sizeof(uint32_t));
        const size_t o_prcnt = res(16 * sizeof(uint32_t));
        uint8_t* slab = nullptr;
        bool ok = w->buf(slab, off + 256u);
        if (ok && card == head_) {
            ok = w->host(w->h_batch_pick, (size_t) draw_rows) &&
                 w->host(w->h_batch_drawn, (size_t) kMaxRows) &&
                 w->host(w->h_batch_alpha, (size_t) kMaxRows);
        }
        if (ok && n_card_engram > 0 && cols > 0) {
            const size_t stage_slots = (size_t) n_card_engram * WindowRows::kHandoffSlots;
            if (en_gpu_dq != 0) {
                ok = w->host(w->h_batch_eraw, stage_slots * (size_t) draw_rows * tok_raw);
            } else {
                const size_t nf = stage_slots * (size_t) draw_rows * cols;
                ok = w->host(w->h_batch_erow, nf);
                if (ok && w->h_batch_erow) std::memset(w->h_batch_erow, 0, nf * sizeof(float));
            }
        }
        if (ok && want_pred) {
            ok = w->host_mapped(w->h_pred_ids, w->d_pred_ids_host, (size_t) nl_card * (size_t) kDevPredMaxMisses) &&
                 w->host_mapped(w->h_pred_status, w->d_pred_status, (size_t) nl_card * (size_t) kDevStatusStride);
        }
        if (!ok) {
            err = "out of device memory for the window rows";
            return false;
        }
        w->x = (float*) (slab + o_x); w->x2 = (float*) (slab + o_x2);
        w->cur = (float*) (slab + o_cur); w->normed = (float*) (slab + o_norm);
        w->attn_out = (float*) (slab + o_ao); w->moe_out = (float*) (slab + o_mo);
        w->sh_out = (float*) (slab + o_so); w->ffn_sum = (float*) (slab + o_fs);
        w->coef_a = (float*) (slab + o_ca); w->coef_f[0] = (float*) (slab + o_cf0); w->coef_f[1] = (float*) (slab + o_cf1);
        w->hc_ws = (float*) (slab + o_hcws); w->rlogits = (float*) (slab + o_rl);
        w->rw = (float*) (slab + o_rw); w->ids = (int32_t*) (slab + o_ids);
        if (cudaMemset(w->hc_ws, 0, kernels::kHc8CounterBytes) != cudaSuccess) {
            err = "out of device memory for the window rows";
            return false;
        }
        if (want_pred) {
            w->pred_rlogits = (float*) (slab + o_prl);
            w->pred_rw = (float*) (slab + o_prw);
            w->pred_ids = (int32_t*) (slab + o_pids);
            w->d_pred_gen = (uint32_t*) (slab + o_pgen);
        }
        w->d_tap_dst = (float**) (slab + o_tap_dst);
        w->router_cnt = (uint32_t*) (slab + o_rcnt);
        w->pred_router_cnt = (uint32_t*) (slab + o_prcnt);
        if (cudaMemset(w->router_cnt, 0, 16 * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(w->pred_router_cnt, 0, 16 * sizeof(uint32_t)) != cudaSuccess) {
            err = "out of device memory for the window rows";
            return false;
        }
        if (card == head_) {
            w->blogits = (float*) (slab + o_blogits);
            w->lp_buf = (float*) (slab + o_lp);
            w->am_dev = (int32_t*) (slab + o_am);
            w->am_ws = slab + o_amws;
            w->d_batch_drawn = (WindowRows::BatchDrawnRow*) (slab + o_bdrawn);
            w->d_batch_alpha = (float*) (slab + o_balpha);
            if (cudaMemset(w->am_ws, 0, am_ws_b) != cudaSuccess) {
                err = "out of device memory for the window rows";
                return false;
            }
        }
        if (n_card_engram > 0 && cols > 0) {
            w->batch_ekv = (float*) (slab + o_bekv);
            w->batch_erow = (float*) (slab + o_berow);
            if (en_gpu_dq != 0) w->batch_eraw = slab + o_beraw;
            w->batch_engram_rows = draw_rows;
            w->batch_engram_gpu_dequant = en_gpu_dq;
        }
        for (size_t k = 0; k < en.layers.size(); ++k) {
            w->ekv.push_back((float*) (slab + o_ekv[k]));
            w->eq8.push_back(slab + o_eq8[k]);
        }
        w->q8 = slab + o_q8;
        shared = w;
    }
    rows_[(size_t) card] = std::static_pointer_cast<WindowRows>(shared);
    std::shared_ptr<void>& bg = m_.batch_graphs(card);
    if (!bg) {
        const int il_lo = m_.split_at(card);
        const int il_hi = m_.split_end(card);
        bg = std::make_shared<CardBatchGraphs>(cs_[(size_t) card].dev, il_lo, std::max(0, il_hi - il_lo));
    }
    bgraphs_[(size_t) card] = std::static_pointer_cast<CardBatchGraphs>(bg);
    const WindowRows& wr = *rows_[(size_t) card];
    x_ = wr.x;
    x2_ = wr.x2;
    cur_ = wr.cur;
    normed_ = wr.normed;
    attn_out_ = wr.attn_out;
    moe_out_ = wr.moe_out;
    sh_out_ = wr.sh_out;
    ffn_sum_ = wr.ffn_sum;
    coef_a_ = wr.coef_a;
    coef_f_[0] = wr.coef_f[0];
    coef_f_[1] = wr.coef_f[1];
    hc_ws_ = wr.hc_ws;
    rlogits_ = wr.rlogits;
    rw_ = wr.rw;
    ids_ = wr.ids;
    q8_ = wr.q8;
    bool ok = true;
    if (card == head_) {
        blogits_ = wr.blogits;
        lp_buf_ = wr.lp_buf;
        am_dev_ = wr.am_dev;
        am_ws_ = wr.am_ws;
        // Pre-allocate tiny per-session sampling/history staging on head_ eagerly so SplitPipe never triggers lazy
        // cudaHostAlloc / cudaMalloc on the main thread while upstream stages spin in ds41_dev_moe_miss_wait.
        if (h_drawn_ == nullptr) {
            ok = ok && cudaHostAlloc((void**) &h_drawn_, sizeof(DrawnPack), cudaHostAllocPortable) == cudaSuccess;
            if (ok && h_drawn_) std::memset(h_drawn_, 0, sizeof(DrawnPack));
        }
        if (d_drawn_ == nullptr) ok = ok && buf(d_drawn_, 1);
        if (d_hist_ == nullptr) ok = ok && buf(d_hist_, (size_t) kHistoryCap * kMaxWindow);
    }
    for (size_t k = 0; ok && k < en.layers.size(); ++k) {
        float* d = nullptr;
        ok = cudaHostGetDevicePointer((void**) &d, erow_h_[k], 0) == cudaSuccess;
        erow_d_.push_back(d);
        ekv_.push_back(wr.ekv[k]);
        eq8_.push_back(wr.eq8[k]);
        eng_ev_.push_back(nullptr);
        ok = ok && cudaEventCreateWithFlags(&eng_ev_.back(), cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithFlags(&eng_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&eng_go_, cudaEventDisableTiming) == cudaSuccess &&
         cudaStreamCreateWithFlags(&row_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&row_ev_[0], cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&row_ev_[1], cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&pred_ev_[0], cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&pred_ev_[1], cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&stage_ev_, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        err = "out of device memory for the session";
        return false;
    }
    return true;
}

// The shared drafter, once, on its card (where its stages read the target rows): the split's own choice from the
// model, or the device --drafter-device names when it gives one.
bool Session::init_drafter(std::string& err) {
    if (!m_.tiers().draft) return true;
    if (!m_.tiers().dfly_model.empty()) {
        if (nc_ > 2) {
            err = "deepseek41: --dfly-model is not supported with 3+ split compute cards (L20..27 window rings and indexer selections are not on the head card)";
            return false;
        }
        drafter_card_ = head_;
        drafter_dev_ = m_.card_device(head_);
        core::OnDevice here(drafter_dev_);
        dfly_ = m_.shared_dfly().lock();
        if (!dfly_) {
            dfly_ = DflyDrafter::create(m_, m_.tiers().dfly_model, drafter_dev_, err);
            if (!dfly_) return false;
            m_.shared_dfly() = dfly_;
            const DflyConfig& c = dfly_->config();
            basalt::log::info("basalt deepseek41",
                              "DFly2 drafter on GPU %d: %.2f GiB, %d layers (target KV/index %d..%d), windows of at most %d tokens (--spec 0: off)",
                              drafter_dev_, (double) dfly_->device_bytes() / (1ull << 30), c.n_layers,
                              c.target_kv_layers.front(), c.target_kv_layers.back(),
                              std::min(max_window(), kDflyBlock));
        }
        return true;
    }
    if (m_.pack().dspark.empty()) return true;
    if (m_.tiers().drafter_device >= 0) {
        drafter_dev_ = m_.tiers().drafter_device;
        drafter_card_ = head_;
        if (split_) {
            for (int c = 0; c < nc_; ++c)
                if (drafter_dev_ == cs_[(size_t) c].dev) {
                    drafter_card_ = c;
                    break;
                }
        }
    } else {
        drafter_dev_ = m_.card_device(drafter_card_);
    }
    core::OnDevice here(drafter_dev_);
    drafter_ = m_.shared_drafter().lock();
    if (!drafter_) {
        // the ranking that says which experts each stage keeps ships beside the expert profiles
        drafter_ = DsparkDrafter::create(m_, drafter_dev_, dspark_ranking_path(m_.tiers().profile_dir), m_.tiers().draft_experts,
                                         m_.sessions(), err);
        if (!drafter_) return false;
        m_.shared_drafter() = drafter_;
        basalt::log::info("basalt deepseek41", "drafter on GPU %d: %.2f GiB, %s, windows of at most %d tokens (--spec 0: off)", drafter_dev_,
                          (double) drafter_->device_bytes() / (1ull << 30), drafter_->kept().c_str(),
                          std::min(max_window(), kDsparkBlock + 1));
    }
    dwin_ = drafter_->open_window();
    if (dwin_ < 0) {
        err = "deepseek41: more sessions than the drafter has windows";
        return false;
    }
    for (int il = 0; il < g_.n_layers; ++il)
        if (const int slot = drafter_->feature_slot(il); slot >= 0) {
            feat_last_ = il;
            if (feat_layers_.size() <= (size_t) slot) feat_layers_.resize((size_t) slot + 1, -1);
            feat_layers_[(size_t) slot] = il;
            const int c = m_.card_of(il);
            if (feat_first_on_[(size_t) c] < 0)
                feat_first_on_[(size_t) c] = il;   // the taps cross the cut once per window, at the first
            feat_last_on_[(size_t) c] = il;
        }
    return true;
}

void Session::set_card(int to) {
    if (!split_) return;
    if (to == card_) { cudaSetDevice(cs_[(size_t) to].dev); return; }
    CardState& k = cs_[(size_t) card_];
    CardState& g = cs_[(size_t) to];
#define CARRY(f)               \
    do {                   \
        std::swap(f##_, k.f); \
        std::swap(f##_, g.f); \
    } while (0)
    CARRY(stream); CARRY(mix_st); CARRY(row_st); CARRY(eng_st);
    CARRY(eng_go); CARRY(feat_ev); CARRY(feat_xfer_ev); CARRY(stage_ev);
    for (int q = 0; q < 4; ++q) { std::swap(mix_ev_[q], k.mix_ev[q]); std::swap(mix_ev_[q], g.mix_ev[q]); }
    for (int q = 0; q < 2; ++q) { std::swap(row_ev_[q], k.row_ev[q]); std::swap(row_ev_[q], g.row_ev[q]); }
    for (int q = 0; q < 2; ++q) { std::swap(pred_ev_[q], k.pred_ev[q]); std::swap(pred_ev_[q], g.pred_ev[q]); }
    for (int q = 0; q < 2; ++q) { std::swap(coef_f_[q], k.coef_f[q]); std::swap(coef_f_[q], g.coef_f[q]); }
    CARRY(x); CARRY(x2); CARRY(cur); CARRY(normed); CARRY(attn_out); CARRY(moe_out); CARRY(sh_out);
    CARRY(ffn_sum); CARRY(coef_a); CARRY(hc_ws); CARRY(rlogits); CARRY(rw); CARRY(ids); CARRY(q8);
    CARRY(dfeat); CARRY(lossy); CARRY(pred_tier); CARRY(ops);
    CARRY(eng_ev); CARRY(allocs); CARRY(erow_d); CARRY(ekv); CARRY(eq8); CARRY(head_g); CARRY(tail_g);
#undef CARRY
    card_ = to;
    cudaSetDevice(cs_[(size_t) to].dev);
}

// Producer half of a split hand-off across cut `cut` (`cut -> cut + 1`, called with card `cut` current):
// copies x_, coef_f_ (and L20 Level1 cand_/cand_n_ when card `cut + 1` replicates L20) into card `cut`'s dedicated
// triple-buffered staging slot `slot % kHandoffSlots` so concurrent SplitPipe stages never race WindowRows::x / CardScratch::cand.
// When there is no P2P link between `cut` and `cut + 1`, also stages to pinned host memory (including per-segment
// replicated L20 comp_kv / comp_ik rows), then syncs card `cut`'s stream.
bool Session::hand_off_out(int cut, int R, int slot, int n_segs, Session* const* segs, const int64_t* pos, const int* nr) {
    slot = (int) ((unsigned) slot % (unsigned) WindowRows::kHandoffSlots);
    const size_t n = (size_t) g_.n_embd;
    const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
    const int pf = (m_.split_at(cut + 1) - 1) & 1;
    const int rep_il = m_.replicated_kv_layer(cut + 1);
    WindowRows& wr = *rows_[(size_t) cut];
    if (cudaMemcpyAsync(wr.handoff_x[slot], x_, xb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(wr.handoff_coef[slot], coef_f_[pf], czb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return fail("the rows' copy to the hand-off staging failed");
    if (rep_il >= 0) {
        const size_t cb = (size_t) R * kMaxCandBlocks * sizeof(int32_t), cnb = (size_t) R * sizeof(int32_t);
        if (cudaMemcpyAsync(wr.handoff_cand[slot], op_[(size_t) cut]->decode_cand_ids(), cb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(wr.handoff_cand_n[slot], op_[(size_t) cut]->decode_cand_n(), cnb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return fail("the candidate rows' copy to the hand-off staging failed");
    }
    if (!peer_[cut] && cs_[(size_t) cut].dev != cs_[(size_t) cut + 1].dev) {
        std::vector<core::D2hFenceSpan> fence_spans;
        fence_spans.reserve(4 + (rep_il >= 0 ? (size_t) n_segs * 2 : 0));
        if (cudaMemcpyAsync(wr.h_handoff[slot], x_, xb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaMemcpyAsync(wr.h_coef[slot], coef_f_[pf], czb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return fail("the rows' copy to the pinned hand-off staging failed");
        fence_spans.push_back({wr.h_handoff[slot], xb});
        fence_spans.push_back({wr.h_coef[slot], czb});
        if (rep_il >= 0) {
            const size_t cb = (size_t) R * kMaxCandBlocks * sizeof(int32_t), cnb = (size_t) R * sizeof(int32_t);
            const uint64_t lat_b = ctxp::latent_row_bytes(m_.cache_format());
            const uint64_t idx_b = ctxp::index_row_bytes(m_.cache_format());
            if (cudaMemcpyAsync(wr.h_cand[slot], op_[(size_t) cut]->decode_cand_ids(), cb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaMemcpyAsync(wr.h_cand_n[slot], op_[(size_t) cut]->decode_cand_n(), cnb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("the candidate rows' copy to pinned staging failed");
            fence_spans.push_back({wr.h_cand[slot], cb});
            fence_spans.push_back({wr.h_cand_n[slot], cnb});
            size_t row_off = 0;
            for (int i = 0; i < n_segs; ++i) {
                const uint8_t* skv = segs[i]->op_[(size_t) cut]->comp_kv_ptr(rep_il);
                const uint8_t* sik = segs[i]->op_[(size_t) cut]->comp_ik_ptr(rep_il);
                uint8_t* const hkv = wr.h_kv_rep[slot] + row_off * lat_b;
                uint8_t* const hik = wr.h_ik_rep[slot] + row_off * idx_b;
                const size_t kv_n = (size_t) nr[i] * lat_b;
                const size_t ik_n = (size_t) nr[i] * idx_b;
                if (cudaMemcpyAsync(hkv, skv + (size_t) pos[i] * lat_b, kv_n, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                    cudaMemcpyAsync(hik, sik + (size_t) pos[i] * idx_b, ik_n, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                    return fail("the replicated KV copy to pinned staging failed");
                fence_spans.push_back({hkv, kv_n});
                fence_spans.push_back({hik, ik_n});
                row_off += (size_t) nr[i];
            }
        }
        if (core::flush_d2h_tails_batch(fence_spans.data(), fence_spans.size(), stream_) != cudaSuccess)
            return fail("the pinned hand-off D2H tail fence failed");
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess)
        return fail("the hand-off found card " + std::to_string(cut) + " still working");
    return true;
}

// Consumer half of a split hand-off across cut `cut` (`cut -> cut + 1`, called with card `cut + 1` current):
// pulls card `cut`'s triple-buffered hand-off slot `slot % kHandoffSlots` (and per-segment L20 comp_kv/comp_ik rows when
// replicated) onto card `cut + 1`'s own stream without touching card `cut`'s stream.
bool Session::hand_off_in(int cut, int R, int slot, int n_segs, Session* const* segs, const int64_t* pos, const int* nr) {
    slot = (int) ((unsigned) slot % (unsigned) WindowRows::kHandoffSlots);
    const size_t n = (size_t) g_.n_embd;
    const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
    const int pf = (m_.split_at(cut + 1) - 1) & 1;
    const int rep_il = m_.replicated_kv_layer(cut + 1);
    const int src_dev = cs_[(size_t) cut].dev;
    const int dst_dev = cs_[(size_t) cut + 1].dev;
    const WindowRows& wr = *rows_[(size_t) cut];
    const uint64_t lat_b = ctxp::latent_row_bytes(m_.cache_format());
    const uint64_t idx_b = ctxp::index_row_bytes(m_.cache_format());
    const size_t cb = (size_t) R * kMaxCandBlocks * sizeof(int32_t), cnb = (size_t) R * sizeof(int32_t);
    if (peer_[cut]) {
        if (cudaMemcpyPeerAsync(x_, dst_dev, wr.handoff_x[slot], src_dev, xb, stream_) != cudaSuccess ||
            cudaMemcpyPeerAsync(coef_f_[pf], dst_dev, wr.handoff_coef[slot], src_dev, czb, stream_) != cudaSuccess)
            return fail("the rows' copy over the card link failed");
        if (rep_il >= 0) {
            if (cudaMemcpyPeerAsync(op_[(size_t) cut + 1]->decode_cand_ids(), dst_dev, wr.handoff_cand[slot], src_dev, cb, stream_) != cudaSuccess ||
                cudaMemcpyPeerAsync(op_[(size_t) cut + 1]->decode_cand_n(), dst_dev, wr.handoff_cand_n[slot], src_dev, cnb, stream_) != cudaSuccess)
                return fail("the candidate rows' copy over the card link failed");
            for (int i = 0; i < n_segs; ++i) {
                const uint8_t* skv = segs[i]->op_[(size_t) cut]->comp_kv_ptr(rep_il);
                const uint8_t* sik = segs[i]->op_[(size_t) cut]->comp_ik_ptr(rep_il);
                uint8_t* dkv = segs[i]->op_[(size_t) cut + 1]->comp_kv_ptr(rep_il);
                uint8_t* dik = segs[i]->op_[(size_t) cut + 1]->comp_ik_ptr(rep_il);
                if (cudaMemcpyPeerAsync(dkv + (size_t) pos[i] * lat_b, dst_dev, skv + (size_t) pos[i] * lat_b, src_dev,
                                        (size_t) nr[i] * lat_b, stream_) != cudaSuccess ||
                    cudaMemcpyPeerAsync(dik + (size_t) pos[i] * idx_b, dst_dev, sik + (size_t) pos[i] * idx_b, src_dev,
                                        (size_t) nr[i] * idx_b, stream_) != cudaSuccess)
                    return fail("the replicated KV copy over the card link failed");
            }
        }
    } else if (src_dev == dst_dev) {
        if (cudaMemcpyAsync(x_, wr.handoff_x[slot], xb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(coef_f_[pf], wr.handoff_coef[slot], czb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return fail("the rows' copy across the cut failed");
        if (rep_il >= 0) {
            if (cudaMemcpyAsync(op_[(size_t) cut + 1]->decode_cand_ids(), wr.handoff_cand[slot], cb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(op_[(size_t) cut + 1]->decode_cand_n(), wr.handoff_cand_n[slot], cnb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail("the candidate rows' copy across the cut failed");
            for (int i = 0; i < n_segs; ++i) {
                const uint8_t* skv = segs[i]->op_[(size_t) cut]->comp_kv_ptr(rep_il);
                const uint8_t* sik = segs[i]->op_[(size_t) cut]->comp_ik_ptr(rep_il);
                uint8_t* dkv = segs[i]->op_[(size_t) cut + 1]->comp_kv_ptr(rep_il);
                uint8_t* dik = segs[i]->op_[(size_t) cut + 1]->comp_ik_ptr(rep_il);
                if (cudaMemcpyAsync(dkv + (size_t) pos[i] * lat_b, skv + (size_t) pos[i] * lat_b, (size_t) nr[i] * lat_b,
                                    cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                    cudaMemcpyAsync(dik + (size_t) pos[i] * idx_b, sik + (size_t) pos[i] * idx_b, (size_t) nr[i] * idx_b,
                                    cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                    return fail("the replicated KV copy across the cut failed");
            }
        }
    } else {
        if (cudaMemcpyAsync(x_, wr.h_handoff[slot], xb, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(coef_f_[pf], wr.h_coef[slot], czb, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("the rows' copy from the hand-off staging failed");
        if (rep_il >= 0) {
            if (cudaMemcpyAsync(op_[(size_t) cut + 1]->decode_cand_ids(), wr.h_cand[slot], cb, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(op_[(size_t) cut + 1]->decode_cand_n(), wr.h_cand_n[slot], cnb, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("the candidate rows' copy from pinned staging failed");
            size_t row_off = 0;
            for (int i = 0; i < n_segs; ++i) {
                uint8_t* dkv = segs[i]->op_[(size_t) cut + 1]->comp_kv_ptr(rep_il);
                uint8_t* dik = segs[i]->op_[(size_t) cut + 1]->comp_ik_ptr(rep_il);
                if (cudaMemcpyAsync(dkv + (size_t) pos[i] * lat_b, wr.h_kv_rep[slot] + row_off * lat_b,
                                    (size_t) nr[i] * lat_b, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                    cudaMemcpyAsync(dik + (size_t) pos[i] * idx_b, wr.h_ik_rep[slot] + row_off * idx_b,
                                    (size_t) nr[i] * idx_b, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return fail("the replicated KV copy from pinned staging failed");
                row_off += (size_t) nr[i];
            }
        }
    }
    return true;
}

bool Session::hand_off_rows(int cut, int R, int n_segs, Session* const* segs, const int64_t* pos, const int* nr) {
    if (!hand_off_out(cut, R, 0, n_segs, segs, pos, nr)) return false;
    ToCard dst(*this, cut + 1);
    return hand_off_in(cut, R, 0, n_segs, segs, pos, nr);
}

bool Session::hand_off_out_batch(int cut, const model::BatchView& v, int slot) {
    Session* segs[kMaxRows];
    int64_t pos[kMaxRows];
    int nr[kMaxRows];
    for (int i = 0; i < v.n; ++i) {
        segs[i] = static_cast<Session*>(v.ss[i]);
        pos[i] = v.reqs[i].pos;
        nr[i] = v.w.segs[(size_t) i].rows;
    }
    return hand_off_out(cut, v.w.rows, slot, v.n, segs, pos, nr);
}

bool Session::hand_off_in_batch(int cut, const model::BatchView& v, int slot) {
    Session* segs[kMaxRows];
    int64_t pos[kMaxRows];
    int nr[kMaxRows];
    for (int i = 0; i < v.n; ++i) {
        segs[i] = static_cast<Session*>(v.ss[i]);
        pos[i] = v.reqs[i].pos;
        nr[i] = v.w.segs[(size_t) i].rows;
    }
    return hand_off_in(cut, v.w.rows, slot, v.n, segs, pos, nr);
}

bool Session::hand_off_rows_batch(int cut, const model::BatchView& v) {
    if (!hand_off_out_batch(cut, v, 0)) return false;
    ToCard dst(*this, cut + 1);
    return hand_off_in_batch(cut, v, 0);
}

// The window's feature rows tapped on `src_card`, into the session's rows on `dst_card` so the drafter reads a whole
// row set beside the window. The window's work stands on the calling streams — a session's own in its solo window,
// the leader's in a batch — so the ordering events and the copies are the caller's, the rows the session's. With a
// card link (or both cards on one device) the rows cross on the destination's own stream: it waits on an event of
// the source's, where that stream's taps are its last, and records its own on return, where the next window's taps
// on the source's rows wait. Without one, pinned staging carries them, drained whole before the destination reads
// them; no feature row is ever host-synchronised on the link path. The staging is shared, so one session crosses.
bool Session::carry_feature_slots(Session& s, int T, int src_card, int dst_card) {
    if (!split_ || !drafter_) return true;
    const size_t n = (size_t) g_.n_embd;
    const size_t ff = (size_t) drafter_->feature_floats();
    bool any = false;
    for (size_t sl = 0; sl < feat_layers_.size(); ++sl)
        if (feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == src_card) { any = true; break; }
    if (!any) return true;
    const int src_dev = cs_[(size_t) src_card].dev, dst_dev = cs_[(size_t) dst_card].dev;
    const cudaStream_t src_st = stream_on(src_card), dst_st = stream_on(dst_card);
    const bool can_peer = peer_pair_[src_card][dst_card];
    if (can_peer || src_dev == dst_dev) {
        if (cudaEventRecord(feat_xfer_ev_on(src_card), src_st) != cudaSuccess ||
            cudaStreamWaitEvent(dst_st, feat_xfer_ev_on(src_card), 0) != cudaSuccess)
            return fail("cannot order the feature rows across the cut");
        core::OnDevice here(dst_dev);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
            for (int r = 0; r < T; ++r) {
                const float* src = s.dfeat_on(src_card) + (size_t) r * ff + sl * n;
                float* dst = s.dfeat_on(dst_card) + (size_t) r * ff + sl * n;
                const cudaError_t ce =
                    can_peer ? cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n * sizeof(float), dst_st)
                             : cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, dst_st);
                if (ce != cudaSuccess) return fail("the feature rows' copy across the cut failed");
            }
        }
        if (cudaEventRecord(feat_xfer_ev_on(dst_card), dst_st) != cudaSuccess)
            return fail("cannot order the feature rows across the cut");
        return true;
    }
    {
        core::OnDevice here(src_dev);
        std::vector<core::D2hFenceSpan> fence_spans;
        fence_spans.reserve(feat_layers_.size() * (size_t) std::max(T, 0));
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
            for (int r = 0; r < T; ++r) {
                float* const dst_h = h_feat_ + ((size_t) sl * kMaxWindow + r) * n;
                if (cudaMemcpyAsync(dst_h, s.dfeat_on(src_card) + (size_t) r * ff + sl * n,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, src_st) != cudaSuccess)
                    return fail("cannot read the feature rows across the cut");
                fence_spans.push_back({dst_h, n * sizeof(float)});
            }
        }
        if (core::flush_d2h_tails_batch(fence_spans.data(), fence_spans.size(), src_st) != cudaSuccess ||
            core::window_sync::host_sync(src_st) != cudaSuccess)
            return fail("cannot read the feature rows across the cut");
    }
    {
        core::OnDevice here(dst_dev);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
            for (int r = 0; r < T; ++r)
                if (cudaMemcpyAsync(s.dfeat_on(dst_card) + (size_t) r * ff + sl * n,
                                    h_feat_ + ((size_t) sl * kMaxWindow + r) * n, n * sizeof(float),
                                    cudaMemcpyHostToDevice, dst_st) != cudaSuccess)
                    return fail("cannot write the feature rows across the cut");
        }
        if (core::window_sync::host_sync(dst_st) != cudaSuccess)
            return fail("cannot write the feature rows across the cut");
    }
    return true;
}

std::unique_ptr<model::ModelSession> make_session_impl(DsModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

uint64_t DsModel::session_rows_bytes(int card, bool logits_only) const {
    const uint64_t logits = card == head_card() ? ((uint64_t) geo().n_vocab * kMaxWindow * sizeof(float) + 255) & ~(uint64_t) 255 : 0;
    return logits + (logits_only || !tiers().draft ? 0 : dspark_feature_bytes(pack()));
}

size_t session_vhead_bytes(int n_embd) { return kernels::native_q8_1_bytes(n_embd, kMaxWindow); }

void Session::attach_vhead() {
    if (head_q8_ || !m_.vhead_ready()) return;
    core::OnDevice here(cs_[(size_t) head_].dev);
    const size_t bytes = session_vhead_bytes((int) g_.n_embd);
    if (cudaMalloc(&head_q8_, bytes) != cudaSuccess) {
        head_q8_ = nullptr;
        cudaGetLastError();
    }
}

void attach_session_vhead(model::ModelSession& session) { static_cast<Session&>(session).attach_vhead(); }

}  // namespace basalt::models::deepseek41
