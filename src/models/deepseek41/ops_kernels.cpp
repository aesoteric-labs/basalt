// src/models/deepseek41/ops_kernels.cpp - KernelOps setup, cache save and restore, batch opening and position staging.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"

namespace basalt::models::deepseek41 {

KernelOps::~KernelOps() {
    close_batch();
    core::OnDevice here(dev_);
    for (cudaEvent_t e : br_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaStream_t s : br_)
        if (s) cudaStreamDestroy(s);
    for (void* p : allocs_) cudaFree(p);
}

bool KernelOps::init(uint64_t extra_fixed, std::string& err) {
    core::OnDevice here(dev_);
    const int nl = g_.n_layers;
    int least = 0, greatest = 0;   // the branches can hold the chain up (the compressor, the selection): the top priority
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    for (cudaStream_t& s : br_)
        if (cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest) != cudaSuccess) {
            err = "deepseek41: cannot create the attention's streams";
            return false;
        }
    for (cudaEvent_t& e : br_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create the attention's events";
            return false;
        }
    // the conversation's region: every own layer's ring, the kv-source layers' compressor state, the positions and the
    // session's own bytes, carved from one fixed region of the pool (a region maps whole allocation granules)
    const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint8_t* fixed = static_cast<uint8_t*>(fixed_.add_fixed(fixed_bytes(m_, card_, extra_fixed), err));
    if (!fixed) return false;
    const auto carve = [&](uint64_t b) {
        uint8_t* p = fixed;
        fixed += aligned(b);
        return p;
    };
    dpos_ = (int32_t*) carve((uint64_t) nl * kPosStride * 4);
    extra_ = extra_fixed ? carve(extra_fixed) : nullptr;
    ring_.assign((size_t) nl, nullptr);
    comp_kv_.assign((size_t) nl, nullptr);
    comp_ik_.assign((size_t) nl, nullptr);
    pk_.resize((size_t) nl);
    st_kv_.assign((size_t) nl, nullptr);
    st_sc_.assign((size_t) nl, nullptr);
    cws_l_.assign((size_t) nl, nullptr);
    for (int il = 0; il < nl; ++il) {
        const bool own_layer = m_.card_of(il) == card_;
        const bool own_kv = owns_kv(il);
        const bool rep_kv = replicates_kv(il);
        if (!own_layer && !rep_kv) continue;
        // the ring lives with the card that runs the layer
        if (own_layer) ring_[il] = carve((uint64_t) kWindowSlots * win_row_bytes(fmt_));
        if (own_kv || rep_kv) {
            const int ratio = g_.compress_ratio[(size_t) il];
            // the caches reserve the address range of the whole context and are backed from the model's KV pool as
            // positions arrive, a row at a time (a layer's PooledKv counts its rows). Read-only replicas (e.g. L20
            // on Stage 2) allocate pk_[il] only and skip compressor state st_kv_/st_sc_/cws_l_.
            const int64_t cap = (int64_t) ctx_ / ratio + 1;
            comp_kv_[il] = static_cast<uint8_t*>(pk_[il].add(lat_b_, cap, err));
            comp_ik_[il] = comp_kv_[il] ? static_cast<uint8_t*>(pk_[il].add(idx_b_, cap, err)) : nullptr;
            if (!comp_ik_[il]) return false;
            if (own_kv) {
                st_kv_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
                st_sc_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
                cws_l_[il] = carve(compress_workspace_bytes());
            }
        }
    }
    rope_[0] = rope_table_window();
    rope_[1] = rope_table_compressed(g_.comp_rope_base, g_.yarn_factor, g_.yarn_beta_fast, g_.yarn_beta_slow, g_.yarn_orig_ctx);

    if (!shared_scratch()) return oom(err);
    freq_[0] = sc_->freq[0];
    freq_[1] = sc_->freq[1];
    const int il_lo = m_.split_at(card_);
    const int il_hi = m_.split_end(card_);
    int card_max_comp = 1;
    bool has_idx = false;
    bool level2_only = true;
    for (int il = il_lo; il < il_hi; ++il) {
        const int r = g_.compress_ratio[(size_t) il];
        if (!r || index_source(il) != il) continue;
        has_idx = true;
        card_max_comp = std::max(card_max_comp, ctx_ / r + 1);
        if (index_mode(il) != IndexMode::Level2) level2_only = false;
    }
    const size_t iws_b =
        has_idx ? indexer_decode_workspace_bytes(card_max_comp, fmt_, level2_only, m_.batch_rows()) : 256u;
    if (!shared_iws(iws_b)) return oom(err);
    if (cudaHostAlloc((void**) &h_pos_, (size_t) nl * kPosStride * 4, cudaHostAllocPortable) != cudaSuccess) return oom(err);
    return true;
}

// The card's shared scratch (CardScratch), made by the first session's ops on the card.
bool KernelOps::shared_scratch() {
    std::shared_ptr<void>& w = m_.ops_scratch(card_);
    if (!w) {
        auto c = std::make_shared<CardScratch>();
        c->dev = dev_;
        const int R = m_.batch_rows();
        const size_t xq_b = std::max<size_t>({kernels::native_q8_1_bytes(kAttnEmbd, R), attn_out_scratch_bytes(R), 1 << 16});
        const size_t xq2_b = std::max<size_t>(q_path_scratch_bytes(R), 1 << 16);
        const size_t cws_b = std::max(compress_workspace_bytes(), compress_batch_dev_workspace_bytes(R));
        const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        const int il_lo = m_.split_at(card_);
        const int il_hi = m_.split_end(card_);
        const int nl_card = std::max(0, il_hi - il_lo);
        c->il_lo = il_lo;
        c->nl_card = nl_card;
        c->layer_kv_slot.assign((size_t) nl_card, -1);
        c->layer_idx_slot.assign((size_t) nl_card, -1);
        for (int li = 0; li < nl_card; ++li) {
            const int il = il_lo + li;
            if (!g_.compress_ratio[(size_t) il]) continue;
            const int ks = kv_source(il);
            int slot = -1;
            for (int s = 0; s < c->n_kv_src; ++s)
                if (c->kv_src_layers[s] == ks) { slot = s; break; }
            if (slot < 0) {
                if (c->n_kv_src >= kMaxKvSources) return false;
                slot = c->n_kv_src++;
                c->kv_src_layers[slot] = ks;
            }
            c->layer_kv_slot[(size_t) li] = slot;
            if (index_source(il) == il) {
                if (c->n_idx_src >= kMaxIdxSources) return false;
                const int islot = c->n_idx_src++;
                c->idx_src_layers[islot] = il;
                c->layer_idx_slot[(size_t) li] = islot;
            }
        }
        c->attn_meta_bytes = sizeof(BatchAttnMetaHeader) + (size_t) nl_card * kMaxRows * sizeof(void*);
        // Pack all card-shared device buffers (including right-sized FP16-partial mws_) into one 256B-aligned slab.
        const auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
        const int mws_min = ctxp::mws_cap_rows(kMaxT);
        int mws_cap = ctxp::mws_cap_rows(R);
        auto try_slab = [&](int cap) -> bool {
            size_t off = 0;
            const auto res = [&](size_t b) { const size_t o = off; off += al256(b); return o; };
            const size_t o_xq = res(xq_b), o_xq2 = res(xq2_b);
            const size_t o_kvraw = res((size_t) R * kLatent * 4), o_qr = res((size_t) R * kAttnQRank * 4);
            const size_t o_q = res((size_t) R * kAttnHeads * kAttnHeadDim * 4);
            const size_t o_attn = res((size_t) R * kAttnHeads * kAttnHeadDim * 4);
            const size_t o_oa = res(attn_out_scratch_floats(R) * 4);
            const size_t o_iq = res((size_t) R * kIdxHeads * kIdxDim * 4), o_iw = res((size_t) R * kIdxHeads * 4);
            const size_t o_cws = res(cws_b), o_ids = res((size_t) R * kTopK * 4), o_idn = res((size_t) R * 4);
            const size_t o_cand = res((size_t) R * kMaxCandBlocks * 4), o_cand_n = res((size_t) R * 4);
            const size_t o_wpos = res((size_t) R * 4);
            const size_t o_sh_g = res((size_t) nf * R * 4), o_sh_u = res((size_t) nf * R * 4);
            const size_t o_sh_q1 = res(kernels::native_q8_1_bytes(kAttnEmbd, R));
            const size_t o_sh_q2 = res(kernels::native_q8_1_bytes(nf, R));
            const size_t o_f0 = res(sizeof(float) * kRopePairs), o_f1 = res(sizeof(float) * kRopePairs);
            const size_t o_meta = res(c->attn_meta_bytes);
            const size_t o_mws = res((sparse_mqa_workspace_floats(cap, kTopK) + 64) * 4);
            void* slab = nullptr;
            if (!c->alloc(&slab, off + 256u)) return false;
            auto at = [&](size_t o) -> uint8_t* { return static_cast<uint8_t*>(slab) + o; };
            c->xq = at(o_xq); c->xq2 = at(o_xq2); c->kvraw = (float*) at(o_kvraw); c->qr = (float*) at(o_qr);
            c->q = (float*) at(o_q); c->attn = (float*) at(o_attn); c->oa = (float*) at(o_oa);
            c->idx_iq = (float*) at(o_iq); c->idx_iw = (float*) at(o_iw); c->cws = at(o_cws);
            c->ids = (int32_t*) at(o_ids); c->idn = (int32_t*) at(o_idn);
            c->cand = (int32_t*) at(o_cand); c->cand_n = (int32_t*) at(o_cand_n); c->wpos = (int32_t*) at(o_wpos);
            c->sh_g = (float*) at(o_sh_g); c->sh_u = (float*) at(o_sh_u);
            c->sh_q1 = at(o_sh_q1); c->sh_q2 = at(o_sh_q2);
            c->freq[0] = (float*) at(o_f0); c->freq[1] = (float*) at(o_f1);
            c->d_attn_meta = at(o_meta); c->mws = (float*) at(o_mws);
            c->mws_cap = cap;
            return true;
        };
        if (!try_slab(mws_cap)) {
            if (mws_cap > mws_min) {
                (void) cudaGetLastError();
                if (!try_slab(mws_min)) return false;
            } else {
                return false;
            }
        }
        if (!c->host((void**) &c->h_attn_meta, c->attn_meta_bytes, cudaHostAllocPortable)) return false;
        std::memset(c->h_attn_meta, 0, c->attn_meta_bytes);
        float tab0[kRopePairs], tab1[kRopePairs];
        rope_freq_table(RopeParams{}, tab0);
        rope_freq_table(RopeParams{g_.comp_rope_base, 1.f / g_.yarn_factor, 1.f, g_.yarn_beta_fast, g_.yarn_beta_slow,
                                   g_.yarn_orig_ctx},
                        tab1);
        if (basalt::core::device_copy(c->freq[0], tab0, sizeof(tab0), cudaMemcpyHostToDevice) != cudaSuccess ||
            basalt::core::device_copy(c->freq[1], tab1, sizeof(tab1), cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        cudaMemset(c->ids, 0xff, (size_t) R * kTopK * 4);
        w = c;
    }
    sc_ = std::static_pointer_cast<CardScratch>(w);
    xq_ = sc_->xq;
    xq2_ = sc_->xq2;
    cws_ = sc_->cws;
    kvraw_ = sc_->kvraw;
    qr_ = sc_->qr;
    q_ = sc_->q;
    attn_ = sc_->attn;
    oa_ = sc_->oa;
    idx_iq_ = sc_->idx_iq;
    idx_iw_ = sc_->idx_iw;
    mws_ = sc_->mws;
    mws_cap_ = sc_->mws_cap;
    ids_ = sc_->ids;
    idn_ = sc_->idn;
    cand_ = sc_->cand;
    cand_n_ = sc_->cand_n;
    sh_g_ = sc_->sh_g;
    sh_u_ = sc_->sh_u;
    sh_q1_ = sc_->sh_q1;
    sh_q2_ = sc_->sh_q2;
    return true;
}

size_t KernelOps::cache_bytes(int64_t positions) const {
    size_t total = 0;
    each_cache(positions, [&](uint8_t*, uint64_t bytes) { total += bytes; });
    return total;
}

// Each primary-owned kv-source layer as a K/V entry: its latents and index keys by row, a row being `ratio` cells,
// tagged with the rows' format. Read-only replicas (e.g. L20 on Stage 2) are skipped so parked conversations match
// 1-GPU / 2-GPU layouts with zero duplicate host/disk bytes.
bool KernelOps::save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) {
    core::OnDevice here(dev_);
    cudaStreamSynchronize((cudaStream_t) stream);
    kv.clear();
    for (int il = 0; il < g_.n_layers; ++il) {
        if (!owns_kv(il) || pk_[(size_t) il].empty()) continue;
        const int64_t ratio = g_.compress_ratio[(size_t) il];
        if (lat_b_ % (uint64_t) ratio || idx_b_ % (uint64_t) ratio) {
            err = "deepseek41: compress ratio " + std::to_string(ratio) + " does not divide a cache row";
            return false;
        }
        const uint64_t rows = ctxp::cache_rows(positions, (int) ratio);
        core::ConversationKv k;
        k.format = ctxp::cell_format(fmt_);
        k.page_size = ratio;
        k.cells = (int64_t) rows * ratio;
        k.k.resize_for_overwrite(rows * lat_b_);
        k.v.resize_for_overwrite(rows * idx_b_);
        const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(comp_kv_[(size_t) il], k.k) || !down(comp_ik_[(size_t) il], k.v)) {
            err = "deepseek41: reading a cache back failed";
            return false;
        }
        kv.push_back(std::move(k));
    }
    return true;
}

// Restores every cache resident on this card (both primary-owned and read-only replicated) by indexing into `kv` in
// global kv-source layer order (L2, L8, L14, L20).
bool KernelOps::restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) {
    core::OnDevice here(dev_);
    if (!ensure_writable(0, backed_positions_, stream, err)) return false;
    cudaStreamSynchronize((cudaStream_t) stream);
    size_t global_idx = 0;
    for (int il = 0; il < g_.n_layers; ++il) {
        if (!ctxp::owns_cache(il, g_.compress_ratio[(size_t) il])) continue;
        if (!pk_[(size_t) il].empty()) {
            if (global_idx >= kv.size() || kv[global_idx].page_size != g_.compress_ratio[(size_t) il] ||
                kv[global_idx].format != ctxp::cell_format(fmt_)) {
                err = "deepseek41: a parked conversation has other caches";
                return false;
            }
            const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from) {
                return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                    return basalt::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            };
            if (!up(comp_kv_[(size_t) il], kv[global_idx].k) || !up(comp_ik_[(size_t) il], kv[global_idx].v)) {
                err = "deepseek41: writing a cache back failed";
                return false;
            }
        }
        ++global_idx;
    }
    return true;
}

size_t KernelOps::turn_bytes() const {
    const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
    size_t total = 0;
    for (size_t il = 0; il < ring_.size(); ++il) {
        if (ring_[il]) total += ring_b;
        if (st_kv_[il]) total += 2 * (size_t) g_.compress_ratio[il] * kLatent * 4;
    }
    return total;
}

void KernelOps::turn_regions(std::vector<core::DeviceRegion>& out) const {
    const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
    for (size_t il = 0; il < ring_.size(); ++il) {
        if (ring_[il]) out.push_back({ring_[il], ring_b});
        if (st_kv_[il]) {
            const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
            out.push_back({st_kv_[il], n});
            out.push_back({st_sc_[il], n});
        }
    }
}

void KernelOps::reset() {
    win_n_ = 0;
    if (fixed_.backed() < 1) return;   // unmapped: its first position maps it zeroed
    core::OnDevice here(dev_);   // the memsets name no device: they stand where the card's state lives
    for (size_t il = 0; il < st_kv_.size(); ++il) {
        if (!st_kv_[il]) continue;
        const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
        cudaMemset(st_kv_[il], 0, n);
        cudaMemset(st_sc_[il], 0, n);
    }
}

bool KernelOps::attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int,
                     void* stream, std::string& err) {
    if (!ensure_positions(pos0 + n_tokens, err) || !ensure_writable(pos0, pos0 + n_tokens, stream, err) ||
        !batch_open(err))
        return false;
    return batch_->run(il, pos0, n_tokens, x, out, stream, err);
}

bool KernelOps::open_batch(int max_tokens, std::string& err, int attn_sub_cap) {
    close_batch();
    core::OnDevice here(dev_);   // the batch attention's workspaces live on this card
    AttnCaches c;
    c.ring = &ring_;
    c.comp_kv = &comp_kv_;
    c.comp_ik = &comp_ik_;
    c.st_kv = &st_kv_;
    c.st_sc = &st_sc_;
    c.format = fmt_;
    c.freq[0] = freq_[0];
    c.freq[1] = freq_[1];
    c.rope = rope_;
    c.device = dev_;
    const bool compact_joined = attn_sub_cap > 0 && attn_sub_cap < max_tokens;
    const bool cacheable =
        !compact_joined && prefillp::attn_batch_cacheable(max_tokens, prefillp::short_chunk(m_.prompt_dims()));
    std::shared_ptr<AttnBatch> stale;
    {
        std::lock_guard<std::mutex> lk(m_.shared_prefill_mutex());
        auto& shared = m_.shared_attn_batch(card_);
        int& shared_cap = m_.shared_attn_batch_cap(card_);
        const bool shared_idle = !shared || shared.use_count() == 1;
        if (cacheable && shared && shared_idle && shared_cap >= max_tokens) {
            batch_ = shared;   // claim under mutex so no concurrent caller can alias an active AttnBatch
        } else if (shared && shared_idle) {
            stale = std::move(shared);
            shared_cap = 0;
        }
    }
    if (batch_) {
        batch_->rebind(c);
        return true;
    }
    stale.reset();   // free superseded idle shared AttnBatch VRAM before allocating a new one
    std::shared_ptr<AttnBatch> fresh = make_attn_batch(m_, c, max_tokens, ctx_, err, compact_joined ? attn_sub_cap : 0);
    if (!fresh) return false;
    if (cacheable) {
        std::lock_guard<std::mutex> lk(m_.shared_prefill_mutex());
        auto& shared = m_.shared_attn_batch(card_);
        if (!shared) {
            shared = fresh;
            m_.shared_attn_batch_cap(card_) = max_tokens;
        }
    }
    batch_ = std::move(fresh);
    return true;
}

void KernelOps::close_batch() {
    core::OnDevice here(dev_);
    std::shared_ptr<AttnBatch> drop_local = std::move(batch_);
    if (drop_local) drop_local->detach();
    std::shared_ptr<AttnBatch> drop_shared;
    if (drop_local) {
        std::lock_guard<std::mutex> lk(m_.shared_prefill_mutex());
        auto& shared = m_.shared_attn_batch(card_);
        if (drop_local == shared && !m_.shared_prefill()) {
            drop_shared = std::move(shared);
            m_.shared_attn_batch_cap(card_) = 0;
        }
    }
    drop_local.reset();
    drop_shared.reset();
}

bool KernelOps::batch_open(std::string& err) const {
    if (!batch_) err = "deepseek41: the batched attention runs only inside a prompt read";
    return batch_ != nullptr;
}

bool KernelOps::prepare_attn_batch_segments(const BatchAttnSeg* segs, int n_segs, void* stream, std::string& err) {
    if (!batch_open(err)) return false;
    std::vector<AttnBatchSeg> out((size_t) std::max(0, n_segs));
    for (int i = 0; i < n_segs; ++i) out[(size_t) i] = {segs[i].pos0, segs[i].row0, segs[i].n_tokens};
    return batch_->prepare_segments(out.data(), n_segs, stream, err);
}

bool KernelOps::attention_batch_segment(int il, LayerOps& owner, int64_t pos0, int row0, int n_tokens, const float* x,
                                        float* out, void* stream, std::string& err) {
    auto& seg = static_cast<KernelOps&>(owner);
    if (!seg.ensure_positions(pos0 + n_tokens, err) || !seg.ensure_writable(pos0, pos0 + n_tokens, stream, err) ||
        !batch_open(err))
        return false;
    AttnCaches sc;
    sc.ring = &seg.ring_;
    sc.comp_kv = &seg.comp_kv_;
    sc.comp_ik = &seg.comp_ik_;
    sc.st_kv = &seg.st_kv_;
    sc.st_sc = &seg.st_sc_;
    sc.format = seg.fmt_;
    sc.freq[0] = seg.freq_[0];
    sc.freq[1] = seg.freq_[1];
    sc.rope = seg.rope_;
    sc.device = seg.dev_;
    return batch_->run_segment(sc, il, pos0, row0, n_tokens, x, out, stream, err);
}

bool KernelOps::stage_token(int64_t pos, int T, void* stream, std::string& err) {
    core::OnDevice here(dev_);   // the sync and the tier's reclaim below stand on this card
    if (pos + T > ctx_) {
        err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
        return false;
    }
    if (!ensure_positions(pos + T, err)) return false;
    if (!ensure_writable(pos, pos + T, stream, err)) return false;
    if (lent_here_) {
        // the caches took the tier's slots: what is left above the reserve goes back to it now, as no prompt path
        // closes after a short read
        lent_here_ = false;
        std::string e;
        cudaDeviceSynchronize();
        if (!tier_->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tier_->grow();
    }
    if (!ensure_tier(err)) return false;
    commit_window(pos, stream);
    if (T > 1) {
        win_pos0_ = pos;
        win_n_ = T;
    }
    return stage_positions(pos, T, stream);
}

void KernelOps::commit_window(int64_t next_pos, void* stream) {
    if (!win_n_) return;
    const int q = (int) std::clamp<int64_t>(next_pos - win_pos0_, 0, win_n_);
    win_n_ = 0;
    for (int il = 0; il < g_.n_layers; ++il)
        if (m_.card_of(il) == card_ && g_.compress_ratio[(size_t) il] && kv_source(il) == il)
            compress_window_commit(compress_args(il), dpos_ + il * kPosStride, q, cws_l_[il], stream);
}

bool KernelOps::attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    if (T > staged_T_) {
        err = "deepseek41: window attention called for a window that was not staged";
        return false;
    }
    return attn_impl(il, T, x, out, stream, err);
}

bool KernelOps::positions_backed(int64_t positions) const {
    if (positions <= backed_positions_) return true;
    if (positions > ctx_ || fixed_.backed() < 1) return false;
    for (int il = 0; il < g_.n_layers; ++il)
        if (!pk_[(size_t) il].empty() && !pk_[(size_t) il].fits_backed(rows_of(il, positions))) return false;
    return true;
}

// Backs the compressed caches up to `positions` from the model's KV pool: refused, with nothing changed, when the pool
// is short (kv_pool_short). When the card is full the expert tier gives back its loan of spare slots and the mapping is
// tried again; when that is not enough (a step maps a granule on every layer at once) it lends all its slots, as a long
// prompt read does, and stage_token takes back what is left.
bool KernelOps::ensure_positions(int64_t positions, std::string& err) {
    pool_short_ = false;
    if (positions <= backed_positions_) return true;
    if (positions > ctx_) {
        err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
        return false;
    }
    // Fast path: physical VMM granules already mapped cover `positions` with zero new allocation or CUDA work.
    if (positions_backed(positions)) {
        for (int il = 0; il < g_.n_layers; ++il)
            if (!pk_[(size_t) il].empty()) pk_[(size_t) il].advance_within_backed(rows_of(il, positions));
        backed_positions_ = positions;
        return true;
    }
    core::OnDevice here(dev_);   // the mappings and the tier's slots are the card's own
    core::SharedKvPool& pool = m_.kv_pool(card_);
    uint64_t need = 0;
    {
        need = fixed_.growth(1);
        for (int il = 0; il < g_.n_layers; ++il)
            if (!pk_[(size_t) il].empty()) need += pk_[(size_t) il].growth(rows_of(il, positions));
        const std::lock_guard<std::mutex> lk(pool.mu);
        if (need > pool.pool.free()) {
            pool_short_ = true;
            err = "deepseek41: the KV pool has no room for " + std::to_string(positions) + " positions in this session (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    bool released_held = false;
    bool released_bgraphs = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::string e;
        bool ok = true;
        bool usable = true;
        const uint64_t keep = tier_ ? tier_->free_floor() : 0;
        if (fixed_.backed() < 1) {
            bool refused = false;
            ok = fixed_.back(1, pool, nullptr, refused, e, keep);
            usable = usable && fixed_.usable();
        }
        for (int il = 0; il < g_.n_layers && ok; ++il) {
            if (pk_[(size_t) il].empty()) continue;
            bool refused = false;
            ok = pk_[(size_t) il].back(rows_of(il, positions), pool, nullptr, refused, e, keep);
            usable = usable && pk_[(size_t) il].usable();
        }
        if (ok) {
            backed_positions_ = positions;
            return true;
        }
        if (!usable) {
            err = "deepseek41: the compressed caches cannot be mapped: " + e;
            return false;
        }
        if (!released_held && !batch_ && (m_.held_prompt().owner || m_.has_shared_prefill())) {
            released_held = true;
            m_.release_held_prompt();
            cudaSetDevice(dev_);
            --attempt;
            continue;
        }
        if (!released_bgraphs && m_.batch_graphs(card_)) {
            released_bgraphs = true;
            cudaDeviceSynchronize();
            if (m_.release_batch_graphs(card_)) {
                cudaSetDevice(dev_);
                --attempt;
                continue;
            }
        }
        if (attempt == 0 && tier_) {
            cudaDeviceSynchronize();
            if (tier_->partial_lend() && need > 0) {
                const int64_t before = tier_->slots();
                if (tier_->lend(need) && tier_->slots() < before) {
                    lent_here_ = true;
                    basalt::log::warn("basalt deepseek41", "the compressed caches borrowed VRAM tier slots at %lld positions",
                                      (long long) positions);
                    continue;
                }
            }
            tier_->shrink();
            continue;
        }
        if (attempt == 1 && tier_ && tier_->partial_lend() && need > 0) {
            const int64_t before = tier_->slots();
            cudaDeviceSynchronize();
            if (tier_->lend(need)) {
                if (tier_->slots() < before) {
                    lent_here_ = true;
                    basalt::log::warn("basalt deepseek41", "the compressed caches borrowed VRAM tier slots at %lld positions",
                                      (long long) positions);
                }
                continue;
            }
        }
        if (attempt <= 2 && tier_) {
            const int64_t before = tier_->slots();
            cudaDeviceSynchronize();
            tier_->lend_all();
            if (tier_->slots() < before) {   // a prompt path that lent the tier on purpose keeps it
                lent_here_ = true;
                basalt::log::warn("basalt deepseek41", "the compressed caches took the VRAM tier's slots at %lld positions",
                                  (long long) positions);
            }
            attempt = 2;
            continue;
        }
        // Roll back any layers already grown during the failed attempt so refused mappings leave no leaked pages.
        for (int il = 0; il < g_.n_layers; ++il)
            if (!pk_[(size_t) il].empty())
                pk_[(size_t) il].trim(backed_positions_ > 0 ? rows_of(il, backed_positions_) : 0, pool);
        if (backed_positions_ <= 0) fixed_.trim(0, pool);
        reclaim_kv_loan();
        pool_short_ = true;
        err = "deepseek41: not enough free device memory for a context of " + std::to_string(positions) +
              " tokens (" + e + "); a smaller --max-context leaves more for the expert tier";
        return false;
    }
    return false;
}

uint64_t KernelOps::fixed_bytes(const DsModel& m, int card, uint64_t extra_fixed) {
    const Geometry& g = m.geo();
    const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint64_t b = aligned((uint64_t) g.n_layers * kPosStride * 4) + aligned(extra_fixed);
    for (int il = 0; il < g.n_layers; ++il) {
        if (m.card_of(il) != card) continue;
        b += aligned((uint64_t) kWindowSlots * win_row_bytes(m.cache_format()));
        if (g.compress_ratio[(size_t) il] && kv_source(il) == il)
            b += 2 * aligned((uint64_t) g.compress_ratio[(size_t) il] * kLatent * 4) + aligned(compress_workspace_bytes());
    }
    return b;
}

core::KvFloorShape DsModel::kv_floor_shape(int card) const {
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t fixed = KernelOps::fixed_bytes(*this, card, session_rows_bytes(card));
    const uint64_t lat_b = ctxp::latent_row_bytes(cache_format()), idx_b = ctxp::index_row_bytes(cache_format());
    const std::vector<int> ratios = card_cache_ratios(card);   // the card's owned + replicated kv-source caches
    const int64_t ctx = context();
    core::KvFloorShape s;
    s.label = cards() > 1 ? "CUDA" + std::to_string(card_device(card)) : std::string();
    s.plan.slots = sessions();
    s.plan.context = ctx;
    s.plan.conv = [=](int64_t p) {
        uint64_t n = core::kv_pages(fixed, gran);
        for (const int r : ratios) {
            const uint64_t rows = std::min<uint64_t>(ctxp::cache_rows(p, r), (uint64_t) (ctx / r + 1));
            n += core::kv_pages(rows * lat_b, gran) + core::kv_pages(rows * idx_b, gran);
        }
        return n;
    };
    // the expert tier, opened after the floor, keeps its least placement beside the staging the session makes first
    s.after = session_bytes() + core::ExpertTier::least_free(tier_spec(card, /*for_plan=*/true), tier_reserve(card));
    return s;
}

bool KernelOps::share_prefix_from(LayerOps& src_base, int64_t positions, void* stream, std::string& err) {
    pool_short_ = false;
    auto& src = static_cast<KernelOps&>(src_base);
    if (positions <= 0 || positions > ctx_ || positions > src.backed_positions_) {
        err = "deepseek41: prefix share length exceeds source backing";
        return false;
    }
    core::OnDevice here(dev_);
    core::SharedKvPool& pool = m_.kv_pool(card_);
    // Reset any prior backing on this slot before binding shared prefix pages.
    if (backed_positions_ > 0) trim_to(0);
    const uint64_t keep = tier_ ? tier_->free_floor() : 0;
    bool released_held = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool refused = false;
        std::string e;
        bool ok = true;
        if (fixed_.backed() < 1) ok = fixed_.back(1, pool, stream, refused, e, keep);
        int done_il = 0;
        for (; done_il < g_.n_layers && ok; ++done_il) {
            if (pk_[(size_t) done_il].empty()) continue;
            const int64_t ratio = g_.compress_ratio[(size_t) done_il];
            const int64_t rows = rows_of(done_il, positions);
            // Rows strictly below positions / ratio are finalized compressed blocks immutable to a forward-moving source.
            const int64_t imm_rows = positions / ratio;
            ok = pk_[(size_t) done_il].share_prefix(src.pk_[(size_t) done_il], rows, pool, stream, refused, e, keep,
                                                    imm_rows);
        }
        if (ok) {
            backed_positions_ = positions;
            return true;
        }
        for (int j = 0; j < done_il; ++j)
            if (!pk_[(size_t) j].empty()) pk_[(size_t) j].trim(0, pool);
        fixed_.trim(0, pool);
        backed_positions_ = 0;
        if (attempt == 0 && refused) {
            if (!released_held && !batch_ && (m_.held_prompt().owner || m_.has_shared_prefill())) {
                released_held = true;
                m_.release_held_prompt();
                cudaSetDevice(dev_);
            }
            if (tier_) {
                cudaDeviceSynchronize();
                tier_->shrink();
                continue;
            }
        }
        pool_short_ = refused;
        err = "deepseek41: prefix share failed (" + e + ")";
        return false;
    }
    return false;
}

bool KernelOps::ensure_writable(int64_t from_pos, int64_t to_pos, void* stream, std::string& err) {
    pool_short_ = false;
    if (from_pos >= to_pos) return true;
    bool any = false;
    for (const core::PooledKv& p : pk_)
        if (!p.empty() && p.any_shared()) { any = true; break; }
    if (!any) return true;
    core::OnDevice here(dev_);
    core::SharedKvPool& pool = m_.kv_pool(card_);
    const uint64_t keep = tier_ ? tier_->free_floor() : 0;
    for (int il = 0; il < g_.n_layers; ++il) {
        if (pk_[(size_t) il].empty() || !pk_[(size_t) il].any_shared()) continue;
        const int64_t ratio = g_.compress_ratio[(size_t) il];
        const int64_t r0 = std::max<int64_t>(0, from_pos / ratio);
        const int64_t r1 = rows_of(il, to_pos);
        bool refused = false;
        std::string e;
        if (!pk_[(size_t) il].ensure_writable(r0, r1, pool, stream, refused, e, keep)) {
            if (refused && tier_) {
                if (!batch_ && (m_.held_prompt().owner || m_.has_shared_prefill())) {
                    m_.release_held_prompt();
                    cudaSetDevice(dev_);
                }
                cudaDeviceSynchronize();
                tier_->shrink();
                refused = false;
                e.clear();
                if (pk_[(size_t) il].ensure_writable(r0, r1, pool, stream, refused, e, keep)) continue;
            }
            pool_short_ = refused;
            err = "deepseek41: Copy-on-Write split failed (" + e + ")";
            return false;
        }
    }
    return true;
}

void KernelOps::trim_to(int64_t keep) {
    if (keep >= backed_positions_) return;
    core::OnDevice here(dev_);
    for (int il = 0; il < g_.n_layers; ++il)
        if (!pk_[(size_t) il].empty()) pk_[(size_t) il].trim(keep > 0 ? rows_of(il, keep) : 0, m_.kv_pool(card_));
    if (keep <= 0) fixed_.trim(0, m_.kv_pool(card_));
    backed_positions_ = keep;
}

void KernelOps::reclaim_kv_loan() {
    core::OnDevice here(dev_);
    if (lent_here_ && tier_) {
        std::string r;
        if (!tier_->reclaim(r))
            basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed after KV refusal: %s", r.c_str());
        lent_here_ = false;
    }
    if (tier_) tier_->grow();
}

uint64_t KernelOps::kv_backing() const {
    uint64_t n = fixed_.backing();
    for (const core::PooledKv& p : pk_) n += p.backing();
    return n;
}

bool KernelOps::stage_positions(int64_t pos0, int T, void* stream) {
    for (int il = 0; il < g_.n_layers; ++il) {
        const int ratio = g_.compress_ratio[(size_t) il];
        int32_t* h = h_pos_ + il * kPosStride;
        for (int t = 0; t < T; ++t) {
            const int32_t p32 = (int32_t) (pos0 + t);
            const int32_t start = std::max<int32_t>(0, p32 - (kWindow - 1));
            h[t] = p32;
            h[kMaxT + t] = start;
            h[2 * kMaxT + t] = p32 - start + 1;
            h[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
        }
    }
    cudaMemcpyAsync(dpos_, h_pos_, (size_t) g_.n_layers * kPosStride * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    staged_pos_ = pos0;
    staged_T_ = T;
    return true;
}

bool KernelOps::attention(int il, int64_t pos, int32_t token, const float* x, float* out, void* stream,
               std::string& err) {
    (void) token;
    if (staged_pos_ != pos || staged_T_ != 1) {
        err = "deepseek41: attention called for a position that was not staged";
        return false;
    }
    return attn_impl(il, 1, x, out, stream, err);
}

std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card, uint64_t extra_fixed) {
    auto o = std::make_unique<KernelOps>(model, card);
    if (!o->init(extra_fixed, err)) return nullptr;
    return o;
}

uint64_t DsModel::session_bytes() const { return staged_bytes(expert_staging(*this)); }

uint64_t DsModel::slot_buffer_bytes(int) const { return 0; }   // KernelOps reuses card-shared CardScratch::freq_

core::ExpertTier::Reserve DsModel::tier_reserve(int card) const {
    const prefillp::Dims d = prompt_dims();
    const uint64_t mod_room = d.stq_dq_bytes > 0 ? kStqModuleRoom : kModuleRoom;
    const uint64_t caches = context_bytes(card);
    core::ExpertTier::Reserve r;
    // Keep `r.copies` as the hard copies-only floor (used by `least_free` and KV-floor sizing) while `r.beside_homes`
    // reserves the standing short/concurrent prefill workspace softly when VRAM allows. Pass `kShortMargin` and
    // `kMargin` separately so `ExpertTier` absorbs them into `max(margin, free_floor)` matching `make_prefill_fit`.
    r.beside_homes = prefillp::workspace_bytes(d, prefillp::short_chunk(d));
    r.short_margin = prefillp::kShortMargin;
    r.copies = caches + mod_room;
    r.caches = caches;
    // beside the homes a prompt keeps the full context's caches and a kHomeChunk chunk, and a shorter prompt (whose
    // caches are small) the largest chunk the context allows
    const uint64_t prompt_room = std::max(caches + prefillp::workspace_bytes(d, prefillp::kHomeChunk),
                                          prefillp::workspace_bytes(d, (int) std::min<int64_t>(prefillp::kMaxChunk, context())));
    // the projector's room rides on vision being on as well as the pack carrying one: with vision off the
    // encoder holds no memory of its own at rest -- its image buffers open with the flag alone -- so the homes take
    // the room back and a text-only start plans what it always planned minus the room.
    const uint64_t vision_term = vision_room(card, pack_.vision.bytes, tiers_.vision);
    // STQ/EXL3 packs do not run the MMQ read-ahead ring (see prefill_plan.hpp), so they do not reserve ahead_bytes.
    r.homes = prompt_room + (d.stq_dq_bytes > 0 ? 0 : prefillp::ahead_bytes(d)) + mod_room + vision_term;
    r.homes_margin = prefillp::kMargin;
    r.modules = mod_room;
    return r;
}

}  // namespace basalt::models::deepseek41
