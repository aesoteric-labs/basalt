// src/models/deepseek41/ops_kernels_attn.cpp - KernelOps attention: compressor arguments, attention rows and the tier check.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/core/pcie_d2h_fence.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/platform/cpu.hpp"

namespace basalt::models::deepseek41 {

CompressArgs KernelOps::compress_args(int il) {
    const int ratio = g_.compress_ratio[(size_t) il];
    auto T = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wc = T("attn_compressor_kv.weight"), *cn = T("attn_compressor_norm.weight");
    const DevTensor *wg = ratio == 2 ? T("attn_compressor_gate.weight") : nullptr;
    const DevTensor *ik = T("indexer.attn_k.weight"), *ikn = T("indexer.k_norm.weight");
    CompressArgs ca;
    ca.ratio = ratio;
    ca.format = fmt_;
    ca.rms_eps = g_.rms_eps;
    ca.n_embd = kAttnEmbd;
    ca.w_kv = wc ? (const uint16_t*) wc->ptr : nullptr;
    ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
    ca.norm_w = cn ? (const float*) cn->ptr : nullptr;
    ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
    ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
    ca.rope_freq = freq_[1];
    ca.state_kv = st_kv_[il];
    ca.state_score = st_sc_[il];
    ca.comp_kv = comp_kv_[il];
    ca.comp_ik = comp_ik_[il];
    return ca;
}

// Attention of T staged tokens (T == 1: the single-token decode; T > 1 or a window: the verify pass): one segment.
bool KernelOps::attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    KernelOps* self = this;
    const int row0 = 0;
    return attn_rows(il, 1, &self, &row0, &T, T, dpos_ + il * kPosStride, x, out, stream, err);
}

bool KernelOps::attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const int32_t* pos,
                    const float* x, float* out, void* stream, std::string& err) {
    KernelOps* ops[kMaxRows];
    if (n_segs < 1 || n_segs > kMaxRows || rows < 1 || rows > m_.batch_rows()) {
        err = "deepseek41: a batch window of " + std::to_string(rows) + " rows";
        return false;
    }
    int covered = 0;
    for (int i = 0; i < n_segs; ++i) {
        ops[i] = static_cast<KernelOps*>(segs[i]);
        if (n[i] < 1 || row0[i] != covered || covered + n[i] > rows) {
            err = "deepseek41: window attention segment row range out of bounds";
            return false;
        }
        if (n[i] > ops[i]->staged_T_ || n[i] > kMaxT) {
            err = "deepseek41: window attention called for a window that was not staged";
            return false;
        }
        covered += n[i];
    }
    if (covered != rows) {
        err = "deepseek41: window attention segments do not cover every row";
        return false;
    }
    return attn_rows(il, n_segs, ops, row0, n, rows, pos, x, out, stream, err);
}

const int32_t* KernelOps::window_positions(const int32_t* pos, int rows, void* stream) {
    put_words(pos, sc_->wpos, rows, stream);
    return sc_->wpos;
}

bool KernelOps::stage_batch_attn(int n_segs, LayerOps* const* segs, const int* row0, const int* nr,
                                 const int32_t* pos, int rows, void* stream, std::string& err) {
    if (n_segs < 1 || n_segs > kMaxRows || rows < 1 || rows > m_.batch_rows() || rows > kMaxRows) {
        err = "deepseek41: a batch window of " + std::to_string(rows) + " rows";
        return false;
    }
    KernelOps* ops[kMaxRows];
    int covered = 0;
    for (int i = 0; i < n_segs; ++i) {
        ops[i] = static_cast<KernelOps*>(segs[i]);
        if (nr[i] < 1 || row0[i] != covered || covered + nr[i] > rows) {
            err = "deepseek41: window attention segment row range out of bounds";
            return false;
        }
        if (nr[i] > ops[i]->staged_T_ || nr[i] > kMaxT) {
            err = "deepseek41: window attention called for a window that was not staged";
            return false;
        }
        covered += nr[i];
    }
    if (covered != rows) {
        err = "deepseek41: window attention segments do not cover every row";
        return false;
    }
    auto* hdr = reinterpret_cast<BatchAttnMetaHeader*>(sc_->h_attn_meta);
    auto** rings = reinterpret_cast<void**>(sc_->h_attn_meta + sizeof(BatchAttnMetaHeader));
    for (int i = 0; i < n_segs; ++i) {
        hdr->dpos_base[i] = ops[i]->dpos_;
        hdr->seg_nr[i] = (uint8_t) nr[i];
        for (int t = 0; t < nr[i]; ++t) {
            const int r = row0[i] + t;
            hdr->row_seg[r] = (uint8_t) i;
            hdr->row_local[r] = (uint8_t) t;
            hdr->wpos[r] = pos[r];
        }
    }
    for (int s = 0; s < sc_->n_kv_src; ++s) {
        const int ks = sc_->kv_src_layers[s];
        for (int i = 0; i < n_segs; ++i) {
            hdr->comp_kv[s][i] = ops[i]->comp_kv_[(size_t) ks];
            hdr->comp_ik[s][i] = ops[i]->comp_ik_[(size_t) ks];
            hdr->st_kv[s][i] = ops[i]->st_kv_[(size_t) ks];
            hdr->st_sc[s][i] = ops[i]->st_sc_[(size_t) ks];
            hdr->cws_l[s][i] = ops[i]->cws_l_[(size_t) ks];
        }
    }
    if (sc_->has_dfly_tap) {
        for (int s = 0; s < sc_->n_idx_src; ++s) {
            const int il = sc_->idx_src_layers[s];
            for (int i = 0; i < n_segs; ++i) {
                int32_t* dst = nullptr;
                if (ops[i]->dfly_sel_) {
                    for (size_t d = 0; d < ops[i]->dfly_idx_layers_.size(); ++d) {
                        if (ops[i]->dfly_idx_layers_[d] == il) {
                            dst = ops[i]->dfly_sel_ + d * (size_t) kMaxT * kTopK;
                            break;
                        }
                    }
                }
                hdr->dfly_sel[s][i] = dst;
            }
        }
    }
    for (int li = 0; li < sc_->nl_card; ++li) {
        const int il = sc_->il_lo + li;
        void** lring = rings + (size_t) li * kMaxRows;
        for (int i = 0; i < n_segs; ++i) lring[i] = ops[i]->ring_[(size_t) il];
    }
    if (cudaMemcpyAsync(sc_->d_attn_meta, sc_->h_attn_meta, sc_->attn_meta_bytes, cudaMemcpyHostToDevice,
                        (cudaStream_t) stream) != cudaSuccess) {
        err = std::string("deepseek41: batch attention metadata upload: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KernelOps::attn_layer_capturable(int il) const {
    const int ratio = g_.compress_ratio[(size_t) il];
    const bool compressing = ratio && kv_source(il) == il;
    const bool indexing = ratio && index_source(il) == il;
    if (!compressing && !indexing) return true;
    if (fmt_ != CacheFormat::Fp8 || !sc_) return false;
    const int li = il - sc_->il_lo;
    if (li < 0 || li >= sc_->nl_card) return false;
    if (sc_->layer_kv_slot[(size_t) li] < 0) return false;
    if (indexing && sc_->layer_idx_slot[(size_t) li] < 0) return false;
    return true;
}

bool KernelOps::attention_rows_full_graph(int il, int R, const float* x, float* out, void* stream, std::string& err,
                                          bool x_q8_ready) {
    const int li = il - sc_->il_lo;
    if (li < 0 || li >= sc_->nl_card) {
        err = "deepseek41: layer " + std::to_string(il) + " does not belong to card " + std::to_string(card_);
        return false;
    }
    const int ratio = g_.compress_ratio[(size_t) il];
    const int kind = ratio ? 1 : 0;
    const bool compressing = ratio && kv_source(il) == il;
    const bool indexing = ratio && index_source(il) == il;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                    *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"), *oa = W("attn_output_a.weight"),
                    *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
    if (!wkv || !kvn || !qa || !qan || !qb || !oa || !ob || !sk) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    const DevTensor *wc = compressing ? W("attn_compressor_kv.weight") : nullptr;
    const DevTensor *cn = compressing ? W("attn_compressor_norm.weight") : nullptr;
    const DevTensor *wg = (compressing && ratio == 2) ? W("attn_compressor_gate.weight") : nullptr;
    const DevTensor *ik = compressing ? W("indexer.attn_k.weight") : nullptr;
    const DevTensor *ikn = compressing ? W("indexer.k_norm.weight") : nullptr;
    if (compressing && (!wc || !cn || (ratio == 2 && !wg))) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
        return false;
    }
    const DevTensor *iqb = indexing ? W("indexer.attn_q_b.weight") : nullptr;
    const DevTensor *ipj = indexing ? W("indexer.proj.weight") : nullptr;
    if (indexing && (!iqb || !ipj)) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
        return false;
    }
    cudaStream_t ms = (cudaStream_t) stream;
    const auto failed = [&](const char* what) {
        err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    const auto* d_hdr = reinterpret_cast<const BatchAttnMetaHeader*>(sc_->d_attn_meta);
    void* const* d_rings =
        reinterpret_cast<void* const*>(sc_->d_attn_meta + sizeof(BatchAttnMetaHeader)) + (size_t) li * kMaxRows;
    const int kv_slot = sc_->layer_kv_slot[(size_t) li];
    const int idx_slot = sc_->layer_idx_slot[(size_t) li];

    ds41_l2_prefetch_q8(qa->type, qa->ptr, (size_t) qa->bytes, stream);
    if (!x_q8_ready) kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, R, stream);
    const bool fuse_qkv =
        ds41_dense_proj_pair_fuses(qa->type, wkv->type, kAttnEmbd, kAttnQRank, kLatent, R, qa->ptr, wkv->ptr, xq_);
    if (!fuse_qkv) {
        if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        ds41_dense_proj(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        kv_window_batch_dev(kvraw_, (const float*) kvn->ptr, d_hdr->wpos, R, g_.rms_eps, sc_->freq[kind], d_rings,
                            d_hdr->row_seg, fmt_, br_[0]);
    }

    if (compressing || indexing) {
        if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        if (compressing) {
            CompressBatchDevArgs ca;
            ca.ratio = ratio;
            ca.rms_eps = g_.rms_eps;
            ca.n_embd = kAttnEmbd;
            ca.w_kv = (const uint16_t*) wc->ptr;
            ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
            ca.norm_w = (const float*) cn->ptr;
            ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
            ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
            ca.rope_freq = sc_->freq[1];
            ca.format = fmt_;
            ca.row_seg = d_hdr->row_seg;
            ca.row_local = d_hdr->row_local;
            ca.seg_nr = d_hdr->seg_nr;
            ca.seg_state_kv = d_hdr->st_kv[kv_slot];
            ca.seg_state_score = d_hdr->st_sc[kv_slot];
            ca.seg_comp_kv = d_hdr->comp_kv[kv_slot];
            ca.seg_comp_ik = d_hdr->comp_ik[kv_slot];
            ca.seg_cws = d_hdr->cws_l[kv_slot];
            compress_batch_dev(ca, x, d_hdr->wpos, R, cws_, br_[1]);
        }
        if (indexing) {
            gemv_bf16((const uint16_t*) ipj->ptr, x, R, kAttnEmbd, kIdxHeads, idx_iw_, br_[1]);
        }
    }

    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
    if (fuse_qkv) {
        ds41_dense_proj_pair(qa->type, qa->ptr, qr_, kAttnQRank, wkv->type, wkv->ptr, kvraw_, kLatent, xq_, kAttnEmbd,
                             R, stream);
        q_norm_q8_1_kv_window_batch_dev(qr_, (const float*) qan->ptr, xq2_, kvraw_, (const float*) kvn->ptr,
                                        d_hdr->wpos, sc_->freq[kind], d_rings, d_hdr->row_seg, fmt_ == CacheFormat::Fp8,
                                        g_.rms_eps, R, stream);
    } else {
        q_latent(xq_, qw, R, qr_, xq2_, stream);
    }
    if (indexing) {
        if (!after(ms, br_[1], br_ev_[2])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        IndexerBatchDevArgs iba;
        iba.mode = index_mode(il);
        iba.ratio = ratio;
        iba.n_embd = kAttnEmbd;
        iba.max_n_comp = ctx_ / ratio + 1;
        iba.format = fmt_;
        iba.w_q = (const uint16_t*) iqb->ptr;
        iba.rope_freq = sc_->freq[1];
        iba.n_rows = R;
        iba.seg_comp_ik = reinterpret_cast<const void* const*>(d_hdr->comp_ik[kv_slot]);
        iba.row_seg = d_hdr->row_seg;
        iba.row_local = d_hdr->row_local;
        iba.seg_dfly_sel = sc_->has_dfly_tap ? d_hdr->dfly_sel[idx_slot] : nullptr;
        iba.cand_ids = cand_;
        iba.cand_n = cand_n_;
        iba.out_ids = ids_;
        iba.out_n = idn_;
        indexer_rank_batch_dev(iba, qr_, d_hdr->wpos, idx_iq_, idx_iw_, iws_, iws_bytes_, br_[1]);
    }
    q_heads_proj(qw, R, xq2_, q_, stream);
    if ((!fuse_qkv && !after(br_[0], ms, br_ev_[4])) || ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])))
        return failed("attention branch");
    if (!fuse_qkv || compressing || indexing) kernels::pdl_state().plain = 1;

    MqaBatchDevArgs ba;
    ba.n_rows = R;
    ba.pos_stride = kMaxT;
    ba.dpos_layer_offset = il * kPosStride;
    ba.win_cap = kWindowSlots;
    ba.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
    ba.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
    ba.n_sel = ratio ? kTopK : 0;
    ba.q = q_;
    ba.sel = ratio ? ids_ : nullptr;
    ba.sinks = (const float*) sk->ptr;
    ba.qpos = d_hdr->wpos;
    ba.rope = rope_[kind];
    ba.out = nullptr;
    ba.out_q8 = xq_;
    ba.apply_q_rope = true;
    ba.seg_win = d_rings;
    ba.seg_comp = (ratio && kv_slot >= 0) ? reinterpret_cast<const void* const*>(d_hdr->comp_kv[kv_slot]) : nullptr;
    ba.seg_dpos = d_hdr->dpos_base;
    ba.row_seg = d_hdr->row_seg;
    ba.row_local = d_hdr->row_local;
    sparse_mqa_batch_dev(ba, mws_cap_, mws_, stream);
    AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
    attn_out_q8(ow, R, xq_, oa_, out, stream);
    m_.apply_proj_edit(il, ProjEditSite::AttnWoB, out, R, stream);
    return true;
}

bool KernelOps::attention_rows_pre_graph(int il, int R, const float* x, void* stream, std::string& err,
                                         bool x_q8_ready) {
    const int li = il - sc_->il_lo;
    if (li < 0 || li >= sc_->nl_card) {
        err = "deepseek41: layer " + std::to_string(il) + " does not belong to card " + std::to_string(card_);
        return false;
    }
    const int ratio = g_.compress_ratio[(size_t) il];
    const int kind = ratio ? 1 : 0;
    const bool indexing = ratio && index_source(il) == il;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                    *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight");
    if (!wkv || !kvn || !qa || !qan || !qb) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    const DevTensor* ipj = indexing ? W("indexer.proj.weight") : nullptr;
    if (indexing && !ipj) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
        return false;
    }
    cudaStream_t ms = (cudaStream_t) stream;
    const auto failed = [&](const char* what) {
        err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    const auto* d_hdr = reinterpret_cast<const BatchAttnMetaHeader*>(sc_->d_attn_meta);
    void* const* d_rings =
        reinterpret_cast<void* const*>(sc_->d_attn_meta + sizeof(BatchAttnMetaHeader)) + (size_t) li * kMaxRows;
    ds41_l2_prefetch_q8(qa->type, qa->ptr, (size_t) qa->bytes, stream);
    if (!x_q8_ready) kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, R, stream);
    const bool fuse_qkv =
        ds41_dense_proj_pair_fuses(qa->type, wkv->type, kAttnEmbd, kAttnQRank, kLatent, R, qa->ptr, wkv->ptr, xq_);
    if (!fuse_qkv) {
        if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        ds41_dense_proj(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        kv_window_batch_dev(kvraw_, (const float*) kvn->ptr, d_hdr->wpos, R, g_.rms_eps, sc_->freq[kind], d_rings,
                            d_hdr->row_seg, fmt_, br_[0]);
    }
    if (indexing) {
        if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        gemv_bf16((const uint16_t*) ipj->ptr, x, R, kAttnEmbd, kIdxHeads, idx_iw_, br_[1]);
    }
    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
    if (fuse_qkv) {
        ds41_dense_proj_pair(qa->type, qa->ptr, qr_, kAttnQRank, wkv->type, wkv->ptr, kvraw_, kLatent, xq_, kAttnEmbd,
                             R, stream);
        q_norm_q8_1_kv_window_batch_dev(qr_, (const float*) qan->ptr, xq2_, kvraw_, (const float*) kvn->ptr,
                                        d_hdr->wpos, sc_->freq[kind], d_rings, d_hdr->row_seg, fmt_ == CacheFormat::Fp8,
                                        g_.rms_eps, R, stream);
    } else {
        q_latent(xq_, qw, R, qr_, xq2_, stream);
    }
    if ((!fuse_qkv && !after(br_[0], ms, br_ev_[4])) || (indexing && !after(br_[1], ms, br_ev_[5])))
        return failed("attention branch");
    if (!fuse_qkv || indexing) kernels::pdl_state().plain = 1;
    return true;
}

bool KernelOps::attention_rows_mid_eager(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* nr,
                                         int R, const float* x, void* stream, std::string& err) {
    const int ratio = g_.compress_ratio[(size_t) il];
    const int ks = ratio ? kv_source(il) : -1;
    const bool compressing = ratio && ks == il;
    const bool indexing = ratio && index_source(il) == il;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *qa = W("attn_q_a.weight"), *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight");
    if (!qa || !qan || !qb) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    KernelOps* seg[kMaxRows];
    for (int i = 0; i < n_segs; ++i) seg[i] = static_cast<KernelOps*>(segs[i]);
    cudaStream_t ms = (cudaStream_t) stream;
    const auto failed = [&](const char* what) {
        err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    const auto* d_hdr = reinterpret_cast<const BatchAttnMetaHeader*>(sc_->d_attn_meta);
    if (compressing || indexing) {
        if (!after(ms, br_[1], br_ev_[2])) return failed("attention branch");
        kernels::pdl_state().plain = 1;
    }
    if (compressing) {
        if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") ||
            (ratio == 2 && !W("attn_compressor_gate.weight"))) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
            return false;
        }
        for (int i = 0; i < n_segs; ++i) {
            const CompressArgs ca = seg[i]->compress_args(il);
            const float* xs = x + (size_t) row0[i] * kAttnEmbd;
            const int32_t* dp = seg[i]->dpos_ + il * kPosStride;
            if (nr[i] > 1) compress_window(ca, xs, dp, nr[i], seg[i]->cws_l_[il], br_[1]);
            else compress(ca, xs, dp, 1, cws_, br_[1]);
        }
    }
    if (indexing) {
        const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
        if (!iqb || !ipj) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
            return false;
        }
        const int max_n_comp = ctx_ / ratio + 1;
        IndexerBatchArgs iba;
        iba.mode = index_mode(il);
        iba.ratio = ratio;
        iba.format = fmt_;
        iba.n_embd = kAttnEmbd;
        iba.w_q = (const uint16_t*) iqb->ptr;
        iba.w_proj = (const uint16_t*) ipj->ptr;
        iba.rope_freq = sc_->freq[1];
        iba.n_segs = n_segs;
        iba.n_rows = R;
        iba.cand_ids = cand_;
        iba.cand_n = cand_n_;
        iba.out_ids = ids_;
        iba.out_n = idn_;
        for (int i = 0; i < n_segs; ++i) {
            iba.comp_ik[i] = seg[i]->comp_ik_[ks];
            iba.seg_row0[i] = row0[i];
            iba.seg_nr[i] = nr[i];
            if (seg[i]->staged_pos_ >= 0) {
                const int64_t max_p = seg[i]->staged_pos_ + nr[i] - 1;
                iba.seg_n_comp[i] = std::max(1, std::min(max_n_comp, (int) (max_p / ratio) + 1));
            } else {
                iba.seg_n_comp[i] = max_n_comp;
            }
        }
        indexer_rank_batch(iba, qr_, d_hdr->wpos, idx_iq_, idx_iw_, iws_, iws_bytes_, br_[1]);
        for (int i = 0; i < n_segs; ++i) {
            if (seg[i]->dfly_sel_) {
                for (size_t s = 0; s < seg[i]->dfly_idx_layers_.size(); ++s) {
                    if (seg[i]->dfly_idx_layers_[s] == il) {
                        cudaMemcpyAsync(seg[i]->dfly_sel_ + s * (size_t) kMaxT * kTopK,
                                        ids_ + (size_t) row0[i] * kTopK,
                                        (size_t) nr[i] * kTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, br_[1]);
                        if (i + 1 < n_segs) kernels::pdl_state().plain = 1;
                    }
                }
            }
        }
    }
    kernels::pdl_state().plain = 1;
    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
    q_heads_proj(qw, R, xq2_, q_, stream);
    if ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])) return failed("attention branch");
    kernels::pdl_state().plain = 1;
    return true;
}

bool KernelOps::attention_rows_post_graph(int il, int R, float* out, void* stream, std::string& err) {
    const int li = il - sc_->il_lo;
    if (li < 0 || li >= sc_->nl_card) {
        err = "deepseek41: layer " + std::to_string(il) + " does not belong to card " + std::to_string(card_);
        return false;
    }
    const int ratio = g_.compress_ratio[(size_t) il];
    const int kind = ratio ? 1 : 0;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *oa = W("attn_output_a.weight"), *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
    if (!oa || !ob || !sk) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    const auto* d_hdr = reinterpret_cast<const BatchAttnMetaHeader*>(sc_->d_attn_meta);
    void* const* d_rings =
        reinterpret_cast<void* const*>(sc_->d_attn_meta + sizeof(BatchAttnMetaHeader)) + (size_t) li * kMaxRows;
    const int kv_slot = sc_->layer_kv_slot[(size_t) li];
    MqaBatchDevArgs ba;
    ba.n_rows = R;
    ba.pos_stride = kMaxT;
    ba.dpos_layer_offset = il * kPosStride;
    ba.win_cap = kWindowSlots;
    ba.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
    ba.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
    ba.n_sel = ratio ? kTopK : 0;
    ba.q = q_;
    ba.sel = ratio ? ids_ : nullptr;
    ba.sinks = (const float*) sk->ptr;
    ba.qpos = d_hdr->wpos;
    ba.rope = rope_[kind];
    ba.out = nullptr;
    ba.out_q8 = xq_;
    ba.apply_q_rope = true;
    ba.seg_win = d_rings;
    ba.seg_comp = (ratio && kv_slot >= 0) ? reinterpret_cast<const void* const*>(d_hdr->comp_kv[kv_slot]) : nullptr;
    ba.seg_dpos = d_hdr->dpos_base;
    ba.row_seg = d_hdr->row_seg;
    ba.row_local = d_hdr->row_local;
    sparse_mqa_batch_dev(ba, mws_cap_, mws_, stream);
    AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
    attn_out_q8(ow, R, xq_, oa_, out, stream);
    m_.apply_proj_edit(il, ProjEditSite::AttnWoB, out, R, stream);
    return true;
}

// Attention of a window's rows on the card's scratch: the projections over every row (each row's bits its own:
// native_mmvq's columns), each segment's ring, compressor, indexer and sparse attention through its session's
// state, as its own window of that many rows. `qpos`: the rows' positions on the device.
bool KernelOps::attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t* qpos,
               const float* x, float* out, void* stream, std::string& err) {
    const int ratio = g_.compress_ratio[(size_t) il];
    const int kind = ratio ? 1 : 0;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                    *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"), *oa = W("attn_output_a.weight"),
                    *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
    if (!wkv || !kvn || !qa || !qan || !qb || !oa || !ob || !sk) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    cudaStream_t ms = (cudaStream_t) stream;
    const auto failed = [&](const char* what) {
        err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    const auto dpos = [&](int i) { return seg[i]->dpos_ + il * kPosStride; };   // pos, window start, rows, visible rows

    // window latents, beside the query path: one product over every row, each segment's rows into its ring
    const auto run_kv_win = [&]() {
        if (n_segs == 1) {
            kv_window(kvraw_, (const float*) kvn->ptr, dpos(0), nr[0], g_.rms_eps, freq_[kind], nullptr,
                      seg[0]->ring_[il], fmt_, br_[0]);
        } else {
            KvWindowBatch kb;
            for (int i = 0; i < n_segs; ++i) {
                kb.ring[i] = seg[i]->ring_[il];
                for (int t = 0; t < nr[i]; ++t) kb.row_seg[row0[i] + t] = (uint8_t) i;
            }
            kv_window_batch(kvraw_, (const float*) kvn->ptr, qpos, R, g_.rms_eps, freq_[kind], kb, fmt_, br_[0]);
        }
    };
    ds41_l2_prefetch_q8(qa->type, qa->ptr, (size_t) qa->bytes, stream);
    kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, R, stream);
    const bool fuse_qkv =
        ds41_dense_proj_pair_fuses(qa->type, wkv->type, kAttnEmbd, kAttnQRank, kLatent, R, qa->ptr, wkv->ptr, xq_);
    if (!fuse_qkv) {
        if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        ds41_dense_proj(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        run_kv_win();
    }

    // the compressor and the indexer's head weights read only x: beside the query path as well
    const int ks = ratio ? kv_source(il) : -1;
    const bool compressing = ratio && ks == il, indexing = ratio && index_source(il) == il;
    IndexerBatchArgs iba;
    if (compressing || indexing) {
        if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        if (compressing) {
            if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") ||
                (ratio == 2 && !W("attn_compressor_gate.weight"))) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
                return false;
            }
            for (int i = 0; i < n_segs; ++i) {
                const CompressArgs ca = seg[i]->compress_args(il);
                const float* xs = x + (size_t) row0[i] * kAttnEmbd;
                if (nr[i] > 1) compress_window(ca, xs, dpos(i), nr[i], seg[i]->cws_l_[il], br_[1]);
                else compress(ca, xs, dpos(i), 1, cws_, br_[1]);
            }
        }
        if (indexing) {
            const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
            if (!iqb || !ipj) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                return false;
            }
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool capturing =
                cudaStreamIsCapturing(ms, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone;
            const int max_n_comp = ctx_ / ratio + 1;
            iba.mode = index_mode(il);
            iba.ratio = ratio;
            iba.format = fmt_;
            iba.n_embd = kAttnEmbd;
            iba.w_q = (const uint16_t*) iqb->ptr;
            iba.w_proj = (const uint16_t*) ipj->ptr;
            iba.rope_freq = freq_[1];
            iba.n_segs = n_segs;
            iba.n_rows = R;
            iba.cand_ids = cand_;
            iba.cand_n = cand_n_;
            iba.out_ids = ids_;
            iba.out_n = idn_;
            for (int i = 0; i < n_segs; ++i) {
                iba.comp_ik[i] = seg[i]->comp_ik_[ks];
                iba.seg_row0[i] = row0[i];
                iba.seg_nr[i] = nr[i];
                if (!capturing && seg[i]->staged_pos_ >= 0) {
                    const int64_t max_p = seg[i]->staged_pos_ + nr[i] - 1;
                    iba.seg_n_comp[i] = std::max(1, std::min(max_n_comp, (int) (max_p / ratio) + 1));
                } else {
                    iba.seg_n_comp[i] = max_n_comp;
                }
            }
            indexer_weights_batch(iba, x, idx_iw_, br_[1]);
        }
    }

    // query path; its latent is also the indexer's input
    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
    if (fuse_qkv) {
        ds41_dense_proj_pair(qa->type, qa->ptr, qr_, kAttnQRank, wkv->type, wkv->ptr, kvraw_, kLatent, xq_, kAttnEmbd,
                             R, stream);
        if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
        {
            const kernels::PdlScope pdl_off(false);
            run_kv_win();
        }
        q_norm_q8_1(qr_, (const float*) qan->ptr, g_.rms_eps, R, xq2_, stream);
    } else {
        q_latent(xq_, qw, R, qr_, xq2_, stream);
    }
    if (indexing) {
        // the selection waits for the latent, the batched head weights and the layer's index keys
        if (!after(ms, br_[1], br_ev_[2])) return failed("attention branch");
        const kernels::PdlScope pdl_off(false);
        indexer_rank_batch(iba, qr_, qpos, idx_iq_, idx_iw_, iws_, iws_bytes_, br_[1]);
        for (int i = 0; i < n_segs; ++i) {
            if (seg[i]->dfly_sel_) {
                for (size_t s = 0; s < seg[i]->dfly_idx_layers_.size(); ++s) {
                    if (seg[i]->dfly_idx_layers_[s] == il) {
                        cudaMemcpyAsync(seg[i]->dfly_sel_ + s * (size_t) kMaxT * kTopK,
                                        ids_ + (size_t) row0[i] * kTopK,
                                        (size_t) nr[i] * kTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, br_[1]);
                    }
                }
            }
        }
    }
    q_heads_proj(qw, R, xq2_, q_, stream);
    if (!after(br_[0], ms, br_ev_[4]) || ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])))
        return failed("attention branch");
    kernels::pdl_state().plain = 1;
    const int sel = ratio ? kTopK : 0;
    if (n_segs == 1) {
        const int32_t* dp = dpos(0);
        MqaArgs a;
        a.n_tokens = nr[0];
        a.q = q_;
        a.win = seg[0]->ring_[il];
        a.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = dp + kMaxT;
        a.win_n = dp + 2 * kMaxT;
        if (ratio) {
            a.comp = seg[0]->comp_kv_[kv_source(il)];
            a.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            a.sel = ids_;
            a.n_sel = sel;
            a.comp_limit = dp + 3 * kMaxT;
        }
        a.sinks = (const float*) sk->ptr;
        a.pos = dp;
        a.rope = rope_[kind];
        a.out = nullptr;
        a.out_q8 = xq_;
        a.apply_q_rope = true;
        sparse_mqa(a, mws_, stream);
    } else {
        MqaBatchArgs ba;
        ba.n_rows = R;
        ba.n_segs = n_segs;
        ba.pos_stride = kMaxT;
        ba.win_cap = kWindowSlots;
        ba.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        ba.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
        ba.n_sel = sel;
        ba.q = q_;
        ba.sel = ratio ? ids_ : nullptr;
        ba.sinks = (const float*) sk->ptr;
        ba.qpos = qpos;
        ba.rope = rope_[kind];
        ba.out = nullptr;
        ba.out_q8 = xq_;
        ba.apply_q_rope = true;
        const int kv_src = ratio ? kv_source(il) : -1;
        for (int i = 0; i < n_segs; ++i) {
            ba.seg[i].win = seg[i]->ring_[il];
            ba.seg[i].comp = ratio ? seg[i]->comp_kv_[kv_src] : nullptr;
            ba.seg[i].dpos = dpos(i);
            for (int t = 0; t < nr[i]; ++t) {
                ba.row_seg[row0[i] + t] = (uint8_t) i;
                ba.row_local[row0[i] + t] = (uint8_t) t;
            }
        }
        sparse_mqa_batch(ba, mws_cap_, mws_, stream);
    }

    AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
    attn_out_q8(ow, R, xq_, oa_, out, stream);
    m_.apply_proj_edit(il, ProjEditSite::AttnWoB, out, R, stream);
    return true;
}

/// The expert staging and the card's tier, built on first use.
bool KernelOps::ensure_tier(std::string& err) {
    if (tier_) return true;
    core::OnDevice here(dev_);
    const int rows = m_.batch_rows();
    const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    if (!sc_->experts) {   // the card's expert staging, once for every session
        CardScratch& c = *sc_;
        const Staging st = staging();
        c.has_exl3 = st.exl3;
        c.has_gguf = st.gguf;
        c.has_v8 = st.v8;
        c.share_g.assign((size_t) g_.n_layers * (kMaxK + 1), nullptr);
        // Build device-side STQ PAIR1 eligibility table first so dev_blob packs into the single expert staging slab.
        c.layer_dev_stq.assign((size_t) c.nl_card, 0);
        bool any_dev_stq = false;
        bool all_dev_stq = c.nl_card > 0;
        if (g_.n_expert > 0 && g_.n_expert <= kDevMoeMaxExperts) {
            for (int li = 0; li < c.nl_card; ++li) {
                const ExpertLayer& el = m_.pack().experts[(size_t) (c.il_lo + li)];
                bool ok_layer = true;
                if (el.has_per_expert()) {
                    for (int e = 0; e < g_.n_expert; ++e) {
                        const int gt = el.gu_type_of(e), dt = el.d_type_of(e);
                        if (!kernels::cpu::stq_pair_supported(gt) || !kernels::cpu::stq_pair_supported(dt) ||
                            !kernels::exl3_expert_supported(gt, dt, g_.n_embd, g_.n_ff_exp)) {
                            ok_layer = false;
                            break;
                        }
                    }
                } else {
                    ok_layer = kernels::cpu::stq_pair_supported(el.gu_type) &&
                               kernels::cpu::stq_pair_supported(el.d_type) &&
                               kernels::exl3_expert_supported(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
                }
                c.layer_dev_stq[(size_t) li] = ok_layer ? 1 : 0;
                any_dev_stq = any_dev_stq || ok_layer;
                all_dev_stq = all_dev_stq && ok_layer;
            }
        } else {
            all_dev_stq = false;
        }
        c.all_layers_dev_stq = all_dev_stq;
        // Pack all expert staging buffers (plus optional device-MoE descriptors/plan) into one 256B-aligned slab.
        const auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
        size_t soff = 0;
        const auto sres = [&](size_t b) { const size_t o = soff; soff += al256(b); return o; };
        const size_t o_xq = c.has_gguf ? sres(st.xq) : 0;
        const size_t o_xf32 = c.has_exl3 ? sres(st.xf32) : 0;
        const size_t o_scr = sres(st.scr), o_rows = sres(st.rows);
        const size_t o_plan = sres(st.plan), o_plan2 = sres(st.plan);
        const size_t desc_bytes =
            any_dev_stq ? (size_t) c.nl_card * (size_t) g_.n_expert * sizeof(kernels::Exl3ExpertDesc) : 0;
        const size_t o_desc = any_dev_stq ? sres(desc_bytes) : 0;
        const size_t o_dplan = any_dev_stq ? sres(sizeof(Ds41DevMoePlan)) : 0;
        const size_t o_dgen = any_dev_stq ? sres(256u) : 0;
        void* ex_slab = nullptr;
        if (!c.alloc(&ex_slab, soff + 256u)) return oom(err);
        auto ex_at = [&](size_t o) -> uint8_t* { return static_cast<uint8_t*>(ex_slab) + o; };
        if (c.has_gguf) c.ex_xq = ex_at(o_xq);
        if (c.has_exl3) c.ex_xf32 = ex_at(o_xf32);
        c.ex_scr = ex_at(o_scr);
        c.ex_rows = (float*) ex_at(o_rows);
        c.ex_plan = ex_at(o_plan);
        c.ex_plan2 = ex_at(o_plan2);
        // the hits plan of a token and the CPU's rows are mapped host memory read by kernels (a captured launch reads
        // the plan at replay): no copy-engine job queues behind the promotion copies, and the host sync at the top of
        // each layer orders their reuse; the other plans travel in a kernel's parameters
        if (!c.host((void**) &c.h_plan, sizeof(ExpertPlan), kMapped) || !c.host((void**) &c.h_ids, kLookupK * 4, kMapped) ||
            !c.host((void**) &c.h_w, kLookupK * 4, kMapped) || !c.host((void**) &c.h_join, 64, kMapped) ||
            cudaHostGetDevicePointer((void**) &c.d_join, c.h_join, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&c.d_plan_host, c.h_plan, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &c.d_w_host, c.h_w, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &c.d_ids_host, c.h_ids, 0) != cudaSuccess) {
            err = "deepseek41: cannot allocate the pinned expert staging";
            return false;
        }
        for (int k = 0; k < kLookupK; ++k) c.h_ids[k] = kIdPending;
        *c.h_join = 0;
        if (any_dev_stq) {
            const size_t status_bytes = (size_t) c.nl_card * (size_t) kDevStatusStride * sizeof(uint64_t);
            if (c.host((void**) &c.h_dev_status, status_bytes, kMapped) &&
                cudaHostGetDevicePointer((void**) &c.d_dev_status, c.h_dev_status, 0) == cudaSuccess) {
                std::memset(c.h_dev_status, 0, status_bytes);
                c.dev_v8_descs = (kernels::Exl3ExpertDesc*) ex_at(o_desc);
                c.d_dev_plan = (Ds41DevMoePlan*) ex_at(o_dplan);
                c.d_dev_gen = (uint32_t*) ex_at(o_dgen);
                std::vector<kernels::Exl3ExpertDesc> hd((size_t) c.nl_card * (size_t) g_.n_expert);
                for (int li = 0; li < c.nl_card; ++li) {
                    if (!c.layer_dev_stq[(size_t) li]) continue;
                    const ExpertLayer& el = m_.pack().experts[(size_t) (c.il_lo + li)];
                    for (int e = 0; e < g_.n_expert; ++e) {
                        const int gt = el.has_per_expert() ? el.gu_type_of(e) : el.gu_type;
                        const int dt = el.has_per_expert() ? el.d_type_of(e) : el.d_type;
                        hd[(size_t) li * (size_t) g_.n_expert + (size_t) e] =
                            kernels::exl3_expert_desc_pair1(gt, dt, g_.n_embd, g_.n_ff_exp);
                    }
                }
                if (core::device_copy(c.dev_v8_descs, hd.data(), desc_bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    c.dev_moe_ready = true;
                } else {
                    (void) cudaGetLastError();
                    basalt::log::warn("basalt deepseek41",
                                      "device MoE descriptor upload failed: falling back to host-planned MoE");
                }
            } else {
                (void) cudaGetLastError();
                basalt::log::warn("basalt deepseek41",
                                  "device MoE staging allocation failed: falling back to host-planned MoE");
            }
        }
        c.experts = true;
    }
    ex_xq_ = sc_->ex_xq;
    ex_xf32_ = sc_->ex_xf32;
    ex_scr_ = sc_->ex_scr;
    ex_rows_ = sc_->ex_rows;
    ex_plan_ = sc_->ex_plan;
    ex_plan2_ = sc_->ex_plan2;
    h_plan_ = sc_->h_plan;
    d_plan_host_ = sc_->d_plan_host;
    h_ids_ = sc_->h_ids;
    d_ids_host_ = sc_->d_ids_host;
    h_w_ = sc_->h_w;
    d_w_host_ = sc_->d_w_host;
    h_join_ = sc_->h_join;
    d_join_ = sc_->d_join;
    DsModel::SharedTier& shared = m_.shared_tier(card_);
    if (shared.tier) {   // another session opened this card's tier: the sessions run one at a time over the same rows
        tier_ = shared.tier;
        h_x_ = shared.h_x;
        h_rows_ = shared.h_rows;
        if (cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
            err = "deepseek41: cannot map the expert rows";
            return false;
        }
        return true;
    }
    struct HostStageGuard {
        float*& hx;
        float*& hr;
        float*& dr;
        float*& dx;
        bool active = true;
        ~HostStageGuard() {
            if (!active) return;
            if (hx) cudaFreeHost(hx);
            if (hr) cudaFreeHost(hr);
            hx = hr = dr = dx = nullptr;
        }
    } stage_guard{h_x_, h_rows_, d_rows_, d_x_host_};
    if (cudaHostAlloc((void**) &h_x_, (size_t) rows * g_.n_embd * 4, kMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_rows_, (size_t) routed * g_.n_embd * 4, kMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
        err = "deepseek41: cannot allocate the pinned expert staging";
        return false;
    }
    core::PeerExperts::set_capacity((int64_t) routed);   // a batch window's entries on a second card
    auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card_));
    const core::ExpertTier::Reserve r = tier_reserve();
    // the tier is opened once, in the start's plan, which reads its experts in the start's pass
    core::LoadPlan* reads = m_.planning();
    if (reads == nullptr) {
        err = "deepseek41: the expert tier opens only while the model starts";
        return false;
    }
    if (!t->open(r, h_rows_, *reads, err)) return false;
    if (t->pool() && t->pool()->groups() == 0) {
        const std::vector<int> phys = kernels::cpu::physical_cores(/*skip_first=*/true, t->pool()->affinity());
        const std::vector<int> allowed = t->pool()->workers() <= (int) phys.size() ? phys : std::vector<int>{};
        const int max_g = std::min(kernels::cpu::ExpertPool::kMaxGroups, t->pool()->workers());
        const auto l3 = kernels::cpu::normalize_l3_groups(platform::cpu_l3_groups(), allowed, max_g);
        if (t->pool()->split_by_groups(l3)) {
            basalt::log::info("basalt deepseek41", "CPU expert pool: pinned %d workers round-robin across %d L3 groups",
                              t->pool()->workers(), t->pool()->groups());
        }
    }
    int p2p_peers = 0;
    for (const auto& p : t->peers()) {
        if (p && p->set_p2p_out(dev_, ex_rows_)) ++p2p_peers;
    }
    if (p2p_peers > 0)
        basalt::log::info("basalt deepseek41", "peer P2P direct scatter: enabled on %d of %zu peer(s) -> GPU %d",
                          p2p_peers, t->peers().size(), dev_);
    if (sc_->dev_moe_ready && !t->ensure_dev_ptab()) {
        // Latch off for the card's lifetime so later sessions cannot flip dev_moe_eligible() underneath cached graphs.
        sc_->dev_moe_ready = false;
        basalt::log::warn("basalt deepseek41", "device residency table allocation failed: falling back to host-planned MoE");
    }
    tier_ = t;
    // Initialize the whole-stage doorbell eagerly during single-threaded model load: calling cudaHostAlloc /
    // cudaMalloc / kernel preloads lazily on one SplitPipe stage while another stage spins in ds41_dev_moe_miss_wait
    // deadlocks inside the CUDA runtime memory-management lock.
    (void) core::warm_pcie_d2h_fence(dev_);
    if (sc_->dev_moe_ready) ensure_stage_doorbell();
    shared = {std::move(t), h_x_, h_rows_};
    stage_guard.active = false;
    return true;
}

// Hardware copy-engine D2H DMA to pinned host activations (graph-capturable and uses D2H independently of H2D expert
// copies); for small GGUF/MXFP4 decode windows (T <= 8), fuses host staging and Q8_1 quantization into one pass.
void KernelOps::stage_rows(int T, const float* x, void* stream) {
    if (d_x_host_ && ex_xq_ && !ex_xf32_ && T <= 8) {
        stage_rows_q8_1(x, d_x_host_, ex_xq_, T, g_.n_embd, stream);
        return;
    }
    const size_t bytes = (size_t) T * (size_t) g_.n_embd * sizeof(float);
    if (const cudaError_t e = cudaMemcpyAsync(h_x_, x, bytes,
                                              cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        e != cudaSuccess) {
        basalt::log::error("basalt deepseek41", "stage_rows: cudaMemcpyAsync D2H failed: %s", cudaGetErrorString(e));
    } else if (const cudaError_t fe = core::flush_d2h_tail(h_x_, bytes, (cudaStream_t) stream); fe != cudaSuccess) {
        basalt::log::error("basalt deepseek41", "stage_rows: flush_d2h_tail failed: %s", cudaGetErrorString(fe));
    }
    if (ex_xq_) kernels::quantize_q8_1_rows(x, T, g_.n_embd, ex_xq_, stream);
    if (ex_xf32_) kernels::exl3_copy_rows(x, (float*) ex_xf32_, (int64_t) T * g_.n_embd, stream);
}

// Compute-kernel copy to mapped pinned host activations for whole-stage CUDA graphs: avoids Copy-Engine D2H memcpy
// nodes alongside multi-stream forks, which deadlock the external miss side stream while miss_wait spins on CUDA 12.x.
void KernelOps::stage_rows_mapped(int T, const float* x, void* stream) {
    if (d_x_host_ && ex_xq_ && !ex_xf32_) {
        stage_rows_q8_1(x, d_x_host_, ex_xq_, T, g_.n_embd, stream);
        return;
    }
    if (d_x_host_) copy_rows(x, d_x_host_, T * g_.n_embd, stream);
    if (ex_xq_) kernels::quantize_q8_1_rows(x, T, g_.n_embd, ex_xq_, stream);
    if (ex_xf32_) kernels::exl3_copy_rows(x, (float*) ex_xf32_, (int64_t) T * g_.n_embd, stream);
}

bool KernelOps::routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                    std::string& err) {
    if (!ensure_tier(err)) return false;
    stage_rows(1, x, stream);
    stage_ids(1, ids, stream, w);
    return routed_experts_staged(il, x, ids, w, out, stream, err);
}

bool KernelOps::routed_experts_staged(int il, const float*, const int32_t*, const float* w, float* out, void* stream,
                           std::string& err) {
    return routed_run(il, w, out, nullptr, stream, err);
}

bool KernelOps::routed_and_shared_staged(int il, const float*, const int32_t*, const float* w, float* out, float* shared_out,
                              void* stream, std::string& err) {
    return routed_run(il, w, out, shared_out, stream, err);
}

}  // namespace basalt::models::deepseek41
