// src/models/deepseek41/dspark_run.cpp - the drafter's body, head and batched stage passes.
#include "models/deepseek41/dspark_internal.hpp"
#include "basalt/kernels/pdl.hpp"

namespace basalt::models::deepseek41 {

// The block's stages: its inputs (the metadata and the anchor's row, read from the mapped staging by a kernel: copy
// nodes start a graph late; the mask rows), then every stage over all rows.
void DsparkDrafter::Impl::run_body() {
    const kernels::PdlScope pdl_body(true, true);
    dspark_block_inputs(h_meta_dev, kMetaUpload, h_emb_dev, x_mask, kN, kT, dmeta, x, cur, st);
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    RouterArgs ra;
    ra.n_expert = kExperts;
    ra.n_embd = kN;
    ra.k = kUsed;
    ra.weight_scale = 1.5f;
    for (int l = 0; l < kStages; ++l) {
        const Stage& s = stage[l];
        if (l == 0) {
            after(st, br_st, ev_br[0]);
            rms_norm_rows(cur, s.attn_norm, kT, kN, kEps, normed, st);   // cur holds stream 0 of each input row
        } else {
            hc_post_pre_rms_norm(ffn_sum, x2, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, kT, kN, kEps, x, cur, normed,
                                 st);
            after(st, br_st, ev_br[0]);
        }
        {
            const kernels::PdlScope pdl_off(false);
            hc_mixes_hc8(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, kT, hca, hc_ws, coef_a, br_st);
        }
        kernels::native_quantize_q8_1(normed, xq, kN, kT, st);
        after(st, br_st, ev_br[0]);
        {
            const kernels::PdlScope pdl_br(true, true);
            ds41_dense_proj(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, kT, br_st);
            dspark_kv_rope(kvraw, s.kv_norm, dpos, kT, kEps, freq, nullptr, blockkv, 0, br_st);
        }
        QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
        q_path(xq, qw, kT, dpos, rope, xq2, qr, q, st);
        after(br_st, st, ev_br[1]);
        kernels::pdl_state().plain = 1;
        MqaArgs a;
        a.n_tokens = kT;
        a.q = q;
        a.win = s.ring;
        a.win_type = LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = dstart;
        a.win_n = dn;
        a.comp = blockkv;
        a.comp_type = LatentType::F16;
        a.sel = dsel;
        a.n_sel = kT;
        a.comp_limit = dlim;
        a.sinks = s.sinks;
        a.pos = dpos;
        a.rope = rope;
        a.out = nullptr;
        a.out_q8 = xq;
        sparse_mqa(a, mws, st);
        AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type};
        attn_out_q8(ow, kT, xq, oa, attn_o, st);
        hc_post_pre_rms_norm(attn_o, x, coef_a, kHcCoef, s.ffn_norm, kT, kN, kEps, x2, cur, normed, st);
        after(st, br_st, ev_br[0]);
        {
            const kernels::PdlScope pdl_off(false);
            hc_mixes_hc8(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, kT, hca, hc_ws, coef_f[l & 1], br_st);
        }
        ra.n_expert = s.n_exp;
        router(normed, s.router, s.router_bias, kT, ra, rlogits, ids, rw, st);
        kernels::native_quantize_q8_1(normed, sh_q1, kN, kT, st);   // the routed and the shared experts' input
        after(st, br_st, ev_br[0]);
        // the last stage's routed experts run for the rows the head reads only: its other rows feed nothing
        const int32_t* live = l == kStages - 1 ? dlive : nullptr;
        if (use_expert_lru) {
            dspark_record_routed_ids(ids, kT, kUsed, live, 0,
                                     h_routed_ids_dev + (size_t) l * (size_t) (batch_cap * kT * kUsed), st);
        }
        dspark_moe_group(ids, kT, kUsed, s.n_exp, live, 0, moe_group_ws, st);
        dspark_moe_gate_up(s.gate_exps.p, s.up_exps.p, kN, kFF, sh_q1, ids, kT, kUsed, 10.f, live, moe_hq, st, 0,
                           moe_group_ws, s.n_exp, s.d_gate_ptrs, s.d_up_ptrs);
        dspark_moe_down(s.down_exps.p, kFF, kN, moe_hq, ids, kT, kUsed, live, moe_d, st, 0, moe_group_ws, s.n_exp,
                        s.d_down_ptrs);
        {
            const kernels::PdlScope pdl_sh(true, true);
            ds41_dense_proj_pair(s.sh_gate.type, s.sh_gate.p, sh_g, kFF, s.sh_up.type, s.sh_up.p, sh_u, kFF, sh_q1, kN,
                                 kT, br_st);
            kernels::native_swiglu_clamped_quantize_q8_1(sh_g, sh_u, 10.f, sh_q2, kFF, kT, br_st);
            ds41_dense_proj(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, kT, br_st);
        }
        after(br_st, st, ev_br[1]);
        kernels::pdl_state().plain = 1;
        dspark_moe_combine(moe_d, rw, sh_out, kT, kUsed, kN, ffn_sum, st);
    }
    // final expansion + collapse with the last FFN's pre-mix (no head mix) + norm
    hc_post_pre_rms_norm(ffn_sum, x2, coef_f[(kStages - 1) & 1], kHcCoef, out_norm, kT, kN, kEps, nullptr, nullptr,
                         normed, st);
}

int DsparkDrafter::Impl::resolve_head_vocab(int requested_v, int ncols) const {
    const int V = main.geo().n_vocab;
    if (requested_v <= 0 || requested_v >= V) return V;
    constexpr int kVheadChunk = 64;
    static_assert(kVheadChunk <= kernels::kQ80pVheadMaxCols && kVheadChunk <= kernels::kQ6kVheadMaxCols &&
                  kVheadChunk <= kernels::kQ80VheadMaxCols);
    const int check_cols = std::min(ncols, kVheadChunk);
    const bool use_q80p_vhead = head_is_q80p && vhead_ws && kernels::q80p_vhead_cert_supported(kN, V, check_cols);
    const void* vp = head_on_main ? main.vhead_proxy() : owned_vproxy;
    const bool use_ext_vhead =
        !use_q80p_vhead && vp && vhead_ws &&
        ((head.type == 14 && kernels::q6k_vhead_supported(kN, V, check_cols)) ||
         (head.type == 8 && kernels::q80_vhead_supported(kN, V, check_cols)));
    if (!dspark_head_supports_vocab_prefix(use_q80p_vhead, use_ext_vhead)) return V;
    if (use_q80p_vhead && !kernels::q80p_vhead_cert_supported(kN, requested_v, check_cols)) return V;
    return requested_v;
}

// The main model's output matrix and the Markov chain over the first `n` rows (row i is biased by the token before
// it), their tokens and confidences (and proposal distributions when drawing stochastically) to the host.
void DsparkDrafter::Impl::run_head(int n, bool draw_stochastic, int head_v) {
    const size_t full_v = (size_t) main.geo().n_vocab;
    const size_t V = (size_t) std::clamp(head_v, 1, (int) full_v);
    const bool use_q80p_vhead = head_is_q80p && vhead_ws && kernels::q80p_vhead_cert_supported(kN, (int) V, n);
    const void* vp = head_on_main ? main.vhead_proxy() : owned_vproxy;
    const bool use_q6k_vhead = V == full_v && !use_q80p_vhead && vp && vhead_ws && head.type == 14 &&
                               kernels::q6k_vhead_supported(kN, (int) V, n);
    const bool use_q80_vhead = V == full_v && !use_q80p_vhead && !use_q6k_vhead && vp && vhead_ws && head.type == 8 &&
                               kernels::q80_vhead_supported(kN, (int) V, n);
    const bool use_cands =
        (use_q80p_vhead || use_q6k_vhead || use_q80_vhead) && cand_ids && cand_logits && cand_count && cand_col;
    const kernels::VheadCandOut vc{cand_ids, cand_logits, cand_count, kDsparkCandCap};
    {
        const kernels::PdlScope pdl_h(true, true);
        kernels::native_quantize_q8_1(normed, xq, kN, n, st);
        if (use_q80p_vhead) {
            kernels::q80p_vhead_cert(head.p, xq, logits, kN, (int) V, n, vhead_ws, st, nullptr,
                                     use_cands ? &vc : nullptr);
        } else if (use_q6k_vhead) {
            kernels::q6k_vhead(vp, head.p, xq, logits, kN, (int) V, n, vhead_ws, st, nullptr,
                               use_cands ? &vc : nullptr);
        } else if (use_q80_vhead) {
            kernels::q80_vhead(vp, head.p, xq, logits, kN, (int) V, n, vhead_ws, st, nullptr,
                               use_cands ? &vc : nullptr);
        } else if (head_is_q80p) {
            kernels::q80p_mmvq(head.p, xq, logits, kN, (int) V, n, st);
        } else {
            kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, n, st);
        }
    }
    const int32_t* tok0 = dtok;   // [0] = anchor, [i + 1] = the token of row i
    for (int i = 0; i < n; ++i) {
        float* wi = w1p + (size_t) i * kMarkovR;
        dspark_markov_gather(w1, tok0 + i, wi, st);
        after(st, br_st, ev_br[0]);
        dspark_conf(conf_w, hcout + (size_t) i * kN, wi, kN, dconf + i, br_st);
        if (use_cands) {
            dspark_markov_bias_cands_batch(w2, wi, cand_ids, cand_logits, cand_count, kDsparkCandCap, 1, n, i,
                                           cand_col, st);
            if (draw_stochastic) {
                dspark_sample_cands_batch(cand_ids, cand_col, cand_count, kDsparkCandCap, (int) V, d_draw_meta, i, 1,
                                          n, dtok, kT + 1, n, d_q_ids, d_q_p, st);
            } else {
                dspark_argmax_cands_batch(cand_ids, cand_col, cand_count, kDsparkCandCap, 1, n, i, dtok, kT + 1,
                                          i + 1, st);
            }
            dspark_markov_bias_fallback_batch(w2, wi, logits, (int) V, 1, n, i, cand_count, kDsparkCandCap, col, st);
            if (draw_stochastic) {
                dspark_sample_fallback_batch(col, (int) V, d_draw_meta, i, 1, n, cand_count, kDsparkCandCap, dtok,
                                             kT + 1, n, d_q_ids, d_q_p, sample_ws, st);
            } else {
                dspark_argmax_fallback_batch(col, (int) V, 1, n, i, cand_count, kDsparkCandCap, dtok, kT + 1, i + 1,
                                             am_ws_batch, st);
            }
        } else {
            dspark_markov_bias(w2, wi, logits + (size_t) i * V, (int) V, col, st);
            if (draw_stochastic) {
                dspark_sample_row(col, (int) V, d_draw_meta, i, dtok + i + 1, d_q_ids + (size_t) i * kDsparkQMax,
                                  d_q_p + (size_t) i * kDsparkQMax, sample_ws, st);
            } else {
                argmax_index(col, (int) V, dtok + i + 1, am_ws, st);
            }
        }
    }
    if (n > 0) after(br_st, st, ev_br[1]);
    cudaMemcpyAsync(h_out, dtok + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_conf, dconf, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    if (draw_stochastic) {
        cudaMemcpyAsync(h_q_ids, d_q_ids, (size_t) n * kDsparkQMax * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_q_p, d_q_p, (size_t) n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
}

// Batched stage pre-attention over `S * kT` rows (graph-capturable: independent of per-slot ring pointers).
void DsparkDrafter::Impl::run_stage_pre_attn_batch(int S, int l) {
    const int rows = S * kT;
    const Stage& s = stage[l];
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    if (l == 0) {
        after(st, br_st, ev_br[0]);
        rms_norm_rows(cur, s.attn_norm, rows, kN, kEps, normed, st);
    } else {
        hc_post_pre_rms_norm(ffn_sum, x2, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, rows, kN, kEps, x, cur, normed,
                             st);
        after(st, br_st, ev_br[0]);
    }
    {
        const kernels::PdlScope pdl_off(false);
        hc_mixes_hc8(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, rows, hca, hc_ws, coef_a, br_st);
    }
    kernels::native_quantize_q8_1(normed, xq, kN, rows, st);
    after(st, br_st, ev_br[0]);
    {
        const kernels::PdlScope pdl_br(true, true);
        ds41_dense_proj(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, rows, br_st);
        dspark_kv_rope(kvraw, s.kv_norm, dpos_b, rows, kEps, freq, nullptr, blockkv, 0, br_st);
    }
    QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
    q_path(xq, qw, rows, dpos_b, rope, xq2, qr, q, st);
    after(br_st, st, ev_br[1]);
    kernels::pdl_state().plain = 1;
}

// Batched stage post-attention + FFN over `S * kT` rows (graph-capturable).
void DsparkDrafter::Impl::run_stage_post_ffn_batch(int S, int l) {
    const int rows = S * kT;
    const Stage& s = stage[l];
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    RouterArgs ra;
    ra.n_expert = s.n_exp;
    ra.n_embd = kN;
    ra.k = kUsed;
    ra.weight_scale = 1.5f;
    AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type};
    attn_out_q8(ow, rows, xq, oa, attn_o, st);
    hc_post_pre_rms_norm(attn_o, x, coef_a, kHcCoef, s.ffn_norm, rows, kN, kEps, x2, cur, normed, st);
    after(st, br_st, ev_br[0]);
    {
        const kernels::PdlScope pdl_off(false);
        hc_mixes_hc8(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, rows, hca, hc_ws, coef_f[l & 1], br_st);
    }
    router(normed, s.router, s.router_bias, rows, ra, rlogits, ids, rw, st);
    kernels::native_quantize_q8_1(normed, sh_q1, kN, rows, st);
    after(st, br_st, ev_br[0]);
    const int32_t* live_ptr = l == kStages - 1 ? dlive_b : nullptr;
    const int live_stride = l == kStages - 1 ? kT : 0;
    if (use_expert_lru) {
        dspark_record_routed_ids(ids, rows, kUsed, live_ptr, live_stride,
                                 h_routed_ids_dev + (size_t) l * (size_t) (batch_cap * kT * kUsed), st);
    }
    dspark_moe_group(ids, rows, kUsed, s.n_exp, live_ptr, live_stride, moe_group_ws, st);
    dspark_moe_gate_up(s.gate_exps.p, s.up_exps.p, kN, kFF, sh_q1, ids, rows, kUsed, 10.f, live_ptr, moe_hq, st,
                       live_stride, moe_group_ws, s.n_exp, s.d_gate_ptrs, s.d_up_ptrs);
    dspark_moe_down(s.down_exps.p, kFF, kN, moe_hq, ids, rows, kUsed, live_ptr, moe_d, st, live_stride,
                    moe_group_ws, s.n_exp, s.d_down_ptrs);
    {
        const kernels::PdlScope pdl_sh(true, true);
        ds41_dense_proj_pair(s.sh_gate.type, s.sh_gate.p, sh_g, kFF, s.sh_up.type, s.sh_up.p, sh_u, kFF, sh_q1, kN,
                             rows, br_st);
        kernels::native_swiglu_clamped_quantize_q8_1(sh_g, sh_u, 10.f, sh_q2, kFF, rows, br_st);
        ds41_dense_proj(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, rows, br_st);
    }
    after(br_st, st, ev_br[1]);
    kernels::pdl_state().plain = 1;
    dspark_moe_combine(moe_d, rw, sh_out, rows, kUsed, kN, ffn_sum, st);
}

// Graph-capturable device-indirect ragged sparse MQA for stage `l` over `S` active windows.
void DsparkDrafter::Impl::run_mqa_batch_dev(int S, int l) {
    MqaBatchDevArgs a;
    a.n_rows = S * kT;
    a.pos_stride = kT;
    a.dpos_layer_offset = 0;
    a.win_cap = kWindowSlots;
    a.win_type = LatentType::F16;
    a.comp_type = LatentType::F16;
    a.n_sel = kT;
    a.q = q;
    a.sel = dsel_b;
    a.sinks = stage[l].sinks;
    a.qpos = dpos_b;
    a.rope = rope;
    a.out = nullptr;
    a.out_q8 = xq;
    a.seg_win = d_mqa_win + (size_t) l * (size_t) batch_cap;
    a.seg_comp = d_mqa_comp;
    a.seg_dpos = d_mqa_dpos;
    a.row_seg = d_mqa_row_seg;
    a.row_local = d_mqa_row_local;
    sparse_mqa_batch_dev(a, mws_rows, mws, st);
}

// Single graph-captured body covering all `kStages` stages (including device-indirect sparse MQA) and final norm.
void DsparkDrafter::Impl::run_body_batch(int S) {
    const kernels::PdlScope pdl_body(true, true);
    const int rows = S * kT;
    dspark_block_inputs_batch(h_meta_b_dev, kMetaUpload, S, h_emb_b_dev, x_mask, kN, kT, dmeta_b, dpos_b,
                              dsel_b, dlive_b, dtok_b, x, cur, st);
    for (int l = 0; l < kStages; ++l) {
        run_stage_pre_attn_batch(S, l);
        run_mqa_batch_dev(S, l);
        run_stage_post_ffn_batch(S, l);
    }
    hc_post_pre_rms_norm(ffn_sum, x2, coef_f[(kStages - 1) & 1], kHcCoef, out_norm, rows, kN, kEps, nullptr, nullptr,
                         normed, st);
}

// Batched LM head + Markov chain + confidence + argmax/sample over `S` slots and `n` draft steps.
void DsparkDrafter::Impl::run_head_batch(int S, int n, bool draw_stochastic, int head_v) {
    const size_t full_v = (size_t) main.geo().n_vocab;
    const size_t V = (size_t) std::clamp(head_v, 1, (int) full_v);
    const int total_n = S * n;
    constexpr int kVheadChunk = 64;
    static_assert(kVheadChunk <= kernels::kQ80pVheadMaxCols && kVheadChunk <= kernels::kQ6kVheadMaxCols &&
                  kVheadChunk <= kernels::kQ80VheadMaxCols);
    const int check_cols = std::min(total_n, kVheadChunk);
    const bool use_q80p_vhead = head_is_q80p && vhead_ws && kernels::q80p_vhead_cert_supported(kN, (int) V, check_cols);
    const void* vp = head_on_main ? main.vhead_proxy() : owned_vproxy;
    const bool use_q6k_vhead = V == full_v && !use_q80p_vhead && vp && vhead_ws && head.type == 14 &&
                               kernels::q6k_vhead_supported(kN, (int) V, check_cols);
    const bool use_q80_vhead = V == full_v && !use_q80p_vhead && !use_q6k_vhead && vp && vhead_ws && head.type == 8 &&
                               kernels::q80_vhead_supported(kN, (int) V, check_cols);
    const bool use_cands =
        (use_q80p_vhead || use_q6k_vhead || use_q80_vhead) && cand_ids && cand_logits && cand_count && cand_col;
    {
        const kernels::PdlScope pdl_h(true, true);
        const float* head_in = normed;
        if (n < kT) {
            dspark_compact_rows(normed, S, kT, n, kN, cur, st);
            head_in = cur;
        }
        kernels::native_quantize_q8_1(head_in, xq, kN, total_n, st);
        if (use_q80p_vhead || use_q6k_vhead || use_q80_vhead) {
            const size_t xq_col_bytes = kernels::native_q8_1_bytes(kN, 1);
            for (int c0 = 0; c0 < total_n; c0 += kVheadChunk) {
                const int cn = std::min(kVheadChunk, total_n - c0);
                const void* xq_c = static_cast<const uint8_t*>(xq) + (size_t) c0 * xq_col_bytes;
                float* log_c = logits + (size_t) c0 * V;
                const kernels::VheadCandOut vc_c{cand_ids + (size_t) c0 * kDsparkCandCap,
                                                 cand_logits + (size_t) c0 * kDsparkCandCap,
                                                 cand_count + c0, kDsparkCandCap};
                if (use_q80p_vhead) {
                    kernels::q80p_vhead_cert(head.p, xq_c, log_c, kN, (int) V, cn, vhead_ws, st, nullptr,
                                             use_cands ? &vc_c : nullptr);
                } else if (use_q6k_vhead) {
                    kernels::q6k_vhead(vp, head.p, xq_c, log_c, kN, (int) V, cn, vhead_ws, st, nullptr,
                                       use_cands ? &vc_c : nullptr);
                } else {
                    kernels::q80_vhead(vp, head.p, xq_c, log_c, kN, (int) V, cn, vhead_ws, st, nullptr,
                                       use_cands ? &vc_c : nullptr);
                }
            }
        } else if (head_is_q80p) {
            kernels::q80p_mmvq(head.p, xq, logits, kN, (int) V, total_n, st);
        } else {
            kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, total_n, st);
        }
    }
    for (int i = 0; i < n; ++i) {
        float* wi = w1p + (size_t) i * S * kMarkovR;
        dspark_markov_gather_batch(w1, dtok_b, kT + 1, i, S, wi, st);
        after(st, br_st, ev_br[0]);
        dspark_conf_batch(conf_w, hcout, kT, i, wi, kN, S, kT, dconf, br_st);
        if (use_cands) {
            dspark_markov_bias_cands_batch(w2, wi, cand_ids, cand_logits, cand_count, kDsparkCandCap, S, n, i,
                                           cand_col, st);
            if (draw_stochastic) {
                dspark_sample_cands_batch(cand_ids, cand_col, cand_count, kDsparkCandCap, (int) V, d_draw_meta, i, S,
                                          n, dtok_b, kT + 1, n, d_q_ids, d_q_p, st);
            } else {
                dspark_argmax_cands_batch(cand_ids, cand_col, cand_count, kDsparkCandCap, S, n, i, dtok_b, kT + 1,
                                          i + 1, st);
            }
            dspark_markov_bias_fallback_batch(w2, wi, logits, (int) V, S, n, i, cand_count, kDsparkCandCap, col, st);
            if (draw_stochastic) {
                dspark_sample_fallback_batch(col, (int) V, d_draw_meta, i, S, n, cand_count, kDsparkCandCap, dtok_b,
                                             kT + 1, n, d_q_ids, d_q_p, sample_ws, st);
            } else {
                dspark_argmax_fallback_batch(col, (int) V, S, n, i, cand_count, kDsparkCandCap, dtok_b, kT + 1, i + 1,
                                             am_ws_batch, st);
            }
        } else {
            dspark_markov_bias_batch(w2, wi, logits, (int) V, S, n, i, col, st);
            if (draw_stochastic) {
                dspark_sample_batch(col, (int) V, d_draw_meta, i, S, dtok_b, kT + 1, n, d_q_ids, d_q_p, sample_ws, st);
            } else {
                dspark_argmax_batch(col, (int) V, S, dtok_b, kT + 1, i + 1, am_ws_batch, st);
            }
        }
    }
    if (n > 0) after(br_st, st, ev_br[1]);
    cudaMemcpyAsync(h_out_b, dtok_b, (size_t) S * (kT + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_conf_b, dconf, (size_t) S * kT * sizeof(float), cudaMemcpyDeviceToHost, st);
    if (draw_stochastic) {
        cudaMemcpyAsync(h_q_ids_b, d_q_ids, (size_t) total_n * kDsparkQMax * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_q_p_b, d_q_p, (size_t) total_n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
}

}  // namespace basalt::models::deepseek41
