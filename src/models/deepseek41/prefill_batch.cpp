// src/models/deepseek41/prefill_batch.cpp - multi-prompt coalesced prefill for DeepSeek-V4.1.
//
// Coalesces M text-only prompt segments (sum T_i <= capacity()) into a single pass through dense mixing, norms,
// router, shared FFN, routed FFN (one PCIe RAM-expert sweep), and cross-card hand-off, while keeping Engram hashing,
// batched attention, KV caches, L20 KV replication, and drafter feature taps strictly isolated per segment.
#include "models/deepseek41/prefill_internal.hpp"

namespace basalt::models::deepseek41::prefill_detail {

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

void PrefillImpl::issue_batch_reads(EngramReads& r, const BatchSegment* segs, const int* row0, int n_segs, int T) {
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    finish_reads(r);
    r.pos0 = -1;
    r.T = T;
    r.hash = 0;
    r.set = 0;
    r.tickets.assign(en.layers.size(), {});
    r.open.assign(en.layers.size(), 1);
    const int np = en.hash.n_gram - 1;
    std::vector<int32_t> ids((size_t) T * (size_t) n_cols);
    for (size_t k = 0; k < en.layers.size(); ++k) {
        for (int i = 0; i < n_segs; ++i) {
            const BatchSegment& seg = segs[i];
            int32_t prev[8] = {0};
            for (int j = 0; j < np; ++j) {
                const int64_t q = seg.pos0 - np + j;
                prev[j] = (q >= 0 && q < (int64_t) seg.hist->size()) ? (*seg.hist)[(size_t) q] : 0;
            }
            engram_hash(en.hash, (int) k, seg.tokens, seg.n_tokens, seg.pos0, seg.pos0 == 0 ? nullptr : prev,
                        ids.data() + (size_t) row0[i] * (size_t) n_cols);
        }
        std::vector<uint32_t> rows(ids.begin(), ids.end());
        r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
    }
}

bool PrefillImpl::replicate_kv_after_batch(int src, int il, const BatchSegment* segs, const int* row0, int n_segs, int T) {
    if (g_.compress_ratio[(size_t) il] != 1) return true;
    bool any = false;
    for (int dst = src + 1; dst < nc_; ++dst)
        if (m_.card_replicates_kv(dst, il)) { any = true; break; }
    if (!any) return true;
    const uint64_t lat_b = ctxp::latent_row_bytes(m_.cache_format());
    const uint64_t idx_b = ctxp::index_row_bytes(m_.cache_format());
    const size_t cand_bytes = (size_t) T * kMaxCandBlocks * sizeof(int32_t);
    const size_t cand_n_bytes = (size_t) T * sizeof(int32_t);
    const int32_t* src_cand = op_[src]->batch_cand_ids();
    const int32_t* src_cand_n = op_[src]->batch_cand_n();
    if (!src_cand || !src_cand_n)
        return fail("deepseek41: missing L" + std::to_string(il) + " candidate buffers for batch replication");
    for (int i = 0; i < n_segs; ++i) {
        if (!segs[i].ops[src]->comp_kv_ptr(il) || !segs[i].ops[src]->comp_ik_ptr(il))
            return fail("deepseek41: missing L" + std::to_string(il) + " KV buffers for batch replication");
    }
    {
        core::OnDevice here(dev_[src]);
        DS_CUDA(cudaEventRecord(rep_ev_[src], st_[src]));
    }
    bool host_staged = false;
    for (int dst = src + 1; dst < nc_; ++dst) {
        if (!m_.card_replicates_kv(dst, il)) continue;
        int32_t* dst_cand = op_[dst]->batch_cand_ids();
        int32_t* dst_cand_n = op_[dst]->batch_cand_n();
        if (!dst_cand || !dst_cand_n)
            return fail("deepseek41: missing replicated L" + std::to_string(il) + " candidate buffers on card " +
                        std::to_string(dst));
        for (int i = 0; i < n_segs; ++i) {
            std::string e;
            if (!segs[i].ops[dst]->ensure_positions(segs[i].pos0 + segs[i].n_tokens, e) ||
                !segs[i].ops[dst]->ensure_writable(segs[i].pos0, segs[i].pos0 + segs[i].n_tokens, st_[dst], e))
                return fail(e);
            if (!segs[i].ops[dst]->comp_kv_ptr(il) || !segs[i].ops[dst]->comp_ik_ptr(il))
                return fail("deepseek41: missing replicated L" + std::to_string(il) + " KV buffers on card " +
                            std::to_string(dst));
        }
        if (peer_mat_[src][dst] || dev_[src] == dev_[dst]) {
            core::OnDevice here(dev_[dst]);
            DS_CUDA(cudaStreamWaitEvent(st_[dst], rep_ev_[src], 0));
            for (int i = 0; i < n_segs; ++i) {
                const size_t kv_off = (size_t) segs[i].pos0 * lat_b;
                const size_t kv_bytes = (size_t) segs[i].n_tokens * lat_b;
                const size_t ik_off = (size_t) segs[i].pos0 * idx_b;
                const size_t ik_bytes = (size_t) segs[i].n_tokens * idx_b;
                const uint8_t* src_kv = segs[i].ops[src]->comp_kv_ptr(il);
                const uint8_t* src_ik = segs[i].ops[src]->comp_ik_ptr(il);
                uint8_t* dst_kv = segs[i].ops[dst]->comp_kv_ptr(il);
                uint8_t* dst_ik = segs[i].ops[dst]->comp_ik_ptr(il);
                if (peer_mat_[src][dst]) {
                    DS_CUDA(cudaMemcpyPeerAsync(dst_kv + kv_off, dev_[dst], src_kv + kv_off, dev_[src], kv_bytes, st_[dst]));
                    DS_CUDA(cudaMemcpyPeerAsync(dst_ik + ik_off, dev_[dst], src_ik + ik_off, dev_[src], ik_bytes, st_[dst]));
                } else {
                    DS_CUDA(cudaMemcpyAsync(dst_kv + kv_off, src_kv + kv_off, kv_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
                    DS_CUDA(cudaMemcpyAsync(dst_ik + ik_off, src_ik + ik_off, ik_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
                }
            }
            if (peer_mat_[src][dst]) {
                DS_CUDA(cudaMemcpyPeerAsync(dst_cand, dev_[dst], src_cand, dev_[src], cand_bytes, st_[dst]));
                DS_CUDA(cudaMemcpyPeerAsync(dst_cand_n, dev_[dst], src_cand_n, dev_[src], cand_n_bytes, st_[dst]));
            } else {
                DS_CUDA(cudaMemcpyAsync(dst_cand, src_cand, cand_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
                DS_CUDA(cudaMemcpyAsync(dst_cand_n, src_cand_n, cand_n_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
            }
        } else {
            if (!rep_host_.ensure((size_t) cap_, lat_b, idx_b))
                return fail("out of pinned memory for L20 batch KV replication");
            if (!host_staged) {
                core::OnDevice here(dev_[src]);
                std::vector<core::D2hFenceSpan> fence_spans;
                fence_spans.reserve((size_t) n_segs * 2 + 2);
                for (int i = 0; i < n_segs; ++i) {
                    const size_t kv_off = (size_t) segs[i].pos0 * lat_b;
                    const size_t kv_bytes = (size_t) segs[i].n_tokens * lat_b;
                    const size_t ik_off = (size_t) segs[i].pos0 * idx_b;
                    const size_t ik_bytes = (size_t) segs[i].n_tokens * idx_b;
                    uint8_t* const h_kv_dst = rep_host_.h_kv + (size_t) row0[i] * lat_b;
                    uint8_t* const h_ik_dst = rep_host_.h_ik + (size_t) row0[i] * idx_b;
                    DS_CUDA(cudaMemcpyAsync(h_kv_dst, segs[i].ops[src]->comp_kv_ptr(il) + kv_off, kv_bytes,
                                            cudaMemcpyDeviceToHost, st_[src]));
                    DS_CUDA(cudaMemcpyAsync(h_ik_dst, segs[i].ops[src]->comp_ik_ptr(il) + ik_off, ik_bytes,
                                            cudaMemcpyDeviceToHost, st_[src]));
                    fence_spans.push_back({h_kv_dst, kv_bytes});
                    fence_spans.push_back({h_ik_dst, ik_bytes});
                }
                DS_CUDA(cudaMemcpyAsync(rep_host_.h_cand, src_cand, cand_bytes, cudaMemcpyDeviceToHost, st_[src]));
                DS_CUDA(cudaMemcpyAsync(rep_host_.h_cand_n, src_cand_n, cand_n_bytes, cudaMemcpyDeviceToHost, st_[src]));
                fence_spans.push_back({rep_host_.h_cand, cand_bytes});
                fence_spans.push_back({rep_host_.h_cand_n, cand_n_bytes});
                DS_CUDA(core::flush_d2h_tails_batch(fence_spans.data(), fence_spans.size(), st_[src]));
                DS_CUDA(cudaStreamSynchronize(st_[src]));
                host_staged = true;
            }
            core::OnDevice here(dev_[dst]);
            for (int i = 0; i < n_segs; ++i) {
                const size_t kv_off = (size_t) segs[i].pos0 * lat_b;
                const size_t kv_bytes = (size_t) segs[i].n_tokens * lat_b;
                const size_t ik_off = (size_t) segs[i].pos0 * idx_b;
                const size_t ik_bytes = (size_t) segs[i].n_tokens * idx_b;
                DS_CUDA(cudaMemcpyAsync(segs[i].ops[dst]->comp_kv_ptr(il) + kv_off,
                                        rep_host_.h_kv + (size_t) row0[i] * lat_b, kv_bytes, cudaMemcpyHostToDevice,
                                        st_[dst]));
                DS_CUDA(cudaMemcpyAsync(segs[i].ops[dst]->comp_ik_ptr(il) + ik_off,
                                        rep_host_.h_ik + (size_t) row0[i] * idx_b, ik_bytes, cudaMemcpyHostToDevice,
                                        st_[dst]));
            }
            DS_CUDA(cudaMemcpyAsync(dst_cand, rep_host_.h_cand, cand_bytes, cudaMemcpyHostToDevice, st_[dst]));
            DS_CUDA(cudaMemcpyAsync(dst_cand_n, rep_host_.h_cand_n, cand_n_bytes, cudaMemcpyHostToDevice, st_[dst]));
        }
    }
    return true;
}

bool PrefillImpl::run_batch(const BatchSegment* segs, int n_segs, std::string& err) {
    stopped_ = false;
    cut_ = 0;
    left_rows_ = false;
    err_.clear();
    if (!segs || n_segs < 1) {
        err = "deepseek41: empty prefill batch";
        return false;
    }
    std::vector<int> row0((size_t) n_segs, 0);
    int total = 0;
    for (int i = 0; i < n_segs; ++i) {
        const BatchSegment& s = segs[i];
        if (!s.tokens || s.n_tokens < 1 || s.pos0 < 0 || !s.hist) {
            err = "deepseek41: invalid prefill batch segment";
            return false;
        }
        for (int c = 0; c < nc_; ++c) {
            if (!s.ops[c]) {
                err = "deepseek41: prefill batch segment missing card ops";
                return false;
            }
        }
        for (int j = 0; j < i; ++j) {
            if (segs[j].ops[0] == s.ops[0]) {
                err = "deepseek41: duplicate session in prefill batch";
                return false;
            }
        }
        if (s.pos0 > 0 && (int64_t) s.hist->size() != s.pos0) {
            err = "positions must be consecutive from 0 (the session keeps one sequence)";
            return false;
        }
        if (total > cap_ - s.n_tokens) {
            err = "deepseek41: prefill batch exceeds chunk workspace capacity";
            return false;
        }
        row0[(size_t) i] = total;
        total += s.n_tokens;
    }
    cancel_ahead();
    for (int i = 0; i < n_segs; ++i) {
        if (segs[i].pos0 == 0) {
            segs[i].hist->clear();
            for (int c = 0; c < nc_; ++c) segs[i].ops[c]->reset();
        }
    }
    bool chunk_stopped = false;
    if (!chunk_batch(segs, row0.data(), n_segs, total, chunk_stopped)) {
        abort_cards();
        err = err_.empty() ? "deepseek41: prefill batch failed" : err_;
        return false;
    }
    if (chunk_stopped) {
        abort_cards();
        stopped_ = true;
    }
    return true;
}

bool PrefillImpl::chunk_batch(const BatchSegment* segs, const int* row0, int n_segs, int T, bool& chunk_stopped) {
    chunk_stopped = false;
    const size_t n = (size_t) g_.n_embd;
    std::string err;

    std::vector<size_t> hist_before((size_t) n_segs);
    for (int i = 0; i < n_segs; ++i) hist_before[(size_t) i] = segs[i].hist->size();
    struct MultiHistRollback {
        const BatchSegment* segs;
        const std::vector<size_t>& before;
        int n_segs;
        bool commit = false;
        ~MultiHistRollback() {
            if (commit) return;
            for (int i = 0; i < n_segs; ++i) segs[i].hist->resize(before[(size_t) i]);
        }
    } rollback{segs, hist_before, n_segs, false};

    std::vector<int32_t> flat_tokens((size_t) T);
    for (int i = 0; i < n_segs; ++i)
        std::copy(segs[i].tokens, segs[i].tokens + segs[i].n_tokens, flat_tokens.begin() + row0[i]);

    // Upload token embeddings for all T tokens into card 0's four hyper-connection streams.
    {
        core::OnDevice here(dev_[0]);
        const int rows = prefillp::kEmbedRows;
        float* const emb = host_->embed.data();
        for (int t0 = 0; t0 < T; t0 += rows) {
            const int nt = std::min(rows, T - t0);
            for (int i = 0; i < nt; ++i) {
                const int t = t0 + i;
                float* row = emb + (size_t) i * kHcMult * n;
                if (!m_.embedding_row(flat_tokens[(size_t) t], row, err)) return fail(err);
                for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
            }
            DS_CUDA(cudaMemcpyAsync(cd_[0].x + (size_t) t0 * kHcMult * n, emb,
                                    (size_t) nt * kHcMult * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]));
            DS_CUDA(cudaStreamSynchronize(st_[0]));
        }
    }
    for (int i = 0; i < n_segs; ++i)
        segs[i].hist->insert(segs[i].hist->end(), segs[i].tokens, segs[i].tokens + segs[i].n_tokens);

    // Prepare packed per-segment attention positions on every card ahead of the layer loop.
    std::vector<LayerOps::BatchAttnSeg> attn_segs((size_t) n_segs);
    for (int i = 0; i < n_segs; ++i) attn_segs[(size_t) i] = {segs[i].pos0, row0[i], segs[i].n_tokens};
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        if (!op_[c]->prepare_attn_batch_segments(attn_segs.data(), n_segs, st_[c], err)) return fail(err);
    }

    // Issue per-segment Engram lookups (using each segment's own pos0 and pre-chunk history).
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    EngramReads cur;
    struct Close {
        PrefillImpl* s;
        EngramReads* r;
        ~Close() { s->finish_reads(*r); }
    } close_reads{this, &cur};
    if (!en.layers.empty()) issue_batch_reads(cur, segs, row0, n_segs, T);

    const int n_run = g_.n_layers;
    const bool dump_empty = dump_dir_.empty();
    // Nothing reads what leaves the last layer here (each prompt's last token runs as a decode step): once its
    // attention has written the cache, the batch chunk is done. A dump still gets all of it.
    const int n_ffn = n_run - (dump_empty ? 1 : 0);
    int prune_yl = skip_layer();
    if (prune_yl > 0) {
        for (int il = prune_yl + 1; il < n_run; ++il) {
            if (ctxp::owns_cache(il, g_.compress_ratio[(size_t) il])) {
                prune_yl = -1;
                break;
            }
        }
    }
    bool engram_last = false;
    for (int l : en.layers)
        if (l == n_run - 1) engram_last = true;
    const bool final_kv_only =
        n_run > 1 &&
        prefillp::final_layer_kv_only_eligible(n_run - 1, n_run, dump_empty,
                                               ctxp::owns_cache(n_run - 1, g_.compress_ratio[(size_t) (n_run - 1)]),
                                               index_source(n_run - 1) == n_run - 1, engram_last);
    {
        std::vector<int> layer_tokens((size_t) n_ffn, 0);
        for (int il = 0; il < n_ffn; ++il) {
            int sum = 0;
            for (int i = 0; i < n_segs; ++i)
                sum += prefillp::batch_decoder_layer_keep(il, n_run, prune_yl, kWindow, kWindowSlots, segs[i].n_tokens,
                                                          dump_empty, final_kv_only)
                           .ffn_keep;
            layer_tokens[(size_t) il] = sum;
        }
        for (int c = 0; c < nc_; ++c) {
            const size_t lo = (size_t) m_.tier_lo(c);
            const size_t hi = std::min(layer_tokens.size(), lo + (size_t) m_.tier_layers(c));
            if (cd_[c].ffn && lo < hi)
                cd_[c].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + (ptrdiff_t) lo,
                                                          layer_tokens.begin() + (ptrdiff_t) hi));
        }
    }

    EngramTiming timing;
    const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, false);
    std::vector<uint8_t> staged(en.layers.size(), 0);
    const auto next_unstaged = [&]() {
        for (size_t i : eng_order)
            if (!staged[i]) return i;
        return en.layers.size();
    };
    const auto stage_one = [&](size_t k) -> bool {
        if (!stage_engram(k, m_.card_of(en.layers[k]), T, en, n_cols, cur, timing)) return false;
        staged[k] = 1;
        return true;
    };
    bool held[kMaxSplitCards] = {};
    const auto stage_ahead = [&](int il) -> bool {
        const size_t nk = next_unstaged();
        if (nk >= en.layers.size() || en.layers[nk] == il) return true;
        const int c = m_.card_of(en.layers[nk]);
        if (held[c] || !m_.engram_reader().ready(cur.tickets[nk])) return true;
        if (!stage_one(nk)) return false;
        held[c] = true;
        return true;
    };

    float* pre_prev = nullptr;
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
    const int K = g_.n_used;

    {
        core::OnDevice here(dev_[0]);
        cudaEventRecord(ev_.back(), st_[0]);
    }
    ticks_.resize((size_t) n_run);
    std::vector<int> attn_keep((size_t) n_segs, 0);
    std::vector<int> attn_skip((size_t) n_segs, 0);
    std::vector<int> ffn_keep((size_t) n_segs, 0);
    std::vector<int> ffn_skip((size_t) n_segs, 0);
    std::vector<int> ffn_pack0((size_t) n_segs, 0);
    int64_t pruned_attn_rows = 0;
    int64_t pruned_ffn_rows = 0;

    for (int il = 0; il < n_run; ++il) {
        if (stop && stop()) {
            chunk_stopped = true;
            basalt::log::info("basalt deepseek41", "prefill batch of %d prompts (%d tokens) stopped at layer %d/%d",
                              n_segs, T, il, n_run);
            return true;
        }
        int T_attn = 0, T_ffn = 0;
        bool skip_hc_a = false;
        for (int i = 0; i < n_segs; ++i) {
            const prefillp::DecoderLayerKeep dk = prefillp::batch_decoder_layer_keep(
                il, n_run, prune_yl, kWindow, kWindowSlots, segs[i].n_tokens, dump_empty, final_kv_only);
            attn_keep[(size_t) i] = dk.attn_keep;
            attn_skip[(size_t) i] = segs[i].n_tokens - dk.attn_keep;
            ffn_keep[(size_t) i] = dk.ffn_keep;
            ffn_skip[(size_t) i] = segs[i].n_tokens - dk.ffn_keep;
            ffn_pack0[(size_t) i] = T_ffn;
            T_attn += dk.attn_keep;
            T_ffn += dk.ffn_keep;
            skip_hc_a = dk.skip_attn_hc_mix;
        }
        pruned_attn_rows += T - T_attn;
        if (il < n_ffn) pruned_ffn_rows += T - T_ffn;

        const int card = m_.card_of(il);
        core::OnDevice here(dev_[(size_t) card]);
        Card& cd = cd_[(size_t) card];
        cudaStream_t st = st_[(size_t) card];
        if (nc_ > 1 && il > 0 && card != m_.card_of(il - 1)) {
            const int min_r0 = row0[0] + attn_skip[0];
            if (!hand_off(card - 1, min_r0, T - min_r0, pre_prev)) return false;
        }
        if (!stage_ahead(il)) return false;
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il) continue;
            if (!staged[k] && !stage_one(k)) return false;
            cudaEventRecord(cd.wait_ev[2 * k], st);
            DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));
            cudaEventRecord(cd.wait_ev[2 * k + 1], st);
            const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
            const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
            if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
            const int in = n_cols * 256;
            if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T, cd.kv_dev, st)))
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int nc = std::min(8, T - t0);
                    dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                              (int) (5 * n), nc, st);
                }
            EngramArgs ea;
            ea.n_embd = (int) n;
            engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, T, ea, cd.x, st);
            DS_CUDA(cudaEventRecord(cd.stage_free, st));
            held[card] = false;
            if (!stage_ahead(il)) return false;
        }

        // Per-segment drafter feature tap (strictly isolated per segment; reads only the trailing <= kDsparkWindow rows).
        for (int i = 0; i < n_segs; ++i)
            if (segs[i].layer_tap && attn_keep[(size_t) i] > 0) {
                const int r_off = row0[i] + attn_skip[(size_t) i];
                segs[i].layer_tap(il, cd.x + (size_t) r_off * 4 * n, attn_keep[(size_t) i], st);
            }

        // Attention pre-mix and RMSNorm: skip unused attention HC mixes on final KV-only layer and restrict
        // pruned decoder layers strictly to each segment's trailing kept suffix.
        if (T_attn == T) {
            if (!skip_hc_a)
                run_hc_mixes_prompt(cd.x, il, "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight", T, hca,
                                    cd, cd.coef_a, st);
            if (pre_prev) {
                hc_pre_rms_norm(cd.x, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.cur,
                                cd.normed, st);
            } else {
                hc_pre_first(cd, T, n, st);
                rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
            }
        } else {
            for (int i = 0; i < n_segs; ++i) {
                const int ak = attn_keep[(size_t) i];
                if (ak <= 0) continue;
                const int r_off = row0[i] + attn_skip[(size_t) i];
                if (!skip_hc_a)
                    run_hc_mixes_prompt(cd.x + (size_t) r_off * 4 * n, il, "hc_attn_fn.weight", "hc_attn_scale.weight",
                                        "hc_attn_base.weight", ak, hca, cd, cd.coef_a + (size_t) r_off * kHcCoef, st);
                if (pre_prev) {
                    hc_pre_rms_norm(cd.x + (size_t) r_off * 4 * n, pre_prev + (size_t) r_off * kHcCoef, kHcCoef,
                                    wf(il, "attn_norm.weight"), ak, (int) n, g_.rms_eps, cd.cur + (size_t) r_off * n,
                                    cd.normed + (size_t) r_off * n, st);
                } else {
                    DS_CUDA(cudaMemcpy2DAsync(cd.cur + (size_t) r_off * n, n * sizeof(float),
                                              cd.x + (size_t) r_off * 4 * n, 4 * n * sizeof(float), n * sizeof(float),
                                              (size_t) ak, cudaMemcpyDeviceToDevice, st));
                    rms_norm(cd.cur + (size_t) r_off * n, wf(il, "attn_norm.weight"), ak, (int) n, g_.rms_eps,
                             cd.normed + (size_t) r_off * n, st);
                }
            }
        }

        // Per-segment causal attention (each segment writes strictly to its own KV pool, ring, compressor, and slices).
        cudaEventRecord(ev_[(size_t) il * 3], st);
        for (int i = 0; i < n_segs; ++i) {
            const int ak = attn_keep[(size_t) i];
            if (ak <= 0) continue;
            const int sk = attn_skip[(size_t) i];
            const int r_off = row0[i] + sk;
            float* attn_out = (final_kv_only && il == n_run - 1) ? nullptr : (cd.attn + (size_t) r_off * n);
            if (!op_[card]->attention_batch_segment(il, *segs[i].ops[card], segs[i].pos0 + sk, r_off, ak,
                                                    cd.normed + (size_t) r_off * n, attn_out, st, err))
                return fail(err);
        }
        cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
        if (!replicate_kv_after_batch(card, il, segs, row0, n_segs, T)) return false;

        if (il < n_ffn && T_ffn > 0) {
            // Shared post-attention hc_post + FFN pre-collapse/norm, FFN mix, router, shared FFN, and routed FFN.
            float* coef_f = cd.coef_f[il & 1];
            const float* bias = wf(il, "exp_probs_b.bias");
            if (T_ffn == T) {
                hc_post_pre_rms_norm(cd.attn, cd.x, cd.coef_a, kHcCoef, wf(il, "ffn_norm.weight"), T, (int) n,
                                     g_.rms_eps, cd.x2, cd.cur, cd.normed, st);
                run_hc_mixes_prompt(cd.x2, il, "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight", T, hca,
                                    cd, coef_f, st);
            } else {
                // Pack active decoder suffix rows contiguously into cd.normed[0..T_ffn) while keeping x2/coef_f in place.
                for (int i = 0; i < n_segs; ++i) {
                    const int fk = ffn_keep[(size_t) i];
                    if (fk <= 0) continue;
                    const int src_r = row0[i] + ffn_skip[(size_t) i];
                    const int dst_r = ffn_pack0[(size_t) i];
                    hc_post_pre_rms_norm(cd.attn + (size_t) src_r * n, cd.x + (size_t) src_r * 4 * n,
                                         cd.coef_a + (size_t) src_r * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"), fk,
                                         (int) n, g_.rms_eps, cd.x2 + (size_t) src_r * 4 * n,
                                         cd.cur + (size_t) dst_r * n, cd.normed + (size_t) dst_r * n, st);
                    run_hc_mixes_prompt(cd.x2 + (size_t) src_r * 4 * n, il, "hc_ffn_fn.weight", "hc_ffn_scale.weight",
                                        "hc_ffn_base.weight", fk, hca, cd, coef_f + (size_t) src_r * kHcCoef, st);
                }
            }
            run_router(il, cd.normed, bias, T_ffn, ra, cd, st);
            if (cd.ffn) {
                cd.ffn->set_hist_segments(ffn_keep.data(), n_segs);
                cd.ffn->prepare_routed(il, T_ffn, cd.ids, st, cd.normed);
                if (!cd.ffn->shared(il, T_ffn, cd.normed, cd.sh, st, err)) return fail(err);
                if (!cd.ffn->routed(il, T_ffn, cd.normed, cd.ids, cd.rw, cd.moe, st, err)) return fail(err);
            } else {
                if (!op_[card]->routed_experts_batch(il, 0, T_ffn, cd.normed, cd.ids, cd.rw, K, cd.moe, (int) n, st,
                                                     err))
                    return fail(err);
                if (!op_[card]->shared_expert_batch(il, 0, T_ffn, cd.normed, cd.sh, (int) n, st, err)) return fail(err);
            }
            add(cd.moe, cd.sh, cd.sum, (int) ((size_t) T_ffn * n), st);
            if (T_ffn == T) {
                hc_post(cd.sum, cd.x2, coef_f, kHcCoef, T, (int) n, cd.x, st);
            } else {
                for (int i = 0; i < n_segs; ++i) {
                    const int fk = ffn_keep[(size_t) i];
                    if (fk <= 0) continue;
                    const int src_r = row0[i] + ffn_skip[(size_t) i];
                    const int dst_r = ffn_pack0[(size_t) i];
                    hc_post(cd.sum + (size_t) dst_r * n, cd.x2 + (size_t) src_r * 4 * n,
                            coef_f + (size_t) src_r * kHcCoef, kHcCoef, fk, (int) n, cd.x + (size_t) src_r * 4 * n, st);
                }
            }
            pre_prev = coef_f;
        }
        cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
        if (live && il + 1 < n_run) {
            ticks_[(size_t) il] = {&live, (int) ((int64_t) T * (il + 1) / n_run)};
            cudaLaunchHostFunc(st, &PrefillImpl::tick, &ticks_[(size_t) il]);
        }
    }

    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        DS_CUDA(cudaStreamSynchronize(st_[c]));
    }
    for (size_t i : eng_order) {
        const int c = m_.card_of(en.layers[i]);
        core::OnDevice there(dev_[(size_t) c]);
        timing.wait += elapsed_ms(cd_[(size_t) c].wait_ev[2 * i], cd_[(size_t) c].wait_ev[2 * i + 1]);
    }
    for (int i = 0; i < n_segs; ++i)
        if (segs[i].chunk_done && !segs[i].chunk_done(segs[i].n_tokens, segs[i].pos0, err)) return fail(err);

    {
        float attn_ms = 0, ffn_ms = 0, all_ms = 0;
        for (int il = 0; il < n_run; ++il) {
            attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
            ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
        }
        const int last0 = std::min(n_run, m_.split_end(0)) - 1;
        {
            core::OnDevice here(dev_[0]);
            all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
        }
        float rest_ms = all_ms;
        if (last0 > 0) {
            core::OnDevice here(dev_[0]);
            rest_ms = elapsed_ms(ev_[2], ev_[(size_t) last0 * 3 + 2]);
        }
        for (int c = 1; c < nc_; ++c) {
            if (n_run <= m_.split_at(c)) break;
            const int last_c = std::min(n_run, m_.split_end(c)) - 1;
            core::OnDevice here(dev_[c]);
            const float t = elapsed_ms(ev_in_[c - 1], ev_[(size_t) last_c * 3 + 2]);
            all_ms += t;
            rest_ms += t;
        }
        const float pass_ms = n_run > 1 ? rest_ms * (float) n_run / (float) (n_run - 1) : all_ms;
        char prune_note[64] = "";
        if (pruned_attn_rows > 0 || pruned_ffn_rows > 0) {
            left_rows_ = true;
            std::snprintf(prune_note, sizeof prune_note, ", pruned %lld/%lld attn/ffn rows",
                          (long long) pruned_attn_rows, (long long) pruned_ffn_rows);
        }
        basalt::log::info("basalt deepseek41",
                          "prefill batch of %d prompts (%d tokens%s): attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                          "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                          n_segs, T, prune_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host,
                          timing.wait, timing.io, timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms,
                          pass_ms);
    }
    rollback.commit = true;
    return true;
}

}  // namespace basalt::models::deepseek41::prefill_detail
