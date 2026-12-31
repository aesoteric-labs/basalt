// src/models/deepseek41/prefill_pipe.cpp - multi-stage split prefill pipelining across compute cards.
//
// Overlaps attention, dense projections, Engram, and MoE FFN across all `nc_` split stages (`0 .. nc_-1`) by running
// balanced micro-chunks through a per-stage worker thread pipeline with single-slot event-synchronized handoffs.
// Inter-stage handoffs carry both activations (`x`, `coef_f`) and replicated L20 compressed KV + Level1 candidates so
// downstream stages never race on candidate buffers or shared host staging.
#include "models/deepseek41/prefill_internal.hpp"

#include <atomic>
#include <chrono>

namespace basalt::models::deepseek41::prefill_detail {
namespace {

struct PipeMsg {
    size_t chunk_idx = 0;
    int64_t chunk_pos0 = 0;
    int T = 0;
    int r0 = 0;
    int rows = 0;
    int rep_tf = 0;
};

}  // namespace

bool PrefillImpl::distinct_devices() const {
    if (nc_ < 2) return false;
    for (int a = 0; a < nc_; ++a)
        for (int b = a + 1; b < nc_; ++b)
            if (dev_[a] == dev_[b]) return false;
    return true;
}

bool PrefillImpl::can_pipeline(int n_tokens) const {
    if (!distinct_devices() || !dump_dir_.empty()) return false;
    const prefillp::PipelinePlan plan = prefillp::plan_pipeline_chunks(n_tokens, cap_, nc_);
    return plan.enabled && plan.chunks.back().len >= prefillp::kPipeMinTail;
}

bool PrefillImpl::run_pipelined(const int32_t* tokens, int n, int64_t pos0, std::vector<int32_t>& hist,
                                std::string& err, const int32_t* next_tokens, int next_n) {
    stopped_ = false;
    err_.clear();
    if (pos0 == 0) {
        cancel_ahead();
        clear_route_hist();
        hist.clear();
        for (int c = 0; c < nc_; ++c) op_[c]->reset();
    }
    if ((int64_t) hist.size() != pos0) {
        err = "positions must be consecutive from 0 (the session keeps one sequence)";
        return false;
    }
    const prefillp::PipelinePlan plan = prefillp::plan_pipeline_chunks(n, cap_, nc_);
    if (!plan.enabled) {
        err = "deepseek41: split prefill pipeline requires at least two micro-chunks";
        return false;
    }
    const size_t M = plan.chunks.size();

    // Pre-back KV caches on every compute stage before spawning threads so no stage triggers KV allocation or tier
    // loans concurrently.
    for (int c = 0; c < nc_; ++c) {
        if (!op_[c]->ensure_positions(pos0 + n, err)) return false;
    }

    bool has_ext_peer = false;
    for (int c = 0; c < nc_; ++c) {
        std::string ignored;
        if (const core::ExpertTier* t = op_[c]->expert_tier(ignored); t && t->peer()) {
            has_ext_peer = true;
            break;
        }
    }

    // Temporarily disable idle-partner split-share borrowing and shared-host CPU sharing while all compute stages run
    // concurrently; restore normal FFN mode unconditionally on exit.
    struct PipeModeGuard {
        PrefillImpl& self;
        bool active = false;
        PipeModeGuard(PrefillImpl& s, bool ext_peer) : self(s) {
            for (int c = 0; c < self.nc_; ++c) {
                if (self.cd_[c].ffn)
                    self.cd_[c].ffn->set_pipeline_mode(true, c, self.nc_, &self.file_stage_mu_,
                                                       ext_peer ? &self.ext_peer_mu_ : nullptr);
            }
            active = true;
        }
        ~PipeModeGuard() {
            if (!active) return;
            for (int c = 0; c < self.nc_; ++c) {
                if (self.cd_[c].ffn) self.cd_[c].ffn->set_pipeline_mode(false, 0, 1, nullptr, nullptr);
            }
        }
    } pipe_mode(*this, has_ext_peer);

    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    const int yl = skip_layer();
    const uint64_t lat_b = ctxp::latent_row_bytes(m_.cache_format());
    const uint64_t idx_b = ctxp::index_row_bytes(m_.cache_format());
    const size_t n_embd = (size_t) g_.n_embd;

    // Split any matching pre-fetched chunk-0 Engram reads cleanly by owning card before spawning threads.
    std::array<EngramReads, kMaxSplitCards> stage_pre0;
    bool has_pre0 = false;
    int pre0_set = 0;
    if (!en.layers.empty()) {
        const uint64_t h0 = prefillp::engram_window_hash(en.hash.n_gram, tokens, plan.chunks[0].len, pos0, hist);
        if (ahead_.pos0 == pos0 && ahead_.T == plan.chunks[0].len && ahead_.hash == h0 &&
            ahead_.tickets.size() == en.layers.size() && ahead_.open.size() == en.layers.size()) {
            has_pre0 = true;
            pre0_set = ahead_.set == 1 ? 1 : 0;
            for (int c = 0; c < nc_; ++c) {
                stage_pre0[(size_t) c].pos0 = pos0;
                stage_pre0[(size_t) c].T = plan.chunks[0].len;
                stage_pre0[(size_t) c].hash = h0;
                stage_pre0[(size_t) c].set = pre0_set;
                stage_pre0[(size_t) c].tickets.assign(en.layers.size(), {});
                stage_pre0[(size_t) c].open.assign(en.layers.size(), 0);
            }
            for (size_t e = 0; e < en.layers.size(); ++e) {
                const int owner = m_.card_of(en.layers[e]);
                stage_pre0[(size_t) owner].tickets[e] = ahead_.tickets[e];
                stage_pre0[(size_t) owner].open[e] = ahead_.open[e];
                ahead_.open[e] = 0;
            }
            ahead_ = EngramReads{};
        } else {
            cancel_ahead();
        }
    }

    // Per-card list of Engram layer indices sorted by layer order.
    std::array<std::vector<size_t>, kMaxSplitCards> card_engram;
    for (size_t k : prefillp::engram_layer_order(en.layers, g_.n_layers, /*picture_rows=*/false)) {
        const int owner = m_.card_of(en.layers[k]);
        if (owner >= 0 && owner < nc_) card_engram[(size_t) owner].push_back(k);
    }

    // Precompute total executed (chunk, layer) work for monotonic `live` progress reporting.
    int64_t total_layer_work = 0;
    for (size_t ci = 0; ci < M; ++ci) {
        const auto sc = prefillp::plan_stage_chunk(pos0 + plan.chunks[ci].off, plan.chunks[ci].len, cut_, yl,
                                                   g_.n_layers, 0, g_.n_layers, /*dump_empty=*/true);
        total_layer_work += sc.n_run;
    }

    // Read-only lookup of token at sequence position `q < pos0 + n` without mutating `hist`.
    const auto prev_token_at = [&](int64_t q) -> int32_t {
        if (q < 0) return 0;
        if (q < pos0) return hist[(size_t) q];
        return tokens[(size_t) (q - pos0)];
    };

    const auto issue_card_engram = [&](int card, EngramReads& r, int set, size_t ci, int n_run_chunk) {
        finish_reads(r);
        r.pos0 = pos0 + plan.chunks[ci].off;
        r.T = plan.chunks[ci].len;
        r.set = set;
        r.tickets.assign(en.layers.size(), {});
        r.open.assign(en.layers.size(), 0);
        const auto& mine = card_engram[(size_t) card];
        if (mine.empty()) return;
        const int32_t* ctok = tokens + plan.chunks[ci].off;
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) prev[j] = prev_token_at(r.pos0 - np + j);
        std::vector<int32_t> ids((size_t) r.T * (size_t) n_cols);
        std::vector<uint32_t> rows((size_t) r.T * (size_t) n_cols);
        for (size_t k : mine) {
            if (en.layers[k] >= n_run_chunk) continue;
            engram_hash(en.hash, (int) k, ctok, r.T, r.pos0, r.pos0 == 0 ? nullptr : prev, ids.data());
            for (size_t i = 0; i < ids.size(); ++i) rows[i] = (uint32_t) ids[i];
            r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
            r.open[k] = 1;
        }
    };

    std::array<prefillp::PipeLink<PipeMsg>, kMaxSplitCards - 1> links;
    std::atomic<bool> abort_flag{false};
    std::atomic<bool> stopped_flag{false};
    std::mutex err_mu;
    std::string first_err;
    std::mutex live_mu;
    std::atomic<int64_t> layers_done{0};
    int live_max = 0;
    std::array<EngramTiming, kMaxSplitCards> stage_eng_timing{};

    const auto abort_all = [&]() {
        abort_flag.store(true, std::memory_order_release);
        for (int k = 0; k + 1 < nc_; ++k) links[(size_t) k].abort();
    };
    const auto report_error = [&](const std::string& e) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (first_err.empty()) first_err = e.empty() ? "deepseek41: prefill pipeline failed" : e;
        }
        abort_all();
    };
    const auto report_stop = [&]() {
        stopped_flag.store(true, std::memory_order_release);
        abort_all();
    };

    HcArgs hca;
    hca.n_embd = (int) n_embd;
    hca.rms_eps = 1e-20f;
    hca.hc_eps = g_.hc_eps;
    hca.sinkhorn_iters = g_.sinkhorn_iters;
    RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = (int) n_embd;
    ra.k = g_.n_used;
    ra.weight_scale = g_.weight_scale;

    const auto t_wall0 = std::chrono::steady_clock::now();

    auto run_stage = [&](int card) {
        core::OnDevice here(dev_[card]);
        Card& cd = cd_[card];
        cudaStream_t st = st_[card];
        const int stage_lo = m_.split_at(card);
        const int stage_hi = m_.split_end(card);
        const int next_rep_il = (card + 1 < nc_) ? m_.replicated_kv_layer(card + 1) : -1;
        const int in_rep_il = (card > 0) ? m_.replicated_kv_layer(card) : -1;
        const bool p2p_out = (card + 1 < nc_) && peer_[card];
        const bool p2p_in = (card > 0) && peer_[card - 1];
        const auto& mine_eng = card_engram[(size_t) card];
        EngramTiming& et = stage_eng_timing[(size_t) card];

        EngramReads eng_cur, eng_next;
        struct CloseStageReads {
            PrefillImpl* self;
            EngramReads* a;
            EngramReads* b;
            ~CloseStageReads() {
                self->finish_reads(*a);
                self->finish_reads(*b);
            }
        } close_eng{this, &eng_cur, &eng_next};

        const auto chunk_n_run = [&](size_t ci) {
            return prefillp::plan_stage_chunk(pos0 + plan.chunks[ci].off, plan.chunks[ci].len, cut_, yl, g_.n_layers,
                                              stage_lo, stage_hi, /*dump_empty=*/true)
                .n_run;
        };

        // Prime this stage's Engram reads for chunk 0 immediately on startup so downstream stages overlap SSD reads
        // with upstream stage compute.
        bool prev_eng_staged = false;
        if (!mine_eng.empty()) {
            if (has_pre0) {
                eng_cur = std::move(stage_pre0[(size_t) card]);
            } else {
                issue_card_engram(card, eng_cur, pre0_set, 0, chunk_n_run(0));
            }
            if (M > 1) issue_card_engram(card, eng_next, pre0_set ^ 1, 1, chunk_n_run(1));
        }

        bool prev_non_p2p_sent = false;
        std::string local_err;
        auto cuda_err = [&](cudaError_t e, const char* what) -> bool {
            if (e == cudaSuccess) return true;
            local_err = std::string(what) + ": " + cudaGetErrorString(e);
            report_error(local_err);
            return false;
        };

        for (size_t ci = 0; ci < M; ++ci) {
            if (abort_flag.load(std::memory_order_acquire)) break;
            if (stop && stop()) {
                report_stop();
                break;
            }
            const int off = plan.chunks[ci].off;
            const int T = plan.chunks[ci].len;
            const int64_t cpos0 = pos0 + off;
            const int32_t* ctok = tokens + off;
            const prefillp::StageChunkPlan sp =
                prefillp::plan_stage_chunk(cpos0, T, cut_, yl, g_.n_layers, stage_lo, stage_hi, /*dump_empty=*/true);

            // Rotate Engram read-ahead for chunk `ci` (chunk 0 was primed before the loop; chunk `ci + 1` issues after
            // `eng_cur` from `ci - 1` has been consumed by `stage_st`).
            if (!mine_eng.empty() && ci > 0) {
                finish_reads(eng_cur);
                eng_cur = std::move(eng_next);
                eng_next = EngramReads{};
                if (ci + 1 < M) {
                    if (prev_eng_staged && !cuda_err(cudaEventSynchronize(cd.stage_ready), "cudaEventSynchronize(stage_ready)"))
                        return;
                    issue_card_engram(card, eng_next, eng_cur.set ^ 1, ci + 1, chunk_n_run(ci + 1));
                }
            }

            float* pre_prev = nullptr;
            if (card == 0) {
                const int rows = prefillp::kEmbedRows;
                float* const emb = host_->embed.data();
                for (int t0 = 0; t0 < T; t0 += rows) {
                    const int nt = std::min(rows, T - t0);
                    for (int i = 0; i < nt; ++i) {
                        float* row = emb + (size_t) i * kHcMult * n_embd;
                        if (!m_.embedding_row(ctok[t0 + i], row, local_err)) {
                            report_error(local_err);
                            return;
                        }
                        for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n_embd, row + (size_t) s * n_embd);
                    }
                    if (!cuda_err(cudaMemcpyAsync(cd.x + (size_t) t0 * kHcMult * n_embd, emb,
                                                  (size_t) nt * kHcMult * n_embd * sizeof(float),
                                                  cudaMemcpyHostToDevice, st),
                                  "cudaMemcpyAsync(embed)"))
                        return;
                    if (!cuda_err(cudaStreamSynchronize(st), "cudaStreamSynchronize(embed)")) return;
                }
            } else {
                const int cut = card - 1;
                PipeMsg msg{};
                if (!links[(size_t) cut].recv(msg)) break;
                const int pf = (stage_lo - 1) & 1;
                float* const cb = cd.coef_f[pf];
                const size_t x_off = (size_t) msg.r0 * kHcMult * n_embd;
                const size_t c_off = (size_t) msg.r0 * kHcCoef;
                const size_t xb = (size_t) msg.rows * kHcMult * n_embd * sizeof(float);
                const size_t czb = (size_t) msg.rows * kHcCoef * sizeof(float);
                const bool need_rep = in_rep_il >= 0 && g_.compress_ratio[(size_t) in_rep_il] == 1;
                const size_t kv_off = (size_t) msg.chunk_pos0 * lat_b;
                const size_t kv_bytes = (size_t) msg.T * lat_b;
                const size_t ik_off = (size_t) msg.chunk_pos0 * idx_b;
                const size_t ik_bytes = (size_t) msg.T * idx_b;
                const size_t cand_bytes = (size_t) msg.rep_tf * kMaxCandBlocks * sizeof(int32_t);
                const size_t cand_n_bytes = (size_t) msg.rep_tf * sizeof(int32_t);

                if (p2p_in) {
                    if (!cuda_err(cudaStreamWaitEvent(st, ev_link_[cut], 0), "cudaStreamWaitEvent(ev_link)")) return;
                    if (msg.rows > 0) {
                        const float* ca = cd_[cut].coef_f[pf];
                        if (!cuda_err(cudaMemcpyPeerAsync(cd.x + x_off, dev_[card], cd_[cut].x + x_off, dev_[cut], xb, st),
                                      "cudaMemcpyPeerAsync(x)") ||
                            !cuda_err(cudaMemcpyPeerAsync(cb + c_off, dev_[card], ca + c_off, dev_[cut], czb, st),
                                      "cudaMemcpyPeerAsync(coef)"))
                            return;
                    }
                    if (need_rep) {
                        const uint8_t* src_kv = op_[cut]->comp_kv_ptr(in_rep_il);
                        const uint8_t* src_ik = op_[cut]->comp_ik_ptr(in_rep_il);
                        uint8_t* dst_kv = op_[card]->comp_kv_ptr(in_rep_il);
                        uint8_t* dst_ik = op_[card]->comp_ik_ptr(in_rep_il);
                        const int32_t* src_cand = op_[cut]->batch_cand_ids();
                        const int32_t* src_cand_n = op_[cut]->batch_cand_n();
                        int32_t* dst_cand = op_[card]->batch_cand_ids();
                        int32_t* dst_cand_n = op_[card]->batch_cand_n();
                        if (!src_kv || !src_ik || !dst_kv || !dst_ik ||
                            (msg.rep_tf > 0 && (!src_cand || !src_cand_n || !dst_cand || !dst_cand_n))) {
                            report_error("deepseek41: missing L" + std::to_string(in_rep_il) +
                                         " buffers for pipelined KV replication");
                            return;
                        }
                        if (!cuda_err(cudaMemcpyPeerAsync(dst_kv + kv_off, dev_[card], src_kv + kv_off, dev_[cut],
                                                          kv_bytes, st),
                                      "cudaMemcpyPeerAsync(comp_kv)") ||
                            !cuda_err(cudaMemcpyPeerAsync(dst_ik + ik_off, dev_[card], src_ik + ik_off, dev_[cut],
                                                          ik_bytes, st),
                                      "cudaMemcpyPeerAsync(comp_ik)"))
                            return;
                        if (msg.rep_tf > 0) {
                            if (!cuda_err(cudaMemcpyPeerAsync(dst_cand, dev_[card], src_cand, dev_[cut], cand_bytes, st),
                                          "cudaMemcpyPeerAsync(cand)") ||
                                !cuda_err(cudaMemcpyPeerAsync(dst_cand_n, dev_[card], src_cand_n, dev_[cut],
                                                              cand_n_bytes, st),
                                          "cudaMemcpyPeerAsync(cand_n)"))
                                return;
                        }
                    }
                } else {
                    if (msg.rows > 0) {
                        if (!cuda_err(cudaMemcpyAsync(cd.x + x_off, h_x_[cut], xb, cudaMemcpyHostToDevice, st),
                                      "cudaMemcpyAsync(h_x H2D)") ||
                            !cuda_err(cudaMemcpyAsync(cb + c_off, h_c_[cut], czb, cudaMemcpyHostToDevice, st),
                                      "cudaMemcpyAsync(h_c H2D)"))
                            return;
                    }
                    if (need_rep) {
                        PrefillRepHost& rh = rep_host_[cut];
                        uint8_t* dst_kv = op_[card]->comp_kv_ptr(in_rep_il);
                        uint8_t* dst_ik = op_[card]->comp_ik_ptr(in_rep_il);
                        int32_t* dst_cand = op_[card]->batch_cand_ids();
                        int32_t* dst_cand_n = op_[card]->batch_cand_n();
                        if (!dst_kv || !dst_ik || !rh.h_kv || !rh.h_ik ||
                            (msg.rep_tf > 0 && (!dst_cand || !dst_cand_n || !rh.h_cand || !rh.h_cand_n))) {
                            report_error("deepseek41: missing L" + std::to_string(in_rep_il) +
                                         " host-staged buffers for pipelined KV replication");
                            return;
                        }
                        if (!cuda_err(cudaMemcpyAsync(dst_kv + kv_off, rh.h_kv, kv_bytes, cudaMemcpyHostToDevice, st),
                                      "cudaMemcpyAsync(rep_kv H2D)") ||
                            !cuda_err(cudaMemcpyAsync(dst_ik + ik_off, rh.h_ik, ik_bytes, cudaMemcpyHostToDevice, st),
                                      "cudaMemcpyAsync(rep_ik H2D)"))
                            return;
                        if (msg.rep_tf > 0) {
                            if (!cuda_err(cudaMemcpyAsync(dst_cand, rh.h_cand, cand_bytes, cudaMemcpyHostToDevice, st),
                                          "cudaMemcpyAsync(rep_cand H2D)") ||
                                !cuda_err(cudaMemcpyAsync(dst_cand_n, rh.h_cand_n, cand_n_bytes,
                                                          cudaMemcpyHostToDevice, st),
                                          "cudaMemcpyAsync(rep_cand_n H2D)"))
                                return;
                        }
                    }
                }
                if (!cuda_err(cudaEventRecord(ev_consumed_[cut], st), "cudaEventRecord(ev_consumed)")) return;
                links[(size_t) cut].ack_consumed();
                pre_prev = cb;
            }

            if (sp.run_stage) {
                if (cd.ffn) {
                    const int lo = m_.tier_lo(card);
                    const int hi = std::min(sp.n_ffn, lo + m_.tier_layers(card));
                    if (lo < hi) {
                        std::vector<int> layer_tokens((size_t) (hi - lo));
                        for (int il = lo; il < hi; ++il)
                            layer_tokens[(size_t) (il - lo)] = T - (yl > 0 && il >= yl ? sp.cut : 0);
                        cd.ffn->chunk_layers(layer_tokens);
                    }
                }

                std::vector<uint8_t> staged(en.layers.size(), 0);
                bool held = false;
                auto stage_one = [&](size_t k) -> bool {
                    if (!stage_engram(k, card, T, en, n_cols, eng_cur, et, local_err)) {
                        report_error(local_err);
                        return false;
                    }
                    staged[k] = 1;
                    prev_eng_staged = true;
                    return true;
                };
                auto stage_ahead = [&](int il) -> bool {
                    if (held) return true;
                    for (size_t k : mine_eng) {
                        if (staged[k] || en.layers[k] >= sp.il_hi) continue;
                        if (en.layers[k] == il) return true;
                        if (!m_.engram_reader().ready(eng_cur.tickets[k])) return true;
                        if (!stage_one(k)) return false;
                        held = true;
                        return true;
                    }
                    return true;
                };

                const bool do_tap = (ci + 1 == M) && (sp.n_run == g_.n_layers);
                for (int il = sp.il_lo; il < sp.il_hi; ++il) {
                    if (abort_flag.load(std::memory_order_acquire)) break;
                    if (stop && stop()) {
                        report_stop();
                        break;
                    }
                    if (!stage_ahead(il)) return;
                    for (size_t k : mine_eng) {
                        if (en.layers[k] != il) continue;
                        if (!staged[k] && !stage_one(k)) return;
                        if (!apply_engram_layer(il, k, card, T, n_cols, /*record_wait=*/false, local_err)) {
                            report_error(local_err);
                            return;
                        }
                        held = false;
                        if (!stage_ahead(il)) return;
                    }
                    if (!run_layer(il, card, cpos0, T, sp.cut, yl, sp.n_ffn, ctok, /*is_embd=*/false, do_tap,
                                   /*record_events=*/false, /*replicate_kv=*/false, pre_prev, hca, ra, local_err)) {
                        report_error(local_err);
                        return;
                    }
                    if (live && total_layer_work > 0) {
                        const int64_t done = layers_done.fetch_add(1, std::memory_order_relaxed) + 1;
                        const int est = std::min(n - 1, (int) ((int64_t) n * done / total_layer_work));
                        std::lock_guard<std::mutex> lk(live_mu);
                        if (est > live_max) {
                            live_max = est;
                            live(est);
                        }
                    }
                }
            }

            if (abort_flag.load(std::memory_order_acquire)) break;

            if (card + 1 < nc_) {
                PipeMsg out_msg;
                out_msg.chunk_idx = ci;
                out_msg.chunk_pos0 = cpos0;
                out_msg.T = T;
                out_msg.r0 = sp.out_r0;
                out_msg.rows = sp.out_rows;
                out_msg.rep_tf = sp.rep_tf;

                if (p2p_out) {
                    if (!cuda_err(cudaEventRecord(ev_link_[card], st), "cudaEventRecord(ev_link)")) return;
                    if (!links[(size_t) card].send_and_wait_consumed(out_msg)) break;
                    if (!cuda_err(cudaStreamWaitEvent(st, ev_consumed_[card], 0), "cudaStreamWaitEvent(ev_consumed)"))
                        return;
                } else {
                    if (prev_non_p2p_sent) {
                        core::OnDevice dst_here(dev_[card + 1]);
                        if (!cuda_err(cudaEventSynchronize(ev_consumed_[card]), "cudaEventSynchronize(ev_consumed)"))
                            return;
                    }
                    const int pf = (stage_hi - 1) & 1;
                    const size_t x_off = (size_t) out_msg.r0 * kHcMult * n_embd;
                    const size_t c_off = (size_t) out_msg.r0 * kHcCoef;
                    const size_t xb = (size_t) out_msg.rows * kHcMult * n_embd * sizeof(float);
                    const size_t czb = (size_t) out_msg.rows * kHcCoef * sizeof(float);
                    if (out_msg.rows > 0) {
                        if (!cuda_err(cudaMemcpyAsync(h_x_[card], cd.x + x_off, xb, cudaMemcpyDeviceToHost, st),
                                      "cudaMemcpyAsync(h_x D2H)") ||
                            !cuda_err(cudaMemcpyAsync(h_c_[card], cd.coef_f[pf] + c_off, czb, cudaMemcpyDeviceToHost, st),
                                      "cudaMemcpyAsync(h_c D2H)"))
                            return;
                    }
                    const bool need_rep = next_rep_il >= 0 && g_.compress_ratio[(size_t) next_rep_il] == 1;
                    if (need_rep) {
                        PrefillRepHost& rh = rep_host_[card];
                        if (!rh.ensure((size_t) cap_, lat_b, idx_b)) {
                            report_error("out of pinned memory for pipelined L20 KV replication");
                            return;
                        }
                        const uint8_t* src_kv = op_[card]->comp_kv_ptr(next_rep_il);
                        const uint8_t* src_ik = op_[card]->comp_ik_ptr(next_rep_il);
                        const int32_t* src_cand = op_[card]->batch_cand_ids();
                        const int32_t* src_cand_n = op_[card]->batch_cand_n();
                        if (!src_kv || !src_ik || (out_msg.rep_tf > 0 && (!src_cand || !src_cand_n))) {
                            report_error("deepseek41: missing L" + std::to_string(next_rep_il) +
                                         " source buffers for pipelined KV replication");
                            return;
                        }
                        const size_t kv_off = (size_t) cpos0 * lat_b;
                        const size_t kv_bytes = (size_t) T * lat_b;
                        const size_t ik_off = (size_t) cpos0 * idx_b;
                        const size_t ik_bytes = (size_t) T * idx_b;
                        if (!cuda_err(cudaMemcpyAsync(rh.h_kv, src_kv + kv_off, kv_bytes, cudaMemcpyDeviceToHost, st),
                                      "cudaMemcpyAsync(rep_kv D2H)") ||
                            !cuda_err(cudaMemcpyAsync(rh.h_ik, src_ik + ik_off, ik_bytes, cudaMemcpyDeviceToHost, st),
                                      "cudaMemcpyAsync(rep_ik D2H)"))
                            return;
                        if (out_msg.rep_tf > 0) {
                            const size_t cb = (size_t) out_msg.rep_tf * kMaxCandBlocks * sizeof(int32_t);
                            const size_t cnb = (size_t) out_msg.rep_tf * sizeof(int32_t);
                            if (!cuda_err(cudaMemcpyAsync(rh.h_cand, src_cand, cb, cudaMemcpyDeviceToHost, st),
                                          "cudaMemcpyAsync(rep_cand D2H)") ||
                                !cuda_err(cudaMemcpyAsync(rh.h_cand_n, src_cand_n, cnb, cudaMemcpyDeviceToHost, st),
                                          "cudaMemcpyAsync(rep_cand_n D2H)"))
                                return;
                        }
                    }
                    if (!cuda_err(cudaStreamSynchronize(st), "cudaStreamSynchronize(handoff_out)")) return;
                    if (!links[(size_t) card].send_and_wait_consumed(out_msg)) break;
                    prev_non_p2p_sent = true;
                }
            } else {
                // Final stage runs on the calling thread; defer final progress(n) until stream sync and chunk_done succeed.
                if (progress && ci + 1 < M) {
                    std::lock_guard<std::mutex> lk(live_mu);
                    progress(off + T);
                }
            }
        }
        if (card + 1 < nc_) links[(size_t) card].close();
    };

    // Launch upstream stages 0 .. nc_-2 on worker threads and run the final stage nc_-1 on the calling thread.
    std::vector<std::thread> workers;
    workers.reserve((size_t) (nc_ - 1));
    for (int c = 0; c + 1 < nc_; ++c) workers.emplace_back([&, c] { run_stage(c); });
    run_stage(nc_ - 1);
    for (std::thread& th : workers)
        if (th.joinable()) th.join();

    const bool had_err = !first_err.empty();
    const bool had_stop = stopped_flag.load(std::memory_order_acquire);
    if (had_err || had_stop) {
        abort_cards();
        cancel_ahead();
        if (had_err) {
            err = first_err;
            return false;
        }
        stopped_ = true;
        basalt::log::info("basalt deepseek41", "prefill pipeline of %d tokens stopped", n);
        return true;
    }

    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        if (cudaError_t e = cudaStreamSynchronize(st_[c]); e != cudaSuccess) {
            abort_cards();
            cancel_ahead();
            err = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(e);
            return false;
        }
    }

    const auto& last_c = plan.chunks.back();
    const prefillp::StageChunkPlan last_sp =
        prefillp::plan_stage_chunk(pos0 + last_c.off, last_c.len, cut_, yl, g_.n_layers, 0, g_.n_layers,
                                   /*dump_empty=*/true);
    if (chunk_done && last_sp.n_run == g_.n_layers) {
        if (!chunk_done(last_c.len, pos0 + last_c.off, err)) return false;
    }

    hist.insert(hist.end(), tokens, tokens + n);
    if (progress) progress(n);

    // Pre-issue Engram reads for the first micro-chunk of `next_tokens` so consecutive calls overlap SSD I/O.
    if (next_tokens && next_n > 0 && !en.layers.empty()) {
        const prefillp::PipelinePlan next_plan = prefillp::plan_pipeline_chunks(next_n, cap_, nc_);
        const int next_T0 = next_plan.enabled ? next_plan.chunks[0].len : prefillp::even_tail_chunk(next_n, cap_);
        EngramReads dummy;
        dummy.set = 1;
        issue_reads(ahead_, dummy, next_tokens, next_T0, pos0 + n, hist);
    }

    const double wall_ms = ms_since(t_wall0, std::chrono::steady_clock::now());
    double eng_io = 0.0, eng_dq = 0.0, eng_host = 0.0;
    for (int c = 0; c < nc_; ++c) {
        eng_io += stage_eng_timing[(size_t) c].io;
        eng_dq += stage_eng_timing[(size_t) c].dequant;
        eng_host += stage_eng_timing[(size_t) c].host;
    }
    basalt::log::info("basalt deepseek41",
                      "prefill pipeline of %d tokens (%zu chunks <=%d on %d stages): %.0f ms (%.0f tok/s), "
                      "engram %.0f ms (io %.0f, dequant %.0f, host %.0f)",
                      n, M, plan.micro_cap, nc_, wall_ms, wall_ms > 0.0 ? 1000.0 * (double) n / wall_ms : 0.0,
                      eng_io + eng_dq + eng_host, eng_io, eng_dq, eng_host);
    return true;
}

}  // namespace basalt::models::deepseek41::prefill_detail
