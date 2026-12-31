// src/models/deepseek41/prefill.cpp - the DeepSeek-V4.1 layer loop over a chunk of prompt tokens.
//
// Same per-layer sequence as the single-token loop (session_step.cpp), with every elementwise, mixing, norm, router and
// Engram step taken over T tokens at once. Attention and the experts go through the LayerOps batch entries, which
// keep the causal order inside the chunk. With gpu-mode split the layers divide over two cards: a layer and its
// buffers stand on the card that runs it, and the chunk crosses the cut through staging the hand-off orders around.
#include "models/deepseek41/prefill_internal.hpp"

namespace basalt::models::deepseek41 {

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

namespace prefill_detail {

PrefillImpl::PrefillImpl(DsModel& m, LayerOps* const* ops, void* const* stream, int n_cards, int cap)
    : m_(m), g_(m.geo()), cap_(cap) {
    nc_ = std::clamp(n_cards, 1, kMaxSplitCards);
    for (int c = 0; c < nc_; ++c) {
        op_[c] = ops[c];
        st_[c] = (cudaStream_t) stream[c];
        dev_[c] = m_.card_device(c);
    }
}

PrefillImpl::~PrefillImpl() {
    detach();
    for (int il = 0; il < g_.n_layers && (size_t) il * 3 + 2 < ev_.size(); ++il) {
        core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
        for (int q = 0; q < 3; ++q)
            if (ev_[(size_t) il * 3 + q]) cudaEventDestroy(ev_[(size_t) il * 3 + q]);
    }
    if (!ev_.empty() && ev_.back()) {
        core::OnDevice here(dev_[0]);
        cudaEventDestroy(ev_.back());
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        cd_[c].release_gpu();
        if (rep_ev_[c]) cudaEventDestroy(rep_ev_[c]);
    }
    for (int k = 0; k + 1 < nc_; ++k) {
        if (ev_link_[k]) {
            core::OnDevice here(dev_[k]);
            cudaEventDestroy(ev_link_[k]);
        }
        if (ev_in_[k]) {
            core::OnDevice here(dev_[k + 1]);
            cudaEventDestroy(ev_in_[k]);
        }
        if (ev_consumed_[k]) {
            core::OnDevice here(dev_[k + 1]);
            cudaEventDestroy(ev_consumed_[k]);
        }
        if (h_x_[k]) cudaFreeHost(h_x_[k]);
        if (h_c_[k]) cudaFreeHost(h_c_[k]);
    }
}

bool PrefillImpl::init(std::string& err) {
    const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
    const size_t cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
    dump_dir_ = m_.diag_dump();
    for (int a = 0; a < nc_; ++a) {
        for (int b = 0; b < nc_; ++b) {
            if (a == b || dev_[a] == dev_[b]) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, dev_[a], dev_[b]);
            peer_mat_[a][b] = can != 0;
        }
    }
    for (int k = 0; k + 1 < nc_; ++k) {
        peer_[k] = peer_mat_[k][k + 1];
        if (!peer_[k] && dev_[k] != dev_[k + 1]) {
            if (cudaMallocHost((void**) &h_x_[k], C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                cudaMallocHost((void**) &h_c_[k], C * kHcCoef * sizeof(float)) != cudaSuccess) {
                err = "out of pinned memory for the split hand-off";
                return false;
            }
        }
    }
    const size_t q8 = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), 8), 1 << 16);
    host_ = &m_.prompt_host();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        Card& cd = cd_[c];
        cd.ffn = make_prefill_ffn(m_, *op_[c], cap_, err, nc_ > 1 ? c : 0);
        if (!cd.ffn) return false;
        if (!op_[c]->expert_tier(err)) return false;   // the FFN has it open by now
        cd.batch_open = op_[c]->open_batch(cap_, err);
        if (!cd.batch_open) return false;
        auto buf = [&](auto*& p, size_t count) {
            void* v = nullptr;
            if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
            cd.allocs.push_back(v);
            p = (std::remove_reference_t<decltype(p)>) v;
            return true;
        };
        // Alias buffers with strictly disjoint single-stream layer lifetimes (19*C*n -> 11*C*n):
        // - kv_dev [5*C*n] is live only in Engram (before attention); x2 [4*C*n] and attn/moe [C*n] live strictly after it.
        // - attn dies at attention hc_post before moe is written by routed FFN.
        // - cur dies at ffn hc_pre_rms_norm before sh is written by shared FFN.
        // - normed dies after shared+routed FFN read it, before sum = moe + sh is written (add keeps 3 disjoint pointers).
        bool ok = buf(cd.x, C * 4 * n) && buf(cd.kv_dev, C * 5 * n) && buf(cd.cur, C * n) && buf(cd.normed, C * n) &&
                  buf(cd.coef_a, C * kHcCoef) && buf(cd.coef_f[0], C * kHcCoef) && buf(cd.coef_f[1], C * kHcCoef) &&
                  buf(cd.hc_ws, hc_mixes_workspace_floats(cap_)) && buf(cd.rlogits, C * (size_t) g_.n_expert) &&
                  buf(cd.rw, C * 8) && buf(cd.ids, C * 8) &&
                  buf(cd.q8, q8) && buf(cd.rows_all, C * (cols ? cols : 1));
        if (ok) {
            cd.x2 = cd.kv_dev;
            cd.attn = cd.kv_dev + C * 4 * n;
            cd.moe = cd.attn;
            cd.sh = cd.cur;
            cd.sum = cd.normed;
            ok = cudaMemset(cd.hc_ws, 0, kernels::kHc8CounterBytes) == cudaSuccess;
        }
        if (!ok || cudaStreamCreateWithFlags(&cd.stage_st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreate(&cd.stage_host[0]) != cudaSuccess || cudaEventCreate(&cd.stage_host[1]) != cudaSuccess ||
            cudaEventCreate(&cd.stage_ready) != cudaSuccess || cudaEventCreate(&cd.stage_free) != cudaSuccess) {
            err = ok ? "cannot create the Engram staging stream" : "out of device memory for the prefill buffers";
            return false;
        }
        // the host slots and rows_all start out free
        cudaEventRecord(cd.stage_host[0], cd.stage_st);
        cudaEventRecord(cd.stage_host[1], cd.stage_st);
        cudaEventRecord(cd.stage_free, st_[c]);
        const EngramInfo& en0 = m_.pack().engram;
        if (!en0.layers.empty()) {
            cd.stage_raw_bytes = (size_t) cap_ * (size_t) en0.hash.n_cols() * en0.row_bytes;
            if (cudaMalloc((void**) &cd.stage_raw, cd.stage_raw_bytes) != cudaSuccess) {
                err = "out of device memory for the Engram rows";
                return false;
            }
        }
        cd.wait_ev.assign(m_.pack().engram.layers.size() * 2, nullptr);
        for (cudaEvent_t& e : cd.wait_ev)
            if (cudaEventCreate(&e) != cudaSuccess) {
                err = "cannot create a CUDA event";
                return false;
            }
    }
    ev_.assign((size_t) g_.n_layers * 3 + 1, nullptr);
    for (int il = 0; il < g_.n_layers; ++il) {
        core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
        for (int q = 0; q < 3; ++q)
            if (cudaEventCreate(&ev_[(size_t) il * 3 + q]) != cudaSuccess) {
                err = "deepseek41: cannot create prefill timing events";
                return false;
            }
    }
    {
        core::OnDevice here(dev_[0]);
        if (cudaEventCreate(&ev_.back()) != cudaSuccess) {
            err = "deepseek41: cannot create prefill timing events";
            return false;
        }
    }
    for (int k = 0; k + 1 < nc_; ++k) {
        {
            core::OnDevice here(dev_[k]);
            if (cudaEventCreate(&ev_link_[k]) != cudaSuccess) ev_link_[k] = nullptr;
        }
        {
            core::OnDevice here(dev_[k + 1]);
            if (cudaEventCreate(&ev_in_[k]) != cudaSuccess) ev_in_[k] = nullptr;
            if (cudaEventCreateWithFlags(&ev_consumed_[k], cudaEventDisableTiming) != cudaSuccess)
                ev_consumed_[k] = nullptr;
        }
        if (!ev_link_[k] || !ev_in_[k] || !ev_consumed_[k]) {
            err = "cannot create a CUDA event";
            return false;
        }
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        if (cudaEventCreateWithFlags(&rep_ev_[c], cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create a CUDA event";
            return false;
        }
    }
    return true;
}

bool PrefillImpl::run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
                      std::string& err, const int32_t* next_tokens, int next_n) {
    const int yl = skip_layer();
    cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
    left_rows_ = cut_ > pos0;
    return run_rows(tokens, nullptr, n, pos0, hist, err, next_tokens, next_n);
}

bool PrefillImpl::run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err) {
    cancel_ahead();
    cut_ = 0;
    left_rows_ = false;
    return run_rows(nullptr, rows, n, pos0, hist, err);
}

void PrefillImpl::cancel_ahead() {
    finish_reads(ahead_);
    ahead_ = EngramReads{};
}

void PrefillImpl::open_split_shares(int total_tokens) {
    std::array<PrefillFfn*, kMaxSplitCards> ffns{};
    for (int c = 0; c < nc_; ++c) ffns[(size_t) c] = cd_[c].ffn.get();
    split_shares_.open(m_, nc_, cap_, total_tokens, dev_, peer_mat_, op_, ffns);
}

void PrefillImpl::close_split_shares() {
    if (!split_shares_.any_open(nc_)) return;
    sync_streams();
    std::array<PrefillFfn*, kMaxSplitCards> ffns{};
    for (int c = 0; c < nc_; ++c) ffns[(size_t) c] = cd_[c].ffn.get();
    split_shares_.close(nc_, ffns);
}

void PrefillImpl::detach() {
    sync_streams();
    close_split_shares();
    cancel_ahead();
    progress = {};
    live = {};
    stop = {};
    layer_tap = {};
    chunk_done = {};
    cut_ = 0;
    left_rows_ = false;
    stopped_ = false;
    err_.clear();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);
        if (cd_[c].ffn) cd_[c].ffn->detach();
        if (cd_[c].batch_open && op_[c]) op_[c]->close_batch();
        cd_[c].batch_open = false;
        op_[c] = nullptr;
        st_[c] = nullptr;
    }
}

bool PrefillImpl::rebind(LayerOps* const* ops, void* const* stream, int n_cards, std::string& err) {
    if (!ops || !stream || n_cards != nc_) {
        err = "deepseek41: prefill rebind card count mismatch";
        return false;
    }
    bool same = true;
    for (int c = 0; c < nc_; ++c) {
        if (!ops[c] || !stream[c]) {
            err = "deepseek41: null ops or stream in prefill rebind";
            return false;
        }
        if (op_[c] != ops[c] || st_[c] != (cudaStream_t) stream[c] || !cd_[c].batch_open) same = false;
    }
    if (same) return true;
    detach();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        op_[c] = ops[c];
        st_[c] = (cudaStream_t) stream[c];
        if (cd_[c].ffn && !cd_[c].ffn->rebind(*op_[c], err)) {
            detach();
            return false;
        }
        cd_[c].batch_open = op_[c]->open_batch(cap_, err);
        if (!cd_[c].batch_open) {
            detach();
            return false;
        }
        if (cd_[c].stage_free) cudaEventRecord(cd_[c].stage_free, st_[c]);
    }
    return true;
}

int PrefillImpl::skip_layer() const {
    if (!m_.tiers().prompt_skip) return -1;
    int yl = -1;
    for (int il = 0; il < g_.n_layers && yl < 0; ++il)
        if (g_.compress_ratio[(size_t) il] == 1) yl = il;
    if (yl <= 0) return -1;
    for (int il = yl; il < g_.n_layers; ++il)
        if (g_.compress_ratio[(size_t) il] != 1) return -1;
    for (int l : m_.pack().engram.layers)
        if (l >= yl) return -1;
    return yl;
}

bool PrefillImpl::run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist,
                           std::string& err, const int32_t* next_tokens, int next_n) {
    if (!embd && tokens && can_pipeline(n))
        return run_pipelined(tokens, n, pos0, hist, err, next_tokens, next_n);
    stopped_ = false;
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
    const prefillp::ChunkRunResult res = prefillp::run_chunks(
        n, cap_,
        [&](int off, int T) -> prefillp::ChunkStatus {
            err_.clear();
            const int rem = n - off - T;
            const int32_t* next_ptr = nullptr;
            int next_T = 0;
            if (tokens) {
                if (rem > 0) {
                    next_ptr = tokens + off + T;
                    next_T = std::min(cap_, rem);
                } else if (next_tokens && next_n > 0) {
                    next_ptr = next_tokens;
                    next_T = std::min(cap_, next_n);
                }
            }
            bool chunk_stopped = false;
            if (!chunk(tokens ? tokens + off : nullptr, embd ? embd + (size_t) off * g_.n_embd : nullptr, T,
                       pos0 + off, off, hist, next_ptr, next_T, chunk_stopped))
                return prefillp::ChunkStatus::Error;
            return chunk_stopped ? prefillp::ChunkStatus::Stopped : prefillp::ChunkStatus::Done;
        },
        stop, progress, [&] { abort_cards(); }, [&] { cancel_ahead(); });
    stopped_ = res.stopped;
    if (!res.ok) err = err_.empty() ? "deepseek41: prefill failed" : err_;
    return res.ok;
}

void PrefillImpl::issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
                              const std::vector<int32_t>& hist) {
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    finish_reads(r);
    r.pos0 = pos0;
    r.T = T;
    r.hash = prefillp::engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
    r.set = other.set == 0 ? 1 : 0;
    r.tickets.assign(en.layers.size(), {});
    r.open.assign(en.layers.size(), 1);
    int32_t prev[8] = {0};
    const int np = en.hash.n_gram - 1;
    for (int j = 0; j < np; ++j) {
        const int64_t q = pos0 - np + j;
        prev[j] = q >= 0 ? hist[(size_t) q] : 0;
    }
    for (size_t k = 0; k < en.layers.size(); ++k) {
        std::vector<int32_t> ids((size_t) T * n_cols);
        engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
        std::vector<uint32_t> rows(ids.begin(), ids.end());
        r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
    }
}

void PrefillImpl::finish_reads(EngramReads& r) {
    std::string ignored;
    for (size_t k = 0; k < r.open.size(); ++k)
        if (r.open[k]) m_.engram_reader().collect(r.tickets[k], ignored);
    r.open.clear();
}

bool PrefillImpl::stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur,
                               EngramTiming& t, std::string& err) {
    auto cuda_fail = [&](cudaError_t e, const char* what) -> bool {
        err = std::string(what) + ": " + cudaGetErrorString(e);
        return false;
    };
    Card& cd = cd_[(size_t) card];
    core::OnDevice here(dev_[(size_t) card]);
    const size_t nr = (size_t) T * (size_t) n_cols;
    const size_t piece = (size_t) (prefillp::kEngramRows / 2) * (size_t) n_cols;
    float* const base = host_->engram_rows;
    cur.open[k] = 0;
    const auto io0 = std::chrono::steady_clock::now();
    if (!m_.engram_reader().collect(cur.tickets[k], err)) return false;
    t.io += ms_since(io0, std::chrono::steady_clock::now());
    const size_t raw_bytes = nr * en.row_bytes;
    if (cudaError_t e = cudaStreamWaitEvent(cd.stage_st, cd.stage_free, 0); e != cudaSuccess)
        return cuda_fail(e, "cudaStreamWaitEvent(cd.stage_st, cd.stage_free, 0)");
    if (nr > 0 && en.row_values == 256 && raw_bytes <= cd.stage_raw_bytes) {
        if (en.type == kEngramMxfp8 && en.row_bytes == engram_row_bytes(kEngramMxfp8, 256)) {
            if (cudaError_t e = cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st);
                e != cudaSuccess)
                return cuda_fail(e, "cudaMemcpyAsync(cd.stage_raw)");
            engram_dequant_mxfp8_f32(cd.stage_raw, (int64_t) nr * 8, cd.rows_all, cd.stage_st);
            if (cudaError_t e = cudaEventRecord(cd.stage_ready, cd.stage_st); e != cudaSuccess)
                return cuda_fail(e, "cudaEventRecord(cd.stage_ready)");
            return true;
        }
        if (en.row_bytes == kernels::iq_row_bytes(en.type, 256) && kernels::embed_type_supported(en.type)) {
            if (cudaError_t e = cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st);
                e != cudaSuccess)
                return cuda_fail(e, "cudaMemcpyAsync(cd.stage_raw)");
            kernels::iq_dequant_f32(en.type, cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
            if (cudaError_t e = cudaEventRecord(cd.stage_ready, cd.stage_st); e != cudaSuccess)
                return cuda_fail(e, "cudaEventRecord(cd.stage_ready)");
            return true;
        }
    }
    // Fallback CPU dequant shares host_->engram_rows across cards: serialize across concurrent pipeline stages.
    std::lock_guard<std::mutex> host_lk(engram_host_mu_);
    for (size_t p0 = 0, q = 0; p0 < nr; p0 += piece, ++q) {
        const size_t np = std::min(piece, nr - p0);
        float* const rows_f = base + (q & 1) * piece * 256;
        const auto slot0 = std::chrono::steady_clock::now();
        if (cudaError_t e = cudaEventSynchronize(cd.stage_host[q & 1]); e != cudaSuccess)
            return cuda_fail(e, "cudaEventSynchronize(cd.stage_host)");
        auto dequant = [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r)
                engram_row_f32(en.type, en.row_values, raw(cur, k) + (p0 + r) * en.row_bytes, rows_f + r * 256);
        };
        const auto dq0 = std::chrono::steady_clock::now();
        {
            std::vector<std::thread> th;
            const size_t step = np / kEngramThreads + 1;
            for (size_t r0 = step; r0 < np; r0 += step) th.emplace_back(dequant, r0, std::min(np, r0 + step));
            dequant(0, std::min(np, step));
            for (std::thread& th0 : th) th0.join();
        }
        const auto dq1 = std::chrono::steady_clock::now();
        t.dequant += ms_since(dq0, dq1);
        if (cudaError_t e = cudaMemcpyAsync(cd.rows_all + p0 * 256, rows_f, np * 256 * sizeof(float),
                                            cudaMemcpyHostToDevice, cd.stage_st);
            e != cudaSuccess)
            return cuda_fail(e, "cudaMemcpyAsync(cd.rows_all)");
        if (cudaError_t e = cudaEventRecord(cd.stage_host[q & 1], cd.stage_st); e != cudaSuccess)
            return cuda_fail(e, "cudaEventRecord(cd.stage_host)");
        t.host += ms_since(slot0, std::chrono::steady_clock::now()) - ms_since(dq0, dq1);
    }
    if (cudaError_t e = cudaStreamSynchronize(cd.stage_st); e != cudaSuccess)
        return cuda_fail(e, "cudaStreamSynchronize(cd.stage_st)");
    if (cudaError_t e = cudaEventRecord(cd.stage_ready, cd.stage_st); e != cudaSuccess)
        return cuda_fail(e, "cudaEventRecord(cd.stage_ready)");
    return true;
}

bool PrefillImpl::apply_engram_layer(int il, size_t k, int card, int T, int n_cols, bool record_wait,
                                     std::string& err) {
    const size_t n = (size_t) g_.n_embd;
    Card& cd = cd_[(size_t) card];
    cudaStream_t st = st_[(size_t) card];
    if (record_wait) cudaEventRecord(cd.wait_ev[2 * k], st);
    if (cudaError_t e = cudaStreamWaitEvent(st, cd.stage_ready, 0); e != cudaSuccess) {
        err = std::string("cudaStreamWaitEvent(st, cd.stage_ready): ") + cudaGetErrorString(e);
        return false;
    }
    if (record_wait) cudaEventRecord(cd.wait_ev[2 * k + 1], st);
    const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
    const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
    if (!kvw || !gw) {
        err = "layer " + std::to_string(il) + " has no Engram tensors";
        return false;
    }
    const int in = n_cols * 256;
    if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T, cd.kv_dev, st)))
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nc = std::min(8, T - t0);
            dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in, (int) (5 * n),
                      nc, st);
        }
    EngramArgs ea;
    ea.n_embd = (int) n;
    engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, T, ea, cd.x, st);
    if (cudaError_t e = cudaEventRecord(cd.stage_free, st); e != cudaSuccess) {
        err = std::string("cudaEventRecord(cd.stage_free): ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool PrefillImpl::run_layer(int il, int card, int64_t pos0, int T, int cut, int yl, int n_ffn, const int32_t* tokens,
                            bool is_embd, bool do_tap, bool record_events, bool replicate_kv, float*& pre_prev,
                            const HcArgs& hca, const RouterArgs& ra, std::string& err) {
    const size_t n = (size_t) g_.n_embd;
    const int K = g_.n_used;
    Card& cd = cd_[(size_t) card];
    cudaStream_t st = st_[(size_t) card];
    const int r0 = yl > 0 && il > yl ? cut : 0;
    const int r1 = yl > 0 && il >= yl ? cut : 0;
    const int Ta = T - r0, Tf = T - r1;
    if (do_tap && layer_tap) layer_tap(il, cd.x + (size_t) r0 * 4 * n, Ta, st);
    run_hc_mixes_prompt(cd.x + (size_t) r0 * 4 * n, il, "hc_attn_fn.weight", "hc_attn_scale.weight",
                        "hc_attn_base.weight", Ta, hca, cd, cd.coef_a + (size_t) r0 * kHcCoef, st);
    if (pre_prev) {
        hc_pre_rms_norm(cd.x + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef,
                        wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps, cd.cur + (size_t) r0 * n,
                        cd.normed + (size_t) r0 * n, st);
    } else {
        hc_pre_first(cd, T, n, st);
        rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
    }
    if (record_events) cudaEventRecord(ev_[(size_t) il * 3], st);
    if (il == yl && cut > 0 && !op_[card]->compress_batch(il, pos0, cut, cd.normed, st, err)) return false;
    if (Tf > 0 && !op_[card]->attention_batch(il, pos0 + r1, Tf, tokens + r1, cd.normed + (size_t) r1 * n,
                                              cd.attn + (size_t) r1 * n, (int) n, st, err))
        return false;
    if (record_events) cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
    if (replicate_kv && !replicate_kv_after(card, il, pos0, T, Tf)) {
        err = err_;
        return false;
    }
    if (Tf > 0 && il < n_ffn) {
        dump_rows("attn_out", il, pos0 + r1, Tf, cd.attn + (size_t) r1 * n, n, card);
        float* coef_f = cd.coef_f[il & 1];
        hc_post_pre_rms_norm(cd.attn + (size_t) r1 * n, cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef,
                             kHcCoef, wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps, cd.x2 + (size_t) r1 * 4 * n,
                             cd.cur + (size_t) r1 * n, cd.normed + (size_t) r1 * n, st);
        run_hc_mixes_prompt(cd.x2 + (size_t) r1 * 4 * n, il, "hc_ffn_fn.weight", "hc_ffn_scale.weight",
                            "hc_ffn_base.weight", Tf, hca, cd, coef_f + (size_t) r1 * kHcCoef, st);
        const float* bias = is_embd ? wf(il, "exp_probs_b_vl.bias") : nullptr;
        if (!bias) bias = wf(il, "exp_probs_b.bias");
        const float* nx = cd.normed + (size_t) r1 * n;
        run_router(il, nx, bias, Tf, ra, cd, st);
        if (cd.ffn) {
            cd.ffn->prepare_routed(il, Tf, cd.ids, st, nx);
            if (!cd.ffn->shared(il, Tf, nx, cd.sh, st, err)) return false;
            if (!cd.ffn->routed(il, Tf, nx, cd.ids, cd.rw, cd.moe, st, err)) return false;
        } else {
            if (!op_[card]->routed_experts_batch(il, pos0 + r1, Tf, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err))
                return false;
            if (!op_[card]->shared_expert_batch(il, pos0 + r1, Tf, nx, cd.sh, (int) n, st, err)) return false;
        }
        dump_rows("ffn_moe_out", il, pos0 + r1, Tf, cd.moe, n, card);
        dump_rows("ffn_shexp", il, pos0 + r1, Tf, cd.sh, n, card);
        add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
        hc_post(cd.sum, cd.x2 + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n,
                cd.x + (size_t) r1 * 4 * n, st);
        dump_rows("l_out", il, pos0 + r1, Tf, cd.x + (size_t) r1 * 4 * n, 4 * n, card);
        pre_prev = coef_f;
    }
    if (record_events) cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
    return true;
}

void PrefillImpl::sync_streams() {
    for (int c = 0; c < nc_; ++c) {
        if (!st_[c]) continue;
        core::OnDevice here(dev_[c]);
        cudaStreamSynchronize(st_[c]);
    }
}

void PrefillImpl::abort_cards() {
    sync_streams();   // layers queued so far (and live host ticks) finish before side streams and prefetch drain
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(dev_[c]);
        if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);
        if (cd_[c].ffn) cd_[c].ffn->abort_chunk();
    }
}

bool PrefillImpl::replicate_kv_after(int src, int il, int64_t pos0, int T, int Tf) {
    if (g_.compress_ratio[(size_t) il] != 1) return true;
    bool any = false;
    for (int dst = src + 1; dst < nc_; ++dst)
        if (m_.card_replicates_kv(dst, il)) { any = true; break; }
    if (!any) return true;
    const uint64_t lat_b = ctxp::latent_row_bytes(m_.cache_format());
    const uint64_t idx_b = ctxp::index_row_bytes(m_.cache_format());
    const size_t kv_off = (size_t) pos0 * lat_b, kv_bytes = (size_t) T * lat_b;
    const size_t ik_off = (size_t) pos0 * idx_b, ik_bytes = (size_t) T * idx_b;
    const size_t cand_bytes = (size_t) Tf * kMaxCandBlocks * sizeof(int32_t);
    const size_t cand_n_bytes = (size_t) Tf * sizeof(int32_t);
    const uint8_t* src_kv = op_[src]->comp_kv_ptr(il);
    const uint8_t* src_ik = op_[src]->comp_ik_ptr(il);
    const int32_t* src_cand = op_[src]->batch_cand_ids();
    const int32_t* src_cand_n = op_[src]->batch_cand_n();
    if (!src_kv || !src_ik || (Tf > 0 && (!src_cand || !src_cand_n)))
        return fail("deepseek41: missing L" + std::to_string(il) + " KV/candidate buffers for replication");
    {
        core::OnDevice here(dev_[src]);
        DS_CUDA(cudaEventRecord(rep_ev_[src], st_[src]));
    }
    bool host_staged = false;
    for (int dst = src + 1; dst < nc_; ++dst) {
        if (!m_.card_replicates_kv(dst, il)) continue;
        std::string e;
        if (!op_[dst]->ensure_positions(pos0 + T, e)) return fail(e);
        uint8_t* dst_kv = op_[dst]->comp_kv_ptr(il);
        uint8_t* dst_ik = op_[dst]->comp_ik_ptr(il);
        int32_t* dst_cand = op_[dst]->batch_cand_ids();
        int32_t* dst_cand_n = op_[dst]->batch_cand_n();
        if (!dst_kv || !dst_ik || (Tf > 0 && (!dst_cand || !dst_cand_n)))
            return fail("deepseek41: missing replicated L" + std::to_string(il) + " buffers on card " + std::to_string(dst));
        if (peer_mat_[src][dst] || dev_[src] == dev_[dst]) {
            core::OnDevice here(dev_[dst]);
            DS_CUDA(cudaStreamWaitEvent(st_[dst], rep_ev_[src], 0));
            if (peer_mat_[src][dst]) {
                DS_CUDA(cudaMemcpyPeerAsync(dst_kv + kv_off, dev_[dst], src_kv + kv_off, dev_[src], kv_bytes, st_[dst]));
                DS_CUDA(cudaMemcpyPeerAsync(dst_ik + ik_off, dev_[dst], src_ik + ik_off, dev_[src], ik_bytes, st_[dst]));
                if (Tf > 0) {
                    DS_CUDA(cudaMemcpyPeerAsync(dst_cand, dev_[dst], src_cand, dev_[src], cand_bytes, st_[dst]));
                    DS_CUDA(cudaMemcpyPeerAsync(dst_cand_n, dev_[dst], src_cand_n, dev_[src], cand_n_bytes, st_[dst]));
                }
            } else {
                DS_CUDA(cudaMemcpyAsync(dst_kv + kv_off, src_kv + kv_off, kv_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
                DS_CUDA(cudaMemcpyAsync(dst_ik + ik_off, src_ik + ik_off, ik_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
                if (Tf > 0) {
                    DS_CUDA(cudaMemcpyAsync(dst_cand, src_cand, cand_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
                    DS_CUDA(cudaMemcpyAsync(dst_cand_n, src_cand_n, cand_n_bytes, cudaMemcpyDeviceToDevice, st_[dst]));
                }
            }
        } else {
            PrefillRepHost& rh = rep_host_[src];
            if (!rh.ensure((size_t) cap_, lat_b, idx_b))
                return fail("out of pinned memory for L20 KV replication");
            if (!host_staged) {
                core::OnDevice here(dev_[src]);
                DS_CUDA(cudaMemcpyAsync(rh.h_kv, src_kv + kv_off, kv_bytes, cudaMemcpyDeviceToHost, st_[src]));
                DS_CUDA(cudaMemcpyAsync(rh.h_ik, src_ik + ik_off, ik_bytes, cudaMemcpyDeviceToHost, st_[src]));
                if (Tf > 0) {
                    DS_CUDA(cudaMemcpyAsync(rh.h_cand, src_cand, cand_bytes, cudaMemcpyDeviceToHost, st_[src]));
                    DS_CUDA(cudaMemcpyAsync(rh.h_cand_n, src_cand_n, cand_n_bytes, cudaMemcpyDeviceToHost, st_[src]));
                }
                DS_CUDA(cudaStreamSynchronize(st_[src]));
                host_staged = true;
            }
            core::OnDevice here(dev_[dst]);
            DS_CUDA(cudaMemcpyAsync(dst_kv + kv_off, rh.h_kv, kv_bytes, cudaMemcpyHostToDevice, st_[dst]));
            DS_CUDA(cudaMemcpyAsync(dst_ik + ik_off, rh.h_ik, ik_bytes, cudaMemcpyHostToDevice, st_[dst]));
            if (Tf > 0) {
                DS_CUDA(cudaMemcpyAsync(dst_cand, rh.h_cand, cand_bytes, cudaMemcpyHostToDevice, st_[dst]));
                DS_CUDA(cudaMemcpyAsync(dst_cand_n, rh.h_cand_n, cand_n_bytes, cudaMemcpyHostToDevice, st_[dst]));
            }
        }
    }
    return true;
}

bool PrefillImpl::hand_off(int cut, int r0, int rows, float*& pre_prev) {
    const size_t n = (size_t) g_.n_embd;
    const size_t x_off = (size_t) r0 * kHcMult * n, c_off = (size_t) r0 * kHcCoef;
    const size_t xb = (size_t) rows * kHcMult * n * sizeof(float), czb = (size_t) rows * kHcCoef * sizeof(float);
    Card& a = cd_[cut];
    Card& b = cd_[cut + 1];
    const int pf = (m_.split_at(cut + 1) - 1) & 1;
    float* const ca = a.coef_f[pf];
    float* const cb = b.coef_f[pf];
    if (peer_[cut] || dev_[cut] == dev_[cut + 1]) {
        {
            core::OnDevice here(dev_[cut]);
            DS_CUDA(cudaEventRecord(ev_link_[cut], st_[cut]));
        }
        core::OnDevice here(dev_[cut + 1]);
        DS_CUDA(cudaStreamWaitEvent(st_[cut + 1], ev_link_[cut], 0));
        DS_CUDA(cudaEventRecord(ev_in_[cut], st_[cut + 1]));
        for (int q = 0; q < 2; ++q) {
            const float* src = q ? (ca + c_off) : (a.x + x_off);
            float* dst = q ? (cb + c_off) : (b.x + x_off);
            const size_t bytes = q ? czb : xb;
            if (peer_[cut])
                DS_CUDA(cudaMemcpyPeerAsync(dst, dev_[cut + 1], src, dev_[cut], bytes, st_[cut + 1]));
            else
                DS_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st_[cut + 1]));
        }
    } else {
        {
            core::OnDevice here(dev_[cut]);
            DS_CUDA(cudaMemcpyAsync(h_x_[cut], a.x + x_off, xb, cudaMemcpyDeviceToHost, st_[cut]));
            DS_CUDA(cudaMemcpyAsync(h_c_[cut], ca + c_off, czb, cudaMemcpyDeviceToHost, st_[cut]));
            DS_CUDA(cudaStreamSynchronize(st_[cut]));
        }
        core::OnDevice here(dev_[cut + 1]);
        DS_CUDA(cudaEventRecord(ev_in_[cut], st_[cut + 1]));
        DS_CUDA(cudaMemcpyAsync(b.x + x_off, h_x_[cut], xb, cudaMemcpyHostToDevice, st_[cut + 1]));
        DS_CUDA(cudaMemcpyAsync(cb + c_off, h_c_[cut], czb, cudaMemcpyHostToDevice, st_[cut + 1]));
    }
    pre_prev = cb;
    return true;
}

bool PrefillImpl::chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off,
                        std::vector<int32_t>& hist, const int32_t* next, int next_T, bool& chunk_stopped) {
    chunk_stopped = false;
    const size_t n = (size_t) g_.n_embd;
    std::string err;
    const std::vector<int32_t> dead((size_t) (embd ? T : 0), -1);
    const int32_t* tokens = embd ? dead.data() : tokens_in;
    const size_t hist_before = hist.size();
    struct HistRollback {
        std::vector<int32_t>& h;
        size_t before;
        bool commit = false;
        ~HistRollback() {
            if (!commit) h.resize(before);
        }
    } rollback{hist, hist_before, false};

    {
        core::OnDevice here(dev_[0]);
        const int rows = prefillp::kEmbedRows;
        float* const emb = host_->embed.data();
        for (int t0 = 0; t0 < T; t0 += rows) {
            const int nt = std::min(rows, T - t0);
            for (int i = 0; i < nt; ++i) {
                const int t = t0 + i;
                float* row = emb + (size_t) i * kHcMult * n;
                if (embd) std::copy(embd + (size_t) t * n, embd + (size_t) (t + 1) * n, row);
                else if (!m_.embedding_row(tokens[t], row, err)) return fail(err);
                for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
            }
            DS_CUDA(cudaMemcpyAsync(cd_[0].x + (size_t) t0 * kHcMult * n, emb,
                                    (size_t) nt * kHcMult * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]));
            DS_CUDA(cudaStreamSynchronize(st_[0]));
        }
    }
    hist.insert(hist.end(), tokens, tokens + T);

    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    EngramReads cur;
    struct Close {
        PrefillImpl* s;
        EngramReads* r;
        ~Close() { s->finish_reads(*r); }
    } close_reads{this, &cur};
    if (!en.layers.empty() && !embd) {
        const uint64_t cur_hash = prefillp::engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
        if (ahead_.pos0 == pos0 && ahead_.T == T && ahead_.hash == cur_hash) {
            cur = std::move(ahead_);
            ahead_ = EngramReads{};
        } else {
            finish_reads(ahead_);
            ahead_ = EngramReads{};
            issue_reads(cur, ahead_, tokens, T, pos0, hist);
        }
        if (next && next_T > 0) issue_reads(ahead_, cur, next, next_T, pos0 + T, hist);
    }

    const int yl = skip_layer();
    const int cut = yl > 0 && cut_ > pos0 ? (int) std::min<int64_t>(cut_ - pos0, T) : 0;
    const int n_run = cut == T ? yl + 1 : g_.n_layers;
    // Nothing reads what leaves the last layer here (the prompt's last token runs as a decode step): once its
    // attention has written the cache, the chunk is done. A dump still gets all of it.
    const int n_ffn = cut == T ? yl : g_.n_layers - (dump_dir_.empty() ? 1 : 0);
    {
        std::vector<int> layer_tokens((size_t) n_ffn);
        for (size_t il = 0; il < layer_tokens.size(); ++il) layer_tokens[il] = T - (yl > 0 && (int) il >= yl ? cut : 0);
        for (int c = 0; c < nc_; ++c) {
            const size_t lo = (size_t) m_.tier_lo(c);
            const size_t hi = std::min(layer_tokens.size(), lo + (size_t) m_.tier_layers(c));
            if (cd_[c].ffn && lo < hi)
                cd_[c].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + (ptrdiff_t) lo,
                                                          layer_tokens.begin() + (ptrdiff_t) hi));
        }
    }

    EngramTiming timing;
    const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, embd != nullptr);
    std::vector<uint8_t> staged(en.layers.size(), 0);
    const auto next_unstaged = [&]() {
        for (size_t i : eng_order)
            if (!staged[i]) return i;
        return en.layers.size();
    };
    const auto stage_one = [&](size_t k) -> bool {
        if (!stage_engram(k, m_.card_of(en.layers[k]), T, en, n_cols, cur, timing, err_)) return false;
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

    {
        core::OnDevice here(dev_[0]);
        cudaEventRecord(ev_.back(), st_[0]);
    }
    ticks_.resize((size_t) n_run);
    for (int il = 0; il < n_run; ++il) {
        if (stop && stop()) {
            chunk_stopped = true;
            basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens stopped at layer %d/%d", T, il, n_run);
            return true;
        }
        const int card = m_.card_of(il);
        core::OnDevice here(dev_[(size_t) card]);
        cudaStream_t st = st_[(size_t) card];
        const int r0 = yl > 0 && il > yl ? cut : 0;
        const int Ta = T - r0;
        if (nc_ > 1 && il > 0 && card != m_.card_of(il - 1)) {
            if (!hand_off(card - 1, r0, Ta, pre_prev)) return false;
        }
        if (!embd && !stage_ahead(il)) return false;
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il || embd) continue;
            if (!staged[k] && !stage_one(k)) return false;
            if (!apply_engram_layer(il, k, card, T, n_cols, /*record_wait=*/true, err_)) return false;
            held[card] = false;
            if (!stage_ahead(il)) return false;
        }
        if (!run_layer(il, card, pos0, T, cut, yl, n_ffn, tokens, embd != nullptr, /*do_tap=*/true,
                       /*record_events=*/true, /*replicate_kv=*/true, pre_prev, hca, ra, err))
            return fail(err);
        if (live && il + 1 < n_run) {
            ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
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
    if (chunk_done && !chunk_done(T, pos0, err)) return fail(err);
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
        char far_note[48] = "";
        if (cut > 0) std::snprintf(far_note, sizeof far_note, ", %d of them to layer %d", cut, yl);
        basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens%s: attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                     "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                     T, far_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, timing.wait, timing.io,
                     timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms, pass_ms);
    }
    rollback.commit = true;
    return true;
}

void PrefillImpl::dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) {
    if (dump_dir_.empty()) return;
    core::OnDevice here(dev_[card]);
    std::vector<float> h((size_t) T * width);
    cudaStreamSynchronize(st_[card]);
    basalt::core::device_copy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < T; ++t) {
        const std::string path = dump_dir_ + "/" + name + "." + std::to_string(layer) + "." +
                                 std::to_string(pos0 + t) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(h.data() + (size_t) t * width, sizeof(float), width, f);
            std::fclose(f);
        }
    }
}

void PrefillImpl::hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st) {
    cudaMemcpy2DAsync(cd.cur, n * sizeof(float), cd.x, 4 * n * sizeof(float), n * sizeof(float), (size_t) T,
                      cudaMemcpyDeviceToDevice, st);
}

}  // namespace prefill_detail

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err) {
    LayerOps* op[1] = { &ops };
    void* st[1] = { stream };
    auto p = std::make_unique<prefill_detail::PrefillImpl>(model, op, st, 1, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const* ops, void* const* stream, int n_cards,
                                      int max_chunk, std::string& err) {
    auto p = std::make_unique<prefill_detail::PrefillImpl>(model, ops, stream, n_cards, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
