// src/models/deepseek41/prefill.cpp - the DeepSeek-V4.1 layer loop over a chunk of prompt tokens.
//
// Same per-layer sequence as the single-token loop (session_step.cpp), with every elementwise, mixing, norm, router and
// Engram step taken over T tokens at once. Attention and the experts go through the LayerOps batch entries, which
// keep the causal order inside the chunk. With gpu-mode split the layers divide over two cards: a layer and its
// buffers stand on the card that runs it, and the chunk crosses the cut through staging the hand-off orders around.
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill.hpp"

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/prefill_split.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <type_traits>
#include <utility>

namespace basalt::models::deepseek41 {
namespace {

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

class PrefillImpl final : public Prefill {
public:
    PrefillImpl(DsModel& m, LayerOps* const* ops, void* const* stream, int n_cards, int cap)
        : m_(m), g_(m.geo()), cap_(cap) {
        nc_ = std::clamp(n_cards, 1, kMaxSplitCards);
        for (int c = 0; c < nc_; ++c) {
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            dev_[c] = m_.card_device(c);
        }
    }
    ~PrefillImpl() override {
        sync_streams();
        close_split_shares();
        finish_reads(ahead_);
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
            if (cd_[c].batch_open) op_[c]->close_batch();
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);   // a copy still landing reads rows_all
            for (void* p : cd_[c].allocs) cudaFree(p);
            for (cudaEvent_t e : cd_[c].wait_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : cd_[c].stage_host)
                if (e) cudaEventDestroy(e);
            if (cd_[c].stage_free) cudaEventDestroy(cd_[c].stage_free);
            if (cd_[c].stage_ready) cudaEventDestroy(cd_[c].stage_ready);
            if (cd_[c].stage_raw) cudaFree(cd_[c].stage_raw);
            if (cd_[c].stage_st) cudaStreamDestroy(cd_[c].stage_st);
            if (rep_ev_[c]) cudaEventDestroy(rep_ev_[c]);
            cd_[c].ffn.reset();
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
        }
        if (h_x_) cudaFreeHost(h_x_);
        if (h_c_) cudaFreeHost(h_c_);
    }

    bool init(std::string& err) {
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        const size_t cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
        dump_dir_ = m_.diag_dump();
        bool need_host_handoff = false;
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
            if (!peer_[k] && dev_[k] != dev_[k + 1]) need_host_handoff = true;
        }
        if (need_host_handoff) {
            if (cudaMallocHost((void**) &h_x_, C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                cudaMallocHost((void**) &h_c_, C * kHcCoef * sizeof(float)) != cudaSuccess) {
                err = "out of pinned memory for the split hand-off";
                return false;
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
            }
            if (!ev_link_[k] || !ev_in_[k]) {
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

    bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
             std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) override {
        // the layers past the first ratio-1 layer read earlier positions through its compressed rows only, and each looks
        // back one window more than the one before: rows further from the prompt's last token than that need nothing else
        const int yl = skip_layer();
        cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
        left_rows_ = cut_ > pos0;
        return run_rows(tokens, nullptr, n, pos0, hist, err, next_tokens, next_n);
    }
    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        return run_rows(nullptr, rows, n, pos0, hist, err);
    }
    void cancel_ahead() override {
        finish_reads(ahead_);
        ahead_ = EngramReads{};
    }

    void open_split_shares(int total_tokens) override {
        std::array<PrefillFfn*, kMaxSplitCards> ffns{};
        for (int c = 0; c < nc_; ++c) ffns[(size_t) c] = cd_[c].ffn.get();
        split_shares_.open(m_, nc_, cap_, total_tokens, dev_, peer_mat_, op_, ffns);
    }

    void close_split_shares() override {
        if (!split_shares_.any_open(nc_)) return;
        sync_streams();
        std::array<PrefillFfn*, kMaxSplitCards> ffns{};
        for (int c = 0; c < nc_; ++c) ffns[(size_t) c] = cd_[c].ffn.get();
        split_shares_.close(nc_, ffns);
    }

    int capacity() const override { return cap_; }
    bool split_shares_open() const override { return split_shares_.any_open(nc_); }
    bool split_stq_ready(int total_tokens) const override {
        return split_shares_.stq_all_ready(nc_, std::min(cap_, total_tokens), dev_, peer_mat_, op_);
    }
    bool split_stq_need_reopen(int total_tokens) const override {
        return split_shares_.stq_need_reopen(nc_, std::min(cap_, total_tokens));
    }
    bool split_stq_partner_open(int card) const override {
        return split_shares_.stq_partner_open(card, nc_, dev_, peer_mat_);
    }

    const std::vector<float>& route_hist(int card = 0) const override {
        static const std::vector<float> empty;
        if (card < 0 || card >= nc_ || !cd_[card].ffn) return empty;
        return cd_[card].ffn->route_hist();
    }

    void clear_route_hist() override {
        for (int c = 0; c < nc_; ++c)
            if (cd_[c].ffn) cd_[c].ffn->clear_route_hist();
    }

    bool left_rows() const override { return left_rows_; }
    bool stopped() const override { return stopped_; }

    // The first ratio-1 layer when it is the last to own compressed rows and no Engram sits past it, else -1.
    int skip_layer() const {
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

    bool run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist,
                  std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) {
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

private:
    // The Engram rows of a chunk, requested ahead of it into one of the host's two read sets (`set`). A ticket left open
    // holds the reader's pointer into it.
    struct EngramReads {
        int64_t pos0 = -1;
        int T = 0;
        uint64_t hash = 0;
        int set = -1;
        std::vector<ngram::PleReader::Ticket> tickets;
        std::vector<uint8_t> open;
    };

    /// Where a chunk's Engram staging went: the SSD wait, the CPU dequant, the CPU's copy and slot waits, and the GPU's
    /// wait at the layer that reads the rows.
    struct EngramTiming {
        double io = 0, dequant = 0, host = 0, wait = 0;
    };

    uint8_t* raw(const EngramReads& r, size_t layer) const {
        return host_->engram_raw[r.set].data() + layer * host_->engram_layer;
    }

    // Reads into the set `other` does not hold.
    void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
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

    void finish_reads(EngramReads& r) {
        std::string ignored;
        for (size_t k = 0; k < r.open.size(); ++k)
            if (r.open[k]) m_.engram_reader().collect(r.tickets[k], ignored);
        r.open.clear();
    }

    // Fills `card`'s rows_all with one Engram layer's rows ahead of that layer, on the card's staging stream, so the
    // H2D and the dequant land under the layers that run before it. A raw format the card expands (`iq_dequant_f32`)
    // crosses as its own bytes and is dequantized there; any other expands on the CPU into two pinned pieces, a piece's
    // slot refilled only once its own copy is done. The layer's stream waits on stage_ready where it reads the rows;
    // the work waits on stage_free, the previous user of rows_all.
    bool stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur, EngramTiming& t) {
        Card& cd = cd_[(size_t) card];
        core::OnDevice here(dev_[(size_t) card]);
        const size_t nr = (size_t) T * (size_t) n_cols;
        const size_t piece = (size_t) (prefillp::kEngramRows / 2) * (size_t) n_cols;   // rows one host piece holds
        float* const base = host_->engram_rows;
        cur.open[k] = 0;
        const auto io0 = std::chrono::steady_clock::now();
        if (!m_.engram_reader().collect(cur.tickets[k], err_)) return false;
        t.io += ms_since(io0, std::chrono::steady_clock::now());
        const size_t raw_bytes = nr * en.row_bytes;
        DS_CUDA(cudaStreamWaitEvent(cd.stage_st, cd.stage_free, 0));
        if (nr > 0 && en.row_values == 256 && en.row_bytes == kernels::iq_row_bytes(en.type, 256) &&
            kernels::embed_type_supported(en.type) && raw_bytes <= cd.stage_raw_bytes) {
            DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
            kernels::iq_dequant_f32(en.type, cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
            DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
            return true;
        }
        for (size_t p0 = 0, q = 0; p0 < nr; p0 += piece, ++q) {
            const size_t np = std::min(piece, nr - p0);
            float* const rows_f = base + (q & 1) * piece * 256;
            const auto slot0 = std::chrono::steady_clock::now();
            DS_CUDA(cudaEventSynchronize(cd.stage_host[q & 1]));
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
            DS_CUDA(cudaMemcpyAsync(cd.rows_all + p0 * 256, rows_f, np * 256 * sizeof(float), cudaMemcpyHostToDevice,
                                    cd.stage_st));
            DS_CUDA(cudaEventRecord(cd.stage_host[q & 1], cd.stage_st));
            t.host += ms_since(slot0, std::chrono::steady_clock::now()) - ms_since(dq0, dq1);
        }
        DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
        return true;
    }

    struct Tick {
        const std::function<void(int)>* fn = nullptr;
        int tokens = 0;
    };
    static void CUDART_CB tick(void* p) {
        const Tick* t = (const Tick*) p;
        if (t->fn && *t->fn) (*t->fn)(t->tokens);
    }
    std::vector<Tick> ticks_;
    EngramReads ahead_;
    PromptHost* host_ = nullptr;   ///< the tier's: embedding and Engram pieces, the two Engram read sets
    int64_t cut_ = 0;   ///< positions before this one stop at skip_layer()'s compressor
    bool left_rows_ = false;
    bool stopped_ = false;
    static constexpr size_t kEngramThreads = 8;

    // One card's part of the run: its ops' layer state stands there already, this is the chunk's working set.
    struct Card {
        std::unique_ptr<PrefillFfn> ffn;
        std::vector<void*> allocs;
        bool batch_open = false;   // this card's ops hold this read's batched attention
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn = nullptr, *moe = nullptr,
              *sh = nullptr, *sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
              *rlogits = nullptr, *rw = nullptr, *kv_dev = nullptr, *rows_all = nullptr;
        int32_t* ids = nullptr;
        uint8_t* q8 = nullptr;
        cudaStream_t stage_st = nullptr;          // the Engram H2D copies of the layer ahead, beside this card's stream
        cudaEvent_t stage_host[2] = {nullptr, nullptr};   // a host piece's copy is done, so its slot may be refilled
        uint8_t* stage_raw = nullptr;             // a chunk's raw Engram rows, expanded on the card
        size_t stage_raw_bytes = 0;
        cudaEvent_t stage_ready = nullptr;        // the staged layer's last copy is done
        cudaEvent_t stage_free = nullptr;         // the last user of rows_all is done with it
        std::vector<cudaEvent_t> wait_ev;         // [2 per Engram layer] the layer's stream around its wait
    };

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }
    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }
    void sync_streams() {
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            cudaStreamSynchronize(st_[c]);
        }
    }
    void abort_cards() {
        sync_streams();   // layers queued so far (and live host ticks) finish before side streams and prefetch drain
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);
            if (cd_[c].ffn) cd_[c].ffn->abort_chunk();
        }
    }

    // Replicates ratio-1 kv-source layer `il` (L20) compressed KV + index keys for `[pos0 .. pos0+T)` from `src`
    // to every later card `dst` that replicates `il`, UNCONDITIONALLY even when `Tf == 0` / `cut == T` (`prompt_skip`
    // invariant so subsequent chunks and decode steps find L20 KV intact on Stage 2). When `Tf > 0`, also replicates
    // Level1 candidate blocks `cand_[0..Tf)` and `cand_n_[0..Tf)` for Level2 layers on `dst`.
    bool replicate_kv_after(int src, int il, int64_t pos0, int T, int Tf) {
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
                if (!rep_host_.ensure((size_t) cap_, lat_b, idx_b))
                    return fail("out of pinned memory for L20 KV replication");
                if (!host_staged) {
                    core::OnDevice here(dev_[src]);
                    DS_CUDA(cudaMemcpyAsync(rep_host_.h_kv, src_kv + kv_off, kv_bytes, cudaMemcpyDeviceToHost, st_[src]));
                    DS_CUDA(cudaMemcpyAsync(rep_host_.h_ik, src_ik + ik_off, ik_bytes, cudaMemcpyDeviceToHost, st_[src]));
                    if (Tf > 0) {
                        DS_CUDA(cudaMemcpyAsync(rep_host_.h_cand, src_cand, cand_bytes, cudaMemcpyDeviceToHost, st_[src]));
                        DS_CUDA(cudaMemcpyAsync(rep_host_.h_cand_n, src_cand_n, cand_n_bytes, cudaMemcpyDeviceToHost, st_[src]));
                    }
                    DS_CUDA(cudaStreamSynchronize(st_[src]));
                    host_staged = true;
                }
                core::OnDevice here(dev_[dst]);
                DS_CUDA(cudaMemcpyAsync(dst_kv + kv_off, rep_host_.h_kv, kv_bytes, cudaMemcpyHostToDevice, st_[dst]));
                DS_CUDA(cudaMemcpyAsync(dst_ik + ik_off, rep_host_.h_ik, ik_bytes, cudaMemcpyHostToDevice, st_[dst]));
                if (Tf > 0) {
                    DS_CUDA(cudaMemcpyAsync(dst_cand, rep_host_.h_cand, cand_bytes, cudaMemcpyHostToDevice, st_[dst]));
                    DS_CUDA(cudaMemcpyAsync(dst_cand_n, rep_host_.h_cand_n, cand_n_bytes, cudaMemcpyHostToDevice, st_[dst]));
                }
            }
        }
        return true;
    }

    // Active rows `[r0 .. r0+rows)` and the last FFN's pre-mix cross from card `cut` to card `cut + 1` at layer
    // `m_.split_at(cut + 1)`: over P2P where cards reach each other, D2D on the same device, or pinned host staging.
    bool hand_off(int cut, int r0, int rows, float*& pre_prev) {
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
                DS_CUDA(cudaMemcpyAsync(h_x_, a.x + x_off, xb, cudaMemcpyDeviceToHost, st_[cut]));
                DS_CUDA(cudaMemcpyAsync(h_c_, ca + c_off, czb, cudaMemcpyDeviceToHost, st_[cut]));
                DS_CUDA(cudaStreamSynchronize(st_[cut]));
            }
            core::OnDevice here(dev_[cut + 1]);
            DS_CUDA(cudaEventRecord(ev_in_[cut], st_[cut + 1]));
            DS_CUDA(cudaMemcpyAsync(b.x + x_off, h_x_, xb, cudaMemcpyHostToDevice, st_[cut + 1]));
            DS_CUDA(cudaMemcpyAsync(cb + c_off, h_c_, czb, cudaMemcpyHostToDevice, st_[cut + 1]));
        }
        pre_prev = cb;
        return true;
    }

    // `embd` set: the chunk is input embeddings, not tokens (picture rows).
    // `next` and `next_T`: the chunk after this one, whose Engram reads start now.
    bool chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off, std::vector<int32_t>& hist,
               const int32_t* next, int next_T, bool& chunk_stopped) {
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

        // embeddings, repeated into the four streams, kEmbedRows tokens at a time (the first layer is card 0's)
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

        // Engram rows for every Engram layer: this chunk's were requested a chunk ago, so their SSD reads overlapped it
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

        // rows before `cut` stop at layer yl's compressor; with every row before it the chunk ends there
        const int yl = skip_layer();
        const int cut = yl > 0 && cut_ > pos0 ? (int) std::min<int64_t>(cut_ - pos0, T) : 0;
        const int n_run = cut == T ? yl + 1 : g_.n_layers;
        {
            std::vector<int> layer_tokens((size_t) (cut == T ? yl : g_.n_layers));
            for (size_t il = 0; il < layer_tokens.size(); ++il) layer_tokens[il] = T - (yl > 0 && (int) il >= yl ? cut : 0);
            // Each card's FFN takes its own slice of active layers in order.
            for (int c = 0; c < nc_; ++c) {
                const size_t lo = (size_t) m_.tier_lo(c);
                const size_t hi = std::min(layer_tokens.size(), lo + (size_t) m_.tier_layers(c));
                if (cd_[c].ffn && lo < hi)
                    cd_[c].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + (ptrdiff_t) lo,
                                                              layer_tokens.begin() + (ptrdiff_t) hi));
            }
        }

        EngramTiming timing;   // the chunk's Engram staging: SSD wait, CPU dequant, and the GPU's wait at its layer
        // The Engram layers this run reaches, in layer order (the meta need not list them so), and the next one staged.
        // Picture rows (`embd != nullptr`) skip Engram completely, so none are staged or timed.
        const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, embd != nullptr);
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
        // rows_all (and the raw staging beside it) holds one layer's rows per card: the next layer is staged ahead only
        // once the staged one has been used, or its copies would land under the layer still reading them.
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

        // GPU-timeline marks around the attention and FFN of every layer, summed into the split line at the end; each
        // event belongs to the card whose layer it brackets, and card 1's span starts at the hand-off
        {
            core::OnDevice here(dev_[0]);
            cudaEventRecord(ev_.back(), st_[0]);
        }

        // a host function queued after each layer reports the layers done when the GPU gets there: no synchronization
        ticks_.resize((size_t) n_run);
        for (int il = 0; il < n_run; ++il) {
            if (stop && stop()) {
                chunk_stopped = true;
                basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens stopped at layer %d/%d", T, il, n_run);
                return true;
            }
            const int card = m_.card_of(il);
            core::OnDevice here(dev_[(size_t) card]);
            Card& cd = cd_[(size_t) card];
            cudaStream_t st = st_[(size_t) card];
            // past layer yl only the rows from the cut on; at it every row reaches the attention sublayer's input
            const int r0 = yl > 0 && il > yl ? cut : 0;
            const int r1 = yl > 0 && il >= yl ? cut : 0;
            const int Ta = T - r0, Tf = T - r1;
            if (nc_ > 1 && il > 0 && card != m_.card_of(il - 1)) {
                if (!hand_off(card - 1, r0, Ta, pre_prev)) return false;
            }
            // A later Engram layer's rows are dequantized and copied as soon as their reads have landed, under the
            // layers before it: the CPU never waits on the SSD to start them, and the layer only waits for the rest.
            if (!embd && !stage_ahead(il)) return false;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il || embd) continue;   // picture rows get no Engram contribution
                if (!staged[k] && !stage_one(k)) return false;   // the reads had not landed yet: wait here
                cudaEventRecord(cd.wait_ev[2 * k], st);
                DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));   // the rows are whole before this layer reads them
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
                DS_CUDA(cudaEventRecord(cd.stage_free, st));   // rows_all is free once this layer's use runs
                held[card] = false;
                if (!stage_ahead(il)) return false;
            }

            if (layer_tap) layer_tap(il, cd.x + (size_t) r0 * 4 * n, Ta, st);
            // attention sublayer
            hc_mixes_prompt(cd.x + (size_t) r0 * 4 * n, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                            wf(il, "hc_attn_base.weight"), Ta, hca, cd.hc_ws, cd.coef_a + (size_t) r0 * kHcCoef, st);
            if (pre_prev) {
                hc_pre_rms_norm(cd.x + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps,
                                cd.cur + (size_t) r0 * n, cd.normed + (size_t) r0 * n, st);
            } else {
                hc_pre_first(cd, T, n, st);
                rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
            }
            cudaEventRecord(ev_[(size_t) il * 3], st);
            if (il == yl && cut > 0 && !op_[card]->compress_batch(il, pos0, cut, cd.normed, st, err)) return fail(err);
            if (Tf > 0 && !op_[card]->attention_batch(il, pos0 + r1, Tf, tokens + r1, cd.normed + (size_t) r1 * n, cd.attn + (size_t) r1 * n, (int) n, st, err))
                return fail(err);
            cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
            if (!replicate_kv_after(card, il, pos0, T, Tf)) return false;
            if (Tf > 0) {
                dump_rows("attn_out", il, pos0 + r1, Tf, cd.attn + (size_t) r1 * n, n, card);
                hc_post(cd.attn + (size_t) r1 * n, cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x2 + (size_t) r1 * 4 * n, st);

                // FFN sublayer
                float* coef_f = cd.coef_f[il & 1];   // consecutive layers alternate the card's two mixes
                hc_mixes_prompt(cd.x2 + (size_t) r1 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                wf(il, "hc_ffn_base.weight"), Tf, hca, cd.hc_ws, coef_f + (size_t) r1 * kHcCoef, st);
                hc_pre_rms_norm(cd.x2 + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps,
                                cd.cur + (size_t) r1 * n, cd.normed + (size_t) r1 * n, st);
                // picture rows select experts with the image bias
                const float* bias = embd ? wf(il, "exp_probs_b_vl.bias") : nullptr;
                if (!bias) bias = wf(il, "exp_probs_b.bias");
                const float* nx = cd.normed + (size_t) r1 * n;
                if (Tf >= 256 && n % 32 == 0) {
                    kernels::f32_rows_dot(nx, wf(il, "ffn_gate_inp.weight"), cd.rlogits, Tf, g_.n_expert, (int64_t) n, st);
                    router_select(cd.rlogits, bias, Tf, ra, cd.ids, cd.rw, st);
                } else {
                    router(nx, wf(il, "ffn_gate_inp.weight"), bias, Tf, ra, cd.rlogits, cd.ids, cd.rw, st);
                }
                if (cd.ffn) {
                    cd.ffn->prepare_routed(il, Tf, cd.ids, st, nx);
                    if (!cd.ffn->shared(il, Tf, nx, cd.sh, st, err)) return fail(err);
                    if (!cd.ffn->routed(il, Tf, nx, cd.ids, cd.rw, cd.moe, st, err)) return fail(err);
                } else {
                    if (!op_[card]->routed_experts_batch(il, pos0 + r1, Tf, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err)) return fail(err);
                    if (!op_[card]->shared_expert_batch(il, pos0 + r1, Tf, nx, cd.sh, (int) n, st, err)) return fail(err);
                }
                dump_rows("ffn_moe_out", il, pos0 + r1, Tf, cd.moe, n, card);
                dump_rows("ffn_shexp", il, pos0 + r1, Tf, cd.sh, n, card);
                add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
                hc_post(cd.sum, cd.x2 + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x + (size_t) r1 * 4 * n, st);
                dump_rows("l_out", il, pos0 + r1, Tf, cd.x + (size_t) r1 * 4 * n, 4 * n, card);
                pre_prev = coef_f;
            }
            cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
            if (live && il + 1 < n_run) {   // the chunk's end is reported by `progress`
                ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
                cudaLaunchHostFunc(st, &PrefillImpl::tick, &ticks_[(size_t) il]);
            }
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            DS_CUDA(cudaStreamSynchronize(st_[c]));
        }
        auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
                (void) cudaGetLastError();   // best-effort telemetry must never leave a sticky CUDA error
                return 0.f;
            }
            return ms;
        };
        for (size_t i : eng_order) {   // the GPU's wait for each Engram layer's rows, from the marks at the layer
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
            // the whole is each card's span, end to end; events only time across one card's timeline
            const int last0 = std::min(n_run, m_.split_end(0)) - 1;
            {
                core::OnDevice here(dev_[0]);
                all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
            }
            // the first layer also carries the one-time tier load; the rest scale to a whole pass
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
            char far_note[48] = "";   // not `far`: a macro on Windows
            if (cut > 0) std::snprintf(far_note, sizeof far_note, ", %d of them to layer %d", cut, yl);
            basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens%s: attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                         "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                         T, far_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, timing.wait, timing.io,
                         timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms, pass_ms);
        }
        rollback.commit = true;
        return true;
    }

    // dev rows [T][width] -> `<dir>/<name>.<layer>.<pos>.bin` per token, as the single-token loop writes them
    void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) {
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

    // First layer: the collapse input is the stream 0 of each token.
    void hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st) {
        cudaMemcpy2DAsync(cd.cur, n * sizeof(float), cd.x, 4 * n * sizeof(float), n * sizeof(float), (size_t) T,
                          cudaMemcpyDeviceToDevice, st);
    }

    DsModel& m_;
    const Geometry& g_;
    int cap_;
    int nc_ = 1;                                    // the cards the run divides its layers over
    bool peer_[kMaxSplitCards - 1] = {};            // adjacent cards (c, c+1) can copy P2P
    bool peer_mat_[kMaxSplitCards][kMaxSplitCards] = {};
    LayerOps* op_[kMaxSplitCards] = {};
    cudaStream_t st_[kMaxSplitCards] = {};
    int dev_[kMaxSplitCards] = {};
    Card cd_[kMaxSplitCards];
    PrefillSplitShares split_shares_;
    PrefillRepHost rep_host_;
    std::vector<cudaEvent_t> ev_;
    cudaEvent_t ev_link_[kMaxSplitCards - 1] = {};  // card c's part, queued to the hand-off (recorded on card c)
    cudaEvent_t ev_in_[kMaxSplitCards - 1] = {};    // card c+1's part: its span's start (recorded on card c+1)
    cudaEvent_t rep_ev_[kMaxSplitCards] = {};       // L20 KV/candidate ready event on owner card
    float* h_x_ = nullptr;                          // non-P2P pinned hand-off staging
    float* h_c_ = nullptr;
    std::string err_;
    std::string dump_dir_;
};

}  // namespace

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err) {
    LayerOps* op[1] = { &ops };
    void* st[1] = { stream };
    auto p = std::make_unique<PrefillImpl>(model, op, st, 1, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const* ops, void* const* stream, int n_cards,
                                      int max_chunk, std::string& err) {
    auto p = std::make_unique<PrefillImpl>(model, ops, stream, n_cards, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
