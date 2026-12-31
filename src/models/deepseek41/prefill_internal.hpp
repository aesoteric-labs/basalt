// src/models/deepseek41/prefill_internal.hpp - PrefillImpl shared between single-prompt and multi-prompt prefill TUs.
#pragma once

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/prefill_pipe.hpp"
#include "models/deepseek41/prefill_split.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

static_assert(Prefill::kMaxCards == kMaxSplitCards, "Prefill::kMaxCards must match kMaxSplitCards");

namespace prefill_detail {

inline double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline float elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
        (void) cudaGetLastError();   // best-effort telemetry must never leave a sticky CUDA error
        return 0.f;
    }
    return ms;
}

class PrefillImpl final : public Prefill {
public:
    PrefillImpl(DsModel& m, LayerOps* const* ops, void* const* stream, int n_cards, int cap);
    ~PrefillImpl() override;

    bool init(std::string& err);
    bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
             std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) override;
    bool run_batch(const BatchSegment* segs, int n_segs, std::string& err) override;
    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err) override;
    void cancel_ahead() override;
    void open_split_shares(int total_tokens) override;
    void close_split_shares() override;
    int capacity() const override { return cap_; }
    bool can_pipeline(int n_tokens) const override;
    bool rebind(LayerOps* const* ops, void* const* stream, int n_cards, std::string& err) override;
    void detach() override;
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

    int skip_layer() const;
    bool run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist,
                  std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0);

private:
    struct EngramReads {
        int64_t pos0 = -1;
        int T = 0;
        uint64_t hash = 0;
        int set = -1;
        std::vector<ngram::PleReader::Ticket> tickets;
        std::vector<uint8_t> open;
    };

    struct EngramTiming {
        double io = 0, dequant = 0, host = 0, wait = 0;
    };

    struct Tick {
        const std::function<void(int)>* fn = nullptr;
        int tokens = 0;
    };
    static void CUDART_CB tick(void* p) {
        const Tick* t = (const Tick*) p;
        if (t->fn && *t->fn) (*t->fn)(t->tokens);
    }

    struct Card {
        std::unique_ptr<PrefillFfn> ffn;
        std::vector<void*> allocs;
        bool batch_open = false;
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn = nullptr, *moe = nullptr,
              *sh = nullptr, *sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
              *rlogits = nullptr, *rw = nullptr, *kv_dev = nullptr, *rows_all = nullptr;
        int32_t* ids = nullptr;
        uint8_t* q8 = nullptr;
        cudaStream_t stage_st = nullptr;
        cudaEvent_t stage_host[2] = {nullptr, nullptr};
        uint8_t* stage_raw = nullptr;
        size_t stage_raw_bytes = 0;
        cudaEvent_t stage_ready = nullptr;
        cudaEvent_t stage_free = nullptr;
        std::vector<cudaEvent_t> wait_ev;

        void release_gpu() {
            if (stage_st) cudaStreamSynchronize(stage_st);   // a copy still landing reads rows_all
            ffn.reset();   // drain the ID stream before freeing its source, even if recording completion failed
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            for (cudaEvent_t e : wait_ev)
                if (e) cudaEventDestroy(e);
            wait_ev.clear();
            for (cudaEvent_t& e : stage_host) {
                if (e) cudaEventDestroy(e);
                e = nullptr;
            }
            if (stage_free) { cudaEventDestroy(stage_free); stage_free = nullptr; }
            if (stage_ready) { cudaEventDestroy(stage_ready); stage_ready = nullptr; }
            if (stage_raw) { cudaFree(stage_raw); stage_raw = nullptr; }
            if (stage_st) { cudaStreamDestroy(stage_st); stage_st = nullptr; }
        }
    };

    uint8_t* raw(const EngramReads& r, size_t layer) const {
        return host_->engram_raw[r.set].data() + layer * host_->engram_layer;
    }
    void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
                     const std::vector<int32_t>& hist);
    void issue_batch_reads(EngramReads& r, const BatchSegment* segs, const int* row0, int n_segs, int T);
    void finish_reads(EngramReads& r);
    bool stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur, EngramTiming& t,
                      std::string& err);
    bool apply_engram_layer(int il, size_t k, int card, int T, int n_cols, bool record_wait, std::string& err);
    bool run_layer(int il, int card, int64_t pos0, int T, int cut, int yl, int n_ffn, const int32_t* tokens,
                   bool is_embd, bool do_tap, bool record_events, bool replicate_kv, float*& pre_prev,
                   const HcArgs& hca, const RouterArgs& ra, std::string& err);
    bool distinct_devices() const;
    bool run_pipelined(const int32_t* tokens, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                       const int32_t* next_tokens, int next_n);
    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }
    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }
    void run_hc_mixes_prompt(const float* x, int il, const char* fn_name, const char* scale_name, const char* base_name,
                             int T, const HcArgs& hca, Card& cd, float* coef, cudaStream_t st) {
        const DevTensor* fn = m_.tensor(il, fn_name);
        if (fn && fn->hc8)
            hc_mixes_hc8_prompt(x, fn->ptr, wf(il, scale_name), wf(il, base_name), T, hca, cd.hc_ws, coef, st);
        else
            hc_mixes_prompt(x, fn ? (const float*) fn->ptr : nullptr, wf(il, scale_name), wf(il, base_name), T, hca,
                            cd.hc_ws, coef, st);
    }
    void run_router(int il, const float* x, const float* bias, int n_tokens, const RouterArgs& ra, Card& cd,
                    cudaStream_t st) const {
        const DevTensor* g = m_.tensor(il, "ffn_gate_inp.weight");
        if (n_tokens >= 256 && g_.n_embd % 32 == 0) {
            if (g && g->type == 30)
                kernels::f32_rows_dot(x, (const uint16_t*) g->ptr, cd.rlogits, n_tokens, g_.n_expert,
                                      (int64_t) g_.n_embd, st);
            else
                kernels::f32_rows_dot(x, g ? (const float*) g->ptr : nullptr, cd.rlogits, n_tokens, g_.n_expert,
                                      (int64_t) g_.n_embd, st);
            router_select(cd.rlogits, bias, n_tokens, ra, cd.ids, cd.rw, st);
        } else if (g && g->type == 30) {
            kernels::router_bf16(x, (const uint16_t*) g->ptr, bias, n_tokens, ra, cd.rlogits, cd.ids, cd.rw, st);
        } else {
            router(x, g ? (const float*) g->ptr : nullptr, bias, n_tokens, ra, cd.rlogits, cd.ids, cd.rw, st);
        }
    }
    void sync_streams();
    void abort_cards();
    bool replicate_kv_after(int src, int il, int64_t pos0, int T, int Tf);
    bool replicate_kv_after_batch(int src, int il, const BatchSegment* segs, const int* row0, int n_segs, int T);
    bool hand_off(int cut, int r0, int rows, float*& pre_prev);
    bool chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off, std::vector<int32_t>& hist,
               const int32_t* next, int next_T, bool& chunk_stopped);
    bool chunk_batch(const BatchSegment* segs, const int* row0, int n_segs, int T, bool& chunk_stopped);
    void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card);
    void hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st);

    std::vector<Tick> ticks_;
    EngramReads ahead_;
    PromptHost* host_ = nullptr;
    int64_t cut_ = 0;
    bool left_rows_ = false;
    bool stopped_ = false;
    static constexpr size_t kEngramThreads = 8;

    DsModel& m_;
    const Geometry& g_;
    int cap_;
    int nc_ = 1;
    bool peer_[kMaxSplitCards - 1] = {};
    bool peer_mat_[kMaxSplitCards][kMaxSplitCards] = {};
    LayerOps* op_[kMaxSplitCards] = {};
    cudaStream_t st_[kMaxSplitCards] = {};
    int dev_[kMaxSplitCards] = {};
    Card cd_[kMaxSplitCards];
    PrefillSplitShares split_shares_;
    PrefillRepHost rep_host_[kMaxSplitCards - 1];
    std::vector<cudaEvent_t> ev_;
    cudaEvent_t ev_link_[kMaxSplitCards - 1] = {};
    cudaEvent_t ev_in_[kMaxSplitCards - 1] = {};
    cudaEvent_t ev_consumed_[kMaxSplitCards - 1] = {};
    cudaEvent_t rep_ev_[kMaxSplitCards] = {};
    float* h_x_[kMaxSplitCards - 1] = {};
    float* h_c_[kMaxSplitCards - 1] = {};
    std::mutex engram_host_mu_;
    std::mutex file_stage_mu_;
    std::mutex ext_peer_mu_;
    std::string err_;
    std::string dump_dir_;
};

}  // namespace prefill_detail
}  // namespace basalt::models::deepseek41
