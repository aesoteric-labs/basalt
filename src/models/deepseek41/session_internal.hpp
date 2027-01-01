// src/models/deepseek41/session_internal.hpp - Session, the DeepSeek-V4.1 layer loop for one token at a time.
//
// Per layer: Engram (on its layers), hyper-connection mixes and collapse, attention, expansion, the FFN's mixes and
// collapse, router, routed and shared experts, expansion. Prefill runs the same path token by token.
#pragma once

#include "basalt/core/card_link.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/pcie_d2h_fence.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/session.hpp"
#include "basalt/ggml/ggml.h"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/kernels/q80_vhead.hpp"
#include "basalt/kernels/q80p_vhead.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/batch_graphs.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dev_moe.hpp"
#include "models/deepseek41/dfly.hpp"
#include "basalt/platform/compiler.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_cand_policy.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/vhead_policy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"

namespace basalt::models::deepseek41 {
#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

namespace session_detail {

constexpr int kLendTierTokens = 4096;   // a prompt this long reads without the VRAM tier, in larger chunks
constexpr int kStepTailTokens = prefillp::kStepTailTokens;
constexpr int kStqStepTailTokens = prefillp::kStqStepTailTokens;

constexpr int kMaxWindow = kMaxT;   // rows one session's decode window verifies

inline bool vhead_supported(int head_type, bool head_is_q80p, int n_in, int n_out, int ncols) {
    if (head_is_q80p) return kernels::q80p_vhead_cert_supported(n_in, n_out, ncols);
    if (head_type == 14) return kernels::q6k_vhead_supported(n_in, n_out, ncols);
    if (head_type == 8) return kernels::q80_vhead_supported(n_in, n_out, ncols);
    return false;
}

inline void vhead_run(int head_type, bool head_is_q80p, const void* proxy, const void* weights, const void* x_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* scratch, void* stream) {
    if (head_is_q80p) kernels::q80p_vhead_cert(weights, x_q8_1, y, n_in, n_out, ncols, scratch, stream);
    else if (head_type == 14) kernels::q6k_vhead(proxy, weights, x_q8_1, y, n_in, n_out, ncols, scratch, stream);
    else kernels::q80_vhead(proxy, weights, x_q8_1, y, n_in, n_out, ncols, scratch, stream);
}

inline const kernels::VheadColCert* vhead_certs(int head_type, bool head_is_q80p, const void* scratch) {
    if (head_is_q80p) return kernels::q80p_vhead_certs(scratch);
    if (head_type == 14) return kernels::q6k_vhead_certs(scratch);
    if (head_type == 8) return kernels::q80_vhead_certs(scratch);
    return nullptr;
}

inline void head_exact_f32(const DevTensor& head, bool head_is_q80p, const float* x, void* scratch_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream) {
    kernels::native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    if (head_is_q80p) kernels::q80p_mmvq(head.ptr, scratch_q8_1, y, n_in, n_out, ncols, stream);
    else ds41_dense_proj(head.type, head.ptr, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// The window rows every session's windows share on one card (DsModel::window_rows): windows run one at a time, each to
// its end, so the layers' rows, the router's and the head's live once a card, sized for a batch window, and a session
// keeps only what lives with its conversation (its logits and drafter rows: fixed regions of the pool).
struct WindowRows {
    int dev = 0;
    std::vector<void*> dev_allocs, host_allocs;
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
          *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
          *rlogits = nullptr, *rw = nullptr, *blogits = nullptr, *lp_buf = nullptr;
    int32_t *ids = nullptr, *am_dev = nullptr;
    void *am_ws = nullptr, *q8 = nullptr;
    std::vector<float*> ekv;
    std::vector<void*> eq8;
    // Per-cut triple-buffered device handoff staging (owned by producer card c for cut c -> c+1) so concurrent
    // SplitPipe stages with depth-2 inter-stage ring queues never race WindowRows::x / coef_f / CardScratch::cand.
    static constexpr int kHandoffSlots = model::BatchShared::kHandoffSlots;
    float *handoff_x[kHandoffSlots] = {}, *handoff_coef[kHandoffSlots] = {};
    int32_t *handoff_cand[kHandoffSlots] = {}, *handoff_cand_n[kHandoffSlots] = {};
    // Non-P2P host fallback staging (triple-buffered per cut on producer card c), plus feature staging on card 0.
    float *h_handoff[kHandoffSlots] = {}, *h_coef[kHandoffSlots] = {};
    int32_t *h_cand[kHandoffSlots] = {}, *h_cand_n[kHandoffSlots] = {};
    uint8_t *h_kv_rep[kHandoffSlots] = {}, *h_ik_rep[kHandoffSlots] = {};
    float *h_feat = nullptr, *h_dfeat = nullptr;
    // Per-card pre-attention speculative router prefetch scratch (~100 KiB total; reuses `moe_out` for normed input).
    float *pred_rlogits = nullptr, *pred_rw = nullptr;
    int32_t *pred_ids = nullptr;
    uint32_t *d_pred_gen = nullptr;
    int32_t *h_pred_ids = nullptr, *d_pred_ids_host = nullptr;
    uint64_t *h_pred_status = nullptr, *d_pred_status = nullptr;
    uint32_t pred_gen = 0;
    int pred_il_lo = 0, pred_nl_card = 0;
    // Per-card self-cleaning atomic counters for fused single-launch router_gemv + topk (16 uint32s = up to 128 rows).
    uint32_t *router_cnt = nullptr, *pred_router_cnt = nullptr;
    // Device-indirect per-row DSpark feature tap destination pointers ([kMaxRows]), uploaded via put_words per card.
    float** d_tap_dst = nullptr;
    // Batched Engram coalescing on cards owning Engram layers (sized for max(kMaxWindow, batch_rows)).
    float *batch_ekv = nullptr, *batch_erow = nullptr, *h_batch_erow = nullptr;
    uint8_t *batch_eraw = nullptr, *h_batch_eraw = nullptr;
    int batch_engram_rows = 0, batch_engram_gpu_dequant = 0;   // 0: CPU fallback, 1: MXFP8 GPU, 2: IQ/Q6_K GPU
    std::vector<int> engram_card_slot;
    // Batched multi-slot decode draws on head_ (up to kMaxRows rows in one sample_rows_sorted or argmax_rows launch).
    struct BatchDrawnRow {
        int32_t id;
        int32_t q_ids[kDsparkQMax];
        float q_p[kDsparkQMax];
    };
    int32_t* h_batch_pick = nullptr;
    BatchDrawnRow *h_batch_drawn = nullptr, *d_batch_drawn = nullptr;
    float *h_batch_alpha = nullptr, *d_batch_alpha = nullptr;
    int batch_drawn_count = 0;
    bool batch_draw_greedy = false;
    kernels::SamplerParams batch_row_p[kMaxRows]{};
    ~WindowRows() {
        core::OnDevice here(dev);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        dev_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
    template <class P>
    bool host(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMallocHost(&v, count * sizeof(*p)) != cudaSuccess) return false;
        host_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
    template <class P>
    bool host_mapped(P*& h, P*& d, size_t count) {
        void *hv = nullptr, *dv = nullptr;
        if (cudaHostAlloc(&hv, count * sizeof(*h), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
            return false;
        host_allocs.push_back(hv);
        std::memset(hv, 0, count * sizeof(*h));
        if (cudaHostGetDevicePointer(&dv, hv, 0) != cudaSuccess) return false;
        h = (P*) hv;
        d = (P*) dv;
        return true;
    }
};

}  // namespace session_detail
using namespace session_detail;

class Session final : public model::BatchSession {
public:
    explicit Session(DsModel& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    void free_card(int c);
    void release_solo_graphs();
    bool init(std::string& err);
    void attach_vhead();
    bool init_card(int card, std::string& err);
    bool init_drafter(std::string& err);

    // A device buffer of the card that is current, freed with it.
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        allocs_.push_back(v);
        p = (P*) v;
        return true;
    }

    int max_window() const override { return std::clamp(m_.tiers().spec, 1, kMaxWindow); }
    bool copy_drafts() const override { return max_window() > 1; }
    bool window_cold() const override { return window_cold_; }
    double window_capture_ms() const override { return window_capture_ms_; }
    // session_decode.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;
    int last_draft_alpha(float* out, int max_n) const override {
        if (!out || max_n <= 0 || !h_drawn_ || last_alpha_n_ <= 0) return 0;
        const int n = std::min(max_n, last_alpha_n_);
        std::copy(h_drawn_->alpha, h_drawn_->alpha + n, out);
        return n;
    }
    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;

    // The lossy routing flags apply to decode windows only, solo and batched alike: prompts route as the model does (each
    // card's own tier carries its layers' held tables). Set for one window, cleared on every way out.
    struct LossyWindow {
        Session& s;
        int lo, hi, was;
        LossyWindow(Session& s, int lo, int hi) : s(s), lo(lo), hi(hi), was(s.card_) { set(true); }
        explicit LossyWindow(Session& s) : LossyWindow(s, 0, s.nc_) {}
        ~LossyWindow() { set(false); }
        void set(bool on) {
            for (int c = lo; c < hi; ++c) {
                s.set_card(c);
                std::string e;
                core::ExpertTier* t = on && s.op_[(size_t) c] ? s.op_[(size_t) c]->expert_tier(e) : nullptr;
                s.lossy_ = t && t->route_lossy() ? t : nullptr;
            }
            s.set_card(was);
        }
    };
    model::Result decode_window(const model::DecodeRequest& r) override;
    // session_prompt.cpp / session_prefill_batch.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    int prefill_batch_rows() const override { return prefill_window_rows(); }
    model::Result prefill_batch(ModelSession* const* sessions, const model::PrefillRequest* reqs, int n) override;
    model::Result prepare() override;
    size_t running_bytes() const override;
    // session_state.cpp
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;

    // a read of a few thousand tokens streams every expert over the bus
    int64_t disk_min_tokens() const override { return 2048; }
    /// Each card's tier, made by its operations at the first ask.
    std::array<core::ExpertTier*, kMaxSplitCards> tiers() const {
        std::string e;
        std::array<core::ExpertTier*, kMaxSplitCards> t{};
        for (int c = 0; c < nc_; ++c) t[(size_t) c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        return t;
    }
    ExpertCounts expert_counts() const override;
    void between_requests() override;
    void end_serving() override;
    std::vector<CardExperts> experts_by_card() const override;
    double off_card_expert_share() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    // session_prompt.cpp
    void end_prompt() override;
    model::Result set_logit_bias(const float* bias) override;
    // session_decode.cpp
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    // session_prompt.cpp
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid&) override;
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override;
    model::Result kv_back(int64_t positions) override;
    bool kv_backed(int64_t positions) const override {
        if (positions > m_.context()) return false;
        for (int c = 0; c < nc_; ++c)
            if (!op_[(size_t) c] || !op_[(size_t) c]->positions_backed(positions)) return false;
        return true;
    }
    // session_state.cpp
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    uint64_t kv_room_wanted(int64_t) override;
    void kv_room_take() override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    // While other slots decode, STQ/EXL3 packs with bounded tier lending (VMM partial lend or permanent homes) read in
    // kGridChunk (4096) slices so a single RAM-expert sweep amortizes over 4K tokens without taking resting decode
    // VRAM slots; otherwise fall back to short_chunk (512 for STQ/EXL3, 1024 for MMQ). While no other slot is
    // decoding, keep the wider kHomeChunk grid (8192).
    int prefill_window_rows() const override { return prefillp::concurrent_chunk(m_.prompt_dims(), can_bounded_lend()); }
    int prefill_alone_rows() const override { return prefillp::kHomeChunk; }
    int prefill_concurrent_max_rows() const override {
        return prefillp::concurrent_max_chunk(m_.prompt_dims(), can_bounded_lend());
    }
    bool prefill_canonical_grid() const override { return false; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its caches, window ring and compressor state (its layer ops),
    // its Engram reads and history, its drafter rows, logits and draws; the attention (with the compressor and the
    // indexer) and the Engram run per segment over its own state, as its solo window of that many rows would, the rest
    // over every row. The host places the experts layer by layer, so the forward runs directly every window
    // (batch_captured false). A batch window holds DsModel::batch_rows() rows, a segment at most a session's own window (kMaxT).
    int batch_rows() const override { return m_.batch_rows(); }
    int window_rows_class(int rows) const override {
        return use_batch_graphs_ ? batch_window_rows_class(rows) : rows;
    }
    // a window's cost a row is its missed experts' (the CPU's and the bus's), which wider windows share: with routed_experts()
    // the engine fits a single-window cost model (DraftCost) and prices each draft row against it instead of splitting rounds
    bool measured_rounds() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    void set_split_pipeline_overlap(bool on) override { split_pipe_busy_mask_ = on ? (1u << 1) : 0u; }
    void set_split_pipeline_busy_mask(uint32_t busy_mask) override { split_pipe_busy_mask_ = busy_mask; }
    int split_pipeline_draft_stage() const override { return drafter_card_; }
    bool split_pipeline_draft_on_stage1() const override { return split_ && drafter_card_ == head_; }
    bool split_pipeline_overlap_check() const override { return split_pipeline_capable(); }

protected:
    const char* batch_name() const override { return "deepseek41"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    // The batch's head rows, logits and draws live on the head card: the driver syncs this stream at the window's end
    // and queues every session's take and draw on it, so with a split it is that card's stream, not the leader's card-0 one.
    cudaStream_t batch_stream() const override { return stream_on(head_); }
    bool batch_captured() const override { return false; }
    bool all_taps_on_drafter() const {
        if (!drafter_ || drafter_->device() != cs_[(size_t) drafter_card_].dev) return false;
        for (int l : feat_layers_)
            if (l >= 0 && m_.card_of(l) != drafter_card_) return false;
        return true;
    }
    bool can_p2p_all_taps() const {
        if (!drafter_) return false;
        return can_p2p_tap_cards(
            drafter_card_, drafter_->device(), feat_layers_.data(), feat_layers_.size(),
            [this](int il) { return m_.card_of(il); },
            [this](int c) { return cs_[(size_t) c].dev; },
            [this](int a, int b) { return peer_pair_[a][b]; });
    }
    bool batch_stage0_capable() const override {
        if (!split_ || dfly_) return false;
        for (int a = 0; a < nc_; ++a)
            for (int b = a + 1; b < nc_; ++b)
                if (cs_[(size_t) a].dev == cs_[(size_t) b].dev) return false;
        if (!drafter_) return true;
        if (nc_ == 2) return drafter_card_ == 0;
        return drafter_card_ == head_ || drafter_card_ == 0;
    }
    int batch_pipeline_stages() const override { return batch_stage0_capable() ? nc_ : 1; }
    cudaStream_t batch_stream_stage0() const override { return stream_on(0); }
    cudaStream_t batch_stream_stage1() const override { return stream_on(head_); }
    cudaStream_t batch_stream_stage(int stage) const override { return stream_on(stage); }
    cudaEvent_t batch_reserve_event(int stage) const override { return stage_ev_on(stage < 0 ? head_ : stage); }
    int batch_stream_device(int stage) const override { return cs_[(size_t) (stage < 0 ? head_ : stage)].dev; }
    // session_batch.cpp
    bool batch_ready() const override;
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage(int stage, const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage0(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage1(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage(int stage, const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_draw_together(const model::BatchView& v) override;
    bool batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
public:
private:
    void save_profile(const char* why);
    std::chrono::steady_clock::time_point profile_saved_at_ = std::chrono::steady_clock::now();
    int64_t saved_lookups_ = 0;
    // session_prompt.cpp
    bool can_bounded_lend() const;
    bool split_stq_peer_eligible() const;
    bool make_prefill_fit(int tokens, std::string& err, int min_chunk = prefillp::kMinChunk);
    uint64_t prefill_lend_bytes(int tokens) const;
    void lend_tiers(uint64_t need_bytes = 0);
    bool partial_lend_card(int c, uint64_t need_bytes);
    bool ensure_split_stq_headroom(int plan_tokens);
    bool ensure_positions(int64_t positions, std::string& err);
    bool ensure_positions_for_prompt(int64_t positions, std::string& err);
    model::Result prompt_failed(const std::string& err, model::Status status = model::Status::Error);
    void clear_kv_pool_short() {
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c]) op_[(size_t) c]->clear_kv_pool_short();
    }
    bool any_kv_pool_short() const {
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c] && op_[(size_t) c]->kv_pool_short()) return true;
        return false;
    }
    // The caches' positions or the prompt workspaces found no room: refused, as kv_back refuses a short pool.
    model::Result prompt_no_room(const std::string& err) { return prompt_failed(err, model::Status::Refused); }
    model::Result positions_failed(const std::string& err);
    void open_prompt_path(int n_tokens);
    void settle_tier();
    void forget_tier_use();
    void decay_tier_use();
    void detach_short_prompt();
    void drop_prefill();
    void release_held_prompt();
    bool has_any_batch_graphs() const {
        for (int c = 0; c < nc_; ++c)
            if (bgraphs_[(size_t) c] && bgraphs_[(size_t) c]->live_graphs() > 0) return true;
        return false;
    }
    void release_any_solo_graphs() {
        m_.solo_graph_owner().clear([](Session* prev) { prev->release_solo_graphs(); });
        for (int c = 0; c < nc_; ++c)
            if (bgraphs_[(size_t) c] && bgraphs_[(size_t) c]->live_graphs() > 0)
                bgraphs_[(size_t) c]->clear(stream_on(c));
        m_.release_batch_graphs();
    }
    bool any_tier_empty() const;
    void pause_between_chunks();
    void close_prompt_path(bool reset_prompt = true, bool warm_for_decode = false, bool restore_lent = false);
    void tap_features();
    bool flush_features(int64_t upto, std::string& err);
    // session_decode.cpp
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }   // on the head card
    bool can_use_vhead(int ncols, bool want_logits) const;
    bool use_vhead_topp_sampler() const;
    bool ensure_exact_head_on(cudaStream_t st, std::string& err);
    bool ensure_exact_head(std::string& err);
    bool enqueue_vhead_topp_fallback(int n_rows, bool single_row, cudaStream_t st, std::string& err);
    bool resolve_vhead_topp_fallback(int n_rows, bool single_row);
    bool prepare_draw(const model::DecodeRequest& r, std::string& err);
    bool fail(const std::string& s);
    const float* wf(int layer, const char* suffix);
    void run_hc_mixes(const float* x, int il, const char* fn_name, const char* scale_name, const char* base_name,
                      int T, const HcArgs& hca, float* coef, void* st) {
        const DevTensor* fn = m_.tensor(il, fn_name);
        if (fn && fn->hc8)
            hc_mixes_hc8(x, fn->ptr, wf(il, scale_name), wf(il, base_name), T, hca, hc_ws_, coef, st);
        else
            hc_mixes(x, fn ? (const float*) fn->ptr : nullptr, wf(il, scale_name), wf(il, base_name), T, hca, hc_ws_,
                     coef, st);
    }
    void dump(const char* name, int layer, int64_t pos, const void* dev, size_t bytes);
    bool engram_at(int il) const;
    bool is_cut(int il) const { return split_ && il > 0 && m_.card_of(il) != m_.card_of(il - 1); }
    // The Engram projection of layer `il` runs ahead of layer `il` on `eng_st_` (graphs only), never across a split
    // cut where layer il - 1 ran on the previous card and its tail was already flushed before hand-off.
    bool engram_ahead(int il) const { return fused_ && il > 0 && !is_cut(il) && engram_at(il); }
    bool need_x0() const { return engram_at(0) || (drafter_ && drafter_->feature_slot(0) >= 0) || !dump_dir_.empty(); }
    bool engram_ready(size_t k) const;
    void engram_prev(int64_t pos, int32_t* prev) const;
    // session_step.cpp
    void engram_issue_prev(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first, const int32_t* prev);
    void engram_issue(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first);
    void finish_read(ngram::PleReader::Ticket& t);
    bool engram_collect_of(size_t k, std::string& err);
    bool engram_rows_of(size_t k, int T, std::string& err);
    bool engram_project_of(int il, int T, void* s, float* erow, void* q8, float* ekv);
    bool run_batch_engram_layer(int il, int c, const model::BatchView& v, void* st);
    void prepare_row0(int32_t token, int64_t pos);
    bool take_row0(int32_t token, int64_t pos);
    void drop_row0();
    bool enqueue_head(int il, int64_t pos, int32_t token, void* st, bool with_prev_tail, int T = 1);
    bool enqueue_tail(int il, int64_t pos, void* st, int T = 1);

    // Captures `body` once into a graph and launches it; later calls launch the instance.
    // Solo graphs are owned by at most one session per DsModel (DsModel::solo_graph_owner), and
    // cudaErrorMemoryAllocation during instantiation evicts cached solo graphs for a single retry
    // before falling back to eager execution on `stream_` instead of failing the engine.
    template <class F>
    bool run_graph(cudaGraphExec_t& exec, F&& body) {
        if (!exec) {
            const auto cap_t0 = std::chrono::steady_clock::now();
            struct SoloCapTimer {
                bool& cold;
                double& ms;
                std::chrono::steady_clock::time_point t0;
                ~SoloCapTimer() {
                    cold = true;
                    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
            } cap_timer{window_cold_, window_capture_ms_, cap_t0};
            m_.solo_graph_owner().acquire(this, [](Session* prev) { prev->release_solo_graphs(); });
            for (;;) {
                const bool pdl_try = !pdl_force_off_ && kernels::pdl_requested();
                if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess)
                    return fail("cannot begin a graph capture");
                bool ok = false;
                {
                    kernels::PdlScope pdl(pdl_try, /*first_plain=*/true);
                    try {
                        ok = body();
                    } catch (const std::exception& e) {
                        err_ = e.what();
                        ok = false;
                    }
                }
                cudaGraph_t g = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(stream_, &g);
                if (!ok || ce != cudaSuccess) {
                    if (g) cudaGraphDestroy(g);
                    if (pdl_try) {
                        const char* why = ok ? cudaGetErrorString(ce) : err_.c_str();
                        basalt::log::warn("basalt deepseek41",
                                          "graph capture failed with programmatic dependent launch (%s): recapturing without",
                                          why);
                        (void) cudaGetLastError();
                        err_.clear();
                        pdl_force_off_ = true;
                        continue;
                    }
                    return ok ? fail(std::string("graph capture: ") + cudaGetErrorString(ce)) : false;
                }
                cudaError_t ci = cudaSuccess;
                const GraphInstantiateResult ir = instantiate_with_oom_fallback(
                    oom_graph_warned_, ci,
                    [&]() {
                        const cudaError_t e =
                            cudaGraphInstantiateWithFlags(&exec, g, cudaGraphInstantiateFlagUseNodePriority);
                        if (e == cudaSuccess) {
                            const cudaError_t ue = cudaGraphUpload(exec, stream_);
                            if (ue != cudaSuccess) {
                                (void) cudaGraphExecDestroy(exec);
                                exec = nullptr;
                                (void) cudaGetLastError();
                                return ue;
                            }
                            return cudaSuccess;
                        }
                        if (exec) {
                            (void) cudaGraphExecDestroy(exec);
                            exec = nullptr;
                        }
                        (void) cudaGetLastError();
                        return e;
                    },
                    [](cudaError_t e) { return e == cudaSuccess; },
                    [](cudaError_t e) { return e == cudaErrorMemoryAllocation; },
                    [&]() {
                        bool freed = false;
                        if (has_solo_graphs_) {
                            release_solo_graphs();
                            freed = true;
                        }
                        if (has_any_batch_graphs()) {
                            for (int c = 0; c < nc_; ++c)
                                if (bgraphs_[(size_t) c]) bgraphs_[(size_t) c]->clear(stream_on(c));
                            freed = true;
                        }
                        return freed;
                    });
                cudaGraphDestroy(g);
                if (ir.outcome == GraphInstantiateOutcome::Ready) {
                    has_solo_graphs_ = true;
                    break;
                }
                if (ir.outcome == GraphInstantiateOutcome::FallbackEager) {
                    if (ir.warn_eager) {
                        basalt::log::warn("basalt deepseek41",
                                          "graph instantiate out of memory: falling back to eager launch");
                    }
                    // `body()` was only captured (not executed on GPU), so running it eagerly executes the layer once.
                    kernels::PdlScope pdl(pdl_try, /*first_plain=*/true);
                    try {
                        if (!body()) return false;
                    } catch (const std::exception& e) {
                        return fail(e.what());
                    }
                    DS_CUDA(cudaGetLastError());
                    return true;
                }
                if (pdl_try) {
                    basalt::log::warn("basalt deepseek41",
                                      "graph instantiate failed with programmatic dependent launch (%s): recapturing without",
                                      cudaGetErrorString(ci));
                    (void) cudaGetLastError();
                    pdl_force_off_ = true;
                    continue;
                }
                return fail(std::string("graph instantiate: ") + cudaGetErrorString(ci));
            }
        }
        DS_CUDA(core::window_sync::timed_graph_launch(exec, stream_));
        return true;
    }

    void run_router(int il, const float* x, const float* bias, int n_tokens, const RouterArgs& ra, void* st) const {
        RouterArgs ra_use = ra;
        if (rows_[(size_t) card_]) ra_use.fuse_cnt = rows_[(size_t) card_]->router_cnt;
        const DevTensor* g = m_.tensor(il, "ffn_gate_inp.weight");
        if (g && g->type == 30)
            kernels::router_bf16(x, (const uint16_t*) g->ptr, bias, n_tokens, ra_use, rlogits_, ids_, rw_, st);
        else
            router(x, g ? (const float*) g->ptr : nullptr, bias, n_tokens, ra_use, rlogits_, ids_, rw_, st);
    }

    int graph_row(int T) const { return T - 1; }
    bool run_head(int il, int64_t pos, int32_t token, bool with_prev_tail, int T = 1);
    bool run_tail(int il, int64_t pos, int T = 1) {
        return run_graph(tail_g_[(size_t) graph_row(T) * g_.n_layers + il], [&]() { return enqueue_tail(il, pos, stream_, T); });
    }
    bool step_prompt_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                            const std::function<bool()>& stop, std::string& err);
    bool step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err);
    void sync_rewind(int64_t pos, int64_t min_keep = 0);
    // session_batch.cpp
    bool compute_batch_use_vhead(const model::BatchView& v, int R) const;
    bool run_batch_head_body(int R, bool use_vhead, void* st, bool q8_ready = false);
    bool run_batch_head(const model::BatchView& v, int R, void* st);
    bool run_batch_final_head(const model::BatchView& v, int R, bool allow_external_evict);
    bool batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only, bool reset_drafter = true);
    bool overlap_remote_tap_gather(int stage, const model::BatchView& v);
    bool batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage);
    bool batch_layers(const model::BatchView& v);
    bool batch_layers_stage(int stage, const model::BatchView& v);
    // session_batch_graphs.cpp
    void prepare_pred_window(int card, void* st);
    bool can_capture_pred(int il, int R) const;
    bool enqueue_pred_router(int il, int R, void* st);
    void poll_and_prefetch_layer(int il);
    bool enqueue_batch_pre_attn(int il, int R, bool with_prev_tail, bool do_pred, int tap_slot, const HcArgs& hca,
                                bool prev_deferred_wsum = false, bool fuse_attn_q8 = false);
    bool enqueue_batch_post_attn_ffn(int il, int R, bool dev_moe, bool stage_mode, const HcArgs& hca,
                                     const RouterArgs& ra, bool defer_wsum = false);
    bool enqueue_batch_layer_full(int il, int R, bool with_prev_tail, bool dev_moe, bool stage_mode, bool do_pred,
                                  int tap_slot, const HcArgs& hca, const RouterArgs& ra,
                                  bool prev_deferred_wsum = false, bool defer_wsum = false);
    bool enqueue_batch_layer_pre(int il, int R, bool with_prev_tail, bool do_pred, const HcArgs& hca);
    bool enqueue_batch_layer_post(int il, int R, bool dev_moe, const HcArgs& hca, const RouterArgs& ra);
    CardBatchGraphs::StageLaunchStatus run_batch_stage_span(int s_lo, int s_hi, int R, bool first_with_prev_tail,
                                                            const HcArgs& hca, const RouterArgs& ra,
                                                            CardBatchGraphs& bg, CardBatchGraphs::Bucket* bucket,
                                                            int key, bool allow_capture, bool allow_external_evict);
    bool run_batch_layer_graphed(int il, int R, const model::BatchView& v, LayerOps* const* segs, const int* r0,
                                 const int* nr, bool with_prev_tail, bool dev_moe, const HcArgs& hca, const RouterArgs& ra,
                                 CardBatchGraphs& bg, CardBatchGraphs::Bucket* bucket, int key, bool allow_capture,
                                 bool allow_external_evict);
    bool run_batch_final_head_graphed(int R, bool use_vhead, bool allow_external_evict);
    // session_step.cpp
    bool step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out);

    // ---- gpu-mode split: the current card's state stands in the members, the other card's in its CardState (the
    // hy4flash session's pattern). cs_[c] holds card c's state while another card is current; while its own card is,
    // it keeps a stale duplicate and must not be read: use the resolvers below. set_card rotates the two and makes its
    // device current; without a split it does nothing at all.
    struct CardState {
        int dev = 0;
        cudaStream_t stream = nullptr, mix_st = nullptr, row_st = nullptr, eng_st = nullptr;
        cudaEvent_t mix_ev[4] = {}, row_ev[2] = {}, pred_ev[2] = {}, eng_go = nullptr, feat_ev = nullptr,
                    feat_xfer_ev = nullptr, stage_ev = nullptr;
        std::vector<cudaEvent_t> eng_ev;
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
              *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr},
              *hc_ws = nullptr, *rlogits = nullptr, *rw = nullptr;
        int32_t* ids = nullptr;
        void* q8 = nullptr;
        std::vector<float*> erow_d, ekv;
        std::vector<void*> eq8;
        std::vector<cudaGraphExec_t> head_g, tail_g;
        float* dfeat = nullptr;
        core::ExpertTier* lossy = nullptr;
        core::ExpertTier* pred_tier = nullptr;
        std::vector<void*> allocs;
        LayerOps* ops = nullptr;
    };
    // session.cpp
    void set_card(int to);

    struct ToCard {
        Session& s;
        int was;
        ToCard(Session& s, int to) : s(s), was(s.card_) { s.set_card(to); }
        ~ToCard() { s.set_card(was); }
    };

    // One card's pieces, live or stored: never cs_[card_] itself.
    cudaStream_t stream_on(int c) const { return !split_ || c == card_ ? stream_ : cs_[(size_t) c].stream; }
    float* dfeat_on(int c) const { return !split_ || c == card_ ? dfeat_ : cs_[(size_t) c].dfeat; }
    cudaEvent_t feat_ev_on(int c) const { return !split_ || c == card_ ? feat_ev_ : cs_[(size_t) c].feat_ev; }
    cudaEvent_t feat_xfer_ev_on(int c) const {
        return !split_ || c == card_ ? feat_xfer_ev_ : cs_[(size_t) c].feat_xfer_ev;
    }
    cudaEvent_t stage_ev_on(int c) const { return !split_ || c == card_ ? stage_ev_ : cs_[(size_t) c].stage_ev; }
    float* ekv_on(size_t k, int c) const { return !split_ || c == card_ ? ekv_[k] : cs_[(size_t) c].ekv[k]; }
    float* erow_d_on(size_t k, int c) const { return !split_ || c == card_ ? erow_d_[k] : cs_[(size_t) c].erow_d[k]; }
    void* eq8_on(size_t k, int c) const { return !split_ || c == card_ ? eq8_[k] : cs_[(size_t) c].eq8[k]; }
    bool hand_off_out(int cut, int R, int slot, int n_segs, Session* const* segs, const int64_t* pos, const int* nr);
    bool hand_off_in(int cut, int R, int slot, int n_segs, Session* const* segs, const int64_t* pos, const int* nr);
    bool hand_off_rows(int cut, int R, int n_segs, Session* const* segs, const int64_t* pos, const int* nr);
    bool hand_off_out_batch(int cut, const model::BatchView& v, int slot);
    bool hand_off_in_batch(int cut, const model::BatchView& v, int slot);
    bool hand_off_rows_batch(int cut, const model::BatchView& v);
    bool carry_feature_slots(Session& s, int T, int src_card, int dst_card);

    DsModel& m_;
    const Geometry& g_;
    std::vector<cudaGraphExec_t> head_g_, tail_g_;
    core::ExpertTier* lossy_ = nullptr;   ///< in a decode window with --route-tail-skip / --route-prior on: the tier
    static constexpr int kHistoryCap = 4096;
    struct DrawnPack {
        int32_t ids[kDsparkBlock];
        int32_t q_ids[kDsparkBlock * kDsparkQMax];
        float q_p[kDsparkBlock * kDsparkQMax];
        float alpha[kDsparkBlock];
    };
    kernels::SamplerParams sampling_{};
    bool has_sampling_ = false, draw_kernel_ = false;
    int history_len_ = 0;
    int last_alpha_n_ = 0;
    core::HeadDraws draws_;          // the request's bias and the requests on the head rows, on the head card
    int32_t* d_hist_ = nullptr;
    DrawnPack* h_drawn_ = nullptr;   // pinned staging for drawn drafts (per session, uploaded to head_ on sample stream)
    DrawnPack* d_drawn_ = nullptr;   // head_-card device copy of DrawnPack (freed with head_ allocs_)
    cudaStream_t stream_ = nullptr;
    cudaStream_t mix_st_ = nullptr;   // the hyper-connection mixes, a branch of the head
    cudaEvent_t mix_ev_[4] = {};      // its fork and join points: attention sublayer, FFN sublayer
    cudaStream_t row_st_ = nullptr;   // the routed experts' rows, a branch beside the router
    cudaEvent_t row_ev_[2] = {};      // its fork and join
    cudaEvent_t pred_ev_[2] = {};     // pre-attention speculative router lookahead fork and join on row_st_
    core::ExpertTier* pred_tier_ = nullptr;   // non-null while current card window supports speculative expert prefetch
    LayerOps* ops_ = nullptr;                      // the layer state of the card that is current
    std::unique_ptr<LayerOps> op_[kMaxSplitCards]; // one per card, bound to its device and tier
    int nc_ = 1;                                   // the cards the run divides its layers over
    int card_ = 0;                                 // the card the members stand for (always 0 without a split)
    int head_ = 0;                                 // the card that runs the last layer, the head and the draws
    bool split_ = false;
    bool peer_[kMaxSplitCards - 1] = {};           // adjacent cards (c, c+1) can copy P2P
    bool peer_pair_[kMaxSplitCards][kMaxSplitCards] = {};
    uint32_t split_pipe_busy_mask_ = 0;            // bit s = pipeline stage s is currently busy with another microbatch
    CardState cs_[kMaxSplitCards];
    float* h_feat_ = nullptr;                      // the feature rows a stage waits for, per slot and row
    std::shared_ptr<Prefill> prefill_;
    bool short_prompt_ = false;   // prefill_ is a short read's and stays between reads
    bool between_hold_ = false;   // prefill_ is a bounded-lend concurrent workspace kept open across between-window chunks
    int prefill_planned_ = 0;     // power-of-two target_chunk attempted by make_prefill_fit when prefill_ was allocated
    bool in_prompt_ = false;      // a multi-chunk prompt is in flight (more chunks follow)
    int reopen_plan_ = 0;         // a read closed between its chunks for the windows: the tokens its path was planned for
    std::unique_ptr<VisionEncoder> vis_;
    int vis_merge_ = 3, vis_min_pixels_ = 0;
    bool vis_borrowed_ = false;
    std::vector<void*> allocs_;
    std::vector<int32_t> hist_;
    std::string dump_dir_, err_;
    int64_t whole_from_ = 0;   ///< the first position to save at or go back to, after a read that left rows short (prefillp::whole_from)
    int64_t kv_valid_ = 0;     ///< upper bound on valid KV cells in VRAM (zeroed by kv_trim(0) so stale checkpoints cannot mount past it)
    int64_t kv_reserved_ = 0;  ///< positions reserved via kv_back for the active request (preserved across pos == 0 rewind)
    prefillp::RunningGuard running_guard_;
    static constexpr const char* kSkippedRows = "deepseek41: that position's rows were left short by a prompt read: state is saved or resumed only at a read's stop";
    static constexpr const char* kStoppedState = "deepseek41: a mid-chunk stop left partial GPU state: rewind to a checkpoint or start from position 0";
    float *x_ = nullptr, *x2_ = nullptr, *cur_ = nullptr, *normed_ = nullptr, *attn_out_ = nullptr, *moe_out_ = nullptr,
          *sh_out_ = nullptr, *ffn_sum_ = nullptr, *coef_a_ = nullptr, *coef_f_[2] = {nullptr, nullptr},
          *hc_ws_ = nullptr, *rlogits_ = nullptr, *rw_ = nullptr, *logits_ = nullptr;
    float* blogits_ = nullptr;  // a batch window's logits (the card's WindowRows), which each segment's take copies out
    const float* batch_draw_logits_ = nullptr;   // zero-copy source for batch_draw (points into blogits_ or logits_)
    std::shared_ptr<WindowRows> rows_[kMaxSplitCards];   // [card] the window rows every session shares there
    std::shared_ptr<CardBatchGraphs> bgraphs_[kMaxSplitCards];   // [card] bounded per-card batch CUDA graph cache
    float* lp_buf_ = nullptr;   // row_logprobs: its scratch, kLogprobStride floats a row, then the picks
    // per Engram layer: its dequantized rows (mapped host memory) as the host and the kernels see them, the projection's
    // q8_1 scratch and result; the stream a projection one layer ahead runs on, its start and its end per layer
    std::vector<float*> erow_h_, erow_d_, ekv_;
    std::vector<void*> eq8_;
    cudaStream_t eng_st_ = nullptr;
    cudaEvent_t eng_go_ = nullptr;
    std::vector<cudaEvent_t> eng_ev_;
    // per Engram layer: a window's rows as read from the table ([row][column]) and the two reads that fill them
    // (engram_issue); one read's table rows; the slot of the first Engram layer
    std::vector<std::vector<uint8_t>> eraw_;
    std::vector<std::array<ngram::PleReader::Ticket, 2>> eread_;
    std::vector<int32_t> eids_;
    std::vector<uint32_t> erows_;
    size_t efirst_ = 0;
    // row 0 of the next window, made while the drafter runs (prepare_row0): its token, position and n-gram tokens
    bool row0_ = false;
    int32_t row0_token_ = 0;
    int64_t row0_pos_ = 0;
    int32_t row0_prev_[8] = {};
    int32_t* ids_ = nullptr;
    int32_t *am_dev_ = nullptr, *h_next_ = nullptr;
    void *am_ws_ = nullptr, *head_q8_ = nullptr;
    VheadLazyState head_vstate_{};
    bool batch_head_approx_ = false;
    int batch_cert_row0_ = 0;
    int batch_vhead_topp_rows_ = 0;
    std::vector<Session*> batch_vhead_topp_sessions_;
    struct BatchDrawnAlphaSpan {
        Session* s = nullptr;
        int off = 0;
        int n = 0;
    };
    BatchDrawnAlphaSpan batch_drawn_alpha_[kMaxRows]{};
    int batch_drawn_alpha_n_ = 0;
    float* h_emb_ = nullptr;    // a window's embeddings (one stream; broadcast to four on device), pinned
    bool fused_ = false;
    bool use_batch_graphs_ = true;
    bool pdl_force_off_ = false;
    bool has_solo_graphs_ = false;
    bool oom_graph_warned_ = false;
    bool window_cold_ = false;
    double window_capture_ms_ = 0.0;
    void* q8_ = nullptr;
    void invalidate_dfly_tap() {
        dfly_tap_pos0_ = -1;
        dfly_tap_n_ = 0;
        dfly_pending_ = false;
    }

    // the drafter and the main model's side of its feature hand-off
    std::shared_ptr<DsparkDrafter> drafter_;
    std::shared_ptr<DflyDrafter> dfly_;
    float* dfly_hid_ = nullptr;          // [kMaxWindow][n_embd] post-output_norm hidden tap on head_ card
    cudaEvent_t dfly_ev_ = nullptr;      // head_ stream event signaling dfly_hid_ and dfly_sel_ ready
    int64_t dfly_tap_pos0_ = -1;
    int dfly_tap_n_ = 0;
    bool dfly_pending_ = false;
    int dwin_ = 0;               // this session's window in the drafter
    DsparkDraft held_;           // the drafts of a draft_batch, which draft_end returns
    DsparkDraft last_drawn_{};   // last completed draft block (token + proposal distribution for drawn_drafts)
    bool holding_ = false;
    PromptHost::Image* image_ = nullptr;   ///< this slot's image buffers, filled per request
    float* dfeat_ = nullptr;     // [rows][target layers][n_embd]
    float* h_dfeat_ = nullptr;
    int64_t feat_pos0_ = 0;      // the first position of the rows in dfeat_ that await the drafter, and how many
    int feat_n_ = 0;
    bool staged_ = false;        // those rows' latents were made beside their window (DsparkDrafter::stage)
    bool feat_p2p_gathered_ = false;   // upstream remote taps already gathered onto dfeat_on(drafter_card_) on drafter_->stream()
    void clear_feat_stage_state() {
        staged_ = false;
        feat_p2p_gathered_ = false;
    }
    int feat_last_ = -1;               // the drafter's last target layer
    int feat_first_on_[kMaxSplitCards] = {-1, -1, -1, -1};  // its first target layer on each card: where that card's taps begin
    int feat_last_on_[kMaxSplitCards] = {-1, -1, -1, -1};   // its last target layer on each card: where feat_ev_ is recorded
    bool feat_ev_ready_[kMaxSplitCards] = {};               // feat_ev_on(c) was recorded after the latest tap on card c
    std::vector<int> feat_layers_;   // the target layer behind each feature slot (-1: none)
    int drafter_dev_ = -1;           // the device the shared drafter runs on
    int drafter_card_ = 0;           // the card whose rows its stages read (the head card, or card 0 of a split)
    cudaEvent_t feat_ev_ = nullptr;          // the last target layer's rows are in dfeat_
    cudaEvent_t feat_xfer_ev_ = nullptr;     // this card's feature rows crossed the cut (order only, never host-synced)
    cudaEvent_t stage_ev_ = nullptr;         // this session's reserve/stage_token work landed on stream_on(card)
    int tap_rows_ = 0;           // the rows the running prompt chunk leaves in dfeat_
};

}  // namespace basalt::models::deepseek41
