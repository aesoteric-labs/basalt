// src/models/deepseek41/ops_kernels_internal.hpp - KernelOps, the layer ops built from the kernel groups' entry points: attention
// (window ring, compressor, indexer, query path, sparse MQA, grouped output) with per-layer state owned here. With
// gpu-mode split one instance runs one card: it allocates only its own layers' state, on that card's device.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/dense_dispatch.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "models/deepseek41/dev_moe.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/vision_room.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace basalt::models::deepseek41 {

namespace ops_kernels_detail {

constexpr uint64_t kModuleRoom = 7ull << 27;    // kernel modules still to load when the tier opens
constexpr uint64_t kStqModuleRoom = 2ull << 27; // compact module reserve for STQ/EXL3 packs (no MMQ instances, whole-stage graphs)
// One layer's GPU plan for the grouped expert kernel, uploaded with a single copy.
struct ExpertPlan {
    unsigned long long ptr[8];
    int32_t start[16];
    int32_t ng[4];
    int32_t dst[8];
    int32_t tok[8];
};

// Entries of a window's lookup: a batch window's rows, at most kMaxK routed experts each.
constexpr int kLookupK = kMaxRows * 8;
static_assert(kLookupK <= kWindowRowPtrs, "a window's entries fit its row pointers");
static_assert(kAttnMaxRows == kMaxRows, "the projections take a batch window's rows");
/// A mapped id not written yet (-1 is an entry --route-tail-skip dropped).
constexpr int32_t kIdPending = INT32_MIN;

// Joins a started CPU share on every way out of a layer's experts.
struct CpuJoin {
    core::ExpertTier* tier = nullptr;
    ~CpuJoin() { now(); }
    void now() {
        if (tier) tier->finish_cpu();
        tier = nullptr;
    }
};

// The word a layer's weighted sum waits for is core::JoinWord: the host raises it once the CPU's and the second
// card's rows landed, or on any way out, so the stream never waits for good.

// Raises an armed second-card share on every way out before its plan, so the card never waits for good (the share
// then has nothing to do).
struct PeerArm {
    core::PeerExperts* peer = nullptr;
    ~PeerArm() {
        std::string e;
        if (peer) peer->raise(0, nullptr, nullptr, e);
    }
};

// Drains a raised second-card share on every way out (declared after JoinWord so peer P2P writes to ex_rows_ finish
// before JoinWord unblocks main-GPU readers or ex_rows_ can be reused/freed on error paths).
struct PeerFinish {
    core::PeerExperts* peer = nullptr;
    ~PeerFinish() {
        std::string e;
        if (peer) (void) peer->finish(nullptr, e);
    }
    bool now(std::string& err) {
        if (!peer) return true;
        core::PeerExperts* p = peer;
        peer = nullptr;
        return p->finish(nullptr, err);
    }
};

// A window's plan: the distinct experts of its rows, each with the rows it computes.
struct WindowPlan {
    unsigned long long ptr[core::ExpertTier::kMaxK];
    int32_t start[core::ExpertTier::kMaxK + 2];
    int32_t ng[4];
    int32_t dst[kLookupK];
    int32_t tok[kLookupK];
};
static_assert(sizeof(ExpertPlan) <= 4 * kPutWords, "a token's plan fits one put_words launch");
constexpr int kMaxPlanBuckets = 8;   // distinct (gu_type, d_type) buckets per v8 layer launch without aliasing
constexpr size_t kPlanSlotBytes = (std::max(sizeof(ExpertPlan), sizeof(WindowPlan)) + 255) & ~(size_t) 255;
constexpr int kMaxKvSources = 8;     // max distinct kv-source layers resident on one card (4 in DeepSeek-V4.1)
constexpr int kMaxIdxSources = 8;    // max distinct index-source layers resident on one card (8 in DeepSeek-V4.1)

// Header of the per-card device-resident batch attention table uploaded once per card per batch window.
// Immediately followed in memory by `nl_card * kMaxRows` void* ring pointers (card-local layer index * kMaxRows + seg).
struct alignas(16) BatchAttnMetaHeader {
    uint8_t row_seg[kMaxRows];
    uint8_t row_local[kMaxRows];
    uint8_t seg_nr[kMaxRows];
    uint8_t pad_u8_[kMaxRows];
    int32_t wpos[kMaxRows];
    const int32_t* dpos_base[kMaxRows];
    void* comp_kv[kMaxKvSources][kMaxRows];
    void* comp_ik[kMaxKvSources][kMaxRows];
    float* st_kv[kMaxKvSources][kMaxRows];
    float* st_sc[kMaxKvSources][kMaxRows];
    void* cws_l[kMaxKvSources][kMaxRows];
    int32_t* dfly_sel[kMaxIdxSources][kMaxRows];
};
static_assert(sizeof(BatchAttnMetaHeader) % 16 == 0, "BatchAttnMetaHeader keeps ring pointer array aligned");

// Layer roles: the kv source whose compressed rows a layer reads (derived from ctxp::kSplitCuts so split cuts and
// kv_source cannot drift), and the latest index source at or below it.
inline int kv_source(int il) {
    int s = -1;
    for (int b : ctxp::kSplitCuts)
        if (b <= il) s = b;
    return s;
}
inline IndexMode index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }

// What every session's ops share on one card (DsModel::ops_scratch): a window's attention rows, the experts' staging and
// the shared expert's graphs. Windows run one at a time, each to its end, so one set serves every session; it is sized
// for a batch window of DsModel::batch_rows() rows.
struct CardScratch {
    int dev = 0;
    std::vector<void*> dev_allocs, host_allocs;
    void *xq = nullptr, *xq2 = nullptr, *cws = nullptr;
    float *kvraw = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr, *oa = nullptr, *mws = nullptr;
    float *idx_iq = nullptr, *idx_iw = nullptr;
    int mws_cap = kMaxT;
    int32_t *ids = nullptr, *idn = nullptr, *cand = nullptr, *cand_n = nullptr, *wpos = nullptr;
    float *sh_g = nullptr, *sh_u = nullptr;
    void *sh_q1 = nullptr, *sh_q2 = nullptr;
    // Card-shared RoPE frequency tables and device-indirect batch attention metadata table (zero per-session pointers).
    float* freq[2] = {nullptr, nullptr};
    int il_lo = 0, nl_card = 0, n_kv_src = 0, n_idx_src = 0;
    int kv_src_layers[kMaxKvSources] = {};
    int idx_src_layers[kMaxIdxSources] = {};
    std::vector<int> layer_kv_slot;    // [nl_card] -> slot in 0..n_kv_src-1, or -1 for window-only layers
    std::vector<int> layer_idx_slot;   // [nl_card] -> slot in 0..n_idx_src-1, or -1 for non-indexing layers
    bool has_dfly_tap = false;
    size_t attn_meta_bytes = 0;
    uint8_t *d_attn_meta = nullptr, *h_attn_meta = nullptr;
    // the experts' staging, made with the card's tier
    bool experts = false;
    bool has_exl3 = false, has_gguf = false, has_v8 = false;
    void *ex_plan = nullptr, *ex_plan2 = nullptr, *ex_xq = nullptr, *ex_xf32 = nullptr, *ex_scr = nullptr, *d_plan_host = nullptr;
    float* ex_rows = nullptr;
    ExpertPlan* h_plan = nullptr;
    int32_t *h_ids = nullptr, *d_ids_host = nullptr;
    float *h_w = nullptr, *d_w_host = nullptr;       // mapped router weights for on-peer weighted top-K reduction
    uint32_t *h_join = nullptr, *d_join = nullptr;   // the word a layer's weighted sum waits for (mapped)
    uint32_t join_seq = 0;                           // the value it was last armed with
    bool ids_read = false;                           // a layer took the mapped ids and has not cleared them yet
    std::vector<cudaGraphExec_t> share_g;            // [layer * (kMaxK + 1) + experts on the card]
    bool share_g_oom_warned = false;
    // Device-side STQ PAIR1 MoE inside CUDA graphs (allocated once per card in ensure_tier).
    bool dev_moe_ready = false;
    bool all_layers_dev_stq = false;
    std::vector<uint8_t> layer_dev_stq;              // [nl_card] 1 iff all experts in card-local layer are PAIR1 STQ
    kernels::Exl3ExpertDesc* dev_v8_descs = nullptr; // [nl_card * n_expert] device descriptors
    Ds41DevMoePlan* d_dev_plan = nullptr;            // device hit plan written by ds41_dev_moe_plan_kernel
    uint32_t* d_dev_gen = nullptr;                   // device window generation word read by ds41_dev_moe_plan_kernel
    uint64_t* h_dev_status = nullptr;                // [nl_card * kDevStatusStride] mapped pinned host status words
    uint64_t* d_dev_status = nullptr;                // device alias of h_dev_status
    uint32_t dev_moe_gen = 0;                        // monotonic window generation (never 0 after first window)
    uint32_t dev_all_main_gen = 0;                   // generation of deferred all-on-main hit counts in dev_all_main_mask
    uint64_t dev_all_main_mask = 0;                  // bit li = layer li skipped host sync and awaits hit harvest
    // Whole-stage CUDA graph doorbell state (allocated lazily once per card in prepare_dev_moe_window).
    bool stage_db_attempted = false;
    bool stage_db_ready = false;
    cudaStream_t miss_st = nullptr;                  // side stream for miss-layer expert kernels + wsum + signal_done
    int32_t *h_ids_stage = nullptr, *d_ids_stage = nullptr;       // [nl_card * kLookupK] per-layer mapped host IDs
    float *h_w_stage = nullptr, *d_w_stage = nullptr;             // [nl_card * kLookupK] per-layer mapped host weights
    uint32_t *h_miss_ready = nullptr, *d_miss_ready = nullptr;    // [nl_card * kDevDoorbellStride] GPU->host ready
    uint32_t *h_miss_abort = nullptr, *d_miss_abort = nullptr;    // [1] host->GPU per-card abort generation
    uint32_t* d_miss_done = nullptr;                              // [nl_card * kDevDoorbellStride] miss_st->stream_
    // 2-layer folded lookahead (`il -> il + 2`) scratch, allocated only when RAM experts exist on this card.
    bool la2_ready = false;
    float *d_la2_x = nullptr, *d_la2_rlogits = nullptr, *d_la2_rw = nullptr;
    int32_t* d_la2_ids = nullptr;
    uint32_t* d_la2_router_cnt = nullptr;
    int32_t *h_la2_ids = nullptr, *d_la2_ids_host = nullptr;      // [nl_card * kDevPredMaxMisses]
    uint64_t *h_la2_status = nullptr, *d_la2_status = nullptr;    // [nl_card * kDevStatusStride]
    double la2_overlap_ms = 0.0;                                  // EMA of 1-layer attention/pre-FFN overlap window
    ~CardScratch() {
        core::OnDevice here(dev);
        if (miss_st) cudaStreamDestroy(miss_st);
        for (cudaGraphExec_t e : share_g)
            if (e) cudaGraphExecDestroy(e);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }
    bool alloc(void** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        dev_allocs.push_back(v);
        *p = v;
        return true;
    }
    bool host(void** p, size_t bytes, unsigned flags) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, flags) != cudaSuccess) return false;
        host_allocs.push_back(v);
        *p = v;
        return true;
    }
};

// The card's expert staging (made with its tier, once for every session): its buffers' bytes, by the pack's layer kinds.
struct Staging {
    bool exl3 = false, gguf = false, v8 = false;
    size_t xq = 0, xf32 = 0, scr = 0, rows = 0, plan = 0, dev_blob = 0;
};
inline Staging expert_staging(const DsModel& m) {
    const Geometry& g = m.geo();
    const int rows = m.batch_rows();
    const int routed = rows * g.n_used;
    Staging st;
    for (const ExpertLayer& el : m.pack().experts) {
        const bool ex = layer_is_exl3(el);
        st.exl3 = st.exl3 || ex;
        st.gguf = st.gguf || !ex;
        st.v8 = st.v8 || el.has_per_expert();
    }
    st.plan = (size_t) (st.v8 ? kMaxPlanBuckets : 1) * kPlanSlotBytes;
    st.scr = kernels::native_expert_scratch_bytes(routed, g.n_ff_exp);
    if (st.exl3) st.scr = std::max(st.scr, kernels::exl3_expert_scratch_bytes(routed, g.n_embd, g.n_ff_exp));
    st.xq = st.gguf ? kernels::native_q8_1_bytes(g.n_embd, rows) : 0;
    st.xf32 = st.exl3 ? (size_t) rows * (size_t) g.n_embd * sizeof(float) : 0;
    st.rows = (size_t) routed * g.n_embd * 4;
    if (st.exl3 && g.n_expert > 0 && g.n_expert <= kDevMoeMaxExperts) {
        const auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
        st.dev_blob = al256((size_t) g.n_layers * (size_t) g.n_expert * sizeof(kernels::Exl3ExpertDesc)) +
                      al256(sizeof(Ds41DevMoePlan)) + 256u;
    }
    return st;
}
// The staging's device bytes: all buffers packed into one 256B-aligned slab (rounded once to 2 MiB), plus 2 MiB for
// ExpertTier::dev_ptab_ when EXL3 is active.
inline uint64_t staged_bytes(const Staging& st) {
    const auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    const auto up = [](size_t b) { return (uint64_t) (b + (2u << 20) - 1) / (2u << 20) * (2u << 20); };
    const size_t slab = al256(st.xq) + al256(st.xf32) + al256(st.scr) + al256(st.rows) + 2 * al256(st.plan) +
                        al256(st.dev_blob) + 256u;
    return up(slab) + (st.exl3 ? (2ull << 20) : 0ull);
}

}  // namespace ops_kernels_detail
using namespace ops_kernels_detail;

class KernelOps final : public LayerOps {
public:
    KernelOps(const DsModel& m, int card)
        : m_(m), card_(card), dev_(m.card_device(card)), tier_lo_(m.tier_lo(card)), g_(m.geo()), ctx_((int) m.context()),
          fmt_(m.cache_format()), lat_b_(ctxp::latent_row_bytes(fmt_)), idx_b_(ctxp::index_row_bytes(fmt_)) {}
    // ops_kernels.cpp
    ~KernelOps() override;
    bool init(uint64_t extra_fixed, std::string& err);
    bool shared_scratch();
    /// The device bytes of a session's fixed region of card `card`'s pool (init): the layers' positions, each of the card's
    /// layers' window ring, its kv-source layers' compressor state, and `extra_fixed` bytes of the session's own rows.
    static uint64_t fixed_bytes(const DsModel& m, int card, uint64_t extra_fixed);

    // each primary-owned kv-source layer's latents and index keys, in layer order (excludes read-only replicas so
    // parked conversations stay 100% compatible with 1/2-GPU layouts with zero duplicate host/disk bytes)
    bool owns_kv(int il) const {
        return il >= 0 && il < g_.n_layers && m_.card_of(il) == card_ && ctxp::owns_cache(il, g_.compress_ratio[(size_t) il]);
    }
    bool replicates_kv(int il) const { return m_.card_replicates_kv(card_, il); }
    template <class Fn>
    void each_cache(int64_t positions, Fn fn) const {
        for (int il = 0; il < g_.n_layers; ++il) {
            if (!owns_kv(il) || pk_[(size_t) il].empty()) continue;
            const uint64_t rows = (uint64_t) positions / (uint64_t) g_.compress_ratio[(size_t) il] + 1;
            fn(comp_kv_[(size_t) il], rows * lat_b_);
            fn(comp_ik_[(size_t) il], rows * idx_b_);
        }
    }
    size_t cache_bytes(int64_t positions) const override;
    bool save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) override;
    bool restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) override;
    bool share_prefix_from(LayerOps& src, int64_t positions, void* stream, std::string& err) override;
    bool ensure_writable(int64_t from_pos, int64_t to_pos, void* stream, std::string& err) override;
    size_t turn_bytes() const override;
    void turn_regions(std::vector<core::DeviceRegion>& out) const override;

    void turn_restored() override { win_n_ = 0; }
    void reset() override;

    void begin_token(int64_t, int n_tokens) override {
        if (tier_) tier_->begin_token(n_tokens);
    }
    void end_window() override {
        harvest_dev_moe_hits();
        if (tier_)
            tier_->pump(-1, tier_->peers().empty() ? kDevMoeStagePumpMaxPieces : core::ExpertTier::kAllPieces);
    }
    bool attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int,
                         void* stream, std::string& err) override;
    bool open_batch(int max_tokens, std::string& err, int attn_sub_cap = 0) override;
    void close_batch() override;
    bool batch_open(std::string& err) const;
    bool prepare_attn_batch_segments(const BatchAttnSeg* segs, int n_segs, void* stream, std::string& err) override;
    bool attention_batch_segment(int il, LayerOps& owner, int64_t pos0, int row0, int n_tokens, const float* x,
                                 float* out, void* stream, std::string& err) override;

    bool compress_batch(int il, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) override {
        return ensure_positions(pos0 + n_tokens, err) && ensure_writable(pos0, pos0 + n_tokens, stream, err) &&
               batch_open(err) && batch_->compress_only(il, pos0, n_tokens, x, stream, err);
    }
    bool stage_token(int64_t pos, int T, void* stream, std::string& err) override;
    void commit_window(int64_t next_pos, void* stream) override;
    bool attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err) override;

    bool shared_expert_window(int il, int T, const float* x, float* out, void* stream, std::string& err,
                              bool x_q8_ready = false) override {
        return shared_impl(il, T, x, out, stream, err, x_q8_ready);
    }
    void* attn_input_q8_buf() const override { return xq_; }
    void* shared_input_q8_buf() const override { return sh_q1_; }
    float* expert_input_f32_buf() const override {
        return (ex_xf32_ && !ex_xq_) ? static_cast<float*>(ex_xf32_) : nullptr;
    }
    float* expert_input_host_buf() const override {
        return (d_x_host_ && ex_xf32_ && !ex_xq_) ? d_x_host_ : nullptr;
    }
    bool dev_moe_wsum_views(const float*& ex_rows, const int32_t*& d_n_misses) const override {
        if (!sc_ || !sc_->dev_moe_ready || !sc_->d_dev_plan || !ex_rows_) return false;
        ex_rows = ex_rows_;
        d_n_misses = &sc_->d_dev_plan->n_misses;
        return true;
    }
    bool graph_capable() const override { return true; }
    bool ensure_positions(int64_t positions, std::string& err) override;
    bool positions_backed(int64_t positions) const override;
    int64_t backed_positions() const override { return backed_positions_; }
    bool kv_pool_short() const override { return pool_short_; }
    void clear_kv_pool_short() override { pool_short_ = false; }

    void trim_positions(int64_t min_keep = 0) override {
        trim_to(m_.rewind_keep_positions(backed_positions_, min_keep, card_));
    }
    void trim_to(int64_t keep) override;
    void reclaim_kv_loan() override;
    uint64_t kv_backing() const override;
    bool stage_positions(int64_t pos0, int T, void* stream);
    bool attention(int il, int64_t pos, int32_t token, const float* x, float* out, void* stream,
                   std::string& err) override;
    // ops_kernels_attn.cpp
    CompressArgs compress_args(int il);
    bool attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err);
    bool attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const int32_t* pos,
                        const float* x, float* out, void* stream, std::string& err) override;
    const int32_t* window_positions(const int32_t* pos, int rows, void* stream) override;
    bool stage_batch_attn(int n_segs, LayerOps* const* segs, const int* row0, const int* nr, const int32_t* pos,
                          int rows, void* stream, std::string& err) override;
    bool attn_layer_capturable(int il) const override;
    bool attention_rows_full_graph(int il, int rows, const float* x, float* out, void* stream,
                                   std::string& err, bool x_q8_ready = false) override;
    bool attention_rows_pre_graph(int il, int rows, const float* x, void* stream, std::string& err,
                                  bool x_q8_ready = false) override;
    bool attention_rows_mid_eager(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* nr, int rows,
                                  const float* x, void* stream, std::string& err) override;
    bool attention_rows_post_graph(int il, int rows, float* out, void* stream, std::string& err) override;

    uint8_t* comp_kv_ptr(int il) const override {
        return (il >= 0 && (size_t) il < comp_kv_.size()) ? comp_kv_[(size_t) il] : nullptr;
    }
    uint8_t* comp_ik_ptr(int il) const override {
        return (il >= 0 && (size_t) il < comp_ik_.size()) ? comp_ik_[(size_t) il] : nullptr;
    }
    int32_t* decode_cand_ids() const override { return cand_; }
    int32_t* decode_cand_n() const override { return cand_n_; }
    int32_t* batch_cand_ids() const override { return batch_ ? batch_->cand_ids() : nullptr; }
    int32_t* batch_cand_n() const override { return batch_ ? batch_->cand_n() : nullptr; }

    void* fixed_extra() const override { return extra_; }
    bool attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t* qpos,
                   const float* x, float* out, void* stream, std::string& err);
    Staging staging() const { return expert_staging(m_); }
    core::ExpertTier::Reserve tier_reserve() const { return m_.tier_reserve(card_); }
    bool ensure_tier(std::string& err);

    core::ExpertTier* expert_tier(std::string& err) override { return ensure_tier(err) ? tier_.get() : nullptr; }
    void stage_rows(int T, const float* x, void* stream) override;
    void stage_rows_mapped(int T, const float* x, void* stream) override;

    void stage_ids(int T, const int32_t* ids, void* stream, const float* weights = nullptr) override {
        if (weights != nullptr && tier_ && !tier_->peers().empty() && d_w_host_ != nullptr)
            copy_words(weights, d_w_host_, T * g_.n_used, stream);
        copy_words(ids, d_ids_host_, T * g_.n_used, stream);   // after the rows: the host goes on once all of them landed
    }
    bool routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                        std::string& err) override;
    bool routed_experts_staged(int il, const float*, const int32_t*, const float* w, float* out, void* stream,
                               std::string& err) override;
    bool routed_and_shared_staged(int il, const float*, const int32_t*, const float* w, float* out, float* shared_out,
                                  void* stream, std::string& err) override;
    // Miss handoff context passed into routed_shared_window_impl while a whole-stage CUDA graph is paused on stream_.
    struct StageMissHandoff {
        const int32_t* ids_src = nullptr;
        const float* w_src = nullptr;
        cudaStream_t main_stream = nullptr;
        cudaStream_t miss_stream = nullptr;
        const volatile uint32_t* h_ready = nullptr;
        uint32_t* d_done = nullptr;
        uint32_t gen = 0;
    };
    // ops_kernels_routed.cpp
    bool routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                              std::string& err) override;
    bool routed_shared_window_impl(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                                   bool dev_hits_done, const StageMissHandoff* handoff, std::string& err);
    // ops_kernels_dev_moe.cpp
    bool dev_moe_eligible(int il, int T) const override;
    bool dev_moe_stage_ready() const override;
    void ensure_stage_doorbell();
    void ensure_la2_scratch();
    void try_fire_la2_target(int target_il, uint32_t gen, uint64_t& fired_mask);
    void prepare_dev_moe_window(void* stream) override;
    bool enqueue_dev_moe_graph_impl(int il, int T, const float* x, const int32_t* ids, const float* w, float* sh_out,
                                    float* ffn_sum, void* stream, bool stage_mode, bool x_q8_ready, bool defer_wsum,
                                    const float* residual, std::string& err);
    bool enqueue_dev_moe_graph(int il, int T, const float* x, const int32_t* ids, const float* w, float* sh_out,
                               float* ffn_sum, void* stream, std::string& err, bool x_q8_ready = false,
                               bool defer_wsum = false, const float* residual = nullptr) override;
    bool enqueue_dev_moe_stage_layer(int il, int T, const float* x, const int32_t* ids, const float* w, float* sh_out,
                                     float* ffn_sum, void* stream, std::string& err, bool x_q8_ready = false,
                                     bool defer_wsum = false, const float* residual = nullptr) override;
    void enqueue_dev_moe_stage_wait(int il, void* stream) override;
    void abort_dev_moe_stage(uint32_t gen, cudaStream_t main_st);
    bool serve_dev_moe_stage(int il_lo, int il_hi, int T, const float* w, float* out, float* shared_out, void* stream,
                             const DevMoeStagePred* pred, std::string& err) override;
    bool finish_dev_moe_layer(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                              std::string& err) override;
    void harvest_dev_moe_hits() override;
    void set_routed_overlap(bool (*fn)(void*), void* ctx) override {
        overlap_fn_ = fn;
        overlap_ctx_ = ctx;
    }
    void await_ids(cudaStream_t st, int n_ids);
    bool routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                    std::string& err);
    bool shared_expert(int il, const float* x, float* out, void* stream, std::string& err) override {
        return shared_impl(il, 1, x, out, stream, err, false);
    }
    bool shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err,
                     bool x_q8_ready = false);

private:
    /// The rows layer `il`'s caches hold for `positions` positions.
    int64_t rows_of(int il, int64_t positions) const { return (int64_t) ctxp::cache_rows(positions, g_.compress_ratio[(size_t) il]); }
    /// What `to` queues from now on runs after what `from` has queued so far (a branch's fork or join).
    static bool after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
        return cudaEventRecord(ev, from) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess;
    }
    bool shared_iws(size_t bytes);
    bool alloc(void** p, size_t bytes);
    static bool oom(std::string& err);

    const DsModel& m_;
    const int card_, dev_;      // the card this instance runs, and its CUDA device (0 and the main device with one card)
    const int tier_lo_;         // the global layer its tier's layer 0 covers: a call's tier index is il - tier_lo_
    const Geometry& g_;
    std::shared_ptr<AttnBatch> batch_;
    std::vector<void*> allocs_;
    std::vector<uint8_t*> ring_, comp_kv_, comp_ik_;
    std::vector<core::PooledKv> pk_;   // [layer] a kv-source layer's comp_kv_ and comp_ik_, counted in rows
    core::PooledKv fixed_;             // the conversation's rings, compressor state and positions (and the session's add_fixed)
    std::shared_ptr<CardScratch> sc_;  // the card's scratch every session's ops share
    void* extra_ = nullptr;            // the session's own bytes of fixed_ (make_kernel_ops' extra_fixed)
    int64_t backed_positions_ = 0;
    bool pool_short_ = false;          // the last ensure_positions found the KV pool short
    bool lent_here_ = false;   // ensure_positions lent the tier's slots; stage_token takes back what is left
    int ctx_ = 0;
    CacheFormat fmt_ = CacheFormat::Fp8;   // the caches' rows (--kv)
    uint64_t lat_b_ = 0, idx_b_ = 0;       // a compressed row's and an index key's bytes
    std::vector<float*> st_kv_, st_sc_;
    float* freq_[2] = {nullptr, nullptr};
    RopeTable rope_[2];
    // the attention's branches beside the query path: the window latent then the selection; the compressor and the
    // indexer's head weights
    cudaStream_t br_[2] = {nullptr, nullptr};
    cudaEvent_t br_ev_[6] = {};
    void *xq_ = nullptr, *xq2_ = nullptr, *cws_ = nullptr, *iws_ = nullptr;
    size_t iws_bytes_ = 0;
    std::shared_ptr<void> iws_hold_;   // the card's shared workspace iws_ points into
    float *kvraw_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *attn_ = nullptr, *oa_ = nullptr, *mws_ = nullptr;
    float *idx_iq_ = nullptr, *idx_iw_ = nullptr;
    int mws_cap_ = kMaxT;
    void *ex_plan_ = nullptr, *d_plan_host_ = nullptr, *ex_xq_ = nullptr, *ex_xf32_ = nullptr, *ex_scr_ = nullptr;
    void* ex_plan2_ = nullptr;
    float* ex_rows_ = nullptr;
    ExpertPlan* h_plan_ = nullptr;
    float *h_x_ = nullptr, *h_rows_ = nullptr, *d_rows_ = nullptr, *d_x_host_ = nullptr;
    int32_t *h_ids_ = nullptr, *h_pos_ = nullptr, *d_ids_host_ = nullptr;
    float *h_w_ = nullptr, *d_w_host_ = nullptr;
    uint32_t *h_join_ = nullptr, *d_join_ = nullptr;   // the word a layer's weighted sum waits for (mapped)
    int64_t staged_pos_ = -1;
    std::shared_ptr<core::ExpertTier> tier_;
    static constexpr int kMaxK = 8;                 // routed experts of a token
    float *sh_g_ = nullptr, *sh_u_ = nullptr;
    void *sh_q1_ = nullptr, *sh_q2_ = nullptr;
    static constexpr int kPosStride = 4 * kMaxT;   // per layer: pos, window start, window rows, visible compressed rows
    std::vector<void*> cws_l_;                      // [layer] compressor workspace of a window, kept until its commit
    int staged_T_ = 1;
    int win_n_ = 0;
    int64_t win_pos0_ = 0;
    bool enable_dfly_tap(const std::vector<int>& index_layers, std::string& err) override {
        core::OnDevice here(dev_);
        dfly_idx_layers_ = index_layers;
        if (dfly_idx_layers_.empty()) return true;
        if (!dfly_sel_) {
            const size_t n_ints = dfly_idx_layers_.size() * (size_t) kMaxT * kTopK;
            if (!alloc((void**) &dfly_sel_, n_ints * sizeof(int32_t))) {
                err = "deepseek41: out of device memory for DFly2 indexer tap";
                return false;
            }
        }
        if (sc_ && !sc_->has_dfly_tap) {
            sc_->has_dfly_tap = true;
            if (m_.batch_graphs(card_)) {
                cudaDeviceSynchronize();
                (void) m_.release_batch_graphs(card_);
            }
        }
        return true;
    }
    bool dfly_view(int kv_layer, int idx_slot, int row, DflyView& out) const override {
        if (!dfly_sel_ || kv_layer < 0 || kv_layer >= g_.n_layers || idx_slot < 0 ||
            (size_t) idx_slot >= dfly_idx_layers_.size() || row < 0 || row >= kMaxT)
            return false;
        const int ks = kv_source(kv_layer);
        if (!ring_[(size_t) kv_layer] || !comp_kv_[(size_t) ks]) return false;
        out.win = ring_[(size_t) kv_layer];
        out.comp = comp_kv_[(size_t) ks];
        out.sel = dfly_sel_ + ((size_t) idx_slot * kMaxT + (size_t) row) * kTopK;
        out.fmt = fmt_;
        out.win_cap = kWindowSlots;
        return true;
    }

    int32_t *dpos_ = nullptr, *ids_ = nullptr, *idn_ = nullptr, *cand_ = nullptr, *cand_n_ = nullptr;
    bool (*overlap_fn_)(void*) = nullptr;
    void* overlap_ctx_ = nullptr;
    int32_t* dfly_sel_ = nullptr;
    std::vector<int> dfly_idx_layers_;
};

}  // namespace basalt::models::deepseek41
