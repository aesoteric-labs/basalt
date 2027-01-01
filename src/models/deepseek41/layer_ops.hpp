// src/models/deepseek41/layer_ops.hpp - the parts of a layer that other kernel groups provide: attention, the routed
// experts and the shared expert. The layer loop calls these; the default implementation reports what is missing.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
}

namespace basalt::models::deepseek41 {

class DsModel;

// True for the expert types that run through the EXL3 / STQ kernels.
inline bool is_exl3_type(int t) {
    return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
}
inline bool layer_is_exl3(const ExpertLayer& el) {
    if (is_exl3_type(el.gu_type)) return true;
    for (int t : el.expert_gu_type)
        if (is_exl3_type(t)) return true;
    return false;
}

// The latest index source at or below layer il (-1 before the first).
inline int index_source(int il) {
    int s = -1;
    for (int c : {2, 8, 14, 20, 24, 28, 32, 36})
        if (c <= il) s = c;
    return s;
}

class LayerOps {
public:
    virtual ~LayerOps() = default;
    /// Attention of `layer` for the token at `pos`. `x` is the normed sublayer input [n_embd] (device); the result
    /// goes to `out` [n_embd] (device), after the output projection.
    virtual bool attention(int layer, int64_t pos, int32_t token, const float* x, float* out, void* stream,
                           std::string& err) = 0;
    /// Routed experts: `ids` [k] and `weights` [k] (device, weights already scaled) over the normed input `x`;
    /// the weighted sum goes to `out` [n_embd] (device). Stages its row and ids itself.
    virtual bool routed_experts(int layer, const float* x, const int32_t* ids, const float* weights, float* out,
                                void* stream, std::string& err) = 0;
    /// The shared expert over `x`; the result goes to `out` [n_embd] (device).
    virtual bool shared_expert(int layer, const float* x, float* out, void* stream, std::string& err) = 0;
    /// routed_experts after stage_rows and stage_ids of the same layer ran on the stream (the default runs routed_experts).
    virtual bool routed_experts_staged(int layer, const float* x, const int32_t* ids, const float* weights, float* out,
                                       void* stream, std::string& err) {
        return routed_experts(layer, x, ids, weights, out, stream, err);
    }
    /// routed_experts_staged plus the shared expert: `out` = routed sum + shared result, with `shared_out` as the
    /// shared expert's scratch. An implementation may run the shared expert while the experts' host phase is in flight.
    virtual bool routed_and_shared_staged(int layer, const float* x, const int32_t* ids, const float* weights,
                                          float* out, float* shared_out, void* stream, std::string& err);
    /// The same three ops over T consecutive prompt tokens at pos0.. (x, out: [T][n_embd]; ids, weights: [T][k]).
    /// The defaults run the single-token ops one after another; an implementation may batch them.
    virtual bool attention_batch(int layer, int64_t pos0, int n_tokens, const int32_t* tokens, const float* x,
                                 float* out, int n_embd, void* stream, std::string& err);
    virtual bool routed_experts_batch(int layer, int64_t pos0, int n_tokens, const float* x, const int32_t* ids,
                                      const float* weights, int k, float* out, int n_embd, void* stream,
                                      std::string& err);
    virtual bool shared_expert_batch(int layer, int64_t pos0, int n_tokens, const float* x, float* out, int n_embd,
                                     void* stream, std::string& err);
    /// Only what later layers read of T tokens' attention at `layer`: the compressed latents and index keys, in place of
    /// attention_batch for rows no later token's attention can reach.
    virtual bool compress_batch(int layer, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) {
        (void) layer; (void) pos0; (void) n_tokens; (void) x; (void) stream;
        err = "deepseek41: this layer ops implementation has no batched compressor";
        return false;
    }
    /// The workspaces of attention_batch and compress_batch for chunks of up to `max_tokens`: a prompt's, opened and
    /// released with its other workspaces so the expert tier plans for them. Optional `attn_sub_cap` (< `max_tokens`)
    /// keeps fixed dense/MQA/indexer scratch compact for joined-chunk MoE prefill.
    virtual bool open_batch(int max_tokens, std::string& err, int attn_sub_cap = 0) {
        (void) max_tokens; (void) err; (void) attn_sub_cap;
        return true;
    }
    virtual void close_batch() {}
    /// Segment bounds for a multi-prompt coalesced prefill batch sharing this ops' open AttnBatch workspace.
    struct BatchAttnSeg {
        int64_t pos0 = 0;
        int row0 = 0;
        int n_tokens = 0;
    };
    virtual bool prepare_attn_batch_segments(const BatchAttnSeg* segs, int n_segs, void* stream, std::string& err) {
        (void) segs; (void) n_segs; (void) stream;
        err = "deepseek41: multi-segment batch attention not implemented";
        return false;
    }
    virtual bool attention_batch_segment(int layer, LayerOps& owner, int64_t pos0, int row0, int n_tokens,
                                         const float* x, float* out, void* stream, std::string& err) {
        (void) layer; (void) owner; (void) pos0; (void) row0; (void) n_tokens; (void) x; (void) out; (void) stream;
        err = "deepseek41: multi-segment batch attention not implemented";
        return false;
    }
    /// The expert tier (VRAM slots and the pinned RAM copy), opened on first use; null when this implementation has none.
    virtual core::ExpertTier* expert_tier(std::string& err) { (void) err; return nullptr; }
    /// Backs the per-position state (the compressed caches) for positions below `positions`; the layer calls need it
    /// before they reach those positions.
    virtual bool ensure_positions(int64_t positions, std::string& err) {
        (void) positions; (void) err;
        return true;
    }
    /// Pure host check: true when `positions` are already backed without growing KV or touching GPU/tiers.
    virtual bool positions_backed(int64_t positions) const {
        (void) positions;
        return false;
    }
    /// Positions currently backed by this card's compressed caches.
    virtual int64_t backed_positions() const { return 0; }
    /// The last ensure_positions failed because the model's KV pool had no room (nothing changed).
    virtual bool kv_pool_short() const { return false; }
    /// Clears any stale kv_pool_short flag before a new multi-card operation.
    virtual void clear_kv_pool_short() {}
    /// A new sequence starts: gives back the cache memory a long earlier one left mapped above `min_keep`
    /// (`ensure_positions` maps it again as positions arrive).
    virtual void trim_positions(int64_t min_keep = 0) { (void) min_keep; }
    /// Gives the KV pool back the caches past `positions` (0: every row).
    virtual void trim_to(int64_t positions) { (void) positions; }
    /// Reclaims any expert-tier slots lent during a failed ensure_positions attempt on this card.
    virtual void reclaim_kv_loan() {}
    /// The device bytes the caches map now.
    virtual uint64_t kv_backing() const { return 0; }
    /// The compressed caches below `positions`, to and from the host; ensure_positions backs them first.
    virtual size_t cache_bytes(int64_t positions) const { (void) positions; return 0; }
    virtual bool save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) { (void) stream; (void) positions; (void) kv; (void) err; return true; }
    virtual bool restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) { (void) stream; (void) kv; (void) err; return true; }
    /// Copy-on-Write prefix sharing of compressed KV + indexer caches from `src` up to `positions`.
    virtual bool share_prefix_from(LayerOps& src, int64_t positions, void* stream, std::string& err) {
        (void) src; (void) positions; (void) stream;
        err = "deepseek41: prefix sharing not implemented";
        return false;
    }
    /// Splits any CoW-shared pages overlapping `[from_pos, to_pos)` before a write or overwrite.
    virtual bool ensure_writable(int64_t from_pos, int64_t to_pos, void* stream, std::string& err) {
        (void) from_pos; (void) to_pos; (void) stream; (void) err;
        return true;
    }
    /// The rolling attention state (window rings, compressor partial groups): its bytes and where it lives.
    virtual size_t turn_bytes() const { return 0; }
    virtual void turn_regions(std::vector<core::DeviceRegion>& out) const { (void) out; }
    /// The regions hold a checkpoint's bytes again: the ring starts empty.
    virtual void turn_restored() {}
    /// Forgets the conversation (a new sequence starts at position 0).
    virtual void reset() {}
    /// Called once per token, or per window of `n_tokens`, before its layers run.
    virtual void begin_token(int64_t pos, int n_tokens = 1) { (void) pos; (void) n_tokens; }
    /// Uploads what the layers read from device memory for the `n_tokens` tokens at `pos` (positions and window bounds),
    /// so the per-layer calls need no host input and can be captured into graphs. Called after begin_token. The rows of
    /// an earlier window before `pos` are kept; the rest are dropped.
    virtual bool stage_token(int64_t pos, int n_tokens, void* stream, std::string& err) {
        (void) pos; (void) n_tokens; (void) stream; (void) err;
        return true;
    }
    /// The rows of the last window before `next_pos` join the carried state; the rest leave no trace.
    virtual void commit_window(int64_t next_pos, void* stream) { (void) next_pos; (void) stream; }
    /// What waits for an idle bus goes now, once a token's or window's last launches went out: its copies yield to the
    /// output's and the next window's, and land while the drafter runs.
    virtual void end_window() {}
    /// A verify window: attention of the `n_tokens` staged rows; `x`, `out`: [n_tokens][n_embd].
    virtual bool attention_window(int layer, int n_tokens, const float* x, float* out, void* stream, std::string& err) = 0;
    /// A batch window's attention on this card's shared scratch: the projections over all `rows` rows of `x` (`out`:
    /// [rows][n_embd]) and, for each of the `n_segs` sessions' ops in `segs`, its window ring, compressor, indexer and
    /// sparse attention over its rows [row0[i], row0[i] + n[i]) (each staged by its stage_token). `pos`: the rows'
    /// positions (window_positions). Each row's result is what its session's attention_window gives it.
    virtual bool attention_rows(int layer, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows,
                                const int32_t* pos, const float* x, float* out, void* stream, std::string& err) = 0;
    /// Uploads a batch window's row positions (host, `rows` of them) on `stream`; the device array attention_rows reads.
    virtual const int32_t* window_positions(const int32_t* pos, int rows, void* stream) = 0;
    /// Uploads per-segment batch attention metadata (rings, comp_kv, dpos_base, row_seg, row_local, wpos) once per card
    /// per batch window into card-shared device memory for graph-capturable batch attention.
    virtual bool stage_batch_attn(int n_segs, LayerOps* const* segs, const int* row0, const int* nr, const int32_t* pos,
                                  int rows, void* stream, std::string& err) {
        (void) n_segs; (void) segs; (void) row0; (void) nr; (void) pos; (void) rows; (void) stream;
        err = "deepseek41: batch attention graph staging not implemented";
        return false;
    }
    /// True when layer `il`'s batch attention has no host/per-segment dynamic launches (no compressor/indexer) and can
    /// be captured inside one unified per-layer batch CUDA graph.
    virtual bool attn_layer_capturable(int il) const { (void) il; return false; }
    /// Graph-capturable full batch attention (non-compressing, non-indexing layers) reading staged device metadata.
    /// When `x_q8_ready` is true, `attn_input_q8_buf()` already holds Q8_1-quantized `x`.
    virtual bool attention_rows_full_graph(int layer, int rows, const float* x, float* out, void* stream,
                                           std::string& err, bool x_q8_ready = false) {
        (void) layer; (void) rows; (void) x; (void) out; (void) stream; (void) x_q8_ready;
        err = "deepseek41: graphed batch attention not implemented";
        return false;
    }
    /// Graph-capturable pre-attention part for indexing/compressing layers (wkv + kv_window_dev + idx_w + q_latent).
    virtual bool attention_rows_pre_graph(int layer, int rows, const float* x, void* stream, std::string& err,
                                          bool x_q8_ready = false) {
        (void) layer; (void) rows; (void) x; (void) stream; (void) x_q8_ready;
        err = "deepseek41: graphed batch pre-attention not implemented";
        return false;
    }
    /// Eager middle attention part for indexing/compressing layers (compress + indexer_rank_batch || q_heads).
    virtual bool attention_rows_mid_eager(int layer, int n_segs, LayerOps* const* segs, const int* row0, const int* nr,
                                          int rows, const float* x, void* stream, std::string& err) {
        (void) layer; (void) n_segs; (void) segs; (void) row0; (void) nr; (void) rows; (void) x; (void) stream;
        err = "deepseek41: eager mid batch attention not implemented";
        return false;
    }
    /// Graph-capturable post-attention part for indexing/compressing layers (sparse_mqa_dev + attn_out + proj_edit).
    virtual bool attention_rows_post_graph(int layer, int rows, float* out, void* stream, std::string& err) {
        (void) layer; (void) rows; (void) out; (void) stream;
        err = "deepseek41: graphed batch post-attention not implemented";
        return false;
    }
    /// The session's own bytes (make_kernel_ops' `extra_fixed`) of the region on this card that lives with the conversation:
    /// one region with the rings, the compressor state and the positions, mapped from the card's KV pool with its first
    /// position and given back with its last (an idle session holds none).
    virtual void* fixed_extra() const = 0;
    /// Enqueues what the routed experts read of `n_tokens` normed rows x [n_tokens][n_embd]: their copy in pinned host
    /// memory and the cards' input. stage_ids of the same rows runs after it on the stream or behind it through an event.
    virtual void stage_rows(int n_tokens, const float* x, void* stream) = 0;
    /// Whole-stage CUDA graph variant of `stage_rows`: writes pinned host rows via a compute kernel into mapped memory
    /// instead of a Copy-Engine `cudaMemcpyAsync` D2H node (CE D2H nodes combined with multi-stream forks inside a
    /// whole-stage doorbell graph deadlock the external miss side stream on CUDA 12.x).
    virtual void stage_rows_mapped(int n_tokens, const float* x, void* stream) { stage_rows(n_tokens, x, stream); }
    /// Enqueues the copy of the router's expert ids [n_tokens][k] to pinned host memory: once they land, the host reads
    /// the rows too.
    virtual void stage_ids(int n_tokens, const int32_t* ids, void* stream, const float* weights = nullptr) = 0;
    /// The shared expert over the rows of a window. When `x_q8_ready` is true, `shared_input_q8_buf()` already holds
    /// Q8_1-quantized `x`.
    virtual bool shared_expert_window(int layer, int n_tokens, const float* x, float* out, void* stream,
                                      std::string& err, bool x_q8_ready = false) = 0;
    /// Optional card-shared scratch buffers for fusing Q8_1 quantization and expert input staging directly into
    /// `hc_post_pre_rms_norm_fused` / `rms_norm_rows_q8`.
    virtual void* attn_input_q8_buf() const { return nullptr; }
    virtual void* shared_input_q8_buf() const { return nullptr; }
    virtual float* expert_input_f32_buf() const { return nullptr; }
    virtual float* expert_input_host_buf() const { return nullptr; }
    /// Device views of `ex_rows_` and `d_dev_plan->n_misses` for deferring `ds41_wsum_dev_all_hits` into the next
    /// layer's `hc_post_pre_rms_norm_fused`.
    virtual bool dev_moe_wsum_views(const float*& ex_rows, const int32_t*& d_n_misses) const {
        (void) ex_rows; (void) d_n_misses;
        return false;
    }
    /// routed_and_shared_staged for the rows of a window: each distinct expert runs once over the rows that routed to it.
    virtual bool routed_shared_window(int layer, int n_tokens, const float* weights, float* out, float* shared_out, void* stream,
                                      std::string& err) = 0;
    /// True when `layer` and window width `n_tokens` can execute routed STQ PAIR1 experts inside the per-layer CUDA graph.
    virtual bool dev_moe_eligible(int layer, int n_tokens) const {
        (void) layer; (void) n_tokens;
        return false;
    }
    /// True when this card's whole-stage CUDA graph doorbell state is initialized and ready for multi-layer capture.
    virtual bool dev_moe_stage_ready() const { return false; }
    /// Prepares this card's device residency table and per-window generation word before the card's first layer runs.
    virtual void prepare_dev_moe_window(void* stream) { (void) stream; }
    /// Enqueues the graph-capturable device-side STQ MoE chain (plan+exl3_in + shared expert + exl3_v8_dev +
    /// conditional all-hit sum unless `defer_wsum` defers it to the next layer's `hc_post_pre_rms_norm_fused`).
    virtual bool enqueue_dev_moe_graph(int layer, int n_tokens, const float* x, const int32_t* ids, const float* weights,
                                       float* sh_out, float* ffn_sum, void* stream, std::string& err,
                                       bool x_q8_ready = false, bool defer_wsum = false,
                                       const float* residual = nullptr) {
        (void) layer; (void) n_tokens; (void) x; (void) ids; (void) weights; (void) sh_out; (void) ffn_sum; (void) stream;
        (void) x_q8_ready; (void) defer_wsum; (void) residual;
        err = "deepseek41: device-side routed MoE not implemented";
        return false;
    }
    /// Whole-stage variant of `enqueue_dev_moe_graph` that writes routed IDs into this layer's dedicated mapped host slice.
    virtual bool enqueue_dev_moe_stage_layer(int layer, int n_tokens, const float* x, const int32_t* ids,
                                             const float* weights, float* sh_out, float* ffn_sum, void* stream,
                                             std::string& err, bool x_q8_ready = false, bool defer_wsum = false,
                                             const float* residual = nullptr) {
        return enqueue_dev_moe_graph(layer, n_tokens, x, ids, weights, sh_out, ffn_sum, stream, err, x_q8_ready,
                                     defer_wsum, residual);
    }
    /// Enqueues the conditional GPU miss doorbell wait inside a whole-stage CUDA graph (no-op on all-hit layers).
    virtual void enqueue_dev_moe_stage_wait(int layer, void* stream) {
        (void) layer; (void) stream;
    }
    /// Pre-attention lookahead prefetch table polled by `serve_dev_moe_stage` while a whole-stage graph runs.
    struct DevMoeStagePred {
        core::ExpertTier* tier = nullptr;
        const uint64_t* h_status = nullptr;
        const int32_t* h_ids = nullptr;
        uint32_t gen = 0;
        int il_lo = 0;
        int nl_card = 0;
    };
    /// Host doorbell loop for a launched whole-stage CUDA graph span `[il_lo, il_hi)`: polls per-layer speculative
    /// prefetch and router hit/miss status words, handles miss layers on the side stream, and releases GPU waits cleanly
    /// on any error or watchdog timeout.
    virtual bool serve_dev_moe_stage(int il_lo, int il_hi, int n_tokens, const float* weights, float* out,
                                     float* shared_out, void* stream, const DevMoeStagePred* pred, std::string& err) {
        (void) il_lo; (void) il_hi; (void) n_tokens; (void) weights; (void) out; (void) shared_out; (void) stream;
        (void) pred;
        err = "deepseek41: whole-stage device MoE doorbell not implemented";
        return false;
    }
    /// Completes a device-planned MoE layer on the host: zero-sync on all-on-main layers, lightweight accounting on
    /// partial-tier all-hit layers, and miss-only fallback (without recomputing GPU hits) when any expert missed.
    virtual bool finish_dev_moe_layer(int layer, int n_tokens, const float* weights, float* out, float* shared_out,
                                      void* stream, std::string& err) {
        return routed_shared_window(layer, n_tokens, weights, out, shared_out, stream, err);
    }
    /// Non-blockingly harvests hit counts from completed zero-sync all-on-main device-planned layers.
    virtual void harvest_dev_moe_hits() {}
    /// Registers a one-shot host callback fired inside the next routed_shared_window / routed_and_shared_staged once
    /// the GPU, peer, and CPU expert work is in flight and before waiting on peer/CPU joins.
    virtual void set_routed_overlap(bool (*fn)(void*), void* ctx) { (void) fn; (void) ctx; }
    /// True when attention, the staging and shared_expert only enqueue work on the stream (graph capturable).
    virtual bool graph_capable() const { return false; }

    /// Read-only view of one target layer's KV ring, compressed KV cache, and tapped top-k indexer selection for DFly2.
    struct DflyView {
        const void* win = nullptr;
        const void* comp = nullptr;
        const int32_t* sel = nullptr;
        CacheFormat fmt = CacheFormat::Fp8;
        int win_cap = kWindowSlots;
    };
    /// Enables per-window tapping of top-k indexer selections for `index_layers` on this card.
    virtual bool enable_dfly_tap(const std::vector<int>& index_layers, std::string& err) {
        (void) index_layers;
        (void) err;
        return true;
    }
    /// Returns the target KV ring/compressed cache and tapped selection for window row `row` (0..kMaxT-1).
    virtual bool dfly_view(int kv_layer, int idx_slot, int row, DflyView& out) const {
        (void) kv_layer;
        (void) idx_slot;
        (void) row;
        (void) out;
        return false;
    }

    /// Device pointers for cross-card KV replication (3+ stage split: L20 comp_kv / comp_ik and L20 Level1 cand buffers).
    virtual uint8_t* comp_kv_ptr(int il) const { (void) il; return nullptr; }
    virtual uint8_t* comp_ik_ptr(int il) const { (void) il; return nullptr; }
    virtual int32_t* decode_cand_ids() const { return nullptr; }
    virtual int32_t* decode_cand_n() const { return nullptr; }
    virtual int32_t* batch_cand_ids() const { return nullptr; }
    virtual int32_t* batch_cand_n() const { return nullptr; }
};

/// Ops built from the kernel groups' entry points (ops_kernels.cpp). With gpu-mode split, `card` says which card's layers
/// the ops run: it owns their rings, caches and workspaces on its device and opens that card's expert tier. Default 0:
/// every layer, the way a single card runs them.
std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card = 0, uint64_t extra_fixed = 0);

}  // namespace basalt::models::deepseek41
