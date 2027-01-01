// src/models/deepseek41/attn_batch.hpp - attention of a chunk of prompt tokens for one layer.
#pragma once

#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;

/// The per-layer caches the decode path and the batch path share (owned by the decode ops).
struct AttnCaches {
    CacheFormat format = CacheFormat::Fp8;       ///< the rows' format (--kv)
    std::vector<uint8_t*>* ring = nullptr;       ///< window rows [kWindowSlots][win_row_bytes] per layer
    std::vector<uint8_t*>* comp_kv = nullptr;    ///< compressed rows of the kv-source layers
    std::vector<uint8_t*>* comp_ik = nullptr;    ///< their index keys
    std::vector<float*>* st_kv = nullptr;        ///< partial-group compressor state
    std::vector<float*>* st_sc = nullptr;
    const float* freq[2] = {nullptr, nullptr};   ///< rotary tables of the two layer kinds
    const RopeTable* rope = nullptr;             ///< [2]
    int device = -1;                             ///< CUDA device owning these caches (-1: current device)
};

/// One prompt segment inside a multi-prompt coalesced prefill batch.
struct AttnBatchSeg {
    int64_t pos0 = 0;
    int row0 = 0;
    int n_tokens = 0;
};

class AttnBatch {
public:
    virtual ~AttnBatch() = default;
    /// Attention of `layer` over T tokens at pos0.. (x: normed input [T][n_embd]; out: [T][n_embd], or nullptr for
    /// final-layer KV-write-only mode that updates only the window ring). Layers run in order 0..n-1 for one chunk;
    /// the layer-0 call starts a chunk.
    virtual bool run(int layer, int64_t pos0, int n_tokens, const float* x, float* out, void* stream, std::string& err) = 0;
    /// Uploads per-token positions, window bounds and visible compressed-row limits for `n_segs` disjoint prompt
    /// segments packed contiguously into `[0 .. sum n_tokens)` ahead of `run_segment()` calls across layers.
    virtual bool prepare_segments(const AttnBatchSeg* segs, int n_segs, void* stream, std::string& err) {
        (void) segs; (void) n_segs; (void) stream;
        err = "deepseek41: multi-segment batch attention not implemented";
        return false;
    }
    /// Attention of `layer` for one segment occupying `[row0 .. row0 + n_tokens)` in the prepared batch, reading and
    /// updating only `caches` (the segment's own ring, compressed KV, index keys, and compressor state) while storing
    /// its top-k / Level1 candidate slices strictly inside `[row0 .. row0 + n_tokens)`.
    virtual bool run_segment(const AttnCaches& caches, int layer, int64_t pos0, int row0, int n_tokens, const float* x,
                             float* out, void* stream, std::string& err) {
        (void) caches; (void) layer; (void) pos0; (void) row0; (void) n_tokens; (void) x; (void) out; (void) stream;
        err = "deepseek41: multi-segment batch attention not implemented";
        return false;
    }
    /// Only the compressor of a kv-source layer over T tokens: their compressed latents and index keys.
    virtual bool compress_only(int layer, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) = 0;
    /// Candidate block ids `[cap][kMaxCandBlocks]` and counts `[cap]` written by L20 Level1 and read by Level2 layers.
    virtual int32_t* cand_ids() const { return nullptr; }
    virtual int32_t* cand_n() const { return nullptr; }
    /// Rebinds to another session's caches without reallocating the scratch workspaces.
    virtual void rebind(const AttnCaches& caches) = 0;
    /// Drains pending host-to-device staging copies and clears session cache pointers while idle.
    virtual void detach() = 0;
};

/// The workspaces of a batch of up to `max_tokens` tokens per call. They are a prompt's workspaces: opened and
/// released with the others, and counted with them (attn_batch_fixed_bytes + attn_batch_token_bytes per token).
/// When `attn_sub_cap > 0` and `< max_tokens`, per-token position/indexer tables still cover `max_tokens` while
/// fixed dense/MQA/indexer scratch stays compact for `attn_sub_cap` tokens (joined-chunk MoE prefill).
std::unique_ptr<AttnBatch> make_attn_batch(const DsModel& model, const AttnCaches& caches, int max_tokens, int max_positions,
                                           std::string& err, int attn_sub_cap = 0);
uint64_t attn_batch_fixed_bytes(CacheFormat format, int max_tokens = 1024);
uint64_t attn_batch_token_bytes();

}  // namespace basalt::models::deepseek41
