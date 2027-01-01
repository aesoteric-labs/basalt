// src/models/deepseek41/prefill.hpp - batched prompt processing for DeepSeek-V4.1: a chunk of tokens per layer call.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;
class LayerOps;

class Prefill {
public:
    static constexpr int kMaxCards = 4;

    /// One prompt segment inside a coalesced multi-prompt prefill pass.
    struct BatchSegment {
        const int32_t* tokens = nullptr;
        int n_tokens = 0;
        int64_t pos0 = 0;
        std::vector<int32_t>* hist = nullptr;
        LayerOps* ops[kMaxCards] = {};
        std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
        std::function<bool(int T, int64_t pos0, std::string& err)> chunk_done;
    };

    virtual ~Prefill() = default;
    /// Optional: called after each chunk with the tokens of the current run read so far.
    std::function<void(int)> progress;
    /// Optional: called from a driver thread as each layer of a chunk finishes on the GPU, with an estimate of the
    /// tokens of the current run read so far (the chunk's start plus its length times the share of layers done).
    std::function<void(int)> live;
    /// Optional: asked before each layer and after each chunk; true stops the read cleanly, rolls back `hist` and
    /// omits `progress` for the interrupted chunk. GPU layer state after a mid-chunk stop is partial and requires a
    /// checkpoint restore (`running_restored`/`restore_cells`) or a `pos == 0` reset before further inference or save.
    std::function<bool()> stop;
    /// Optional: queued at the start of each layer with its streams [T][4][n_embd], on the chunk's stream.
    std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
    /// Optional: a chunk of T tokens at pos0 has run; false with `err` fails the read.
    std::function<bool(int T, int64_t pos0, std::string& err)> chunk_done;
    /// Runs tokens[0..n) at positions pos0.. through the layers, chunk by chunk, leaving the layer state exactly as
    /// n single-token steps would for what any token from the read's stop on reads. `rows_after`: positions between these
    /// tokens and the stop (-1 unknown): rows further from it than the layers past the first ratio-1 layer can see stop at
    /// that layer's compressor. `hist` is the session's token history (extended here).
    virtual bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
                     std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) = 0;
    /// Runs `n_segs` distinct text segments (`sum_i segs[i].n_tokens <= capacity()`) in a single coalesced pass so
    /// shared dense, mixing, routing, and MoE expert sweeps execute once while each segment's Engram hashing, batched
    /// attention, KV caches, L20 replication, and drafter feature taps remain strictly isolated.
    virtual bool run_batch(const BatchSegment* segs, int n_segs, std::string& err) {
        (void) segs; (void) n_segs;
        err = "deepseek41: multi-prompt prefill batching not implemented";
        return false;
    }
    /// The last run left rows short of the last layers.
    virtual bool left_rows() const = 0;
    /// The last run stopped early via `stop` (interrupted chunk rolled back from `hist`; GPU running state requires rewind or reset).
    virtual bool stopped() const { return false; }
    /// The same for n rows of input embeddings [n][n_embd] (an encoded picture) in place of token embeddings. The
    /// rows take the image router bias and no Engram; they enter `hist` as -1 (a dead id for the n-gram hash).
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err) = 0;
    /// Drains and discards any prefetched next-chunk Engram reads (e.g. on prompt end, rewind or history restore).
    virtual void cancel_ahead() {}
    /// Opens temporary split-mode PeerShare helpers borrowing the idle partner GPU when free VRAM permits. Safe to
    /// skip or fail softly: the run proceeds on a single card per half when VRAM is tight.
    virtual void open_split_shares(int total_tokens) { (void) total_tokens; }
    /// Closes any temporary split-mode PeerShare helpers so decode keeps 100% of VRAM.
    virtual void close_split_shares() {}
    /// Maximum tokens per chunk this workspace was allocated for (0 if unknown).
    virtual int capacity() const { return 0; }
    /// Rebinds this workspace to another session's LayerOps and streams without reallocating device memory.
    virtual bool rebind(LayerOps* const* ops, void* const* stream, int n_cards, std::string& err) = 0;
    /// Detaches from the current session's LayerOps, streams, and callbacks while keeping device workspaces alive.
    virtual void detach() = 0;
    /// True when split-mode peer prefill helpers are currently open on at least one card.
    virtual bool split_shares_open() const { return false; }
    /// True when every eligible split card already has an open STQ peer helper covering `total_tokens`.
    virtual bool split_stq_ready(int total_tokens) const { (void) total_tokens; return false; }
    /// True when open STQ split helpers are sized below `min(capacity(), total_tokens)` and must reopen.
    virtual bool split_stq_need_reopen(int total_tokens) const { (void) total_tokens; return false; }
    /// True when card `card` already hosts an open split `StqPeerPrefill` helper for a partner stage.
    virtual bool split_stq_partner_open(int card) const { (void) card; return false; }
    /// Recency-decayed per-layer expert routing histogram ([tier_layers * n_expert]) accumulated by card `card`.
    virtual const std::vector<float>& route_hist(int card = 0) const {
        (void) card;
        static const std::vector<float> empty;
        return empty;
    }
    virtual void clear_route_hist() {}
};

/// `ops` and `stream` (a cudaStream_t) outlive the result. Optional `attn_cap` (< `max_chunk`) enables
/// joined-chunk MoE prefill: sequential attention sub-chunks reuse compact `AttnBatch` VRAM then join into one
/// `max_chunk`-token MoE sweep.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err,
                                      int attn_cap = 0);

/// With gpu-mode split: layers are divided across `n_cards` (`2..kMaxSplitCards`) cards on `ops[0..n_cards-1]` and
/// `stream[0..n_cards-1]` (cudaStream_t); chunk state and any replicated KV (e.g. L20 on 3-stage split) cross cuts
/// through the object's staging. They outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const* ops, void* const* stream, int n_cards,
                                      int max_chunk, std::string& err, int attn_cap = 0);

}  // namespace basalt::models::deepseek41
