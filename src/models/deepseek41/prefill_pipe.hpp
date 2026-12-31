// src/models/deepseek41/prefill_pipe.hpp - pure host planner, stage geometry, and inter-stage handshake channel for
// split-stage DeepSeek-V4.1 prefill pipelining. Free of CUDA so CPU unit tests verify scheduling, prompt-skip
// boundaries, L20 KV replication ordering, and concurrent handshake invariants directly.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

constexpr int kPipeMinMicro = 2048;     ///< minimum micro-chunk when subdividing a single-cap prompt
constexpr int kPipeSweetMicro = 4096;   ///< target micro-chunk size when scaling up to 2*nc chunks
constexpr int kPipeMinTail = 128;       ///< minimum final micro-chunk width (covers kDsparkWindow)

struct PipelineChunk {
    int off = 0;   ///< token offset in [0, total_tokens)
    int len = 0;   ///< token count in [1, cap]
};

struct PipelinePlan {
    bool enabled = false;
    int micro_cap = 0;
    std::vector<PipelineChunk> chunks;
};

/// Chooses the target micro-chunk count for split-stage prefill pipelining across `nc` compute cards (`>= 2`), or 0
/// when the call should stay on the non-pipelined path (preserving idle-partner split shares for short prompts).
/// - When `total_tokens > cap`, sequential prefill already sweeps `ceil(total_tokens / cap) >= 2` chunks, so
///   pipelining engages unconditionally and scales up to `nc + 1` (at `>= min_micro`) or `2 * nc` (at
///   `>= kPipeSweetMicro`) chunks to keep every stage filled.
/// - When `total_tokens <= cap`, subdivides only once `total_tokens >= nc * min_micro` (e.g. `>= 6144` on 3 cards,
///   `>= 4096` on 2 cards) so each micro-chunk stays large enough to amortize MoE expert reads while filling all stages.
inline int plan_pipeline_chunk_count(int total_tokens, int cap, int nc, int min_micro = kPipeMinMicro) {
    if (nc < 2 || cap < 1 || total_tokens < 2) return 0;
    const int eff_min = std::clamp(min_micro, 1, cap);
    const int eff_sweet = std::clamp(kPipeSweetMicro, eff_min, cap);
    const int base_chunks = (total_tokens + cap - 1) / cap;
    if (total_tokens >= 2 * nc * eff_sweet) return std::max(base_chunks, 2 * nc);
    if (total_tokens >= (nc + 1) * eff_min) return std::max(base_chunks, nc + 1);
    if (total_tokens > cap) return std::max(base_chunks, 2);
    if (total_tokens >= nc * eff_min) return nc;
    return 0;
}

/// Partitions `total_tokens` into balanced micro-chunks `<= cap` aligned to `align` for `nc`-stage pipelining.
/// Every chunk stays within `[1, cap]`, sums exactly to `total_tokens`, and keeps chunk widths uniform so pipeline
/// stage steps stay balanced without a tiny trailing sliver.
inline PipelinePlan plan_pipeline_chunks(int total_tokens, int cap, int nc, int min_micro = kPipeMinMicro,
                                         int align = 128) {
    PipelinePlan plan;
    const int m = plan_pipeline_chunk_count(total_tokens, cap, nc, min_micro);
    if (m < 2) return plan;
    plan.chunks.reserve((size_t) m);
    int rem = total_tokens;
    int off = 0;
    int max_len_seen = 0;
    for (int k = 0; k < m; ++k) {
        const int left = m - k;
        const int min_len = std::max(1, rem - (left - 1) * cap);
        const int max_len = std::min(cap, rem - (left - 1));
        int len = (rem + left - 1) / left;
        if (left > 1 && align > 1 && cap >= align) {
            const int up = ((len + align - 1) / align) * align;
            const int dn = (len / align) * align;
            if (up <= max_len && up >= min_len && (dn < min_len || (up - len) < (len - dn))) len = up;
            else if (dn >= min_len && dn <= max_len) len = dn;
        }
        len = std::clamp(len, min_len, max_len);
        plan.chunks.push_back({off, len});
        max_len_seen = std::max(max_len_seen, len);
        off += len;
        rem -= len;
    }
    plan.micro_cap = max_len_seen;
    plan.enabled = plan.chunks.size() >= 2;
    return plan;
}

/// Per-stage execution bounds for one micro-chunk of `T` tokens starting at `chunk_pos0`, matching `PrefillImpl::chunk`
/// prompt-skip (`yl`, `cut_pos`), final-layer FFN elision, inter-stage activation handoff, and L20 KV replication.
struct StageChunkPlan {
    int cut = 0;          ///< leading tokens skipped past layer `yl` (0..T)
    int n_run = 0;        ///< exclusive global layer upper bound for this chunk
    int n_ffn = 0;        ///< exclusive global layer upper bound for FFN execution
    int il_lo = 0;        ///< first layer executed on this stage (stage_lo)
    int il_hi = 0;        ///< exclusive layer bound executed on this stage (min(stage_hi, n_run))
    int in_r0 = 0;        ///< first active row entering this stage from stage - 1
    int in_rows = 0;      ///< active rows entering this stage (0 when stage skips all layers)
    int out_r0 = 0;       ///< first active row leaving this stage for stage + 1
    int out_rows = 0;     ///< active rows leaving this stage (0 when next stage skips all layers)
    int rep_tf = 0;       ///< non-skipped rows at `yl` whose Level1 candidate buffers must replicate
    bool run_stage = false;
};

inline StageChunkPlan plan_stage_chunk(int64_t chunk_pos0, int T, int64_t cut_pos, int yl, int n_layers, int stage_lo,
                                       int stage_hi, bool dump_empty) {
    StageChunkPlan p;
    p.cut = (yl > 0 && cut_pos > chunk_pos0) ? (int) std::min<int64_t>(cut_pos - chunk_pos0, T) : 0;
    p.n_run = (p.cut == T && yl > 0) ? (yl + 1) : n_layers;
    p.n_ffn = (p.cut == T && yl > 0) ? yl : (n_layers - (dump_empty ? 1 : 0));
    p.il_lo = stage_lo;
    p.il_hi = std::min(stage_hi, p.n_run);
    p.run_stage = p.il_lo < p.il_hi;
    if (p.run_stage && stage_lo > 0) {
        p.in_r0 = (yl > 0 && stage_lo > yl) ? p.cut : 0;
        p.in_rows = T - p.in_r0;
    }
    if (stage_hi < p.n_run) {
        p.out_r0 = (yl > 0 && stage_hi > yl) ? p.cut : 0;
        p.out_rows = T - p.out_r0;
    }
    p.rep_tf = yl > 0 ? (T - p.cut) : T;
    return p;
}

/// Single-slot rendezvous channel between adjacent pipeline stages `c` (producer) and `c + 1` (consumer).
/// Guarantees producer never overwrites its handoff buffers until consumer calls `ack_consumed()` (after queuing the
/// inter-stage copy and recording its completion event). `abort()` wakes both sides immediately on error or stop.
template <class T>
class PipeLink {
public:
    /// Posts `val` to the downstream stage and waits until it calls `ack_consumed()` (or `abort()`).
    bool send_and_wait_consumed(const T& val) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (!has_item_ && !in_handoff_) || aborted_; });
        if (aborted_) return false;
        item_ = val;
        has_item_ = true;
        in_handoff_ = true;
        cv_.notify_all();
        cv_.wait(lk, [&] { return !in_handoff_ || aborted_; });
        return !aborted_;
    }

    /// Receives the next item posted by the upstream stage. Returns false when closed cleanly or aborted.
    /// Caller MUST call `ack_consumed()` after queuing copies out of the producer's buffers (or `abort()` on error).
    bool recv(T& out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return has_item_ || closed_ || aborted_; });
        if (aborted_ || !has_item_) return false;
        out = item_;
        has_item_ = false;
        return true;
    }

    /// Releases the producer once consumer has finished reading (or enqueued async copies out of) producer buffers.
    void ack_consumed() {
        std::lock_guard<std::mutex> lk(mu_);
        in_handoff_ = false;
        cv_.notify_all();
    }

    /// Signals normal end-of-stream after the final item has been consumed.
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }

    /// Immediately wakes any blocked producer or consumer on cancellation or failure.
    void abort() {
        std::lock_guard<std::mutex> lk(mu_);
        aborted_ = true;
        cv_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool has_item_ = false;
    bool in_handoff_ = false;
    bool closed_ = false;
    bool aborted_ = false;
    T item_{};
};

}  // namespace basalt::models::deepseek41::prefillp
