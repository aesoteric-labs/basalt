// src/models/deepseek41/prefill_plan.hpp - how big a prompt chunk the free device memory can carry, and when the
// compressed caches give memory back. Free of CUDA so a CPU test can drive it.
#pragma once

#include "basalt/model/prefill_slice.hpp"
#include "models/deepseek41/context_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

constexpr int kMaxChunk = 16384;
constexpr int kHomeChunk = 8192;                   // the chunk a prompt keeps at the full context beside a tier's homes
constexpr int kMinChunk = 256;
constexpr int kGridChunk = 4096;                   // default canonical grid of a slot's concurrent prompt reads (explicit pacing overrides can advance off-grid and expand STQ bounded-lend reads up to kHomeChunk)
constexpr uint64_t kMargin = 1ull << 30;           // left free after a long prompt's workspaces
constexpr uint64_t kShortMargin = 1ull << 28;      // ... and after a short one's, whose memory the tier plans for
constexpr uint64_t kSplitShareHeadroom = 384ull << 20;   // partner VRAM headroom kept beside free_floor for split prefill shares
constexpr int kMinSplitShareTokens = 128;                // minimum tokens to open split-mode PeerShare / StqPeerPrefill helpers
constexpr int64_t kKeepPositions = 32768;          // a new sequence keeps the caches of this many positions
constexpr uint64_t kTrimBytes = 256ull << 20;      // ... and gives back the rest only when it is at least this much
constexpr int64_t kStageRows = 16384;              // (token, slot) rows one expert launch handles
constexpr int kStageExperts = 32;                  // experts staged per launch, two launches in flight
constexpr int kRing = 5;                           // layers of file experts read ahead
constexpr int kRingPieces = kRing * 48;            // most experts the pinned ring of those reads holds
constexpr int kEmbedRows = 512;                    // token embeddings a chunk stages in host RAM at a time
constexpr int kEngramRows = 2048;                  // tokens of Engram rows a chunk dequantizes in host RAM at a time
constexpr int kAheadSlots = 6;                     // staged groups of experts in flight in a long chunk
constexpr int kShareRows = 2048;                   // rows a layer of a short read may compute on the CPU
constexpr int kCpuShareRows = 12288;               // pre-allocated pinned CPU output rows for heterogeneous prefill
constexpr int kStepPrompt = 12;                    // a prompt this short reads one decode step at a time, faster than a chunk's bus copies
constexpr int kStepTailTokens = 48;                // short prompt/tail threshold for decode-window fallback without lending on MMQ packs
constexpr int kStqStepTailTokens = 256;            // wider decode-window fallback threshold on STQ/EXL3 packs to avoid VRAM tier lend churn
constexpr int kShortPrompt = 2048;                 // a prompt this short takes no staged groups and reads beside a tier's copies
constexpr int kShortChunk = 1024;                  // ... in chunks of this many tokens (MMQ packs)
constexpr int kStqShortChunk = 512;                // standing short-prompt chunk size for STQ/EXL3 packs beside the VRAM tier

/// Whether a cached short-prompt workspace of capacity `cached_cap` satisfies a new short prompt of `tokens`
/// without reallocating (short prompts cap their reusable chunk at `max_short_chunk` even for prompts up to
/// `short_prompt_limit`).
inline bool short_prefill_reusable(bool short_prompt, int cached_cap, int tokens, int max_short_chunk = kShortChunk) {
    return short_prompt && cached_cap > 0 && tokens > 0 && max_short_chunk > 0 &&
           cached_cap >= std::min(tokens, max_short_chunk);
}

/// Whether an AttnBatch sized for `max_tokens` belongs in the model's reusable short-prompt cache.
inline bool attn_batch_cacheable(int max_tokens, int max_short_chunk = kShortChunk) {
    return max_tokens > 0 && max_tokens <= max_short_chunk;
}
constexpr double kPreRouteCycles = 4.3e6;           // main card SM-cycles a token takes in a layer before its routing (MMQ dense)
constexpr double kPreRouteCyclesMxfp8 = 1.5e6;      // main card SM-cycles a token takes before routing (MXFP8 dense, measured)
constexpr int64_t kAheadPairs = 50000;              // (token, slot) pairs from which a chunk stages its groups ahead: past a short chunk

/// The first position that stops a read's rows short of the last layers. Each layer past `skip_layer` looks one window further
/// back through its own window rows, and every row reaches the compressed rows of `skip_layer` anyway.
inline int64_t far_below(int64_t stop, int n_layers, int skip_layer, int window) {
    return stop - (int64_t) (n_layers - skip_layer) * (window - 1) - window;
}
/// Rows from here on hold what a full read would at every layer's window, for any token from here on: the state is saved or
/// resumed only at a read's stop, and one window back from it at most.
inline int64_t whole_from(int64_t stop, int window) { return stop > window ? stop - window : 0; }
inline bool may_save(int64_t pos, int64_t whole) { return pos >= whole; }
/// `held`: the positions read. Forward and the start need nothing behind them.
inline bool may_resume(int64_t pos, int64_t held, int64_t whole) { return pos == 0 || pos >= held || pos >= whole; }

/// The model sizes the prompt workspaces depend on.
struct Dims {
    int64_t n_embd = 0, n_used = 0, n_expert = 0, n_ff_exp = 0, n_shared = 1;
    int64_t hc_coef = 24, hc_splits = 8, engram_cols = 0;
    uint64_t expert_blob_bytes = 0;   // the largest expert
    uint64_t engram_row_bytes = 0;    // one token's raw Engram rows, staged for the card to expand
    uint64_t attn_fixed_bytes = 0, attn_token_bytes = 0;   // the batched attention's workspaces
    uint64_t stq_dq_bytes = 0;        // double-buffered FP16 dequant weights + cuBLAS room for STQ/EXL3 packs (0 otherwise)
    bool all_stq = false;             // true when every routed layer is STQ/EXL3 (xq1_/xq2_ drop MMQ stage_rows sizing)
};

/// Standing short-prompt chunk size reserved beside the VRAM expert tier: STQ/EXL3 packs keep a compact
/// kStqShortChunk (512) standing workspace so freed VRAM converts into resident decode expert slots (longer prompts
/// borrow bounded VMM slices on demand); MMQ keeps kShortChunk (1024).
inline int short_chunk(const Dims& d) { return d.stq_dq_bytes > 0 ? kStqShortChunk : kShortChunk; }

/// Maximum prompt length that stays on the standing zero-lend `short_prompt_` path: kStqShortChunk (512) for
/// STQ/EXL3 packs so prompts above 512 tokens use bounded VMM lending for single-pass sweeps, kShortPrompt (2048) for MMQ.
inline int short_prompt_limit(const Dims& d) { return d.stq_dq_bytes > 0 ? kStqShortChunk : kShortPrompt; }

/// Smallest power-of-two chunk in `[min_chunk, max_chunk]` holding `tokens` in one pass (capped at `max_chunk`).
inline int target_chunk(int tokens, int max_chunk = kMaxChunk, int min_chunk = kMinChunk) {
    int c = max_chunk;
    while (c / 2 >= tokens && c / 2 >= min_chunk) c /= 2;
    return c;
}

/// Maximum short prompt/tail token count that falls back to decode windows instead of lending the VRAM expert tier.
inline int step_tail_tokens(const Dims& d) {
    return d.stq_dq_bytes > 0 ? kStqStepTailTokens : kStepTailTokens;
}

/// True when `n_tokens` should step through decode windows beside the hot VRAM tier instead of lending tier slots.
inline bool use_step_tail_no_lend(const Dims& d, int n_tokens) {
    return n_tokens > 0 && n_tokens <= step_tail_tokens(d);
}

/// Concurrent (`between`-windows) slice size returned by `prefill_window_rows()` / `prefill_batch_rows()`: STQ/EXL3
/// packs allow up to kGridChunk (4096) when bounded tier lending (VMM partial lend or permanent homes) is available
/// (else `short_chunk(d)`), scaled down smoothly when `active_decoders > 0` via `concurrent_prefill_slice`.
inline int concurrent_chunk(const Dims& d, bool can_bounded_lend, int active_decoders = 0, double ema_tok_per_s = 0.0) {
    const int base = (d.stq_dq_bytes > 0 && can_bounded_lend) ? kGridChunk : short_chunk(d);
    return basalt::model::concurrent_prefill_slice(base, active_decoders, ema_tok_per_s);
}

/// Widest concurrent (`between`-windows) chunk allowed under explicit throughput pacing overrides: STQ/EXL3 packs with
/// bounded tier lending can expand up to `kHomeChunk` (8192); MMQ packs and non-bounded-lend runs stay at
/// `concurrent_chunk(d, can_bounded_lend)`.
inline int concurrent_max_chunk(const Dims& d, bool can_bounded_lend) {
    return (d.stq_dq_bytes > 0 && can_bounded_lend) ? kHomeChunk : concurrent_chunk(d, can_bounded_lend);
}

/// Minimum acceptable chunk for pre-emergency `make_prefill_fit()` attempts.
/// On STQ/EXL3 packs with bounded tier lending, prevents silent halving below `min(target_chunk(tokens), kGridChunk)`
/// (capped at `short_chunk(d)` for `tokens <= short_prompt_limit(d)` and `kGridChunk` above) so the caller borrows a
/// bounded VMM slice instead of paying repeated RAM-expert sweeps. On MMQ packs, keeps `short_chunk(d)` (1024) as the
/// ceiling so 1025..2048-token prompts stay on the standing 1024-token workspace beside the full VRAM tier.
inline int min_prefill_chunk(const Dims& d, int tokens, bool can_bounded_lend) {
    if (!can_bounded_lend) return kMinChunk;
    const int cap_ceil =
        tokens <= short_prompt_limit(d) ? short_chunk(d) : (d.stq_dq_bytes > 0 ? kGridChunk : kShortChunk);
    return std::min(target_chunk(tokens), cap_ceil);
}

/// Whether an existing open prefill workspace of capacity `current_cap` can be reused for a chunk planned for
/// `plan_tokens` without teardown and reallocation.
/// - Solo workspaces (`!short_prompt && !between_hold`) reuse by default (`planned_chunk == 0`) so multi-chunk solo
///   prompts never thrash teardown/reallocation; when `planned_chunk > 0` (multi-wave `prefill_batch`), drops to grow
///   only when `target_chunk(plan_tokens) > planned_chunk && current_cap < target_chunk(plan_tokens)`.
/// - `between_hold` workspaces stay open across trailing `<= short_prompt_limit(d)` chunks (never dropping without
///   reclaiming into a `short_prompt` chunk, which would leak lent tier segments) and across consecutive `between`
///   chunks unless `planned_chunk > 0` and the required power-of-two `target_chunk(plan_tokens)` exceeds both
///   `planned_chunk` and `current_cap` (growing from a smaller earlier slice without thrashing across tight-VRAM steps);
///   when transitioning back to solo (`!between && plan_tokens > short_prompt_limit(d)`), drops for a wider chunk.
/// - Standing `short_prompt` workspaces drop when `plan_tokens > short_prompt_limit(d)` or when `current_cap` is
///   smaller than `min(target_chunk(plan_tokens), short_chunk(d))`.
inline bool reuse_prompt_workspace(const Dims& d, int current_cap, int plan_tokens, bool short_prompt,
                                   bool between_hold, bool between, int planned_chunk = 0) {
    if (current_cap <= 0) return false;
    const int short_lim = short_prompt_limit(d);
    if (short_prompt) {
        if (plan_tokens > short_lim) return false;
        return current_cap >= std::min(target_chunk(plan_tokens), short_chunk(d));
    }
    const int want = target_chunk(plan_tokens);
    if (between_hold) {
        if (plan_tokens <= short_lim) return true;
        if (between) {
            if (planned_chunk > 0 && want > planned_chunk && current_cap < want) return false;
            return true;
        }
        return current_cap >= want;
    }
    if (planned_chunk > 0 && want > planned_chunk && current_cap < want) return false;
    return true;
}

/// Whether `Session::prefill_batch()` should reuse an open workspace of capacity `current_cap` for `plan_tokens`.
/// When `grow_workspace` is false (default interactive path), preserves the exact baseline capacity guard
/// (`current_cap >= min(plan_tokens, concurrent_chunk)`). When `grow_workspace` is true (explicit pacing override),
/// non-`between_hold` workspaces grow to cover up to `min(target_chunk(plan_tokens), concurrent_max_chunk)` when
/// `planned_chunk <= 0` or `target_cap > planned_chunk` (never pinning an undersized solo workspace while avoiding
/// tight-VRAM thrashing when `make_prefill_fit()` already attempted `planned_chunk >= target_cap`), and `between_hold`
/// workspaces grow cleanly when `target_chunk(plan_tokens)` exceeds `planned_chunk`.
inline bool reuse_batch_workspace(const Dims& d, int current_cap, int plan_tokens, bool short_prompt,
                                  bool between_hold, bool between, bool can_bounded_lend,
                                  int planned_chunk = 0, bool grow_workspace = false) {
    if (!grow_workspace) {
        if (current_cap < std::min(plan_tokens, concurrent_chunk(d, can_bounded_lend))) return false;
        return reuse_prompt_workspace(d, current_cap, plan_tokens, short_prompt, between_hold, between, 0);
    }
    if (!between_hold) {
        const int target_cap = std::min(target_chunk(plan_tokens), concurrent_max_chunk(d, can_bounded_lend));
        if (current_cap < target_cap && (planned_chunk <= 0 || target_cap > planned_chunk)) return false;
    }
    return reuse_prompt_workspace(d, current_cap, plan_tokens, short_prompt, between_hold, between, planned_chunk);
}

/// Whether restricting STQ peer execution to large experts (> kStqPeerFusedRows) to unlock half-size FP16 x_copy
/// pays for itself. Always true when peer only allocated FP16 d_x_. Otherwise true only when pulling small peer
/// experts costs less than half the FP16 x_copy savings AND small RAM experts do not exceed the FP16 x_copy savings
/// (preventing split/peer offload starvation when most active experts have <= kStqPeerFusedRows).
inline bool stq_peer_prefer_f16_x(bool fp16_x_only, uint64_t fused_peer_bytes, uint64_t fused_ram_bytes,
                                  uint64_t x_f16_bytes) {
    if (fp16_x_only) return true;
    if (fused_ram_bytes > x_f16_bytes) return false;
    return fused_peer_bytes == 0 || fused_peer_bytes * 2 < x_f16_bytes;
}

/// Device bytes that grow with the chunk: streams and scratch rows, router outputs, the expert inputs, the experts' rows
/// with their row map, the chunk's q8 input buffer, and the attention's positions and selected rows.
inline uint64_t per_token_bytes(const Dims& d) {
    const uint64_t n = (uint64_t) d.n_embd;
    // 11*n = x (4n) + kv_dev/x2/attn/moe (5n) + cur/sh (1n) + normed/sum (1n), matching prefill.cpp's aliased scratch.
    // STQ/EXL3 packs pre-convert x to FP16 (2*n) instead of MMQ's q8_1 buffer (n*36/32).
    const uint64_t tok_act = d.stq_dq_bytes > 0 ? 2 * n : n * 36 / 32;
    return 4 * (11 * n + (uint64_t) d.hc_coef * 3 + (uint64_t) d.n_expert + 16 + (uint64_t) d.engram_cols +
                (uint64_t) d.n_used * (n + 2) + (uint64_t) d.hc_splits * (uint64_t) (d.hc_coef + 1)) +
           tok_act + d.attn_token_bytes + d.engram_row_bytes;
}

/// (token, slot) rows one expert launch of a chunk handles.
inline int64_t stage_rows(int64_t n_used, int chunk) {
    const int64_t rows = (int64_t) chunk * n_used, least = (int64_t) kShortChunk * n_used;
    return rows < least ? least : rows > kStageRows ? kStageRows : rows;
}

constexpr uint64_t kStqMinGuBytes = 64ull << 20;        // floor for pure STQ/EXL3 gate/up scratch (also backs fused small-expert batches)
constexpr uint64_t kStqShortMinGuBytes = 32ull << 20;   // compact gate/up scratch floor for short STQ chunks (<= kStqShortChunk)
constexpr uint64_t kStqCublasWorkspace = 8ull << 20;    // bounded cuBLAS workspace for STQ FP16 GEMMs (main + peer)
constexpr int kAttnBatchSub = 1024;                     // dense attention sub-chunk width for full prompt workspaces
constexpr int kAttnBatchShortSub = 512;                 // compact attention sub-chunk width for <= 512-token workspaces
constexpr uint64_t kAttnIndexBudget = 160ull << 20;     // indexer workspace budget for full prompt workspaces
constexpr uint64_t kAttnShortIndexBudget = 48ull << 20; // compact indexer workspace budget for <= 512-token workspaces

/// Batched-attention fixed workspace bytes for a workspace of capacity `chunk` tokens, scaled from the full
/// `kAttnBatchSub` value in `Dims::attn_fixed_bytes` when `chunk < kAttnBatchSub` (matching `attn_batch.cpp`).
inline uint64_t attn_fixed_for_chunk(uint64_t attn_fixed_full, int chunk) {
    if (attn_fixed_full == 0 || chunk >= kAttnBatchSub) return attn_fixed_full;
    if (attn_fixed_full <= kAttnIndexBudget) return attn_fixed_full;
    const int sub = std::clamp(chunk, 1, kAttnBatchShortSub);
    const uint64_t non_idx = attn_fixed_full - kAttnIndexBudget;
    // Scales linear sub-chunk buffers and adds 256 KiB slack to upper-bound fixed kWindow stage tail in Fp8 and Fp16.
    return (non_idx * (uint64_t) sub + (uint64_t) (kAttnBatchSub - 1)) / (uint64_t) kAttnBatchSub +
           (256ull << 10) + kAttnShortIndexBudget;
}

/// Gate/up scratch size for pure STQ/EXL3 prefill workspaces: covers min(chunk, kShortPrompt) cuBLAS sub-chunks,
/// min(chunk, kShortChunk) shared-expert MMQ sub-chunks, and batched fused small-expert scratch without sizing to
/// full MMQ stage_rows.
inline uint64_t stq_gu_bytes(const Dims& d, int chunk = kShortPrompt) {
    const int stq_c = std::clamp(chunk, 1, kShortPrompt);
    const int sh_c = std::clamp(chunk, 1, kShortChunk);
    const uint64_t stq_chunk = (uint64_t) stq_c * (uint64_t) d.n_ff_exp * 8ull;
    const uint64_t shared = (uint64_t) sh_c * (uint64_t) (d.n_ff_exp * std::max<int64_t>(d.n_shared, 1)) * 8ull;
    const uint64_t floor_gu = chunk <= kStqShortChunk ? kStqShortMinGuBytes : kStqMinGuBytes;
    return std::max({stq_chunk, shared, floor_gu});
}

/// Device bytes that do not: the expert launch buffers and the staged blobs, the attention's sub-chunk buffers.
inline uint64_t fixed_bytes(const Dims& d, int chunk) {
    const uint64_t R = (uint64_t) stage_rows(d.n_used, chunk);
    uint64_t q8 = (uint64_t) d.n_embd * R * 36 / 32 + (uint64_t) d.n_ff_exp * R * 36 / 32;
    uint64_t gu = R * (uint64_t) d.n_ff_exp * 8;
    if (d.all_stq && d.stq_dq_bytes > 0) {
        // Pure STQ/EXL3 packs only use xq1_/xq2_/gu_ for FP16 GEMM sub-chunks (min(chunk, kShortPrompt)),
        // shared/dense MMQ sub-chunks (min(chunk, kShortChunk)), and fused small-expert scratch.
        const int stq_c = std::clamp(chunk, 1, kShortPrompt);
        const int sh_c = std::clamp(chunk, 1, kShortChunk);
        const uint64_t pad512 = 511ull;
        const uint64_t q1_cols = ((uint64_t) std::max(d.n_embd, d.engram_cols) + pad512) & ~pad512;
        const uint64_t q2_cols = ((uint64_t) (d.n_ff_exp * std::max<int64_t>(d.n_shared, 1)) + pad512) & ~pad512;
        const uint64_t xq1 = std::max<uint64_t>((uint64_t) sh_c * q1_cols * 36 / 32,
                                                (uint64_t) stq_c * (uint64_t) d.n_embd * 2);
        const uint64_t xq2 = std::max<uint64_t>((uint64_t) sh_c * q2_cols * 36 / 32,
                                                (uint64_t) stq_c * (uint64_t) d.n_ff_exp * 2);
        q8 = xq1 + xq2;
        gu = stq_gu_bytes(d, chunk);
    }
    // STQ/EXL3 prefill stages one expert per ring slot (not kStageExperts=32 for MMQ), freeing staging VRAM.
    const uint64_t stage_exp = d.stq_dq_bytes > 0 ? 1ull : (uint64_t) kStageExperts;
    return q8 + gu + 2 * (d.expert_blob_bytes * stage_exp + R * 4) + attn_fixed_for_chunk(d.attn_fixed_bytes, chunk) +
           d.stq_dq_bytes;
}

inline uint64_t workspace_bytes(const Dims& d, int chunk) { return fixed_bytes(d, chunk) + per_token_bytes(d) * (uint64_t) chunk; }

/// Device bytes of the long chunks' staged groups of experts, ahead of their products.
inline uint64_t ahead_bytes(const Dims& d) { return kAheadSlots * d.expert_blob_bytes * kStageExperts; }

struct Fit {
    int chunk = 0;       ///< tokens per chunk; 0 when even the least does not fit
    std::string error;
};

/// What a chunk of `chunk` tokens takes on the device for a prompt of `tokens`: its workspaces and, in a long one, the staged groups.
inline uint64_t chunk_bytes(const Dims& d, int chunk, int tokens) {
    const int64_t pairs = (int64_t) (chunk < tokens ? chunk : tokens) * d.n_used;
    // STQ/EXL3 packs do not run the MMQ read-ahead ring, so they do not allocate ahead_bytes(d).
    return workspace_bytes(d, chunk) + (d.stq_dq_bytes == 0 && pairs >= kAheadPairs ? ahead_bytes(d) : 0);
}

/// The largest chunk a prompt of `tokens` can use (halving from `max_chunk`, never below `min_chunk`) that leaves `margin` free.
inline Fit plan_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk = kMaxChunk, int min_chunk = kMinChunk) {
    Fit f;
    for (int c = max_chunk; c >= min_chunk; c /= 2) {
        if (c / 2 >= tokens && c / 2 >= min_chunk) continue;   // half of it holds the prompt
        if (chunk_bytes(d, c, tokens) + margin <= free_bytes) {
            f.chunk = c;
            return f;
        }
    }
    f.error = "not enough free device memory to read this prompt: " + std::to_string(free_bytes >> 20) +
              " MiB free, the prompt workspaces need " + std::to_string((chunk_bytes(d, min_chunk, tokens) + margin) >> 20) +
              " MiB at the smallest chunk (a smaller --max-context or a smaller expert tier leaves more)";
    return f;
}

/// Positions the caches keep when a new sequence starts with `backed` positions mapped: all of them when giving the
/// rest back would free little, else `kKeepPositions`.
inline int64_t keep_positions(int64_t backed, const std::vector<int>& ratios, CacheFormat f) {
    if (backed <= kKeepPositions) return backed;
    return ctxp::cache_bytes(backed, ratios, f) - ctxp::cache_bytes(kKeepPositions, ratios, f) >= kTrimBytes ? kKeepPositions : backed;
}

/// Positions kept when rewinding to position 0 for a prompt that already reserved or expects `min_keep` positions:
/// preserves at least `min_keep` so admission KV backing survives into chunk 0, while still trimming leftover KV
/// from a longer earlier sequence down to `keep_positions(backed, ...)` when `min_keep` is smaller.
inline int64_t rewind_keep_positions(int64_t backed, int64_t min_keep, const std::vector<int>& ratios, CacheFormat f) {
    return std::min(backed, std::max(keep_positions(backed, ratios, f), min_keep));
}

/// Prompt position horizon implied by a chunk request at `pos` (`serve` sets `total_tokens`; CLI sets `n_tokens` and
/// `rows_after`), so a `pos == 0` rewind never trims away KV backing already reserved for the prompt being read.
inline int64_t prompt_keep_positions(int64_t pos, int n_tokens, int total_tokens, int64_t rows_after) {
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    const auto sat_add = [](int64_t a, int64_t b) -> int64_t { return a > kMax - b ? kMax : a + b; };
    const int64_t p = std::max<int64_t>(0, pos);
    const int64_t nt = std::max<int64_t>(0, n_tokens);
    const int64_t tt = std::max<int64_t>(0, total_tokens);
    const int64_t tail = std::max<int64_t>(0, rows_after);
    const int64_t span = std::max<int64_t>({nt, tt, sat_add(nt, tail)});
    return sat_add(p, span);
}

/// FNV-1a hash of one chunk's Engram token window (pos0, T, preceding n_gram-1 history ids, and chunk tokens).
inline uint64_t engram_window_hash(int n_gram, const int32_t* tokens, int T, int64_t pos0,
                                   const std::vector<int32_t>& hist) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix((uint64_t) pos0);
    mix((uint64_t) T);
    const int np = n_gram - 1;
    for (int j = 0; j < np; ++j) {
        const int64_t q = pos0 - np + j;
        const int32_t p = (q >= 0 && q < (int64_t) hist.size()) ? hist[(size_t) q] : 0;
        mix((uint32_t) p);
    }
    for (int t = 0; t < T; ++t) mix((uint32_t) tokens[t]);
    return h;
}

/// Tracks the single session holding a reusable prompt workspace (`short_prompt_` or `between_hold_`) on a model so
/// KV growth, other prompts, image encoding, or memory replans can release it on demand (restoring lent tier slots
/// when `between_hold` is true), and `kv_room_wanted`/`kv_room_take` avoid fighting an active `between_hold` slice.
struct HeldPrompt {
    void* owner = nullptr;
    bool between_hold = false;
    std::function<void()> release;
    std::function<void()> detach;

    void set(void* who, bool is_between_hold, std::function<void()> fn, std::function<void()> detach_fn = nullptr) {
        owner = who;
        between_hold = is_between_hold;
        release = std::move(fn);
        detach = std::move(detach_fn);
    }
    void clear_if(void* who) {
        if (owner == who) {
            owner = nullptr;
            between_hold = false;
            release = nullptr;
            detach = nullptr;
        }
    }
    bool release_if(void* except = nullptr) {
        if (!owner || owner == except) return false;
        auto fn = std::move(release);
        owner = nullptr;
        between_hold = false;
        detach = nullptr;
        if (fn) fn();
        return true;
    }
    /// Detaches a standing short-prompt holder without freeing the shared workspace; falls back to full release
    /// when the current holder owns a `between_hold` workspace (which must restore lent tier slots).
    bool detach_short_if(void* except = nullptr) {
        if (!owner || owner == except) return false;
        if (!between_hold && detach) {
            auto fn = std::move(detach);
            owner = nullptr;
            between_hold = false;
            release = nullptr;
            fn();
            return true;
        }
        return release_if(except);
    }
};

/// Guards against resuming or saving partial GPU layer state left behind by a mid-chunk prefill stop: rejects
/// continuation at `pos > 0` and `running_state(save=true)` until a checkpoint restore or a `pos == 0` reset clears it.
struct RunningGuard {
    bool invalid = false;
    void mark_invalid() { invalid = true; }
    void on_restore() { invalid = false; }
    void on_trim(int64_t keep) {
        if (keep <= 0) invalid = false;
    }
    bool begin_pos(int64_t pos) {
        if (pos == 0) {
            invalid = false;
            return true;
        }
        return !invalid;
    }
    bool can_save() const { return !invalid; }
};

/// Indices into `layers` of the Engram layers a chunk running layers 0..n_run-1 applies, in layer order.
/// Picture rows (`picture_rows == true`) skip Engram completely, so none are staged or timed.
inline std::vector<size_t> engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows) {
    std::vector<size_t> order;
    if (picture_rows) return order;
    for (size_t k = 0; k < layers.size(); ++k)
        if (layers[k] >= 0 && layers[k] < n_run) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return layers[a] < layers[b]; });
    return order;
}

/// Tokens to plan a chunk's workspaces and tier-loan policy for. When `between` is true (other slots decode between
/// chunks), plan strictly for this chunk (`n_tokens`) rather than remaining `total_tokens` so concurrent prefills stay
/// on the standing short-prompt path beside the warm VRAM tier (or lend only a bounded slice for `n_tokens` when tight).
/// Otherwise, when the caller supplies remaining `total_tokens`, plan for `max(total_tokens, n_tokens)` so trailing
/// remainders stay on the short-prompt path instead of lending and reclaiming the VRAM tier again; fall back to
/// `reopen_plan` only on intermediate chunks with no `total_tokens`.
inline int plan_chunk_tokens(int reopen_plan, int total_tokens, int n_tokens, bool more, bool between = false) {
    if (between) return n_tokens;
    if (total_tokens > 0) return std::max(total_tokens, n_tokens);
    return (more && reopen_plan > 0) ? std::max(reopen_plan, n_tokens) : n_tokens;
}

/// Device bytes to lend from the expert tier to fit workspaces for a prompt planned for `tokens`.
/// Defined after `split_stq_peer_headroom()` below so split STQ runs include partner peer headroom.
inline uint64_t split_stq_peer_headroom(const Dims& d, int max_tokens, int64_t chunk_rows = 2048);

inline uint64_t lend_bytes(const Dims& d, int tokens, bool split_peer = false) {
    const int c = target_chunk(tokens);
    const uint64_t peer = split_peer ? split_stq_peer_headroom(d, std::min(c, tokens)) : 0;
    return chunk_bytes(d, c, tokens) + std::max<uint64_t>(kMargin, peer) + (256ull << 20);
}

/// Whether a concurrent (`between`) chunk may keep its prompt workspace allocated across decode windows instead of
/// tearing down and reclaiming the expert tier on every chunk. Keeps the standing short-prompt workspace (zero tier
/// lending) and any bounded partial-lend workspace that left live hot expert slots on every card; tears down and
/// restores lent slots whenever `lend_all()` emptied any card's tier.
inline bool keep_between_workspace(bool short_prompt, bool any_tier_empty) {
    return short_prompt || !any_tier_empty;
}

enum class ChunkStatus { Done, Stopped, Error };

struct ChunkRunResult {
    bool ok = true;
    bool stopped = false;
};

/// Next chunk width for splitting `rem` tokens into `ceil(rem / cap)` chunks without producing a tiny inefficient
/// tail chunk alongside full chunks: emits full `cap` chunks while `rem > 2 * cap` (preserving maximum MoE batch
/// amortization and Engram read-ahead continuity), then splits the final two-chunk tail (`cap < rem <= 2 * cap`)
/// evenly into two aligned halves (`>= cap / 2` each).
inline int even_tail_chunk(int rem, int cap, int align = 128) {
    if (rem <= 0 || cap <= 0) return 0;
    if (rem <= cap) return rem;
    if (rem > 2 * cap) return cap;
    const int raw = (rem + 1) / 2;
    if (align <= 1 || cap < align) return std::min(cap, raw);
    const int lo_min = std::max(1, rem - cap);
    const int up = ((raw + align - 1) / align) * align;
    const int dn = (raw / align) * align;
    if (dn >= lo_min && dn > 0 && (up > cap || (raw - dn) <= (up - raw))) return dn;
    if (up <= cap && up >= lo_min) return up;
    return std::min(cap, std::max(lo_min, raw));
}

/// Causal query-key attention pairs evaluated by `rows` tokens starting at position `pos0`.
inline double attention_pairs(int64_t pos0, int64_t rows) {
    if (rows <= 0) return 0.0;
    const double p0 = (double) std::max<int64_t>(0, pos0);
    const double r = (double) rows;
    return r * p0 + 0.5 * r * (r + 1.0);
}

/// Fitted 2-feature prefill latency line: `fixed_ms + row_ms * rows + pair_ms * attention_pairs`.
struct PrefillCostLine {
    double fixed_ms = 0.0;
    double row_ms = 0.0;
    double pair_ms = 0.0;

    double predict(double rows, double pairs) const {
        return std::max(0.0, fixed_ms + row_ms * rows + pair_ms * pairs);
    }
};

/// Exponentially decayed 2-feature (linear row + quadratic attention-pair) online prefill cost estimator.
/// Regularizes the 2x2 normal equations with a weak zero-origin prior and clamps slopes non-negative so cold or
/// collinear samples degrade smoothly to a linear rate without oscillation.
struct PrefillCostModel {
    static constexpr double kDecay = 0.85;
    static constexpr double kPriorSamples = 0.25;
    static constexpr double kWholeRest = 1.1;   // merge a <=10% remainder into one chunk to avoid an extra fixed sweep

    std::array<double, 9> s{};   // {w, R, P, t, RR, RP, PP, Rt, Pt}

    bool ready() const { return s[0] > 0.0; }

    PrefillCostLine line() const {
        PrefillCostLine out;
        if (s[0] <= 0.0) return out;
        const double w = s[0], r = s[1] / w, p = s[2] / w, t = s[3] / w;
        if (!(r > 0.0)) return out;
        const double prior = kPriorSamples * (128.0 * 128.0) / (r * r);
        const double c = w - prior;
        const double rr = s[4] - c * r * r;
        const double rp = s[5] - c * r * p;
        const double pp = s[6] - (c - prior) * p * p;
        const double rt = s[7] - c * r * t;
        const double pt = s[8] - c * p * t;
        const double det = rr * pp - rp * rp;
        if (det > 1e-12 && std::isfinite(det)) out.pair_ms = std::max(0.0, (pt * rr - rt * rp) / det);
        if (rr > 1e-12 && std::isfinite(rr)) out.row_ms = std::max(0.0, (rt - rp * out.pair_ms) / rr);
        else out.row_ms = std::max(0.0, t / r);
        out.fixed_ms = t - out.row_ms * r - out.pair_ms * p;
        if (!std::isfinite(out.fixed_ms) || !std::isfinite(out.row_ms) || !std::isfinite(out.pair_ms)) return {};
        return out;
    }

    void observe(int64_t rows, double pairs, double ms) {
        if (rows <= 0 || !std::isfinite(pairs) || pairs < 0.0 || !std::isfinite(ms) || ms <= 0.0) return;
        double t = ms;
        if (s[0] > 0.0) {
            const double pred = line().predict((double) rows, pairs);
            const double mean_t = s[3] / s[0];
            const double cap_t = std::max(pred, mean_t) * 4.0;
            if (cap_t > 0.0 && t > cap_t) t = cap_t;
        }
        for (double& v : s) v *= kDecay;
        const double r = (double) rows;
        const double add[9] = {1.0, r, pairs, t, r * r, r * pairs, pairs * pairs, r * t, pairs * t};
        for (size_t i = 0; i < 9; ++i) s[i] += add[i];
    }

    /// Sizes the next chunk at `pos0` for `rem` tokens within `[min_cap, base_cap]` to fit `target_ms`, merging a
    /// small (<= 10%) remainder whole and splitting two-chunk tails evenly via `even_tail_chunk`.
    int plan_chunk(int64_t pos0, int rem, int base_cap, int min_cap, double target_ms, int align = 128) const {
        if (rem <= 0 || base_cap <= 0) return 0;
        const int floor_c = std::clamp(min_cap, 1, base_cap);
        if (rem <= floor_c) return rem;
        if (!ready() || !std::isfinite(target_ms) || target_ms <= 0.0) return even_tail_chunk(rem, base_cap, align);
        const PrefillCostLine ln = line();
        const int step = std::max(1, align);
        int lo = (floor_c + step - 1) / step;
        int hi = base_cap / step;
        int unit = floor_c;
        if (lo <= hi) {
            int best = lo;
            while (lo <= hi) {
                const int mid = lo + (hi - lo) / 2;
                const int cand = mid * step;
                if (ln.predict((double) cand, attention_pairs(pos0, cand)) <= target_ms) {
                    best = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            unit = std::clamp(best * step, floor_c, base_cap);
        }
        if (rem <= unit) return rem;
        if (rem <= base_cap && (double) rem <= kWholeRest * (double) unit) return rem;
        return even_tail_chunk(rem, unit, align);
    }
};

/// Per-layer decoder suffix keep counts for a segment of `n_tokens` inside `prefill_batch`.
struct DecoderLayerKeep {
    int attn_keep = 0;
    int ffn_keep = 0;
    bool skip_attn_hc_mix = false;   ///< true on final KV-only layer where `coef_a` is never consumed
};

/// True when layer `il` is the final layer and computes no compressed KV, indexer output, Engram, or dump output,
/// so only the trailing sliding-window rows need attention and post-KV FFN + attention HC mixes can be skipped.
inline bool final_layer_kv_only_eligible(int il, int n_layers, bool dump_empty, bool owns_cache, bool is_index_source,
                                         bool has_engram) {
    return dump_empty && n_layers > 1 && il == n_layers - 1 && !owns_cache && !is_index_source && !has_engram;
}

/// Computes how many trailing rows of a `n_tokens` segment must run attention and FFN at layer `il` in `prefill_batch`.
/// Preserves exact compressed KV for `[0, n_tokens)` at `skip_layer` and all `ring_slots` (`kWindowSlots` = 136,
/// covering `window` plus the 8-token live-slot rewind slack) plus drafter feature taps at `chunk_end` across all
/// layers `0..n_layers-1`.
inline DecoderLayerKeep batch_decoder_layer_keep(int il, int n_layers, int skip_layer, int window, int ring_slots,
                                                 int n_tokens, bool dump_empty, bool final_kv_only) {
    if (n_tokens <= 0) return {};
    const int n_ffn = n_layers - (dump_empty ? 1 : 0);
    const int keep_base = std::max({1, window, ring_slots});
    if (il == n_layers - 1 && final_kv_only) {
        return {std::min(n_tokens, keep_base), 0, true};
    }
    if (!dump_empty || skip_layer <= 0 || il < skip_layer || window <= 0 || n_layers <= skip_layer) {
        return {n_tokens, il < n_ffn ? n_tokens : 0, il >= n_ffn};
    }
    const int64_t step = std::max(0, window - 1);
    const int64_t attn_need =
        il == skip_layer ? (int64_t) n_tokens : (int64_t) keep_base + (int64_t) (n_layers - 1 - il) * step;
    const int64_t ffn_need = il >= n_ffn ? 0 : (int64_t) keep_base + (int64_t) (n_layers - 2 - il) * step;
    return {
        (int) std::min<int64_t>(n_tokens, std::max<int64_t>(1, attn_need)),
        (int) std::min<int64_t>(n_tokens, std::max<int64_t>(0, ffn_need)),
        il >= n_ffn,
    };
}

/// Earliest safe resume/save position after `prefill_batch` pruned decoder / final-layer rows up to `stop`:
/// preserves the full `ring_slots - window` (8-token) live-slot rewind slack while blocking rewinds whose
/// `window`-token attention span reaches behind the `ring_slots` exact ring entries.
inline int64_t batch_pruned_whole_from(int64_t stop, int window, int ring_slots) {
    const int slack = std::max(0, ring_slots - window);
    return whole_from(stop, slack);
}

/// Drives `n` tokens in chunks up to `cap` (splitting two-chunk tails evenly via `even_tail_chunk`), checking `stop`
/// before and after each chunk and distinguishing clean mid-chunk stops (`ChunkStatus::Stopped`) from errors
/// (`ChunkStatus::Error`). Reports progress only for completed chunks and runs `on_abort` + `cancel_ahead` on stop or
/// error so streams and prefetched reads drain cleanly.
template <class RunChunk, class AbortFn, class CancelAheadFn>
inline ChunkRunResult run_chunks(int n, int cap, RunChunk&& run_chunk, const std::function<bool()>& stop,
                                 const std::function<void(int)>& on_progress, AbortFn&& on_abort,
                                 CancelAheadFn&& cancel_ahead) {
    ChunkRunResult out;
    for (int off = 0; off < n;) {
        if (stop && stop()) {
            out.stopped = true;
            cancel_ahead();
            break;
        }
        const int T = even_tail_chunk(n - off, cap);
        const ChunkStatus st = run_chunk(off, T);
        if (st == ChunkStatus::Error) {
            on_abort();
            cancel_ahead();
            out.ok = false;
            return out;
        }
        if (st == ChunkStatus::Stopped) {
            out.stopped = true;
            on_abort();
            cancel_ahead();
            break;
        }
        off += T;
        if (on_progress) on_progress(off);
        if (stop && stop()) {
            out.stopped = true;
            cancel_ahead();
            break;
        }
    }
    return out;
}

/// Active STQ/EXL3 expert descriptor for peer-prefill load balancing (free of CUDA so unit tests drive it directly).
struct StqPeerItem {
    int64_t rows = 0;
    uint64_t bytes = 0;
    bool from_ram = true;  ///< false when offloading a main-VRAM expert to an idle split partner
};

struct StqPeerSplit {
    bool peer_f16_ok = false;      ///< true when peer receives zero fused (<= fused_rows) experts and can copy FP16 x
    size_t pull_from_peer = 0;     ///< largest-row peer experts pulled to main (after descending-row sort)
    size_t give_from_ram = 0;      ///< eligible RAM/offload experts handed to peer (prefix of `ram_items`)
};

/// Prices the main-vs-peer split of one STQ/EXL3 prefill layer from measured link/compute rates (`link0`, `link1`,
/// `rows0`, `rows1`). `peer_items` must be sorted descending by `rows` (only large experts when `peer_f16_ok` pulled
/// fused ones out); `ram_items` is sorted ascending by `rows` when `!peer_reduce` (or descending by `rows` with
/// `from_ram` items first when `peer_reduce`, maximizing compute per transferred blob). `main_work` and `main_bytes`
/// cover experts already committed to main (VRAM-resident, file-backed, or fused experts kept on main).
inline StqPeerSplit plan_stq_peer_split(double link0, double link1, double rows0, double rows1, int n_tokens,
                                        int n_embd, int fused_rows, bool peer_f16_ok, double main_work,
                                        double main_bytes, const std::vector<StqPeerItem>& peer_items,
                                        const std::vector<StqPeerItem>& ram_items, bool peer_reduce = false) {
    StqPeerSplit out;
    out.peer_f16_ok = peer_f16_ok;
    if (link0 <= 0.0 || link1 <= 0.0 || rows0 <= 0.0 || rows1 <= 0.0) return out;

    // Large STQ experts pay a fixed FP16 dequant + weight-read cost (~320 MMQ-equiv rows) plus Tensor-Core
    // FP16 GEMM per row (~0.70 MMQ-equiv rows); small fused experts read only their compressed blob.
    auto exp_work = [&](int64_t ne) -> double {
        return ne > fused_rows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    const double out_row = 4.0 * (double) n_embd;
    const double inv_r0 = 1.0 / rows0, inv_r1 = 1.0 / rows1;
    const double p2p_raw = std::min(link0, link1);
    const double inv_l0 = 1.0 / (0.70 * link0);
    const double inv_l1_rx = 1.0 / (0.55 * link1);
    const double inv_p2p_out = 1.0 / (0.35 * p2p_raw);
    const double inv_l0_red = 1.0 / (0.80 * link0);
    const double inv_l1_red = 1.0 / (0.80 * link1);
    const double inv_p2p_red = 1.0 / (0.80 * p2p_raw);
    const double x_bytes = (double) n_tokens * (double) n_embd * (peer_f16_ok ? 2.0 : 4.0);
    const double t_x_base = x_bytes / (0.70 * p2p_raw);
    const double t_x_red = x_bytes * inv_p2p_red;
    const double t_out_red = (double) n_tokens * out_row * inv_p2p_red;

    double m_work0 = main_work, m_ram_b0 = main_bytes;
    for (const StqPeerItem& it : ram_items) {
        m_work0 += exp_work(it.rows);
        if (it.from_ram) m_ram_b0 += (double) it.bytes;
    }
    double p_work0 = 0.0;
    int64_t p_rows0 = 0;
    for (const StqPeerItem& it : peer_items) {
        p_work0 += exp_work(it.rows);
        p_rows0 += it.rows;
    }
    auto eval_times = [&](double mw, double mb, double pw, double prb, int64_t pr, bool has_peer,
                          double& tm, double& tp) {
        if (!has_peer) {
            tm = std::max(mw * inv_r0, mb * (peer_reduce ? inv_l0_red : inv_l0));
            tp = 0.0;
            return;
        }
        if (peer_reduce && pr > n_tokens) {
            // Peer accumulates weighted outputs locally while H2D blobs stream uncontended, then copies [n_tokens] once.
            tm = std::max(mw * inv_r0, mb * inv_l0_red);
            tp = t_x_red + std::max(pw * inv_r1, prb * inv_l1_red) + t_out_red;
            return;
        }
        const double p_out = (double) pr * out_row;
        tm = std::max(mw * inv_r0, (mb + p_out) * inv_l0);
        tp = std::max({t_x_base + pw * inv_r1, t_x_base + p_out * inv_p2p_out, (x_bytes + prb) * inv_l1_rx});
    };

    double tm0 = 0.0, tp0 = 0.0;
    eval_times(m_work0, m_ram_b0, p_work0, 0.0, p_rows0, !peer_items.empty(), tm0, tp0);
    double best_t = std::max(tm0, tp0);

    if (tp0 > tm0 && !peer_items.empty()) {
        // Peer is heavier (compute or P2P return rows): pull largest-row peer experts to main.
        double mw = m_work0, mb = m_ram_b0, pw = p_work0;
        int64_t pr = p_rows0;
        for (size_t s = 1; s <= peer_items.size(); ++s) {
            const StqPeerItem& it = peer_items[s - 1];
            const double w = exp_work(it.rows);
            mw += w;
            mb += (double) it.bytes;
            pw -= w;
            pr -= it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, 0.0, pr, s < peer_items.size(), tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.pull_from_peer = s;
            }
            if (tm >= tp) break;
        }
    } else if (tm0 > tp0 && !ram_items.empty()) {
        // Main is heavier: hand RAM / offload experts to peer.
        double mw = m_work0, mb = m_ram_b0, pw = p_work0, prb = 0.0;
        int64_t pr = p_rows0;
        for (size_t k = 1; k <= ram_items.size(); ++k) {
            const StqPeerItem& it = ram_items[k - 1];
            const double w = exp_work(it.rows);
            mw -= w;
            if (it.from_ram) mb -= (double) it.bytes;
            pw += w;
            prb += (double) it.bytes;
            pr += it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, prb, pr, true, tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.give_from_ram = k;
            }
            if (tp >= tm) break;
        }
    }
    return out;
}

constexpr int kStqPeerFusedRows = 24;
constexpr int64_t kStqPeerMinChunkRows = 512;
constexpr int64_t kStqPeerChunkCandidates[3] = {2048, 1024, kStqPeerMinChunkRows};
constexpr uint64_t kStqPeerSlackBytes = 64ull << 20;       // streams, events and driver headroom checked in open()
constexpr uint64_t kStqPeerTierSlackBytes = 64ull << 20;   // peer slot/scratch allocation granularity between plan and open()

struct StqPeerDims {
    int64_t n_embd = 0, n_ff = 0;
    int64_t max_tokens = 0, max_rows = 0;
    uint64_t max_blob_bytes = 0;
    uint64_t fused_scratch_bytes = 0;
    uint64_t fused_plan_bytes = 0;
};

struct StqPeerConfig {
    int64_t chunk_rows = 0;
    bool with_acc = false;
    bool fp16_x = false;
};

/// Exact peer-device buffer footprint of StqPeerPrefill for one `chunk_rows` candidate (clamped to `max_rows`).
/// When `with_acc` is true, adds the optional peer-side weighted-sum reduction buffers (`d_acc_`, `d_w_`, `d_pair_`).
/// When `fp16_x` is true, allocates `d_x_` in FP16 (half size) and omits the FP32-only fused-kernel scratch/plan.
inline uint64_t stq_peer_footprint(const StqPeerDims& d, int64_t chunk_rows, bool with_acc = false,
                                   bool fp16_x = false) {
    if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0) return 0;
    const int64_t cr = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, d.max_rows));
    const uint64_t n = (uint64_t) d.n_embd, ff = (uint64_t) d.n_ff;
    uint64_t b = 0;
    b += (uint64_t) d.max_tokens * n * (fp16_x ? 2 : 4);   // d_x_
    b += (uint64_t) d.max_rows * 4;                         // d_tok_
    b += (uint64_t) cr * 4;                                 // d_ident_
    b += (uint64_t) cr * n * 2;                             // d_xq1_
    b += (uint64_t) cr * ff * 2;                            // d_xq2_
    b += (uint64_t) cr * 2 * ff * 4;                        // d_gu_
    b += 2 * d.max_blob_bytes;                              // d_blob_[2]
    b += 2 * 2 * ff * n * 2;                                // dq_gu_[2]
    b += 2 * n * ff * 2;                                    // dq_dn_[2]
    b += 2 * (uint64_t) cr * n * 4;                         // d_out_[2]
    b += kStqCublasWorkspace;                               // d_blas_ws_
    if (!fp16_x) {
        b += d.fused_scratch_bytes;                         // d_fused_scr_
        b += d.fused_plan_bytes;                            // d_fused_plan_[2]
    }
    if (with_acc) {
        b += (uint64_t) d.max_tokens * n * 4;               // d_acc_
        b += (uint64_t) d.max_rows * 4;                     // d_w_
        b += (uint64_t) d.max_rows * 4;                     // d_pair_
    }
    return b;
}

/// Picks the best StqPeerPrefill buffer configuration whose footprint + `kStqPeerSlackBytes` fits in `avail`.
/// Prefers peer-side reduction (when enabled) and full FP32 `d_x_`, falling back to half-size FP16 `d_x_` when
/// `allow_fp16_x` is true and tight peer VRAM leaves less than the FP32 footprint (e.g. post-plan driver overhead).
inline StqPeerConfig stq_peer_pick_config(const StqPeerDims& d, uint64_t avail, bool enable_reduce,
                                          bool allow_fp16_x) {
    StqPeerConfig cfg;
    for (const bool try_acc : {true, false}) {
        if (try_acc && (!enable_reduce || (d.n_embd & 3) != 0)) continue;
        for (const bool try_fp16 : {false, true}) {
            if (try_fp16 && !allow_fp16_x) continue;
            for (const int64_t c : kStqPeerChunkCandidates) {
                const uint64_t need = stq_peer_footprint(d, c, try_acc, try_fp16);
                if (need > 0 && need + kStqPeerSlackBytes <= avail) {
                    cfg.chunk_rows = std::min<int64_t>(c, d.max_rows);
                    cfg.with_acc = try_acc;
                    cfg.fp16_x = try_fp16;
                    return cfg;
                }
            }
        }
    }
    return cfg;
}

/// Peer VRAM ExpertTier must hold back beside peer-reserve-mib so StqPeerPrefill::open() fits at least its smallest
/// chunk candidate (`kStqPeerMinChunkRows`) plus runtime slack after peer slot and scratch allocations.
inline uint64_t stq_peer_reserve_bytes(const StqPeerDims& d) {
    const uint64_t fp = stq_peer_footprint(d, kStqPeerMinChunkRows);
    return fp > 0 ? fp + kStqPeerSlackBytes + kStqPeerTierSlackBytes : 0;
}

/// Free VRAM above `free_floor` needed on a split partner card so `StqPeerPrefill::open()` opens with peer-side
/// reduction and full FP32 activations (`with_acc = true`, `fp16_x = false`) at `max_tokens`, including
/// `kSplitShareHeadroom` and `kStqPeerSlackBytes`.
inline uint64_t split_stq_peer_headroom(const Dims& d, int max_tokens, int64_t chunk_rows) {
    if (d.stq_dq_bytes == 0 || max_tokens <= 0 || d.n_embd <= 0 || d.n_ff_exp <= 0) return 0;
    constexpr uint64_t kExl3Had = 128;   // Hadamard block width matching cpu::kExl3Had / exl3_kernels.cu
    auto al256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
    auto split_scr = [&](uint64_t rows, uint64_t dim) -> uint64_t {
        return 2 * al256(rows * dim * 2) + al256(rows * (dim / kExl3Had) * 4);
    };
    const uint64_t c = (uint64_t) kStqPeerFusedRows;
    StqPeerDims sp;
    sp.n_embd = d.n_embd;
    sp.n_ff = d.n_ff_exp;
    sp.max_tokens = max_tokens;
    sp.max_rows = (int64_t) max_tokens * std::max<int64_t>(d.n_used, 1);
    sp.max_blob_bytes = d.expert_blob_bytes;
    sp.fused_scratch_bytes = split_scr(2 * c, (uint64_t) d.n_embd) + al256(2 * c * (uint64_t) d.n_ff_exp * 4) +
                             split_scr(c, (uint64_t) d.n_ff_exp) + al256(c * (uint64_t) d.n_embd * 4);
    sp.fused_plan_bytes = 64;
    const uint64_t fp = stq_peer_footprint(sp, chunk_rows, /*with_acc=*/true, /*fp16_x=*/false);
    return fp > 0 ? kSplitShareHeadroom + fp + kStqPeerSlackBytes : 0;
}

// The layer split count alone cannot rule out a peer, even when this layer has no peer share.
// Zero configured workers selects the startup default. Calibration also checks the live pool size.
inline bool adaptive_cpu_allowed(int cards, bool peer, bool has_stq, bool reproducible, int workers) {
    return cards == 1 && !peer && !has_stq && !reproducible && workers != 1;
}

struct CpuExpertRows {
    int64_t pairs;
    int new_inputs;   // distinct tokens not already needed by smaller experts
};

/// Hardware rates for heterogeneous CPU+GPU prefill of pinned RAM experts.
struct CpuPrefillRates {
    double link0 = 0.0;        ///< main GPU effective pinned H2D/D2H bytes/s
    double rows0 = 0.0;        ///< main GPU MMQ rows/s
    double batch_base_s = 0.0; ///< CPU fixed seconds per ExpertJobMulti batch (<= max_t rows)
    double batch_row_s = 0.0;  ///< CPU incremental seconds per row within a batch
    double quant_tok_s = 0.0;  ///< CPU activation quantize seconds per token (parallelized)
    int max_t = 8;             ///< rows per CPU multi-token batch (kernels::cpu::MAXT)
};

/// Prices how many pinned RAM experts from the front of `ram_rows` the CPU should compute beside the main GPU in a
/// non-read-ahead chunk (`routed()`) so `max(t_gpu(k), t_cpu(k)) + t_ret(k)` is minimized without exceeding
/// `max_cpu_rows`. Mirrors `prefill::peer_plan`: each expert moved to CPU sheds `blob` H2D bytes and `c` GPU rows
/// while adding `ceil(c/max_t)*batch_base_s + c*batch_row_s` CPU compute and `c*out_row_bytes` serialized H2D return
/// bytes queued in `finish_share()` after `cpu_thread.join()`. When `small_rows > 0`, cold experts with at most
/// `small_rows` pairs are still offloaded after whole-layer PCIe bytes fall behind total GPU compute (because
/// `routed()` streams in 2-buffer launch groups that can stall locally on cold RAM experts), bounded so CPU work and
/// return H2D stay within half of `t_gpu`. Pure and deterministic for fixed rates and routing.
inline int cpu_prefill_take(const CpuPrefillRates& r, const std::vector<CpuExpertRows>& ram_rows, int64_t main_rows,
                            double main_bytes, double blob, double x_row_bytes, double out_row_bytes,
                            int max_cpu_rows, bool keep_one_gpu = false, int small_rows = 0) {
    if (r.link0 <= 0.0 || r.rows0 <= 0.0 || (r.batch_base_s <= 0.0 && r.batch_row_s <= 0.0) || r.max_t <= 0 ||
        max_cpu_rows <= 0 || ram_rows.empty())
        return 0;
    const size_t N = ram_rows.size();
    const size_t max_k = keep_one_gpu ? N - 1 : N;
    if (max_k == 0) return 0;
    int64_t all = 0;
    for (const auto& expert : ram_rows) all += expert.pairs;
    const double input_s = x_row_bytes / r.link0 + r.quant_tok_s;
    int best = 0;
    double best_t = std::max((main_bytes + (double) N * blob) / r.link0, (double) (main_rows + all) / r.rows0);
    int64_t taken = 0;
    double cpu_compute = 0.0;
    for (size_t k = 1; k <= max_k; ++k) {
        const auto& expert = ram_rows[k - 1];
        const int64_t c = expert.pairs;
        if (taken + c > max_cpu_rows) break;
        const double prev_bytes = main_bytes + (double) (N - (k - 1)) * blob;
        const int64_t prev_rows = main_rows + (all - taken);
        const bool pcie_bound = prev_bytes / r.link0 > (double) prev_rows / r.rows0;
        if (!pcie_bound && (c > small_rows || (double) c * out_row_bytes >= blob)) break;
        taken += c;
        const int64_t batches = (c + r.max_t - 1) / r.max_t;
        cpu_compute += expert.new_inputs * input_s;
        cpu_compute += (double) batches * r.batch_base_s + (double) c * r.batch_row_s;
        const int64_t m_rows = main_rows + (all - taken);
        const double m_bytes = main_bytes + (double) (N - k) * blob;
        const double t_gpu = std::max(m_bytes / r.link0, (double) m_rows / r.rows0);
        const double t_ret = (double) taken * out_row_bytes / r.link0;
        if (!pcie_bound) {
            if (best != (int) (k - 1) || cpu_compute + t_ret > 0.5 * t_gpu) break;
            best = (int) k;
            continue;
        }
        const double t = std::max(t_gpu, cpu_compute) + t_ret;
        if (t < best_t) {
            best_t = t;
            best = (int) k;
        }
    }
    return best;
}

}  // namespace basalt::models::deepseek41::prefillp
