// src/models/deepseek41/graph_cache_policy.hpp - bounded CUDA graph cache policies for DeepSeek-V4.1:
//   - SoloGraphOwner: single-session ownership of solo head/tail CUDA graphs on a DsModel.
//   - BatchGraphLru: fixed-capacity LRU tracker for DSpark batched CUDA graph sizes S (2..kDsparkMaxBatchSlots).
//   - instantiate_with_oom_fallback: OOM-tolerant graph instantiation (evict -> retry once -> eager fallback).
// Free of CUDA so CPU unit tests drive every policy transition directly.
#pragma once

#include <array>
#include <cstddef>
#include <utility>

namespace basalt::models::deepseek41 {

/// Maximum number of distinct DSpark batch sizes (S >= 2) kept instantiated simultaneously.
constexpr int kDsparkMaxCachedBatchSizes = 4;

/// Maximum number of distinct main-model batch (R, lossy) buckets kept instantiated per card.
constexpr int kBatchMaxCachedBuckets = 16;

/// Quantizes a batch decode row count `rows` down to at most `kBatchMaxCachedBuckets` (16) canonical graph
/// widths across 1..64 so variable draft counts never thrash the per-card CUDA graph LRU cache:
///   - 1..6:   exact (1, 2, 3, 4, 5, 6) — zero trimming on solo windows
///   - 7..23:  step 4 (6 for 7, then 8, 12, 16, 20) — preserves 12, 16, 20 exactly
///   - 24+:    step 8 (24, 32, 40, 48, 56, 64, ...) — preserves 24, 32, 40, 48, 56, 64 exactly
constexpr int batch_window_rows_class(int rows) {
    if (rows <= 6) return rows;
    if (rows < 8) return 6;
    if (rows < 24) return (rows / 4) * 4;
    return (rows / 8) * 8;
}

/// Packs a batch decode row count `rows` (>= 1) and lossy-routing flag into a positive LRU key.
constexpr int batch_graph_key(int rows, bool lossy) { return rows * 2 + (lossy ? 1 : 0); }

/// Tracks the single session currently allowed to hold instantiated solo CUDA graphs on a DsModel.
/// At most one session runs solo at any instant, so transferring ownership releases the previous owner's
/// solo graphs before the new owner instantiates its own — bounding solo graph VRAM to 1x instead of N_sessions x.
template <class T>
struct SoloGraphOwner {
    T* current = nullptr;

    /// Transfers ownership to `next`. If another session currently owns solo graphs, invokes `release(prev)`
    /// before assigning `current = next`. Returns true if a previous owner was evicted.
    template <class ReleaseFn>
    bool acquire(T* next, ReleaseFn&& release) {
        if (current == next) return false;
        bool evicted = false;
        if (current != nullptr) {
            T* prev = current;
            current = nullptr;   // clear before release in case release throws or re-enters
            release(prev);
            evicted = true;
        }
        current = next;
        return evicted;
    }

    /// Releases the current owner (if any) and clears ownership. Returns true if an owner was released.
    template <class ReleaseFn>
    bool clear(ReleaseFn&& release) {
        return acquire(nullptr, std::forward<ReleaseFn>(release));
    }

    /// Clears ownership when `owner` is destroyed or explicitly relinquishes ownership.
    void relinquish(T* owner) {
        if (current == owner) current = nullptr;
    }
};

/// Fixed-capacity LRU tracker for cached DSpark batch sizes S (2..kDsparkMaxBatchSlots).
/// Most-recently-used key sits at index 0; least-recently-used sits at index `count - 1`.
template <int Cap>
struct BatchGraphLru {
    static_assert(Cap >= 1);
    std::array<int, (size_t) Cap> keys{};
    int count = 0;

    int size() const { return count; }

    bool contains(int key) const {
        for (int i = 0; i < count; ++i)
            if (keys[(size_t) i] == key) return true;
        return false;
    }

    /// Marks `key` as most-recently-used (inserting it if absent). If inserting a new key exceeds `Cap`,
    /// evicts and returns the least-recently-used victim key; otherwise returns -1.
    int touch(int key) {
        for (int i = 0; i < count; ++i) {
            if (keys[(size_t) i] == key) {
                for (int j = i; j > 0; --j) keys[(size_t) j] = keys[(size_t) j - 1];
                keys[0] = key;
                return -1;
            }
        }
        int victim = -1;
        if (count == Cap) {
            victim = keys[(size_t) (Cap - 1)];
            --count;
        }
        for (int j = count; j > 0; --j) keys[(size_t) j] = keys[(size_t) j - 1];
        keys[0] = key;
        ++count;
        return victim;
    }

    /// Removes `key` if present. Returns true if it was removed.
    bool erase(int key) {
        for (int i = 0; i < count; ++i) {
            if (keys[(size_t) i] == key) {
                for (int j = i; j + 1 < count; ++j) keys[(size_t) j] = keys[(size_t) j + 1];
                --count;
                return true;
            }
        }
        return false;
    }

    /// Pops and returns the least-recently-used key that differs from `keep` (pass < 0 to allow any key),
    /// or -1 if no eligible key exists.
    int pop_lru_other(int keep) {
        for (int i = count - 1; i >= 0; --i) {
            if (keys[(size_t) i] != keep) {
                const int victim = keys[(size_t) i];
                for (int j = i; j + 1 < count; ++j) keys[(size_t) j] = keys[(size_t) j + 1];
                --count;
                return victim;
            }
        }
        return -1;
    }

    void clear() { count = 0; }
};

/// Outcome of attempting to instantiate a captured CUDA graph under an OOM-tolerant policy.
enum class GraphInstantiateOutcome {
    Ready,          ///< Graph instantiated (initially or after eviction + single retry); caller should launch it.
    FallbackEager,  ///< Still OOM after eviction/retry; caller should execute the captured body eagerly.
    Failed,         ///< Non-OOM failure; caller should fail with `last_status`.
};

struct GraphInstantiateResult {
    GraphInstantiateOutcome outcome = GraphInstantiateOutcome::Failed;
    bool evicted = false;      ///< True when cached graphs were evicted before retrying.
    bool retried = false;      ///< True when instantiation was retried once after eviction.
    bool warn_eager = false;   ///< True on the first transition to eager fallback (rate-limited warning).
};

/// Drives the bounded-VRAM graph instantiation fallback:
///   1. Try `instantiate()`.
///   2. On OOM (`is_oom`): if `evict()` frees any cached graphs (returns true), retry `instantiate()` once.
///   3. If still OOM, transition to `FallbackEager` (raising `warn_eager` once until a later instantiation succeeds).
///   4. On any non-OOM failure, return `Failed`.
template <class Status, class InstantiateFn, class IsOkFn, class IsOomFn, class EvictFn>
GraphInstantiateResult instantiate_with_oom_fallback(bool& oom_warned, Status& last_status, InstantiateFn&& instantiate,
                                                     IsOkFn&& is_ok, IsOomFn&& is_oom, EvictFn&& evict) {
    GraphInstantiateResult res;
    last_status = instantiate();
    if (is_ok(last_status)) {
        oom_warned = false;
        res.outcome = GraphInstantiateOutcome::Ready;
        return res;
    }
    if (!is_oom(last_status)) {
        res.outcome = GraphInstantiateOutcome::Failed;
        return res;
    }
    if (evict()) {
        res.evicted = true;
        res.retried = true;
        last_status = instantiate();
        if (is_ok(last_status)) {
            oom_warned = false;
            res.outcome = GraphInstantiateOutcome::Ready;
            return res;
        }
        if (!is_oom(last_status)) {
            res.outcome = GraphInstantiateOutcome::Failed;
            return res;
        }
    }
    res.outcome = GraphInstantiateOutcome::FallbackEager;
    if (!oom_warned) {
        oom_warned = true;
        res.warn_eager = true;
    }
    return res;
}

}  // namespace basalt::models::deepseek41
