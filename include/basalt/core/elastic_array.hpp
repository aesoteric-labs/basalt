// include/basalt/core/elastic_array.hpp - a device array that reserves its whole address range up front and backs it with
// physical memory as it is used. The address never moves, so kernel arguments and captured graphs stay valid.
#pragma once

#include "basalt/core/kv_pool.hpp"
#include "basalt/core/kv_reservoir.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {

/// Optional VMM / device-memory operations injected for CPU unit tests; production callers pass null and use CUDA VMM.
struct ElasticVmmOps {
    uint64_t granule = 0;
    std::function<uint8_t*(uint64_t bytes, uint64_t align)> reserve;
    std::function<bool(uint8_t* va, uint64_t bytes)> release_range;
    std::function<bool(uint8_t* va, uint64_t bytes, unsigned long long handle)> map_handle;
    std::function<bool(uint8_t* va, uint64_t bytes)> unmap_only;
    std::function<bool(uint8_t* dst, const uint8_t* src, uint64_t bytes, void* stream)> copy_d2d;
    std::function<bool(uint8_t* dst, uint64_t bytes, void* stream)> zero;
    std::function<bool()> sync_device;
    std::function<bool(void* stream)> sync_stream;
};

class ElasticArray {
public:
    ElasticArray() = default;
    ~ElasticArray();
    ElasticArray(const ElasticArray&) = delete;
    ElasticArray& operator=(const ElasticArray&) = delete;

    /// Reserves `bytes` of address space; a grow maps whole steps of `step_granules` allocation granules. Without virtual
    /// memory management the whole array is allocated at once.
    bool open(uint64_t bytes, std::string& err, uint32_t step_granules = 4);
    /// Opens an elastic virtual range backed by caller-supplied VMM operations (for CPU tests without a GPU).
    bool open_with_ops(uint64_t bytes, const ElasticVmmOps* ops, std::string& err, uint32_t step_granules = 1);
    /// The array on `bytes` of a range another array reserved, from `base` (whole granules from a granule; needs virtual
    /// memory management): this array backs and gives back its bytes there and never releases the range, which outlives it.
    bool open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules = 4);
    /// Backs at least the first `bytes` bytes (rounded up to the allocation granularity; the new bytes are zeroed, on
    /// `stream`, which this waits for: null is the legacy stream, whose work queues behind whatever else runs on the card).
    /// False with `err` when the device has no memory for them with `keep_free` left; what was backed stays.
    /// With an active `reservoir` (a held KV floor) the new bytes are backed by its pages, one granule each: the floor's free
    /// pages first (no device memory is asked for), new ones above it (those need `keep_free` left free). An array that
    /// has backing keeps the source of its first bytes (the reservoir, or its own mappings) until a trim leaves it none.
    bool ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream = nullptr, KvReservoir* reservoir = nullptr);
    /// The device bytes ensure(bytes) would back beyond what is backed now (its rounding included); 0 when it backs nothing.
    uint64_t growth(uint64_t bytes) const;
    /// The device bytes ensure(bytes) backs from nothing (its rounding included), whatever is backed now; 0 for a plain
    /// array, which is backed whole from open.
    uint64_t span(uint64_t bytes) const;
    /// Gives back the whole allocations that lie past `bytes` (the device is synchronised first); the address range stays.
    /// Nothing is released when the device cannot be confirmed idle or the array's backing is uncertain.
    /// With an active `reservoir` the pages go back to it (the floor first, the driver above it). When `physical_freed`
    /// is non-null, writes the exact physical bytes whose refcount reached 0 and were actually released (excluding pages
    /// still retained by other slots).
    void trim(uint64_t bytes, KvReservoir* reservoir = nullptr, uint64_t* physical_freed = nullptr);
    /// Shares the first `valid_bytes` from `src` into this (currently empty) array using Copy-on-Write physical page
    /// sharing via `res`. Full granules within `min(valid_bytes, immutable_bytes)` increment `res` refcounts and map
    /// with zero D2D copy and zero `pool` charge; any partial boundary granule allocates 1 private page, charges `pool`,
    /// and D2D-copies only the valid prefix bytes. On failure rolls back cleanly so `backed()` returns to 0.
    bool share_prefix_from(const ElasticArray& src, uint64_t valid_bytes, uint64_t immutable_bytes, uint64_t keep_free,
                           KvReservoir& res, KvPool& pool, uint64_t& pool_charged, void* stream, bool& refused,
                           std::string& err);
    /// Ensures physical page `page_idx` is privately owned (refcount == 1). If shared (refcount > 1), allocates a fresh
    /// page from `res` (charging `pool`), D2D-copies `min(preserve_bytes, granule)` bytes via a staging VA, remaps this
    /// slot's VA to the new page, and drops the old reference.
    bool ensure_writable_page(uint64_t page_idx, uint64_t keep_free, KvReservoir& res, KvPool& pool, void* stream,
                              bool& refused, std::string& err,
                              uint64_t preserve_bytes = std::numeric_limits<uint64_t>::max());
    /// Ensures every mapped page overlapping `[from_bytes, to_bytes)` is privately owned (CoW split on shared pages).
    bool ensure_writable_range(uint64_t from_bytes, uint64_t to_bytes, uint64_t keep_free, KvReservoir& res,
                               KvPool& pool, void* stream, bool& refused, std::string& err);
    /// False once a new extent's map, clear or release could not be confirmed: the array is not grown or trimmed again.
    bool usable() const { return !unusable_; }
    /// The last ensure failed only because the device lacked the memory (nothing was mapped).
    bool out_of_memory() const { return out_of_memory_; }
    uint8_t* data() const { return base_; }
    uint64_t backed() const { return backed_; }
    uint64_t capacity() const { return reserved_; }
    uint64_t granule() const { return gran_; }
    uint64_t page_count() const { return reservoir_ ? extents_.size() : 0; }
    unsigned long long page_handle(uint64_t page_idx) const {
        return reservoir_ && page_idx < extents_.size() ? extents_[(size_t) page_idx].handle : 0ull;
    }
    bool page_shared(uint64_t page_idx) const {
        return reservoir_ && page_idx < extents_.size() && reservoir_->is_shared(extents_[(size_t) page_idx].handle);
    }
    /// True when at least one mapped page in `[from_bytes, to_bytes)` currently has refcount > 1.
    bool has_shared_in_range(uint64_t from_bytes, uint64_t to_bytes) const;
    /// True when any mapped page currently has refcount > 1 (O(1) fast path when never shared).
    bool any_shared() const;
    /// Bytes backed by pages currently shared with at least one other array (refcount > 1).
    uint64_t shared_bytes() const;
    /// The array is one whole allocation (no virtual memory management): backed and zeroed from open, never trimmed.
    bool plain() const { return plain_; }
    bool uses_custom_ops() const { return ops_ != nullptr; }

private:
    bool ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& reservoir);
    bool vmm_map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) const;
    bool vmm_unmap_only(uint8_t* va, uint64_t bytes) const;
    bool vmm_copy_d2d(uint8_t* dst, const uint8_t* src, uint64_t bytes, void* stream) const;
    bool vmm_clear(uint8_t* dst, uint64_t bytes, bool& idle, void* stream) const;
    bool vmm_sync_device() const;
    bool vmm_sync_stream(void* stream) const;
    void refresh_shared_hint() const;
    struct Extent {
        uint64_t off, bytes;
        unsigned long long handle;
    };
    uint8_t* base_ = nullptr;
    uint8_t* cow_va_ = nullptr;   // lazily reserved 1-granule staging VA for CoW single-page copy
    const ElasticVmmOps* ops_ = nullptr;
    uint64_t reserved_ = 0, backed_ = 0, gran_ = 0, step_ = 0;
    int device_ = -1;
    bool unusable_ = false;   // a map, clear or release could not be confirmed: the range's backing is not known
    bool out_of_memory_ = false;
    bool plain_ = false;   // one cudaMalloc, no virtual memory
    bool borrowed_ = false;   // the range is another array's (open_at): it is not released here
    mutable std::atomic<bool> has_shared_hint_{false};
    std::vector<Extent> extents_;
    KvReservoir* reservoir_ = nullptr;   // the source of extents_' pages (one granule each); null: its own mappings
};

}  // namespace basalt::core
