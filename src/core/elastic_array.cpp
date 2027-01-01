// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <optional>

namespace basalt::core {

namespace {
// The new bytes are zero before any other stream can read them.
bool clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
    idle = cudaStreamSynchronize(stream) == cudaSuccess;
    return clear == cudaSuccess && idle;
}
}  // namespace

bool ElasticArray::vmm_map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) const {
    return ops_ ? ops_->map_handle(va, bytes, handle) : vmm::map_handle(va, bytes, handle);
}

bool ElasticArray::vmm_unmap_only(uint8_t* va, uint64_t bytes) const {
    return ops_ ? ops_->unmap_only(va, bytes) : vmm::unmap_only(va, bytes);
}

bool ElasticArray::vmm_copy_d2d(uint8_t* dst, const uint8_t* src, uint64_t bytes, void* stream) const {
    if (bytes == 0) return true;
    if (ops_) return ops_->copy_d2d(dst, src, bytes, stream);
    return cudaMemcpyAsync(dst, src, (size_t) bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) == cudaSuccess;
}

bool ElasticArray::vmm_clear(uint8_t* dst, uint64_t bytes, bool& idle, void* stream) const {
    if (bytes == 0) {
        idle = true;
        return true;
    }
    if (ops_) {
        const bool ok = ops_->zero(dst, bytes, stream);
        idle = ops_->sync_stream(stream);
        return ok && idle;
    }
    return clear_extent(dst, bytes, idle, (cudaStream_t) stream);
}

bool ElasticArray::vmm_sync_device() const {
    return ops_ ? ops_->sync_device() : (cudaDeviceSynchronize() == cudaSuccess);
}

bool ElasticArray::vmm_sync_stream(void* stream) const {
    return ops_ ? ops_->sync_stream(stream) : (cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess);
}

void ElasticArray::refresh_shared_hint() const {
    if (!reservoir_) {
        has_shared_hint_.store(false, std::memory_order_relaxed);
        return;
    }
    for (const Extent& e : extents_) {
        if (reservoir_->is_shared(e.handle)) {
            has_shared_hint_.store(true, std::memory_order_relaxed);
            return;
        }
    }
    has_shared_hint_.store(false, std::memory_order_relaxed);
}

ElasticArray::~ElasticArray() {
    if (!base_) return;
    if (ops_) {
        if (!ops_->sync_device()) return;
        for (const Extent& e : extents_) {
            if (reservoir_) {
                if (ops_->unmap_only(base_ + e.off, e.bytes)) (void) reservoir_->release_ref(e.handle);
            }
        }
        if (cow_va_) ops_->release_range(cow_va_, gran_);
        if (!borrowed_) ops_->release_range(base_, reserved_);
        return;
    }
    const OnDevice on_device(device_);
    if (plain_) {
        cudaFree(base_);
        return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (const Extent& e : extents_) {
        if (reservoir_) {
            if (vmm::unmap_only(base_ + e.off, e.bytes)) (void) reservoir_->release_ref(e.handle);
        } else {
            vmm::unmap(base_ + e.off, e.bytes, e.handle);
        }
    }
    if (cow_va_) vmm::release_range(cow_va_, gran_);
    if (!borrowed_) vmm::release_range(base_, reserved_);
}

bool ElasticArray::open_with_ops(uint64_t bytes, const ElasticVmmOps* ops, std::string& err, uint32_t step_granules) {
    if (ops == nullptr || ops->granule == 0 || !ops->reserve || !ops->release_range || !ops->map_handle ||
        !ops->unmap_only || !ops->copy_d2d || !ops->zero || !ops->sync_device || !ops->sync_stream) {
        err = "invalid VMM ops";
        return false;
    }
    if (bytes == 0) bytes = 1;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t g = ops->granule;
    if (bytes > kMax - (g - 1)) {
        err = "array size overflow";
        return false;
    }
    const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
    const uint64_t step = g <= kMax / mult ? g * mult : g;
    const uint64_t res = (bytes + g - 1) / g * g;
    uint8_t* va = ops->reserve(res, g);
    if (va == nullptr) {
        err = "cannot reserve VMM address range";
        return false;
    }
    ops_ = ops;
    device_ = -1;
    gran_ = g;
    step_ = step;
    reserved_ = res;
    base_ = va;
    return true;
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res, g); va != nullptr) {   // on a granule, so a segment can be another array's
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                base_ = va;
                return true;
            }
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(p, bytes, idle)) {
        if (idle) cudaFree(p);
        (void) cudaGetLastError();
        err = "cannot initialize the array";
        return false;
    }
    device_ = dev;
    base_ = (uint8_t*) p;
    reserved_ = backed_ = bytes;
    plain_ = true;
    return true;
}

bool ElasticArray::open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules) {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    if (base_ != nullptr || g == 0 || base == nullptr || (uint64_t) (uintptr_t) base % g != 0 || bytes == 0 || bytes % g != 0) {
        err = "a borrowed range takes virtual memory management and whole granules from a granule";
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
    device_ = dev;
    gran_ = g;
    step_ = g <= std::numeric_limits<uint64_t>::max() / mult ? g * mult : g;
    reserved_ = bytes;
    base_ = base;
    borrowed_ = true;
    return true;
}

uint64_t ElasticArray::span(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes == 0 || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    return std::min(reserved_, rounded);
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (bytes <= backed_) return 0;
    const uint64_t target = span(bytes);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the array is full";
        return false;
    }
    const uint64_t n = growth(bytes);
    if (n == 0) return true;
    if (!ops_) {
        const OnDevice on_device(device_);
        const uint64_t want = backed_ + n;
        // the first extent decides where the array's pages come from until it holds none again: its extents are all the
        // reservoir's one-granule pages or all its own mappings
        if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
        if (reservoir_) return ensure_paged(n, keep_free, err, stream, *reservoir_);
        if (keep_free > 0) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || n > free_b - keep_free) {
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
        const unsigned long long h = vmm::map(base_ + backed_, n, &out_of_memory_);
        if (!h) {   // any failure but a clean out-of-memory may leave the range mapped untracked
            unusable_ = !out_of_memory_;
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
            return false;
        }
        bool idle = false;
        if (!clear_extent(base_ + backed_, n, idle, (cudaStream_t) stream)) {
            if (!idle) extents_.push_back({backed_, n, h});
            unusable_ = !idle || !vmm::unmap(base_ + backed_, n, h);
            err = "cannot initialize the array's new backing";
            return false;
        }
        extents_.push_back({backed_, n, h});
        backed_ = want;
        return true;
    }
    if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    if (!reservoir_) {
        err = "custom VMM ops require an active reservoir";
        return false;
    }
    return ensure_paged(n, keep_free, err, stream, *reservoir_);
}

bool ElasticArray::ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& res) {
    const uint64_t pages = n / gran_;
    if (keep_free > 0 && !ops_) {   // only the pages the floor cannot give are new device memory
        const uint64_t fresh = pages > res.free_pages() ? (pages - res.free_pages()) * gran_ : 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (fresh > 0) {
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
    }
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {   // the pages mapped so far go back; the extents past `first` are this call's
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm_unmap_only(base_ + e.off, e.bytes)) {   // still mapped: its record stays and its page is not given back
                unusable_ = true;
                return;
            }
            (void) res.release_ref(e.handle);
            extents_.pop_back();
        }
    };
    for (uint64_t i = 0; i < pages; ++i) {
        const unsigned long long h = res.take(&out_of_memory_);
        if (!h) {
            undo();
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm_map_handle(base_ + start + i * gran_, gran_, h)) {
            (void) res.release_ref(h);
            undo();
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + i * gran_, gran_, h});
    }
    bool idle = false;
    if (!vmm_clear(base_ + start, n, idle, stream)) {
        if (!idle) unusable_ = true;   // work may still touch the pages: they stay mapped and recorded
        else undo();
        err = "cannot initialize the array's new backing";
        return false;
    }
    backed_ = start + n;
    return true;
}

bool ElasticArray::share_prefix_from(const ElasticArray& src, uint64_t valid_bytes, uint64_t immutable_bytes,
                                     uint64_t keep_free, KvReservoir& res, KvPool& pool, uint64_t& pool_charged,
                                     void* stream, bool& refused, std::string& err) {
    refused = false;
    out_of_memory_ = false;
    pool_charged = 0;
    if (unusable_ || src.unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (valid_bytes == 0) return true;
    if (plain_ || src.plain_ || !base_ || !src.base_ || gran_ == 0 || src.gran_ != gran_ || step_ != gran_ ||
        !res.active() || res.granule() != gran_ || src.reservoir_ != &res) {
        err = "prefix sharing requires VMM reservoir-backed arrays with matching granule";
        return false;
    }
    if (backed_ != 0 || !extents_.empty()) {
        err = "destination array must be empty before prefix sharing";
        return false;
    }
    if (valid_bytes > reserved_ || valid_bytes > src.backed_) {
        err = "prefix length exceeds array capacity or source backing";
        return false;
    }
    const uint64_t total_pages = (valid_bytes + gran_ - 1) / gran_;
    if (total_pages > src.extents_.size()) {
        err = "source array lacks extents for prefix";
        return false;
    }
    const uint64_t full_pages = std::min(valid_bytes, immutable_bytes) / gran_;
    const uint64_t private_pages = total_pages - full_pages;
    const uint64_t need_bytes = private_pages * gran_;
    if (need_bytes > 0 && !pool.take(need_bytes)) {
        refused = true;
        err = "the KV pool has no room for prefix boundary pages";
        return false;
    }
    pool_charged = need_bytes;
    std::optional<OnDevice> on_dev;
    if (!ops_) on_dev.emplace(device_);
    if (private_pages > 0 && keep_free > 0 && !ops_) {
        const uint64_t fresh = private_pages > res.free_pages() ? (private_pages - res.free_pages()) * gran_ : 0;
        if (fresh > 0) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!device_memory(-1, free_b, total_b, why)) {
                pool.give(pool_charged);
                pool_charged = 0;
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                pool.give(pool_charged);
                pool_charged = 0;
                refused = true;
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
    }
    struct UndoGuard {
        ElasticArray* self = nullptr;
        KvReservoir* res = nullptr;
        KvPool* pool = nullptr;
        uint64_t* charged = nullptr;
        void* stream = nullptr;
        uint64_t allocated_private = 0;
        bool stream_idle = true;
        bool active = true;
        ~UndoGuard() {
            if (!active || !self) return;
            const uint64_t unused = *charged > allocated_private ? *charged - allocated_private : 0;
            if (!stream_idle && !self->vmm_sync_stream(stream)) {
                // In-flight DMA/clear could not be confirmed idle: keep mapped extents intact so pages are never reused
                // while still touched by the GPU, and return only the unallocated portion of the pool charge.
                self->unusable_ = true;
                self->backed_ = self->extents_.size() * self->gran_;
                if (unused > 0) pool->give(unused);
                *charged = allocated_private;
                return;
            }
            uint64_t phys_freed = 0;
            while (!self->extents_.empty()) {
                const Extent& e = self->extents_.back();
                if (!self->vmm_unmap_only(self->base_ + e.off, e.bytes)) {
                    self->unusable_ = true;
                    break;
                }
                if (res->release_ref(e.handle)) phys_freed += e.bytes;
                self->extents_.pop_back();
            }
            self->backed_ = self->extents_.size() * self->gran_;
            if (self->extents_.empty()) self->reservoir_ = nullptr;
            self->refresh_shared_hint();
            if (*charged > 0) {
                pool->give(unused + phys_freed);
                *charged = allocated_private > phys_freed ? allocated_private - phys_freed : 0;
            }
        }
    };
    reservoir_ = &res;
    UndoGuard undo{this, &res, &pool, &pool_charged, stream, 0, true, true};

    // 1. O(1) zero-copy share of all full immutable prefix pages.
    for (uint64_t p = 0; p < full_pages; ++p) {
        const unsigned long long h = src.extents_[(size_t) p].handle;
        if (!res.retain(h)) {
            err = "source prefix page handle is no longer live";
            return false;
        }
        if (!vmm_map_handle(base_ + p * gran_, gran_, h)) {
            (void) res.release_ref(h);
            unusable_ = true;
            err = "failed to map shared prefix page";
            return false;
        }
        extents_.push_back({p * gran_, gran_, h});
    }

    // 2. Private CoW copy for partial/mutable tail page(s) (typically 0 or 1 granule).
    bool copied_any = false;
    for (uint64_t p = full_pages; p < total_pages; ++p) {
        const unsigned long long h = res.take(&out_of_memory_);
        if (!h) {
            refused = out_of_memory_;
            err = out_of_memory_ ? "out of device memory for prefix boundary page"
                                 : "failed to allocate prefix boundary page";
            return false;
        }
        if (!vmm_map_handle(base_ + p * gran_, gran_, h)) {
            (void) res.release_ref(h);
            unusable_ = true;
            err = "failed to map prefix boundary page";
            return false;
        }
        extents_.push_back({p * gran_, gran_, h});
        undo.allocated_private += gran_;
        const uint64_t page_off = p * gran_;
        const uint64_t copy_len = std::min<uint64_t>(gran_, valid_bytes - page_off);
        if (!vmm_copy_d2d(base_ + page_off, src.base_ + page_off, copy_len, stream)) {
            err = "failed to copy prefix boundary page";
            return false;
        }
        undo.stream_idle = false;
        if (copy_len < gran_) {
            bool idle = false;
            if (!vmm_clear(base_ + page_off + copy_len, gran_ - copy_len, idle, stream)) {
                undo.stream_idle = idle;
                if (!idle) unusable_ = true;
                err = "failed to zero prefix boundary page tail";
                return false;
            }
            undo.stream_idle = true;
        }
        copied_any = true;
    }
    if (copied_any && !undo.stream_idle) {
        if (!vmm_sync_stream(stream)) {
            unusable_ = true;
            err = "failed to synchronize prefix boundary copy";
            return false;
        }
        undo.stream_idle = true;
    }
    backed_ = total_pages * gran_;
    if (full_pages > 0) {
        has_shared_hint_.store(true, std::memory_order_release);
        src.has_shared_hint_.store(true, std::memory_order_release);
    }
    undo.active = false;
    return true;
}

bool ElasticArray::ensure_writable_page(uint64_t page_idx, uint64_t keep_free, KvReservoir& res, KvPool& pool,
                                        void* stream, bool& refused, std::string& err, uint64_t preserve_bytes) {
    refused = false;
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (!reservoir_ || page_idx >= extents_.size()) return true;
    const unsigned long long old_h = extents_[(size_t) page_idx].handle;
    if (!res.is_shared(old_h)) return true;   // already sole owner: zero allocation, zero copy

    if (!pool.take(gran_)) {
        refused = true;
        err = "the KV pool has no room for Copy-on-Write page split";
        return false;
    }
    std::optional<OnDevice> on_dev;
    if (!ops_) on_dev.emplace(device_);
    if (keep_free > 0 && !ops_ && res.free_pages() == 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            pool.give(gran_);
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (keep_free > free_b || gran_ > free_b - keep_free) {
            pool.give(gran_);
            refused = true;
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    if (!cow_va_) {
        cow_va_ = ops_ ? ops_->reserve(gran_, gran_) : vmm::reserve(gran_, gran_);
        if (!cow_va_) {
            pool.give(gran_);
            err = "cannot reserve Copy-on-Write staging address";
            return false;
        }
    }
    const unsigned long long new_h = res.take(&out_of_memory_);
    if (!new_h) {
        pool.give(gran_);
        refused = out_of_memory_;
        err = out_of_memory_ ? "out of device memory for Copy-on-Write page split"
                             : "failed to allocate Copy-on-Write page";
        return false;
    }
    if (!vmm_map_handle(cow_va_, gran_, new_h)) {
        (void) res.release_ref(new_h);
        pool.give(gran_);
        err = "failed to map Copy-on-Write staging page";
        return false;
    }
    const uint64_t copy_len = std::min(preserve_bytes, gran_);
    bool copy_ok = vmm_copy_d2d(cow_va_, base_ + page_idx * gran_, copy_len, stream);
    bool stage_idle = !copy_ok;
    if (copy_ok && copy_len < gran_) {
        copy_ok = vmm_clear(cow_va_ + copy_len, gran_ - copy_len, stage_idle, stream);
    } else if (copy_ok) {
        stage_idle = vmm_sync_stream(stream);
        copy_ok = stage_idle;
    }
    if (!stage_idle) {
        // DMA/clear could not be confirmed idle: leave cow_va_ mapped and new_h charged in pool to avoid UAF.
        unusable_ = true;
        err = "failed to synchronize Copy-on-Write staging copy";
        return false;
    }
    const bool unmap_stage_ok = vmm_unmap_only(cow_va_, gran_);
    if (!unmap_stage_ok) {
        // new_h remains mapped at cow_va_: keep it charged in pool and mark array unusable.
        unusable_ = true;
        err = "failed to unmap Copy-on-Write staging page";
        return false;
    }
    if (!copy_ok) {
        (void) res.release_ref(new_h);
        pool.give(gran_);
        err = "failed to copy page during Copy-on-Write split";
        return false;
    }
    if (!vmm_sync_device()) {
        (void) res.release_ref(new_h);
        pool.give(gran_);
        unusable_ = true;
        err = "device sync failed before Copy-on-Write remap";
        return false;
    }
    uint8_t* const page_va = base_ + page_idx * gran_;
    if (!vmm_unmap_only(page_va, gran_)) {
        (void) res.release_ref(new_h);
        pool.give(gran_);
        unusable_ = true;
        err = "failed to unmap shared page for Copy-on-Write remap";
        return false;
    }
    if (!vmm_map_handle(page_va, gran_, new_h)) {
        (void) res.release_ref(new_h);
        pool.give(gran_);
        if (res.release_ref(old_h)) pool.give(gran_);
        extents_[(size_t) page_idx].handle = 0;
        unusable_ = true;
        err = "failed to remap Copy-on-Write page";
        return false;
    }
    extents_[(size_t) page_idx].handle = new_h;
    if (res.release_ref(old_h)) pool.give(gran_);   // defensive: if last ref dropped concurrently
    refresh_shared_hint();
    return true;
}

bool ElasticArray::ensure_writable_range(uint64_t from_bytes, uint64_t to_bytes, uint64_t keep_free, KvReservoir& res,
                                         KvPool& pool, void* stream, bool& refused, std::string& err) {
    refused = false;
    if (!has_shared_hint_.load(std::memory_order_acquire) || !reservoir_ || extents_.empty() ||
        from_bytes >= to_bytes || gran_ == 0)
        return true;
    const uint64_t p0 = from_bytes / gran_;
    const uint64_t p1 = std::min<uint64_t>((to_bytes + gran_ - 1) / gran_, extents_.size());
    for (uint64_t p = p0; p < p1; ++p) {
        if (!ensure_writable_page(p, keep_free, res, pool, stream, refused, err)) return false;
    }
    refresh_shared_hint();
    return true;
}

bool ElasticArray::has_shared_in_range(uint64_t from_bytes, uint64_t to_bytes) const {
    if (!has_shared_hint_.load(std::memory_order_acquire) || !reservoir_ || extents_.empty() ||
        from_bytes >= to_bytes || gran_ == 0)
        return false;
    const uint64_t p0 = from_bytes / gran_;
    const uint64_t p1 = std::min<uint64_t>((to_bytes + gran_ - 1) / gran_, extents_.size());
    for (uint64_t p = p0; p < p1; ++p)
        if (reservoir_->is_shared(extents_[(size_t) p].handle)) return true;
    return false;
}

bool ElasticArray::any_shared() const {
    if (!has_shared_hint_.load(std::memory_order_acquire) || !reservoir_) return false;
    for (const Extent& e : extents_)
        if (reservoir_->is_shared(e.handle)) return true;
    return false;
}

uint64_t ElasticArray::shared_bytes() const {
    if (!has_shared_hint_.load(std::memory_order_acquire) || !reservoir_) return 0;
    uint64_t n = 0;
    for (const Extent& e : extents_)
        if (reservoir_->is_shared(e.handle)) n += e.bytes;
    return n;
}

void ElasticArray::trim(uint64_t bytes, KvReservoir*, uint64_t* physical_freed) {
    if (physical_freed) *physical_freed = 0;
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return;
    std::optional<OnDevice> on_dev;
    if (!ops_) on_dev.emplace(device_);
    if (!vmm_sync_device()) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    uint64_t freed_phys = 0;
    while (!extents_.empty() && extents_.back().off >= bytes) {
        const Extent& e = extents_.back();
        if (reservoir_ ? !vmm_unmap_only(base_ + e.off, e.bytes)
                       : !vmm::unmap(base_ + e.off, e.bytes, e.handle)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        if (reservoir_) {
            if (reservoir_->release_ref(e.handle)) freed_phys += e.bytes;
        } else {
            freed_phys += e.bytes;
        }
        extents_.pop_back();
    }
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
    if (extents_.empty()) reservoir_ = nullptr;
    if (has_shared_hint_.load(std::memory_order_relaxed)) refresh_shared_hint();
    if (physical_freed) *physical_freed = freed_phys;
}

}  // namespace basalt::core
