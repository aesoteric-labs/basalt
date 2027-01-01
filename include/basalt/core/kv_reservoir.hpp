// include/basalt/core/kv_reservoir.hpp - the physical pages a KV pool's growth takes from: a floor of device memory held for
// the process's life (--kv-pool full|N), and whatever is created on demand above it.
//
// The elastic KV maps a physical allocation under a session's address range as the conversation grows and releases it when
// the conversation shrinks. With a floor held, the reservoir sits between the two:
//
//   start:   hold(bytes)   creates floor pages (one allocation granule each) that stay this process's
//   grow:    take()        a free page of the floor, else a new one created now (above the floor, as without a reservoir)
//   shrink:  give(page)    back to the floor until it is whole again, released to the driver above it
//
// A model whose sessions back cells while it loads, before the room a floor may take is known, opens the reservoir first
// (open): pages taken meanwhile are created on demand, and hold then creates only what the floor lacks beyond them.
//
// Every page is one granule, so any extent of any session can be backed by any page. A reservoir never opened or held
// (`active()` false) holds nothing and its callers map and release exactly as they would without one. Adapted from the
// fixed KV pool of the community's PR #2349 (anthonyyya).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core {

/// Where a reservoir's pages come from: the driver's physical allocations (vmm_page_source), or a fake in a test.
struct PageSource {
    /// A page of `bytes` on the current device (0: failed; `out_of_memory` is set when the device lacked the memory).
    std::function<unsigned long long(uint64_t bytes, bool* out_of_memory)> create;
    std::function<void(unsigned long long)> release;
};
/// The current device's virtual memory management as a page source (kv_reservoir.cpp).
PageSource vmm_page_source();

class KvReservoir {
public:
    KvReservoir() = default;
    ~KvReservoir() { drop(); }
    KvReservoir(const KvReservoir&) = delete;
    KvReservoir& operator=(const KvReservoir&) = delete;

    /// Makes the reservoir its callers' page source, pages of `granule` bytes from `src`, with no floor yet: take creates
    /// a page and give releases it until hold sets the floor. False when it is open already or `granule` is 0.
    bool open(uint64_t granule, PageSource src) {
        const std::lock_guard<std::mutex> lk(mu_);
        if (gran_ > 0 || granule == 0) return false;
        src_ = std::move(src);
        gran_ = granule;
        open_.store(true, std::memory_order_release);
        return true;
    }
    /// Holds a floor of `bytes` (rounded up to whole `granule` pages): creates the pages it lacks beyond those the
    /// reservoir has, in use or free (all of them unless open ran first, whose page source and granule stay). False with
    /// `err`, and no floor held, when a page cannot be created, a floor is already held or the granule is not the open one.
    bool hold(uint64_t bytes, uint64_t granule, PageSource src, std::string& err) {
        const std::lock_guard<std::mutex> lk(mu_);
        if (floor_ > 0 || granule == 0 || bytes == 0 || (gran_ > 0 && gran_ != granule)) {
            err = "the KV floor is already held or empty";
            return false;
        }
        const bool opened = gran_ > 0;
        if (!opened) {
            src_ = std::move(src);
            gran_ = granule;
        }
        const uint64_t pages = (bytes + granule - 1) / granule, lack = pages > owned_ ? pages - owned_ : 0;
        const size_t had = free_.size();
        free_.reserve(had + (size_t) lack);
        for (uint64_t i = 0; i < lack; ++i) {
            const unsigned long long h = src_.create(granule, nullptr);
            if (h == 0) {
                err = "the card gave " + std::to_string(((owned_ + i) * granule) >> 20) + " of the " + std::to_string((pages * granule) >> 20) +
                      " MiB of the KV floor";
                while (free_.size() > had) {
                    src_.release(free_.back());
                    free_.pop_back();
                }
                if (!opened) gran_ = 0;
                return false;
            }
            free_.push_back(h);
        }
        owned_ += lack;
        floor_ = pages;
        open_.store(true, std::memory_order_release);
        return true;
    }
    /// Whether the reservoir is its callers' page source (opened, or a floor held): false leaves every page to its
    /// caller's own map and release.
    bool active() const { return open_.load(std::memory_order_acquire); }
    uint64_t granule() const { return gran_; }

    /// A page: a free one of the floor, else one created now (counted above the floor), with initial refcount 1.
    /// 0 when the device has none to give; `out_of_memory` then says whether that was the cause.
    unsigned long long take(bool* out_of_memory = nullptr) {
        const std::lock_guard<std::mutex> lk(mu_);
        if (out_of_memory) *out_of_memory = false;
        unsigned long long h = 0;
        if (!free_.empty()) {
            h = free_.back();   // the latest given first: warm in the TLB
            free_.pop_back();
        } else {
            h = src_.create(gran_, out_of_memory);
            if (h == 0) return 0;
            ++owned_;
        }
        refs_[h] = 1;
        ++total_mappings_;
        return h;
    }
    /// Increments the reference count of a live checked-out page (for cross-slot CoW sharing).
    /// Returns false without modifying state if `h` is 0 or not currently live.
    bool retain(unsigned long long h) {
        if (h == 0) return false;
        const std::lock_guard<std::mutex> lk(mu_);
        const auto it = refs_.find(h);
        if (it == refs_.end() || it->second == 0) return false;
        ++it->second;
        ++total_mappings_;
        return true;
    }
    /// Decrements the reference count of `h`. Returns true iff the refcount reached 0 and the physical page was
    /// returned to the floor free list or released to the page source. Safe against double-free: unknown or already
    /// freed handles return false without modifying state.
    bool release_ref(unsigned long long h) {
        if (h == 0) return false;
        const std::lock_guard<std::mutex> lk(mu_);
        const auto it = refs_.find(h);
        if (it == refs_.end() || it->second == 0) return false;
        --total_mappings_;
        if (--it->second > 0) return false;
        refs_.erase(it);
        if (owned_ <= floor_) {
            free_.push_back(h);
            return true;
        }
        src_.release(h);
        --owned_;
        return true;
    }
    /// A page reference dropped, unmapped from the caller's range: kept while still referenced or while the floor is
    /// not whole, released otherwise.
    void give(unsigned long long h) { (void) release_ref(h); }
    /// Current reference count of `h` (0 if free or unknown).
    uint32_t refcount(unsigned long long h) const {
        if (h == 0) return 0;
        const std::lock_guard<std::mutex> lk(mu_);
        const auto it = refs_.find(h);
        return it == refs_.end() ? 0u : it->second;
    }
    /// True when `h` is live and mapped by more than one virtual range (Copy-on-Write shared).
    bool is_shared(unsigned long long h) const { return refcount(h) > 1u; }
    /// Distinct physical pages currently checked out (mapped by at least one range).
    uint64_t live_pages() const {
        const std::lock_guard<std::mutex> lk(mu_);
        return refs_.size();
    }
    /// Sum of reference counts across all live pages (>= live_pages()).
    uint64_t total_mappings() const {
        const std::lock_guard<std::mutex> lk(mu_);
        return total_mappings_;
    }
    /// Duplicate physical pages avoided by Copy-on-Write sharing (total_mappings() - live_pages()).
    uint64_t shared_savings_pages() const {
        const std::lock_guard<std::mutex> lk(mu_);
        return total_mappings_ > refs_.size() ? total_mappings_ - refs_.size() : 0;
    }
    /// The free pages of the floor: what take() hands out without creating.
    uint64_t free_pages() const {
        const std::lock_guard<std::mutex> lk(mu_);
        return free_.size();
    }
    uint64_t floor_pages() const { return floor_.load(std::memory_order_acquire); }
    /// Every page the reservoir has, in use or free.
    uint64_t owned_pages() const {
        const std::lock_guard<std::mutex> lk(mu_);
        return owned_;
    }
    uint64_t floor_bytes() const { return floor_pages() * gran_; }
    /// The device bytes of the free pages (what a grow takes without new device memory) and of every page.
    uint64_t free_bytes() const { return free_pages() * gran_; }
    uint64_t owned_bytes() const { return owned_pages() * gran_; }

private:
    void drop() {
        for (const unsigned long long p : free_) src_.release(p);
        free_.clear();
    }
    mutable std::mutex mu_;   // a prompt read on a worker thread maps beside the serving thread
    std::vector<unsigned long long> free_;
    std::unordered_map<unsigned long long, uint32_t> refs_;
    PageSource src_;
    uint64_t gran_ = 0, owned_ = 0, total_mappings_ = 0;
    std::atomic<uint64_t> floor_{0};
    std::atomic<bool> open_{false};
};

}  // namespace basalt::core
