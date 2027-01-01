// tests/core/cow_kv_test.cpp - CPU unit tests for Copy-on-Write shared paged KV + indexer pools
// (KvReservoir refcounting, ElasticArray VMM CoW sharing/splitting, PooledKv 1:1 KV+indexer lockstep,
// double-free prevention, slot eviction order, KvPool budget accounting, and randomized stress).
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/pooled_kv.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

// Software-emulated VMM + physical page store: maps synthetic virtual ranges onto byte-addressed physical pages so
// production ElasticArray + PooledKv + KvReservoir CoW logic executes end-to-end on CPU without a GPU.
struct FakeVmm {
    static constexpr uint64_t kGran = 4096;
    unsigned long long next_handle = 1;
    uint64_t next_va = 0x10000000ull;   // synthetic non-null aligned virtual addresses (never dereferenced directly)
    int limit = 1 << 20;
    int alive = 0;
    uint64_t created = 0;
    uint64_t released = 0;
    uint64_t d2d_copies = 0;
    uint64_t d2d_bytes = 0;
    uint64_t map_calls = 0;
    uint64_t unmap_calls = 0;

    std::unordered_map<unsigned long long, std::vector<uint8_t>> phys;
    struct Range {
        uint64_t base = 0;
        uint64_t bytes = 0;
        std::vector<unsigned long long> pages;   // page_idx -> handle (0 if unmapped)
    };
    std::map<uint64_t, Range> ranges;

    Range* find_range(uint64_t va) {
        auto it = ranges.upper_bound(va);
        if (it == ranges.begin()) return nullptr;
        --it;
        if (va >= it->second.base && va < it->second.base + it->second.bytes) return &it->second;
        return nullptr;
    }

    const Range* find_range(uint64_t va) const {
        auto it = ranges.upper_bound(va);
        if (it == ranges.begin()) return nullptr;
        --it;
        if (va >= it->second.base && va < it->second.base + it->second.bytes) return &it->second;
        return nullptr;
    }

    bool read_va(const uint8_t* ptr, uint64_t off, uint8_t* out, uint64_t len) const {
        const uint64_t va0 = reinterpret_cast<uintptr_t>(ptr) + off;
        const Range* r = find_range(va0);
        if (!r || va0 + len > r->base + r->bytes) return false;
        uint64_t done = 0;
        while (done < len) {
            const uint64_t rel = (va0 - r->base) + done;
            const uint64_t p = rel / kGran;
            const uint64_t po = rel % kGran;
            const uint64_t chunk = std::min<uint64_t>(len - done, kGran - po);
            const unsigned long long h = r->pages[(size_t) p];
            if (h == 0) return false;
            const auto it = phys.find(h);
            if (it == phys.end()) return false;
            std::memcpy(out + done, it->second.data() + po, (size_t) chunk);
            done += chunk;
        }
        return true;
    }

    bool write_va(uint8_t* ptr, uint64_t off, const uint8_t* in, uint64_t len) {
        const uint64_t va0 = reinterpret_cast<uintptr_t>(ptr) + off;
        Range* r = find_range(va0);
        if (!r || va0 + len > r->base + r->bytes) return false;
        uint64_t done = 0;
        while (done < len) {
            const uint64_t rel = (va0 - r->base) + done;
            const uint64_t p = rel / kGran;
            const uint64_t po = rel % kGran;
            const uint64_t chunk = std::min<uint64_t>(len - done, kGran - po);
            const unsigned long long h = r->pages[(size_t) p];
            if (h == 0) return false;
            auto it = phys.find(h);
            if (it == phys.end()) return false;
            std::memcpy(it->second.data() + po, in + done, (size_t) chunk);
            done += chunk;
        }
        return true;
    }

    basalt::core::PageSource page_source() {
        basalt::core::PageSource s;
        s.create = [this](uint64_t bytes, bool* oom) -> unsigned long long {
            if (oom) *oom = false;
            if (bytes != kGran || alive >= limit) {
                if (oom) *oom = true;
                return 0;
            }
            const unsigned long long h = next_handle++;
            phys[h] = std::vector<uint8_t>(kGran, 0xCC);   // poison bytes to verify zeroing on allocation
            ++alive;
            ++created;
            return h;
        };
        s.release = [this](unsigned long long h) {
            check(phys.erase(h) == 1, "FakeVmm: physical page released once (no double-free)");
            --alive;
            ++released;
        };
        return s;
    }

    basalt::core::ElasticVmmOps vmm_ops() {
        basalt::core::ElasticVmmOps o;
        o.granule = kGran;
        o.reserve = [this](uint64_t bytes, uint64_t align) -> uint8_t* {
            const uint64_t a = std::max<uint64_t>(align, kGran);
            const uint64_t base = (next_va + a - 1) / a * a;
            next_va = base + bytes + kGran;
            Range r;
            r.base = base;
            r.bytes = bytes;
            r.pages.assign((size_t) (bytes / kGran), 0);
            ranges[base] = std::move(r);
            return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(base));
        };
        o.release_range = [this](uint8_t* va, uint64_t bytes) -> bool {
            const uint64_t base = reinterpret_cast<uintptr_t>(va);
            const auto it = ranges.find(base);
            if (it == ranges.end() || it->second.bytes != bytes) return false;
            for (unsigned long long h : it->second.pages) check(h == 0, "FakeVmm: range unmapped before release");
            ranges.erase(it);
            return true;
        };
        o.map_handle = [this](uint8_t* va, uint64_t bytes, unsigned long long handle) -> bool {
            if (bytes != kGran || phys.find(handle) == phys.end()) return false;
            const uint64_t addr = reinterpret_cast<uintptr_t>(va);
            Range* r = find_range(addr);
            if (!r || (addr - r->base) % kGran != 0) return false;
            const size_t p = (size_t) ((addr - r->base) / kGran);
            if (p >= r->pages.size() || r->pages[p] != 0) return false;
            r->pages[p] = handle;
            ++map_calls;
            return true;
        };
        o.unmap_only = [this](uint8_t* va, uint64_t bytes) -> bool {
            if (bytes != kGran) return false;
            const uint64_t addr = reinterpret_cast<uintptr_t>(va);
            Range* r = find_range(addr);
            if (!r || (addr - r->base) % kGran != 0) return false;
            const size_t p = (size_t) ((addr - r->base) / kGran);
            if (p >= r->pages.size() || r->pages[p] == 0) return false;
            r->pages[p] = 0;
            ++unmap_calls;
            return true;
        };
        o.copy_d2d = [this](uint8_t* dst, const uint8_t* src, uint64_t bytes, void*) -> bool {
            std::vector<uint8_t> tmp((size_t) bytes);
            if (!read_va(src, 0, tmp.data(), bytes)) return false;
            if (!write_va(dst, 0, tmp.data(), bytes)) return false;
            ++d2d_copies;
            d2d_bytes += bytes;
            return true;
        };
        o.zero = [this](uint8_t* dst, uint64_t bytes, void*) -> bool {
            std::vector<uint8_t> z((size_t) bytes, 0);
            return write_va(dst, 0, z.data(), bytes);
        };
        o.sync_device = [] { return true; };
        o.sync_stream = [](void*) { return true; };
        return o;
    }
};

void test_reservoir_refcounting() {
    FakeVmm vmm;
    basalt::core::KvReservoir res;
    std::string err;
    check(res.hold(4 * FakeVmm::kGran, FakeVmm::kGran, vmm.page_source(), err), "reservoir hold 4 pages");
    check(res.live_pages() == 0 && res.total_mappings() == 0 && res.shared_savings_pages() == 0, "initial counts zero");

    const unsigned long long h1 = res.take();
    check(h1 != 0 && res.refcount(h1) == 1 && !res.is_shared(h1) && res.live_pages() == 1, "take sets refcount 1");
    check(!res.retain(0) && !res.retain(999999), "retain rejects null/unknown handle");
    check(res.retain(h1) && res.refcount(h1) == 2 && res.is_shared(h1), "retain increments refcount to 2");
    check(res.retain(h1) && res.refcount(h1) == 3 && res.total_mappings() == 3 && res.shared_savings_pages() == 2,
          "second retain reaches refcount 3");

    // First two releases must NOT free the physical page.
    check(!res.release_ref(h1) && res.refcount(h1) == 2 && res.live_pages() == 1 && res.free_pages() == 3,
          "release 3->2 keeps physical page");
    check(!res.release_ref(h1) && res.refcount(h1) == 1 && !res.is_shared(h1), "release 2->1 keeps physical page");
    // Final release frees to floor.
    check(res.release_ref(h1) && res.refcount(h1) == 0 && res.live_pages() == 0 && res.free_pages() == 4,
          "release 1->0 returns physical page to floor");
    // Double-free & post-free retain must be safely rejected.
    check(!res.release_ref(h1) && res.free_pages() == 4 && res.live_pages() == 0, "double-free prevented");
    check(!res.retain(h1), "retain on freed handle rejected");
}

void test_multislot_prefix_share_and_cow_split() {
    FakeVmm vmm;
    const auto ops = vmm.vmm_ops();
    basalt::core::SharedKvPool shared;
    constexpr uint64_t kBudget = 64 * FakeVmm::kGran;
    shared.pool.set_budget(kBudget);
    check(shared.reservoir.open(FakeVmm::kGran, vmm.page_source()), "open reservoir");

    // Pair of caches per slot (compressed KV = 288 B/row, indexer key = 80 B/row, matching packed 1:1 layout).
    constexpr uint64_t kKvRow = 288;
    constexpr uint64_t kIkRow = 80;
    constexpr int64_t kCap = 256;
    struct Slot {
        basalt::core::PooledKv pk;
        uint8_t* kv = nullptr;
        uint8_t* ik = nullptr;
    };
    constexpr int kSlots = 8;
    std::vector<Slot> slots(kSlots);
    std::string err;
    for (int s = 0; s < kSlots; ++s) {
        slots[s].kv = static_cast<uint8_t*>(slots[s].pk.add_with_ops(kKvRow, kCap, &ops, err));
        slots[s].ik = static_cast<uint8_t*>(slots[s].pk.add_with_ops(kIkRow, kCap, &ops, err));
        check(slots[s].kv != nullptr && slots[s].ik != nullptr, "slot add_with_ops kv+ik");
    }

    // Slot 0 writes 100 rows:
    //   KV = 100 * 288 = 28800 B = 7 full pages (28672 B) + 128 B tail (page 7)
    //   IK = 100 * 80  =  8000 B = 1 full page  (4096 B)  + 3904 B tail (page 1)
    constexpr int64_t kPrefix = 100;
    bool refused = false;
    check(slots[0].pk.back(kPrefix, shared, nullptr, refused, err) && !refused, "slot 0 back 100 rows");
    const uint64_t kv_pages_0 = (kPrefix * kKvRow + FakeVmm::kGran - 1) / FakeVmm::kGran;   // 8
    const uint64_t ik_pages_0 = (kPrefix * kIkRow + FakeVmm::kGran - 1) / FakeVmm::kGran;   // 2
    check(shared.reservoir.live_pages() == kv_pages_0 + ik_pages_0, "slot 0 live pages == 10");
    check(shared.pool.taken() == (kv_pages_0 + ik_pages_0) * FakeVmm::kGran, "slot 0 pool taken == 10 pages");

    std::vector<uint8_t> kv_prefix((size_t) (kPrefix * kKvRow)), ik_prefix((size_t) (kPrefix * kIkRow));
    for (size_t i = 0; i < kv_prefix.size(); ++i) kv_prefix[i] = (uint8_t) ((i * 37 + 11) & 0xff);
    for (size_t i = 0; i < ik_prefix.size(); ++i) ik_prefix[i] = (uint8_t) ((i * 53 + 7) & 0xff);
    check(vmm.write_va(slots[0].kv, 0, kv_prefix.data(), kv_prefix.size()), "write slot 0 kv");
    check(vmm.write_va(slots[0].ik, 0, ik_prefix.data(), ik_prefix.size()), "write slot 0 ik");

    // Share prefix from slot 0 into slots 1..7 (7 followers).
    const uint64_t copies_before = vmm.d2d_copies;
    const uint64_t bytes_before = vmm.d2d_bytes;
    for (int s = 1; s < kSlots; ++s) {
        check(slots[s].pk.share_prefix(slots[0].pk, kPrefix, shared, nullptr, refused, err) && !refused,
              "share_prefix into follower slot");
        check(slots[s].pk.backed() == kPrefix, "follower backed == kPrefix");
        check(slots[s].pk.any_shared() && slots[0].pk.any_shared(), "shared flags set on both src and dst");
        // Verify full prefix pages share the exact same physical handles.
        for (uint64_t p = 0; p < 7; ++p)
            check(slots[s].pk.array_at(0)->page_handle(p) == slots[0].pk.array_at(0)->page_handle(p),
                  "kv full prefix page handle shared");
        check(slots[s].pk.array_at(1)->page_handle(0) == slots[0].pk.array_at(1)->page_handle(0),
              "ik full prefix page handle shared");
        // Boundary partial pages must be private (distinct handles).
        check(slots[s].pk.array_at(0)->page_handle(7) != slots[0].pk.array_at(0)->page_handle(7),
              "kv partial boundary page private");
        check(slots[s].pk.array_at(1)->page_handle(1) != slots[0].pk.array_at(1)->page_handle(1),
              "ik partial boundary page private");
    }
    // Only 2 partial boundary pages per follower were copied (14 D2D copies total; 0 full-page copies!).
    check(vmm.d2d_copies - copies_before == (uint64_t) (kSlots - 1) * 2, "only boundary pages D2D copied");
    check(vmm.d2d_bytes - bytes_before == (uint64_t) (kSlots - 1) * (128 + 3904), "exact boundary bytes copied");
    // Total physical pages: 8 shared full pages + 8 slots * 2 private boundary pages = 24 (vs 80 without CoW!).
    check(shared.reservoir.live_pages() == 8 + (uint64_t) kSlots * 2, "3.3x physical VRAM reduction");
    check(shared.pool.taken() == shared.reservoir.live_pages() * FakeVmm::kGran, "pool.taken == live_pages * gran");
    check(shared.reservoir.shared_savings_pages() == (uint64_t) (kSlots - 1) * 8, "exact saved pages");

    // Verify every follower reads identical bytes across the entire 100-row KV + IK prefix.
    for (int s = 1; s < kSlots; ++s) {
        std::vector<uint8_t> got_kv(kv_prefix.size()), got_ik(ik_prefix.size());
        check(vmm.read_va(slots[s].kv, 0, got_kv.data(), got_kv.size()) && got_kv == kv_prefix, "follower kv identical");
        check(vmm.read_va(slots[s].ik, 0, got_ik.data(), got_ik.size()) && got_ik == ik_prefix, "follower ik identical");
    }

    // Lazy CoW split: slot 1 rewinds and overwrites row 20 (inside shared KV page 1 and shared IK page 0).
    const uint64_t live_before_cow = shared.reservoir.live_pages();
    check(slots[1].pk.ensure_writable(20, 21, shared, nullptr, refused, err) && !refused, "ensure_writable CoW split");
    check(shared.reservoir.live_pages() == live_before_cow + 2, "CoW split allocated 1 KV + 1 IK page");
    check(shared.pool.taken() == shared.reservoir.live_pages() * FakeVmm::kGran, "pool tracks CoW split pages");
    check(slots[1].pk.array_at(0)->page_handle(1) != slots[0].pk.array_at(0)->page_handle(1), "slot 1 KV page 1 split");
    check(slots[1].pk.array_at(1)->page_handle(0) != slots[0].pk.array_at(1)->page_handle(0), "slot 1 IK page 0 split");
    std::vector<uint8_t> mod_kv(kKvRow, 0xAB), mod_ik(kIkRow, 0xCD);
    check(vmm.write_va(slots[1].kv, 20 * kKvRow, mod_kv.data(), mod_kv.size()), "overwrite slot 1 kv row 20");
    check(vmm.write_va(slots[1].ik, 20 * kIkRow, mod_ik.data(), mod_ik.size()), "overwrite slot 1 ik row 20");

    // Slot 0 and slot 2..7 must remain completely uncorrupted; slot 1 preserves neighboring rows on the split pages.
    for (int s = 0; s < kSlots; ++s) {
        if (s == 1) continue;
        std::vector<uint8_t> got_kv(kv_prefix.size()), got_ik(ik_prefix.size());
        check(vmm.read_va(slots[s].kv, 0, got_kv.data(), got_kv.size()) && got_kv == kv_prefix, "other slot kv untouched");
        check(vmm.read_va(slots[s].ik, 0, got_ik.data(), got_ik.size()) && got_ik == ik_prefix, "other slot ik untouched");
    }
    std::vector<uint8_t> s1_kv(kv_prefix.size()), s1_ik(ik_prefix.size());
    check(vmm.read_va(slots[1].kv, 0, s1_kv.data(), s1_kv.size()), "read slot 1 kv");
    check(vmm.read_va(slots[1].ik, 0, s1_ik.data(), s1_ik.size()), "read slot 1 ik");
    std::vector<uint8_t> expect_kv = kv_prefix, expect_ik = ik_prefix;
    std::fill_n(expect_kv.data() + 20 * kKvRow, kKvRow, (uint8_t) 0xAB);
    std::fill_n(expect_ik.data() + 20 * kIkRow, kIkRow, (uint8_t) 0xCD);
    check(s1_kv == expect_kv && s1_ik == expect_ik, "slot 1 split pages kept neighbors and wrote new row");

    // Evict source slot 0 FIRST while slots 1..7 are still active!
    slots[0].pk.trim(0, shared);
    check(slots[0].pk.backed() == 0, "slot 0 trimmed to 0");
    check(shared.pool.taken() == shared.reservoir.live_pages() * FakeVmm::kGran,
          "evicting src frees only its private pages, keeping shared pages alive");
    for (int s = 2; s < kSlots; ++s) {
        std::vector<uint8_t> got_kv(kv_prefix.size()), got_ik(ik_prefix.size());
        check(vmm.read_va(slots[s].kv, 0, got_kv.data(), got_kv.size()) && got_kv == kv_prefix,
              "followers survive source eviction");
        check(vmm.read_va(slots[s].ik, 0, got_ik.data(), got_ik.size()) && got_ik == ik_prefix,
              "followers ik survive source eviction");
    }

    // Evict slots 1..6, leaving slot 7 as the sole surviving owner.
    for (int s = 1; s < kSlots - 1; ++s) {
        slots[s].pk.trim(0, shared);
        check(shared.pool.taken() == shared.reservoir.live_pages() * FakeVmm::kGran, "invariant during eviction");
    }
    check(shared.reservoir.live_pages() == kv_pages_0 + ik_pages_0, "sole survivor owns exact 10 pages");
    // Sole surviving owner writing to former shared page must NOT allocate or copy!
    const uint64_t copies_sole = vmm.d2d_copies;
    const uint64_t live_sole = shared.reservoir.live_pages();
    check(slots[kSlots - 1].pk.ensure_writable(0, kPrefix, shared, nullptr, refused, err), "sole owner ensure_writable");
    check(vmm.d2d_copies == copies_sole && shared.reservoir.live_pages() == live_sole,
          "sole owner triggers zero CoW copy");
    // Evict final slot 7 -> everything freed cleanly!
    slots[kSlots - 1].pk.trim(0, shared);
    check(shared.reservoir.live_pages() == 0 && shared.pool.taken() == 0 && vmm.alive == 0,
          "final eviction returns all pages and pool budget to zero");
}

void test_pool_refusal_and_oom_rollback() {
    FakeVmm vmm;
    const auto ops = vmm.vmm_ops();
    basalt::core::SharedKvPool shared;
    constexpr uint64_t kUnmapped = 8192;
    shared.pool.set_budget(12 * FakeVmm::kGran + 2 * kUnmapped);
    check(shared.reservoir.open(FakeVmm::kGran, vmm.page_source()), "open reservoir");

    basalt::core::PooledKv a, b;
    a.set_unmapped(kUnmapped);
    b.set_unmapped(kUnmapped);
    std::string err;
    uint8_t* a_kv = static_cast<uint8_t*>(a.add_with_ops(288, 256, &ops, err));
    uint8_t* a_ik = static_cast<uint8_t*>(a.add_with_ops(80, 256, &ops, err));
    uint8_t* b_kv = static_cast<uint8_t*>(b.add_with_ops(288, 256, &ops, err));
    uint8_t* b_ik = static_cast<uint8_t*>(b.add_with_ops(80, 256, &ops, err));
    check(a_kv && a_ik && b_kv && b_ik, "add_with_ops");

    bool refused = false;
    check(a.back(100, shared, nullptr, refused, err), "slot a backs 10 pages + unmapped");
    // Only 2 pages + 1 unmapped free; sharing 100 rows needs 2 boundary pages + 1 unmapped -> fits!
    // First test OOM on 2nd array's boundary page (limit = 11 pages -> KV boundary succeeds, IK boundary OOMs!).
    vmm.limit = 11;
    check(!b.share_prefix(a, 100, shared, nullptr, refused, err) && refused, "OOM on second array rolls back");
    check(b.backed() == 0 && b.backing() == 0, "failed share leaves dst empty");
    check(shared.reservoir.live_pages() == 10 && shared.pool.taken() == 10 * FakeVmm::kGran + kUnmapped,
          "rollback leaves zero leaked pages or pool budget");
    // Verify refcounts on slot a's pages are back to 1 (no leaked retains!).
    for (uint64_t p = 0; p < a.array_at(0)->page_count(); ++p)
        check(shared.reservoir.refcount(a.array_at(0)->page_handle(p)) == 1, "a kv refcount restored to 1");
    for (uint64_t p = 0; p < a.array_at(1)->page_count(); ++p)
        check(shared.reservoir.refcount(a.array_at(1)->page_handle(p)) == 1, "a ik refcount restored to 1");

    // Now raise limit and succeed, then fail CoW split due to pool budget exhausted (0 pages free).
    vmm.limit = 100;
    check(b.share_prefix(a, 100, shared, nullptr, refused, err) && !refused, "share succeeds once pages available");
    check(shared.pool.free() == 0, "pool exactly full after share");
    check(!b.ensure_writable(0, 10, shared, nullptr, refused, err) && refused, "CoW split refused when pool full");
    check(shared.reservoir.live_pages() == 12 && shared.pool.taken() == 12 * FakeVmm::kGran + 2 * kUnmapped,
          "refused CoW split preserves exact invariants");
    a.trim(0, shared);
    b.trim(0, shared);
    check(shared.reservoir.live_pages() == 0 && shared.pool.taken() == 0 && vmm.alive == 0, "clean teardown");
}

void test_randomized_stress() {
    FakeVmm vmm;
    const auto ops = vmm.vmm_ops();
    basalt::core::SharedKvPool shared;
    constexpr uint64_t kBudget = 512 * FakeVmm::kGran;
    shared.pool.set_budget(kBudget);
    std::string err;
    check(shared.reservoir.hold(64 * FakeVmm::kGran, FakeVmm::kGran, vmm.page_source(), err), "hold 64-page floor");

    constexpr uint64_t kKvRow = 288;
    constexpr uint64_t kIkRow = 80;
    constexpr int64_t kCap = 200;
    constexpr int kSlots = 16;
    struct SimSlot {
        basalt::core::PooledKv pk;
        uint8_t* kv = nullptr;
        uint8_t* ik = nullptr;
        int64_t len = 0;
        std::vector<uint8_t> ref_kv;
        std::vector<uint8_t> ref_ik;
    };
    std::vector<SimSlot> slots(kSlots);
    for (int s = 0; s < kSlots; ++s) {
        slots[s].kv = static_cast<uint8_t*>(slots[s].pk.add_with_ops(kKvRow, kCap, &ops, err));
        slots[s].ik = static_cast<uint8_t*>(slots[s].pk.add_with_ops(kIkRow, kCap, &ops, err));
        check(slots[s].kv && slots[s].ik, "stress slot init");
    }

    std::mt19937 rng(424242);
    auto check_invariants = [&] {
        check(shared.pool.taken() == shared.reservoir.live_pages() * FakeVmm::kGran,
              "stress invariant: pool.taken == live_pages * gran");
        check(shared.reservoir.owned_pages() == shared.reservoir.free_pages() + shared.reservoir.live_pages(),
              "stress invariant: owned == free + live");
        check(vmm.alive == (int) shared.reservoir.owned_pages(), "stress invariant: vmm.alive == owned_pages");
    };

    for (int step = 0; step < 1500; ++step) {
        const int s = (int) (rng() % kSlots);
        const int op = (int) (rng() % 100);
        bool refused = false;
        if (op < 25) {
            // Append random rows to slot s.
            const int64_t add = (int64_t) (rng() % 30) + 1;
            const int64_t target = std::min<int64_t>(kCap, slots[s].len + add);
            if (target > slots[s].len) {
                const int64_t prev = slots[s].len;
                if (slots[s].pk.back(target, shared, nullptr, refused, err) &&
                    slots[s].pk.ensure_writable(prev, target, shared, nullptr, refused, err)) {
                    slots[s].ref_kv.resize((size_t) (target * kKvRow));
                    slots[s].ref_ik.resize((size_t) (target * kIkRow));
                    for (int64_t r = prev; r < target; ++r) {
                        const uint8_t tag = (uint8_t) ((step * 17 + s * 13 + r) & 0xff);
                        std::fill_n(slots[s].ref_kv.data() + r * kKvRow, kKvRow, tag);
                        std::fill_n(slots[s].ref_ik.data() + r * kIkRow, kIkRow, (uint8_t) (tag ^ 0x55));
                    }
                    check(vmm.write_va(slots[s].kv, (uint64_t) prev * kKvRow,
                                       slots[s].ref_kv.data() + prev * kKvRow, (uint64_t) (target - prev) * kKvRow),
                          "stress write kv");
                    check(vmm.write_va(slots[s].ik, (uint64_t) prev * kIkRow,
                                       slots[s].ref_ik.data() + prev * kIkRow, (uint64_t) (target - prev) * kIkRow),
                          "stress write ik");
                    slots[s].len = target;
                }
            }
        } else if (op < 55) {
            // Share prefix from another non-empty slot src into slot s.
            const int src = (int) (rng() % kSlots);
            if (src != s && slots[src].len > 0) {
                const int64_t pref = (int64_t) (rng() % (uint64_t) slots[src].len) + 1;
                const int64_t imm = (rng() % 2 == 0) ? pref : std::max<int64_t>(0, pref - 1);
                if (slots[s].pk.share_prefix(slots[src].pk, pref, shared, nullptr, refused, err, 0, imm)) {
                    slots[s].len = pref;
                    slots[s].ref_kv.assign(slots[src].ref_kv.begin(), slots[src].ref_kv.begin() + (ptrdiff_t) (pref * kKvRow));
                    slots[s].ref_ik.assign(slots[src].ref_ik.begin(), slots[src].ref_ik.begin() + (ptrdiff_t) (pref * kIkRow));
                } else {
                    slots[s].len = 0;
                    slots[s].ref_kv.clear();
                    slots[s].ref_ik.clear();
                }
            }
        } else if (op < 75) {
            // Overwrite a random sub-range inside slot s (forces lazy CoW split when shared).
            if (slots[s].len > 0) {
                const int64_t r0 = (int64_t) (rng() % (uint64_t) slots[s].len);
                const int64_t r1 = std::min<int64_t>(slots[s].len, r0 + (int64_t) (rng() % 16) + 1);
                if (slots[s].pk.ensure_writable(r0, r1, shared, nullptr, refused, err)) {
                    for (int64_t r = r0; r < r1; ++r) {
                        const uint8_t tag = (uint8_t) ((step * 31 + s * 7 + r) & 0xff);
                        std::fill_n(slots[s].ref_kv.data() + r * kKvRow, kKvRow, tag);
                        std::fill_n(slots[s].ref_ik.data() + r * kIkRow, kIkRow, (uint8_t) (tag ^ 0xA5));
                    }
                    check(vmm.write_va(slots[s].kv, (uint64_t) r0 * kKvRow,
                                       slots[s].ref_kv.data() + r0 * kKvRow, (uint64_t) (r1 - r0) * kKvRow),
                          "stress cow overwrite kv");
                    check(vmm.write_va(slots[s].ik, (uint64_t) r0 * kIkRow,
                                       slots[s].ref_ik.data() + r0 * kIkRow, (uint64_t) (r1 - r0) * kIkRow),
                          "stress cow overwrite ik");
                }
            }
        } else if (op < 90) {
            // Partial trim of slot s.
            if (slots[s].len > 0) {
                const int64_t keep = (int64_t) (rng() % (uint64_t) slots[s].len);
                slots[s].pk.trim(keep, shared);
                slots[s].len = keep;
                slots[s].ref_kv.resize((size_t) (keep * kKvRow));
                slots[s].ref_ik.resize((size_t) (keep * kIkRow));
            }
        } else {
            // Full eviction of slot s.
            slots[s].pk.trim(0, shared);
            slots[s].len = 0;
            slots[s].ref_kv.clear();
            slots[s].ref_ik.clear();
        }
        check_invariants();
        if ((step % 50) == 49) {
            // Full byte-for-byte audit across every live slot.
            for (int k = 0; k < kSlots; ++k) {
                if (slots[k].len == 0) continue;
                std::vector<uint8_t> got_kv(slots[k].ref_kv.size()), got_ik(slots[k].ref_ik.size());
                check(vmm.read_va(slots[k].kv, 0, got_kv.data(), got_kv.size()) && got_kv == slots[k].ref_kv,
                      "stress audit kv matches shadow");
                check(vmm.read_va(slots[k].ik, 0, got_ik.data(), got_ik.size()) && got_ik == slots[k].ref_ik,
                      "stress audit ik matches shadow");
            }
        }
    }
    for (int s = 0; s < kSlots; ++s) slots[s].pk.trim(0, shared);
    check(shared.reservoir.live_pages() == 0 && shared.pool.taken() == 0, "stress final cleanup");
    check(shared.reservoir.free_pages() == 64 && shared.reservoir.owned_pages() == 64, "stress floor intact");
}

}  // namespace

int main() {
    test_reservoir_refcounting();
    test_multislot_prefix_share_and_cow_split();
    test_pool_refusal_and_oom_rollback();
    test_randomized_stress();
    std::printf(g_fails == 0 ? "cow_kv_test: ok\n" : "cow_kv_test: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
