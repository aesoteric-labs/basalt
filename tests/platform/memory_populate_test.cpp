// tests/platform/memory_populate_test.cpp - CPU unit tests for chunked MADV_POPULATE_READ (64 MiB chunks, EINTR retry,
// and page-stride volatile fallback on ENOSYS/EINVAL/EPERM).
#include "memory_test_fixture.hpp"

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <utility>
#include <vector>

namespace memory_test {

int populate_read_chunk_cases() {
    using basalt::platform::kPopulateChunkBytes;
    using basalt::platform::PopulateHooks;
    using basalt::platform::PopulateStatus;
    using basalt::platform::populate_read_with;

    int fail = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("populate_read_chunk FAIL: %s\n", msg);
            fail = 1;
        }
    };

    expect(kPopulateChunkBytes == (64ull << 20), "default populate chunk constant is 64 MiB");

    // 1. Default 64 MiB chunking over a 130 MiB synthetic span (single-threaded): 64 MiB + 64 MiB + 2 MiB.
    {
        struct Rec {
            std::vector<std::pair<uintptr_t, size_t>> calls;
        } rec;
        const uintptr_t base = 0x100000000ull;   // synthetic page-aligned address (madvise_fn never dereferences)
        constexpr uint64_t kSpan = 130ull << 20;
        PopulateHooks hooks;
        hooks.ctx = &rec;
        hooks.page_size = 4096;
        hooks.madvise_fn = [](void* addr, size_t len, void* ctx) -> int {
            static_cast<Rec*>(ctx)->calls.emplace_back((uintptr_t) addr, len);
            return 0;
        };
        const PopulateStatus st = populate_read_with((const void*) base, kSpan, /*max_threads=*/1, hooks);
        expect(st == PopulateStatus::Populated, "130 MiB chunked populate -> Populated");
        expect(rec.calls.size() == 3, "130 MiB splits into 3 chunks");
        if (rec.calls.size() == 3) {
            expect(rec.calls[0].first == base && rec.calls[0].second == (64ull << 20), "chunk 0 is 64 MiB");
            expect(rec.calls[1].first == base + (64ull << 20) && rec.calls[1].second == (64ull << 20), "chunk 1 is 64 MiB");
            expect(rec.calls[2].first == base + (128ull << 20) && rec.calls[2].second == (2ull << 20), "chunk 2 is 2 MiB");
        }
    }

    // 2. EINTR retry succeeds when transient signals interrupt chunks.
    {
        struct Rec {
            int calls = 0;
            int eintr_left = 3;
            size_t total_ok = 0;
        } rec;
        const uintptr_t base = 0x200000000ull;
        constexpr uint64_t kSpan = 48ull << 10;
        PopulateHooks hooks;
        hooks.ctx = &rec;
        hooks.chunk_bytes = 16ull << 10;
        hooks.page_size = 4096;
        hooks.max_eintr_retries = 8;
        hooks.madvise_fn = [](void*, size_t len, void* ctx) -> int {
            auto* r = static_cast<Rec*>(ctx);
            ++r->calls;
            if (r->eintr_left > 0) {
                --r->eintr_left;
                return EINTR;
            }
            r->total_ok += len;
            return 0;
        };
        const PopulateStatus st = populate_read_with((const void*) base, kSpan, 1, hooks);
        expect(st == PopulateStatus::Populated, "EINTR retry recovers -> Populated");
        expect(rec.eintr_left == 0, "all 3 injected EINTRs were retried");
        expect(rec.calls == 6 && rec.total_ok == kSpan, "3 EINTRs + 3 successful 16 KiB chunks");
    }

    // 3. Exhausting EINTR retries returns Fallback without looping forever.
    {
        struct Rec {
            int calls = 0;
        } rec;
        const uintptr_t base = 0x210000000ull;
        PopulateHooks hooks;
        hooks.ctx = &rec;
        hooks.chunk_bytes = 16ull << 10;
        hooks.page_size = 4096;
        hooks.max_eintr_retries = 4;
        hooks.madvise_fn = [](void*, size_t, void* ctx) -> int {
            ++static_cast<Rec*>(ctx)->calls;
            return EINTR;
        };
        hooks.touch_fn = [](const void*, uint64_t, uint64_t, void*) {};   // suppress real advise_willneed on synthetic ptr
        const PopulateStatus st = populate_read_with((const void*) base, 32ull << 10, 1, hooks);
        expect(st == PopulateStatus::Fallback, "exhausted EINTR -> Fallback");
        expect(rec.calls == 5, "1 initial + 4 EINTR retries = 5 attempts");
    }

    // 4. Unsupported errnos (ENOSYS, EINVAL, EPERM) trigger page-stride volatile fallback covering remaining range.
    const int unsupported_errs[] = {ENOSYS, EINVAL, EPERM};
    for (int err_code : unsupported_errs) {
        struct Rec {
            int err_code = 0;
            int madvise_calls = 0;
            uint64_t touched_bytes = 0;
            uintptr_t touched_lo = 0;
        } rec{err_code, 0, 0, 0};

        // Use a real unaligned buffer so we verify clamping strictly inside [p, p + bytes) AND real volatile reads!
        std::vector<uint8_t> buf(4096 * 10 + 300, 0x3Cu);
        const uint8_t* p = buf.data() + 123;
        const uint64_t len = 4096 * 8 + 77;
        PopulateHooks hooks;
        hooks.ctx = &rec;
        hooks.chunk_bytes = 4096 * 3;
        hooks.page_size = 4096;
        hooks.madvise_fn = [](void*, size_t, void* ctx) -> int {
            auto* r = static_cast<Rec*>(ctx);
            ++r->madvise_calls;
            // Succeed on chunk 0, fail with err_code on chunk 1 to verify partial-progress fallback.
            return r->madvise_calls == 1 ? 0 : r->err_code;
        };
        hooks.touch_fn = [](const void* lo, uint64_t bytes, uint64_t, void* ctx) {
            auto* r = static_cast<Rec*>(ctx);
            r->touched_lo = (uintptr_t) lo;
            r->touched_bytes += bytes;
        };
        const PopulateStatus st = populate_read_with(p, len, 1, hooks);
        expect(st == PopulateStatus::Unsupported, "ENOSYS/EINVAL/EPERM -> Unsupported");
        expect(rec.madvise_calls == 2, "stopped calling madvise after unsupported errno");
        expect(rec.touched_lo >= (uintptr_t) p && rec.touched_lo + rec.touched_bytes == (uintptr_t) p + len,
               "fallback touch covers exact remaining [cur, p + len) clamped to buffer");

        // Now run with default volatile_touch_pages (touch_fn == nullptr) on the real unaligned buffer!
        rec.madvise_calls = 0;
        hooks.touch_fn = nullptr;
        const PopulateStatus st_real = populate_read_with(p, len, 1, hooks);
        expect(st_real == PopulateStatus::Unsupported, "real volatile_touch_pages fallback -> Unsupported");
        expect(p[0] == 0x3Cu && p[len - 1] == 0x3Cu, "real volatile_touch_pages leaves buffer intact");
    }

    // 5. Parallel multi-threaded chunking propagates ENOSYS across worker threads and touches all uncovered spans.
    {
        struct Rec {
            std::atomic<int> madvise_calls{0};
            std::mutex mu;
            uint64_t touched_total = 0;
        } rec;
        std::vector<uint8_t> buf(256ull << 10, 0xA5u);
        PopulateHooks hooks;
        hooks.ctx = &rec;
        hooks.chunk_bytes = 16ull << 10;
        hooks.page_size = 4096;
        hooks.madvise_fn = [](void*, size_t, void* ctx) -> int {
            static_cast<Rec*>(ctx)->madvise_calls.fetch_add(1, std::memory_order_relaxed);
            return ENOSYS;
        };
        hooks.touch_fn = [](const void*, uint64_t bytes, uint64_t, void* ctx) {
            auto* r = static_cast<Rec*>(ctx);
            std::lock_guard<std::mutex> lk(r->mu);
            r->touched_total += bytes;
        };
        const PopulateStatus st = populate_read_with(buf.data(), buf.size(), /*max_threads=*/4, hooks);
        expect(st == PopulateStatus::Unsupported, "parallel ENOSYS -> Unsupported");
        expect(rec.touched_total == buf.size(), "parallel fallback touched every byte of the buffer");
    }

    // 6. Pre-cached kernel-unsupported path (madvise_fn == nullptr) still runs parallel page-stride touches.
    {
        struct Rec {
            std::mutex mu;
            uint64_t touched_total = 0;
            int slices = 0;
        } rec;
        std::vector<uint8_t> buf(256ull << 10, 0x5Au);
        PopulateHooks hooks;
        hooks.ctx = &rec;
        hooks.chunk_bytes = 16ull << 10;
        hooks.page_size = 4096;
        hooks.madvise_fn = nullptr;
        hooks.touch_fn = [](const void*, uint64_t bytes, uint64_t, void* ctx) {
            auto* r = static_cast<Rec*>(ctx);
            std::lock_guard<std::mutex> lk(r->mu);
            r->touched_total += bytes;
            ++r->slices;
        };
        const PopulateStatus st = populate_read_with(buf.data(), buf.size(), /*max_threads=*/4, hooks);
        expect(st == PopulateStatus::Unsupported, "null madvise_fn -> Unsupported");
        expect(rec.touched_total == buf.size() && rec.slices >= 2,
               "null madvise_fn executes parallel multi-slice fallback");
    }

    std::printf("populate_read_chunk: %s\n", fail ? "WRONG" : "OK");
    return fail;
}

}  // namespace memory_test
