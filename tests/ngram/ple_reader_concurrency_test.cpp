// tests/ngram/ple_reader_concurrency_test.cpp - CPU tests for RowCache (2-choice 4-way TinyLFU, scan resistance,
// advisory pinning, sketch aging) and PleReader direct mode under concurrent callers (window-shaped and prompt-shaped
// tickets, keep-alive, injected delays, advisory pin operations, and close-with-inflight).
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/row_cache.hpp"
#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;

namespace {

int g_fail = 0;
std::mutex g_fail_mu;
#define CHECK(c, ...)                                                     \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::lock_guard<std::mutex> g_lk(g_fail_mu);                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint64_t kHeader = 192;   // misaligned offset so rows straddle 4 KiB pages
constexpr uint32_t kRows = 300000;
constexpr int kHeads = 16;
constexpr int kMinTickets = 8;   // per hammer thread, whatever the host's scheduling

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    if (rb >= 4) std::memcpy(out, &row, 4);
}

bool make_table(const std::filesystem::path& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(kHeader, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), (std::streamsize) rb);
    }
    return (bool) f;
}

bool rows_match(const std::vector<uint32_t>& rows, const uint8_t* got, uint32_t rb, const char* what) {
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= kRows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), got + i * rb, rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

struct Pending {
    ng::PleReader::Ticket t;
    std::vector<uint32_t> rows;
    std::vector<uint8_t> out;
};

// A window's tokens (16 rows each), a few neighbours and duplicates, and now and then an out-of-range row.
std::vector<uint32_t> window_rows(std::mt19937_64& rng, size_t tokens) {
    std::vector<uint32_t> rows(tokens * kHeads);
    for (auto& r : rows) {
        const uint64_t x = rng();
        r = (x & 63) == 0 ? kRows + (uint32_t) (x >> 40) % 7 : (uint32_t) ((x >> 8) % kRows);
    }
    if (rows.size() > 3) rows[rows.size() - 1] = rows[0];
    return rows;
}

// Threads that each keep up to three tickets in flight and collect them in a random order, for `secs` and at least
// kMinTickets tickets each: a thread the host starts after `secs` still issues its share, so every call reads, and
// a later call's thread `w` (the same seed) asks again for the rows an earlier one cached. Returns the number of
// tickets collected; `ids` receives every ticket id seen, so a duplicate shows.
uint64_t hammer(ng::PleReader& rd, uint32_t rb, int threads, double secs, std::set<uint32_t>& ids, const char* what) {
    std::atomic<bool> stop{secs <= 0};   // 0 s: the timer has ended before any thread runs
    std::atomic<uint64_t> issued{0}, collected{0};
    std::mutex ids_mu;
    std::vector<std::thread> ts;
    for (int w = 0; w < threads; ++w) {
        ts.emplace_back([&, w] {
            std::mt19937_64 rng(1000 + (uint64_t) w);
            std::vector<Pending> live;
            std::vector<uint32_t> mine;
            auto collect_one = [&](size_t k) {
                Pending p = std::move(live[k]);
                live.erase(live.begin() + (ptrdiff_t) k);
                std::string err;
                if (!rd.collect(p.t, err)) { CHECK(false, "%s: collect: %s", what, err.c_str()); return; }
                std::string again;
                CHECK(!rd.collect(p.t, again), "%s: ticket %u collected twice", what, p.t.id);
                rows_match(p.rows, p.out.data(), rb, what);
                mine.push_back(p.t.id);
                ++collected;
            };
            for (int k = 0; k < kMinTickets || !stop.load(std::memory_order_relaxed); ++k) {
                Pending p;
                // mostly decode windows (1..8 tokens), sometimes a prompt chunk much larger than the in-flight window
                const size_t tokens = (rng() % 16) == 0 ? 64 + rng() % 128 : 1 + rng() % 8;
                p.rows = window_rows(rng, tokens);
                p.out.assign(p.rows.size() * rb, 0xCC);
                p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
                ++issued;
                live.push_back(std::move(p));
                if (live.size() >= 1 + rng() % 3) collect_one(rng() % live.size());
            }
            while (!live.empty()) collect_one(live.size() - 1);
            std::lock_guard<std::mutex> lk(ids_mu);
            for (uint32_t id : mine) {
                CHECK(ids.insert(id).second, "%s: ticket id %u handed out twice", what, id);
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    stop.store(true);
    for (auto& t : ts) t.join();
    CHECK(issued.load() == collected.load(), "%s: %llu tickets issued, %llu collected", what,
          (unsigned long long) issued.load(), (unsigned long long) collected.load());
    return collected.load();
}

// Direct unit tests for the 2-choice 4-way TinyLFU RowCache: alignment, disabled mode, capacity bounds,
// scan resistance vs plain LRU, advisory pinning & generation release, and Count-Min Sketch saturation/halving.
void test_row_cache_unit() {
    // 1. Cache-line alignment & disabled modes (0 and < 4).
    static_assert(sizeof(ng::RowCache::Set) == 64);
    static_assert(alignof(ng::RowCache::Set) == 64);
    {
        ng::RowCache disabled;
        disabled.init(0, 90);
        CHECK(disabled.capacity() == 0 && disabled.size() == 0 && disabled.set_count() == 0, "0-cap cache not empty");
        std::vector<uint8_t> buf(90, 0x5A);
        disabled.prefetch_lookup(0);
        disabled.prefetch_sets(0);
        CHECK(disabled.insert(0, buf.data()) == nullptr, "0-cap insert succeeded");
        CHECK(disabled.insert_advisory(0, buf.data()) == nullptr, "0-cap insert_advisory succeeded");
        CHECK(disabled.find(0) == nullptr, "0-cap find hit");
        CHECK(!disabled.pin_if_present(0) && !disabled.unpin(0) && !disabled.is_pinned(0), "0-cap pin state");

        disabled.init(7, 90);
        CHECK(disabled.capacity() == 0 && disabled.size() == 0 && disabled.eager_bytes() == 0,
              "<8-row cache should disable");
        CHECK(ng::PleReader::cache_capacity_for(7) == 0 && ng::PleReader::estimate_cache_eager_bytes(7) == 0,
              "static <8-row capacity/eager_bytes should be 0");
    }

    // 2. Correctness, data fidelity across row widths, kEmpty rejection, eager-byte parity, and pow2/non-pow2 sets.
    for (uint32_t rb : {90u, 160u, 176u}) {
        for (uint64_t cap_req : {8ull, 24ull, 64ull}) {
            ng::RowCache cache;
            cache.init(cap_req, rb);
            CHECK(cache.capacity() == cap_req, "rb=%u cap=%llu mismatch", rb, (unsigned long long) cap_req);
            CHECK(cache.eager_bytes() == ng::RowCache::eager_bytes_for(cap_req),
                  "eager_bytes=%llu != estimate=%llu", (unsigned long long) cache.eager_bytes(),
                  (unsigned long long) ng::RowCache::eager_bytes_for(cap_req));
            CHECK(cache.eager_bytes() == ng::PleReader::estimate_cache_eager_bytes(cap_req),
                  "PleReader::estimate_cache_eager_bytes mismatch");
            CHECK(reinterpret_cast<uintptr_t>(cache.set_ptr(0)) % 64 == 0, "Set array not 64-byte aligned");
            std::vector<uint8_t> buf(rb);
            expected_row(42, rb, buf.data());
            CHECK(cache.insert(ng::RowCache::kEmpty, buf.data()) == nullptr, "kEmpty must be rejected");
            CHECK(cache.find(ng::RowCache::kEmpty) == nullptr, "kEmpty must miss");
            for (uint32_t r = 0; r < (uint32_t) cap_req; ++r) {
                expected_row(r, rb, buf.data());
                cache.prefetch_lookup(r);
                CHECK(cache.insert(r, buf.data()) != nullptr, "insert failed for row %u", r);
            }
            CHECK(cache.size() <= cap_req, "size=%llu exceeded cap=%llu", (unsigned long long) cache.size(),
                  (unsigned long long) cap_req);
            if (cap_req == 8) {
                CHECK(cache.size() == 8, "fully-associative 2-set cache did not hold all 8 rows (size=%llu)",
                      (unsigned long long) cache.size());
            } else {
                CHECK(cache.size() >= (cap_req * 4) / 5, "2-choice occupancy unexpectedly low: %llu/%llu",
                      (unsigned long long) cache.size(), (unsigned long long) cap_req);
            }
            uint32_t found_count = 0;
            uint32_t resident_row = ng::RowCache::kEmpty;
            for (uint32_t r = 0; r < (uint32_t) cap_req; ++r) {
                expected_row(r, rb, buf.data());
                if (const uint8_t* got = cache.find(r)) {
                    CHECK(std::memcmp(got, buf.data(), rb) == 0, "data fidelity mismatch for row %u", r);
                    ++found_count;
                    if (resident_row == ng::RowCache::kEmpty) resident_row = r;
                }
            }
            CHECK(found_count == cache.size(), "found %u resident rows != size %llu", found_count,
                  (unsigned long long) cache.size());
            // Refresh payload in-place for an already resident row: must not grow size.
            const uint64_t size_before = cache.size();
            std::vector<uint8_t> updated(rb, 0xE7);
            CHECK(cache.insert(resident_row, updated.data()) != nullptr, "in-place update failed");
            const uint8_t* got_upd = cache.find(resident_row);
            CHECK(got_upd != nullptr && std::memcmp(got_upd, updated.data(), rb) == 0,
                  "in-place update bytes mismatch");
            CHECK(cache.size() == size_before, "in-place update changed size (%llu -> %llu)",
                  (unsigned long long) size_before, (unsigned long long) cache.size());
        }
    }

    // 3. Scan resistance: warm hot working set (768 rows in 1024-row cache), stream a 6x cold scan (6144 rows),
    // verify hot working set retains >= 90% hit rate (plain LRU loses ~100% under a 6x scan).
    {
        constexpr uint64_t kCap = 1024;
        constexpr uint32_t kHot = 768;
        constexpr uint32_t kCold = 6144;   // 6x cache capacity
        constexpr uint32_t kRb = 96;
        ng::RowCache cache;
        cache.init(kCap, kRb);
        std::vector<uint8_t> buf(kRb);

        // Warm the hot working set (4 passes -> freq >= 4).
        for (int pass = 0; pass < 4; ++pass) {
            for (uint32_t r = 0; r < kHot; ++r) {
                expected_row(r, kRb, buf.data());
                if (!cache.find(r)) cache.insert(r, buf.data());
            }
        }
        uint32_t pre_scan_hits = 0;
        for (uint32_t r = 0; r < kHot; ++r) {
            if (cache.find(r) != nullptr) ++pre_scan_hits;
        }
        CHECK(pre_scan_hits >= (kHot * 95) / 100, "pre-scan hot hit rate too low: %u/%u", pre_scan_hits, kHot);
        // Stream 6x cold scan.
        for (uint32_t c = 0; c < kCold; ++c) {
            const uint32_t row = 100000u + c;
            expected_row(row, kRb, buf.data());
            if (!cache.find(row)) cache.insert(row, buf.data());
        }
        CHECK(cache.size() <= cache.capacity(), "scan exceeded capacity");
        uint32_t retained = 0;
        for (uint32_t r = 0; r < kHot; ++r) {
            const uint8_t* p = cache.find(r);
            if (p != nullptr) {
                expected_row(r, kRb, buf.data());
                CHECK(std::memcmp(p, buf.data(), kRb) == 0, "retained hot row %u corrupted", r);
                ++retained;
            }
        }
        const double hit_rate = (double) retained / (double) kHot;
        CHECK(hit_rate >= 0.90, "TinyLFU scan resistance too low: %u/%u (%.1f%%)", retained, kHot, hit_rate * 100.0);
    }

    // 4. Advisory pinning: pin_if_present, insert_advisory, unpin, full-set pin immunity, and O(1) generation release.
    {
        constexpr uint64_t kCap = 8;   // 2 sets x 4 ways -> every key's candidate pair covers all 8 ways
        constexpr uint32_t kRb = 90;
        ng::RowCache cache;
        cache.init(kCap, kRb);
        std::vector<uint8_t> buf(kRb);

        for (uint32_t r = 0; r < 8; ++r) {
            expected_row(r, kRb, buf.data());
            cache.insert(r, buf.data());
        }
        // Pin rows 0..3 via pin_if_present.
        for (uint32_t r = 0; r < 4; ++r) {
            CHECK(cache.pin_if_present(r), "pin_if_present(%u) failed", r);
            CHECK(cache.is_pinned(r), "row %u should report pinned", r);
        }
        CHECK(!cache.pin_if_present(999), "pin_if_present on absent row must fail");

        // Flood with high-frequency unpinned contenders: rows 0..3 must NEVER be evicted.
        for (uint32_t r = 100; r < 140; ++r) {
            expected_row(r, kRb, buf.data());
            for (int k = 0; k < 5; ++k) cache.insert(r, buf.data());
        }
        for (uint32_t r = 0; r < 4; ++r) {
            const uint8_t* p = cache.find(r);
            expected_row(r, kRb, buf.data());
            CHECK(p != nullptr && std::memcmp(p, buf.data(), kRb) == 0, "pinned row %u was evicted", r);
            CHECK(cache.is_pinned(r), "find() must preserve active pin on row %u", r);
        }

        // insert_advisory admits a brand-new freq=1 row even when all unpinned ways are hot.
        expected_row(500, kRb, buf.data());
        CHECK(cache.insert_advisory(500, buf.data()) != nullptr, "insert_advisory failed to admit");
        CHECK(cache.is_pinned(500) && cache.find(500) != nullptr, "advisory row 500 missing or unpinned");

        // Pin all 8 currently resident slots (rows 0..3 + 500 + 3 more advisory rows).
        for (uint32_t r = 501; r < 504; ++r) {
            expected_row(r, kRb, buf.data());
            CHECK(cache.insert_advisory(r, buf.data()) != nullptr, "insert_advisory(%u) failed", r);
        }
        // Normal insert must NOT evict when all 8 candidate ways are actively pinned.
        expected_row(600, kRb, buf.data());
        for (int k = 0; k < 20; ++k) {
            CHECK(cache.insert(600, buf.data()) == nullptr, "normal insert evicted an actively pinned row");
        }
        for (uint32_t r : {0u, 1u, 2u, 3u, 500u, 501u, 502u, 503u}) {
            CHECK(cache.find(r) != nullptr && cache.is_pinned(r), "all-pinned row %u lost", r);
        }

        // Unpin one row: normal high-frequency insert may now evict ONLY that unpinned row.
        CHECK(cache.unpin(503) && !cache.is_pinned(503), "unpin(503) failed");
        CHECK(cache.insert(600, buf.data()) != nullptr, "insert should evict newly unpinned row 503");
        CHECK(cache.find(503) == nullptr && cache.find(600) != nullptr, "row 600 did not replace unpinned 503");
        for (uint32_t r : {0u, 1u, 2u, 3u, 500u, 501u, 502u}) {
            CHECK(cache.find(r) != nullptr, "still-pinned row %u was evicted", r);
        }

        // O(1) generation advance releases all remaining pins at once.
        cache.advance_pin_generation();
        for (uint32_t r : {0u, 1u, 2u, 3u, 500u, 501u, 502u}) {
            CHECK(!cache.is_pinned(r), "row %u still pinned after advance_pin_generation", r);
        }
    }

    // 5. Count-Min Sketch saturation at 255, periodic halving at 10 * capacity, and phase-change adaptation.
    {
        constexpr uint64_t kCap = 64;
        constexpr uint32_t kRb = 90;
        ng::RowCache cache;
        cache.init(kCap, kRb);
        std::vector<uint8_t> buf(kRb);
        expected_row(7, kRb, buf.data());
        cache.insert(7, buf.data());
        // Touch row 7 300 times (below 10 * 64 = 640 halving threshold): must saturate at 255.
        for (int i = 0; i < 300; ++i) CHECK(cache.find(7) != nullptr, "row 7 missing");
        CHECK(cache.sketch_halvings() == 0, "unexpected early halving");
        CHECK(cache.estimate_frequency(7) == 255, "counter did not saturate at 255 (got %u)",
              (unsigned) cache.estimate_frequency(7));

        // Push observations past 10 * capacity = 640 to trigger halving.
        for (uint32_t r = 1000; r < 1400; ++r) {
            expected_row(r, kRb, buf.data());
            cache.insert(r, buf.data());
        }
        CHECK(cache.sketch_halvings() >= 1, "expected at least one sketch halving");
        const uint8_t aged = cache.estimate_frequency(7);
        CHECK(aged <= 128 && aged >= 100, "halved counter out of expected range: %u", (unsigned) aged);

        // Phase change: warm set A (48 rows, 8x), then switch permanently to set B (48 rows, 16x across aging).
        ng::RowCache phase;
        phase.init(64, kRb);
        for (int pass = 0; pass < 8; ++pass) {
            for (uint32_t r = 0; r < 48; ++r) {
                expected_row(r, kRb, buf.data());
                if (!phase.find(r)) phase.insert(r, buf.data());
            }
        }
        for (int pass = 0; pass < 20; ++pass) {
            for (uint32_t r = 1000; r < 1048; ++r) {
                expected_row(r, kRb, buf.data());
                if (!phase.find(r)) phase.insert(r, buf.data());
            }
        }
        CHECK(phase.sketch_halvings() >= 1, "phase-change workload did not trigger halving");
        uint32_t b_hits = 0;
        for (uint32_t r = 1000; r < 1048; ++r) {
            if (phase.find(r) != nullptr) ++b_hits;
        }
        CHECK(b_hits >= 44, "new working set failed to displace stale set after aging: %u/48", b_hits);
    }
}

bool test_submit_batch_parity_and_rollback(const std::filesystem::path& path, uint32_t rb) {
    // 1. Verify PleReader::uses_io_uring() matches DirectFile::uses_io_uring() and respects BASALT_NO_IO_URING=1.
    bool probe_uring = false;
    {
        basalt::platform::DirectFile probe;
        std::string err;
        CHECK(probe.open(path.string(), err, 0, /*mapped_elsewhere=*/true, /*direct=*/true), "probe open: %s",
              err.c_str());
        probe_uring = probe.uses_io_uring();
        probe.close();
    }
    const char* no_uring_env = std::getenv("BASALT_NO_IO_URING");
    const bool expect_no_uring = no_uring_env != nullptr && std::strcmp(no_uring_env, "1") == 0;
    if (expect_no_uring) CHECK(!probe_uring, "BASALT_NO_IO_URING=1 did not disable io_uring on DirectFile");

    // 2. Batched multi-page parity: adjacent 64 KiB+ coalescable runs, EOF partial-page tail, >kBatch (1024) page
    //    flush with multi-page groups, scattered pages, split rows, duplicates, and out-of-range rows via both
    //    issue() and issue_advisory(), with exact stats accounting across inflight={1, 16, 64}.
    const uint64_t file_bytes = kHeader + (uint64_t) kRows * rb;
    auto expected_page_bytes = [&](const std::vector<uint32_t>& rows) -> std::pair<uint64_t, uint64_t> {
        std::set<uint64_t> pgs;
        for (uint32_t r : rows) {
            if (r >= kRows) continue;
            const uint64_t at = kHeader + (uint64_t) r * rb;
            const uint64_t p0 = (at / ng::PAGE) * ng::PAGE;
            pgs.insert(p0);
            if (at + rb > p0 + ng::PAGE) pgs.insert(p0 + ng::PAGE);
        }
        uint64_t total_bytes = 0;
        for (uint64_t pg : pgs) total_bytes += std::min<uint64_t>(ng::PAGE, file_bytes - pg);
        return {(uint64_t) pgs.size(), total_bytes};
    };

    for (uint32_t inflight : {1u, 16u, 64u}) {
        for (uint64_t cache : {0ull, 4096ull}) {
            if (inflight == 1u && cache != 0ull) continue;
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path.string(), kHeader, kRows, inflight, cache, err, rb), "batch open: %s", err.c_str());
            CHECK(rd.uses_io_uring() == probe_uring, "PleReader::uses_io_uring (%d) != DirectFile (%d)",
                  (int) rd.uses_io_uring(), (int) probe_uring);

            // Contiguous >64 KiB run (spans ~24-36 adjacent 4 KiB pages -> exercises 64 KiB coalescing & multi-batch).
            const uint32_t run_rows = (uint32_t) ((96u * 1024u) / rb + 8u);
            std::vector<uint32_t> contig(run_rows);
            for (uint32_t i = 0; i < run_rows; ++i) contig[i] = 1000u + i;
            std::vector<uint8_t> contig_out(contig.size() * rb, 0xCC);
            rd.reset_stats();
            {
                const auto tk = rd.issue(contig.data(), contig.size(), contig_out.data());
                CHECK(rd.collect(tk, err), "contig collect: %s", err.c_str());
                rows_match(contig, contig_out.data(), rb, "contig 64KiB+ run");
                if (cache == 0) {
                    const auto [want_pages, want_bytes] = expected_page_bytes(contig);
                    const auto st = rd.snapshot();
                    CHECK(st.requests == contig.size(), "contig requests=%llu want=%zu",
                          (unsigned long long) st.requests, contig.size());
                    CHECK(st.reads == want_pages, "contig reads=%llu want=%llu", (unsigned long long) st.reads,
                          (unsigned long long) want_pages);
                    CHECK(st.bytes == want_bytes, "contig bytes=%llu want=%llu",
                          (unsigned long long) st.bytes, (unsigned long long) want_bytes);
                    CHECK(st.read_us.size() == want_pages, "contig latency ring=%zu want=%llu", st.read_us.size(),
                          (unsigned long long) want_pages);
                }
            }

            // Contiguous run ending at the final partial EOF page (coalesced short-EOF fragment splitting).
            {
                const uint32_t tail_rows = (uint32_t) ((32u * 1024u) / rb + 4u);
                std::vector<uint32_t> eof_run(tail_rows);
                for (uint32_t i = 0; i < tail_rows; ++i) eof_run[i] = kRows - tail_rows + i;
                std::vector<uint8_t> eof_out(eof_run.size() * rb, 0xCC);
                rd.reset_stats();
                const auto tk = rd.issue(eof_run.data(), eof_run.size(), eof_out.data());
                CHECK(rd.collect(tk, err), "eof tail collect: %s", err.c_str());
                rows_match(eof_run, eof_out.data(), rb, "coalesced EOF tail");
                if (cache == 0) {
                    const auto [want_pages, want_bytes] = expected_page_bytes(eof_run);
                    const auto st = rd.snapshot();
                    CHECK(st.reads == want_pages && st.bytes == want_bytes,
                          "eof tail stats: reads=%llu/%llu bytes=%llu/%llu", (unsigned long long) st.reads,
                          (unsigned long long) want_pages, (unsigned long long) st.bytes,
                          (unsigned long long) want_bytes);
                }
            }

            // Multi-batch (> kBatch = 1024 unique pages) with multi-page 64 KiB groups to cover kBatch overshoot flush.
            if (inflight == 64u && cache == 0) {
                std::vector<uint32_t> big;
                const uint32_t step = (uint32_t) std::max<uint32_t>(1u, ng::PAGE / rb);
                for (uint32_t g = 0; g < 80; ++g) {
                    const uint32_t base = g * 3000u;
                    for (uint32_t p = 0; p < 16; ++p) big.push_back(base + p * step);
                }
                std::vector<uint8_t> big_out(big.size() * rb, 0xCC);
                rd.reset_stats();
                const auto tk = rd.issue(big.data(), big.size(), big_out.data());
                CHECK(rd.collect(tk, err), "multi-kBatch collect: %s", err.c_str());
                rows_match(big, big_out.data(), rb, "multi-kBatch grouped");
                const auto [want_pages, want_bytes] = expected_page_bytes(big);
                const auto st = rd.snapshot();
                CHECK(want_pages > 1024u && st.reads == want_pages && st.bytes == want_bytes,
                      "multi-kBatch stats: reads=%llu/%llu bytes=%llu/%llu", (unsigned long long) st.reads,
                      (unsigned long long) want_pages, (unsigned long long) st.bytes, (unsigned long long) want_bytes);
            }

            // Mixed batch: scattered + exact 64 KiB run + split cross-page rows + duplicates + out-of-range rows.
            std::vector<uint32_t> mixed;
            const uint32_t run64_rows = (uint32_t) ((64u * 1024u) / rb + 4u);
            for (uint32_t i = 0; i < run64_rows; ++i) mixed.push_back(20000u + i);
            uint32_t strad_r = 0;
            for (uint32_t r = 100; r + 1 < kRows; ++r) {
                const uint64_t at = kHeader + (uint64_t) r * rb;
                if (at / ng::PAGE != (at + rb - 1) / ng::PAGE) {
                    strad_r = r;
                    mixed.push_back(r);
                    mixed.push_back(r + 1);
                    if (mixed.size() > run64_rows + 32) break;
                }
            }
            for (uint32_t i = 0; i < 48; ++i) mixed.push_back((i * 4099u + 17u) % kRows);
            mixed.push_back(mixed[0]);
            mixed.push_back(mixed[1]);
            mixed.push_back(kRows);
            mixed.push_back(kRows + 13u);
            mixed.push_back(0xFFFFFFFFu);

            for (bool adv : {false, true}) {
                std::vector<uint8_t> out(mixed.size() * rb, 0xCC);
                const auto tk = adv ? rd.issue_advisory(mixed.data(), mixed.size(), out.data())
                                    : rd.issue(mixed.data(), mixed.size(), out.data());
                CHECK(rd.collect(tk, err), "mixed (adv=%d) collect: %s", (int) adv, err.c_str());
                rows_match(mixed, out.data(), rb, adv ? "mixed advisory" : "mixed issue");
            }

            // Straddle + next-page deduplication stats check (uncached).
            if (cache == 0 && strad_r > 0) {
                rd.reset_stats();
                const std::vector<uint32_t> pair = {strad_r, strad_r + 1};
                std::vector<uint8_t> out(pair.size() * rb, 0xCC);
                const auto tk = rd.issue(pair.data(), pair.size(), out.data());
                CHECK(rd.collect(tk, err), "straddle dedup collect: %s", err.c_str());
                rows_match(pair, out.data(), rb, "straddle dedup");
                const auto st = rd.snapshot();
                CHECK(st.reads == 2 && st.dedup_rows == 1, "straddle dedup: reads=%llu dedup=%llu (want 2, 1)",
                      (unsigned long long) st.reads, (unsigned long long) st.dedup_rows);
            }

            rd.close();
            CHECK(!rd.uses_io_uring(), "closed reader reported uses_io_uring");
        }
    }

    // 3. Failure rollback when submit_batch rejects atomically: multi-ticket + overflow queue + no leaked slots.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "rollback open: %s", err.c_str());
        rd.set_keepalive(50.0, 5.0);
        CHECK(rd.keepalive_active(), "keep-alive should report active before failure");
        rd.set_injected_submit_fail(true);

        std::vector<uint32_t> bulk(400);
        for (uint32_t i = 0; i < bulk.size(); ++i) bulk[i] = (i * 197u) % kRows;
        std::vector<uint32_t> small = {0, 50, 100, 150, 200, 250, 300, 350};
        std::vector<uint8_t> out1(bulk.size() * rb, 0xCC), out2(small.size() * rb, 0xCC),
            out3(small.size() * rb, 0xCC);

        const auto t1 = rd.issue(bulk.data(), bulk.size(), out1.data());
        const auto t2 = rd.issue(small.data(), small.size(), out2.data());
        const auto t3 = rd.issue_advisory(small.data(), small.size(), out3.data());

        std::string e1, e2, e3;
        CHECK(!rd.collect(t1, e1) && !e1.empty(), "rollback bulk ticket unexpectedly succeeded");
        CHECK(!rd.collect(t2, e2) && !e2.empty(), "rollback small ticket unexpectedly succeeded");
        CHECK(!rd.collect(t3, e3) && !e3.empty(), "rollback advisory ticket unexpectedly succeeded");
        CHECK(!rd.keepalive_active(), "keep-alive should report inactive after sticky row error");
        const auto st = rd.snapshot();
        CHECK(st.reads == 0 && st.bytes == 0, "failed submit_batch counted reads=%llu bytes=%llu",
              (unsigned long long) st.reads, (unsigned long long) st.bytes);

        // Subsequent ticket on an already-failed reader must also fail cleanly without hanging.
        std::vector<uint8_t> out4(small.size() * rb, 0xCC);
        std::string e4;
        const auto t4 = rd.issue(small.data(), small.size(), out4.data());
        CHECK(!rd.collect(t4, e4) && !e4.empty(), "post-failure ticket unexpectedly succeeded");

        // close() drains free_slots back to max_inflight; any leaked slot would wedge here.
        const auto t0 = std::chrono::steady_clock::now();
        rd.close();
        const double close_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(close_ms < 5000.0, "rollback close took %.0f ms (possible leaked slot)", close_ms);

        // Reopen and verify normal batched operation resumes cleanly.
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "post-rollback reopen: %s", err.c_str());
        CHECK(rd.uses_io_uring() == probe_uring, "post-rollback uses_io_uring mismatch");
        std::vector<uint8_t> ok_out(small.size() * rb, 0xCC);
        const auto tok = rd.issue(small.data(), small.size(), ok_out.data());
        CHECK(rd.collect(tok, err), "post-rollback collect: %s", err.c_str());
        rows_match(small, ok_out.data(), rb, "post-rollback read");
        rd.close();
    }

    // 4. Rollback while an earlier batch is actively in flight (delay holds Ticket A while Ticket B fails submit_batch).
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "inflight rollback open: %s", err.c_str());
        rd.set_injected_delay_us(50000.0);
        std::vector<uint32_t> a = {10, 500, 1000, 1500, 2000, 2500, 3000, 3500};
        std::vector<uint32_t> b(64);
        for (uint32_t i = 0; i < b.size(); ++i) b[i] = 5000u + i * 73u;
        std::vector<uint8_t> oa(a.size() * rb, 0xCC), ob(b.size() * rb, 0xCC);
        const auto ta = rd.issue(a.data(), a.size(), oa.data());
        const auto wait0 = std::chrono::steady_clock::now();
        while (rd.snapshot().reads == 0 &&
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait0).count() < 1000.0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(rd.snapshot().reads > 0, "inflight rollback: Ticket A never submitted");
        rd.set_injected_submit_fail(true);
        const auto tb = rd.issue(b.data(), b.size(), ob.data());
        std::string ea, eb;
        CHECK(!rd.collect(tb, eb) && !eb.empty(), "inflight rollback: Ticket B unexpectedly succeeded");
        CHECK(!rd.collect(ta, ea) && !ea.empty(), "inflight rollback: Ticket A did not propagate sticky error");
        const auto t0 = std::chrono::steady_clock::now();
        rd.close();
        const double close_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(close_ms < 5000.0, "inflight rollback close took %.0f ms", close_ms);
    }

    // 5. Keep-alive submit_batch failure disables keep-alive without failing the reader or leaking its slot.
    //    Uses max_inflight=1 and warms up the worker first so a leaked slot would immediately wedge the follow-up read.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 1, 0, err, rb), "keepalive rollback open: %s", err.c_str());
        const uint32_t warm_row = 0;
        std::vector<uint8_t> warm_out(rb, 0xCC);
        const auto tw = rd.issue(&warm_row, 1, warm_out.data());
        CHECK(rd.collect(tw, err), "keepalive warmup collect: %s", err.c_str());
        rd.reset_stats();

        rd.set_injected_submit_fail(true);
        rd.set_keepalive(1.0, 5.0);
        const auto ka_wait0 = std::chrono::steady_clock::now();
        while (rd.keepalive_active() &&
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ka_wait0).count() < 5000.0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(!rd.keepalive_active(), "keep-alive did not disable itself after submit_batch failure");
        rd.set_injected_submit_fail(false);
        std::vector<uint32_t> rows = {1, 200, 400, 600, 800, 1000, 1200, 1400};
        std::vector<uint8_t> out(rows.size() * rb, 0xCC);
        const auto tk = rd.issue(rows.data(), rows.size(), out.data());
        CHECK(rd.collect(tk, err), "post-keepalive-fail collect failed: %s", err.c_str());
        rows_match(rows, out.data(), rb, "post-keepalive-fail");
        const auto st = rd.snapshot();
        CHECK(st.keepalive_reads == 0 && st.reads > 0, "keepalive rollback stats: ka=%llu reads=%llu",
              (unsigned long long) st.keepalive_reads, (unsigned long long) st.reads);
        const auto t0 = std::chrono::steady_clock::now();
        rd.close();
        const double close_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(close_ms < 5000.0, "keepalive rollback close took %.0f ms", close_ms);
    }
    return probe_uring;
}

int run(const std::filesystem::path& dir, uint32_t rb) {
    const std::filesystem::path path = dir / ("table_" + std::to_string(rb) + ".bin");
    if (!make_table(path, kRows, rb)) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); return 2; }
    const bool uring_active = test_submit_batch_parity_and_rollback(path, rb);
    std::mt19937_64 rng(7);

    // Two 4-way sets (capacity 8): touch row 0 so its TinyLFU frequency/recency beats row 1, then insert row 8.
    // Row 0 must remain cached while the oldest freq=1 row (row 1) is evicted.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(!rd.open(path.string(), kHeader, kRows, 16, UINT64_MAX, err, rb), "oversized cache accepted");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 8, err, rb), "open: %s", err.c_str());
        CHECK(rd.cache_eager_bytes() == ng::PleReader::estimate_cache_eager_bytes(8), "cache_eager_bytes mismatch");
        auto read = [&](uint32_t row, bool hit) {
            const auto before = rd.snapshot().cache_hits;
            std::vector<uint8_t> out(rb);
            auto ticket = rd.issue(&row, 1, out.data());
            CHECK(rd.collect(ticket, err), "collect: %s", err.c_str());
            rows_match({row}, out.data(), rb, "TinyLFU");
            CHECK(rd.snapshot().cache_hits == before + hit, "unexpected cache status for row %u", row);
        };
        for (uint32_t i = 0; i < 8; ++i) read(i, false);
        read(0, true);
        read(8, false);
        read(0, true);
        read(1, false);
        CHECK(rd.cache_size() == 8, "eviction changed occupancy");
        rd.close();
        CHECK(rd.cache_size() == 0 && rd.cache_capacity() == 0 && rd.cache_eager_bytes() == 0,
              "close retained cache entries");
    }

    // End-to-end PleReader scan resistance + advisory pinning (issue_advisory, pin_rows, unpin_rows, release_advisory_pins).
    {
        constexpr uint64_t kCap = 512;
        constexpr uint32_t kHot = 320;
        constexpr uint32_t kCold = 2560;   // 5x cache capacity
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 32, kCap, err, rb), "open scan test: %s", err.c_str());

        std::vector<uint32_t> hot(kHot);
        for (uint32_t i = 0; i < kHot; ++i) hot[i] = i * 3u + 1u;
        std::vector<uint8_t> hot_out((size_t) kHot * rb);
        for (int pass = 0; pass < 4; ++pass) {
            const auto tk = rd.issue(hot.data(), hot.size(), hot_out.data());
            CHECK(rd.collect(tk, err), "hot warm pass %d: %s", pass, err.c_str());
            rows_match(hot, hot_out.data(), rb, "hot warm");
        }
        // Issue an advisory-pinned lookahead batch (fresh rows not in hot set).
        std::vector<uint32_t> adv(16);
        for (uint32_t i = 0; i < 16; ++i) adv[i] = 200000u + i * 5u;
        std::vector<uint8_t> adv_out(adv.size() * rb);
        {
            const auto tk = rd.issue_advisory(adv.data(), adv.size(), adv_out.data());
            CHECK(rd.collect(tk, err), "issue_advisory: %s", err.c_str());
            rows_match(adv, adv_out.data(), rb, "issue_advisory");
        }
        // Stream a 5x cold scan in batches (exercises 16-ahead software prefetch + TinyLFU rejection).
        std::vector<uint32_t> cold(kCold);
        for (uint32_t i = 0; i < kCold; ++i) cold[i] = 50000u + i;
        std::vector<uint8_t> cold_out((size_t) kCold * rb);
        {
            const auto tk = rd.issue(cold.data(), cold.size(), cold_out.data());
            CHECK(rd.collect(tk, err), "cold scan: %s", err.c_str());
            rows_match(cold, cold_out.data(), rb, "cold scan");
        }
        // Verify hot working set retained >= 90% hit rate and ALL 16 advisory-pinned rows hit cache (zero SSD reads).
        rd.reset_stats();
        {
            const auto tk = rd.issue(hot.data(), hot.size(), hot_out.data());
            CHECK(rd.collect(tk, err), "hot re-read: %s", err.c_str());
            rows_match(hot, hot_out.data(), rb, "hot re-read");
            const auto st = rd.snapshot();
            CHECK(st.cache_hits >= (uint64_t) (kHot * 9 / 10), "PleReader scan resistance too low: %llu/%u hits",
                  (unsigned long long) st.cache_hits, kHot);
        }
        rd.reset_stats();
        {
            const auto tk = rd.issue(adv.data(), adv.size(), adv_out.data());
            CHECK(rd.collect(tk, err), "advisory re-read: %s", err.c_str());
            rows_match(adv, adv_out.data(), rb, "advisory re-read");
            const auto st = rd.snapshot();
            CHECK(st.cache_hits == adv.size() && st.reads == 0,
                  "advisory-pinned rows were evicted: hits=%llu/%zu reads=%llu",
                  (unsigned long long) st.cache_hits, adv.size(), (unsigned long long) st.reads);
        }
        // Test pin_rows, unpin_rows, and release_advisory_pins under concurrent callers.
        CHECK(rd.pin_rows(hot.data(), 32) > 0, "pin_rows returned 0 for resident hot rows");
        rd.unpin_rows(hot.data(), 16);
        rd.release_advisory_pins();
        {
            std::atomic<bool> done{false};
            std::thread pinner([&] {
                for (int i = 0; i < 64 && !done.load(std::memory_order_relaxed); ++i) {
                    std::vector<uint8_t> tmp(adv.size() * rb);
                    const auto tk = rd.issue_advisory(adv.data(), adv.size(), tmp.data());
                    std::string e;
                    if (!rd.collect(tk, e)) { CHECK(false, "concurrent advisory: %s", e.c_str()); break; }
                    rows_match(adv, tmp.data(), rb, "concurrent advisory");
                    rd.pin_rows(hot.data(), 32);
                    rd.unpin_rows(hot.data(), 16);
                    rd.release_advisory_pins();
                }
            });
            std::set<uint32_t> adv_ids;
            hammer(rd, rb, 3, 0.25, adv_ids, "concurrent advisory + hammer");
            done.store(true, std::memory_order_relaxed);
            pinner.join();
        }
        CHECK(rd.cache_size() <= rd.cache_capacity(), "scan/advisory test exceeded cache bound");
        rd.close();
    }

    // A window as one request, as one request per token and one per row: the same bytes.
    for (uint64_t cache : {0ull, 1ull << 14}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 64, cache, err, rb), "open: %s", err.c_str());
        for (int it = 0; it < 50; ++it) {
            const size_t T = 1 + rng() % 16;
            const std::vector<uint32_t> rows = window_rows(rng, T);
            std::vector<uint8_t> whole(rows.size() * rb, 0x11), per_token(rows.size() * rb, 0x22), per_row(rows.size() * rb, 0x33);
            const auto tw = rd.issue(rows.data(), rows.size(), whole.data());
            std::vector<ng::PleReader::Ticket> tt, tr;
            for (size_t t = 0; t < T; ++t) tt.push_back(rd.issue(rows.data() + t * kHeads, kHeads, per_token.data() + t * kHeads * rb));
            for (size_t i = 0; i < rows.size(); ++i) tr.push_back(rd.issue(&rows[i], 1, per_row.data() + i * rb));
            CHECK(rd.collect(tw, err), "whole: %s", err.c_str());
            for (auto t : tt) CHECK(rd.collect(t, err), "per token: %s", err.c_str());
            for (auto t : tr) CHECK(rd.collect(t, err), "per row: %s", err.c_str());
            rows_match(rows, per_row.data(), rb, "per row");
            CHECK(whole == per_row, "a window read as one request differs from its rows read one by one");
            CHECK(per_token == per_row, "a window read token by token differs from its rows read one by one");
        }
    }

    // Concurrent callers, the worker and the keep-alive; then injected delays below and above the collect spin.
    std::set<uint32_t> ids;
    uint64_t total = 0;
    for (uint32_t inflight : {8u, 256u}) {
        for (uint64_t cache : {0ull, 1ull << 14}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path.string(), kHeader, kRows, inflight, cache, err, rb), "open: %s", err.c_str());
            rd.set_keepalive(1.0, 5.0);
            ids.clear();
            total += hammer(rd, rb, 4, 0.0, ids, "timer ended first");
            CHECK(rd.snapshot().reads > 0, "the hammer issued nothing when its timer ended first");
            ids.clear();
            total += hammer(rd, rb, 4, 0.4, ids, "concurrent");
            rd.set_injected_delay_us(300);
            ids.clear();
            total += hammer(rd, rb, 4, 0.3, ids, "delay 0.3 ms");
            rd.set_injected_delay_us(4000);
            ids.clear();
            total += hammer(rd, rb, 3, 0.3, ids, "delay 4 ms");
            rd.set_injected_delay_us(0);
            // the hammer's random rows need not repeat in a short run on a slow host: read one window twice
            if (cache > 0) {
                std::vector<uint32_t> rows(kHeads);
                for (int i = 0; i < kHeads; ++i) rows[i] = 1000u + 7u * (uint32_t) i;
                std::vector<uint8_t> out(rows.size() * rb);
                for (int pass = 0; pass < 2; ++pass) {
                    const auto t = rd.issue(rows.data(), rows.size(), out.data());
                    CHECK(rd.collect(t, err), "repeat window: %s", err.c_str());
                    rows_match(rows, out.data(), rb, "repeat window");
                }
            }
            const ng::ReaderStats s = rd.snapshot();
            CHECK(s.reads > 0, "no SSD read went out");
            if (cache > 0) CHECK(s.cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }

    // Closing with tickets in flight (reads held back, nobody collecting) returns, and the reader opens again.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "open: %s", err.c_str());
        rd.set_keepalive(1.0, 5.0);
        rd.set_injected_delay_us(20000);
        std::vector<Pending> live(6);
        for (auto& p : live) {
            p.rows = window_rows(rng, 1 + rng() % 40);
            p.out.assign(p.rows.size() * rb, 0);
            p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
        }
        const auto t0 = std::chrono::steady_clock::now();
        rd.close();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 5000, "close with tickets in flight took %.0f ms", ms);
        CHECK(!rd.is_open(), "closed reader reports open");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "reopen: %s", err.c_str());
        std::vector<uint32_t> rows = window_rows(rng, 4);
        std::vector<uint8_t> out(rows.size() * rb);
        const auto t = rd.issue(rows.data(), rows.size(), out.data());
        CHECK(rd.collect(t, err), "after reopen: %s", err.c_str());
        rows_match(rows, out.data(), rb, "after reopen");
    }
    std::filesystem::remove(path);
    std::printf("ple_reader concurrency (row_bytes=%u, io_uring=%s): %llu tickets, %s\n", rb,
                uring_active ? "active" : "fallback", (unsigned long long) total, g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

}  // namespace

int main() {
    const auto tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("basalt_ple_conc_" + tag);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create temp dir %s: %s\n", dir.string().c_str(), ec.message().c_str());
        return 2;
    }
    test_row_cache_unit();
    int rc = g_fail ? 1 : run(dir, ng::ROW_BYTES);
    if (rc == 0) rc = run(dir, 176);   // a row size that straddles pages more often
    std::filesystem::remove_all(dir, ec);
    return rc;
}
