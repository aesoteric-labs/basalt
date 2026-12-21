// tests/core/tier_fetch_policy_test.cpp - CPU unit tests for fast-PCIe fetch_scratch sizing, all_bus_faster(),
// and 2-wave H2D miss partitioning policies.
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace basalt::core::policy;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

}  // namespace

int main() {
    constexpr uint64_t MiB = 1ull << 20;

    // 1. fetch_scratch_slots: 80 MiB/bank default on slower/multi-GPU/unknown links; 256-320 MiB/bank on single-GPU
    //    high-bandwidth PCIe (>= kFastPcieLinkBytes).
    {
        CHECK(fetch_scratch_slots(0, true, 63.0e9) == 0);
        CHECK(fetch_scratch_slots(0, false, 0.0) == 0);

        // Slower PCIe, unknown link, or multi-GPU hosts preserve the existing [6, 12] slot clamp (~80 MiB/bank).
        CHECK(fetch_scratch_slots(12 * MiB, true, 31.5e9) == 6);
        CHECK(fetch_scratch_slots(12 * MiB, true, 0.0) == 6);
        CHECK(fetch_scratch_slots(12 * MiB, false, 63.0e9) == 6);
        CHECK(fetch_scratch_slots(10 * MiB, true, kFastPcieLinkBytes - 1.0) == 8);
        CHECK(fetch_scratch_slots(6 * MiB, true, 31.5e9) == 12);
        CHECK(fetch_scratch_slots(20 * MiB, true, 31.5e9) == 6);

        // Single-GPU high-bandwidth PCIe (>= 40 GB/s) scales to [16, 32] slots (256-320 MiB/bank across 8..20 MiB blobs).
        CHECK(fetch_scratch_slots(10 * MiB, true, kFastPcieLinkBytes) == 32);
        CHECK(fetch_scratch_slots(12 * MiB, true, 63.0e9) == 26);   // 26 * 12 = 312 MiB
        CHECK(fetch_scratch_slots(11 * MiB, true, 52.0e9) == 29);   // 29 * 11 = 319 MiB
        CHECK(fetch_scratch_slots(8 * MiB, true, 63.0e9) == 32);    // clamped at 32 -> 256 MiB
        CHECK(fetch_scratch_slots(16 * MiB, true, 63.0e9) == 20);   // 20 * 16 = 320 MiB
        CHECK(fetch_scratch_slots(20 * MiB, true, 63.0e9) == 16);   // 16 * 20 = 320 MiB
        CHECK(fetch_scratch_slots(24 * MiB, true, 63.0e9) == 16);   // floor at 16
        for (uint64_t mb : {8ull, 10ull, 11ull, 12ull, 14ull, 16ull, 20ull}) {
            const int slots = fetch_scratch_slots(mb * MiB, true, 63.0e9);
            const uint64_t bytes = (uint64_t) slots * mb * MiB;
            CHECK(slots >= 16 && slots <= 32);
            CHECK(bytes >= 256 * MiB && bytes <= 320 * MiB);
        }
    }

    // 2. plan_fetch_scratch: double-buffering, graceful shrink under tight headroom, 1-bank fallback, and 256B alignment.
    {
        const uint64_t max_blob = 12 * MiB;
        const uint64_t want_fast = (uint64_t) fetch_scratch_slots(max_blob, true, 63.0e9) * max_blob;   // 312 MiB

        // Ample post-slot headroom -> full 2 double-buffered banks of 312 MiB.
        const FetchScratchPlan full = plan_fetch_scratch(800 * MiB, want_fast, max_blob, /*allow_shrink_two_banks=*/true);
        CHECK(full.banks == 2 && full.bank_bytes == want_fast);
        CHECK((full.bank_bytes & 255ull) == 0);

        // Moderate headroom (< 2 * want_fast, >= 2 * min_bank) -> shrinks 2 banks symmetrically when admit_uses == 0.
        const FetchScratchPlan shrunk = plan_fetch_scratch(450 * MiB + 137, want_fast, max_blob, /*allow_shrink_two_banks=*/true);
        CHECK(shrunk.banks == 2);
        CHECK(shrunk.bank_bytes == ((450 * MiB + 137) / 2 & ~uint64_t(255u)));
        CHECK(shrunk.bank_bytes >= 4 * max_blob && shrunk.bank_bytes < want_fast);

        // When admit_uses > 0 (allow_shrink_two_banks == false), prefers 1 full bank over shrinking 2 banks.
        const FetchScratchPlan one_full = plan_fetch_scratch(450 * MiB, want_fast, max_blob, /*allow_shrink_two_banks=*/false);
        CHECK(one_full.banks == 1 && one_full.bank_bytes == want_fast);

        // Tight headroom (< 2 * min_bank, >= min_bank) -> 1 bank bounded by avail.
        const FetchScratchPlan one_tight = plan_fetch_scratch(72 * MiB + 99, want_fast, max_blob, /*allow_shrink_two_banks=*/true);
        CHECK(one_tight.banks == 1 && one_tight.bank_bytes == ((72 * MiB + 99) & ~uint64_t(255u)));

        // Below min_bank (4 * max_blob = 48 MiB) -> off (0 banks).
        const FetchScratchPlan off = plan_fetch_scratch(47 * MiB, want_fast, max_blob, /*allow_shrink_two_banks=*/true);
        CHECK(off.banks == 0 && off.bank_bytes == 0);
        CHECK(plan_fetch_scratch(800 * MiB, 0, max_blob, true).banks == 0);
        CHECK(plan_fetch_scratch(800 * MiB, want_fast, 0, true).banks == 0);
    }

    // 2b. Budgeted fetch_scratch sizing + plan_ext() reservation (copies-only & homes+RAM).
    {
        const uint64_t max_blob = 12 * MiB;
        const uint64_t want_base = (uint64_t) fetch_scratch_slots(max_blob, true, 31.5e9) * max_blob;   // 72 MiB
        const uint64_t want_fast = (uint64_t) fetch_scratch_slots(max_blob, true, 63.0e9) * max_blob;   // 312 MiB
        CHECK(baseline_fetch_scratch_bank(want_base, max_blob) == want_base);
        CHECK(baseline_fetch_scratch_bank(want_fast, max_blob) == want_base);
        // Standard <= 80 MiB scratch reserves 0 in plan_ext(); enlarged scratch reserves 2 * want_fast.
        CHECK(fetch_scratch_ext_reserve(want_base, max_blob) == 0);
        CHECK(fetch_scratch_ext_reserve(want_fast, max_blob) == 2 * want_fast);

        // Copies-only simulation: plan_ext() holds back fetch_scratch_ext_reserve above reserve_ + modules_ + floor
        // so open_fetch_scratch() gets full 2 * want_fast without touching a single byte of reserve_ or modules_.
        const uint64_t free_floor = 512 * MiB;
        const uint64_t reserve = 1700 * MiB;
        const uint64_t modules = 512 * MiB;
        const uint64_t headroom_init = 192 * MiB;
        const uint64_t headroom_reclaim = 64 * MiB;
        const uint64_t one_each = 40ull * 11 * MiB;   // 440 MiB per slot across 40 layers
        const uint64_t free_before_ext = 12000 * MiB;
        const uint64_t scratch_res = fetch_scratch_ext_reserve(want_fast, max_blob);
        const int64_t ext_n = grow_slots(free_before_ext, reserve + modules + scratch_res, free_floor, one_each, 140, 384, -1);
        CHECK(ext_n > 0);
        const uint64_t free_after_ext = free_before_ext - (uint64_t) ext_n * one_each;
        const FetchScratchPlan copies_plan = plan_fetch_scratch_budgeted(
            free_after_ext, free_floor, headroom_init, /*ext_reserve=*/0, reserve + modules, want_fast, max_blob, true);
        CHECK(copies_plan.banks == 2 && copies_plan.bank_bytes == want_fast);
        const uint64_t free_after_scratch = free_after_ext - (uint64_t) copies_plan.banks * copies_plan.bank_bytes;
        CHECK(free_after_scratch >= free_floor + reserve + modules);

        // Tight homes+RAM case (no surplus above reserve_ + modules_): never enlarges above baseline_bank,
        // protecting reserve_ and modules_ from fast-PCIe expansion.
        const uint64_t tight_free = free_floor + reserve + modules - 128 * MiB;
        const FetchScratchPlan tight_plan = plan_fetch_scratch_budgeted(
            tight_free, free_floor, headroom_init, /*ext_reserve=*/0, reserve + modules, want_fast, max_blob, true);
        CHECK(tight_plan.banks == 2 && tight_plan.bank_bytes == want_base);

        // Initial-prompt reclaim (token_ == 0 -> modules still protected) vs post-decode reclaim (token_ > 0):
        // With free_b = floor + reserve + 2*want_fast (no extra modules room), token_ == 0 stays at baseline while
        // token_ > 0 gets full 2 * want_fast.
        const uint64_t post_decode_free = free_floor + reserve + 2 * want_fast;
        const FetchScratchPlan t0_plan = plan_fetch_scratch_budgeted(
            post_decode_free, free_floor, headroom_init, /*ext_reserve=*/0, reserve + modules, want_fast, max_blob, true);
        CHECK(t0_plan.bank_bytes == want_base);
        const FetchScratchPlan t1_plan = plan_fetch_scratch_budgeted(
            post_decode_free, free_floor, headroom_reclaim, /*ext_reserve=*/0, reserve, want_fast, max_blob, true);
        CHECK(t1_plan.banks == 2 && t1_plan.bank_bytes == want_fast);

        // Reclaim before grow_start() protects ext_reserve so scratch shrinks instead of starving grow_start().
        const uint64_t ext_bytes = 2000 * MiB;
        const uint64_t reclaim_free = free_floor + reserve + ext_bytes + 300 * MiB;
        const FetchScratchPlan reclaim_plan = plan_fetch_scratch_budgeted(
            reclaim_free, free_floor, headroom_reclaim, ext_bytes, reserve, want_fast, max_blob, true);
        CHECK(reclaim_plan.banks == 2 && reclaim_plan.bank_bytes == 150 * MiB);
        CHECK(reclaim_free - (uint64_t) reclaim_plan.banks * reclaim_plan.bank_bytes >= free_floor + reserve + ext_bytes);
    }

    // 3. all_bus_faster + minimax split with enlarged 312 MiB scratch vs old 80 MiB cliff.
    {
        const uint64_t old_cap = 80 * MiB;
        const uint64_t new_cap = 312 * MiB;
        // High-bandwidth PCIe (~50 GB/s -> 0.020 ms/MiB) vs moderate CPU (1.8 ms/exp):
        // A 9-miss burst (99 MiB) previously failed the 80 MiB cliff and stalled on CPU; with 312 MiB it fits
        // cleanly inside all_bus_faster (1.98 ms <= 1.8 * 1.15 = 2.07 ms).
        CHECK(!all_bus_faster(9, 0, true, 99 * MiB, old_cap, 0.020, 1.8));
        CHECK(all_bus_faster(9, 0, true, 99 * MiB, new_cap, 0.020, 1.8));

        // Larger burst (20 misses = 220 MiB -> 4.4 ms H2D > 2.07 ms): all_bus_faster returns false so minimax
        // adaptive_bus_count splits across PCIe + CPU, AND all PCIe-selected experts fit inside the 312 MiB bank.
        CHECK(!all_bus_faster(20, 0, true, 220 * MiB, new_cap, 0.020, 1.8));
        const int bus_k = adaptive_bus_count(20, 0, 0.90f);   // 18 PCIe + 2 CPU
        CHECK(bus_k == 18);
        CHECK((uint64_t) bus_k * 11 * MiB <= new_cap);
        CHECK((uint64_t) bus_k * 11 * MiB > old_cap);
    }

    // 4. 2-wave pipelined H2D partitioning: threshold, wave sizes, disjoint complete cover, and priority ordering.
    {
        for (int n = 0; n < kFetchWave2MinCount; ++n) CHECK(fetch_wave1_count(n) == 0);
        for (int n = kFetchWave2MinCount; n <= 32; ++n) {
            const int w1 = fetch_wave1_count(n);
            const int w2 = n - w1;
            CHECK(w1 == kFetchWave1Count);
            CHECK(w1 >= 1 && w2 >= 2 && w1 + w2 == n);
        }
        // Edge cases with custom thresholds
        CHECK(fetch_wave1_count(4, 1, 2) == 0);    // invalid min_count < 2
        CHECK(fetch_wave1_count(8, 6, 0) == 0);    // invalid wave1_target < 1
        CHECK(fetch_wave1_count(6, 6, 10) == 5);   // wave1_target >= n_h2d clamps to n_h2d - 1

        // Synthetic 2-wave partition: verify disjoint cover and highest-row-count / smallest-blob experts in Wave 1.
        struct Miss {
            int lk_idx;
            int rows;
            uint64_t bytes;
        };
        std::vector<Miss> misses = {
            {0, 1, 12 * MiB}, {1, 3, 12 * MiB}, {2, 1, 8 * MiB},  {3, 4, 10 * MiB},
            {4, 2, 12 * MiB}, {5, 1, 8 * MiB},  {6, 2, 8 * MiB},  {7, 1, 10 * MiB},
            {8, 5, 12 * MiB}, {9, 1, 12 * MiB},
        };
        std::stable_sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) {
            if (a.rows != b.rows) return a.rows > b.rows;
            return a.bytes < b.bytes;
        });
        const int n_h2d = (int) misses.size();
        const int w1 = fetch_wave1_count(n_h2d);
        CHECK(w1 == 4);
        std::vector<uint8_t> wave((size_t) n_h2d, 0);
        for (int k = 0; k < n_h2d; ++k) wave[(size_t) misses[(size_t) k].lk_idx] = (k < w1) ? 1 : 2;
        int c1 = 0, c2 = 0;
        for (uint8_t w : wave) {
            CHECK(w == 1 || w == 2);
            c1 += (w == 1);
            c2 += (w == 2);
        }
        CHECK(c1 == w1 && c2 == n_h2d - w1);
        // Top 4 by (rows desc, bytes asc): lk_idx 8 (5 rows), 3 (4 rows), 1 (3 rows), 6 (2 rows, 8 MiB < 12 MiB).
        CHECK(wave[8] == 1 && wave[3] == 1 && wave[1] == 1 && wave[6] == 1);
        CHECK(wave[4] == 2 && wave[0] == 2 && wave[9] == 2);
    }

    if (g_fail) return 1;
    std::printf("tier_fetch_policy_test: ok\n");
    return 0;
}
