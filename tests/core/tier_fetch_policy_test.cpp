// tests/core/tier_fetch_policy_test.cpp - CPU unit tests for fast-PCIe fetch_scratch sizing, all_bus_faster(),
// and 2-wave H2D miss partitioning policies.
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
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

    // 3. all_bus_faster, minimax_bus_count, and measured_bus_share across 1..40 misses on fast vs slower PCIe links.
    {
        const uint64_t old_cap = 80 * MiB;
        const uint64_t new_cap = 312 * MiB;
        // High-bandwidth PCIe (~50 GB/s -> 0.020 ms/MiB) vs moderate CPU (1.8 ms/exp):
        // A 9-miss burst (99 MiB) fits in 312 MiB and routes all-bus; fails 80 MiB cap.
        CHECK(!all_bus_faster(9, 0, true, 99 * MiB, old_cap, 0.020, 1.8));
        CHECK(all_bus_faster(9, 0, true, 99 * MiB, new_cap, 0.020, 1.8));

        // 20-miss burst (220 MiB -> 4.40 ms H2D) vs best split (18 PCIe = 3.96 ms, 2 CPU = 3.60 ms; 3.96 * 1.15 = 4.55 ms):
        // all_bus_faster routes all 20 over PCIe without stalling on CPU join.
        CHECK(all_bus_faster(20, 0, true, 220 * MiB, new_cap, 0.020, 1.8));
        CHECK(minimax_bus_count(20, 0, true, 220 * MiB, new_cap, 0.020, 1.8) == 20);

        // Sweep 1..40 misses (12 MiB/blob) on fast PCIe (0.021 ms/MiB) + moderate CPU (2.0 ms/exp) with 312 MiB bank:
        // 1..26 fit in 312 MiB and go 100% PCIe; 27..28 balance bus vs CPU minimax (24+3, 25+3); 29..40 saturate 26 slots.
        for (int np = 1; np <= 40; ++np) {
            const uint64_t bytes = (uint64_t) np * 12 * MiB;
            const int k = minimax_bus_count(np, 0, true, bytes, new_cap, 0.021, 2.0);
            if (np <= 26) {
                CHECK(all_bus_faster(np, 0, true, bytes, new_cap, 0.021, 2.0));
                CHECK(k == np);
            } else {
                CHECK(!all_bus_faster(np, 0, true, bytes, new_cap, 0.021, 2.0));
                const int want = np == 27 ? 24 : np == 28 ? 25 : 26;
                CHECK(k == want);
            }
        }

        // Fast PCIe (0.020 ms/MiB) + fast CPU (0.6 ms/exp) at 20 misses (220 MiB):
        // all-bus (4.40 ms) exceeds best split (15 PCIe = 3.30 ms, 5 CPU = 3.00 ms; 3.30 * 1.15 = 3.80 ms),
        // so CPU stays active and cuts critical path by 25%.
        CHECK(!all_bus_faster(20, 0, true, 220 * MiB, new_cap, 0.020, 0.6));
        const int k_fast_cpu = minimax_bus_count(20, 0, true, 220 * MiB, new_cap, 0.020, 0.6);
        CHECK(k_fast_cpu == 15);

        // Slower PCIe (~12 GB/s -> 0.087 ms/MiB) + fast CPU (0.8 ms/exp) with 80 MiB bank across 1..40 misses:
        // CPU always participates and bounds critical path below all-bus.
        for (int np = 1; np <= 40; ++np) {
            const uint64_t bytes = (uint64_t) np * 12 * MiB;
            CHECK(!all_bus_faster(np, 0, true, bytes, old_cap, 0.087, 0.8));
            const int k = minimax_bus_count(np, 0, true, bytes, old_cap, 0.087, 0.8);
            CHECK(k >= 0 && k <= std::min(np, 6));
            if (np == 1) CHECK(k == 0);
            if (np == 6) CHECK(k == 3);
            if (np >= 15) CHECK(k == 6);
        }

        // File-backed misses (nf > 0): all_bus_faster is false and minimax accounts for mandatory CPU file work.
        CHECK(!all_bus_faster(6, 2, true, 72 * MiB, new_cap, 0.021, 2.0));
        CHECK(minimax_bus_count(6, 2, true, 72 * MiB, new_cap, 0.021, 2.0) == 6);
        CHECK(minimax_bus_count(6, 4, true, 72 * MiB, old_cap, 0.087, 0.8) == 4);

        // Unmeasured rates safely signal fallback (-1) to adaptive_bus_count.
        CHECK(minimax_bus_count(8, 0, true, 96 * MiB, new_cap, 0.0, 2.0) == -1);
        CHECK(minimax_bus_count(8, 0, true, 96 * MiB, new_cap, 0.021, 0.0) == -1);
        CHECK(minimax_bus_count(0, 0, true, 0, new_cap, 0.021, 2.0) == -1);

        // Edge cases: use_scratch=false (uncapped by scratch_cap), scratch_cap=0, and scratch_cap < avg_blob.
        CHECK(minimax_bus_count(10, 0, false, 120 * MiB, 0, 0.021, 2.0) == 9);
        CHECK(minimax_bus_count(10, 0, true, 120 * MiB, 0, 0.021, 2.0) == 0);
        CHECK(minimax_bus_count(4, 0, true, 48 * MiB, 8 * MiB, 0.021, 2.0) == 0);

        // Multi-chunk double-buffered PCIe streaming (`multi_chunk=true`):
        // Wide batched miss bursts (np=30..90, 360..1080 MiB >> 312 MiB or 80 MiB bank) stay on fast PCIe
        // instead of spilling overflow experts onto slow CPU workers.
        for (uint64_t bank_cap : {old_cap, new_cap}) {
            for (int np : {30, 48, 64, 90}) {
                const uint64_t bytes = (uint64_t) np * 11 * MiB;
                // Fast PCIe (0.020 ms/MiB = 0.22 ms/exp) vs 12-core CPU (1.8 ms/exp): all-bus streams all np misses!
                CHECK(all_bus_faster(np, 0, true, bytes, bank_cap, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB));
                CHECK(minimax_bus_count(np, 0, true, bytes, bank_cap, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB) == np);
            }
        }
        // Fast PCIe (0.020 ms/MiB = 0.22 ms/exp) + fast many-core CPU (0.40 ms/exp) at np=64 (704 MiB > 312 MiB bank):
        // multi-chunk uncaps k_max past 28 so GPU takes its minimax-optimal 41 experts across 2 chunks while CPU runs 23.
        CHECK(!all_bus_faster(64, 0, true, 64 * 11 * MiB, new_cap, 0.020, 0.40, /*multi_chunk=*/true, 11 * MiB));
        CHECK(minimax_bus_count(64, 0, true, 64 * 11 * MiB, new_cap, 0.020, 0.40, /*multi_chunk=*/true, 11 * MiB) == 41);
        // Slower PCIe (0.087 ms/MiB = 1.04 ms/exp) + fast CPU (0.80 ms/exp) at np=40 (480 MiB):
        // multi-chunk still respects minimax split (17 PCIe + 23 CPU), never forcing all-bus.
        CHECK(!all_bus_faster(40, 0, true, 40 * 12 * MiB, old_cap, 0.087, 0.80, /*multi_chunk=*/true, 12 * MiB));
        CHECK(minimax_bus_count(40, 0, true, 40 * 12 * MiB, old_cap, 0.087, 0.80, /*multi_chunk=*/true, 12 * MiB) == 17);
        // Multi-chunk edge cases: file misses disable all_bus_faster; scratch_cap == 0 or max_blob > scratch_cap caps to 0.
        CHECK(!all_bus_faster(40, 2, true, 40 * 11 * MiB, new_cap, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB));
        CHECK(minimax_bus_count(40, 2, true, 40 * 11 * MiB, new_cap, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB) == 38);
        CHECK(!all_bus_faster(40, 0, true, 40 * 11 * MiB, 0, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB));
        CHECK(minimax_bus_count(40, 0, true, 40 * 11 * MiB, 0, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB) == 0);
        CHECK(!all_bus_faster(40, 0, true, 40 * 11 * MiB, 10 * MiB, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB));
        CHECK(minimax_bus_count(40, 0, true, 40 * 11 * MiB, 10 * MiB, 0.020, 1.8, /*multi_chunk=*/true, 11 * MiB) == 0);

        // High-bandwidth RAM-home bus (0.020 ms/MiB) with moderate CPU (0.85..1.2 ms/exp): wide bursts (12..24 misses)
        // stay 100% all-bus instead of triggering host memory-bus contention and miss_st wait_word stalls.
        CHECK(all_bus_faster(12, 0, true, 12 * 11 * MiB, 168 * MiB, 0.020, 1.0));
        CHECK(all_bus_faster(16, 0, true, 16 * 11 * MiB, 180 * MiB, 0.020, 0.85));
        CHECK(all_bus_faster(20, 0, true, 20 * 11 * MiB, 240 * MiB, 0.020, 1.0));
        CHECK(all_bus_faster(14, 0, true, 14 * 12 * MiB, 180 * MiB, 0.020, 0.90));
        // Mid/slower PCIe (> kFastBusMsPerMib) keeps the standard kAllBusHysteresis = 1.15 bar.
        CHECK(!all_bus_faster(12, 0, true, 12 * 11 * MiB, 168 * MiB, 0.045, 1.0));

        // Probe mask relaxation & probe skip on fast RAM-home single-GPU buses after calibration.
        CHECK(bus_probe_mask(3, 0.90f, 0.020, 1.2, /*ram_only=*/true) == 31u);
        CHECK(bus_probe_mask(kFastBusProbeMinObs, 0.70f, 0.020, 1.2, /*ram_only=*/true) == 1023u);
        CHECK(bus_probe_mask(kFastBusProbeMinObs, 0.90f, 0.045, 1.2, /*ram_only=*/true) == 31u);
        CHECK(bus_probe_mask(kFastBusProbeMinObs, 0.90f, 0.020, 1.2, /*ram_only=*/false) == 31u);
        CHECK(skip_bus_probe(kFastBusProbeMinObs, 11.0, 0.020, 1.0, /*ram_only=*/true));
        CHECK(!skip_bus_probe(kFastBusProbeMinObs - 1, 11.0, 0.020, 1.0, /*ram_only=*/true));
        CHECK(!skip_bus_probe(kFastBusProbeMinObs, 11.0, 0.020, 1.0, /*ram_only=*/false));    // file/peer
        CHECK(!skip_bus_probe(kFastBusProbeMinObs, 11.0, 0.045, 1.0, /*ram_only=*/true));     // slower bus
        CHECK(!skip_bus_probe(kFastBusProbeMinObs, 11.0, 0.020, 0.50, /*ram_only=*/true));    // fast CPU (eq=0.69 < 0.80)

        // Single-GPU high-VRAM scratch sizing vs 40-layer slot math: enlarging from 7 to 13 slots/bank
        // (13.5 MB blob -> 167.4 MiB/bank, 334.7 MiB total) takes +154.5 MiB (< half a 420 MiB 40-layer slot)
        // and fits 8..14 average 11 MiB misses in a single bank without 2-chunk serialization.
        {
            const uint64_t blob_135 = 13500000ull;
            const uint64_t want_7 = (7ull * blob_135) & ~uint64_t(255u);
            const uint64_t want_13 = (13ull * blob_135) & ~uint64_t(255u);
            const uint64_t res_7 = fetch_scratch_ext_reserve(want_7, blob_135);
            const uint64_t res_13 = fetch_scratch_ext_reserve(want_13, blob_135);
            CHECK(res_13 - res_7 < 160 * MiB);
            CHECK(want_13 >= 14ull * 11 * MiB);   // 14 average misses fit in one bank
            const uint64_t one_slot_40l = 420 * MiB;
            const uint64_t base_keep = 634 * MiB + 256 * MiB;
            const uint64_t floor_512 = 512 * MiB;
            // With 800 MiB surplus above base_keep + floor_512: 0 expert slots lost (1 ext slot in both cases).
            const uint64_t free_roomy = base_keep + floor_512 + 800 * MiB;
            const int64_t ext_7 = grow_slots(free_roomy, base_keep + res_7, floor_512, one_slot_40l, 179, 384, -1);
            const int64_t ext_13 = grow_slots(free_roomy, base_keep + res_13, floor_512, one_slot_40l, 179, 384, -1);
            CHECK(ext_7 == 1 && ext_13 == 1);
            // Worst-case remainder: at most 1 expert slot/layer lost out of 180.
            for (uint64_t extra = 0; extra <= 2000; extra += 37) {
                const uint64_t fb = base_keep + floor_512 + extra * MiB;
                const int64_t e7 = grow_slots(fb, base_keep + res_7, floor_512, one_slot_40l, 170, 384, -1);
                const int64_t e13 = grow_slots(fb, base_keep + res_13, floor_512, one_slot_40l, 170, 384, -1);
                CHECK(e7 >= e13 && e7 - e13 <= 1);
            }
        }

        // Equilibrium share helper tracks true PCIe-vs-CPU ratio and clamps cleanly to [kBusShareMin, kBusShareMax].
        const float eq_fast = measured_bus_share(12.0, 0.021, 2.0);
        const float eq_slow = measured_bus_share(12.0, 0.087, 0.8);
        CHECK(eq_fast > 0.85f && eq_fast <= kBusShareMax);
        CHECK(eq_slow >= kBusShareMin && eq_slow < 0.50f);
        CHECK(measured_bus_share(12.0, 0.001, 10.0) == kBusShareMax);
        CHECK(measured_bus_share(12.0, 1.0, 0.1) == kBusShareMin);
        CHECK(measured_bus_share(0.0, 0.021, 2.0) < 0.0f);
    }

    // 3b. effective_margin_room eliminates double-counting fixed margins against free_floor.
    {
        const uint64_t ws = 1610 * MiB;
        const uint64_t short_m = 256 * MiB;
        const uint64_t long_m = 1024 * MiB;
        for (uint64_t floor : {uint64_t{0}, 128 * MiB, 256 * MiB, 512 * MiB, 1024 * MiB, 2048 * MiB}) {
            CHECK(effective_margin_room(ws, short_m, floor) + floor == ws + std::max(short_m, floor));
            CHECK(effective_margin_room(ws, long_m, floor) + floor == ws + std::max(long_m, floor));
            CHECK(effective_margin_room(ws, 0, floor) == ws);
        }
        // At 512 MiB and 1024 MiB floors, 256 MiB short margin is fully absorbed (reclaims 256 MiB vs ws + short_m + floor)
        // while keeping ws + max(short_m, floor) intact for standing 2048-row prefill workspaces.
        CHECK(effective_margin_room(ws, short_m, 512 * MiB) == ws);
        CHECK(effective_margin_room(ws, short_m, 1024 * MiB) == ws);
        CHECK(effective_margin_room(ws, short_m, 0) == ws + short_m);
    }

    // 4. Multi-wave progressive H2D partitioning: threshold, wave sizes, disjoint complete cover, and priority ordering.
    {
        int ws[kFetchMaxWaves] = {};
        for (int n = 1; n < kFetchWave2MinCount; ++n) CHECK(plan_fetch_waves(n, ws) == 1 && ws[0] == n);
        for (int n = kFetchWave2MinCount; n <= 32; ++n) {
            const int nw = plan_fetch_waves(n, ws);
            CHECK(nw >= 2 && nw <= kFetchMaxWaves && ws[0] == kFetchProgressiveWave1Count);
            int sum = 0;
            for (int i = 0; i < nw; ++i) {
                CHECK(ws[i] >= 1);
                sum += ws[i];
            }
            CHECK(sum == n);
        }
        // Edge cases with custom thresholds
        CHECK(plan_fetch_waves(4, ws, kFetchMaxWaves, 1, 2) == 1 && ws[0] == 4);    // invalid min_count < 2
        CHECK(plan_fetch_waves(8, ws, kFetchMaxWaves, 6, 0) == 1 && ws[0] == 8);    // invalid wave1_target < 1
        CHECK(plan_fetch_waves(6, ws, 2, 6, 10) == 2 && ws[0] == 5 && ws[1] == 1);  // wave1_target clamps to n_h2d - 1

        // Synthetic progressive multi-wave partition: verify disjoint cover and highest-row-count / smallest-blob
        // experts lead Wave 1.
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
        const int nw = plan_fetch_waves(n_h2d, ws);
        CHECK(nw == 3 && ws[0] == 2 && ws[1] == 4 && ws[2] == 4);
        std::vector<uint8_t> wave((size_t) n_h2d, 0);
        int off = 0;
        for (int wi = 0; wi < nw; ++wi) {
            for (int j = 0; j < ws[wi]; ++j) wave[(size_t) misses[(size_t) (off + j)].lk_idx] = (uint8_t) (wi + 1);
            off += ws[wi];
        }
        int c[kFetchMaxWaves] = {};
        for (uint8_t w : wave) {
            CHECK(w >= 1 && w <= nw);
            ++c[w - 1];
        }
        for (int wi = 0; wi < nw; ++wi) CHECK(c[wi] == ws[wi]);
        // Top 2 by (rows desc, bytes asc) lead progressive Wave 1: lk_idx 8 (5 rows), 3 (4 rows).
        CHECK(wave[8] == 1 && wave[3] == 1);
        CHECK(wave[1] == 2 && wave[6] == 2 && wave[4] == 2);
        CHECK(wave[0] == 3 && wave[9] == 3);
    }

    // 5. Prefill-warmed expert cache seeding: promotes hottest prompt experts into coldest dynamic slots without
    //    violating LRU/warm/frozen invariants, and pre-warms `uses_` for top prompt-hot experts when admit_uses > 1.
    {
        constexpr int kNE = 10;
        std::vector<float> hist(kNE, 0.0f);
        hist[0] = 0.0f;                                          // cold resident (slot 0, oldest stamp)
        hist[1] = 2.0f;                                          // cold resident (slot 1, low hist)
        hist[2] = 0.0f;                                          // warm resident (slot 2, looks > 0 -> protected)
        hist[3] = 50.0f;                                         // hot resident (slot 3, looks == 0, higher hist than e=7)
        hist[4] = 0.0f;                                          // cold resident (slot 4, newer stamp than slot 0)
        hist[5] = std::numeric_limits<float>::quiet_NaN();       // NaN -> ignored
        hist[6] = 100.0f;                                        // hottest pinned RAM expert
        hist[7] = 40.0f;                                         // 2nd hottest pinned RAM expert
        hist[8] = 80.0f;                                         // 3rd (2nd overall) hottest pinned RAM expert
        hist[9] = std::numeric_limits<float>::infinity();        // Inf -> ignored

        std::vector<uint8_t> eligible(kNE, 0);
        eligible[5] = eligible[6] = eligible[7] = eligible[8] = eligible[9] = 1;
        std::vector<uint64_t> ebytes(kNE, 8 * MiB);
        ebytes[8] = 12 * MiB;                                    // larger expert needs 12 MiB slot
        std::vector<uint16_t> looks(kNE, 0);
        looks[2] = 3;                                            // warm resident must NEVER be evicted
        std::vector<uint64_t> stamp = {10, 20, 5, 30, 50, 0, 0, 0, 0, 0};

        std::vector<PrefillWarmSlot> dyn = {
            {0, 0, 12 * MiB, false},
            {1, 1, 12 * MiB, false},
            {2, 2, 12 * MiB, false},   // protected: looks[2] == 3
            {3, 3, 12 * MiB, false},   // hist[3] == 50 > hist[7] == 40
            {4, 4, 8 * MiB, false},    // tighter cap (8 MiB): fits e=6/7, too small for e=8 (12 MiB)
        };

        // Frozen invariant: zero swaps and zero count mutations.
        CHECK(plan_prefill_warm_swaps(/*frozen=*/true, kNE, hist.data(), eligible.data(), ebytes.data(), looks.data(),
                                      stamp.data(), dyn)
                  .empty());
        {
            std::vector<uint16_t> l_frz = looks, u_frz(kNE, 0);
            seed_prefill_counts(/*frozen=*/true, kNE, hist.data(), l_frz.data(), u_frz.data(), /*admit_uses=*/2);
            CHECK(l_frz == looks);
            for (uint16_t u : u_frz) CHECK(u == 0);
        }

        // Unfrozen swap plan:
        // - e=6 (hist 100, 8 MiB): victims with hist=0 are slot 0 (cap 12 MiB, stamp 10) and slot 4 (cap 8 MiB, stamp 50).
        //   Tightest fitting capacity picks slot 4 (8 MiB < 12 MiB), leaving slot 0 (12 MiB) for e=8!
        // - e=8 (hist 80, 12 MiB): picks slot 0 (hist 0, cap 12 MiB, evicted e=0).
        // - e=7 (hist 40, 8 MiB): picks slot 1 (hist 2 < 40, evicted e=1). Slot 2 (looks=3) & slot 3 (hist=50) untouched!
        const std::vector<PrefillWarmSwap> swaps = plan_prefill_warm_swaps(
            /*frozen=*/false, kNE, hist.data(), eligible.data(), ebytes.data(), looks.data(), stamp.data(), dyn);
        CHECK(swaps.size() == 3);
        if (swaps.size() == 3) {
            CHECK(swaps[0].incoming == 6 && swaps[0].slot == 4 && swaps[0].evicted == 4);
            CHECK(swaps[1].incoming == 8 && swaps[1].slot == 0 && swaps[1].evicted == 0);
            CHECK(swaps[2].incoming == 7 && swaps[2].slot == 1 && swaps[2].evicted == 1);
        }

        // max_swaps cap strictly bounds the returned swap count (keeps hottest prefix).
        const std::vector<PrefillWarmSwap> capped = plan_prefill_warm_swaps(
            /*frozen=*/false, kNE, hist.data(), eligible.data(), ebytes.data(), looks.data(), stamp.data(), dyn, 2);
        CHECK(capped.size() == 2);
        if (capped.size() == 2) {
            CHECK(capped[0].incoming == 6 && capped[1].incoming == 8);
        }

        // LRU stamp tie-breaking when hist and slot cap are equal.
        std::vector<PrefillWarmSlot> eq_dyn = {{10, 0, 12 * MiB, false}, {11, 4, 12 * MiB, false}};
        const std::vector<PrefillWarmSwap> lru_sw = plan_prefill_warm_swaps(
            /*frozen=*/false, kNE, hist.data(), eligible.data(), ebytes.data(), looks.data(), stamp.data(), eq_dyn, 1);
        CHECK(lru_sw.size() == 1 && lru_sw[0].slot == 10 && lru_sw[0].evicted == 0);   // stamp 10 < stamp 50

        // Count seeding: scales into [1, kLookCap/2], never decreases existing looks, ignores NaN/Inf, and pre-warms
        // `uses` to `admit_uses - 1` ONLY for top prompt-hot experts (>= half peak) so low-frequency / unseen
        // one-hit-wonders still require `admit_uses = 2` misses.
        std::vector<uint16_t> seeded_looks = looks;
        seeded_looks[1] = 10;   // already hotter than seeded value -> must not decrease
        std::vector<uint16_t> seeded_uses(kNE, 0);
        seed_prefill_counts(/*frozen=*/false, kNE, hist.data(), seeded_looks.data(), seeded_uses.data(),
                            /*admit_uses=*/2);
        const uint16_t look_cap = std::max<uint16_t>(1, kLookCap / 2);
        CHECK(seeded_looks[6] == look_cap);     // peak (100) -> kLookCap/2 (7)
        CHECK(seeded_looks[8] >= 5);            // 80% of peak
        CHECK(seeded_looks[3] >= 3);            // 50% of peak
        CHECK(seeded_looks[1] == 10);           // monotonic: preserved higher existing count
        CHECK(seeded_looks[5] == 0 && seeded_looks[9] == 0);   // NaN/Inf ignored
        CHECK(seeded_uses[6] == 1 && seeded_uses[8] == 1 && seeded_uses[3] == 1);   // top prompt-hot pre-warmed
        CHECK(seeded_uses[1] == 0 && seeded_uses[0] == 0 && seeded_uses[4] == 0);   // tail/unseen stay 0 (need 2 misses)
        CHECK(count_use(seeded_uses[6], 2));    // 1st decode miss admits prompt-hot expert immediately
        CHECK(!count_use(seeded_uses[0], 2));   // 1st decode miss of cold/unseen expert blocked -> fetch_scratch
        CHECK(count_use(seeded_uses[0], 2));    // 2nd decode miss admits it
    }

    // 6. Speculative decode prefetch byte budget & online rolling hit-rate throttle.
    {
        CHECK(prefetch_byte_budget(0, 10 * MiB) == 0);
        CHECK(prefetch_byte_budget(8 * MiB, 10 * MiB) == 0);
        CHECK(prefetch_byte_budget(80 * MiB, 10 * MiB, 0.0, 0) == 0);
        CHECK(prefetch_byte_budget(10 * MiB, 10 * MiB) == 10 * MiB);          // tight 1-blob bank still allows 1 blob
        CHECK(prefetch_byte_budget(80 * MiB, 10 * MiB) == 20 * MiB);          // capped at kPrefetchMaxExperts (2 blobs)
        CHECK(prefetch_byte_budget(320 * MiB, 10 * MiB) == 20 * MiB);         // never consumes 75% of large banks
        CHECK(prefetch_byte_budget(168 * MiB, 12 * MiB, 0.0, 1) == 12 * MiB); // throttled to 1 expert
        CHECK(prefetch_byte_budget(168 * MiB, 12 * MiB, 0.0, 5) == 60 * MiB); // scales up to kPrefetchBatchMaxExperts
        CHECK(prefetch_byte_budget(312 * MiB, 12 * MiB, 0.0, 12) == 96 * MiB); // clamped at kPrefetchBatchMaxExperts (8)
        // Time-bounded budget (`kPrefetchWindowMs = 0.55 ms`):
        // - High-bandwidth bus (0.020 ms/MiB -> 27.5 MiB): fits 2 x 12 MiB experts.
        // - Mid-bandwidth bus (0.040 ms/MiB -> 13.75 MiB): fits 1 x 12 MiB expert.
        // - Slow bus (0.087 ms/MiB -> 6.3 MiB < 12 MiB): disables speculative prefetch (0 bytes).
        CHECK(prefetch_byte_budget(168 * MiB, 12 * MiB, 0.020, 2) == 24 * MiB);
        const uint64_t mid_b = prefetch_byte_budget(168 * MiB, 12 * MiB, 0.040, 2);
        CHECK(mid_b >= 12 * MiB && mid_b < 24 * MiB && (mid_b & 255ull) == 0);
        CHECK(prefetch_byte_budget(168 * MiB, 12 * MiB, 0.087, 2) == 0);
        const uint64_t unaligned = prefetch_byte_budget(300 * MiB + 128, 3 * MiB + 17);
        const uint64_t one_u = (3 * MiB + 17 + 255ull) & ~uint64_t(255u);
        CHECK((unaligned & 255ull) == 0 && unaligned == 2 * one_u);

        // PrefetchController: warmup -> high hit rate opens to 2; moderate hit rate holds at 1.
        {
            PrefetchController ctl;
            for (int i = 0; i < 7; ++i) {
                CHECK(ctl.next_cap() == 1);
                ctl.observe(1, 1);
            }
            CHECK(ctl.next_cap() == 1);   // 7 < warmup 8
            ctl.observe(1, 1);            // 8/8 = 100% -> opens to 2
            CHECK(ctl.next_cap() == kPrefetchMaxExperts);
            // Moderate accuracy (~33%): drops from 2 -> 1 without pausing.
            PrefetchController mod;
            for (int i = 0; i < 9; ++i) mod.observe(1, (i % 3 == 0) ? 1 : 0);
            CHECK(mod.peek_cap() == 1 && mod.cooldown == 0);
        }

        // PrefetchController: false-positive storm triggers cooldown with exponential backoff 64 -> 128 -> 256
        // and recovers cleanly when a probe hits and subsequent accuracy returns.
        {
            PrefetchController ctl;
            for (int i = 0; i < 8; ++i) {
                CHECK(ctl.next_cap() == 1);
                ctl.observe(1, 0);   // 0% hit rate
            }
            CHECK(ctl.cooldown == PrefetchController::kCooldownMin);
            // 64 skipped layers return 0, then 65th call probes 1 expert.
            for (uint32_t i = 0; i < PrefetchController::kCooldownMin; ++i) CHECK(ctl.next_cap() == 0);
            CHECK(ctl.next_cap() == 1 && ctl.probing);
            // Probe miss doubles backoff to 128.
            ctl.observe(1, 0);
            CHECK(!ctl.probing && ctl.cooldown == 128 && ctl.backoff == 128);
            for (uint32_t i = 0; i < 128; ++i) CHECK(ctl.next_cap() == 0);
            CHECK(ctl.next_cap() == 1 && ctl.probing);
            // Second probe miss doubles backoff to cap 256; third caps at 256.
            ctl.observe(1, 0);
            CHECK(ctl.cooldown == 256 && ctl.backoff == 256);
            for (uint32_t i = 0; i < 256; ++i) CHECK(ctl.next_cap() == 0);
            CHECK(ctl.next_cap() == 1 && ctl.probing);
            ctl.observe(1, 0);
            CHECK(ctl.cooldown == PrefetchController::kCooldownMax && ctl.backoff == PrefetchController::kCooldownMax);
            // Recovery: probe hits -> resets backoff, enters conservative 1-expert mode, then promotes to 2 on hits.
            for (uint32_t i = 0; i < PrefetchController::kCooldownMax; ++i) CHECK(ctl.next_cap() == 0);
            CHECK(ctl.next_cap() == 1 && ctl.probing);
            ctl.observe(1, 1);
            CHECK(!ctl.probing && ctl.cooldown == 0 && ctl.backoff == PrefetchController::kCooldownMin);
            CHECK(ctl.peek_cap() == 1);
            for (int i = 0; i < 5; ++i) {
                CHECK(ctl.next_cap() == 1);
                ctl.observe(1, 1);
            }
            CHECK(ctl.next_cap() == kPrefetchMaxExperts);
            // Degradation from high accuracy: sustained misses decay window and pause prefetch.
            for (int i = 0; i < 32 && ctl.cooldown == 0; ++i) ctl.observe(2, 0);
            CHECK(ctl.cooldown == PrefetchController::kCooldownMin && ctl.peek_cap() == 0);
        }
    }

    // 7. Recent-hit victim protection (look_score) during single-card read-ahead / prefetch cache warming.
    {
        // Untouched slots (stamp == 0), disabled span (recent_span == 0), and future stamps never get a bonus.
        CHECK(look_score(0, 0, 100, 320) == 0);
        CHECK(look_score(3, 0, 100, 320) == 0 + 3);
        CHECK(look_score(3, 99, 100, 0) == 3);
        CHECK(look_score(3, 105, 100, 320) == 3);   // monotonic guard: no unsigned underflow when stamp > now
        // Exact 8-window boundary for a 40-layer DeepSeek-V4.1 tier (recent_span = 8 * 40 = 320 ticks).
        constexpr uint64_t span = 8ull * 40ull;
        CHECK(look_score(2, 1000 - span, 1000, span) == 4);       // inclusive boundary gets +2
        CHECK(look_score(2, 1000 - span - 1, 1000, span) == 2);   // 1 tick past boundary gets 0 bonus
        CHECK(look_score(kLookCap, 999, 1000, span) == kLookCap + 2);

        // Victim selection comparison: slot 0 is stale (looks=3, stamp=100), slot 1 had a recent burst
        // (looks=2, stamp=960 = 1 window ago). Without recent_span, raw looks evicts slot 1; with
        // recent_span = 8 * 40, look_score gives slot 1 score 4 > slot 0 score 3 so stale slot 0 gives way
        // while raw looks_ stays unchanged for admission checks.
        const uint16_t raw_looks[2] = {3, 2};
        const uint64_t stamps[2] = {100, 960};
        const uint64_t now = 1000;
        auto pick = [&](uint64_t rspan) {
            const uint16_t s0 = look_score(raw_looks[0], stamps[0], now, rspan);
            const uint16_t s1 = look_score(raw_looks[1], stamps[1], now, rspan);
            return yields_before(s0, stamps[0], s1, stamps[1]) ? 0 : 1;
        };
        CHECK(pick(0) == 1);      // baseline evicts recent burst
        CHECK(pick(span) == 0);   // recent-hit protection evicts stale slot 0 instead
        CHECK(raw_looks[0] == 3 && raw_looks[1] == 2);
    }

    // 8. Dynamic multi-expert lookahead prefetch scaling & hit-rate gating.
    {
        // Batch-width ceiling: conservative (2) across single-request windows (n_rows <= 8), scales up to 8 for wide batches.
        CHECK(prefetch_max_experts(0) == kPrefetchMaxExperts);
        CHECK(prefetch_max_experts(1) == kPrefetchMaxExperts);
        CHECK(prefetch_max_experts(6) == kPrefetchMaxExperts);
        CHECK(prefetch_max_experts(8) == kPrefetchMaxExperts);
        CHECK(prefetch_max_experts(10) == 4);
        CHECK(prefetch_max_experts(14) == 6);
        CHECK(prefetch_max_experts(20) == kPrefetchBatchMaxExperts);
        CHECK(prefetch_max_experts(32) == kPrefetchBatchMaxExperts);

        // Dynamic overlap window: single-request windows (n_rows <= 8) AND non-fast PCIe (> kFastBusMsPerMib) stay
        // strictly at kPrefetchWindowMs (0.55 ms); wide batches on high-bandwidth PCIe scale within [0.55, 2.50] ms.
        CHECK(prefetch_window_ms(1, 0.0, false, 0.020) == kPrefetchWindowMs);
        CHECK(prefetch_window_ms(6, 2.0, true, 0.020) == kPrefetchWindowMs);
        CHECK(prefetch_window_ms(8, 0.05, false, 0.020) == kPrefetchWindowMs);
        CHECK(prefetch_window_ms(16, 2.0, false, 0.042) == kPrefetchWindowMs);   // PCIe 4.0 stays conservative
        CHECK(prefetch_window_ms(16, 2.0, false, 0.0) == kPrefetchWindowMs);     // unmeasured bus stays conservative
        CHECK(prefetch_window_ms(16, 0.05, false, 0.020) == kPrefetchWindowMs);  // never shrinks below 0.55 ms floor
        CHECK(prefetch_window_ms(16, 0.0, false, 0.020) > kPrefetchWindowMs);
        CHECK(prefetch_window_ms(16, 0.0, true, 0.020) > prefetch_window_ms(16, 0.0, false, 0.020));
        CHECK(prefetch_window_ms(16, 2.0, false, 0.020) > 1.5 &&
              prefetch_window_ms(16, 2.0, false, 0.020) <= kPrefetchWindowMaxMs);
        CHECK(prefetch_window_ms(16, 2.0, true, 0.020) == kPrefetchWindowMaxMs);

        // Dynamic byte budget on fast PCIe (0.020 ms/MiB) with 312 MiB bank: fits 6-8 experts at wide batch n_rows=20,
        // still capped by half_bank on smaller 80 MiB banks, and disabled on slow PCIe at C=1.
        const double w20 = prefetch_window_ms(20, 2.0, false, 0.020);             // 1.70 ms -> 85 MiB -> 7 x 12 MiB
        const double w20_far = prefetch_window_ms(20, 2.0, true, 0.020);          // 2.50 ms -> 125 MiB -> 8 x 12 MiB
        const uint64_t b20 = prefetch_byte_budget(312 * MiB, 12 * MiB, 0.020, 8, w20);
        const uint64_t b20_far = prefetch_byte_budget(312 * MiB, 12 * MiB, 0.020, 8, w20_far);
        CHECK(b20 >= 6 * 12 * MiB && b20 <= 8 * 12 * MiB);
        CHECK(b20_far == 8 * 12 * MiB);
        CHECK(prefetch_byte_budget(80 * MiB, 12 * MiB, 0.020, 8, w20_far) == 40 * MiB);
        CHECK(prefetch_byte_budget(168 * MiB, 12 * MiB, 0.087, 2, prefetch_window_ms(1, 0.0, false, 0.087)) == 0);

        // Property invariants: monotonicity in n_rows and budget never exceeds max(half_bank, one_blob).
        for (int r = 1; r < 32; ++r) {
            CHECK(prefetch_max_experts(r) <= prefetch_max_experts(r + 1));
            CHECK(prefetch_window_ms(r, 0.0, false, 0.020) <= prefetch_window_ms(r + 1, 0.0, false, 0.020));
            CHECK(prefetch_window_ms(r, 1.5, false, 0.020) <= prefetch_window_ms(r + 1, 1.5, false, 0.020));
            CHECK(prefetch_window_ms(r, 1.5, false, 0.020) >= kPrefetchWindowMs);
            CHECK(prefetch_window_ms(r, 1.5, true, 0.020) <= kPrefetchWindowMaxMs);
            CHECK(prefetch_window_ms(r, 1.5, true, 0.045) == kPrefetchWindowMs);
        }
        for (uint64_t bank_mb : {12ull, 24ull, 80ull, 168ull, 312ull}) {
            const uint64_t bank = bank_mb * MiB;
            const uint64_t half = (bank / 2ull) & ~uint64_t(255u);
            const uint64_t b = prefetch_byte_budget(bank, 12 * MiB, 0.020, 16, kPrefetchWindowMaxMs);
            CHECK((b & 255ull) == 0);
            CHECK(b <= std::max(half, 12 * MiB));
        }

        // PrefetchController hit-rate gating across batch widths:
        {
            PrefetchController ctl;
            for (int i = 0; i < 7; ++i) {
                CHECK(ctl.next_cap(24) == 1);
                ctl.observe(1, 1);
            }
            ctl.observe(1, 1);   // 8/8 = 100% (>= 75%)
            CHECK(ctl.peek_cap(1) == kPrefetchMaxExperts);
            CHECK(ctl.peek_cap(8) == kPrefetchMaxExperts);
            CHECK(ctl.peek_cap(12) == 4);
            CHECK(ctl.peek_cap(16) == 6);
            CHECK(ctl.peek_cap(20) == kPrefetchBatchMaxExperts);

            PrefetchController half;
            for (int i = 0; i < 10; ++i) half.observe(1, (i < 6) ? 1 : 0);   // 60%
            CHECK(half.peek_cap(1) == 2);
            CHECK(half.peek_cap(12) == 2);
            CHECK(half.peek_cap(20) == 4);

            PrefetchController low;
            for (int i = 0; i < 9; ++i) low.observe(1, (i % 3 == 0) ? 1 : 0);   // 33%
            CHECK(low.peek_cap(1) == 1 && low.peek_cap(20) == 1 && low.cooldown == 0);

            PrefetchController bad;
            for (int i = 0; i < 8; ++i) bad.observe(1, 0);
            CHECK(bad.peek_cap(20) == 0 && bad.cooldown == PrefetchController::kCooldownMin);
        }
    }

    // 9. Strictly 1-row cold-tail CPU sharing in all_bus_faster() and minimax_bus_count().
    {
        const uint64_t new_cap = 312 * MiB;
        // Fast PCIe (0.020 ms/MiB -> 0.22 ms per 11 MiB blob) + moderate CPU host (0.90 ms/1-row exp, +0.15 join):
        // At np=8 with multi-row front + 1-row cold tail, offloading 1 cold miss (1.05 ms <= 7*0.22=1.54 ms) hides
        // completely behind H2D with >10% critical-path gain, so all_bus_faster() returns false and minimax returns 7.
        const int rows8[8] = {3, 2, 2, 1, 1, 1, 1, 1};
        CHECK(!all_bus_faster(8, 0, true, 8 * 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, rows8));
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, rows8) == 7);

        // At np=12 with CPU=0.85 ms (+0.15 join): 2 cold 1-row misses (1.85 ms <= 10*0.22=2.20 ms) offload to CPU.
        const int rows12[12] = {4, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1};
        CHECK(!all_bus_faster(12, 0, true, 12 * 11 * MiB, new_cap, 0.020, 0.85, true, 11 * MiB, rows12));
        CHECK(minimax_bus_count(12, 0, true, 12 * 11 * MiB, new_cap, 0.020, 0.85, true, 11 * MiB, rows12) == 10);

        // Only 1 trailing 1-row miss among multi-row misses: offloads strictly that 1 cold miss, never a 2-row miss!
        const int one_tail[12] = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1};
        CHECK(cold_tail_cpu_count(12, 12 * 11 * MiB, 0.020, 0.85, one_tail, nullptr, true) == 0);   // 12/11 = 1.091 < 1.10
        const int one_tail8[8] = {4, 3, 2, 2, 2, 2, 2, 1};
        CHECK(cold_tail_cpu_count(8, 8 * 11 * MiB, 0.020, 0.85, one_tail8, nullptr, true) == 1);     // 8/7 = 1.143 > 1.10
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.020, 0.85, true, 11 * MiB, one_tail8) == 7);

        // Slow CPU hysteresis guard: at np=20, CPU=4.0 ms (+0.15 join), 19+1 saves only 5.3% (< 1.10) -> stays all-bus.
        int rows20[20];
        for (int i = 0; i < 20; ++i) rows20[i] = i < 4 ? 2 : 1;
        CHECK(all_bus_faster(20, 0, true, 20 * 11 * MiB, new_cap, 0.020, 4.0, true, 11 * MiB, rows20));
        CHECK(minimax_bus_count(20, 0, true, 20 * 11 * MiB, new_cap, 0.020, 4.0, true, 11 * MiB, rows20) == 20);

        // All-multi-row burst (no 1-row cold tail): keeps all misses on PCIe.
        const int all_multi[8] = {4, 3, 3, 2, 2, 2, 2, 2};
        CHECK(all_bus_faster(8, 0, true, 8 * 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, all_multi));
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, all_multi) == 8);

        // Slower PCIe (0.045 ms/MiB > kFastBusMsPerMib): minimax_bus_count matches baseline scalar minimax identically
        // without double-counting multi-row CPU cost.
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.045, 0.80, true, 11 * MiB, rows8) ==
              minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.045, 0.80, true, 11 * MiB));

        // C=1 single miss stays strictly on the fastest tier (PCIe on fast bus, CPU on slow bus).
        const int one_row[1] = {1};
        CHECK(all_bus_faster(1, 0, true, 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, one_row));
        CHECK(minimax_bus_count(1, 0, true, 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, one_row) == 1);
        CHECK(!all_bus_faster(1, 0, true, 12 * MiB, 80 * MiB, 0.087, 0.80, false, 12 * MiB, one_row));
        CHECK(minimax_bus_count(1, 0, true, 12 * MiB, 80 * MiB, 0.087, 0.80, false, 12 * MiB, one_row) == 0);

        // Small bursts (< kColdTailMinMisses = 4) stay all-bus on fast PCIe so CPU join never slows short layers.
        const int rows3[3] = {2, 1, 1};
        CHECK(all_bus_faster(3, 0, true, 3 * 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, rows3));
        CHECK(minimax_bus_count(3, 0, true, 3 * 11 * MiB, new_cap, 0.020, 0.90, true, 11 * MiB, rows3) == 3);

        // Disabled/unavailable CPU pool always keeps 100% of scratch-fitting misses on PCIe (even before first bus sample).
        CHECK(all_bus_faster(8, 0, true, 8 * 11 * MiB, new_cap, 0.0, 0.0, true, 11 * MiB, rows8, nullptr, false));
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.0, 0.0, true, 11 * MiB, rows8, nullptr,
                                false) == 8);
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.087, 0.40, true, 11 * MiB, rows8, nullptr,
                                false) == 8);
        // Single-chunk mixed-rate prefix fitting: leading 8 MiB blobs fit in 12 MiB cap even when tail max_blob=16 MiB.
        const int mix_rows[3] = {2, 1, 1};
        const uint64_t mix_bytes[3] = {8 * MiB, 8 * MiB, 16 * MiB};
        CHECK(minimax_bus_count(3, 0, true, 32 * MiB, 12 * MiB, 0.020, 0.90, false, 16 * MiB, mix_rows, mix_bytes,
                                false) == 1);
        const uint64_t bytes8[8] = {10 * MiB, 10 * MiB, 10 * MiB, 10 * MiB, 12 * MiB, 12 * MiB, 14 * MiB, 14 * MiB};
        CHECK(minimax_bus_count(8, 0, true, 92 * MiB, 52 * MiB, 0.020, 0.90, false, 14 * MiB, rows8, bytes8,
                                false) == 5);

        // Non-finite float guards (NaN / Inf / tiny bus rate) never produce UB or invalid caps.
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        CHECK(!all_bus_faster(8, 0, true, 8 * 11 * MiB, new_cap, qnan, 0.90, true, 11 * MiB, rows8));
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, qnan, 0.90, true, 11 * MiB, rows8) == -1);
        CHECK(minimax_bus_count(8, 0, true, 8 * 11 * MiB, new_cap, 0.020, qnan, true, 11 * MiB, rows8) == -1);
        CHECK(prefetch_window_ms(20, inf, false, 0.020) == prefetch_window_ms(20, 0.0, false, 0.020));
        CHECK(prefetch_window_ms(20, qnan, false, 0.020) == prefetch_window_ms(20, 0.0, false, 0.020));
        CHECK(prefetch_byte_budget(312 * MiB, 12 * MiB, 0.0, 8, qnan) == 0);
        CHECK(prefetch_byte_budget(312 * MiB, 12 * MiB, 0.020, 8, inf) == 0);
        CHECK(prefetch_byte_budget(312 * MiB, 12 * MiB, 1e-30, 8, 2.0) == 8 * 12 * MiB);

        // Property invariant: cold_tail_cpu_count never exceeds trailing 1-row count and always keeps CPU hidden behind H2D.
        for (double cpu_r : {0.30, 0.60, 0.90, 1.50, 3.00}) {
            const int c = cold_tail_cpu_count(8, 8 * 11 * MiB, 0.020, cpu_r, rows8, nullptr, true);
            CHECK(c >= 0 && c <= 5);   // only 5 trailing 1-row experts exist in rows8
            if (c > 0) {
                const double rem_bus = (double) (8 - c) * 11.0 * 0.020;
                const double cpu_t = (double) c * cpu_r + kFastBusCpuJoinMs;
                CHECK(cpu_t <= rem_bus + 1e-12);
                CHECK(8.0 * 11.0 * 0.020 > rem_bus * kColdTailAllBusHysteresis);
            }
        }
    }

    // 10. Progressive Wave-1 and multi-wave H2D partitioning invariants (plan_fetch_waves).
    {
        int ws[kFetchMaxWaves] = {};
        CHECK(plan_fetch_waves(0, ws) == 0);
        CHECK(plan_fetch_waves(8, nullptr) == 0);
        CHECK(plan_fetch_waves(8, ws, 0) == 0);

        // Below kFetchWave2MinCount (6): single progressive wave.
        for (int n = 1; n < kFetchWave2MinCount; ++n) {
            CHECK(plan_fetch_waves(n, ws) == 1 && ws[0] == n);
        }
        // [6, 7]: 2 progressive waves led by compact Wave 1 (2 experts) so GPU compute starts after 2 gate+up blobs.
        CHECK(plan_fetch_waves(6, ws) == 2 && ws[0] == 2 && ws[1] == 4);
        CHECK(plan_fetch_waves(7, ws) == 2 && ws[0] == 2 && ws[1] == 5);
        // [8, 11]: 3 progressive mini-waves.
        CHECK(plan_fetch_waves(8, ws) == 3 && ws[0] == 2 && ws[1] == 3 && ws[2] == 3);
        CHECK(plan_fetch_waves(9, ws) == 3 && ws[0] == 2 && ws[1] == 3 && ws[2] == 4);
        CHECK(plan_fetch_waves(10, ws) == 3 && ws[0] == 2 && ws[1] == 4 && ws[2] == 4);
        // >= 12: 4 progressive mini-waves (bounded by kFetchMaxWaves).
        CHECK(plan_fetch_waves(12, ws) == 4 && ws[0] == 2 && ws[1] == 3 && ws[2] == 3 && ws[3] == 4);
        CHECK(plan_fetch_waves(16, ws) == 4 && ws[0] == 2 && ws[1] == 4 && ws[2] == 5 && ws[3] == 5);

        // Prefetch Wave 1 + unpredicted sub-waves (`max_waves = kFetchMaxWaves - 1 = 3`): total waves <= 4.
        CHECK(plan_fetch_waves(12, ws, kFetchMaxWaves - 1) == 3 && ws[0] == 2 && ws[1] == 5 && ws[2] == 5);

        // Exhaustive partition completeness & positivity invariant across n=1..64 and max_waves=1..4.
        for (int mw = 1; mw <= kFetchMaxWaves; ++mw) {
            for (int n = 1; n <= 64; ++n) {
                const int nw = plan_fetch_waves(n, ws, mw);
                CHECK(nw >= 1 && nw <= mw && nw <= n);
                int sum = 0;
                for (int i = 0; i < nw; ++i) {
                    CHECK(ws[i] >= 1);
                    sum += ws[i];
                }
                CHECK(sum == n);
                if (mw >= 2 && n >= kFetchWave2MinCount) CHECK(ws[0] == kFetchProgressiveWave1Count);
            }
        }
    }

    if (g_fail) return 1;
    std::printf("tier_fetch_policy_test: ok\n");
    return 0;
}
