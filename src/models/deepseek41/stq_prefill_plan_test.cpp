// src/models/deepseek41/stq_prefill_plan_test.cpp - host tests for STQ prefill staging ring sizing, layer-tag slot
// state machine, VRAM-first batch scheduling, and blind cross-layer prefetch eligibility (no GPU).
#include "models/deepseek41/stq_prefill_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main() {
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t kDqPair = 135ull * MiB;   // 2 * (3 * 5120 * 2304 * 2) bytes
    constexpr uint64_t kSlot = 12ull * MiB;      // ~12 MiB STQ expert blob

    // 1. plan_stq_stage_ring: zero/degenerate budgets, long-chunk ladder, short-chunk ring-first ladder, overflow guard
    {
        auto verify_invariants = [](const StqStagePlan& p, uint64_t avail, uint64_t dq_b, uint64_t slot_b) {
            CHECK(p.dq_batch >= 1);
            CHECK(p.ring_slots >= kStqRingMinSlots && p.ring_slots <= kStqRingMaxSlots);
            CHECK((p.ring_slots & 1) == 0);
            CHECK(p.ring_slots >= 2 * p.dq_batch);
            const uint64_t cost =
                (uint64_t) (p.dq_batch - 1) * dq_b + (uint64_t) (p.ring_slots - kStqRingMinSlots) * slot_b;
            CHECK(cost <= avail);
        };

        const StqStagePlan z0 = plan_stq_stage_ring(0, kDqPair, kSlot);
        CHECK(z0.dq_batch == 1 && z0.ring_slots == kStqRingMinSlots);
        verify_invariants(z0, 0, kDqPair, kSlot);

        const StqStagePlan zslot = plan_stq_stage_ring(10 * GiB, kDqPair, 0);
        CHECK(zslot.dq_batch == 1 && zslot.ring_slots == kStqRingMinSlots);

        // Long-chunk (`prefer_ring = false`): maximizes dq_batch with >= 2*dq_batch ring slots, then widens ring to 16.
        const StqStagePlan l_128 = plan_stq_stage_ring(128 * MiB, kDqPair, kSlot, 4, false);
        CHECK(l_128.dq_batch == 1 && l_128.ring_slots == 12);
        verify_invariants(l_128, 128 * MiB, kDqPair, kSlot);

        const StqStagePlan l_200 = plan_stq_stage_ring(200 * MiB, kDqPair, kSlot, 4, false);
        CHECK(l_200.dq_batch == 2 && l_200.ring_slots == 6);
        verify_invariants(l_200, 200 * MiB, kDqPair, kSlot);

        const StqStagePlan l_350 = plan_stq_stage_ring(350 * MiB, kDqPair, kSlot, 4, false);
        CHECK(l_350.dq_batch == 2 && l_350.ring_slots == 16);
        verify_invariants(l_350, 350 * MiB, kDqPair, kSlot);

        const StqStagePlan l_480 = plan_stq_stage_ring(480 * MiB, kDqPair, kSlot, 4, false);
        CHECK(l_480.dq_batch == 4 && l_480.ring_slots == 8);
        verify_invariants(l_480, 480 * MiB, kDqPair, kSlot);

        const StqStagePlan l_600 = plan_stq_stage_ring(600 * MiB, kDqPair, kSlot, 4, false);
        CHECK(l_600.dq_batch == 4 && l_600.ring_slots == 16);
        verify_invariants(l_600, 600 * MiB, kDqPair, kSlot);

        const StqStagePlan l_huge = plan_stq_stage_ring(16 * GiB, kDqPair, kSlot, 4, false);
        CHECK(l_huge.dq_batch == 4 && l_huge.ring_slots == kStqRingMaxSlots);
        verify_invariants(l_huge, 16 * GiB, kDqPair, kSlot);

        // Short-chunk (`prefer_ring = true`): widens ring to 16 first before spending on extra FP16 dequant slots.
        const StqStagePlan s_100 = plan_stq_stage_ring(100 * MiB, kDqPair, kSlot, 4, true);
        CHECK(s_100.dq_batch == 1 && s_100.ring_slots == 10);
        verify_invariants(s_100, 100 * MiB, kDqPair, kSlot);

        const StqStagePlan s_200 = plan_stq_stage_ring(200 * MiB, kDqPair, kSlot, 4, true);
        CHECK(s_200.dq_batch == 1 && s_200.ring_slots == 16);
        verify_invariants(s_200, 200 * MiB, kDqPair, kSlot);

        const StqStagePlan s_350 = plan_stq_stage_ring(350 * MiB, kDqPair, kSlot, 4, true);
        CHECK(s_350.dq_batch == 2 && s_350.ring_slots == 16);
        verify_invariants(s_350, 350 * MiB, kDqPair, kSlot);

        const StqStagePlan s_600 = plan_stq_stage_ring(600 * MiB, kDqPair, kSlot, 4, true);
        CHECK(s_600.dq_batch == 4 && s_600.ring_slots == 16);
        verify_invariants(s_600, 600 * MiB, kDqPair, kSlot);

        // Overflow safety (including tiny slot_bytes near UINT64_MAX) and max_dq_batch clamping
        const uint64_t umax = std::numeric_limits<uint64_t>::max();
        const StqStagePlan ov = plan_stq_stage_ring(umax, umax, kSlot, 4, false);
        CHECK(ov.dq_batch == 1 && ov.ring_slots == kStqRingMaxSlots);
        const StqStagePlan ov1 = plan_stq_stage_ring(umax, kDqPair, 1, 4, false);
        CHECK(ov1.dq_batch == 4 && ov1.ring_slots == kStqRingMaxSlots);
        const StqStagePlan c8 = plan_stq_stage_ring(600 * MiB, kDqPair, kSlot, 8, false);
        CHECK(c8.dq_batch == 4 && c8.ring_slots == kStqRingMaxSlots);
        verify_invariants(c8, 600 * MiB, kDqPair, kSlot);
        const StqStagePlan c1 = plan_stq_stage_ring(10 * GiB, kDqPair, kSlot, 1, false);
        CHECK(c1.dq_batch == 1 && c1.ring_slots == kStqRingMaxSlots);
        const StqStagePlan c0 = plan_stq_stage_ring(10 * GiB, kDqPair, kSlot, 0, false);
        CHECK(c0.dq_batch == 1 && c0.ring_slots == kStqRingMaxSlots);
    }

    // 2. stq_ahead_eligible: layer range, split tier_lo offset, token threshold, ring capacity, STQ/tier flags
    {
        CHECK(stq_ahead_eligible(1, 0, 39, kStqAheadMinTokens, 8, true, true));
        CHECK(stq_ahead_eligible(0, 0, 39, 512, 4, true, true));
        CHECK(stq_ahead_eligible(38, 0, 39, 4096, 16, true, true));
        CHECK(!stq_ahead_eligible(39, 0, 39, 4096, 16, true, true));     // past run_layers
        CHECK(!stq_ahead_eligible(-1, 0, 39, 4096, 16, true, true));
        CHECK(!stq_ahead_eligible(1, 0, 39, kStqAheadMinTokens - 1, 16, true, true));
        CHECK(!stq_ahead_eligible(1, 0, 39, 4096, kStqAheadMinSlots - 1, true, true));
        CHECK(!stq_ahead_eligible(1, 0, 39, 4096, 16, false, true));     // non-STQ next layer
        CHECK(!stq_ahead_eligible(1, 0, 39, 4096, 16, true, false));     // no ExpertTier
        CHECK(!stq_ahead_eligible(1, 0, 0, 4096, 16, true, true));       // run_layers == 0
        // Split card covering global layers [20, 39)
        CHECK(!stq_ahead_eligible(19, 20, 19, 4096, 16, true, true));
        CHECK(stq_ahead_eligible(20, 20, 19, 4096, 16, true, true));
        CHECK(stq_ahead_eligible(38, 20, 19, 4096, 16, true, true));
        CHECK(!stq_ahead_eligible(39, 20, 19, 4096, 16, true, true));
    }

    // 3. StqStageRing: layer-tag isolation, pinning, FIFO reuse, victim priority, invalidation, reset
    {
        StqStageRing ring;
        ring.init(4);
        CHECK(ring.capacity() == 4);
        CHECK(!ring.has_any_valid());

        // Prefetch 4 experts for layer 0
        int s0 = ring.acquire_prefetch(-1, 0, 10);
        int s1 = ring.acquire_prefetch(-1, 0, 11);
        int s2 = ring.acquire_prefetch(-1, 0, 12);
        int s3 = ring.acquire_prefetch(-1, 0, 13);
        CHECK(s0 == 0 && s1 == 1 && s2 == 2 && s3 == 3);
        CHECK(ring.has_any_valid());
        CHECK(ring.count_layer(0) == 4 && ring.count_layer(1) == 0);
        // Duplicate prefetch rejected; full ring rejects new prefetch
        CHECK(ring.acquire_prefetch(-1, 0, 10) == -1);
        CHECK(ring.acquire_prefetch(-1, 0, 14) == -1);
        CHECK(ring.acquire_prefetch(0, 1, 10) == -1);

        // Stale-layer safety: layer 0 slots must NEVER match layer 1
        CHECK(ring.find_ready(1, 10) == -1);
        CHECK(ring.claim(1, 10) == -1);
        CHECK(!ring.contains(1, 10));

        // Claim 2 hits in layer 0 (pinned), then acquire 2 misses: hits MUST NOT be evicted!
        const int c0 = ring.claim(0, 10);
        const int c2 = ring.claim(0, 12);
        CHECK(c0 == 0 && c2 == 2);
        CHECK(ring.slot(c0).pinned && ring.slot(c2).pinned);
        CHECK(ring.find_ready(0, 10) == -1);   // already pinned
        CHECK(ring.claim(0, 10) == -1);

        // Eviction among unpinned same-layer slots picks furthest stamp first (slot 3 before slot 1)
        const int m0 = ring.acquire_active(0, 20);
        CHECK(m0 == 3);
        const int m1 = ring.acquire_active(0, 21);
        CHECK(m1 == 1);
        // Now all 4 slots are pinned -> acquire_active returns -1 cleanly
        CHECK(ring.acquire_active(0, 22) == -1);

        // Release in specific order (2, then 0, then 3, then 1): subsequent acquires reuse in FIFO release order!
        ring.release(c2);
        ring.release(c0);
        ring.release(m0);
        ring.release(m1);
        CHECK(!ring.has_any_valid());
        const int r0 = ring.acquire_prefetch(0, 1, 100);
        const int r1 = ring.acquire_prefetch(0, 1, 101);
        const int r2 = ring.acquire_prefetch(0, 1, 102);
        const int r3 = ring.acquire_prefetch(0, 1, 103);
        CHECK(r0 == c2 && r1 == c0 && r2 == m0 && r3 == m1);

        // invalidate_unused keeps needed experts of layer 1, clears unused ones with stamp=0 (preferred over released)
        std::vector<uint8_t> needed(110, 0);
        needed[100] = 1;
        needed[102] = 1;
        ring.invalidate_unused(1, needed);
        CHECK(ring.contains(1, 100) && ring.contains(1, 102));
        CHECK(!ring.contains(1, 101) && !ring.contains(1, 103));
        CHECK(ring.slot(r1).layer == -1 && ring.slot(r1).stamp == 0);
        CHECK(ring.slot(r3).layer == -1 && ring.slot(r3).stamp == 0);

        // Claim and release slot r0 (stamp > 0), then acquire_prefetch MUST pick stamp==0 unconsumed slot (r1/r3) first
        CHECK(ring.claim(1, 100) == r0);
        ring.release(r0);
        CHECK(ring.slot(r0).stamp > 0);
        const int p_fast = ring.acquire_prefetch(1, 2, 50);
        CHECK(p_fast == r1 || p_fast == r3);

        // Stale-layer eviction priority in acquire_active: prefers stale layer over same-layer unpinned
        ring.reset();
        CHECK(!ring.has_any_valid());
        CHECK(ring.acquire_prefetch(-1, 3, 1) == 0);   // stale layer 3
        CHECK(ring.acquire_prefetch(-1, 4, 2) == 1);   // current layer 4
        CHECK(ring.acquire_prefetch(-1, 4, 3) == 2);   // current layer 4
        CHECK(ring.acquire_prefetch(-1, 4, 4) == 3);   // current layer 4
        CHECK(ring.acquire_active(4, 99) == 0);        // evicts stale layer 3, keeps all layer 4 prefetched slots
        CHECK(ring.contains(4, 2) && ring.contains(4, 3) && ring.contains(4, 4));
        ring.release(0);

        // Duplicate prevention in acquire_active: reuses unpinned slot holding same (layer, expert)
        const int dup_slot = ring.acquire_active(4, 3);
        CHECK(dup_slot == 2);
        CHECK(ring.count_layer(4) == 3);   // still 3 slots, never duplicated

        // invalidate_layer does NOT clear pinned slots or other layers
        CHECK(ring.acquire_prefetch(4, 5, 7) == 0);
        ring.invalidate_layer(4);
        CHECK(ring.slot(2).pinned && ring.slot(2).layer == 4);   // pinned slot untouched
        CHECK(ring.slot(1).layer == -1 && ring.slot(3).layer == -1);
        CHECK(ring.contains(5, 7));                              // layer 5 untouched

        // reset() clears everything including pinned slots (error/abort recovery)
        ring.reset();
        CHECK(!ring.has_any_valid());
        for (int i = 0; i < ring.capacity(); ++i) {
            CHECK(ring.slot(i).layer == -1 && ring.slot(i).expert == -1 && !ring.slot(i).pinned);
        }
    }

    // 4. Multi-layer ring simulation: 16-slot ring across 4 layers with small waves + large batches + cross-layer prefetch
    {
        StqStageRing ring;
        ring.init(16);
        // Layer 0 initial blind prefetch of 16 RAM experts (0..15)
        for (int e = 0; e < 16; ++e) CHECK(ring.acquire_prefetch(-1, 0, e) == e);
        for (int il = 0; il < 4; ++il) {
            // Experts 0..23 are active RAM in this layer; 0..7 are small (wave of 8), 8..23 are large (4 batches of 4)
            std::vector<uint8_t> needed(32, 0);
            for (int e = 0; e < 24; ++e) needed[(size_t) e] = 1;
            ring.invalidate_unused(il, needed);
            int hits = 0;
            // Wave 0 of small experts (0..7): all 8 should hit prefetched slots!
            int wslots[8];
            for (int i = 0; i < 8; ++i) {
                wslots[i] = ring.claim(il, i);
                CHECK(wslots[i] >= 0);
                ++hits;
            }
            for (int i = 0; i < 8; ++i) ring.release(wslots[i]);
            // Top up 16..23 into the 8 freed slots
            for (int e = 16; e < 24; ++e) CHECK(ring.acquire_prefetch(il, il, e) >= 0);
            // 4 large batches of 4 (8..11, 12..15, 16..19, 20..23): all 16 should hit!
            for (int b = 0; b < 4; ++b) {
                int bslots[4];
                for (int j = 0; j < 4; ++j) {
                    bslots[j] = ring.claim(il, 8 + b * 4 + j);
                    CHECK(bslots[j] >= 0);
                    ++hits;
                }
                for (int j = 0; j < 4; ++j) ring.release(bslots[j]);
                // After releasing, start prefetching layer il + 1!
                if (il + 1 < 4) {
                    for (int e = 0; e < 16; ++e) {
                        if (ring.contains(il + 1, e)) continue;
                        if (ring.acquire_prefetch(il, il + 1, e) < 0) break;
                    }
                }
            }
            CHECK(hits == 24);
            ring.invalidate_layer(il);
            if (il + 1 < 4) {
                for (int e = 0; e < 16; ++e) {
                    if (ring.contains(il + 1, e)) continue;
                    ring.acquire_prefetch(-1, il + 1, e);
                }
                CHECK(ring.count_layer(il + 1) == 16);
            }
        }
        ring.reset();
        CHECK(!ring.has_any_valid());
    }

    // 5. order_stq_large_batches: VRAM-first when non-resident fits in ring; lead-VRAM + interleave otherwise
    {
        // Degenerate single-sided cases
        CHECK(order_stq_large_batches(5, 0, 0, 16, 0) == std::vector<bool>(5, true));
        CHECK(order_stq_large_batches(0, 4, 16, 16, 0) == std::vector<bool>(4, false));
        CHECK(order_stq_large_batches(0, 0, 0, 16, 0).empty());

        // Non-resident fits inside ring (12 experts <= 16 slots): ALL VRAM batches run strictly first
        const std::vector<bool> fit = order_stq_large_batches(10, 3, 12, 16, 0);
        CHECK(fit.size() == 13);
        for (size_t i = 0; i < 10; ++i) CHECK(fit[i]);
        for (size_t i = 10; i < 13; ++i) CHECK(!fit[i]);

        // Cold ring with more RAM experts than ring slots (204 > 16): 2 VRAM lead batches, then interleaved
        const std::vector<bool> cold = order_stq_large_batches(45, 51, 204, 16, 0);
        CHECK(cold.size() == 96);
        CHECK(cold[0] && cold[1]);      // VRAM-first lead (zero stall on RAM batch 0)
        CHECK(!cold[2]);                // immediately drains RAM batch 0 so copy_ keeps streaming
        const size_t nv_c = (size_t) std::count(cold.begin(), cold.end(), true);
        const size_t nr_c = (size_t) std::count(cold.begin(), cold.end(), false);
        CHECK(nv_c == 45 && nr_c == 51);

        // Warm prefetched ring (16 hits, 204 > 16): 1 VRAM lead batch, then immediately drains prefetched RAM batch 0
        const std::vector<bool> warm = order_stq_large_batches(45, 51, 204, 16, 16);
        CHECK(warm.size() == 96);
        CHECK(warm[0]);
        CHECK(!warm[1]);
        const size_t nv_w = (size_t) std::count(warm.begin(), warm.end(), true);
        const size_t nr_w = (size_t) std::count(warm.begin(), warm.end(), false);
        CHECK(nv_w == 45 && nr_w == 51);

        // Single VRAM batch + many RAM batches
        const std::vector<bool> one_v = order_stq_large_batches(1, 10, 40, 16, 0);
        CHECK(one_v.size() == 11 && one_v[0] && !one_v[1]);
        CHECK((size_t) std::count(one_v.begin(), one_v.end(), true) == 1);
    }

    // 6. StqPrefetchKey ordering
    {
        std::vector<StqPrefetchKey> keys = {{204, 200, 5}, {200, 204, 1}, {200, 200, 9}, {200, 200, 2}};
        std::sort(keys.begin(), keys.end());
        CHECK(keys[0].gu_type == 200 && keys[0].d_type == 200 && keys[0].expert == 2);
        CHECK(keys[1].gu_type == 200 && keys[1].d_type == 200 && keys[1].expert == 9);
        CHECK(keys[2].gu_type == 200 && keys[2].d_type == 204 && keys[2].expert == 1);
        CHECK(keys[3].gu_type == 204 && keys[3].d_type == 200 && keys[3].expert == 5);
    }

    if (g_fail) return 1;
    std::printf("stq_prefill_plan_test: ok\n");
    return 0;
}
