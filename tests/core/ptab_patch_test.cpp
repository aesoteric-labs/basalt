// tests/core/ptab_patch_test.cpp - CPU unit tests for dev_ptab dirty-entry packing, ring slots, and bulk fallback.
#include "basalt/core/ptab_patch.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
}  // namespace

int run_ptab_patch_test() {
    using namespace basalt::core;

    constexpr size_t kN = 128;
    std::vector<uint64_t> live(kN, 0ull);
    std::vector<uint64_t> pub(kN, 0ull);
    std::vector<PtabPatchEntry> buf(8);

    // 1. Clean snapshot: zero dirty entries, no overflow.
    {
        const PtabDirtyScan s = scan_ptab_dirty(kN, [&](size_t i) { return live[i]; }, pub.data(), buf.data(), 8);
        check(s.count == 0 && !s.overflow, "clean table produces 0 dirty entries");
    }

    // 2. Sparse updates + eviction to 0 packed in index order without mutating pub until apply_ptab_dirty.
    live[3] = 0x100000ull;
    live[17] = 0x200000ull;
    live[127] = 0x300000ull;
    {
        const PtabDirtyScan s = scan_ptab_dirty(kN, [&](size_t i) { return live[i]; }, pub.data(), buf.data(), 8);
        check(s.count == 3 && !s.overflow, "3 sparse updates packed without overflow");
        check(buf[0].idx == 3u && buf[0].ptr == 0x100000ull, "entry 0 matches idx 3");
        check(buf[1].idx == 17u && buf[1].ptr == 0x200000ull, "entry 1 matches idx 17");
        check(buf[2].idx == 127u && buf[2].ptr == 0x300000ull, "entry 2 matches idx 127");
        check(pub[3] == 0ull && pub[17] == 0ull, "scan_ptab_dirty does not mutate pub");
        apply_ptab_dirty(pub.data(), buf.data(), s.count);
        check(pub == live, "apply_ptab_dirty brings pub into exact parity with live");
    }

    // 3. Eviction (non-zero -> 0) and pointer replacement (A -> B).
    live[3] = 0ull;
    live[17] = 0x400000ull;
    {
        const PtabDirtyScan s = scan_ptab_dirty(kN, [&](size_t i) { return live[i]; }, pub.data(), buf.data(), 8);
        check(s.count == 2 && !s.overflow, "eviction + replacement packed");
        check(buf[0].idx == 3u && buf[0].ptr == 0ull, "eviction packs 0 ptr");
        check(buf[1].idx == 17u && buf[1].ptr == 0x400000ull, "replacement packs new ptr");
        apply_ptab_dirty(pub.data(), buf.data(), s.count);
        check(pub == live, "apply_ptab_dirty matches eviction + replacement");
    }

    // 4. Exact capacity boundary succeeds; cap + 1 triggers overflow fallback and leaves pub intact.
    for (size_t i = 0; i < 8; ++i) live[10 + i] = 0x500000ull + i * 256ull;
    {
        const PtabDirtyScan s = scan_ptab_dirty(kN, [&](size_t i) { return live[i]; }, pub.data(), buf.data(), 8);
        check(s.count == 8 && !s.overflow, "exact cap dirty count does not overflow");
    }
    live[20] = 0x900000ull;   // 9th dirty entry > cap=8
    {
        const std::vector<uint64_t> pub_before = pub;
        const PtabDirtyScan s = scan_ptab_dirty(kN, [&](size_t i) { return live[i]; }, pub.data(), buf.data(), 8);
        check(s.overflow, "cap + 1 dirty entries signals overflow fallback");
        check(pub == pub_before, "overflow scan leaves pub untouched for fallback path");
    }

    // 5. Ring-slot state machine: first pass needs no query, wrap-around requires query, reset clears all.
    PtabPatchRingState ring;
    for (int i = 0; i < kPtabPatchSlots; ++i) {
        bool needs_query = true;
        const int slot = ring.acquire_slot(needs_query);
        check(slot == i, "initial acquire visits slots in order");
        check(!needs_query, "fresh ring slot needs no event query");
        ring.commit_slot(slot, true);
    }
    {
        bool needs_query = false;
        const int slot = ring.acquire_slot(needs_query);
        check(slot == 0, "ring wraps around to slot 0");
        check(needs_query, "wrapped slot with armed event requests query/sync");
        ring.mark_released(slot);
        check(!ring.recorded[0], "mark_released disarms slot event");
        ring.commit_slot(slot, false);
        check(ring.next == 1 && !ring.recorded[0], "commit_slot with event_recorded=false leaves slot unarmed");
    }
    ring.reset_all();
    check(ring.next == 0, "reset_all resets ring cursor to 0");
    for (int i = 0; i < kPtabPatchSlots; ++i) check(!ring.recorded[i], "reset_all disarms all ring slots");

    std::printf("ptab_patch_test: %d checks passed\n", checks);
    return 0;
}
