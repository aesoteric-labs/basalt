// include/basalt/core/ptab_patch.hpp - dirty-entry packing, ring-slot state, and 1-CTA mapped-memory patch launch
// for ExpertTier::dev_ptab_ updates without using the PCIe copy engine.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::core {

inline constexpr int kPtabPatchSlots = 4;
inline constexpr uint32_t kPtabPatchCap = 1024;

struct alignas(16) PtabPatchEntry {
    uint64_t ptr = 0;   // new main-card device blob address, or 0 when evicted
    uint32_t idx = 0;   // flat [layer * n_expert + e] index into dev_ptab_
    uint32_t pad = 0;
};
static_assert(sizeof(PtabPatchEntry) == 16 && alignof(PtabPatchEntry) == 16, "PtabPatchEntry must be 16-byte aligned");

struct PtabDirtyScan {
    uint32_t count = 0;
    bool overflow = false;
};

/// Scans [0, n_total) against the last-published snapshot `pub` and packs dirty (idx, ptr) entries into `dst[0..cap)`.
/// Does not mutate `pub`. Sets `overflow = true` and stops early if more than `cap` entries differ (or `n_total`
/// exceeds 32-bit index range), signaling the caller to fall back to a bulk copy.
template <typename LiveFn>
inline PtabDirtyScan scan_ptab_dirty(size_t n_total, LiveFn&& live_ptr, const uint64_t* pub, PtabPatchEntry* dst,
                                     uint32_t cap) {
    PtabDirtyScan out{};
    if (n_total == 0) return out;
    if (n_total > 0xffffffffull) {
        out.overflow = true;
        return out;
    }
    for (size_t i = 0; i < n_total; ++i) {
        const uint64_t v = live_ptr(i);
        if (v == pub[i]) continue;
        if (out.count >= cap) {
            out.overflow = true;
            return out;
        }
        dst[out.count++] = PtabPatchEntry{v, static_cast<uint32_t>(i), 0u};
    }
    return out;
}

/// Applies a packed dirty patch list to the host-side `pub` snapshot after a successful GPU launch.
inline void apply_ptab_dirty(uint64_t* pub, const PtabPatchEntry* entries, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) pub[entries[i].idx] = entries[i].ptr;
}

/// Tracks ring-slot ownership and completion-event arming for the mapped pinned patch buffers.
struct PtabPatchRingState {
    int next = 0;
    bool recorded[kPtabPatchSlots] = {};

    /// Selects the next ring slot. `needs_query` is true iff the slot still has an armed completion event.
    int acquire_slot(bool& needs_query) const {
        needs_query = recorded[next];
        return next;
    }

    void mark_released(int slot) { recorded[slot] = false; }

    void commit_slot(int slot, bool event_recorded) {
        recorded[slot] = event_recorded;
        next = (slot + 1) % kPtabPatchSlots;
    }

    void reset_all() {
        next = 0;
        for (int i = 0; i < kPtabPatchSlots; ++i) recorded[i] = false;
    }
};

/// Launches a 1-CTA kernel on `stream` (cudaStream_t) that scatters `count` dirty entries from mapped host memory
/// (`dev_entries`, obtained via cudaHostGetDevicePointer) into `dev_ptab`. Returns `cudaError_t` as `int` (0 = ok).
int launch_ptab_patch(uint64_t* dev_ptab, const PtabPatchEntry* dev_entries, uint32_t count, void* stream);

}  // namespace basalt::core
