// include/basalt/core/tier_fetch_policy.hpp - PCIe fetch scratch, row-weighted bus/CPU split,
// progressive multi-wave H2D partitioning, and dynamic lookahead prefetch policies (free of CUDA).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::core::policy {

/// Per-MiB H2D transfer time ceiling (ms/MiB) below which a link is treated as a high-bandwidth bus.
constexpr double kFastBusMsPerMib = 0.035;

/// Minimum paired CPU+bus observations before relaxing or skipping forced CPU re-probes on high-bandwidth RAM-home buses.
constexpr uint32_t kFastBusProbeMinObs = 4;

/// Hysteresis factor favoring all-bus H2D over a bus+CPU split when eliminating CPU wakeup, join synchronization,
/// and host memory-bus contention outweighs the marginal transfer time.
constexpr double kAllBusHysteresis = 1.15;

/// Stronger hysteresis and fixed CPU dispatch/join synchronization overhead (ms) applied on high-bandwidth RAM-home
/// buses (`bus_ms_per_mib <= kFastBusMsPerMib`), where concurrent CPU workers contend with full-rate DMA on host
/// memory and stall the miss stream behind host-device join synchronization.
constexpr double kFastBusAllBusHysteresis = 1.25;
constexpr double kFastBusCpuJoinMs = 0.15;

/// Hysteresis factor for cold-tail 1-row CPU sharing behind multi-row PCIe H2D: requires at least a 10% reduction
/// in critical-path time (with CPU finishing strictly before remaining H2D) so slow CPUs never wake for tiny gains.
constexpr double kColdTailAllBusHysteresis = 1.10;

/// Minimum pinned miss count in a layer before offloading trailing 1-row cold-tail misses to the host CPU thread pool
/// behind multi-row PCIe H2D transfers.
constexpr int kColdTailMinMisses = 4;

/// Computes how many trailing 1-row cold misses (`c >= 1`, leaving `pinned - c >= 1` misses on PCIe) can be offloaded
/// to an available CPU pool completely hidden behind the remaining PCIe H2D transfer (`c * cpu_ms_per_exp + join_ms
/// <= rem_bus_ms`) while reducing critical-path H2D time by more than `kColdTailAllBusHysteresis`. Returns `0` when
/// no qualifying 1-row cold-tail split exists.
inline int cold_tail_cpu_count(int pinned, uint64_t total_bytes, double bus_ms_per_mib, double cpu_ms_per_exp,
                               const int* miss_rows, const uint64_t* miss_bytes, bool cpu_available) noexcept {
    if (!cpu_available || !miss_rows || pinned < kColdTailMinMisses || total_bytes == 0 ||
        !std::isfinite(bus_ms_per_mib) || bus_ms_per_mib <= 0.0 ||
        !std::isfinite(cpu_ms_per_exp) || cpu_ms_per_exp <= 0.0)
        return 0;
    const double avg_bytes = (double) total_bytes / (double) pinned;
    const double bus_ms = ((double) total_bytes / (1024.0 * 1024.0)) * bus_ms_per_mib;
    const double join_ms = bus_ms_per_mib <= kFastBusMsPerMib ? kFastBusCpuJoinMs : 0.0;
    double rem_bus_ms = bus_ms;
    int best_c = 0;
    double best_rem_ms = bus_ms;
    for (int c = 1; c < pinned; ++c) {
        const int idx = pinned - c;
        if (miss_rows[idx] > 1) break;   // strictly 1-row cold tail only
        const double b = miss_bytes != nullptr ? (double) miss_bytes[idx] : avg_bytes;
        rem_bus_ms = std::max(0.0, rem_bus_ms - (b / (1024.0 * 1024.0)) * bus_ms_per_mib);
        const double tail_cpu_ms = (double) c * cpu_ms_per_exp + join_ms;
        if (tail_cpu_ms <= rem_bus_ms) {
            best_c = c;
            best_rem_ms = rem_bus_ms;
        } else {
            break;
        }
    }
    return (best_c > 0 && bus_ms > best_rem_ms * kColdTailAllBusHysteresis) ? best_c : 0;
}

/// True when H2D-fetching all `pinned` misses into non-evicting fetch scratch finishes within hysteresis of the
/// best minimax bus+CPU split over `1..pinned` CPU experts. Requires measured H2D rate (ms/MiB, backlog-free),
/// measured CPU time per expert (ms), zero file misses, and miss bytes fitting inside one scratch bank (or each blob
/// fitting inside one bank when `multi_chunk` streams overflow misses across double-buffered banks).
/// When `miss_rows` is supplied (sorted in descending fetch priority, 1-row cold misses at the back) and
/// `cold_tail_cpu_count(...) > 0`, returns false so trailing 1-row cold misses offload behind multi-row H2D.
inline bool all_bus_faster(int pinned, int file, bool use_scratch, uint64_t total_bytes, uint64_t scratch_cap,
                           double bus_ms_per_mib, double cpu_ms_per_exp, bool multi_chunk = false,
                           uint64_t max_blob = 0, const int* miss_rows = nullptr,
                           const uint64_t* miss_bytes = nullptr, bool cpu_available = true) {
    if (file > 0 || pinned <= 0 || !use_scratch || total_bytes == 0 || scratch_cap == 0) return false;
    if (multi_chunk) {
        const double avg_bytes = (double) total_bytes / (double) pinned;
        if ((max_blob > 0 && max_blob > scratch_cap) || avg_bytes > (double) scratch_cap) return false;
    } else if (total_bytes > scratch_cap) {
        return false;
    }
    if (!cpu_available) return true;
    if (!std::isfinite(bus_ms_per_mib) || bus_ms_per_mib <= 0.0 ||
        !std::isfinite(cpu_ms_per_exp) || cpu_ms_per_exp <= 0.0)
        return false;
    if (cold_tail_cpu_count(pinned, total_bytes, bus_ms_per_mib, cpu_ms_per_exp, miss_rows, miss_bytes,
                            cpu_available) > 0)
        return false;
    const double bus_ms = ((double) total_bytes / (1024.0 * 1024.0)) * bus_ms_per_mib;
    const double t_bus = bus_ms / (double) pinned;
    const double t_cpu = cpu_ms_per_exp;
    const double c_opt = (double) pinned * t_bus / (t_bus + t_cpu);
    const int c_lo = std::clamp((int) std::floor(c_opt), 1, pinned);
    const int c_hi = std::clamp((int) std::ceil(c_opt), 1, pinned);
    const auto split_ms = [&](int c) {
        return std::max((double) (pinned - c) * t_bus, (double) c * t_cpu);
    };
    const double best_split_ms = std::min(split_ms(c_lo), split_ms(c_hi));
    const double eff_split_ms = bus_ms_per_mib <= kFastBusMsPerMib
                                    ? (best_split_ms * kFastBusAllBusHysteresis + kFastBusCpuJoinMs)
                                    : (best_split_ms * kAllBusHysteresis);
    return bus_ms <= eff_split_ms;
}

/// Minimax-optimal count of `pinned` misses to fetch over PCIe H2D given measured per-MiB bus time and per-expert
/// CPU time (leaving `file + pinned - k` misses on CPU). Prefers all-bus when `all_bus_faster` holds, respects
/// non-evicting scratch bank capacity when `use_scratch` is true (uncapped across banks when `multi_chunk` is true
/// and every miss fits in one bank), and returns `-1` when timing is not yet measured.
/// When `miss_rows` (sorted in descending fetch priority) exposes a 1-row cold tail that fits completely behind
/// remaining H2D on a high-bandwidth bus where `all_bus_faster` would otherwise suppress CPU sharing, offloads
/// strictly those `cold_tail_cpu_count(...)` 1-row misses. When `cpu_available` is false, routes all scratch-fitting
/// pinned misses over the bus.
inline int minimax_bus_count(int pinned, int file, bool use_scratch, uint64_t total_bytes, uint64_t scratch_cap,
                             double bus_ms_per_mib, double cpu_ms_per_exp, bool multi_chunk = false,
                             uint64_t max_blob = 0, const int* miss_rows = nullptr,
                             const uint64_t* miss_bytes = nullptr, bool cpu_available = true) {
    if (pinned <= 0 || total_bytes == 0) return -1;
    const double avg_bytes = (double) total_bytes / (double) pinned;
    int k_max = pinned;
    if (use_scratch) {
        if (scratch_cap == 0 || ((multi_chunk || miss_bytes == nullptr) && max_blob > 0 && max_blob > scratch_cap) ||
            (miss_bytes == nullptr && avg_bytes > (double) scratch_cap)) {
            k_max = 0;
        } else if (!multi_chunk) {
            if (miss_bytes != nullptr) {
                uint64_t sum = 0;
                k_max = 0;
                while (k_max < pinned && sum + miss_bytes[k_max] <= scratch_cap) {
                    sum += miss_bytes[k_max];
                    ++k_max;
                }
            } else if (total_bytes > scratch_cap) {
                k_max = std::min(pinned, (int) ((double) scratch_cap / avg_bytes));
            }
        }
    }
    if (!cpu_available) return k_max;
    if (!std::isfinite(bus_ms_per_mib) || bus_ms_per_mib <= 0.0 ||
        !std::isfinite(cpu_ms_per_exp) || cpu_ms_per_exp <= 0.0)
        return -1;
    if (all_bus_faster(pinned, file, use_scratch, total_bytes, scratch_cap, bus_ms_per_mib, cpu_ms_per_exp,
                       multi_chunk, max_blob, miss_rows, miss_bytes, cpu_available))
        return pinned;
    // If uniform all-bus hysteresis would have chosen all-bus, only a qualifying 1-row cold tail overrode it:
    // offload strictly those hidden 1-row cold misses so multi-row experts always stay on PCIe.
    if (miss_rows != nullptr &&
        all_bus_faster(pinned, file, use_scratch, total_bytes, scratch_cap, bus_ms_per_mib, cpu_ms_per_exp,
                       multi_chunk, max_blob, nullptr, nullptr, cpu_available)) {
        const int tail_c = cold_tail_cpu_count(pinned, total_bytes, bus_ms_per_mib, cpu_ms_per_exp, miss_rows,
                                               miss_bytes, cpu_available);
        if (tail_c > 0) return std::min(k_max, pinned - tail_c);
    }
    const double t_bus = (avg_bytes / (1024.0 * 1024.0)) * bus_ms_per_mib;
    const double t_cpu = cpu_ms_per_exp;
    const int m = pinned + file;
    const double k_opt = (double) m * t_cpu / (t_bus + t_cpu);
    const int cands[3] = {
        std::clamp((int) std::floor(k_opt), 0, k_max),
        std::clamp((int) std::ceil(k_opt), 0, k_max),
        k_max,
    };
    int best_k = 0;
    double best_ms = 1e30;
    for (const int k : cands) {
        const double ms = std::max((double) k * t_bus, (double) (m - k) * t_cpu);
        if (ms < best_ms - 1e-12 || (std::fabs(ms - best_ms) <= 1e-12 && k > best_k)) {
            best_ms = ms;
            best_k = k;
        }
    }
    return best_k;
}

/// Minimum unidirectional PCIe link rate (bytes/s) considered a high-bandwidth link for enlarged fetch scratch.
constexpr double kFastPcieLinkBytes = 40.0e9;

/// Per-bank byte targets for non-evicting PCIe fetch scratch (standard vs single-GPU high-bandwidth PCIe hosts).
constexpr uint64_t kFetchScratchDefaultBytes = 80ull << 20;
constexpr uint64_t kFetchScratchFastBytes = 320ull << 20;

/// Computes the target per-bank fetch-scratch slot count (`ExpertTierSpec::fetch_scratch`) from the largest expert
/// blob size, whether the tier runs alone on a single GPU (no split or peer cards), and the card's PCIe link rate
/// in bytes/s (`0` when unknown). Single-GPU high-bandwidth PCIe hosts scale up to 256-320 MiB/bank ([16, 32] slots)
/// so wide-window miss bursts stream over PCIe instead of spilling onto CPU workers; all other hosts stay at 80 MiB.
inline int fetch_scratch_slots(uint64_t max_blob_bytes, bool single_gpu, double link_bytes) {
    if (max_blob_bytes == 0) return 0;
    if (single_gpu && link_bytes >= kFastPcieLinkBytes)
        return (int) std::clamp<uint64_t>(kFetchScratchFastBytes / max_blob_bytes, 16ull, 32ull);
    return (int) std::clamp<uint64_t>(kFetchScratchDefaultBytes / max_blob_bytes, 6ull, 12ull);
}

/// Planned non-evicting PCIe fetch-scratch bank geometry (`banks` in {0, 1, 2}, `bank_bytes` 256-byte aligned).
struct FetchScratchPlan {
    int banks = 0;
    uint64_t bank_bytes = 0;
};

/// Sizes a non-evicting PCIe fetch-scratch arena from post-slot free device memory `avail` (after floor, planned
/// extension slots, and headroom). Prefers 2 double-buffered banks of `want_bank` bytes; shrinks 2 banks down to
/// `min_bank` (`min(want_bank, 4 * max_blob)`) when `allow_shrink_two_banks` is true, else falls back to 1 bank.
inline FetchScratchPlan plan_fetch_scratch(uint64_t avail, uint64_t want_bank, uint64_t max_blob,
                                           bool allow_shrink_two_banks) {
    if (max_blob == 0 || want_bank < max_blob) return {};
    const uint64_t aligned_want = want_bank & ~uint64_t(255u);
    if (aligned_want < max_blob) return {};
    const uint64_t min_bank = std::min<uint64_t>(aligned_want, uint64_t{4} * max_blob);
    if (avail >= 2 * aligned_want) return {2, aligned_want};
    if (allow_shrink_two_banks && avail >= 2 * min_bank) return {2, (avail / 2) & ~uint64_t(255u)};
    if (avail >= aligned_want) return {1, aligned_want};
    if (avail >= min_bank) return {1, avail & ~uint64_t(255u)};
    return {};
}

/// Per-bank baseline ceiling (`kFetchScratchDefaultBytes`, [6, 12] slots) targeted by standard PCIe fetch scratch.
inline uint64_t baseline_fetch_scratch_bank(uint64_t want_bank, uint64_t max_blob) {
    if (max_blob == 0 || want_bank < max_blob) return 0;
    const uint64_t base_slots = std::clamp<uint64_t>(kFetchScratchDefaultBytes / max_blob, 6ull, 12ull);
    const uint64_t base_bank = (base_slots * max_blob) & ~uint64_t(255u);
    return std::min(want_bank & ~uint64_t(255u), base_bank);
}

/// Extra VRAM `plan_ext()` and `replan()` hold back above `reserve_ + modules_ + free_floor_` so enlarged fast-PCIe
/// fetch scratch (`want_bank > baseline`) gets 2 full banks without carving into `reserve_` or `modules_`. Returns 0
/// for standard baseline-sized scratch so non-enlarged slot counts stay unchanged.
inline uint64_t fetch_scratch_ext_reserve(uint64_t want_bank, uint64_t max_blob) {
    if (max_blob == 0 || want_bank < max_blob) return 0;
    const uint64_t aligned_want = want_bank & ~uint64_t(255u);
    const uint64_t base_bank = baseline_fetch_scratch_bank(aligned_want, max_blob);
    return aligned_want > base_bank ? 2 * aligned_want : 0;
}

/// Plans non-evicting PCIe fetch scratch from `free_b` while protecting `reserve_room` (`reserve_ + modules_` before
/// first decode, `reserve_` after) for any sizing above the baseline bank ceiling. Standard baseline-sized scratch
/// keeps the `free_floor + headroom + ext_reserve` floor; enlarged scratch sizes strictly from surplus above
/// `free_floor + ext_reserve + max(headroom, reserve_room)`, falling back to the baseline plan only if surplus cannot
/// match baseline.
inline FetchScratchPlan plan_fetch_scratch_budgeted(uint64_t free_b, uint64_t free_floor, uint64_t headroom,
                                                    uint64_t ext_reserve, uint64_t reserve_room,
                                                    uint64_t want_bank, uint64_t max_blob,
                                                    bool allow_shrink_two_banks) {
    if (max_blob == 0 || want_bank < max_blob) return {};
    const uint64_t aligned_want = want_bank & ~uint64_t(255u);
    const uint64_t base_bank = baseline_fetch_scratch_bank(aligned_want, max_blob);
    const uint64_t base_keep = free_floor + headroom + ext_reserve;
    const uint64_t avail_base = free_b > base_keep ? free_b - base_keep : 0;
    if (aligned_want <= base_bank)
        return plan_fetch_scratch(avail_base, aligned_want, max_blob, allow_shrink_two_banks);
    const uint64_t surplus_keep = free_floor + ext_reserve + std::max(headroom, reserve_room);
    const uint64_t avail_surplus = free_b > surplus_keep ? free_b - surplus_keep : 0;
    const FetchScratchPlan surplus_plan =
        plan_fetch_scratch(avail_surplus, aligned_want, max_blob, allow_shrink_two_banks);
    const FetchScratchPlan base_plan =
        plan_fetch_scratch(avail_base, base_bank, max_blob, allow_shrink_two_banks);
    const uint64_t surplus_total = (uint64_t) surplus_plan.banks * surplus_plan.bank_bytes;
    const uint64_t base_total = (uint64_t) base_plan.banks * base_plan.bank_bytes;
    if (surplus_plan.banks > 0 &&
        (surplus_plan.bank_bytes > base_plan.bank_bytes ||
         (surplus_plan.bank_bytes == base_plan.bank_bytes && surplus_total >= base_total)))
        return surplus_plan;
    return base_plan;
}

/// Thresholds and wave targets for pipelined progressive H2D miss fetching: below `kFetchWave2MinCount` misses
/// transfer as a single progressive wave; at or above `kFetchWave2MinCount`, Wave 1 transfers a compact lead wave
/// (`kFetchProgressiveWave1Count` experts) so GPU gate/up compute starts immediately while Wave 1 down and
/// subsequent mini-waves stream over PCIe.
constexpr int kFetchWave2MinCount = 6;
constexpr int kFetchProgressiveWave1Count = 2;
constexpr int kFetchWave3MinCount = 8;
constexpr int kFetchWave4MinCount = 12;
constexpr int kFetchMaxWaves = 4;

/// Partitions `n_h2d` PCIe H2D misses into `1..max_waves` progressive mini-waves written into `wave_sizes[]`.
/// Below `min_multi_wave`, emits a single wave; for `[6, 7]` emits 2 waves starting with `wave1_target` (2) experts;
/// for `[8, 11]` emits 3 waves; for `>= 12` emits up to 4 waves (bounded by `max_waves`). Every returned wave size is
/// `>= 1` and sums exactly to `n_h2d`.
inline int plan_fetch_waves(int n_h2d, int* wave_sizes, int max_waves = kFetchMaxWaves,
                            int min_multi_wave = kFetchWave2MinCount,
                            int wave1_target = kFetchProgressiveWave1Count) noexcept {
    if (n_h2d <= 0 || !wave_sizes || max_waves <= 0) return 0;
    if (max_waves == 1 || min_multi_wave < 2 || wave1_target < 1 || n_h2d < min_multi_wave) {
        wave_sizes[0] = n_h2d;
        return 1;
    }
    int n_waves = 2;
    if (n_h2d >= kFetchWave4MinCount && max_waves >= 4) n_waves = 4;
    else if (n_h2d >= kFetchWave3MinCount && max_waves >= 3) n_waves = 3;
    if (n_waves > max_waves) n_waves = max_waves;
    if (n_waves > n_h2d) n_waves = n_h2d;
    const int w1 = std::clamp(wave1_target, 1, n_h2d - (n_waves - 1));
    wave_sizes[0] = w1;
    const int rem = n_h2d - w1;
    const int r_waves = n_waves - 1;
    const int base = rem / r_waves;
    const int extra = rem % r_waves;
    for (int i = 0; i < r_waves; ++i)
        wave_sizes[1 + i] = base + (i >= r_waves - extra ? 1 : 0);
    return n_waves;
}

/// Conservative single-row / small-window ceiling on predicted experts prefetched ahead of attention.
constexpr int kPrefetchMaxExperts = 2;

/// Wide-batch ceiling on predicted experts prefetched ahead of attention when batch width and hit rate are high.
constexpr int kPrefetchBatchMaxExperts = 8;

/// Default and maximum H2D overlap windows (ms) for speculative pre-attention prefetch.
constexpr double kPrefetchWindowMs = 0.55;
constexpr double kPrefetchWindowMaxMs = 2.50;

/// Single-request speculative verify windows can span up to 8 rows (`kPrefetchSingleReqMaxRows`). Only multi-request
/// batches wider than this expand lookahead prefetch above `kPrefetchMaxExperts` (2), keeping C=1 decode unchanged.
constexpr int kPrefetchSingleReqMaxRows = 8;

/// Maximum speculative lookahead prefetch experts allowed for a decode window of `n_rows` rows:
/// stays conservative (`kPrefetchMaxExperts = 2`) for single-request windows (`n_rows <= 8`) and scales up to
/// `kPrefetchBatchMaxExperts` (`8`) for multi-request batches (`n_rows > 8`).
inline constexpr int prefetch_max_experts(int n_rows) noexcept {
    if (n_rows <= kPrefetchSingleReqMaxRows) return kPrefetchMaxExperts;
    if (n_rows <= 12) return 4;
    if (n_rows <= 16) return 6;
    return kPrefetchBatchMaxExperts;
}

/// Target H2D overlap window (ms) for speculative lookahead prefetch given batch width `n_rows`, optional measured
/// 1-layer overlap `overlap_window_ms` (`<= 0` or non-finite when unmeasured), whether this is 2-layer `far_lookahead`,
/// and measured H2D time `bus_ms_per_mib`. Keeps single-request windows (`n_rows <= 8`) and non-high-bandwidth links
/// (`bus_ms_per_mib > kFastBusMsPerMib`) strictly at `kPrefetchWindowMs` (`0.55 ms`) so false positives never block
/// true misses; wide batches on high-bandwidth PCIe scale within `[kPrefetchWindowMs, kPrefetchWindowMaxMs]`.
inline double prefetch_window_ms(int n_rows, double overlap_window_ms = 0.0, bool far_lookahead = false,
                                 double bus_ms_per_mib = 0.0) noexcept {
    if (n_rows <= kPrefetchSingleReqMaxRows) return kPrefetchWindowMs;
    if (!std::isfinite(bus_ms_per_mib) || bus_ms_per_mib <= 0.0 || bus_ms_per_mib > kFastBusMsPerMib)
        return kPrefetchWindowMs;
    const double mult = far_lookahead ? 1.35 : 0.85;
    if (std::isfinite(overlap_window_ms) && overlap_window_ms > 0.0)
        return std::clamp(overlap_window_ms * mult, kPrefetchWindowMs, kPrefetchWindowMaxMs);
    const double base =
        std::min(kPrefetchWindowMaxMs, kPrefetchWindowMs * (1.0 + 0.15 * (double) (n_rows - kPrefetchSingleReqMaxRows)));
    return std::min(kPrefetchWindowMaxMs, far_lookahead ? base * 1.35 : base);
}

/// Byte budget of one `fetch_scratch_` bank reserved for speculative lookahead prefetch: bounded by at most
/// `max_experts` experts (capped at `kPrefetchBatchMaxExperts`), at most half the bank when the bank holds >= 2 blobs
/// (leaving room for unpredicted true misses without spilling into a second chunk), and — when measured H2D time
/// `bus_ms_per_mib > 0` — the bytes transferable within `window_ms`.
inline uint64_t prefetch_byte_budget(uint64_t bank_bytes, uint64_t max_blob_bytes, double bus_ms_per_mib = 0.0,
                                     int max_experts = kPrefetchMaxExperts, double window_ms = kPrefetchWindowMs) {
    if (bank_bytes == 0 || max_blob_bytes == 0 || bank_bytes < max_blob_bytes || max_experts <= 0 ||
        !std::isfinite(window_ms) || window_ms <= 0.0)
        return 0;
    const uint64_t aligned_bank = bank_bytes & ~uint64_t(255u);
    const uint64_t one_blob = (max_blob_bytes + 255ull) & ~uint64_t(255u);
    if (aligned_bank < one_blob) return 0;
    const int cap_n = std::min(max_experts, kPrefetchBatchMaxExperts);
    const uint64_t count_cap = (uint64_t) cap_n * one_blob;
    const uint64_t half_bank = (aligned_bank / 2ull) & ~uint64_t(255u);
    const uint64_t bank_cap = std::min(aligned_bank, std::max(half_bank, one_blob));
    uint64_t budget = std::min(bank_cap, count_cap);
    if (std::isfinite(bus_ms_per_mib) && bus_ms_per_mib > 0.0) {
        const double cap_bytes = (window_ms / bus_ms_per_mib) * (1024.0 * 1024.0);
        if (!std::isfinite(cap_bytes) || cap_bytes < (double) one_blob) return 0;
        if (cap_bytes < (double) budget) {
            const uint64_t time_cap = ((uint64_t) cap_bytes) & ~uint64_t(255u);
            if (time_cap < one_blob) return 0;
            budget = std::min(budget, time_cap);
        }
    }
    return budget >= max_blob_bytes ? budget : 0;
}

/// Online rolling hit-rate throttle for speculative pre-attention expert prefetch. Tracks recent `(issued, hits)`
/// outcomes with power-of-two halving: starts conservatively at 1 expert during warmup, scales with batch width
/// `n_rows` up to `prefetch_max_experts(n_rows)` at >= 75% hit rate (and half the batch cap, floor 2, at [50%, 75%)),
/// throttles to 1 expert in [25%, 50%), and pauses with exponential cooldown backoff below 25%, re-probing
/// conservatively with 1 expert once cooldown expires.
struct PrefetchController {
    static constexpr uint32_t kWarmupIssued = 8;
    static constexpr uint32_t kDecayThreshold = 32;
    static constexpr uint32_t kCooldownMin = 64;
    static constexpr uint32_t kCooldownMax = 256;

    uint32_t win_issued = 0;
    uint32_t win_hits = 0;
    uint32_t cooldown = 0;
    uint32_t backoff = kCooldownMin;
    bool probing = false;

    int peek_cap(int n_rows = 1) const noexcept {
        if (cooldown > 0) return 0;
        if (probing) return 1;
        if (win_issued < kWarmupIssued) return 1;
        const int batch_cap = prefetch_max_experts(n_rows);
        if (win_hits * 4u >= win_issued * 3u) return batch_cap;
        if (win_hits * 2u >= win_issued) return std::max(kPrefetchMaxExperts, batch_cap / 2);
        if (win_hits * 4u >= win_issued) return 1;
        return 0;
    }

    int next_cap(int n_rows = 1) noexcept {
        if (cooldown > 0) {
            --cooldown;
            if (cooldown == 0) probing = true;
            return 0;
        }
        return peek_cap(n_rows);
    }

    void observe(int issued, int hits) noexcept {
        if (issued <= 0) return;
        const uint32_t iss = (uint32_t) issued;
        const uint32_t h = (uint32_t) std::clamp(hits, 0, issued);
        if (probing) {
            probing = false;
            if (h > 0) {
                backoff = kCooldownMin;
                cooldown = 0;
                win_issued = 3;
                win_hits = 1;
            } else {
                backoff = std::min(backoff * 2u, kCooldownMax);
                cooldown = backoff;
            }
            return;
        }
        win_issued += iss;
        win_hits += h;
        if (win_issued > kDecayThreshold) {
            win_issued >>= 1;
            win_hits >>= 1;
        }
        if (win_issued >= kWarmupIssued && win_hits * 4u < win_issued) {
            cooldown = backoff;
        } else if (win_issued >= kWarmupIssued && win_hits * 2u >= win_issued) {
            backoff = kCooldownMin;
        }
    }
};

}  // namespace basalt::core::policy
