// include/basalt/model/prefill_slice.hpp - concurrency-aware prefill slice pacing for blocking between-windows reads.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::model {

constexpr int kMinConcurrentSlice = 512;       ///< floor so slow hardware does not fragment MoE sweeps below a useful batch
constexpr int kSliceGranularity = 256;         ///< slice step alignment for smooth adaptation without tiny slivers
constexpr int kMinEmaSampleTokens = 512;       ///< ignore short tails so low-amortization turns do not depress the EMA
constexpr int kColdSliceLowConc = 1024;        ///< pre-EMA concurrent cap for 1-2 active decoders
constexpr int kColdSliceHighConc = 512;        ///< pre-EMA concurrent cap for 3+ active decoders
constexpr double kSliceTargetMsLow = 900.0;    ///< target blocking slice latency (ms) for 1-2 active decoders
constexpr double kSliceTargetMsHigh = 600.0;   ///< target blocking slice latency (ms) for 3+ active decoders
constexpr double kPrefillEmaAlpha = 0.30;      ///< EMA weight on each new observed chunk throughput

/// Scales a blocking prefill slice cap (`base_cap`) down when `active_decoders > 0` so concurrent decode windows are
/// not frozen for multi-second sweeps. Pure prefill (`active_decoders <= 0`) keeps full `base_cap`. When an observed
/// prefill throughput (`ema_tok_per_s > 0`) is available, derives the slice from a latency budget clamped to
/// `[min(base_cap, kMinConcurrentSlice), base_cap]`; otherwise falls back to concurrency-tiered cold defaults.
inline int concurrent_prefill_slice(int base_cap, int active_decoders, double ema_tok_per_s = 0.0) {
    if (base_cap <= 0 || active_decoders <= 0) return base_cap;
    const int floor_cap = std::min(base_cap, kMinConcurrentSlice);
    if (!std::isfinite(ema_tok_per_s) || ema_tok_per_s <= 0.0) {
        const int cold = active_decoders >= 3 ? kColdSliceHighConc : kColdSliceLowConc;
        return std::clamp(cold, floor_cap, base_cap);
    }
    const double target_ms = active_decoders >= 3 ? kSliceTargetMsHigh : kSliceTargetMsLow;
    const double raw = ema_tok_per_s * (target_ms / 1000.0);
    if (!std::isfinite(raw) || raw >= (double) base_cap) return base_cap;
    if (raw <= (double) floor_cap) return floor_cap;
    const int quantized = ((int) raw / kSliceGranularity) * kSliceGranularity;
    return std::clamp(quantized, floor_cap, base_cap);
}

/// Tracks an exponential moving average of synchronous prefill throughput (tokens/s) to pace blocking prefill slices.
struct PrefillSlicePacer {
    double ema_tok_per_s = 0.0;

    void observe(int64_t tokens, double elapsed_ms) {
        if (tokens < kMinEmaSampleTokens || !std::isfinite(elapsed_ms) || elapsed_ms <= 0.0) return;
        const double tps = 1000.0 * (double) tokens / elapsed_ms;
        if (!std::isfinite(tps) || tps <= 0.0) return;
        if (ema_tok_per_s <= 0.0) ema_tok_per_s = tps;
        else ema_tok_per_s = kPrefillEmaAlpha * tps + (1.0 - kPrefillEmaAlpha) * ema_tok_per_s;
    }

    int slice_cap(int base_cap, int active_decoders) const {
        return concurrent_prefill_slice(base_cap, active_decoders, ema_tok_per_s);
    }
};

}  // namespace basalt::model
