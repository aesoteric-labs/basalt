// include/basalt/core/green_ctx.hpp - Disjoint 2-way CUDA Green Contexts for SM-partitioned decode + background work.
//
// Partitions a GPU's SMs into two strictly disjoint, 8-SM-aligned CUDA Green Contexts (a high-priority decode
// partition and a background/prefill partition) via dynamically loaded CUDA driver APIs (`libcuda.so.1` / `nvcuda.dll`,
// zero hard link dependency). Both partitions are created as independent green contexts because sharing the primary
// context with a single green context still serializes concurrent work.
//
// Opt-in only (`--green-ctx` or `BASALT_GREEN_CTX=1`, default OFF) with safe graceful fallback on unsupported drivers,
// older architectures, or platforms where green contexts are unavailable.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <string>

namespace basalt::core {

inline constexpr int kGreenCtxSmAlignment = 8;
inline constexpr int kGreenCtxDefaultDecodePct = 75;
inline constexpr int kGreenCtxMinDecodeSms = 8;
inline constexpr int kGreenCtxMinBgSms = 8;
inline constexpr const char* kGreenCtxEnvVar = "BASALT_GREEN_CTX";

/// Pure SM-partitioning plan for a strictly disjoint 2-way green context split.
struct GreenCtxSplitPlan {
    int total_sms = 0;
    int decode_sms = 0;
    int bg_sms = 0;
    int unused_sms = 0;
    bool valid = false;
};

/// Computes two strictly disjoint, `alignment`-aligned SM counts (`decode_sms` + `bg_sms` <= `total_sms`) honoring
/// `min_decode_sms` and `min_bg_sms`. Returns `valid = false` when the GPU lacks enough SMs for two aligned disjoint
/// partitions or arguments are invalid.
GreenCtxSplitPlan plan_green_ctx_split(int total_sms, int decode_pct = kGreenCtxDefaultDecodePct,
                                       int min_decode_sms = kGreenCtxMinDecodeSms,
                                       int min_bg_sms = kGreenCtxMinBgSms,
                                       int alignment = kGreenCtxSmAlignment) noexcept;

/// Parses a boolean override value (`"1"/"true"/"on"/"yes"` or `"0"/"false"/"off"/"no"`).
/// Returns `std::nullopt` for null, empty, or unrecognized strings.
std::optional<bool> parse_green_ctx_env(const char* env_value) noexcept;

/// Resolves whether green contexts are requested given the CLI switch and optional environment override.
/// An explicit environment override (`"0"` / `"1"`) takes precedence; otherwise returns `cli_flag` (default false).
bool green_ctx_requested(bool cli_flag, const char* env_override) noexcept;

/// Returns whether green contexts are enabled for this process (`--green-ctx` or `BASALT_GREEN_CTX=1`, default false).
bool green_ctx_enabled() noexcept;

struct GreenCtxConfig {
    bool enabled = false;
    int decode_pct = kGreenCtxDefaultDecodePct;
    int min_decode_sms = kGreenCtxMinDecodeSms;
    int min_bg_sms = kGreenCtxMinBgSms;
};

/// RAII owner of two strictly disjoint CUDA Green Contexts (`decode` and `bg`) and one non-blocking stream on each.
class GreenCtxPair {
public:
    GreenCtxPair() = default;
    ~GreenCtxPair();
    GreenCtxPair(const GreenCtxPair&) = delete;
    GreenCtxPair& operator=(const GreenCtxPair&) = delete;
    GreenCtxPair(GreenCtxPair&& other) noexcept;
    GreenCtxPair& operator=(GreenCtxPair&& other) noexcept;

    /// Initializes a strictly disjoint 2-way green context partition on `device_ordinal`.
    /// Returns true when both disjoint green contexts and their streams are active; returns false with a human-readable
    /// explanation in `note` (and `active() == false`) when disabled or unsupported by the driver/device.
    bool init(int device_ordinal, const GreenCtxConfig& cfg, std::string& note);

    /// Releases both green-context streams and green contexts if active.
    void reset() noexcept;

    bool active() const noexcept { return active_; }
    int device() const noexcept { return device_; }
    int decode_sms() const noexcept { return decode_sms_; }
    int bg_sms() const noexcept { return bg_sms_; }
    cudaStream_t decode_stream() const noexcept { return decode_stream_; }
    cudaStream_t bg_stream() const noexcept { return bg_stream_; }
    const std::string& status() const noexcept { return status_; }

private:
    int device_ = -1;
    bool active_ = false;
    int decode_sms_ = 0;
    int bg_sms_ = 0;
    void* decode_ctx_ = nullptr;
    void* bg_ctx_ = nullptr;
    cudaStream_t decode_stream_ = nullptr;
    cudaStream_t bg_stream_ = nullptr;
    std::string status_ = "disabled";
};

/// Process-wide lazily initialized opt-in `GreenCtxPair` for `device_ordinal`.
/// Returns nullptr when green contexts are disabled (`!green_ctx_enabled()`) or unsupported on that device.
GreenCtxPair* maybe_device_green_ctx(int device_ordinal);

}  // namespace basalt::core
