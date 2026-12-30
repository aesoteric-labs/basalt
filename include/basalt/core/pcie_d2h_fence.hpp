// include/basalt/core/pcie_d2h_fence.hpp - PCIe Relaxed-Ordering (RO=1) D2H tail fence guard.
//
// When NVIDIA's Linux kernel module runs with EnablePCIERelaxedOrderingMode=1, Copy-Engine D2H DMA writes carry
// PCIe Relaxed Ordering (RO=1). A subsequent posted cudaEventRecord completion write can overtake the tail of those
// D2H writes at a PCIe switch or Root Complex, letting cudaEventQuery / cudaEventSynchronize observe completion
// before host-coherent RAM holds the final bytes. Issuing a tiny same-stream H2D copy (<= 64 bytes) from the pinned
// host buffer right before cudaEventRecord inserts a non-posted PCIe read, forcing the Root Complex to drain all
// prior posted D2H writes before the event record completes.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <optional>
#include <string_view>

namespace basalt::core {

inline constexpr size_t kPcieD2hFenceBytes = 64;
inline constexpr const char* kNvidiaDriverParamsPath = "/proc/driver/nvidia/params";
inline constexpr const char* kPcieD2hFenceEnvVar = "BASALT_PCIE_D2H_FENCE";

/// Parses the contents of `/proc/driver/nvidia/params` for `EnablePCIERelaxedOrderingMode`.
/// Returns `true` when enabled (non-zero or malformed value on that key), `false` when explicitly `0`,
/// and `std::nullopt` when the key is absent.
std::optional<bool> parse_pcie_relaxed_ordering_params(std::string_view text);

/// Parses `BASALT_PCIE_D2H_FENCE` (`0`/`false`/`off`/`no` -> `false`, `1`/`true`/`on`/`yes` -> `true`).
/// Returns `std::nullopt` when null, empty, or unrecognized.
std::optional<bool> parse_pcie_d2h_fence_env(const char* env_value);

/// Evaluates whether the PCIe RO=1 D2H tail fence should be active:
///   1. If `env_override` parses as a boolean override, returns it.
///   2. On non-Linux (`!is_linux`), returns `false`.
///   3. On Linux, reads `params_path`: returns `true` (fail-safe) if unreadable (e.g. restricted container),
///      otherwise returns the parsed `EnablePCIERelaxedOrderingMode` value (`false` if key is absent).
bool detect_pcie_d2h_fence(const char* params_path = kNvidiaDriverParamsPath,
                           const char* env_override = nullptr,
                           bool is_linux =
#if defined(__linux__)
                               true
#else
                               false
#endif
);

/// Process-wide cached result of `detect_pcie_d2h_fence` (read once from `/proc/driver/nvidia/params` and
/// `BASALT_PCIE_D2H_FENCE`).
bool pcie_d2h_fence_enabled();

/// Eagerly allocates the per-device 64-byte scratch buffer on `device` (or the current device if `< 0`) when
/// fencing is enabled, so later concurrent streams never take the CUDA allocator lock lazily.
cudaError_t warm_pcie_d2h_fence(int device = -1);

/// Issues a tiny same-stream H2D copy (`min(bytes, 64)` bytes from `pinned_host_buf` into a per-device 64-byte
/// scratch buffer) right before `cudaEventRecord` when PCIe RO=1 D2H fencing is enabled.
///
/// No-op (returns `cudaSuccess`) when fencing is disabled, `pinned_host_buf == nullptr`, `bytes == 0`, or `stream`
/// is currently capturing a CUDA graph (`cudaStreamIsCapturing` != `cudaStreamCaptureStatusNone`).
cudaError_t flush_d2h_tail(const void* pinned_host_buf, size_t bytes, cudaStream_t stream);

}  // namespace basalt::core
