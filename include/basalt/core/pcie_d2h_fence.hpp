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
inline constexpr const char* kPcieD2hFenceEnvVar = "BASALT_PCIE_D2H_FENCE";

/// Parses the contents of the Linux NVIDIA driver params file for `EnablePCIERelaxedOrderingMode`.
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
bool detect_pcie_d2h_fence(const char* params_path, const char* env_override, bool is_linux);

/// Process-wide cached result of `detect_pcie_d2h_fence` (read once from the platform's NVIDIA driver params path
/// and `BASALT_PCIE_D2H_FENCE`).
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

/// One host destination span written by a preceding async D2H copy on the same stream.
struct D2hFenceSpan {
    const void* host_buf = nullptr;
    size_t bytes = 0;
};

/// Coalesces multiple preceding D2H copies on `stream` into a single PCIe RO=1 tail fence before `cudaEventRecord`
/// or `cudaStreamSynchronize`.
///
/// Because CUDA stream order issues all prior D2H writes before this non-posted H2D read and PCIe ordering forbids
/// a non-posted read from bypassing prior posted writes on the same Root Complex path, one <=64-byte H2D read from
/// the tail of the last non-empty pinned destination (or the pre-allocated pinned host fence word if all spans are
/// pageable) flushes every preceding D2H transfer in the batch.
///
/// No-op (returns `cudaSuccess`) when fencing is disabled, `spans == nullptr`, `count == 0`, all spans are empty,
/// or `stream` is currently capturing a CUDA graph.
cudaError_t flush_d2h_tails_batch(const D2hFenceSpan* spans, size_t count, cudaStream_t stream);

}  // namespace basalt::core
