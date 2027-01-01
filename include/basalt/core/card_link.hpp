// include/basalt/core/card_link.hpp - what the cards of a run need to move data between them and from the host: peer
// access for every pair, the host link's measured bandwidth and a card's free memory (architecture/multi-gpu.md).
#pragma once

#include "basalt/platform/system.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::core {

inline constexpr size_t kP2pProbeSmallBytes = 16;
inline constexpr size_t kP2pProbeLargeBytes = 64u << 10;
inline constexpr int kP2pProbeTimeoutMs = 2000;

/// Host IOMMU translation mode affecting GPU-to-GPU peer DMA.
enum class IommuMode {
    Unknown,      ///< No IOMMU information available (non-Linux or absent sysfs/cmdline hints)
    Off,          ///< Explicitly disabled on kernel cmdline
    Passthrough,  ///< Identity mapping (iommu=pt / iommu_group/type == "identity")
    StrictDma,    ///< Strict / translating DMA remapping (may block or stall PCIe P2P across root ports)
};

/// PCIe hierarchy relationship between two devices derived from their canonical sysfs paths.
enum class PcieLinkRelation {
    Unknown,          ///< Could not parse both device paths
    SameSwitch,       ///< Share a downstream PCIe switch/bridge below the root port
    SameRootPort,     ///< Share the same root port under one root complex
    SameRootComplex,  ///< Same root complex, separate root ports
    CrossRootComplex, ///< Different root complexes (cross-NUMA / cross-socket)
};

/// Combined PCIe topology and IOMMU diagnostic for a device pair.
struct P2pTopologyDiag {
    IommuMode iommu = IommuMode::Unknown;
    PcieLinkRelation relation = PcieLinkRelation::Unknown;
    bool strict_iommu_risk = false;
    std::string summary;
};

/// Parses host IOMMU mode from kernel cmdline text and optional sysfs `iommu_group/type` value.
IommuMode parse_iommu_mode(std::string_view cmdline, std::string_view iommu_type, bool has_iommu_group);

/// Classifies the PCIe hierarchy relationship between two canonical sysfs device paths.
PcieLinkRelation parse_pcie_link_relation(std::string_view canonical_path_a, std::string_view canonical_path_b);

/// Produces a combined IOMMU and PCIe topology diagnostic for two devices (pure helper, no GPU required).
P2pTopologyDiag diagnose_p2p_topology(const platform::PciDeviceTopology& a, const platform::PciDeviceTopology& b,
                                      std::string_view cmdline);

/// Outcome of verifying an ordered GPU peer link `src -> dst`.
enum class PeerAccessStatus {
    Disabled,  ///< Driver reported peer access unsupported or refused enable (safe for host-staged fallback)
    Verified,  ///< Enabled and passed both 16-byte and 64 KiB hardware roundtrip probes
    Failed,    ///< Probe detected mismatch or CUDA error; peer access was disabled cleanly
    TimedOut,  ///< Probe timed out on an in-flight P2P transfer; peer link may still be wedged in the driver
};

/// Runs a hardware 16-byte + 64 KiB roundtrip P2P verification probe for ordered pair `src -> dst` with bounded
/// event polling (`timeout_ms`). Enables peer access before probing, disables it on mismatch or error, and logs a
/// diagnostic warning on failure. Optionally reports the detailed `PeerAccessStatus`.
bool probe_peer_pair(int src, int dst, int timeout_ms = kP2pProbeTimeoutMs, PeerAccessStatus* status_out = nullptr);

/// Returns the cached `PeerAccessStatus` for ordered pair `src -> dst`, running `probe_peer_pair` once per process.
PeerAccessStatus peer_access_status(int src, int dst);

/// Returns whether ordered peer access `src -> dst` is enabled and verified by `probe_peer_pair`, caching the
/// result per `(src, dst)` pair for the lifetime of the process so broken PCIe bridges, strict IOMMU, or mixed-arch
/// rigs fall back cleanly to pinned host staging without silent corruption or stalls.
bool peer_access_verified(int src, int dst);

/// Opts every ordered pair of devices [0, n) into verified peer access, once per process; any pair the driver refuses
/// or that fails the hardware roundtrip probe is left disabled and its copies go through page-locked host memory.
/// Returns the verified pairs enabled; `tried` gets the pairs the driver reported peer-capable.
int enable_peer_access(int n, int& tried);

/// The current device's host->device bandwidth in GB/s from page-locked memory: the fastest burst over up to sixteen
/// rounds of four timed bursts (a disturbance only slows a copy); rounds repeat while the round best keeps moving
/// by more than a tenth, and a plateau counts only after a second of rounds, so a link still stepping up from idle
/// reaches its top speed. -1 when the probe cannot
/// run. `samples`, when given, gets every accepted burst's reading, rounds separated by |.
double probe_h2d_gbps(std::string* samples = nullptr);

/// Bytes free on `device` now; 0 when it cannot be read.
uint64_t card_free_bytes(int device);

}  // namespace basalt::core
