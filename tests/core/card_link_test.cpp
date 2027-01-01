// tests/core/card_link_test.cpp - CPU unit tests for Linux IOMMU & PCIe topology P2P diagnostics.
#include "basalt/core/card_link.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        g_fail = 1;
    }
}

void test_iommu_parser() {
    using basalt::core::IommuMode;
    using basalt::core::parse_iommu_mode;

    check(parse_iommu_mode("intel_iommu=on", "identity", true) == IommuMode::Passthrough,
          "sysfs identity overrides cmdline -> Passthrough");
    check(parse_iommu_mode("iommu=pt", "DMA", true) == IommuMode::StrictDma,
          "sysfs DMA -> StrictDma");
    check(parse_iommu_mode("iommu=pt", "DMA-FQ\n", true) == IommuMode::StrictDma,
          "sysfs DMA-FQ with newline -> StrictDma");

    check(parse_iommu_mode("BOOT_IMAGE=/vmlinuz iommu=off quiet", "", false) == IommuMode::Off,
          "cmdline iommu=off -> Off");
    check(parse_iommu_mode("amd_iommu=off", "", false) == IommuMode::Off,
          "cmdline amd_iommu=off -> Off");
    check(parse_iommu_mode("intel_iommu=off", "", false) == IommuMode::Off,
          "cmdline intel_iommu=off -> Off");

    check(parse_iommu_mode("intel_iommu=on iommu=pt", "", false) == IommuMode::Passthrough,
          "cmdline intel_iommu=on iommu=pt -> Passthrough");
    check(parse_iommu_mode("amd_iommu=on iommu.passthrough=1", "", false) == IommuMode::Passthrough,
          "cmdline iommu.passthrough=1 -> Passthrough");
    check(parse_iommu_mode("intel_iommu=on", "", false) == IommuMode::StrictDma,
          "cmdline intel_iommu=on without pt -> StrictDma");
    check(parse_iommu_mode("iommu=pt iommu=strict", "", false) == IommuMode::StrictDma,
          "cmdline iommu=strict overrides iommu=pt -> StrictDma");
    check(parse_iommu_mode("amd_iommu=force_isolation iommu=pt", "", false) == IommuMode::StrictDma,
          "cmdline force_isolation -> StrictDma");
    check(parse_iommu_mode("iommu.passthrough=1 iommu.passthrough=0", "", false) == IommuMode::StrictDma,
          "later iommu.passthrough=0 -> StrictDma");
    check(parse_iommu_mode("iommu=off iommu=pt", "", false) == IommuMode::Passthrough,
          "later iommu=pt overrides earlier iommu=off -> Passthrough");
    check(parse_iommu_mode("iommu=off iommu=strict", "", false) == IommuMode::StrictDma,
          "later iommu=strict overrides earlier iommu=off -> StrictDma");
    check(parse_iommu_mode("intel_iommu=on,igfx_off", "", false) == IommuMode::StrictDma,
          "comma-separated intel_iommu=on,igfx_off -> StrictDma");
    check(parse_iommu_mode("amd_iommu=on,force_isolation iommu=pt", "", false) == IommuMode::StrictDma,
          "comma-separated amd_iommu=on,force_isolation -> StrictDma");
    check(parse_iommu_mode("iommu.strict=1 iommu=pt", "", false) == IommuMode::Passthrough,
          "iommu.strict=1 with iommu=pt -> Passthrough");
    check(parse_iommu_mode("iommu=pt iommu.strict=1", "", false) == IommuMode::Passthrough,
          "iommu=pt with iommu.strict=1 is order-independent -> Passthrough");

    check(parse_iommu_mode("", "", true) == IommuMode::StrictDma,
          "iommu group present with unknown type and empty cmdline -> fail-safe StrictDma");
    check(parse_iommu_mode("iommu=pt", "", true) == IommuMode::Passthrough,
          "iommu group present with iommu=pt -> Passthrough");
    check(parse_iommu_mode("quiet splash", "", false) == IommuMode::Unknown,
          "no iommu group and no iommu args -> Unknown");
}

void test_pcie_topology_parser() {
    using basalt::core::PcieLinkRelation;
    using basalt::core::parse_pcie_link_relation;

    // Two GPUs hanging off a shared downstream PCIe switch (2 shared upstream bridges under pci0000:00).
    check(parse_pcie_link_relation(
              "/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:04.0/0000:03:00.0",
              "/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:08.0/0000:04:00.0") == PcieLinkRelation::SameSwitch,
          "shared PCIe switch -> SameSwitch");

    // Two endpoints behind the same root port (1 shared bridge).
    check(parse_pcie_link_relation(
              "/devices/pci0000:00/0000:00:01.1/0000:01:00.0",
              "/devices/pci0000:00/0000:00:01.1/0000:01:00.1") == PcieLinkRelation::SameRootPort,
          "shared root port -> SameRootPort");

    // Two GPUs on different root ports of the same root complex.
    check(parse_pcie_link_relation(
              "/devices/pci0000:00/0000:00:01.1/0000:01:00.0",
              "/devices/pci0000:00/0000:00:03.1/0000:02:00.0") == PcieLinkRelation::SameRootComplex,
          "separate root ports on one root complex -> SameRootComplex");

    // Two GPUs on different root complexes (dual-socket / separate NUMA I/O dies).
    check(parse_pcie_link_relation(
              "/devices/pci0000:00/0000:00:01.1/0000:01:00.0",
              "/devices/pci0000:80/0000:80:01.1/0000:81:00.0") == PcieLinkRelation::CrossRootComplex,
          "different root complexes -> CrossRootComplex");

    // Case-insensitive hex handling.
    check(parse_pcie_link_relation(
              "/devices/pci0000:00/0000:00:01.A/0000:0A:00.0",
              "/devices/pci0000:00/0000:00:01.a/0000:0b:00.0") == PcieLinkRelation::SameRootPort,
          "hex BDF comparison is case-insensitive");

    check(parse_pcie_link_relation("", "/devices/pci0000:00/0000:00:01.1/0000:01:00.0") == PcieLinkRelation::Unknown,
          "empty path -> Unknown");
    check(parse_pcie_link_relation("/invalid/path", "/also/invalid") == PcieLinkRelation::Unknown,
          "malformed paths -> Unknown");
}

void test_diagnose_combined() {
    using basalt::core::IommuMode;
    using basalt::core::P2pTopologyDiag;
    using basalt::core::PcieLinkRelation;
    using basalt::core::diagnose_p2p_topology;
    using basalt::platform::PciDeviceTopology;

    PciDeviceTopology a;
    a.available = true;
    a.canonical_path = "/devices/pci0000:00/0000:00:01.1/0000:01:00.0";
    a.iommu_group = "12";
    a.iommu_type = "DMA";

    PciDeviceTopology b;
    b.available = true;
    b.canonical_path = "/devices/pci0000:00/0000:00:03.1/0000:02:00.0";
    b.iommu_group = "15";
    b.iommu_type = "identity";

    const P2pTopologyDiag d1 = diagnose_p2p_topology(a, b, "quiet");
    check(d1.iommu == IommuMode::StrictDma && d1.strict_iommu_risk &&
              d1.relation == PcieLinkRelation::SameRootComplex && !d1.summary.empty(),
          "mixed DMA + identity reports StrictDma risk and SameRootComplex");

    a.iommu_type = "identity";
    const P2pTopologyDiag d2 = diagnose_p2p_topology(a, b, "iommu=pt");
    check(d2.iommu == IommuMode::Passthrough && !d2.strict_iommu_risk && !d2.summary.empty(),
          "both identity -> Passthrough with no strict_iommu_risk");

    const P2pTopologyDiag d3 = diagnose_p2p_topology(PciDeviceTopology{}, PciDeviceTopology{}, "");
    check(d3.iommu == IommuMode::Unknown && d3.relation == PcieLinkRelation::Unknown && !d3.strict_iommu_risk,
          "unavailable topology -> Unknown with no risk");
}

}  // namespace

int main() {
    test_iommu_parser();
    test_pcie_topology_parser();
    test_diagnose_combined();
    std::printf("card_link_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail;
}
