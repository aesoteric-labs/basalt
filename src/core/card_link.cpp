// src/core/card_link.cpp - see include/basalt/core/card_link.hpp.
#include "basalt/core/card_link.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pcie_d2h_fence.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

bool iequals_ascii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower((unsigned char) a[i]) != std::tolower((unsigned char) b[i])) return false;
    }
    return true;
}

bool is_hex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

// Matches a standard PCI BDF component: DDDD:BB:DD.F (4 hex, colon, 2 hex, colon, 2 hex, dot, 1 hex).
bool is_pci_bdf(std::string_view s) {
    if (s.size() != 12) return false;
    return is_hex(s[0]) && is_hex(s[1]) && is_hex(s[2]) && is_hex(s[3]) && s[4] == ':' &&
           is_hex(s[5]) && is_hex(s[6]) && s[7] == ':' && is_hex(s[8]) && is_hex(s[9]) &&
           s[10] == '.' && is_hex(s[11]);
}

// Matches a PCI root complex path component such as "pci0000:00" or "pci0000:80".
bool is_pci_root(std::string_view s) {
    if (s.size() != 10) return false;
    return s[0] == 'p' && s[1] == 'c' && s[2] == 'i' && is_hex(s[3]) && is_hex(s[4]) &&
           is_hex(s[5]) && is_hex(s[6]) && s[7] == ':' && is_hex(s[8]) && is_hex(s[9]);
}

struct ParsedPciPath {
    std::string root;
    std::vector<std::string> bridges;
    std::string leaf;
};

bool parse_pci_path(std::string_view path, ParsedPciPath& out) {
    out = ParsedPciPath{};
    size_t pos = 0;
    std::vector<std::string> bdfs;
    while (pos < path.size()) {
        const size_t slash = path.find('/', pos);
        const std::string_view seg = path.substr(pos, slash == std::string_view::npos ? path.size() - pos : slash - pos);
        pos = slash == std::string_view::npos ? path.size() : slash + 1;
        if (seg.empty()) continue;
        if (is_pci_root(seg)) {
            out.root.assign(seg.begin(), seg.end());
            for (char& c : out.root) c = (char) std::tolower((unsigned char) c);
        } else if (!out.root.empty() && is_pci_bdf(seg)) {
            std::string bdf(seg.begin(), seg.end());
            for (char& c : bdf) c = (char) std::tolower((unsigned char) c);
            bdfs.push_back(std::move(bdf));
        }
    }
    if (out.root.empty() || bdfs.empty()) return false;
    out.leaf = std::move(bdfs.back());
    bdfs.pop_back();
    out.bridges = std::move(bdfs);
    return true;
}

const char* iommu_label(IommuMode m) {
    switch (m) {
        case IommuMode::Off: return "IOMMU off";
        case IommuMode::Passthrough: return "IOMMU passthrough";
        case IommuMode::StrictDma: return "strict IOMMU DMA translation";
        default: return "IOMMU unknown";
    }
}

const char* relation_label(PcieLinkRelation r) {
    switch (r) {
        case PcieLinkRelation::SameSwitch: return "shared PCIe switch";
        case PcieLinkRelation::SameRootPort: return "shared PCIe root port";
        case PcieLinkRelation::SameRootComplex: return "separate root ports on one root complex";
        case PcieLinkRelation::CrossRootComplex: return "different root complexes";
        default: return "unknown PCIe link";
    }
}

bool is_no_device_error(cudaError_t e) {
    return e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver || e == cudaErrorStubLibrary;
}

bool wait_event_bounded(cudaEvent_t ev, int dev, int timeout_ms, bool& timed_out, cudaError_t& err_out) {
    timed_out = false;
    err_out = cudaSuccess;
    const OnDevice on(dev);
    const auto t0 = std::chrono::steady_clock::now();
    const auto limit = std::chrono::milliseconds(std::max(1, timeout_ms));
    for (int spin = 0;; ++spin) {
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) {
            (void) cudaGetLastError();
            err_out = q;
            return false;
        }
        if (std::chrono::steady_clock::now() - t0 >= limit) {
            timed_out = true;
            return false;
        }
        if (spin < 32) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::mutex g_p2p_mu;
std::map<std::pair<int, int>, PeerAccessStatus> g_p2p_cache;

}  // namespace

IommuMode parse_iommu_mode(std::string_view cmdline, std::string_view iommu_type, bool has_iommu_group) {
    const std::string_view ty = trim_ascii(iommu_type);
    if (!ty.empty()) {
        if (iequals_ascii(ty, "identity")) return IommuMode::Passthrough;
        if (iequals_ascii(ty, "DMA") || iequals_ascii(ty, "DMA-FQ")) return IommuMode::StrictDma;
    }

    bool saw_off = false;
    bool saw_on = false;
    bool saw_pt = false;
    bool pt_val = false;
    bool saw_strict_tlb = false;
    bool saw_force_isolation = false;
    size_t pos = 0;
    while (pos < cmdline.size()) {
        while (pos < cmdline.size() && (cmdline[pos] == ' ' || cmdline[pos] == '\t' || cmdline[pos] == '\r' || cmdline[pos] == '\n'))
            ++pos;
        if (pos >= cmdline.size()) break;
        size_t end = pos;
        while (end < cmdline.size() && cmdline[end] != ' ' && cmdline[end] != '\t' && cmdline[end] != '\r' && cmdline[end] != '\n')
            ++end;
        const std::string_view tok = cmdline.substr(pos, end - pos);
        pos = end;

        const size_t eq = tok.find('=');
        if (eq == std::string_view::npos) continue;
        const std::string_view k = tok.substr(0, eq);
        const std::string_view v = tok.substr(eq + 1);

        if (iequals_ascii(k, "iommu")) {
            if (iequals_ascii(v, "off")) { saw_off = true; saw_on = false; saw_pt = false; saw_strict_tlb = false; saw_force_isolation = false; }
            else if (iequals_ascii(v, "pt")) { saw_off = false; saw_pt = true; pt_val = true; }
            else if (iequals_ascii(v, "nopt")) { saw_off = false; saw_pt = true; pt_val = false; }
            else if (iequals_ascii(v, "strict")) { saw_off = false; saw_pt = true; pt_val = false; saw_strict_tlb = true; }
            else if (iequals_ascii(v, "force")) { saw_off = false; saw_on = true; }
        } else if (iequals_ascii(k, "iommu.passthrough")) {
            if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "y") || iequals_ascii(v, "on")) {
                saw_off = false;
                saw_pt = true;
                pt_val = true;
            } else if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "n") || iequals_ascii(v, "off")) {
                saw_off = false;
                saw_pt = true;
                pt_val = false;
            }
        } else if (iequals_ascii(k, "iommu.strict")) {
            if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "y") || iequals_ascii(v, "on")) {
                saw_off = false;
                saw_strict_tlb = true;
            } else if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "n") || iequals_ascii(v, "off")) {
                saw_strict_tlb = false;
            }
        } else if (iequals_ascii(k, "intel_iommu") || iequals_ascii(k, "amd_iommu")) {
            // Handle comma-separated options such as "intel_iommu=on,igfx_off" or "amd_iommu=on,force_isolation".
            size_t vp = 0;
            while (vp < v.size()) {
                const size_t comma = v.find(',', vp);
                const std::string_view part = v.substr(vp, comma == std::string_view::npos ? v.size() - vp : comma - vp);
                vp = comma == std::string_view::npos ? v.size() : comma + 1;
                if (iequals_ascii(part, "off")) { saw_off = true; saw_on = false; saw_force_isolation = false; }
                else if (iequals_ascii(part, "on")) { saw_off = false; saw_on = true; }
                else if (iequals_ascii(part, "force_isolation")) { saw_off = false; saw_on = true; saw_force_isolation = true; }
            }
        }
    }

    if (has_iommu_group) {
        if (saw_pt && pt_val && !saw_force_isolation) return IommuMode::Passthrough;
        return IommuMode::StrictDma;
    }
    if (saw_off) return IommuMode::Off;
    if (saw_force_isolation) return IommuMode::StrictDma;
    if (saw_pt) return pt_val ? IommuMode::Passthrough : IommuMode::StrictDma;
    if (saw_strict_tlb || saw_on) return IommuMode::StrictDma;
    return IommuMode::Unknown;
}

PcieLinkRelation parse_pcie_link_relation(std::string_view canonical_path_a, std::string_view canonical_path_b) {
    ParsedPciPath a, b;
    if (!parse_pci_path(canonical_path_a, a) || !parse_pci_path(canonical_path_b, b))
        return PcieLinkRelation::Unknown;
    if (a.root != b.root) return PcieLinkRelation::CrossRootComplex;
    size_t shared = 0;
    const size_t lim = std::min(a.bridges.size(), b.bridges.size());
    while (shared < lim && a.bridges[shared] == b.bridges[shared]) ++shared;
    if (shared >= 2) return PcieLinkRelation::SameSwitch;
    if (shared == 1) return PcieLinkRelation::SameRootPort;
    return PcieLinkRelation::SameRootComplex;
}

P2pTopologyDiag diagnose_p2p_topology(const platform::PciDeviceTopology& a, const platform::PciDeviceTopology& b,
                                      std::string_view cmdline) {
    P2pTopologyDiag out;
    const IommuMode ma = parse_iommu_mode(cmdline, a.iommu_type, !a.iommu_group.empty());
    const IommuMode mb = parse_iommu_mode(cmdline, b.iommu_type, !b.iommu_group.empty());
    if (ma == IommuMode::StrictDma || mb == IommuMode::StrictDma) out.iommu = IommuMode::StrictDma;
    else if (ma == IommuMode::Passthrough || mb == IommuMode::Passthrough) out.iommu = IommuMode::Passthrough;
    else if (ma == IommuMode::Off || mb == IommuMode::Off) out.iommu = IommuMode::Off;
    else out.iommu = IommuMode::Unknown;

    out.relation = (a.available && b.available) ? parse_pcie_link_relation(a.canonical_path, b.canonical_path)
                                                : PcieLinkRelation::Unknown;
    out.strict_iommu_risk = (out.iommu == IommuMode::StrictDma);
    out.summary = std::string(relation_label(out.relation)) + ", " + iommu_label(out.iommu);
    return out;
}

bool probe_peer_pair(int src, int dst, int timeout_ms, PeerAccessStatus* status_out) {
    auto finish = [&](PeerAccessStatus st) -> bool {
        if (status_out) *status_out = st;
        return st == PeerAccessStatus::Verified;
    };
    if (src < 0 || dst < 0 || src == dst) return finish(PeerAccessStatus::Disabled);

    int prev = -1;
    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
    if (!have_prev) (void) cudaGetLastError();
    struct RestoreDev {
        int dev;
        bool active;
        ~RestoreDev() {
            if (active) (void) cudaSetDevice(dev);
        }
    } restore{prev, have_prev};

    int can = 0;
    const cudaError_t can_err = cudaDeviceCanAccessPeer(&can, src, dst);
    if (can_err != cudaSuccess || !can) {
        (void) cudaGetLastError();
        return finish(PeerAccessStatus::Disabled);
    }

    char bus_src[32] = {};
    char bus_dst[32] = {};
    if (cudaDeviceGetPCIBusId(bus_src, (int) sizeof(bus_src), src) != cudaSuccess) {
        (void) cudaGetLastError();
        bus_src[0] = '\0';
    }
    if (cudaDeviceGetPCIBusId(bus_dst, (int) sizeof(bus_dst), dst) != cudaSuccess) {
        (void) cudaGetLastError();
        bus_dst[0] = '\0';
    }
    const P2pTopologyDiag diag = diagnose_p2p_topology(platform::pci_device_topology(bus_src),
                                                       platform::pci_device_topology(bus_dst),
                                                       platform::kernel_cmdline());

    if (cudaSetDevice(src) != cudaSuccess) {
        (void) cudaGetLastError();
        return finish(PeerAccessStatus::Disabled);
    }
    const cudaError_t en_err = cudaDeviceEnablePeerAccess(dst, 0);
    if (en_err != cudaSuccess && en_err != cudaErrorPeerAccessAlreadyEnabled) {
        (void) cudaGetLastError();
        if (!is_no_device_error(en_err)) {
            basalt::log::warn("basalt p2p",
                              "peer access GPU %d -> GPU %d refused by driver (%s; %s); falling back to host staging",
                              src, dst, cudaGetErrorString(en_err), diag.summary.c_str());
        }
        return finish(PeerAccessStatus::Disabled);
    }
    if (en_err == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();

    void* d_src = nullptr;
    void* d_dst = nullptr;
    uint8_t* h_tx = nullptr;
    uint8_t* h_rx = nullptr;
    cudaStream_t st_src = nullptr;
    cudaStream_t st_dst = nullptr;
    cudaEvent_t ev_p2p = nullptr;
    cudaEvent_t ev_dst = nullptr;

    bool ok = true;
    bool timed_out = false;
    bool src_in_flight = false;
    bool dst_in_flight = false;
    std::string reason;
    auto fail_cuda = [&](const char* step, cudaError_t e) {
        (void) cudaGetLastError();
        ok = false;
        if (!is_no_device_error(e)) reason = std::string(step) + ": " + cudaGetErrorString(e);
    };

    if (ok) {
        const OnDevice on(src);
        cudaError_t e = cudaMalloc(&d_src, kP2pProbeLargeBytes);
        if (e != cudaSuccess) fail_cuda("allocate source probe buffer", e);
        if (ok && (e = cudaStreamCreateWithFlags(&st_src, cudaStreamNonBlocking)) != cudaSuccess)
            fail_cuda("create source probe stream", e);
        if (ok && (e = cudaEventCreateWithFlags(&ev_p2p, cudaEventDisableTiming)) != cudaSuccess)
            fail_cuda("create P2P probe event", e);
    }
    if (ok) {
        const OnDevice on(dst);
        cudaError_t e = cudaMalloc(&d_dst, kP2pProbeLargeBytes);
        if (e != cudaSuccess) fail_cuda("allocate destination probe buffer", e);
        if (ok && (e = cudaStreamCreateWithFlags(&st_dst, cudaStreamNonBlocking)) != cudaSuccess)
            fail_cuda("create destination probe stream", e);
        if (ok && (e = cudaEventCreateWithFlags(&ev_dst, cudaEventDisableTiming)) != cudaSuccess)
            fail_cuda("create destination probe event", e);
    }
    if (ok) {
        cudaError_t e = cudaHostAlloc((void**) &h_tx, kP2pProbeLargeBytes, cudaHostAllocPortable);
        if (e != cudaSuccess) fail_cuda("allocate pinned TX buffer", e);
        if (ok && (e = cudaHostAlloc((void**) &h_rx, kP2pProbeLargeBytes, cudaHostAllocPortable)) != cudaSuccess)
            fail_cuda("allocate pinned RX buffer", e);
    }

    const size_t probe_sizes[] = {kP2pProbeSmallBytes, kP2pProbeLargeBytes};
    for (size_t sz : probe_sizes) {
        if (!ok) break;
        for (size_t i = 0; i < sz; ++i) {
            h_tx[i] = (uint8_t) ((i * 131u + 0x5Au + (unsigned) src * 17u + (unsigned) dst * 31u + (unsigned) sz) & 0xFFu);
            h_rx[i] = (uint8_t) (~h_tx[i]);
        }

        // Seed destination VRAM with the inverted sentinel so stale memory can never pass the comparison.
        {
            const OnDevice on(dst);
            cudaError_t e = cudaMemcpyAsync(d_dst, h_rx, sz, cudaMemcpyHostToDevice, st_dst);
            if (e == cudaSuccess) {
                dst_in_flight = true;
                e = cudaEventRecord(ev_dst, st_dst);
            }
            if (e != cudaSuccess) {
                fail_cuda("seed destination buffer", e);
                break;
            }
            cudaError_t wait_err = cudaSuccess;
            if (!wait_event_bounded(ev_dst, dst, timeout_ms, timed_out, wait_err)) {
                ok = false;
                reason = timed_out ? "timed out seeding destination probe buffer"
                                   : std::string("seed wait failed: ") + cudaGetErrorString(wait_err);
                break;
            }
            dst_in_flight = false;
        }

        // Copy pattern into source VRAM and transfer directly over P2P to destination VRAM.
        {
            const OnDevice on(src);
            cudaError_t e = cudaMemcpyAsync(d_src, h_tx, sz, cudaMemcpyHostToDevice, st_src);
            if (e == cudaSuccess) {
                src_in_flight = true;
                e = cudaMemcpyPeerAsync(d_dst, dst, d_src, src, sz, st_src);
            }
            if (e == cudaSuccess) e = cudaEventRecord(ev_p2p, st_src);
            if (e != cudaSuccess) {
                fail_cuda("P2P transfer", e);
                break;
            }
            cudaError_t wait_err = cudaSuccess;
            if (!wait_event_bounded(ev_p2p, src, timeout_ms, timed_out, wait_err)) {
                ok = false;
                reason = timed_out ? ("P2P transfer timed out after " + std::to_string(timeout_ms) + " ms on " +
                                      std::to_string(sz) + "-byte payload")
                                   : std::string("P2P transfer error: ") + cudaGetErrorString(wait_err);
                break;
            }
            src_in_flight = false;
        }

        // Read destination VRAM back to host (with PCIe RO=1 D2H tail fence) and verify bit-for-bit equality.
        {
            const OnDevice on(dst);
            cudaError_t e = cudaMemcpyAsync(h_rx, d_dst, sz, cudaMemcpyDeviceToHost, st_dst);
            if (e == cudaSuccess) {
                dst_in_flight = true;
                e = flush_d2h_tail(h_rx, sz, st_dst);
            }
            if (e == cudaSuccess) e = cudaEventRecord(ev_dst, st_dst);
            if (e != cudaSuccess) {
                fail_cuda("read back destination buffer", e);
                break;
            }
            cudaError_t wait_err = cudaSuccess;
            if (!wait_event_bounded(ev_dst, dst, timeout_ms, timed_out, wait_err)) {
                ok = false;
                reason = timed_out ? "timed out reading back destination probe buffer"
                                   : std::string("readback wait failed: ") + cudaGetErrorString(wait_err);
                break;
            }
            dst_in_flight = false;
        }

        if (std::memcmp(h_rx, h_tx, sz) != 0) {
            size_t first_bad = 0;
            while (first_bad < sz && h_rx[first_bad] == h_tx[first_bad]) ++first_bad;
            ok = false;
            reason = "data mismatch on " + std::to_string(sz) + "-byte payload at byte " + std::to_string(first_bad);
            break;
        }
    }

    // Before freeing host/device buffers on a non-timeout error path, drain any async copy still in flight on
    // st_src / st_dst with a bounded wait so we never unpin active DMA memory.
    const int drain_ms = std::min(std::max(1, timeout_ms), 500);
    auto drain_stream = [&](cudaStream_t st, cudaEvent_t ev, int dev, bool& in_flight) {
        if (timed_out || !in_flight || !st || !ev) return;
        const OnDevice on(dev);
        if (cudaEventRecord(ev, st) != cudaSuccess) {
            (void) cudaGetLastError();
            timed_out = true;
            return;
        }
        bool drain_to = false;
        cudaError_t drain_err = cudaSuccess;
        if (!wait_event_bounded(ev, dev, drain_ms, drain_to, drain_err)) {
            timed_out = true;
            return;
        }
        in_flight = false;
    };
    if (!timed_out && !ok) {
        drain_stream(st_src, ev_p2p, src, src_in_flight);
        drain_stream(st_dst, ev_dst, dst, dst_in_flight);
    }

    // Avoid freeing device buffers or streams that a wedged DMA transfer may still be touching after a timeout.
    if (!timed_out) {
        {
            const OnDevice on(src);
            if (ev_p2p) (void) cudaEventDestroy(ev_p2p);
            if (st_src) (void) cudaStreamDestroy(st_src);
            if (d_src) (void) cudaFree(d_src);
        }
        {
            const OnDevice on(dst);
            if (ev_dst) (void) cudaEventDestroy(ev_dst);
            if (st_dst) (void) cudaStreamDestroy(st_dst);
            if (d_dst) (void) cudaFree(d_dst);
        }
        if (h_tx) (void) cudaFreeHost(h_tx);
        if (h_rx) (void) cudaFreeHost(h_rx);
    }

    if (!ok) {
        if (!timed_out) {
            const OnDevice on(src);
            (void) cudaDeviceDisablePeerAccess(dst);
            (void) cudaGetLastError();
        }
        if (!reason.empty()) {
            const char* hint = diag.strict_iommu_risk ? " (consider booting with iommu=pt)" : "";
            basalt::log::warn("basalt p2p",
                              "disabled peer access GPU %d -> GPU %d after probe failure (%s; %s)%s; "
                              "using host-staged copies instead",
                              src, dst, reason.c_str(), diag.summary.c_str(), hint);
        }
        return finish(timed_out ? PeerAccessStatus::TimedOut : PeerAccessStatus::Failed);
    }
    return finish(PeerAccessStatus::Verified);
}

PeerAccessStatus peer_access_status(int src, int dst) {
    if (src < 0 || dst < 0 || src == dst) return PeerAccessStatus::Disabled;
    std::lock_guard<std::mutex> lk(g_p2p_mu);
    const std::pair<int, int> key{src, dst};
    if (const auto it = g_p2p_cache.find(key); it != g_p2p_cache.end()) return it->second;
    PeerAccessStatus st = PeerAccessStatus::Disabled;
    (void) probe_peer_pair(src, dst, kP2pProbeTimeoutMs, &st);
    g_p2p_cache.emplace(key, st);
    return st;
}

bool peer_access_verified(int src, int dst) {
    return peer_access_status(src, dst) == PeerAccessStatus::Verified;
}

int enable_peer_access(int n, int& tried) {
    int pairs = 0;
    tried = 0;
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
            int can = 0;
            if (a == b || cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess || !can) {
                (void) cudaGetLastError();
                continue;
            }
            ++tried;
            if (peer_access_verified(a, b)) ++pairs;
        }
    return pairs;
}

// A single timed burst can read a link that is still in a low-power state, or sharing DMA, far too low.  Such a disturbance
// only ever slows a copy: nothing makes a correctly timed copy faster than the link carries.  So 1 GiB is copied as four
// bursts of 256 MiB, timed one by one, and the fastest is the link's figure.  One round is not enough on a link that is
// still stepping up from a low-power state: at the low speed a whole round is over before the link reaches its top speed,
// and the low figure then sizes the whole session.  Rounds repeat while a round's
// best moves by more than a tenth either way (rising: still stepping up; falling: a disturbed copy). A plateau counts
// only after a second of rounds: a link resting at its low speed looks flat for the first rounds, and 16 rounds cap the cost.
double probe_h2d_gbps(std::string* samples) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kBursts = 4;
    constexpr int kMaxRounds = 16;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (cudaMalloc(&d, kBytes) != cudaSuccess) {
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    float ms[kBursts] = {};
    // the bursts run back to back on the stream, an event between each two
    cudaEvent_t ev[kBursts + 1];
    int n_ev = 0;
    while (n_ev <= kBursts && cudaEventCreate(&ev[n_ev]) == cudaSuccess) ++n_ev;
    bool ok = n_ev == kBursts + 1;
    bool queued = false;
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    const auto probe_t0 = std::chrono::steady_clock::now();
    for (int round = 0; round < kMaxRounds && ok; ++round) {
        if (round == 0) {
            // warmup: context up, copy engine primed
            if (cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                queued = true;
            } else {
                ok = false;
            }
        }
        if (ok) ok = cudaEventRecord(ev[0]) == cudaSuccess;
        for (int b = 0; b < kBursts && ok; ++b) {
            ok = cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaEventRecord(ev[b + 1]) == cudaSuccess;
        }
        if (ok) ok = cudaEventSynchronize(ev[kBursts]) == cudaSuccess;
        double round_best = -1.0;
        std::string round_samples;
        for (int b = 0; b < kBursts && ok; ++b) {
            ok = cudaEventElapsedTime(&ms[b], ev[b], ev[b + 1]) == cudaSuccess;
            if (!ok) break;
            const double s = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
            if (s < 0.0) continue;
            round_best = std::max(round_best, s);
            char buf[32];
            std::snprintf(buf, sizeof(buf), " %.1f", s);
            round_samples += buf;
        }
        if (!ok || round_best < 0.0) { ok = false; break; }   // a failed or unread round fails the probe
        if (samples != nullptr) {
            if (samples->empty()) *samples += round_samples.substr(1);
            else { *samples += " |"; *samples += round_samples; }
        }
        const double before = bw;
        bw = std::max(bw, round_best);
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - probe_t0).count();
        if (before > 0.0 && round_best >= before * 0.90 && round_best <= before * 1.10 && elapsed_s >= 1.0) break;   // stable for a second of rounds: the link has stopped moving
    }
    if (queued && !ok) (void) cudaStreamSynchronize(nullptr);
    for (int i = 0; i < n_ev; ++i) cudaEventDestroy(ev[i]);
    if (!ok) (void) cudaGetLastError();
    cudaFree(d);
    cudaFreeHost(h);
    return ok ? bw : -1.0;
}

uint64_t card_free_bytes(int device) {
    const OnDevice on(device);
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return free_b;
}

}  // namespace basalt::core
