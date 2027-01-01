// src/core/pcie_d2h_fence.cpp - see include/basalt/core/pcie_d2h_fence.hpp.
#include "basalt/core/pcie_d2h_fence.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>

namespace basalt::core {
namespace {

constexpr int kMaxStaticDevices = 64;
constexpr std::string_view kRelaxedOrderingKey = "EnablePCIERelaxedOrderingMode";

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

std::array<std::atomic<void*>, kMaxStaticDevices> g_scratch_fast{};
std::atomic<void*> g_host_fence{nullptr};
std::mutex g_scratch_mu;
std::unordered_map<int, void*> g_scratch_extra;
std::atomic<bool> g_alloc_warned{false};

bool is_no_device_error(cudaError_t e) {
    return e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver || e == cudaErrorStubLibrary;
}

cudaError_t allocate_scratch_on_current_device(int dev, void*& out) {
    out = nullptr;
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, kPcieD2hFenceBytes);
    if (e != cudaSuccess || p == nullptr) {
        (void) cudaGetLastError();
        if (!is_no_device_error(e) && !g_alloc_warned.exchange(true, std::memory_order_relaxed)) {
            basalt::log::warn("basalt pcie", "failed to allocate %zu-byte D2H fence scratch on device %d (%s)",
                              kPcieD2hFenceBytes, dev, cudaGetErrorString(e));
        }
        return e != cudaSuccess ? e : cudaErrorMemoryAllocation;
    }
    out = p;
    return cudaSuccess;
}

cudaError_t scratch_for_current_device(int dev, void*& out) {
    out = nullptr;
    if (dev < 0) return cudaErrorInvalidDevice;
    if (dev < kMaxStaticDevices) {
        if (void* p = g_scratch_fast[(size_t) dev].load(std::memory_order_acquire); p != nullptr) {
            out = p;
            return cudaSuccess;
        }
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    if (dev < kMaxStaticDevices) {
        if (void* p = g_scratch_fast[(size_t) dev].load(std::memory_order_relaxed); p != nullptr) {
            out = p;
            return cudaSuccess;
        }
        void* p = nullptr;
        const cudaError_t e = allocate_scratch_on_current_device(dev, p);
        if (e != cudaSuccess) return e;
        g_scratch_fast[(size_t) dev].store(p, std::memory_order_release);
        out = p;
        return cudaSuccess;
    }
    if (auto it = g_scratch_extra.find(dev); it != g_scratch_extra.end()) {
        out = it->second;
        return cudaSuccess;
    }
    void* p = nullptr;
    const cudaError_t e = allocate_scratch_on_current_device(dev, p);
    if (e != cudaSuccess) return e;
    g_scratch_extra.emplace(dev, p);
    out = p;
    return cudaSuccess;
}

cudaError_t pinned_host_fence_word(void*& out) {
    out = nullptr;
    if (void* p = g_host_fence.load(std::memory_order_acquire); p != nullptr) {
        out = p;
        return cudaSuccess;
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    if (void* p = g_host_fence.load(std::memory_order_relaxed); p != nullptr) {
        out = p;
        return cudaSuccess;
    }
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, kPcieD2hFenceBytes, cudaHostAllocPortable);
    if (e != cudaSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return e != cudaSuccess ? e : cudaErrorMemoryAllocation;
    }
    std::memset(p, 0, kPcieD2hFenceBytes);
    g_host_fence.store(p, std::memory_order_release);
    out = p;
    return cudaSuccess;
}

bool is_pinned_host_ptr(const void* p) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost;
}

}  // namespace

std::optional<bool> parse_pcie_relaxed_ordering_params(std::string_view text) {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        const std::string_view line = trim_ascii(text.substr(pos, nl - pos));
        pos = nl < text.size() ? nl + 1 : text.size();

        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string_view key = trim_ascii(line.substr(0, colon));
        if (key != kRelaxedOrderingKey) continue;

        const std::string_view val_sv = trim_ascii(line.substr(colon + 1));
        if (val_sv.empty()) return true;   // fail-safe on malformed line
        const std::string val_str(val_sv);
        char* end = nullptr;
        errno = 0;
        const long long parsed = std::strtoll(val_str.c_str(), &end, 0);
        if (errno != 0 || end == val_str.c_str() || *end != '\0') return true;   // fail-safe on malformed value
        return parsed != 0;
    }
    return std::nullopt;
}

std::optional<bool> parse_pcie_d2h_fence_env(const char* env_value) {
    if (env_value == nullptr) return std::nullopt;
    const std::string_view v = trim_ascii(env_value);
    if (v.empty()) return std::nullopt;
    if (v == "0" || iequals_ascii(v, "false") || iequals_ascii(v, "off") || iequals_ascii(v, "no")) return false;
    if (v == "1" || iequals_ascii(v, "true") || iequals_ascii(v, "on") || iequals_ascii(v, "yes")) return true;
    return std::nullopt;
}

bool detect_pcie_d2h_fence(const char* params_path, const char* env_override, bool is_linux) {
    if (const std::optional<bool> ov = parse_pcie_d2h_fence_env(env_override); ov.has_value()) return *ov;
    if (!is_linux) return false;
    if (params_path == nullptr || params_path[0] == '\0') return true;   // fail-safe on Linux
    std::ifstream in(params_path);
    if (!in.is_open()) return true;   // fail-safe when /proc/driver/nvidia/params is unreadable in containers
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) return true;
    const std::optional<bool> parsed = parse_pcie_relaxed_ordering_params(ss.str());
    return parsed.value_or(false);
}

bool pcie_d2h_fence_enabled() {
    static const bool enabled = [] {
        const std::string path = basalt::platform::nvidia_driver_params_path();
        return detect_pcie_d2h_fence(path.c_str(), std::getenv(kPcieD2hFenceEnvVar), !path.empty());
    }();
    return enabled;
}

cudaError_t warm_pcie_d2h_fence(int device) {
    if (!pcie_d2h_fence_enabled()) return cudaSuccess;
    int dev = device;
    if (dev < 0) {
        const cudaError_t ge = cudaGetDevice(&dev);
        if (ge != cudaSuccess) {
            (void) cudaGetLastError();
            return is_no_device_error(ge) ? cudaSuccess : ge;
        }
    }
    if (dev < 0) return cudaErrorInvalidDevice;
    const OnDevice on(dev);
    void* scratch = nullptr;
    const cudaError_t se = scratch_for_current_device(dev, scratch);
    if (se != cudaSuccess) return is_no_device_error(se) ? cudaSuccess : se;
    void* host_word = nullptr;
    const cudaError_t he = pinned_host_fence_word(host_word);
    if (he != cudaSuccess) return is_no_device_error(he) ? cudaSuccess : he;
    return cudaSuccess;
}

cudaError_t flush_d2h_tail(const void* pinned_host_buf, size_t bytes, cudaStream_t stream) {
    if (!pcie_d2h_fence_enabled() || pinned_host_buf == nullptr || bytes == 0) return cudaSuccess;

    // Never emit cudaMemcpyAsync while capturing a CUDA graph (whole-stage graphs forbid CE H2D/D2H nodes).
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap);
    if (cap_err != cudaSuccess) {
        (void) cudaGetLastError();
        return is_no_device_error(cap_err) ? cudaSuccess : cap_err;
    }
    if (cap != cudaStreamCaptureStatusNone) return cudaSuccess;

    int dev = -1;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return is_no_device_error(dev_err) ? cudaSuccess : (dev_err != cudaSuccess ? dev_err : cudaErrorInvalidDevice);
    }
    void* scratch = nullptr;
    const cudaError_t se = scratch_for_current_device(dev, scratch);
    if (se != cudaSuccess) return is_no_device_error(se) ? cudaSuccess : se;

    // H2D from pageable memory would synchronously block the host thread until prior stream work finishes.
    // When the caller's host buffer fell back to pageable memory (e.g. budget-bounded RAM spans), read from our
    // 64-byte pinned host fence word instead so the non-posted PCIe read stays strictly asynchronous.
    const void* src = pinned_host_buf;
    size_t n = std::min<size_t>(bytes, kPcieD2hFenceBytes);
    if (!is_pinned_host_ptr(pinned_host_buf)) {
        void* host_word = nullptr;
        const cudaError_t he = pinned_host_fence_word(host_word);
        if (he != cudaSuccess) return is_no_device_error(he) ? cudaSuccess : he;
        src = host_word;
        n = kPcieD2hFenceBytes;
    }
    return cudaMemcpyAsync(scratch, src, n, cudaMemcpyHostToDevice, stream);
}

cudaError_t flush_d2h_tails_batch(const D2hFenceSpan* spans, size_t count, cudaStream_t stream) {
    if (!pcie_d2h_fence_enabled() || spans == nullptr || count == 0) return cudaSuccess;

    size_t last_valid = count;
    for (size_t i = count; i > 0; --i) {
        if (spans[i - 1].host_buf != nullptr && spans[i - 1].bytes > 0) {
            last_valid = i - 1;
            break;
        }
    }
    if (last_valid == count) return cudaSuccess;

    // Never emit cudaMemcpyAsync while capturing a CUDA graph (whole-stage graphs forbid CE H2D/D2H nodes).
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap);
    if (cap_err != cudaSuccess) {
        (void) cudaGetLastError();
        return is_no_device_error(cap_err) ? cudaSuccess : cap_err;
    }
    if (cap != cudaStreamCaptureStatusNone) return cudaSuccess;

    int dev = -1;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return is_no_device_error(dev_err) ? cudaSuccess : (dev_err != cudaSuccess ? dev_err : cudaErrorInvalidDevice);
    }
    void* scratch = nullptr;
    const cudaError_t se = scratch_for_current_device(dev, scratch);
    if (se != cudaSuccess) return is_no_device_error(se) ? cudaSuccess : se;

    // Coalesce the entire D2H batch into one non-posted H2D read from the tail bytes of the last pinned span
    // (avoiding a blocking host-synchronizing H2D if a span fell back to pageable memory).
    const void* src = nullptr;
    size_t n = 0;
    for (size_t i = last_valid + 1; i > 0; --i) {
        const D2hFenceSpan& s = spans[i - 1];
        if (s.host_buf == nullptr || s.bytes == 0) continue;
        if (is_pinned_host_ptr(s.host_buf)) {
            n = std::min<size_t>(s.bytes, kPcieD2hFenceBytes);
            src = static_cast<const uint8_t*>(s.host_buf) + (s.bytes - n);
            break;
        }
    }
    if (src == nullptr) {
        void* host_word = nullptr;
        const cudaError_t he = pinned_host_fence_word(host_word);
        if (he != cudaSuccess) return is_no_device_error(he) ? cudaSuccess : he;
        src = host_word;
        n = kPcieD2hFenceBytes;
    }
    return cudaMemcpyAsync(scratch, src, n, cudaMemcpyHostToDevice, stream);
}

}  // namespace basalt::core
