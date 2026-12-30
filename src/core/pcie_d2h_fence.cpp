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
#include <cstdlib>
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
std::mutex g_scratch_mu;
std::unordered_map<int, void*> g_scratch_extra;
std::atomic<bool> g_alloc_warned{false};

void* allocate_scratch_on_current_device(int dev) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, kPcieD2hFenceBytes);
    if (e != cudaSuccess || p == nullptr) {
        (void) cudaGetLastError();
        if (!g_alloc_warned.exchange(true, std::memory_order_relaxed)) {
            basalt::log::warn("basalt pcie", "failed to allocate %zu-byte D2H fence scratch on device %d (%s)",
                              kPcieD2hFenceBytes, dev, cudaGetErrorString(e));
        }
        return nullptr;
    }
    return p;
}

void* scratch_for_current_device(int dev) {
    if (dev < 0) return nullptr;
    if (dev < kMaxStaticDevices) {
        if (void* p = g_scratch_fast[(size_t) dev].load(std::memory_order_acquire); p != nullptr) return p;
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    if (dev < kMaxStaticDevices) {
        if (void* p = g_scratch_fast[(size_t) dev].load(std::memory_order_relaxed); p != nullptr) return p;
        void* p = allocate_scratch_on_current_device(dev);
        if (p != nullptr) g_scratch_fast[(size_t) dev].store(p, std::memory_order_release);
        return p;
    }
    if (auto it = g_scratch_extra.find(dev); it != g_scratch_extra.end()) return it->second;
    void* p = allocate_scratch_on_current_device(dev);
    if (p != nullptr) g_scratch_extra.emplace(dev, p);
    return p;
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
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return cudaSuccess;
        }
    }
    if (dev < 0) return cudaSuccess;
    const OnDevice on(dev);
    (void) scratch_for_current_device(dev);
    return cudaSuccess;
}

cudaError_t flush_d2h_tail(const void* pinned_host_buf, size_t bytes, cudaStream_t stream) {
    if (!pcie_d2h_fence_enabled() || pinned_host_buf == nullptr || bytes == 0) return cudaSuccess;

    // Never emit cudaMemcpyAsync while capturing a CUDA graph (whole-stage graphs forbid CE H2D/D2H nodes).
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return cudaSuccess;
    }
    if (cap != cudaStreamCaptureStatusNone) return cudaSuccess;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return cudaSuccess;
    }
    void* const scratch = scratch_for_current_device(dev);
    if (scratch == nullptr) return cudaSuccess;

    const size_t n = std::min<size_t>(bytes, kPcieD2hFenceBytes);
    return cudaMemcpyAsync(scratch, pinned_host_buf, n, cudaMemcpyHostToDevice, stream);
}

}  // namespace basalt::core
