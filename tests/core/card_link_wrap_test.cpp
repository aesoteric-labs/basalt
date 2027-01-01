// tests/core/card_link_wrap_test.cpp - CPU unit tests for P2P roundtrip probe, error/timeout handling, and per-pair
// caching using ld --wrap (no GPU required).
#include "basalt/core/card_link.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>

namespace {

struct MockP2p {
    int current_dev = 0;
    bool can_peer[4][4] = {};
    int enable_calls = 0;
    int disable_calls = 0;
    int peer_memcpy_calls = 0;
    int fence_h2d_calls = 0;
    int corrupt_src = -1;
    int corrupt_dst = -1;
    size_t corrupt_size = 0;
    int stall_src = -1;
    int stall_dst = -1;
    bool next_event_stalls = false;
    std::map<cudaEvent_t, bool> stalled_events;
    int next_handle = 1;
} g_mock;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        g_fail = 1;
    }
}

}  // namespace

extern "C" {

cudaError_t __wrap_cudaGetDevice(int* dev) {
    if (dev) *dev = g_mock.current_dev;
    return cudaSuccess;
}

cudaError_t __wrap_cudaSetDevice(int dev) {
    g_mock.current_dev = dev;
    return cudaSuccess;
}

cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }

cudaError_t __wrap_cudaDeviceCanAccessPeer(int* can, int dev, int peer) {
    if (can) *can = (dev >= 0 && dev < 4 && peer >= 0 && peer < 4 && g_mock.can_peer[dev][peer]) ? 1 : 0;
    return cudaSuccess;
}

cudaError_t __wrap_cudaDeviceGetPCIBusId(char* buf, int len, int dev) {
    if (buf && len > 0) std::snprintf(buf, (size_t) len, "0000:0%d:00.0", dev + 1);
    return cudaSuccess;
}

cudaError_t __wrap_cudaDeviceEnablePeerAccess(int, unsigned int) {
    ++g_mock.enable_calls;
    return cudaSuccess;
}

cudaError_t __wrap_cudaDeviceDisablePeerAccess(int) {
    ++g_mock.disable_calls;
    return cudaSuccess;
}

cudaError_t __wrap_cudaMalloc(void** p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    *p = std::malloc(bytes ? bytes : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t __wrap_cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}

cudaError_t __wrap_cudaHostAlloc(void** p, size_t bytes, unsigned int) {
    if (!p) return cudaErrorInvalidValue;
    *p = std::malloc(bytes ? bytes : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t __wrap_cudaFreeHost(void* p) {
    std::free(p);
    return cudaSuccess;
}

cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* st, unsigned int) {
    if (st) *st = reinterpret_cast<cudaStream_t>((uintptr_t) (++g_mock.next_handle));
    return cudaSuccess;
}

cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }

cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int) {
    if (ev) *ev = reinterpret_cast<cudaEvent_t>((uintptr_t) (++g_mock.next_handle));
    return cudaSuccess;
}

cudaError_t __wrap_cudaEventDestroy(cudaEvent_t ev) {
    g_mock.stalled_events.erase(ev);
    return cudaSuccess;
}

cudaError_t __wrap_cudaEventRecord(cudaEvent_t ev, cudaStream_t) {
    if (g_mock.next_event_stalls) {
        g_mock.stalled_events[ev] = true;
        g_mock.next_event_stalls = false;
    }
    return cudaSuccess;
}

cudaError_t __wrap_cudaEventQuery(cudaEvent_t ev) {
    if (g_mock.stalled_events.count(ev) && g_mock.stalled_events[ev]) return cudaErrorNotReady;
    return cudaSuccess;
}

cudaError_t __wrap_cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* status) {
    if (status) *status = cudaStreamCaptureStatusNone;
    return cudaSuccess;
}

cudaError_t __wrap_cudaPointerGetAttributes(cudaPointerAttributes* attr, const void*) {
    if (attr) {
        *attr = cudaPointerAttributes{};
        attr->type = cudaMemoryTypeHost;
    }
    return cudaSuccess;
}

cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t) {
    if (kind == cudaMemcpyHostToDevice && n <= 64) ++g_mock.fence_h2d_calls;
    std::memcpy(dst, src, n);
    return cudaSuccess;
}

cudaError_t __wrap_cudaMemcpyPeerAsync(void* dst, int dst_dev, const void* src, int src_dev, size_t n, cudaStream_t) {
    ++g_mock.peer_memcpy_calls;
    std::memcpy(dst, src, n);
    if (src_dev == g_mock.corrupt_src && dst_dev == g_mock.corrupt_dst && n == g_mock.corrupt_size && n > 0) {
        static_cast<uint8_t*>(dst)[n - 1] ^= 0x55u;
    }
    if (src_dev == g_mock.stall_src && dst_dev == g_mock.stall_dst) {
        g_mock.next_event_stalls = true;
    }
    return cudaSuccess;
}

}  // extern "C"

int main() {
    using basalt::core::PeerAccessStatus;
    using basalt::core::enable_peer_access;
    using basalt::core::kP2pProbeLargeBytes;
    using basalt::core::kP2pProbeSmallBytes;
    using basalt::core::peer_access_status;
    using basalt::core::peer_access_verified;
    using basalt::core::probe_peer_pair;

    // 1. Pair without driver peer capability returns Disabled without probing.
    check(peer_access_status(0, 3) == PeerAccessStatus::Disabled && !peer_access_verified(0, 3),
          "uncapable pair (0,3) -> Disabled");
    check(g_mock.peer_memcpy_calls == 0 && g_mock.enable_calls == 0, "uncapable pair skips enable and P2P copies");

    // 2. Healthy pair (0,1) passes both 16B and 64KiB roundtrips (with D2H fences) and caches Verified.
    g_mock.can_peer[0][1] = true;
    const int fence_before = g_mock.fence_h2d_calls;
    check(peer_access_verified(0, 1) && peer_access_status(0, 1) == PeerAccessStatus::Verified,
          "healthy pair (0,1) passes probe and caches Verified");
    check(g_mock.peer_memcpy_calls == 2, "probe executes both 16B and 64KiB P2P copies");
    check(g_mock.fence_h2d_calls > fence_before, "probe issues PCIe RO=1 D2H tail fences during readback");
    check(peer_access_verified(0, 1), "cached healthy pair (0,1) returns true");
    check(g_mock.peer_memcpy_calls == 2, "cached pair performs zero additional P2P copies");

    // 3. Corrupted 64KiB payload on (1,0) fails probe, disables peer access, and caches Failed.
    g_mock.can_peer[1][0] = true;
    g_mock.corrupt_src = 1;
    g_mock.corrupt_dst = 0;
    g_mock.corrupt_size = kP2pProbeLargeBytes;
    const int disables_before = g_mock.disable_calls;
    check(!peer_access_verified(1, 0) && peer_access_status(1, 0) == PeerAccessStatus::Failed,
          "64KiB corruption on (1,0) fails probe and caches Failed");
    check(g_mock.disable_calls == disables_before + 1, "failed probe calls cudaDeviceDisablePeerAccess");
    const int copies_after_fail = g_mock.peer_memcpy_calls;
    check(!peer_access_verified(1, 0), "cached failed pair (1,0) stays false");
    check(g_mock.peer_memcpy_calls == copies_after_fail, "cached failed pair does not re-probe");

    // 4. Corrupted 16B payload on (2,0) fails on the first payload.
    g_mock.can_peer[2][0] = true;
    g_mock.corrupt_src = 2;
    g_mock.corrupt_dst = 0;
    g_mock.corrupt_size = kP2pProbeSmallBytes;
    const int copies_before_small = g_mock.peer_memcpy_calls;
    PeerAccessStatus small_st = PeerAccessStatus::Verified;
    check(!probe_peer_pair(2, 0, 50, &small_st) && small_st == PeerAccessStatus::Failed,
          "16B corruption on (2,0) fails probe with Failed status");
    check(g_mock.peer_memcpy_calls == copies_before_small + 1, "16B mismatch aborts before 64KiB payload");

    // 5. Stalled P2P transfer times out cleanly within timeout_ms without hanging and reports TimedOut.
    g_mock.corrupt_src = -1;
    g_mock.can_peer[0][2] = true;
    g_mock.stall_src = 0;
    g_mock.stall_dst = 2;
    PeerAccessStatus to_st = PeerAccessStatus::Verified;
    check(!probe_peer_pair(0, 2, 20, &to_st) && to_st == PeerAccessStatus::TimedOut,
          "stalled P2P transfer times out cleanly -> TimedOut");
    g_mock.stall_src = -1;

    // 6. enable_peer_access(2, tried) counts both driver-capable pairs (0,1) and (1,0) in tried,
    //    but only returns 1 verified pair (0,1) from cache.
    int tried = 0;
    const int enabled = enable_peer_access(2, tried);
    check(tried == 2 && enabled == 1, "enable_peer_access reports tried=2, verified=1");

    std::printf("card_link_wrap_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail;
}
