// tests/core/pcie_d2h_fence_wrap_test.cpp - CPU unit tests for flush_d2h_tail & warm_pcie_d2h_fence using ld --wrap
// to exercise capture skip, pinned vs pageable H2D routing, eager warm-up, and CUDA error propagation without a GPU.
#include "basalt/core/pcie_d2h_fence.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>

namespace {

struct MockCuda {
    int current_dev = 0;
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    cudaError_t capture_err = cudaSuccess;
    cudaError_t malloc_err = cudaSuccess;
    cudaError_t host_alloc_err = cudaSuccess;
    cudaError_t memcpy_err = cudaSuccess;
    bool ptr_is_pinned = true;
    const void* pageable_ptr = nullptr;

    int malloc_calls = 0;
    int host_alloc_calls = 0;
    int memcpy_calls = 0;
    void* last_dst = nullptr;
    const void* last_src = nullptr;
    size_t last_bytes = 0;
    cudaMemcpyKind last_kind = cudaMemcpyDefault;
    cudaStream_t last_stream = nullptr;

    uint64_t fake_dev_buf[16]{};
    uint64_t fake_host_word[8]{};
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

cudaError_t __wrap_cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* status) {
    if (status) *status = g_mock.capture_status;
    return g_mock.capture_err;
}

cudaError_t __wrap_cudaMalloc(void** p, size_t) {
    ++g_mock.malloc_calls;
    if (g_mock.malloc_err != cudaSuccess) {
        if (p) *p = nullptr;
        return g_mock.malloc_err;
    }
    if (p) *p = &g_mock.fake_dev_buf[g_mock.current_dev & 15];
    return cudaSuccess;
}

cudaError_t __wrap_cudaHostAlloc(void** p, size_t, unsigned int) {
    ++g_mock.host_alloc_calls;
    if (g_mock.host_alloc_err != cudaSuccess) {
        if (p) *p = nullptr;
        return g_mock.host_alloc_err;
    }
    if (p) *p = g_mock.fake_host_word;
    return cudaSuccess;
}

cudaError_t __wrap_cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr) {
    if (attr) {
        *attr = cudaPointerAttributes{};
        const bool pinned = g_mock.ptr_is_pinned && (ptr != g_mock.pageable_ptr);
        attr->type = pinned ? cudaMemoryTypeHost : cudaMemoryTypeUnregistered;
    }
    return cudaSuccess;
}

cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t stream) {
    ++g_mock.memcpy_calls;
    g_mock.last_dst = dst;
    g_mock.last_src = src;
    g_mock.last_bytes = n;
    g_mock.last_kind = kind;
    g_mock.last_stream = stream;
    return g_mock.memcpy_err;
}

}  // extern "C"

int main() {
    using basalt::core::flush_d2h_tail;
    using basalt::core::kPcieD2hFenceBytes;
    using basalt::core::pcie_d2h_fence_enabled;
    using basalt::core::warm_pcie_d2h_fence;

    // Test is registered with BASALT_PCIE_D2H_FENCE=1 in CTest.
    check(pcie_d2h_fence_enabled(), "BASALT_PCIE_D2H_FENCE=1 enables fence");

    alignas(64) uint8_t host_buf[256]{};
    const auto fake_stream = reinterpret_cast<cudaStream_t>(0x1234);

    // 1. Active CUDA graph capture MUST NOT emit cudaMemcpyAsync (or allocate scratch).
    g_mock.capture_status = cudaStreamCaptureStatusActive;
    check(flush_d2h_tail(host_buf, sizeof(host_buf), fake_stream) == cudaSuccess,
          "active capture returns cudaSuccess");
    check(g_mock.memcpy_calls == 0 && g_mock.malloc_calls == 0,
          "active capture emits zero cudaMemcpyAsync and zero cudaMalloc");

    // 2. No-device environment (cudaErrorNoDevice) is a safe no-op.
    g_mock.capture_status = cudaStreamCaptureStatusNone;
    g_mock.capture_err = cudaErrorNoDevice;
    check(flush_d2h_tail(host_buf, sizeof(host_buf), fake_stream) == cudaSuccess,
          "cudaErrorNoDevice capture probe returns cudaSuccess");
    check(g_mock.memcpy_calls == 0, "no-device emits zero cudaMemcpyAsync");
    g_mock.capture_err = cudaSuccess;

    // 3. cudaMalloc failure on real GPU propagates error (never silently swallowed).
    g_mock.current_dev = 0;
    g_mock.malloc_err = cudaErrorMemoryAllocation;
    check(warm_pcie_d2h_fence(0) == cudaErrorMemoryAllocation, "warm propagates cudaMalloc error");
    check(flush_d2h_tail(host_buf, sizeof(host_buf), fake_stream) == cudaErrorMemoryAllocation,
          "flush_d2h_tail propagates cudaMalloc error");
    g_mock.malloc_err = cudaSuccess;

    // 4. Eager warm-up allocates device scratch and pinned host fence word once.
    const int prev_mallocs = g_mock.malloc_calls;
    const int prev_host_allocs = g_mock.host_alloc_calls;
    check(warm_pcie_d2h_fence(0) == cudaSuccess, "warm_pcie_d2h_fence(0) succeeds");
    check(g_mock.malloc_calls == prev_mallocs + 1 && g_mock.host_alloc_calls == prev_host_allocs + 1,
          "warm allocates scratch and pinned host word once");
    check(warm_pcie_d2h_fence(0) == cudaSuccess, "second warm_pcie_d2h_fence(0) is cached");
    check(g_mock.malloc_calls == prev_mallocs + 1 && g_mock.host_alloc_calls == prev_host_allocs + 1,
          "second warm does not re-allocate");

    // 5. Pinned host buffer issues async <=64B H2D directly from caller buffer with zero lazy allocations.
    g_mock.ptr_is_pinned = true;
    check(flush_d2h_tail(host_buf, 256, fake_stream) == cudaSuccess, "pinned 256B fence succeeds");
    check(g_mock.memcpy_calls == 1, "pinned fence issues 1 cudaMemcpyAsync");
    check(g_mock.last_src == host_buf && g_mock.last_bytes == kPcieD2hFenceBytes &&
              g_mock.last_kind == cudaMemcpyHostToDevice && g_mock.last_stream == fake_stream,
          "pinned fence copies 64B H2D from caller buffer on same stream");
    check(g_mock.malloc_calls == prev_mallocs + 1, "hot-path fence performs zero lazy cudaMalloc after warm");

    // Small buffer (< 64B) clamps copy length to `bytes`.
    check(flush_d2h_tail(host_buf, 16, fake_stream) == cudaSuccess, "pinned 16B fence succeeds");
    check(g_mock.last_bytes == 16 && g_mock.last_src == host_buf, "16B buffer clamps H2D length to 16");

    // 6. Pageable host buffer routes H2D through pre-allocated pinned host word (never blocks host thread).
    g_mock.ptr_is_pinned = false;
    check(flush_d2h_tail(host_buf, 256, fake_stream) == cudaSuccess, "pageable 256B fence succeeds");
    check(g_mock.last_src == g_mock.fake_host_word && g_mock.last_bytes == kPcieD2hFenceBytes &&
              g_mock.last_kind == cudaMemcpyHostToDevice,
          "pageable buffer uses pinned host fence word instead of blocking H2D");

    // 7. cudaMemcpyAsync error propagates.
    g_mock.ptr_is_pinned = true;
    g_mock.memcpy_err = cudaErrorInvalidValue;
    check(flush_d2h_tail(host_buf, 64, fake_stream) == cudaErrorInvalidValue, "cudaMemcpyAsync error propagates");
    g_mock.memcpy_err = cudaSuccess;

    // 8. Batched D2H fence tests: empty, single, multi-buffer coalescing, unaligned/small, mixed pinned/pageable, capture.
    using basalt::core::D2hFenceSpan;
    using basalt::core::flush_d2h_tails_batch;
    alignas(64) uint8_t buf_a[256]{};
    alignas(64) uint8_t buf_b[128]{};
    alignas(64) uint8_t buf_c[19]{};

    int calls_before = g_mock.memcpy_calls;
    check(flush_d2h_tails_batch(nullptr, 0, fake_stream) == cudaSuccess, "batch(nullptr, 0) -> cudaSuccess");
    const D2hFenceSpan all_empty[] = {{nullptr, 64}, {buf_a, 0}};
    check(flush_d2h_tails_batch(all_empty, 2, fake_stream) == cudaSuccess, "batch(all empty) -> cudaSuccess");
    check(g_mock.memcpy_calls == calls_before, "empty batch emits zero cudaMemcpyAsync");

    // Single large pinned buffer reads the trailing 64 bytes.
    const D2hFenceSpan single_large[] = {{buf_a, sizeof(buf_a)}};
    check(flush_d2h_tails_batch(single_large, 1, fake_stream) == cudaSuccess, "batch(single 256B) succeeds");
    check(g_mock.memcpy_calls == calls_before + 1 && g_mock.last_src == buf_a + sizeof(buf_a) - kPcieD2hFenceBytes &&
              g_mock.last_bytes == kPcieD2hFenceBytes && g_mock.last_kind == cudaMemcpyHostToDevice &&
              g_mock.last_stream == fake_stream,
          "batch(single 256B) issues 1 64B H2D from buffer tail");

    // Multi-buffer batch coalesces N transfers into 1 H2D from the last non-empty pinned span's tail.
    calls_before = g_mock.memcpy_calls;
    const D2hFenceSpan multi[] = {{buf_a, sizeof(buf_a)}, {buf_b, sizeof(buf_b)}, {nullptr, 0}};
    check(flush_d2h_tails_batch(multi, 3, fake_stream) == cudaSuccess, "batch(multi) succeeds");
    check(g_mock.memcpy_calls == calls_before + 1 && g_mock.last_src == buf_b + sizeof(buf_b) - kPcieD2hFenceBytes &&
              g_mock.last_bytes == kPcieD2hFenceBytes,
          "batch(multi) coalesces into 1 H2D reading last non-empty span tail");

    // Small and unaligned trailing buffer (odd offset + 7 bytes < 64B).
    calls_before = g_mock.memcpy_calls;
    const D2hFenceSpan unaligned_small[] = {{buf_a, sizeof(buf_a)}, {buf_c + 3, 7}};
    check(flush_d2h_tails_batch(unaligned_small, 2, fake_stream) == cudaSuccess, "batch(unaligned 7B) succeeds");
    check(g_mock.memcpy_calls == calls_before + 1 && g_mock.last_src == buf_c + 3 && g_mock.last_bytes == 7,
          "batch(unaligned 7B) clamps to 7 bytes at exact unaligned pointer");

    // Mixed pinned + trailing pageable prefers earlier pinned span instead of host fence word.
    calls_before = g_mock.memcpy_calls;
    g_mock.pageable_ptr = buf_b;
    const D2hFenceSpan mixed[] = {{buf_a, sizeof(buf_a)}, {buf_b, sizeof(buf_b)}};
    check(flush_d2h_tails_batch(mixed, 2, fake_stream) == cudaSuccess, "batch(mixed pinned+pageable) succeeds");
    check(g_mock.memcpy_calls == calls_before + 1 && g_mock.last_src == buf_a + sizeof(buf_a) - kPcieD2hFenceBytes &&
              g_mock.last_bytes == kPcieD2hFenceBytes,
          "batch(mixed) selects last pinned span");
    g_mock.pageable_ptr = nullptr;

    // All-pageable batch uses pre-allocated pinned host fence word.
    calls_before = g_mock.memcpy_calls;
    g_mock.ptr_is_pinned = false;
    check(flush_d2h_tails_batch(multi, 2, fake_stream) == cudaSuccess, "batch(all pageable) succeeds");
    check(g_mock.memcpy_calls == calls_before + 1 && g_mock.last_src == g_mock.fake_host_word &&
              g_mock.last_bytes == kPcieD2hFenceBytes,
          "batch(all pageable) uses pinned host fence word");
    g_mock.ptr_is_pinned = true;

    // Capture skips batch fence completely.
    calls_before = g_mock.memcpy_calls;
    g_mock.capture_status = cudaStreamCaptureStatusActive;
    check(flush_d2h_tails_batch(multi, 2, fake_stream) == cudaSuccess, "batch during capture -> cudaSuccess");
    check(g_mock.memcpy_calls == calls_before, "batch during capture emits zero cudaMemcpyAsync");
    g_mock.capture_status = cudaStreamCaptureStatusNone;

    // Error propagation in flush_d2h_tails_batch (capture probe error and memcpy error).
    g_mock.capture_err = cudaErrorInvalidResourceHandle;
    check(flush_d2h_tails_batch(multi, 2, fake_stream) == cudaErrorInvalidResourceHandle,
          "batch propagates cudaStreamIsCapturing error");
    g_mock.capture_err = cudaSuccess;
    g_mock.memcpy_err = cudaErrorInvalidValue;
    check(flush_d2h_tails_batch(multi, 2, fake_stream) == cudaErrorInvalidValue,
          "batch propagates cudaMemcpyAsync error");
    g_mock.memcpy_err = cudaSuccess;

    std::printf("pcie_d2h_fence_wrap_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail;
}
