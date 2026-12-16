// include/basalt/core/dma_batch.hpp - batched host-to-device DMA helper with automatic per-copy fallback.
#pragma once

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <vector>

namespace basalt::core {

/// Enqueues `n` independent host-to-device blob copies on `stream`, using `cudaMemcpyBatchAsync` when available on
/// CUDA 12.8+ (non-null stream, `n > 1`) and falling back to per-copy `cudaMemcpyAsync` otherwise or on any batch error.
/// Destinations within a batch must be disjoint.
inline cudaError_t copy_blobs_h2d(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                                  cudaStream_t stream, bool background = false) {
    if (n == 0) return cudaSuccess;
    if (n == 1) {
        if (bytes[0] == 0) return cudaSuccess;
        return cudaMemcpyAsync(dst[0], src[0], bytes[0], cudaMemcpyHostToDevice, stream);
    }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    static std::atomic<bool> batch_disabled{false};
    if (stream != nullptr && !batch_disabled.load(std::memory_order_relaxed)) {
        constexpr size_t kInline = 64;
        void* d_stack[kInline];
        void* s_stack[kInline];
        size_t sz_stack[kInline];
        std::vector<void*> d_vec, s_vec;
        std::vector<size_t> sz_vec;
        void** d_arr = d_stack;
        void** s_arr = s_stack;
        size_t* sz_arr = sz_stack;
        if (n > kInline) {
            d_vec.resize(n);
            s_vec.resize(n);
            sz_vec.resize(n);
            d_arr = d_vec.data();
            s_arr = s_vec.data();
            sz_arr = sz_vec.data();
        }
        size_t m = 0;
        for (size_t i = 0; i < n; ++i) {
            if (bytes[i] == 0) continue;
            d_arr[m] = dst[i];
            s_arr[m] = const_cast<void*>(src[i]);
            sz_arr[m] = bytes[i];
            ++m;
        }
        if (m == 0) return cudaSuccess;
        if (m == 1) return cudaMemcpyAsync(d_arr[0], s_arr[0], sz_arr[0], cudaMemcpyHostToDevice, stream);

        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
        if (background) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#else
        (void) background;
#endif
        size_t attr_idx = 0;
#if CUDART_VERSION >= 13000
        const cudaError_t err = cudaMemcpyBatchAsync(d_arr, s_arr, sz_arr, m, &attr, &attr_idx, 1, stream);
#else
        size_t fail_idx = 0;
        const cudaError_t err = cudaMemcpyBatchAsync(d_arr, s_arr, sz_arr, m, &attr, &attr_idx, 1, &fail_idx, stream);
#endif
        if (err == cudaSuccess) return cudaSuccess;
        (void) cudaGetLastError();
        if (!batch_disabled.exchange(true, std::memory_order_relaxed)) {
            basalt::log::warn("basalt core", "cudaMemcpyBatchAsync failed (%s); falling back to per-copy cudaMemcpyAsync",
                              cudaGetErrorString(err));
        }
    }
#else
    (void) background;
#endif

    cudaError_t first_err = cudaSuccess;
    for (size_t i = 0; i < n; ++i) {
        if (bytes[i] == 0) continue;
        const cudaError_t ce = cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess && first_err == cudaSuccess) first_err = ce;
    }
    return first_err;
}

}  // namespace basalt::core
