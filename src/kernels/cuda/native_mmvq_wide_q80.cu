// Wide-column (ncols >= 4 in fast-wide mode, ncols > 8 in exact mode) Q8_0 MMVQ on int8 tensor cores (mma.sync.aligned.m16n8k32.s8).
//
// Exact mode (native_mmvq_fast_wide() == false, default):
// Each CTA computes 16 output rows x (8 * NTILES) columns (NTILES in {1, 2, 4}).
// Every block's 8-element quarter (grp 0..3) is computed with a k-masked mma.m16n8k32.s8 for exact int32 dots;
// warp wp (0..7) accumulates chains c = 8 * yy + wp (yy = 0..3) in ascending kbx and folds yy in ascending order into
// s_part[4 * wp + grp][slot], then replays native_small_q80_kernel's exact XOR butterfly (16, 8, 4, 2, 1).
// Every output column is bitwise identical to a single-column native_q8_0_mmvq call on the same Q8_1 bytes.
//
// Fast-wide mode (native_mmvq_fast_wide() == true):
// Each CTA computes 16 output rows x (8 * NTILES) columns (NTILES in {1, 2, 4, 6, 8}, up to 64 cols in one weight
// read pass). Each warp strides kbx = wp, wp + 8, ... and issues ONE unmasked mma.m16n8k32.s8 per 32-element Q8_0
// block, reducing the 8 warps in 4 * NTILES KiB of shared memory.
#include "basalt/kernels/native_mmvq.hpp"
#include "native_mmvq_wide.hpp"
#include "native_mmvq_wide_common.cuh"

#include <atomic>
#include <mutex>
#include <type_traits>

namespace basalt::kernels {
namespace {

std::atomic<bool> g_fast_wide{false};

using detail::WideQ80Block;
using detail::WideQ81Block;
using detail::wide_device_sms;
using detail::wide_launch_check;
using detail::wide_load_int_b2;
using detail::wide_part_smem_bytes;
using detail::wide_reduce_epilogue;

struct Q80WideA {
    int a0, a1, a2, a3;
    float da, db;
};

template <int NTILES>
__global__ void __launch_bounds__(256, NTILES <= 2 ? 2 : 1)
native_q80_mma_wide_kernel(const WideQ80Block* __restrict__ w, const WideQ81Block* __restrict__ x,
                           float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]
    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / detail::kWideQ8K;
    const WideQ80Block* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const WideQ80Block* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;
    auto load_a = [&](int kbx) {
        Q80WideA r;
        r.a0 = wide_load_int_b2(wa[kbx].qs, t);
        r.a2 = wide_load_int_b2(wa[kbx].qs, 4 + t);
        r.a1 = wide_load_int_b2(wb[kbx].qs, t);
        r.a3 = wide_load_int_b2(wb[kbx].qs, 4 + t);
        r.da = __half2float(wa[kbx].d);
        r.db = __half2float(wb[kbx].d);
        return r;
    };
    Q80WideA pre[3];   // chain yy = 0: kbx = wp, wp + 32, wp + 64
#pragma unroll
    for (int j = 0; j < 3; ++j)
        if (wp + 32 * j < nb) pre[j] = load_a(wp + 32 * j);
    pdl_launch_dependents();
    pdl_wait();

    const bool lo = t < 2;
    auto eval_block = [&](const Q80WideA& A, int kbx, float (&acc)[NTILES][4][4]) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = c0 + 8 * nt;
            if (cb >= ncols) continue;
            const int cg = cb + g;
            const WideQ81Block* xg = cg < ncols ? x + std::size_t(cg) * nb + kbx : nullptr;
            const uint32_t b0 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
            const uint32_t b1 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;
            const float dx0 = __low2float(x[std::size_t(min(cb + 2 * t, ncols - 1)) * nb + kbx].ds);
            const float dx1 = __low2float(x[std::size_t(min(cb + 2 * t + 1, ncols - 1)) * nb + kbx].ds);
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const bool mine = (grp & 1) ? !lo : lo;
                const bool hi = grp >= 2;
                const uint32_t m0 = mine && !hi ? uint32_t(A.a0) : 0u;
                const uint32_t m1 = mine && !hi ? uint32_t(A.a1) : 0u;
                const uint32_t m2 = mine && hi ? uint32_t(A.a2) : 0u;
                const uint32_t m3 = mine && hi ? uint32_t(A.a3) : 0u;
                int si[4];
                detail::wide_mma_s8(si, m0, m1, m2, m3, b0, b1);
                acc[nt][grp][0] += A.da * dx0 * float(si[0]);
                acc[nt][grp][1] += A.da * dx1 * float(si[1]);
                acc[nt][grp][2] += A.db * dx0 * float(si[2]);
                acc[nt][grp][3] += A.db * dx1 * float(si[3]);
            }
        }
    };

#pragma unroll
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][4][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[nt][a][q] = 0.0f;
        const int c = 8 * yy + wp;
        if (yy == 0) {
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (c + 32 * j < nb) eval_block(pre[j], c + 32 * j, acc);
            for (int kbx = c + 96; kbx < nb; kbx += 32) eval_block(load_a(kbx), kbx, acc);
        } else {
            for (int kbx = c; kbx < nb; kbx += 32) eval_block(load_a(kbx), kbx, acc);
        }
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const int L = 4 * wp + grp;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][grp][f] : s_part[idx] + acc[nt][grp][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 256>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

std::mutex& q80_wide_mutex() {
    static std::mutex m;
    return m;
}

int q80_wide_mma_ready() {
    static std::atomic<int> state[64];   // 0 unknown, -1 unsupported, 1 NTILES=1&2, 2 NTILES=1&2&4
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(q80_wide_mutex());
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0, sms = 0;
            cudaFuncAttributes f1{}, f2{}, f4{};
            const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                            cudaFuncGetAttributes(&f1, native_q80_mma_wide_kernel<1>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f2, native_q80_mma_wide_kernel<2>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f4, native_q80_mma_wide_kernel<4>) == cudaSuccess &&
                            major >= 8 && sms > 0 && f1.ptxVersion >= 80 && f2.ptxVersion >= 80 && f4.ptxVersion >= 80;
            if (!ok) {
                (void) cudaGetLastError();
                v = -1;
            } else if (cudaFuncSetAttribute(native_q80_mma_wide_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            int(wide_part_smem_bytes<4>())) == cudaSuccess) {
                v = 2;
            } else {
                (void) cudaGetLastError();
                v = 1;
            }
            state[dev].store(v, std::memory_order_release);
        }
    }
    return v > 0 ? v : 0;
}

template <int NTILES>
constexpr std::size_t q80_fast_smem_bytes() {
    return std::size_t(8) * std::size_t(128 * NTILES) * sizeof(float);
}

template <int NTILES>
__global__ void __launch_bounds__(256, 2)
native_q80_mma_fast_wide_kernel(const WideQ80Block* __restrict__ w, const WideQ81Block* x,
                                float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [8 warps][SLOTS] = 4 * NTILES KiB
    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / detail::kWideQ8K;
    const WideQ80Block* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const WideQ80Block* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;
    auto load_a = [&](int kbx) {
        Q80WideA r;
        r.a0 = wide_load_int_b2(wa[kbx].qs, t);
        r.a2 = wide_load_int_b2(wa[kbx].qs, 4 + t);
        r.a1 = wide_load_int_b2(wb[kbx].qs, t);
        r.a3 = wide_load_int_b2(wb[kbx].qs, 4 + t);
        r.da = __half2float(wa[kbx].d);
        r.db = __half2float(wb[kbx].d);
        return r;
    };
    Q80WideA pre;
    if (wp < nb) pre = load_a(wp);
    pdl_launch_dependents();
    pdl_wait();

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    auto eval_block = [&](const Q80WideA& A, int kbx) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = c0 + 8 * nt;
            if (cb >= ncols) continue;
            const int cg = cb + g;
            const WideQ81Block* xg = cg < ncols ? x + std::size_t(cg) * nb + kbx : nullptr;
            const uint32_t b0 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
            const uint32_t b1 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;
            const float dx_g = xg ? __low2float(xg->ds) : 0.0f;
            const float dx0 = __shfl_sync(0xffffffffu, dx_g, 8 * t);
            const float dx1 = __shfl_sync(0xffffffffu, dx_g, 8 * t + 4);
            int si[4];
            detail::wide_mma_s8(si, uint32_t(A.a0), uint32_t(A.a1), uint32_t(A.a2), uint32_t(A.a3), b0, b1);
            acc[nt][0] = fmaf(A.da * dx0, float(si[0]), acc[nt][0]);
            acc[nt][1] = fmaf(A.da * dx1, float(si[1]), acc[nt][1]);
            acc[nt][2] = fmaf(A.db * dx0, float(si[2]), acc[nt][2]);
            acc[nt][3] = fmaf(A.db * dx1, float(si[3]), acc[nt][3]);
        }
    };

    if (wp < nb) eval_block(pre, wp);
    for (int kbx = wp + 8; kbx < nb; kbx += 8) eval_block(load_a(kbx), kbx);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            s_part[wp * SLOTS + (nt * 4 + f) * 32 + lane] = acc[nt][f];
        }
    }
    __syncthreads();
    for (int slot = int(threadIdx.x); slot < SLOTS; slot += 256) {
        const int sl_lane = slot & 31;
        const int f = (slot >> 5) & 3;
        const int tt = slot >> 7;
        const int row = (sl_lane >> 2) + 8 * (f >> 1);
        const int lcol = 8 * tt + 2 * (sl_lane & 3) + (f & 1);
        if (lcol < nc && row0 + row < n_out) {
            const float s0 = s_part[0 * SLOTS + slot] + s_part[1 * SLOTS + slot];
            const float s1 = s_part[2 * SLOTS + slot] + s_part[3 * SLOTS + slot];
            const float s2 = s_part[4 * SLOTS + slot] + s_part[5 * SLOTS + slot];
            const float s3 = s_part[6 * SLOTS + slot] + s_part[7 * SLOTS + slot];
            y[std::size_t(c0 + lcol) * std::size_t(n_out) + row0 + row] = (s0 + s1) + (s2 + s3);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

bool q80_fast_wide_mma_ready() {
    static std::atomic<int> state[64];   // 0 unknown, -1 unsupported, 1 ready
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(q80_wide_mutex());
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0, sms = 0;
            cudaFuncAttributes f1{}, f2{}, f4{}, f6{}, f8{};
            const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                            cudaFuncGetAttributes(&f1, native_q80_mma_fast_wide_kernel<1>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f2, native_q80_mma_fast_wide_kernel<2>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f4, native_q80_mma_fast_wide_kernel<4>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f6, native_q80_mma_fast_wide_kernel<6>) == cudaSuccess &&
                            cudaFuncGetAttributes(&f8, native_q80_mma_fast_wide_kernel<8>) == cudaSuccess &&
                            major >= 8 && sms > 0 &&
                            f1.ptxVersion >= 80 && f2.ptxVersion >= 80 && f4.ptxVersion >= 80 &&
                            f6.ptxVersion >= 80 && f8.ptxVersion >= 80;
            if (!ok) {
                (void) cudaGetLastError();
                v = -1;
            } else {
                v = 1;
            }
            state[dev].store(v, std::memory_order_release);
        }
    }
    return v > 0;
}

}  // namespace

void native_mmvq_set_fast_wide(bool on) { g_fast_wide.store(on, std::memory_order_relaxed); }
bool native_mmvq_fast_wide() { return g_fast_wide.load(std::memory_order_relaxed); }

namespace detail {

bool launch_q80_fast_wide(const void* weights, const void* x_q8_1, float* y,
                          int n_in, int n_out, int ncols, void* stream) {
    const int sms = wide_device_sms();
    if (sms <= 0 || !q80_fast_wide_mma_ready()) return false;
    const auto* w = static_cast<const WideQ80Block*>(weights);
    const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned gx = unsigned((n_out + 15) / 16);
    const std::size_t min_ctas = std::size_t(sms);
    auto try_nt = [&](auto tag) -> bool {
        constexpr int NT = decltype(tag)::value;
        const unsigned gy = unsigned((ncols + 8 * NT - 1) / (8 * NT));
        if (gy > 65535u) return false;
        launch_pdl(native_q80_mma_fast_wide_kernel<NT>, dim3(gx, gy), dim3(256), q80_fast_smem_bytes<NT>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    };
    const unsigned gy64 = unsigned((ncols + 63) / 64);
    const unsigned gy48 = unsigned((ncols + 47) / 48);
    const unsigned gy32 = unsigned((ncols + 31) / 32);
    const unsigned gy16 = unsigned((ncols + 15) / 16);
    if (ncols > 48 && gy64 <= 65535u && std::size_t(gx) * gy64 >= min_ctas)
        return try_nt(std::integral_constant<int, 8>{});
    if (ncols > 32 && gy48 <= 65535u && std::size_t(gx) * gy48 >= min_ctas)
        return try_nt(std::integral_constant<int, 6>{});
    if (ncols > 16 && gy32 <= 65535u && std::size_t(gx) * gy32 >= min_ctas)
        return try_nt(std::integral_constant<int, 4>{});
    if (ncols > 8 && gy16 <= 65535u && std::size_t(gx) * gy16 >= min_ctas)
        return try_nt(std::integral_constant<int, 2>{});
    return try_nt(std::integral_constant<int, 1>{});
}

bool launch_q80_wide(const void* weights, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    const int sms = wide_device_sms();
    const int cap = sms > 0 ? q80_wide_mma_ready() : 0;
    if (cap == 0) return false;
    const auto* w = static_cast<const WideQ80Block*>(weights);
    const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned gx = unsigned((n_out + 15) / 16);
    const unsigned gy32 = unsigned((ncols + 31) / 32);
    const unsigned gy16 = unsigned((ncols + 15) / 16);
    const unsigned gy8 = unsigned((ncols + 7) / 8);
    if (cap >= 2 && ncols > 16 && gy32 <= 65535u && std::size_t(gx) * gy32 >= std::size_t(sms)) {
        launch_pdl(native_q80_mma_wide_kernel<4>, dim3(gx, gy32), dim3(256), wide_part_smem_bytes<4>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    if (gy16 <= 65535u && std::size_t(gx) * gy16 >= std::size_t(sms)) {
        launch_pdl(native_q80_mma_wide_kernel<2>, dim3(gx, gy16), dim3(256), wide_part_smem_bytes<2>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    if (gy8 <= 65535u) {
        launch_pdl(native_q80_mma_wide_kernel<1>, dim3(gx, gy8), dim3(256), wide_part_smem_bytes<1>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    return false;
}

}  // namespace detail

bool native_mmvq_wide(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 8 || n_out <= 0 || n_in <= 0 || !weights || !x_q8_1 || !y || !stream) return false;
    if (ggml_type == 8 && n_in % detail::kWideQ8K == 0) {
        if (native_mmvq_fast_wide() && detail::launch_q80_fast_wide(weights, x_q8_1, y, n_in, n_out, ncols, stream))
            return true;
        return detail::launch_q80_wide(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    }
    if ((ggml_type == 14 || ggml_type == 13 || ggml_type == 12) && n_in % detail::kWideQK == 0) {
        if (ggml_type == 14 && native_mmvq_fast_wide() &&
            detail::launch_q6k_fast_wide(weights, x_q8_1, y, n_in, n_out, ncols, stream))
            return true;
        return detail::launch_kquant_wide(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
    }
    return false;
}

}  // namespace basalt::kernels
