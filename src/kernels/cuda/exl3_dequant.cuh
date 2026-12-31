// src/kernels/cuda/exl3_dequant.cuh - the dequantizer of exl3_kernels.cu: the kernel that rebuilds a matrix in its
// original basis as fp16, and the shared-memory setup of its launches.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_rows.cuh"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

// One 128 x 128 block (input block kb, output block nb) of matrix M in the original basis: all the tile's 128 rows in
// shared memory at once.  On sm_80+, each row is padded by one float (129 floats, 66,048 B) so the column-wise stages
// stay bank-conflict-free.  On Turing (sm_75), opt-in dynamic shared memory is capped at 65,536 B (64 KiB), so
// __CUDA_ARCH__ < 800 packs 128 floats per row with XOR swizzling (`col ^ (row & 31)`), keeping the row-wise and
// column-wise Hadamard passes conflict-free (the trellis pass still has 2–4 way bank conflicts, similar to the 129-stride
// layout) while leaving sm_80+ layouts and SASS unchanged.  Four passes, each with every thread busy: the 64 trellis
// tiles decoded with the inputs' stage of 1; the inputs' stages 2 to 16; the inputs' stages 32 and 64 with the outputs'
// stages 1 to 4; the outputs' stages 8 to 32 with 64, whose pairing of rows r and r + 64, the scales and
// fp16(suh * svh * value / 128) finish in registers.
constexpr int kDqRow = kHad + 1;    // one float past the row on sm_80+ so a column's 128 values fall in distinct banks
constexpr int kDqHalf = kHad / 2;   // outputs a half
constexpr int kDqT = 512;           // threads a block
constexpr size_t kDqSmem = (size_t) kHad * kDqRow * sizeof(float);       // 66,048 B (sm_80+)
constexpr size_t kDqSmemTuring = (size_t) kHad * kHad * sizeof(float);   // 65,536 B (sm_75, exact 64 KiB opt-in limit)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ int dq_sm_idx(int row, int col) { return (row << 7) | (col ^ (row & 31)); }
#else
__device__ __forceinline__ int dq_sm_idx(int row, int col) { return row * kDqRow + col; }
#endif

size_t dq_smem_for_device(int dev) {
    static std::atomic<uint64_t> known_mask{0};
    static std::atomic<uint64_t> turing_mask{0};
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = 1ull << dev;
        if (known_mask.load(std::memory_order_acquire) & bit)
            return (turing_mask.load(std::memory_order_relaxed) & bit) ? kDqSmemTuring : kDqSmem;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            if (major < 8) turing_mask.fetch_or(bit, std::memory_order_relaxed);
            known_mask.fetch_or(bit, std::memory_order_release);
            return major < 8 ? kDqSmemTuring : kDqSmem;
        }
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major < 8)
        return kDqSmemTuring;
    return kDqSmem;
}

constexpr int kDqBatch = 4;   // experts one dequantizer launch covers

// One matrix of one expert: its trellis, its two scale vectors and where its rows go.  A launch covers the gate and up
// matrices of up to kDqBatch experts, or their downs, so one launch has enough tiles to fill the SMs (a single
// expert's gate and up are 200 tiles, about one per SM).
struct DqMat {
    const uint32_t* w;
    const __half* suh;
    const __half* svh;
    uint16_t* dst;
    int n_in, n_out, row_mul, row_add;
    int nkb, blocks, base;   // input blocks, tiles, and this matrix's first tile in the launch
};

struct DqArgs {
    DqMat m[2 * kDqBatch];
    int nm;
};

// the butterflies of stages 1 .. n / 2 over v[0], v[step], .. (n values)
template<int N>
__device__ __forceinline__ void dq_bfly(float* v, int step = 1) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1)
#pragma unroll
        for (int m = 0; m < N; ++m)
            if (!(m & h)) {
                const float a = v[m * step], c = v[(m + h) * step];
                v[m * step] = a + c;
                v[(m + h) * step] = a - c;
            }
}

template<int K2, int N>
__device__ void exl3_dequant_stage(const DqMat& M, int kb, int nb) {
    const uint32_t* __restrict__ w = M.w;
    const __half* __restrict__ suh = M.suh;
    const __half* __restrict__ svh = M.svh;
    uint16_t* __restrict__ dst = M.dst;
    const int n_in = M.n_in, row_mul = M.row_mul, row_add = M.row_add;
    extern __shared__ float sm[];   // [output of the tile][input], XOR-swizzled via dq_sm_idx
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kt_n = n_in / 16;
    {   // the tile's 64 tiles over the warps; a lane's inputs r0, r0 + 1 and r0 + 8, r0 + 9 are stage 1's pairs
        const int r0 = (lane & 3) * 2;
#pragma unroll 1
        for (int j = warp; j < 64; j += kDqT / 32) {
            const int kt = j & 7, n8 = j >> 3;
            const uint32_t* tp = w + band_words<K2, N>(8 * nb + n8, kt_n) + (size_t) (8 * kb + kt) * tile_stride<K2, N>();
            uint32_t st[8];
            states8<K2, N>(tp, lane, st);
            const int row0 = 16 * n8 + (lane >> 2);
            const int col0 = 16 * kt + r0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a, c;
                if constexpr (N) {
                    constexpr PairRow p = pair_row(N);
                    const uint32_t bits = pair_bits(st[2 * i + 1], p.mult, p.rot, p.mask0, p.mask1);
                    a = __half2float(__ushort_as_half((unsigned short) (bits & 0xffffu)));
                    c = __half2float(__ushort_as_half((unsigned short) (bits >> 16)));
                } else {
                    a = mul1(st[2 * i]);
                    c = mul1(st[2 * i + 1]);
                }
                const int rr = row0 + (i >> 1) * 8;
                const int cc = col0 + (i & 1) * 8;
                sm[dq_sm_idx(rr, cc)] = a + c;
                sm[dq_sm_idx(rr, cc + 1)] = a - c;
            }
        }
    }
    __syncthreads();
    {   // the inputs' stages 2 to 16: a row's 8 groups of 16 values 2 apart, the tile's 1024 groups two a thread
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = t + kDqT * u;
            const int g = idx >> 7;
            const int row = idx & 127;
            const int col0 = (g & 1) + ((g >> 1) << 5);
            float v[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) v[m] = sm[dq_sm_idx(row, col0 + 2 * m)];
            dq_bfly<16>(v);
#pragma unroll
            for (int m = 0; m < 16; ++m) sm[dq_sm_idx(row, col0 + 2 * m)] = v[m];
        }
    }
    __syncthreads();
    {   // 8 outputs x 4 inputs 32 apart: the inputs' stages 32 and 64, then the outputs' stages 1 to 4
        const int row0 = (t >> 5) * 8;
        const int col0 = t & 31;
        float v[32];   // [input][output]
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = sm[dq_sm_idx(row0 + (m & 7), col0 + (m >> 3) * 32)];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) sm[dq_sm_idx(row0 + (m & 7), col0 + (m >> 3) * 32)] = v[m];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // an input's 16 outputs 8 apart: stages 8 to 32, then 64, the scales, the rounding
        const int idx = t + kDqT * i;
        const int k = idx & 127, j = idx >> 7;
        float v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = sm[dq_sm_idx(8 * m + j, k)];
            v[8 + m] = sm[dq_sm_idx(kDqHalf + 8 * m + j, k)];
        }
        dq_bfly<8>(v);
        dq_bfly<8>(v + 8);
        const int c = kb * kHad + k;
        const float sc = __half2float(suh[c]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = nb * kHad + 8 * m + j;
            const float a = v[m], b = v[8 + m];
            const float v0 = (a + b) * 0.0078125f * sc * __half2float(svh[r]);
            const float v1 = (a - b) * 0.0078125f * sc * __half2float(svh[r + kDqHalf]);
            dst[(size_t) (r * row_mul + row_add) * n_in + c] = __half_as_ushort(__float2half(v0));
            dst[(size_t) ((r + kDqHalf) * row_mul + row_add) * n_in + c] = __half_as_ushort(__float2half(v1));
        }
    }
}

template<int K2, int N>
__global__ void __launch_bounds__(kDqT) exl3_dequant_kernel(DqArgs a) {
    int i = 0;   // the matrix this tile belongs to (the launch's tiles are one flat list)
    while (i + 1 < a.nm && blockIdx.x >= a.m[i].base + a.m[i].blocks) ++i;
    const DqMat& M = a.m[i];
    const int idx = (int) blockIdx.x - M.base;
    exl3_dequant_stage<K2, N>(M, idx % M.nkb, idx / M.nkb);
}

// the tile's rows are more than the 48 KiB a block may take statically: ask for them as dynamic shared memory (per device)
template<int K2, int N>
size_t set_smem() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    const size_t smem = dq_smem_for_device(dev);
    static std::atomic<uint64_t> done_mask{0};
    if (dev >= 0 && dev < 64 && (done_mask.load(std::memory_order_acquire) & (1ull << dev))) return smem;
    const cudaError_t e = cudaFuncSetAttribute((const void*) exl3_dequant_kernel<K2, N>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (e != cudaSuccess) {
        int optin = 0;
        (void) cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        basalt::log::error("basalt",
                           "exl3 dequantizer shared memory on device %d: requested %zu B (opt-in max %d B): %s",
                           dev, smem, optin, cudaGetErrorString(e));
        std::exit(1);
    }
    if (dev >= 0 && dev < 64) done_mask.fetch_or(1ull << dev, std::memory_order_release);
    return smem;
}

}  // namespace
}  // namespace basalt::kernels
