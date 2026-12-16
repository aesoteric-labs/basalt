// src/models/deepseek41/proj_edit.cu - single-pass rank-r output-side projection edit kernel.
#include "models/deepseek41/proj_edit.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
// 20 elements/thread covers D <= 5120 completely in registers (0 bytes stack frame) with a clean tail loop for D > 5120.
constexpr int kRegCap = 20;

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// One CTA per token row. B is column-major [r][D] so warp loads B[k * D + i] are 100% coalesced along i.
// Each thread accumulates its 20 elements in FP32 FMA and reduces across the 256 threads in FP64 for exact
// orthogonality without stalling on low-throughput FP64 pipelines.
template <int kStaticR>
__device__ __forceinline__ void proj_edit_row_stage(float* row, const float* __restrict__ B, int D, int r,
                                                    float s, int tid) {
    constexpr int kAccN = kStaticR > 0 ? kStaticR : kProjEditMaxRank;

    float y_reg[kRegCap];
    float acc[kAccN];
#pragma unroll
    for (int k = 0; k < kAccN; ++k) acc[k] = 0.0f;

    // Statically unrolled pass over [0, kRegCap * kThreads) keeps y_reg[] and acc[] purely in registers.
#pragma unroll
    for (int j = 0; j < kRegCap; ++j) {
        const int i = tid + j * kThreads;
        const float yi = i < D ? row[i] : 0.0f;
        y_reg[j] = yi;
        if (i < D) {
#pragma unroll
            for (int k = 0; k < kAccN; ++k) {
                if (kStaticR > 0 || k < r) {
                    acc[k] = fmaf(B[(size_t) k * D + i], yi, acc[k]);
                }
            }
        }
    }
    // Tail for D > kRegCap * kThreads (not taken when D <= 5120).
    for (int i = tid + kRegCap * kThreads; i < D; i += kThreads) {
        const float yi = row[i];
#pragma unroll
        for (int k = 0; k < kAccN; ++k) {
            if (kStaticR > 0 || k < r) {
                acc[k] = fmaf(B[(size_t) k * D + i], yi, acc[k]);
            }
        }
    }

    __shared__ double smem[kAccN][kWarps];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int k = 0; k < kAccN; ++k) {
        if (kStaticR > 0 || k < r) {
            const double wsum = warp_sum_f64((double) acc[k]);
            if (lane == 0) smem[k][warp] = wsum;
        }
    }
    __syncthreads();

    float cs[kAccN];
    const double sd = (double) s;
#pragma unroll
    for (int k = 0; k < kAccN; ++k) {
        if (kStaticR > 0 || k < r) {
            double tot = 0.0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) tot += smem[k][w];
            cs[k] = (float) (sd * tot);
        } else {
            cs[k] = 0.0f;
        }
    }

#pragma unroll
    for (int j = 0; j < kRegCap; ++j) {
        const int i = tid + j * kThreads;
        if (i < D) {
            float yi = y_reg[j];
#pragma unroll
            for (int k = 0; k < kAccN; ++k) {
                if (kStaticR > 0 || k < r) {
                    yi = fmaf(-cs[k], B[(size_t) k * D + i], yi);
                }
            }
            row[i] = yi;
        }
    }
    for (int i = tid + kRegCap * kThreads; i < D; i += kThreads) {
        float yi = row[i];
#pragma unroll
        for (int k = 0; k < kAccN; ++k) {
            if (kStaticR > 0 || k < r) {
                yi = fmaf(-cs[k], B[(size_t) k * D + i], yi);
            }
        }
        row[i] = yi;
    }
}

template <int kStaticR>
__global__ void __launch_bounds__(kThreads)
proj_edit_rows_kernel(float* y, const float* __restrict__ B, int D, int r, float s) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    proj_edit_row_stage<kStaticR>(y + (size_t) blockIdx.x * D, B, D, r, s, threadIdx.x);
}

}  // namespace

void proj_edit_rows(float* y, const float* B, int T, int D, int r, float s, void* stream) {
    if (!y || !B || T <= 0 || D <= 0 || r <= 0 || r > kProjEditMaxRank || s == 0.0f) return;
    cudaStream_t st = (cudaStream_t) stream;
    switch (r) {
        case 1: kernels::launch_pdl(proj_edit_rows_kernel<1>, dim3(T), dim3(kThreads), 0, st, y, B, D, 1, s); break;
        case 2: kernels::launch_pdl(proj_edit_rows_kernel<2>, dim3(T), dim3(kThreads), 0, st, y, B, D, 2, s); break;
        case 4: kernels::launch_pdl(proj_edit_rows_kernel<4>, dim3(T), dim3(kThreads), 0, st, y, B, D, 4, s); break;
        default: kernels::launch_pdl(proj_edit_rows_kernel<0>, dim3(T), dim3(kThreads), 0, st, y, B, D, r, s); break;
    }
}

}  // namespace basalt::models::deepseek41
