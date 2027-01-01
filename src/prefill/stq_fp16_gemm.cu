// src/prefill/stq_fp16_gemm.cu - see include/basalt/prefill/stq_fp16_gemm.hpp.
// Row-scaled FP16 cast/gather, fused inverse-scale clamped SwiGLU + row-scaling, and FP16->FP32 rescale kernels
// backing CUBLAS_COMPUTE_16F STQ/EXL3 expert prefill GEMMs.
#include "basalt/prefill/stq_fp16_gemm.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::stq_fp16 {
namespace {

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill stq_fp16: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float block_reduce_amax(float v, float* s_warp, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = lane < 8 ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) out = fmaxf(out, __shfl_xor_sync(0xffffffffu, out, off));
        if (lane == 0) s_warp[0] = out;
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ void row_scale_from_amax(float amax, float& scale, float& inv_scale) {
    if (isfinite(amax) && amax > kRowScaleMinAmax) {
        scale = amax * (1.0f / kRowScaleTarget);
        inv_scale = kRowScaleTarget / amax;
    } else {
        scale = 0.0f;
        inv_scale = 0.0f;
    }
}

template <bool GATHER>
__device__ __forceinline__ void rowscale_f32_to_f16_stage(unsigned bx, unsigned tid_u, const float* __restrict__ x,
                                                          const int32_t* __restrict__ tok, uint16_t* __restrict__ dst,
                                                          float* __restrict__ scales, int cols) {
    __shared__ float s_warp[8];
    const int tid = (int) tid_u;
    const int64_t r = (int64_t) bx;
    const int64_t src_r = GATHER ? (int64_t) tok[r] : r;
    const float* __restrict__ src = x + src_r * (int64_t) cols;
    uint16_t* __restrict__ out = dst + r * (int64_t) cols;
    const bool vec4 = ((cols & 3) == 0) && (((uintptr_t) src & 15u) == 0) && (((uintptr_t) out & 7u) == 0);

    float amax = 0.0f;
    if (vec4) {
        const int n4 = cols >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = s4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = tid; i < cols; i += 256) amax = fmaxf(amax, fabsf(src[i]));
    }
    amax = block_reduce_amax(amax, s_warp, tid);
    float scale = 0.0f, inv_s = 0.0f;
    row_scale_from_amax(amax, scale, inv_s);
    if (tid == 0) scales[r] = scale;

    if (vec4) {
        const int n4 = cols >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        uint2* __restrict__ d4 = reinterpret_cast<uint2*>(out);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = s4[i];
            const __half2 h01 = __float22half2_rn(make_float2(v.x * inv_s, v.y * inv_s));
            const __half2 h23 = __float22half2_rn(make_float2(v.z * inv_s, v.w * inv_s));
            uint2 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(&h01);
            pack.y = *reinterpret_cast<const uint32_t*>(&h23);
            d4[i] = pack;
        }
    } else {
        for (int i = tid; i < cols; i += 256) out[i] = __half_as_ushort(__float2half_rn(src[i] * inv_s));
    }
}

template <bool GATHER>
__global__ void k_rowscale_f32_to_f16(const float* __restrict__ x, const int32_t* __restrict__ tok,
                                      uint16_t* __restrict__ dst, float* __restrict__ scales, int cols) {
    rowscale_f32_to_f16_stage<GATHER>(blockIdx.x, threadIdx.x, x, tok, dst, scales, cols);
}

__device__ __forceinline__ void gather_f16_rowscaled_stage(unsigned bx, unsigned tid_u, const uint16_t* __restrict__ x,
                                                           const int32_t* __restrict__ tok, uint16_t* __restrict__ dst,
                                                           float* __restrict__ scales, int cols) {
    __shared__ float s_warp[8];
    const int tid = (int) tid_u;
    const int64_t r = (int64_t) bx;
    const uint16_t* __restrict__ src = x + (int64_t) tok[r] * (int64_t) cols;
    uint16_t* __restrict__ out = dst + r * (int64_t) cols;
    const bool vec2 = ((cols & 1) == 0) && (((uintptr_t) src & 3u) == 0) && (((uintptr_t) out & 3u) == 0);

    float amax = 0.0f;
    if (vec2) {
        const int n2 = cols >> 1;
        const __half2* __restrict__ s2 = reinterpret_cast<const __half2*>(src);
        for (int i = tid; i < n2; i += 256) {
            const float2 f = __half22float2(s2[i]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    } else {
        for (int i = tid; i < cols; i += 256) amax = fmaxf(amax, fabsf(__half2float(__ushort_as_half(src[i]))));
    }
    amax = block_reduce_amax(amax, s_warp, tid);
    float scale = 0.0f, inv_s = 0.0f;
    row_scale_from_amax(amax, scale, inv_s);
    if (tid == 0) scales[r] = scale;

    if (vec2) {
        const int n2 = cols >> 1;
        const __half2* __restrict__ s2 = reinterpret_cast<const __half2*>(src);
        __half2* __restrict__ d2 = reinterpret_cast<__half2*>(out);
        for (int i = tid; i < n2; i += 256) {
            const float2 f = __half22float2(s2[i]);
            d2[i] = __float22half2_rn(make_float2(f.x * inv_s, f.y * inv_s));
        }
    } else {
        for (int i = tid; i < cols; i += 256) {
            const float f = __half2float(__ushort_as_half(src[i]));
            out[i] = __half_as_ushort(__float2half_rn(f * inv_s));
        }
    }
}

__global__ void k_gather_f16_rowscaled(const uint16_t* __restrict__ x, const int32_t* __restrict__ tok,
                                       uint16_t* __restrict__ dst, float* __restrict__ scales, int cols) {
    gather_f16_rowscaled_stage(blockIdx.x, threadIdx.x, x, tok, dst, scales, cols);
}

__device__ __forceinline__ void gather_f16_with_scales_stage(unsigned bx, unsigned by, unsigned tid_u,
                                                             const uint16_t* __restrict__ x,
                                                             const float* __restrict__ xs,
                                                             const int32_t* __restrict__ tok,
                                                             uint16_t* __restrict__ dst, float* __restrict__ ds,
                                                             int64_t rows, int cols) {
    const int64_t r = (int64_t) bx;
    if (r >= rows) return;
    const int32_t src_r = tok[r];
    if (by == 0 && tid_u == 0) ds[r] = xs[src_r];
    if ((cols & 7) == 0 && (((uintptr_t) x & 15u) == 0) && (((uintptr_t) dst & 15u) == 0)) {
        const int n8 = cols >> 3;
        const int c = (int) (by * 256u + tid_u);
        if (c < n8) {
            reinterpret_cast<uint4*>(dst)[r * (int64_t) n8 + c] =
                reinterpret_cast<const uint4*>(x)[(int64_t) src_r * (int64_t) n8 + c];
        }
    } else {
        const int c = (int) (by * 256u + tid_u);
        if (c < cols) dst[r * (int64_t) cols + c] = x[(int64_t) src_r * (int64_t) cols + c];
    }
}

__global__ void k_gather_f16_with_scales(const uint16_t* __restrict__ x, const float* __restrict__ xs,
                                         const int32_t* __restrict__ tok, uint16_t* __restrict__ dst,
                                         float* __restrict__ ds, int64_t rows, int cols) {
    gather_f16_with_scales_stage(blockIdx.x, blockIdx.y, threadIdx.x, x, xs, tok, dst, ds, rows, cols);
}

__device__ __forceinline__ void gather_f16_unscale_stage(unsigned bx, unsigned by, unsigned tid_u,
                                                         const uint16_t* __restrict__ x,
                                                         const float* __restrict__ xs,
                                                         const int32_t* __restrict__ tok,
                                                         uint16_t* __restrict__ dst, int64_t rows, int cols) {
    const int64_t r = (int64_t) bx;
    if (r >= rows) return;
    const int32_t src_r = tok[r];
    const float sc = xs[src_r];
    const int c = (int) (by * 256u + tid_u);
    if (c < cols) {
        const float v = __half2float(__ushort_as_half(x[(int64_t) src_r * (int64_t) cols + c])) * sc;
        dst[r * (int64_t) cols + c] = __half_as_ushort(__float2half_rn(v));
    }
}

__global__ void k_gather_f16_unscale(const uint16_t* __restrict__ x, const float* __restrict__ xs,
                                     const int32_t* __restrict__ tok, uint16_t* __restrict__ dst, int64_t rows,
                                     int cols) {
    gather_f16_unscale_stage(blockIdx.x, blockIdx.y, threadIdx.x, x, xs, tok, dst, rows, cols);
}

__device__ __forceinline__ float clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return g / (1.0f + expf(-g)) * u;
}

__device__ __forceinline__ void swiglu_f16_rowscaled_stage(unsigned bx, unsigned tid_u,
                                                           const uint16_t* __restrict__ gu_f16,
                                                           const float* __restrict__ x_scales,
                                                           uint16_t* __restrict__ h_f16, float* __restrict__ h_scales,
                                                           int n_ff, float limit) {
    __shared__ float s_warp[8];
    const int tid = (int) tid_u;
    const int64_t r = (int64_t) bx;
    const float sx = x_scales[r];
    const uint16_t* __restrict__ row_gu = gu_f16 + r * (int64_t) (2 * n_ff);
    const bool vec2 = (((uintptr_t) row_gu & 3u) == 0);
    uint16_t* __restrict__ out = h_f16 + r * (int64_t) n_ff;

    float amax = 0.0f;
    if (vec2) {
        const __half2* __restrict__ gu2 = reinterpret_cast<const __half2*>(row_gu);
        for (int k = tid; k < n_ff; k += 256) {
            const float2 p = __half22float2(gu2[k]);
            amax = fmaxf(amax, fabsf(clamped_swiglu(p.x * sx, p.y * sx, limit)));
        }
    } else {
        for (int k = tid; k < n_ff; k += 256) {
            const float g = __half2float(__ushort_as_half(row_gu[2 * k])) * sx;
            const float u = __half2float(__ushort_as_half(row_gu[2 * k + 1])) * sx;
            amax = fmaxf(amax, fabsf(clamped_swiglu(g, u, limit)));
        }
    }
    amax = block_reduce_amax(amax, s_warp, tid);
    float scale = 0.0f, inv_s = 0.0f;
    row_scale_from_amax(amax, scale, inv_s);
    if (tid == 0) h_scales[r] = scale;

    if (vec2) {
        const __half2* __restrict__ gu2 = reinterpret_cast<const __half2*>(row_gu);
        for (int k = tid; k < n_ff; k += 256) {
            const float2 p = __half22float2(gu2[k]);
            out[k] = __half_as_ushort(__float2half_rn(clamped_swiglu(p.x * sx, p.y * sx, limit) * inv_s));
        }
    } else {
        for (int k = tid; k < n_ff; k += 256) {
            const float g = __half2float(__ushort_as_half(row_gu[2 * k])) * sx;
            const float u = __half2float(__ushort_as_half(row_gu[2 * k + 1])) * sx;
            out[k] = __half_as_ushort(__float2half_rn(clamped_swiglu(g, u, limit) * inv_s));
        }
    }
}

__global__ void k_swiglu_f16_rowscaled(const uint16_t* __restrict__ gu_f16, const float* __restrict__ x_scales,
                                       uint16_t* __restrict__ h_f16, float* __restrict__ h_scales, int n_ff,
                                       float limit) {
    swiglu_f16_rowscaled_stage(blockIdx.x, threadIdx.x, gu_f16, x_scales, h_f16, h_scales, n_ff, limit);
}

__device__ __forceinline__ void rescale_f16_to_f32_stage(unsigned bx, unsigned by, unsigned tid_u,
                                                         const uint16_t* __restrict__ src_f16,
                                                         const float* __restrict__ row_scales,
                                                         float* __restrict__ dst_f32, int64_t rows, int cols) {
    const int64_t r = (int64_t) bx;
    if (r >= rows) return;
    const float sc = row_scales[r];
    if ((cols & 3) == 0 && (((uintptr_t) src_f16 & 7u) == 0) && (((uintptr_t) dst_f32 & 15u) == 0)) {
        const int n4 = cols >> 2;
        const int c = (int) (by * 256u + tid_u);
        if (c < n4) {
            const uint2 u = reinterpret_cast<const uint2*>(src_f16)[r * (int64_t) n4 + c];
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            reinterpret_cast<float4*>(dst_f32)[r * (int64_t) n4 + c] =
                make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
        }
    } else {
        const int c = (int) (by * 256u + tid_u);
        if (c < cols) dst_f32[r * (int64_t) cols + c] = __half2float(__ushort_as_half(src_f16[r * (int64_t) cols + c])) * sc;
    }
}

__global__ void k_rescale_f16_to_f32(const uint16_t* __restrict__ src_f16, const float* __restrict__ row_scales,
                                     float* __restrict__ dst_f32, int64_t rows, int cols) {
    rescale_f16_to_f32_stage(blockIdx.x, blockIdx.y, threadIdx.x, src_f16, row_scales, dst_f32, rows, cols);
}

}  // namespace

int device_cc_cached(int device) noexcept {
    static std::atomic<int> cache[64];
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
    }
    if (dev < 0 || dev >= 64) return 0;
    const int prev = cache[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    const int cc = major * 10 + minor;
    cache[dev].store(cc, std::memory_order_release);
    return cc;
}

void cast_f32_to_f16_rowscaled(const float* x, uint16_t* dst, float* row_scales, int64_t rows, int cols,
                               void* stream) {
    if (rows <= 0 || cols <= 0) return;
    k_rowscale_f32_to_f16<false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, nullptr, dst, row_scales, cols);
    ck("cast_f32_to_f16_rowscaled");
}

void gather_f32_to_f16_rowscaled(const float* x, const int32_t* tok, uint16_t* dst, float* row_scales, int64_t rows,
                                 int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    k_rowscale_f32_to_f16<true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, tok, dst, row_scales, cols);
    ck("gather_f32_to_f16_rowscaled");
}

void gather_f16_rowscaled(const uint16_t* x_f16, const int32_t* tok, uint16_t* dst, float* row_scales, int64_t rows,
                          int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    k_gather_f16_rowscaled<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x_f16, tok, dst, row_scales, cols);
    ck("gather_f16_rowscaled");
}

void gather_f16_with_scales(const uint16_t* x_f16, const float* x_scales, const int32_t* tok, uint16_t* dst_f16,
                            float* dst_scales, int64_t rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const bool vec8 = (cols & 7) == 0 && (((uintptr_t) x_f16 & 15u) == 0) && (((uintptr_t) dst_f16 & 15u) == 0);
    const int units = vec8 ? (cols >> 3) : cols;
    const dim3 grid((unsigned) rows, (unsigned) ((units + 255) / 256));
    k_gather_f16_with_scales<<<grid, 256, 0, (cudaStream_t) stream>>>(x_f16, x_scales, tok, dst_f16, dst_scales, rows,
                                                                      cols);
    ck("gather_f16_with_scales");
}

void gather_f16_unscale(const uint16_t* x_f16, const float* x_scales, const int32_t* tok, uint16_t* dst_f16,
                        int64_t rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 grid((unsigned) rows, (unsigned) ((cols + 255) / 256));
    k_gather_f16_unscale<<<grid, 256, 0, (cudaStream_t) stream>>>(x_f16, x_scales, tok, dst_f16, rows, cols);
    ck("gather_f16_unscale");
}

void swiglu_interleaved_clamped_f16_rowscaled(const uint16_t* gu_f16, const float* x_scales, uint16_t* h_f16,
                                              float* h_scales, int64_t rows, int n_ff, float limit, void* stream) {
    if (rows <= 0 || n_ff <= 0) return;
    k_swiglu_f16_rowscaled<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(gu_f16, x_scales, h_f16, h_scales, n_ff,
                                                                              limit);
    ck("swiglu_interleaved_clamped_f16_rowscaled");
}

void rescale_f16_to_f32(const uint16_t* src_f16, const float* row_scales, float* dst_f32, int64_t rows, int cols,
                        void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const bool vec4 = (cols & 3) == 0 && (((uintptr_t) src_f16 & 7u) == 0) && (((uintptr_t) dst_f32 & 15u) == 0);
    const int units = vec4 ? (cols >> 2) : cols;
    const dim3 grid((unsigned) rows, (unsigned) ((units + 255) / 256));
    k_rescale_f16_to_f32<<<grid, 256, 0, (cudaStream_t) stream>>>(src_f16, row_scales, dst_f32, rows, cols);
    ck("rescale_f16_to_f32");
}

}  // namespace basalt::prefill::stq_fp16
