// src/prefill/stq_fp16_gemm.cu - see include/basalt/prefill/stq_fp16_gemm.hpp.
// FP16-accumulate Tensor Core prefill kernels for dequantized STQ/EXL3 experts:
// - Path A helpers: row-scaled FP16 cast/gather, fused inverse-scale clamped SwiGLU + row-scaling, FP16->FP32 rescale.
// - Path B kernels: grouped disjoint-tile BM={32,64,96,128} mma.m16n8k16.f16 with per-K=32 FP32 flush and fused
//   interleaved clamped-SwiGLU->FP16 epilogue (gate/up) or direct FP32 output (down).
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

constexpr int kBN = 128;
constexpr int kBK = 32;
constexpr int kST = 3;

template <int BM>
constexpr int smem_bytes() {
    return kST * (BM + kBN) * kBK * (int) sizeof(uint16_t);
}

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

// ------------------------------------------------------------------------------------ Path A row-scaling kernels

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

// ------------------------------------------------------------------------------------ Path B grouped kMmaHalfAcc

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ int sw64(int row, int col16) { return row * 64 + ((col16 ^ ((row >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(su(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma_f16_k16(uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2,
                                            uint32_t a3, uint32_t b0, uint32_t b1, uint32_t c0, uint32_t c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
#endif

struct GroupedKernelArgs {
    int n_experts;
    const uint16_t* w[kMaxGroupedExperts];
    const int32_t* tok[kMaxGroupedExperts];
    int32_t a_off[kMaxGroupedExperts];
    int32_t out_off[kMaxGroupedExperts];
    int32_t rows[kMaxGroupedExperts];
    int32_t tile_off[kMaxGroupedExperts];
    const uint16_t* a_f16;
    const float* a_scales;
    uint16_t* out_f16;
    float* out_f32;
    int K;
    int N;          // 2*n_ff for gate/up, n_embd for down
    float limit;
};

template <int BM, int WM, int WN, bool FUSED_SWIGLU>
__device__ __forceinline__ void grouped_mma_halfacc_stage(unsigned bx, unsigned by, unsigned tid_u, uint8_t* smem,
                                                          const GroupedKernelArgs& p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TM = BM / WM;
    constexpr int TN = kBN / WN;
    constexpr int MI = TM / 16;
    constexpr int NI = TN / 8;
    constexpr int kStageBytesA = BM * 64;
    constexpr int kStageBytesB = kBN * 64;
    static_assert(WM * WN == 8 && TM % 16 == 0 && TN % 16 == 0, "8-warp tile geometry");

    const int n_tile = (int) bx;
    const int m_tile_global = (int) by;
    int ex = 0;
    for (int j = 1; j < p.n_experts; ++j)
        if (m_tile_global >= p.tile_off[j]) ex = j;
    const int m0 = (m_tile_global - p.tile_off[ex]) * BM;
    const int n0 = n_tile * kBN;
    const int exp_rows = p.rows[ex];
    const int nvalid_m = min(BM, exp_rows - m0);
    if (nvalid_m <= 0) return;

    const uint16_t* const w_ptr = p.w[ex];
    const int32_t* const tok_ptr = p.tok[ex];
    const int32_t a_off = p.a_off[ex];
    const int32_t out_off = p.out_off[ex];
    const int K = p.K;
    const int N = p.N;
    const int k_tiles = K / kBK;

    uint8_t* const sa = smem;
    uint8_t* const sb = smem + kST * kStageBytesA;

    const int tid = (int) tid_u;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WN;
    const int wn = warp % WN;

    auto load_stage = [&](int st, int kt) {
        const int k0 = kt * kBK;
        uint8_t* const da = sa + st * kStageBytesA;
        uint8_t* const db = sb + st * kStageBytesB;
#pragma unroll
        for (int e = tid; e < BM * 4; e += 256) {
            const int r = e >> 2;
            const int col16 = e & 3;
            const bool valid = r < nvalid_m;
            const int src_r = valid ? (tok_ptr ? tok_ptr[m0 + r] : (a_off + m0 + r)) : 0;
            cp16z(da + sw64(r, col16), p.a_f16 + (size_t) src_r * (size_t) K + (size_t) (k0 + col16 * 8), valid);
        }
#pragma unroll
        for (int e = tid; e < kBN * 4; e += 256) {
            const int r = e >> 2;
            const int col16 = e & 3;
            const bool valid = (n0 + r) < N;
            cp16z(db + sw64(r, col16), w_ptr + (size_t) (valid ? (n0 + r) : 0) * (size_t) K + (size_t) (k0 + col16 * 8),
                  valid);
        }
        cp_commit();
    };

#pragma unroll
    for (int st = 0; st < kST - 1; ++st) {
        if (st < k_tiles) load_stage(st, st);
        else cp_commit();
    }

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }

    const int a_row_l = lane & 15;
    const int a_c16_l = lane >> 4;
    const int b_row_l = (lane & 7) + ((lane >> 4) << 3);
    const int b_c16_l = (lane >> 3) & 1;

    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_wait<kST - 2>();
        __syncthreads();
        const int next_kt = kt + kST - 1;
        if (next_kt < k_tiles) load_stage(next_kt % kST, next_kt);
        else cp_commit();

        const int st = kt % kST;
        const uint8_t* const ca = sa + st * kStageBytesA;
        const uint8_t* const cb = sb + st * kStageBytesB;

#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int ar = wm * TM + mi * 16 + a_row_l;
            uint32_t af0[4], af1[4];
            ldsm4(af0[0], af0[1], af0[2], af0[3], su(ca + sw64(ar, a_c16_l)));
            ldsm4(af1[0], af1[1], af1[2], af1[3], su(ca + sw64(ar, 2 + a_c16_l)));
#pragma unroll
            for (int ni2 = 0; ni2 < NI; ni2 += 2) {
                const int br = wn * TN + ni2 * 8 + b_row_l;
                uint32_t bk0[4], bk1[4];
                ldsm4(bk0[0], bk0[1], bk0[2], bk0[3], su(cb + sw64(br, b_c16_l)));
                ldsm4(bk1[0], bk1[1], bk1[2], bk1[3], su(cb + sw64(br, 2 + b_c16_l)));
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int ni = ni2 + q;
                    uint32_t h0 = 0u, h1 = 0u;
                    mma_f16_k16(h0, h1, af0[0], af0[1], af0[2], af0[3], bk0[2 * q], bk0[2 * q + 1], 0u, 0u);
                    mma_f16_k16(h0, h1, af1[0], af1[1], af1[2], af1[3], bk1[2 * q], bk1[2 * q + 1], h0, h1);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                    acc[mi][ni][0] += f0.x;
                    acc[mi][ni][1] += f0.y;
                    acc[mi][ni][2] += f1.x;
                    acc[mi][ni][3] += f1.y;
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    const int g = lane >> 2;
    const int c4 = lane & 3;

#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int r_lo = m0 + wm * TM + mi * 16 + g;
        const int r_hi = r_lo + 8;
        const bool ok_lo = r_lo < exp_rows;
        const bool ok_hi = r_hi < exp_rows;
        float sc_lo = 1.0f, sc_hi = 1.0f;
        if (p.a_scales) {
            if (ok_lo) sc_lo = p.a_scales[tok_ptr ? tok_ptr[r_lo] : (a_off + r_lo)];
            if (ok_hi) sc_hi = p.a_scales[tok_ptr ? tok_ptr[r_hi] : (a_off + r_hi)];
        }
        if constexpr (FUSED_SWIGLU) {
            // Interleaved gate/up layout: columns (2*c, 2*c+1) land in (acc[0], acc[1]) of the same lane.
            const int n_ff = N >> 1;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int feat = (n0 >> 1) + ((wn * TN) >> 1) + ni * 4 + c4;
                if (feat < n_ff) {
                    if (ok_lo) {
                        const float v = clamped_swiglu(acc[mi][ni][0] * sc_lo, acc[mi][ni][1] * sc_lo, p.limit);
                        p.out_f16[(size_t) (out_off + r_lo) * (size_t) n_ff + (size_t) feat] =
                            __half_as_ushort(__float2half_rn(v));
                    }
                    if (ok_hi) {
                        const float v = clamped_swiglu(acc[mi][ni][2] * sc_hi, acc[mi][ni][3] * sc_hi, p.limit);
                        p.out_f16[(size_t) (out_off + r_hi) * (size_t) n_ff + (size_t) feat] =
                            __half_as_ushort(__float2half_rn(v));
                    }
                }
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int col = n0 + wn * TN + ni * 8 + 2 * c4;
                if (col + 1 < N) {
                    if (ok_lo) {
                        *reinterpret_cast<float2*>(p.out_f32 + (size_t) (out_off + r_lo) * (size_t) N + (size_t) col) =
                            make_float2(acc[mi][ni][0] * sc_lo, acc[mi][ni][1] * sc_lo);
                    }
                    if (ok_hi) {
                        *reinterpret_cast<float2*>(p.out_f32 + (size_t) (out_off + r_hi) * (size_t) N + (size_t) col) =
                            make_float2(acc[mi][ni][2] * sc_hi, acc[mi][ni][3] * sc_hi);
                    }
                }
            }
        }
    }
#else
    (void) bx; (void) by; (void) tid_u; (void) smem; (void) p;
#endif
}

template <int BM, int WM, int WN, bool FUSED_SWIGLU, int MIN_BLK = (BM == 128 ? 1 : 2)>
__global__ __launch_bounds__(256, MIN_BLK) void k_grouped_mma_halfacc(const __grid_constant__ GroupedKernelArgs p) {
    extern __shared__ __align__(128) uint8_t smem[];
    grouped_mma_halfacc_stage<BM, WM, WN, FUSED_SWIGLU>(blockIdx.x, blockIdx.y, threadIdx.x, smem, p);
}

void ensure_smem_opt_in() {
    static std::atomic<bool> done[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    if (done[dev].load(std::memory_order_acquire)) return;
    constexpr int kNeed = smem_bytes<128>();
    const cudaError_t e0 = cudaFuncSetAttribute(k_grouped_mma_halfacc<128, 4, 2, true>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, kNeed);
    const cudaError_t e1 = cudaFuncSetAttribute(k_grouped_mma_halfacc<128, 4, 2, false>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, kNeed);
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
        basalt::log::error("basalt", "prefill stq_fp16: shared-memory opt-in failed: %s",
                           cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
        std::exit(1);
    }
    done[dev].store(true, std::memory_order_release);
}

template <bool FUSED_SWIGLU>
void launch_grouped_mma(const GroupedKernelArgs& ka, const StqTilePlan& plan, cudaStream_t st) {
    if (plan.total_m_tiles <= 0) return;
    const unsigned gx = (unsigned) ((ka.N + kBN - 1) / kBN);
    const unsigned gy = (unsigned) plan.total_m_tiles;
    const dim3 grid(gx, gy);
    switch (plan.bm) {
        case 128:
            ensure_smem_opt_in();
            k_grouped_mma_halfacc<128, 4, 2, FUSED_SWIGLU><<<grid, 256, smem_bytes<128>(), st>>>(ka);
            break;
        case 96:
            k_grouped_mma_halfacc<96, 2, 4, FUSED_SWIGLU><<<grid, 256, smem_bytes<96>(), st>>>(ka);
            break;
        case 64:
            k_grouped_mma_halfacc<64, 2, 4, FUSED_SWIGLU><<<grid, 256, smem_bytes<64>(), st>>>(ka);
            break;
        default:
            k_grouped_mma_halfacc<32, 2, 4, FUSED_SWIGLU><<<grid, 256, smem_bytes<32>(), st>>>(ka);
            break;
    }
    ck(FUSED_SWIGLU ? "grouped_gu_swiglu_f16" : "grouped_down_f16");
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

void grouped_gu_swiglu_f16(const StqGroupedGuArgs& args, void* stream) {
    if (args.n_experts <= 0 || args.n_embd <= 0 || args.n_ff <= 0) return;
    if ((args.n_embd % kBK) != 0 || (((uintptr_t) args.x_f16 & 15u) != 0)) {
        basalt::log::error("basalt", "prefill stq_fp16: grouped_gu_swiglu_f16 requires K%%32==0 and 16B alignment");
        std::exit(1);
    }
    const int n = args.n_experts < kMaxGroupedExperts ? args.n_experts : kMaxGroupedExperts;
    int rlist[kMaxGroupedExperts] = {};
    for (int j = 0; j < n; ++j) {
        if (args.rows[j] > 0 && (((uintptr_t) args.w_gu[j] & 15u) != 0)) {
            basalt::log::error("basalt", "prefill stq_fp16: grouped_gu_swiglu_f16 weight pointer must be 16B aligned");
            std::exit(1);
        }
        rlist[j] = args.rows[j];
    }
    const StqTilePlan plan = plan_grouped_tiles(rlist, n);
    GroupedKernelArgs ka{};
    ka.n_experts = n;
    for (int j = 0; j < n; ++j) {
        ka.w[j] = args.w_gu[j];
        ka.tok[j] = args.tok_idx[j];
        ka.a_off[j] = args.x_row_off[j];
        ka.out_off[j] = args.h_row_off[j];
        ka.rows[j] = args.rows[j];
        ka.tile_off[j] = plan.expert_m_tile_off[j];
    }
    ka.a_f16 = args.x_f16;
    ka.a_scales = args.x_scales;
    ka.out_f16 = args.h_f16;
    ka.K = args.n_embd;
    ka.N = 2 * args.n_ff;
    ka.limit = args.clamp_limit;
    launch_grouped_mma<true>(ka, plan, (cudaStream_t) stream);
}

void grouped_down_f16(const StqGroupedDownArgs& args, void* stream) {
    if (args.n_experts <= 0 || args.n_embd <= 0 || args.n_ff <= 0) return;
    if ((args.n_ff % kBK) != 0 || (args.n_embd & 1) != 0 || (((uintptr_t) args.h_f16 & 15u) != 0) ||
        (((uintptr_t) args.out_f32 & 7u) != 0)) {
        basalt::log::error("basalt", "prefill stq_fp16: grouped_down_f16 alignment/shape precondition failed");
        std::exit(1);
    }
    const int n = args.n_experts < kMaxGroupedExperts ? args.n_experts : kMaxGroupedExperts;
    int rlist[kMaxGroupedExperts] = {};
    for (int j = 0; j < n; ++j) {
        if (args.rows[j] > 0 && (((uintptr_t) args.w_dn[j] & 15u) != 0)) {
            basalt::log::error("basalt", "prefill stq_fp16: grouped_down_f16 weight pointer must be 16B aligned");
            std::exit(1);
        }
        rlist[j] = args.rows[j];
    }
    const StqTilePlan plan = plan_grouped_tiles(rlist, n);
    GroupedKernelArgs ka{};
    ka.n_experts = n;
    for (int j = 0; j < n; ++j) {
        ka.w[j] = args.w_dn[j];
        ka.tok[j] = nullptr;
        ka.a_off[j] = args.h_row_off[j];
        ka.out_off[j] = args.out_row_off[j];
        ka.rows[j] = args.rows[j];
        ka.tile_off[j] = plan.expert_m_tile_off[j];
    }
    ka.a_f16 = args.h_f16;
    ka.a_scales = args.h_scales;
    ka.out_f32 = args.out_f32;
    ka.K = args.n_ff;
    ka.N = args.n_embd;
    launch_grouped_mma<false>(ka, plan, (cudaStream_t) stream);
}

}  // namespace basalt::prefill::stq_fp16
