// Row norms: a weighted RMSNorm over one fp32 row per block, and the same norm fused behind the
// hyper-connection collapse (hc_pre), so the collapsed row never makes a round trip through memory before it is
// normalised.
#include "basalt/kernels/row_norm.hpp"

#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxVec = 8;    // float4 per thread: n <= 4 * kMaxVec * kThreads

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Stage: normalise the row held in v (this thread's float4 columns threadIdx.x + c*kThreads) and write it. The sum
// of squares runs warp then block in a fixed order.
template <int kVecs, bool kEmitQ8 = false>
__device__ __forceinline__ void rms_scale_store(float4 (&v)[kVecs], int n, const float* __restrict__ w, float eps,
                                                float* __restrict__ out, Q81Fm* __restrict__ out_q8, int tok,
                                                float* red) {
    const int n4 = n >> 2;
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
        if (threadIdx.x + c * kThreads < n4) {
            ss = fmaf(v[c].x, v[c].x, ss);
            ss = fmaf(v[c].y, v[c].y, ss);
            ss = fmaf(v[c].z, v[c].z, ss);
            ss = fmaf(v[c].w, v[c].w, ss);
        }
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += red[i];
    const float scale = rsqrtf(t / (float) n + eps);
    const int lane8 = (int) (threadIdx.x & 7);
    const size_t q8_row = kEmitQ8 ? (size_t) tok * (size_t) (n >> 5) : 0;
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            // the weight row has no 16-byte alignment guarantee
            const float4 wv = make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
            y = make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z, v[c].w * scale * wv.w);
            reinterpret_cast<float4*>(out)[i] = y;
        }
        if constexpr (kEmitQ8) q8_1_store_fm_f4(y, out_q8, q8_row + (size_t) (i >> 3), lane8, i < n4);
    }
}

template <int kVecs, bool kEmitQ8 = false>
__global__ void __launch_bounds__(kThreads, 2)
rms_norm_rows_kernel(const float* x, const float* __restrict__ w, int n, float eps,
                     float* __restrict__ out, Q81Fm* __restrict__ out_q8) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float red[kThreads / 32];
    const int n4 = n >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * n);
    float4 v[kVecs];
#pragma unroll
    for (int c = 0; c < kVecs; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) v[c] = xr[i];
    }
    rms_scale_store<kVecs, kEmitQ8>(v, n, w, eps, out + (size_t) blockIdx.x * n, out_q8, (int) blockIdx.x, red);
}

// Stage: collapse the four hyper-connection streams of one token with pre[0..3] (the arithmetic of hc_pre), store
// the collapsed row when requested, and normalise it.
template <bool SaveCur, bool kEmitQ8 = false>
__global__ void __launch_bounds__(kThreads)
hc_pre_rms_norm_kernel(const float* x, const float* pre, int pre_stride,
                       const float* __restrict__ w, int n, float eps, float* __restrict__ cur,
                       float* __restrict__ out, Q81Fm* __restrict__ out_q8) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float red[kThreads / 32];
    const int t = blockIdx.x, n4 = n >> 2;
    float p[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) p[s] = pre[(size_t) t * pre_stride + s];
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * kHcMult * n);
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) {
            float4 acc = xv[i];
            acc.x *= p[0]; acc.y *= p[0]; acc.z *= p[0]; acc.w *= p[0];
#pragma unroll
            for (int s = 1; s < kHcMult; ++s) {
                const float4 q = xv[(size_t) s * n4 + i];
                acc.x = fmaf(q.x, p[s], acc.x); acc.y = fmaf(q.y, p[s], acc.y);
                acc.z = fmaf(q.z, p[s], acc.z); acc.w = fmaf(q.w, p[s], acc.w);
            }
            v[c] = acc;
            if constexpr (SaveCur) reinterpret_cast<float4*>(cur + (size_t) t * n)[i] = acc;
        }
    }
    rms_scale_store<kMaxVec, kEmitQ8>(v, n, w, eps, out + (size_t) t * n, out_q8, t, red);
}

// One thread a row, in double and in index order: the arithmetic of the host loop this replaced, term for term.
__global__ void layernorm_affine_rows_kernel(const float* x, const float* __restrict__ w,
                                            const float* __restrict__ b, int n_tokens, int n, float eps,
                                            float* __restrict__ out) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= n_tokens) return;
    const float* r = x + (size_t) t * n;
    float* d = out + (size_t) t * n;
    double mean = 0;
    for (int i = 0; i < n; ++i) mean += r[i];
    mean /= n;
    double var = 0;
    for (int i = 0; i < n; ++i) {
        const double dv = (double) r[i] - mean;
        var += dv * dv;
    }
    var /= n;
    const double inv = 1.0 / sqrt(var + (double) eps);
    for (int i = 0; i < n; ++i) d[i] = (float) (((double) r[i] - mean) * inv * (double) w[i] + (double) b[i]);
}

void check_geometry(int n) {
    if (n % 4 || n > 4 * kMaxVec * kThreads) throw std::invalid_argument("row norm: unsupported width");
}

}  // namespace

void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
    if (n_tokens <= 0) return;
    check_geometry(n);
    const auto kernel = n <= 5 * 4 * kThreads ? rms_norm_rows_kernel<5, false> : rms_norm_rows_kernel<kMaxVec, false>;
    launch_pdl(kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, x, w, n, eps, out,
               static_cast<Q81Fm*>(nullptr));
    if (!stream) cudaStreamSynchronize(nullptr);
}

void rms_norm_rows_q8(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* out_q8,
                      void* stream) {
    if (!out_q8) {
        rms_norm_rows(x, w, n_tokens, n, eps, out, stream);
        return;
    }
    if (n_tokens <= 0) return;
    check_geometry(n);
    if (n % 32 != 0) throw std::invalid_argument("rms_norm_rows_q8: n must be a multiple of 32");
    const auto kernel = n <= 5 * 4 * kThreads ? rms_norm_rows_kernel<5, true> : rms_norm_rows_kernel<kMaxVec, true>;
    launch_pdl(kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, x, w, n, eps, out,
               static_cast<Q81Fm*>(out_q8));
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream) {
    if (n_tokens <= 0) return;
    check_geometry(n);
    const auto kernel = cur ? hc_pre_rms_norm_kernel<true, false> : hc_pre_rms_norm_kernel<false, false>;
    launch_pdl(kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, x, pre, pre_stride, w, n, eps, cur,
               out, static_cast<Q81Fm*>(nullptr));
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_pre_rms_norm_q8(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n,
                        float eps, float* cur, float* out, void* out_q8, void* stream) {
    if (!out_q8) {
        hc_pre_rms_norm(x, pre, pre_stride, w, n_tokens, n, eps, cur, out, stream);
        return;
    }
    if (n_tokens <= 0) return;
    check_geometry(n);
    if (n % 32 != 0) throw std::invalid_argument("hc_pre_rms_norm_q8: n must be a multiple of 32");
    const auto kernel = cur ? hc_pre_rms_norm_kernel<true, true> : hc_pre_rms_norm_kernel<false, true>;
    launch_pdl(kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, x, pre, pre_stride, w, n, eps, cur,
               out, static_cast<Q81Fm*>(out_q8));
    if (!stream) cudaStreamSynchronize(nullptr);
}

void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream) {
    if (n <= 0 || n > 4096) throw std::invalid_argument("layernorm: unsupported width");
    const int threads = 128, blocks = (n_tokens + threads - 1) / threads;
    launch_pdl(layernorm_affine_rows_kernel, dim3(blocks), dim3(threads), 0, (cudaStream_t) stream, x, w, b, n_tokens, n,
               eps, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
