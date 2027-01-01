// src/models/deepseek41/ops.cu - small device helpers for the DeepSeek layer loop.
#include "models/deepseek41/ops.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/deepseek41/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace basalt::models::deepseek41 {
namespace {

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};

__global__ void k_add(const float* a, const float* b, float* out, int n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_wsum(const float* rows, const float* w, int n_rows, int n, float* out) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = 0; k < n_rows; ++k) s += w[k] * rows[(size_t) k * n + i];
    out[i] = s;
}

__global__ void k_wsum_ptrs(RowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = (k < n_rows && r.p[k] != nullptr) ? r.p[k][i] : 0.f;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows && r.p[k] != nullptr) s += ((r.unit_w_mask & (1u << k)) ? 1.f : w[k]) * v[k];
    out[i] = add ? s + add[i] : s;
}

__global__ void k_wsum_window(WindowRowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = t * n_rows + k;
        v[k] = (k < n_rows && r.p[idx] != nullptr) ? r.p[idx][i] : 0.f;
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = t * n_rows + k;
        if (k < n_rows && r.p[idx] != nullptr) {
            const float wk = (r.unit_w_mask[idx >> 6] & (1ull << (idx & 63))) ? 1.f : w[idx];
            s += wk * v[k];
        }
    }
    out[(size_t) t * n + i] = add ? s + add[(size_t) t * n + i] : s;
}

__global__ void k_copy_words(const int* src, int* dst, int n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

template <int N>
struct PutWords {
    int w[N];
};

template <int N>
__global__ void k_put_words(const PutWords<N> s, int* dst, int n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

__global__ void k_copy_rows(const float4* src, float4* __restrict__ dst, int n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_stage_rows_q8_1(const float* __restrict__ x, float* __restrict__ dst_host,
                                  Q81Block* __restrict__ dst_q8, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    dst_host[i] = xi;
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = kernels::q8_1_quant(xi, d, amax);
    const int ib = i >> 5, iqs = i & 31;
    dst_q8[ib].qs[iqs] = q;
    if (iqs == 0) dst_q8[ib].ds = kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ void broadcast_streams_block(const float4* __restrict__ src, float4* __restrict__ dst,
                                                        int n4, int bx, int tx, int bdim, int t) {
    const int i = bx * bdim + tx;
    if (i >= n4) return;
    const float4 v = src[(size_t) t * n4 + i];
    float4* row = dst + (size_t) t * kHcMult * n4;
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) row[(size_t) s * n4 + i] = v;
}

__global__ void k_broadcast_streams(const float4* __restrict__ src, float4* __restrict__ dst, int n4) {
    broadcast_streams_block(src, dst, n4, blockIdx.x, threadIdx.x, blockDim.x, blockIdx.y);
}

constexpr int kArgmaxBlocks = 64;
struct ArgmaxWs {
    float val[kArgmaxBlocks];
    int idx[kArgmaxBlocks];
    unsigned done;
};

// First largest value wins on ties (lowest index), as a sequential scan with a strict > does.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// Each block scans a strided slice of row `row`; the last block of `row` to finish reduces its block results.
__device__ __forceinline__ void argmax_row_stage(const float* x, int n, int row, int bx, int gdim_x, int bdim_x, int tx,
                                                 int* out, ArgmaxWs* ws) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ bool last;
    const float* rx = x + (size_t) row * (size_t) n;
    ArgmaxWs* rws = ws + row;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = bx * bdim_x + tx; i < n; i += gdim_x * bdim_x)
        if (better(rx[i], i, bv, bi)) bv = rx[i], bi = i;
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if ((tx & 31) == 0) sv[tx >> 5] = bv, si[tx >> 5] = bi;
    __syncthreads();
    if (tx < 32) {
        const int nw = bdim_x >> 5;
        bv = tx < nw ? sv[tx] : -INFINITY;
        bi = tx < nw ? si[tx] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (tx == 0) {
            rws->val[bx] = bv;
            rws->idx[bx] = bi;
            __threadfence();
            last = atomicInc(&rws->done, (unsigned) (gdim_x - 1)) == (unsigned) (gdim_x - 1);
        }
    }
    __syncthreads();
    if (!last || tx >= 32) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = tx; b < gdim_x; b += 32) {
        const float v = *(volatile float*) &rws->val[b];
        const int i = *(volatile int*) &rws->idx[b];
        if (better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (tx == 0) out[row] = bi == 0x7fffffff ? 0 : bi;
}

__global__ void k_argmax(const float* x, int n, int* out, ArgmaxWs* ws) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    argmax_row_stage(x, n, (int) blockIdx.y, (int) blockIdx.x, (int) gridDim.x, (int) blockDim.x, (int) threadIdx.x,
                     out, ws);
}

}  // namespace

size_t argmax_workspace_bytes() { return sizeof(ArgmaxWs); }

size_t argmax_rows_workspace_bytes(int max_rows) {
    return (size_t) (max_rows > 0 ? max_rows : 1) * sizeof(ArgmaxWs);
}

void argmax_index(const float* x, int n, int32_t* out, void* ws, void* stream) {
    if (n <= 0) return;
    kernels::launch_pdl(k_argmax, dim3(kArgmaxBlocks, 1), dim3(256), 0, (cudaStream_t) stream, x, n, out,
                        (ArgmaxWs*) ws);
}

void weighted_sum_window(const WindowRowPtrs& rows, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* add) {
    kernels::launch_pdl(k_wsum_window, dim3((n + 255) / 256, n_tokens), dim3(256), 0, (cudaStream_t) stream, rows, w,
                        n_rows, n, out, add);
}

void argmax_rows(const float* x, int n_rows, int n, int32_t* out, void* ws, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    kernels::launch_pdl(k_argmax, dim3(kArgmaxBlocks, (unsigned) n_rows), dim3(256), 0, (cudaStream_t) stream, x, n,
                        out, (ArgmaxWs*) ws);
}

void copy_words(const void* src, void* dst, int n_words, void* stream) {
    kernels::launch_pdl(k_copy_words, dim3(1), dim3(64), 0, (cudaStream_t) stream, (const int*) src, (int*) dst,
                        n_words);
}

void put_words(const void* src, void* dst, int n_words, void* stream) {
    if (n_words <= kPutWords) {
        PutWords<kPutWords> s{};
        std::memcpy(s.w, src, (size_t) n_words * 4);
        kernels::launch_pdl(k_put_words<kPutWords>, dim3(1), dim3(kPutWords), 0, (cudaStream_t) stream, s, (int*) dst,
                            n_words);
        return;
    }
    for (int w0 = 0; w0 < n_words; w0 += kPutWordsWide) {
        const int n = std::min(kPutWordsWide, n_words - w0);
        PutWords<kPutWordsWide> s;
        std::memcpy(s.w, (const int*) src + w0, (size_t) n * 4);
        kernels::launch_pdl(k_put_words<kPutWordsWide>, dim3(1), dim3(1024), 0, (cudaStream_t) stream, s,
                            (int*) dst + w0, n);
    }
}

void copy_rows(const float* src, float* dst, int n, void* stream) {
    const int n4 = n / 4;
    kernels::launch_pdl(k_copy_rows, dim3((n4 + 255) / 256), dim3(256), 0, (cudaStream_t) stream,
                        reinterpret_cast<const float4*>(src), reinterpret_cast<float4*>(dst), n4);
}

void stage_rows_q8_1(const float* x, float* dst_host, void* dst_q8_1, int n_tokens, int n_embd, void* stream) {
    const int n = n_tokens * n_embd;
    if (n <= 0) return;
    k_stage_rows_q8_1<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dst_host,
                                                                          static_cast<Q81Block*>(dst_q8_1), n);
}

void broadcast_streams(const float* src, float* dst, int n_tokens, int n_embd, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int n4 = n_embd / 4;
    k_broadcast_streams<<<dim3((n4 + 255) / 256, (unsigned) n_tokens), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src), reinterpret_cast<float4*>(dst), n4);
}

void weighted_sum_row_ptrs(const RowPtrs& rows, const float* w, int n_rows, int n, float* out, void* stream,
                           const float* add) {
    kernels::launch_pdl(k_wsum_ptrs, dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t) stream, rows, w, n_rows, n,
                        out, add);
}

void weighted_sum_rows(const float* rows, const float* w, int n_rows, int n, float* out, void* stream) {
    kernels::launch_pdl(k_wsum, dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t) stream, rows, w, n_rows, n, out);
}

void rms_norm(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
    rms_norm_rows(x, w, n_tokens, n, eps, out, stream);
}

void add_inplace(float* out, const float* a, int n, void* stream) { add(out, a, out, n, stream); }

void add(const float* a, const float* b, float* out, int n, void* stream) {
    kernels::launch_pdl(k_add, dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t) stream, a, b, out, n);
}

void preload_ds41_ops_miss_kernels() {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, k_put_words<kPutWords>);
    (void) cudaFuncGetAttributes(&attr, k_put_words<kPutWordsWide>);
    (void) cudaFuncGetAttributes(&attr, k_wsum_window);
    (void) cudaGetLastError();
}

}  // namespace basalt::models::deepseek41
