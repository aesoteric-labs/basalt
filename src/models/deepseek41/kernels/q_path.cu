// DeepSeek-V4.1 query path: wq_a, q_norm, wq_b, RoPE on the last 64 dims of each head (build_attention41 in the
// llama.cpp DeepSeek-V4.1 support).
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/dense_dispatch.hpp"
#include "cache_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::deepseek41 {
namespace {

// y = x * rsqrt(mean(x^2) + eps) * w, in place, one block per row, and y's q8_1 blocks (n is a multiple of 32: a warp
// holds whole blocks).
__global__ void __launch_bounds__(256) rms_norm_rows_kernel(float* x, const float* w, int n, float eps,
                                                            kernels::Q81Fm* xq) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    float* row = x + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss = fmaf(row[i], row[i], ss);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float part[8];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float scale = rsqrtf(tot / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        const float y = row[i] * scale * w[i];
        row[i] = y;
        kernels::q8_1_store_fm(y, xq, ((size_t) blockIdx.x * n + i) / 32, threadIdx.x & 31);
    }
}

// Fused q_norm_q8_1 (blockIdx.y == 0) + kv_window_batch_dev (blockIdx.y == 1) in one PDL launch.
// Preserves the exact thread mapping, reduction order, RoPE rotation, and FP8/FP16 ring store of both kernels.
__global__ void __launch_bounds__(kLatent)
q_norm_kv_window_batch_dev_kernel(float* qr, const float* q_norm, kernels::Q81Fm* qr_q8, const float* kv_raw,
                                  const float* kv_norm, const int32_t* pos, const float* freq,
                                  void* const* layer_rings, const uint8_t* row_seg, bool kv_packed, float eps) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = (int) blockIdx.x;
    const int c = (int) threadIdx.x;
    if (blockIdx.y == 0) {
        __shared__ float part[8];
        float* row = qr + (size_t) t * kAttnQRank;
        if (c < 256) {
            float ss = 0.f;
            for (int i = c; i < kAttnQRank; i += 256) ss = fmaf(row[i], row[i], ss);
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if ((c & 31) == 0) part[c >> 5] = ss;
        }
        __syncthreads();
        if (c < 256) {
            float tot = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) tot += part[i];
            const float scale = rsqrtf(tot / (float) kAttnQRank + eps);
            for (int i = c; i < kAttnQRank; i += 256) {
                const float y = row[i] * scale * q_norm[i];
                row[i] = y;
                kernels::q8_1_store_fm(y, qr_q8, ((size_t) t * kAttnQRank + i) / 32, c & 31);
            }
        }
        return;
    }

    __shared__ float sh[kLatent];
    __shared__ float red[16];
    const float* raw = kv_raw + (size_t) t * kLatent;
    const float v = raw[c];
    float ws = v * v;
#pragma unroll
    for (int o = 16; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if ((c & 31) == 0) red[c >> 5] = ws;
    __syncthreads();
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += red[i];
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * kv_norm[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    const int32_t p = pos[t];
    if (c >= kLatent - kRopeDim) {
        const int pair = (c - (kLatent - kRopeDim)) >> 1;
        const float x0 = sh[kLatent - kRopeDim + 2 * pair];
        const float x1 = sh[kLatent - kRopeDim + 2 * pair + 1];
        float sv, cv;
        sincosf((float) p * freq[pair], &sv, &cv);
        o = (c & 1) ? (x0 * sv + x1 * cv) : (x0 * cv - x1 * sv);
    }
    uint8_t* ring = static_cast<uint8_t*>(layer_rings[row_seg[t]]);
    const size_t slot = (size_t) (p % kWindowSlots);
    if (kv_packed) rows::put_fp8(o, c, kLatent, ring + slot * kWinRowBytes);
    else reinterpret_cast<__half*>(ring)[slot * kLatent + c] = __float2half(o);
}

}  // namespace

size_t q_path_scratch_bytes(int n_tokens) { return kernels::native_q8_1_bytes(kAttnQRank, n_tokens); }

void q_norm_q8_1(float* qr, const float* q_norm, float rms_eps, int n_tokens, void* qr_q8_1, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnBatchDevMaxRows) throw std::invalid_argument("q_norm_q8_1: n_tokens");
    kernels::launch_pdl(rms_norm_rows_kernel, dim3(n_tokens), dim3(256), 0, (cudaStream_t) stream, qr, q_norm,
                        kAttnQRank, rms_eps, static_cast<kernels::Q81Fm*>(qr_q8_1));
}

void q_norm_q8_1_kv_window_batch_dev(float* qr, const float* q_norm, void* qr_q8_1, const float* kv_raw,
                                     const float* kv_norm, const int32_t* pos, const float* freq,
                                     void* const* layer_rings, const uint8_t* row_seg, bool kv_packed, float rms_eps,
                                     int n_tokens, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnBatchDevMaxRows)
        throw std::invalid_argument("q_norm_q8_1_kv_window_batch_dev: n_tokens");
    if (!layer_rings || !row_seg)
        throw std::invalid_argument("q_norm_q8_1_kv_window_batch_dev: null device table");
    kernels::launch_pdl(q_norm_kv_window_batch_dev_kernel, dim3((unsigned) n_tokens, 2u), dim3(kLatent), 0,
                        (cudaStream_t) stream, qr, q_norm, static_cast<kernels::Q81Fm*>(qr_q8_1), kv_raw, kv_norm, pos,
                        freq, layer_rings, row_seg, kv_packed, rms_eps);
}

void q_latent(const void* x_q8_1, const QPathWeights& w, int n_tokens, float* qr, void* qr_q8_1, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnBatchDevMaxRows) throw std::invalid_argument("q_latent: n_tokens");
    ds41_dense_proj(w.wq_a_type, w.wq_a, x_q8_1, qr, kAttnEmbd, kAttnQRank, n_tokens, stream);
    q_norm_q8_1(qr, w.q_norm, w.rms_eps, n_tokens, qr_q8_1, stream);
}

void q_heads_proj(const QPathWeights& w, int n_tokens, const void* qr_q8_1, float* q, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnBatchDevMaxRows) throw std::invalid_argument("q_heads_proj: n_tokens");
    ds41_dense_proj(w.wq_b_type, w.wq_b, qr_q8_1, q, kAttnQRank, kAttnHeads * kAttnHeadDim, n_tokens, stream);
}

void q_heads(const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope, const void* qr_q8_1,
             float* q, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnBatchDevMaxRows) throw std::invalid_argument("q_heads: n_tokens");
    q_heads_proj(w, n_tokens, qr_q8_1, q, stream);
    rope_rows(q, n_tokens * kAttnHeads, kAttnHeadDim, kAttnHeads, pos, rope, false, stream);
}

void q_path(const void* x_q8_1, const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope,
            void* qr_q8_1, float* qr, float* q, void* stream) {
    q_latent(x_q8_1, w, n_tokens, qr, qr_q8_1, stream);
    q_heads(w, n_tokens, pos, rope, qr_q8_1, q, stream);
}

}  // namespace basalt::models::deepseek41
