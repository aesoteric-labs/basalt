// Sparse MQA with an attention sink, the inverse RoPE of its output, and the RoPE tables: adapted from the
// DeepSeek-V4.1 attention graph (build_attention41) and ggml's rope_ext / rope_ext_back in the llama.cpp
// DeepSeek-V4.1 support.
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
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/kernels/mqa_chunk.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "cache_rows.cuh"
#include "mqa_tc.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace basalt::models::deepseek41 {

// ---- RoPE tables ------------------------------------------------------------------------------------------------

namespace {

float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * std::log((float) n_ctx_orig / (n_rot * 2.0f * 3.14159265358979323846f)) / (2.0f * std::log(base));
}

}  // namespace

RopeTable make_rope_table(float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast,
                          float beta_slow, int n_ctx_orig) {
    constexpr int n_dims = kAttnRopeDim;
    const float lo = std::max(0.0f, std::floor(yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base)));
    const float hi = std::min((float) (n_dims - 1), std::ceil(yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base)));
    const float theta_scale = std::pow(freq_base, -2.0f / n_dims);
    RopeTable t{};
    float extrap = 1.0f;
    for (int i = 0; i < n_dims / 2; ++i) {
        float step = freq_scale * extrap;
        if (ext_factor != 0.0f) {
            const float y = ((float) i - lo) / std::max(0.001f, hi - lo);
            const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
            step = step * (1.0f - ramp) + extrap * ramp;
        }
        t.step[i] = step;
        extrap *= theta_scale;
    }
    t.mscale = attn_factor;
    if (ext_factor != 0.0f) t.mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    return t;
}

RopeTable rope_table_window() { return make_rope_table(10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0); }

RopeTable rope_table_compressed(float freq_base, float factor, float beta_fast, float beta_slow, int n_ctx_orig) {
    const float freq_scale = 1.0f / factor;
    // the YaRN magnitude correction is cancelled, as the model's reference applies none
    const float attn_factor = 1.0f / (1.0f + 0.1f * std::log(1.0f / freq_scale));
    return make_rope_table(freq_base, freq_scale, 1.0f, attn_factor, beta_fast, beta_slow, n_ctx_orig);
}

namespace {

constexpr int kBlockThreads = 256;

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// One warp per row: the rope pairs of the last 64 dims.
__global__ void rope_rows_kernel(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos,
                                 RopeTable rope, bool inverse) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int row = blockIdx.x;
    const int i = threadIdx.x;  // pair
    if (row >= n_rows || i >= kAttnRopeDim / 2) return;
    float* p = rows + (size_t) row * row_stride + (row_stride - kAttnRopeDim) + 2 * i;
    float x0 = p[0], x1 = p[1];
    rotate_pair(x0, x1, (float) pos[row / rows_per_pos], rope.step[i], rope.mscale, inverse);
    p[0] = x0;
    p[1] = x1;
}

// ---- partial attention: one block per (chunk of 64 keys, group of HB heads, token) ---------------------------

// How a row type is read (mqa_chunk.cuh): Raw4 values 4i..4i+3 (i < 128) and Raw2 values 2i, 2i+1 (i < 256) as loaded, with
// their scale where the row has one; converted to float at use.
namespace mqa = basalt::kernels::mqa;
using mqa::NoScales;
static_assert(mqa::kChunk == kAttnChunk && mqa::kLatent == kAttnHeadDim && mqa::kThreads == kBlockThreads, "the shared chunk stage");
struct RowF32 {
    using Raw4 = float4;
    using Raw2 = float2;
    using Scales = NoScales;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static constexpr int kRowBytes = kAttnHeadDim * 4;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const float4*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) { k[0] = v.x; k[1] = v.y; k[2] = v.z; k[3] = v.w; }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
};
struct RowF16 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    using Scales = NoScales;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static constexpr int kRowBytes = kAttnHeadDim * 2;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint2*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        k[0] = a.x; k[1] = a.y; k[2] = b.x; k[3] = b.y;
    }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
        k[0] = f.x; k[1] = f.y;
    }
};
// ---- Compact 3-block/SM FP16 Tensor Core MQA kernels (helpers live in mqa_tc.cuh) ----
using mqa_tc::kTcHeads;
using mqa_tc::kTcTile;
using mqa_tc::kWinTilesMax;
using mqa_tc::MqaTcSmem;
using mqa_tc::mqa_tc_epilogue;
using mqa_tc::mqa_tc_loop;
using mqa_tc::mqa_tc_mod_pos;
static_assert(mqa_tc::kTcThreads == kBlockThreads, "TC MQA block thread count");

template <bool kPacked, bool kFused>
__global__ void __launch_bounds__(kBlockThreads, 3)
mqa_tc_kernel(MqaArgs a, int total_tiles, int n_splits, __half* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ MqaTcSmem sm;
    const int g = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int slot = kFused ? 0 : (int) blockIdx.z;
    const int head0 = g * kTcHeads;
    if (threadIdx.x == 0) {
        const bool sparse = a.sel != nullptr && a.n_sel > 0;
        sm.d = {
            static_cast<const uint8_t*>(a.win),
            static_cast<const uint8_t*>(a.comp),
            sparse ? (a.sel + (size_t) t * a.n_sel) : nullptr,
            a.win_n[t],
            mqa_tc_mod_pos(a.win_start[t], a.win_cap),
            a.win_cap,
            sparse ? a.n_sel : 0,
            sparse ? a.comp_limit[t] : 0,
        };
    }
    const int qpos_val = (kFused || a.apply_q_rope) ? a.pos[t] : 0;
    if (a.apply_q_rope && threadIdx.x < kAttnRopeDim / 2) {
        float c, s;
        mqa_tc::mqa_tc_sincos(qpos_val, a.rope.step[threadIdx.x], a.rope.mscale, false, c, s);
        sm.sp[2 * threadIdx.x] = c;
        sm.sp[2 * threadIdx.x + 1] = s;
    }
    __syncthreads();
    const int tile_beg = kFused ? 0 : (slot * total_tiles) / n_splits;
    const int tile_end = kFused ? total_tiles : ((slot + 1) * total_tiles) / n_splits;
    const float* q_ptr = a.q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim;
    float acc[8][4];
    const bool had_keys = mqa_tc_loop<kPacked, kFused>(sm, q_ptr, a.scale, tile_beg, tile_end,
                                                       kFused ? (a.sinks + head0) : nullptr, a.apply_q_rope, acc);
    float* out_h0 = (kFused && a.out) ? (a.out + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim) : nullptr;
    kernels::Q81Fm* out_q8_h0 =
        (kFused && a.out_q8)
            ? (static_cast<kernels::Q81Fm*>(a.out_q8) + ((size_t) t * kAttnHeads + head0) * (kAttnHeadDim / 32))
            : nullptr;
    float* mlp0 = kFused ? nullptr : (ml + (((size_t) t * kAttnHeads + head0) * n_splits + slot) * 2);
    __half* o0 = kFused ? nullptr : (o_part + (((size_t) t * kAttnHeads + head0) * n_splits + slot) * kAttnHeadDim);
    mqa_tc_epilogue<kFused>(sm, had_keys, acc, kFused ? qpos_val : 0, a.rope, out_h0, out_q8_h0, mlp0,
                            (size_t) n_splits * 2, o0, (size_t) n_splits * kAttnHeadDim);
}

template <bool kPacked, bool kFused>
__global__ void __launch_bounds__(kBlockThreads, 3)
mqa_tc_batch_kernel(MqaBatchArgs a, int row0, int total_tiles, int n_splits, __half* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ MqaTcSmem sm;
    const int g = (int) blockIdx.x;
    const int local_r = (int) blockIdx.y;
    const int slot = kFused ? 0 : (int) blockIdx.z;
    const int gr = row0 + local_r;
    const int head0 = g * kTcHeads;
    if (threadIdx.x == 0) {
        const MqaBatchSeg& sg = a.seg[a.row_seg[gr]];
        const int lt = a.row_local[gr];
        const bool sparse = a.sel != nullptr && a.n_sel > 0;
        sm.d = {
            static_cast<const uint8_t*>(sg.win),
            static_cast<const uint8_t*>(sg.comp),
            sparse ? (a.sel + (size_t) gr * a.n_sel) : nullptr,
            sg.dpos[2 * a.pos_stride + lt],
            mqa_tc_mod_pos(sg.dpos[a.pos_stride + lt], a.win_cap),
            a.win_cap,
            sparse ? a.n_sel : 0,
            sparse ? sg.dpos[3 * a.pos_stride + lt] : 0,
        };
    }
    const int qpos_val = (kFused || a.apply_q_rope) ? a.qpos[gr] : 0;
    if (a.apply_q_rope && threadIdx.x < kAttnRopeDim / 2) {
        float c, s;
        mqa_tc::mqa_tc_sincos(qpos_val, a.rope.step[threadIdx.x], a.rope.mscale, false, c, s);
        sm.sp[2 * threadIdx.x] = c;
        sm.sp[2 * threadIdx.x + 1] = s;
    }
    __syncthreads();
    const int tile_beg = kFused ? 0 : (slot * total_tiles) / n_splits;
    const int tile_end = kFused ? total_tiles : ((slot + 1) * total_tiles) / n_splits;
    const float* q_ptr = a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim;
    float acc[8][4];
    const bool had_keys = mqa_tc_loop<kPacked, kFused>(sm, q_ptr, a.scale, tile_beg, tile_end,
                                                       kFused ? (a.sinks + head0) : nullptr, a.apply_q_rope, acc);
    float* out_h0 = (kFused && a.out) ? (a.out + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim) : nullptr;
    kernels::Q81Fm* out_q8_h0 =
        (kFused && a.out_q8)
            ? (static_cast<kernels::Q81Fm*>(a.out_q8) + ((size_t) gr * kAttnHeads + head0) * (kAttnHeadDim / 32))
            : nullptr;
    float* mlp0 = kFused ? nullptr : (ml + (((size_t) local_r * kAttnHeads + head0) * n_splits + slot) * 2);
    __half* o0 = kFused ? nullptr : (o_part + (((size_t) local_r * kAttnHeads + head0) * n_splits + slot) * kAttnHeadDim);
    mqa_tc_epilogue<kFused>(sm, had_keys, acc, kFused ? qpos_val : 0, a.rope, out_h0, out_q8_h0, mlp0,
                            (size_t) n_splits * 2, o0, (size_t) n_splits * kAttnHeadDim);
}

template <bool kPacked, bool kFused>
__global__ void __launch_bounds__(kBlockThreads, 3)
mqa_tc_batch_dev_kernel(MqaBatchDevArgs a, int row0, int total_tiles, int n_splits, __half* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ MqaTcSmem sm;
    const int g = (int) blockIdx.x;
    const int local_r = (int) blockIdx.y;
    const int slot = kFused ? 0 : (int) blockIdx.z;
    const int gr = row0 + local_r;
    const int head0 = g * kTcHeads;
    if (threadIdx.x == 0) {
        const int si = (int) a.row_seg[gr];
        const int lt = (int) a.row_local[gr];
        const int32_t* dpos = a.seg_dpos[si] + a.dpos_layer_offset;
        const bool sparse = a.sel != nullptr && a.n_sel > 0;
        sm.d = {
            static_cast<const uint8_t*>(a.seg_win[si]),
            sparse ? static_cast<const uint8_t*>(a.seg_comp[si]) : nullptr,
            sparse ? (a.sel + (size_t) gr * a.n_sel) : nullptr,
            dpos[2 * a.pos_stride + lt],
            mqa_tc_mod_pos(dpos[a.pos_stride + lt], a.win_cap),
            a.win_cap,
            sparse ? a.n_sel : 0,
            sparse ? dpos[3 * a.pos_stride + lt] : 0,
        };
    }
    const int qpos_val = (kFused || a.apply_q_rope) ? a.qpos[gr] : 0;
    if (a.apply_q_rope && threadIdx.x < kAttnRopeDim / 2) {
        float c, s;
        mqa_tc::mqa_tc_sincos(qpos_val, a.rope.step[threadIdx.x], a.rope.mscale, false, c, s);
        sm.sp[2 * threadIdx.x] = c;
        sm.sp[2 * threadIdx.x + 1] = s;
    }
    __syncthreads();
    const int tile_beg = kFused ? 0 : (slot * total_tiles) / n_splits;
    const int tile_end = kFused ? total_tiles : ((slot + 1) * total_tiles) / n_splits;
    const float* q_ptr = a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim;
    float acc[8][4];
    const bool had_keys = mqa_tc_loop<kPacked, kFused>(sm, q_ptr, a.scale, tile_beg, tile_end,
                                                       kFused ? (a.sinks + head0) : nullptr, a.apply_q_rope, acc);
    float* out_h0 = (kFused && a.out) ? (a.out + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim) : nullptr;
    kernels::Q81Fm* out_q8_h0 =
        (kFused && a.out_q8)
            ? (static_cast<kernels::Q81Fm*>(a.out_q8) + ((size_t) gr * kAttnHeads + head0) * (kAttnHeadDim / 32))
            : nullptr;
    float* mlp0 = kFused ? nullptr : (ml + (((size_t) local_r * kAttnHeads + head0) * n_splits + slot) * 2);
    __half* o0 = kFused ? nullptr : (o_part + (((size_t) local_r * kAttnHeads + head0) * n_splits + slot) * kAttnHeadDim);
    mqa_tc_epilogue<kFused>(sm, had_keys, acc, kFused ? qpos_val : 0, a.rope, out_h0, out_q8_h0, mlp0,
                            (size_t) n_splits * 2, o0, (size_t) n_splits * kAttnHeadDim);
}

__device__ __forceinline__ void fill_q_rope_cs(float* q_cs, int qpos, const RopeTable& rope, int tid) {
    if (tid < kAttnRopeDim / 2) {
        float s, c;
        sincosf((float) qpos * rope.step[tid], &s, &c);
        q_cs[2 * tid] = c * rope.mscale;
        q_cs[2 * tid + 1] = s * rope.mscale;
    }
}

__device__ __forceinline__ float4 apply_q_rope_f4(float4 v, int e4, const float* q_cs) {
    if (e4 >= kAttnNopeDim / 4) {
        const int p0 = (e4 - kAttnNopeDim / 4) * 2;
        const float c0 = q_cs[2 * p0], s0 = q_cs[2 * p0 + 1];
        const float c1 = q_cs[2 * p0 + 2], s1 = q_cs[2 * p0 + 3];
        const float vx = v.x * c0 - v.y * s0;
        const float vy = v.x * s0 + v.y * c0;
        const float vz = v.z * c1 - v.w * s1;
        const float vw = v.z * s1 + v.w * c1;
        v = make_float4(vx, vy, vz, vw);
    }
    return v;
}

// Blocks [0, n_win) are window chunks (rows of type W, indexing the ring), the rest compressed chunks (rows of type C,
// indexing the selected ids).
template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads) mqa_partial_kernel(MqaArgs a, int n_win, int n_chunks_total, float* o_part,
                                                                    float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ float q_cs[kAttnRopeDim];
    __shared__ int rowid[kAttnChunk];

    if (a.apply_q_rope) fill_q_rope_cs(q_cs, a.pos[t], a.rope, tid);
    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            if (j < a.win_n[t]) {
                const int cap = a.win_cap;
                r = (int) (((int64_t) a.win_start[t] + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) t * a.n_sel + j];
            if (id >= 0 && id < a.comp_limit[t]) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) {
        float4 v = qg[i];
        if (a.apply_q_rope) v = apply_q_rope_f4(v, i & 127, q_cs);
        qs[i] = v;
    }
    __syncthreads();

    float* o0 = o_part + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(kWindow ? a.win : a.comp), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads) mqa_partial_batch_kernel(MqaBatchArgs a, int row0, int n_win,
                                                                          int n_chunks_total, float* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int local_r = blockIdx.z;
    const int gr = row0 + local_r;
    const int tid = threadIdx.x;
    const MqaBatchSeg& sg = a.seg[a.row_seg[gr]];
    const int lt = a.row_local[gr];

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ float q_cs[kAttnRopeDim];
    __shared__ int rowid[kAttnChunk];

    if (a.apply_q_rope) fill_q_rope_cs(q_cs, a.qpos[gr], a.rope, tid);
    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int wn = sg.dpos[2 * a.pos_stride + lt];
            if (j < wn) {
                const int ws = sg.dpos[a.pos_stride + lt];
                const int cap = a.win_cap;
                r = (int) (((int64_t) ws + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) gr * a.n_sel + j];
            const int lim = sg.dpos[3 * a.pos_stride + lt];
            if (id >= 0 && id < lim) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) {
        float4 v = qg[i];
        if (a.apply_q_rope) v = apply_q_rope_f4(v, i & 127, q_cs);
        qs[i] = v;
    }
    __syncthreads();

    float* o0 = o_part + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(kWindow ? sg.win : sg.comp), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

template <class W, class C, int HB>
__global__ void __launch_bounds__(kBlockThreads)
mqa_partial_batch_dev_kernel(MqaBatchDevArgs a, int row0, int n_win, int n_chunks_total, float* o_part, float* ml) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int local_r = blockIdx.z;
    const int gr = row0 + local_r;
    const int tid = threadIdx.x;
    const int si = (int) a.row_seg[gr];
    const int lt = (int) a.row_local[gr];
    const int32_t* dpos = a.seg_dpos[si] + a.dpos_layer_offset;

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ float sc[HB][kAttnChunk];
    __shared__ float q_cs[kAttnRopeDim];
    __shared__ int rowid[kAttnChunk];

    if (a.apply_q_rope) fill_q_rope_cs(q_cs, a.qpos[gr], a.rope, tid);
    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int wn = dpos[2 * a.pos_stride + lt];
            if (j < wn) {
                const int ws = dpos[a.pos_stride + lt];
                const int cap = a.win_cap;
                r = (int) (((int64_t) ws + j) % cap);
                if (r < 0) r += cap;
            }
        } else if (j < a.n_sel) {
            const int id = a.sel[(size_t) gr * a.n_sel + j];
            const int lim = dpos[3 * a.pos_stride + lt];
            if (id >= 0 && id < lim) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0);
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) gr * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kBlockThreads) {
        float4 v = qg[i];
        if (a.apply_q_rope) v = apply_q_rope_f4(v, i & 127, q_cs);
        qs[i] = v;
    }
    __syncthreads();

    float* o0 = o_part + (((size_t) local_r * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    const void* base = kWindow ? a.seg_win[si] : a.seg_comp[si];
    mqa::chunk<W, C, HB, 0>(kWindow, static_cast<const uint8_t*>(base), a.scale, qs, sc, rowid, mlp0,
                    (size_t) n_chunks_total * 2, o0, (size_t) n_chunks_total * kAttnHeadDim);
}

// ---- merge of the chunks with the sink, then the inverse RoPE -------------------------------------------------

__global__ void __launch_bounds__(256) mqa_merge_kernel(const float* o_part, const float* ml, int n_chunks,
                                                        const float* sinks, const int32_t* pos, RopeTable rope,
                                                        float* out, kernels::Q81Fm* out_q8) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * kAttnHeads + h;
    float2 o[1];
    mqa::merge<1, false>(o_part + head * n_chunks * kAttnHeadDim, 0, ml + head * n_chunks * 2, 0, n_chunks, sinks + h, nullptr, o);
    float acc0 = o[0].x, acc1 = o[0].y;
    const int d = 2 * tid;
    if (d >= kAttnNopeDim) rotate_pair(acc0, acc1, (float) pos[t], rope.step[(d - kAttnNopeDim) / 2], rope.mscale, true);
    if (out != nullptr) reinterpret_cast<float2*>(out + head * kAttnHeadDim)[tid] = make_float2(acc0, acc1);
    if (out_q8 != nullptr)
        kernels::q8_1_store_fm_pair(acc0, acc1, out_q8, head * (kAttnHeadDim / 32) + (size_t) (tid >> 4), tid & 15);
}

// Merge of normalized FP16 split-K partials with the sink, then inverse RoPE.
__global__ void __launch_bounds__(256) mqa_merge_fp16_kernel(const __half* o_part, const float* ml, int n_chunks,
                                                             const float* sinks, const int32_t* pos, RopeTable rope,
                                                             float* out, kernels::Q81Fm* out_q8) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * kAttnHeads + h;
    const float* mlp = ml + head * n_chunks * 2;
    const __half* oh = o_part + head * n_chunks * kAttnHeadDim;
    const float sink = sinks[h];
    float M = sink;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, mlp[2 * c]);
    float denom = expf(sink - M);
    float acc0 = 0.f, acc1 = 0.f;
    for (int c = 0; c < n_chunks; ++c) {
        const float m = mlp[2 * c];
        if (m == -INFINITY) continue;
        const float w = mlp[2 * c + 1] * expf(m - M);
        if (w == 0.f) continue;
        denom += w;
        const float2 v = __half22float2(reinterpret_cast<const __half2*>(oh + (size_t) c * kAttnHeadDim)[tid]);
        acc0 = fmaf(v.x, w, acc0);
        acc1 = fmaf(v.y, w, acc1);
    }
    const float inv = 1.0f / denom;
    acc0 *= inv;
    acc1 *= inv;
    const int d = 2 * tid;
    if (d >= kAttnNopeDim) rotate_pair(acc0, acc1, (float) pos[t], rope.step[(d - kAttnNopeDim) / 2], rope.mscale, true);
    if (out != nullptr) reinterpret_cast<float2*>(out + head * kAttnHeadDim)[tid] = make_float2(acc0, acc1);
    if (out_q8 != nullptr)
        kernels::q8_1_store_fm_pair(acc0, acc1, out_q8, head * (kAttnHeadDim / 32) + (size_t) (tid >> 4), tid & 15);
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int sm_count_dev() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    if (dev >= 0 && dev < 64) {
        int s = cached[dev].load(std::memory_order_relaxed);
        if (s > 0) return s;
        if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && s > 0) {
            cached[dev].store(s, std::memory_order_relaxed);
            return s;
        }
        (void) cudaGetLastError();
        return 1;
    }
    int s = 0;
    if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || s <= 0) {
        (void) cudaGetLastError();
        return 1;
    }
    return s;
}

// 8 heads a block where the launch still fits one block per SM (the short windows: twice the blocks, each half the
// work), else 16; the heads of a block share no sums, so both give the same bits
template <class W, class C>
void launch_partial(const MqaArgs& a, int n_win, int n_total, float* o_part, float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * a.n_tokens <= sms)
        kernels::launch_pdl(mqa_partial_kernel<W, C, 8>, dim3(n_total, kAttnHeads / 8, a.n_tokens), dim3(kBlockThreads),
                            0, s, a, n_win, n_total, o_part, ml);
    else
        kernels::launch_pdl(mqa_partial_kernel<W, C, 16>, dim3(n_total, kAttnHeads / 16, a.n_tokens),
                            dim3(kBlockThreads), 0, s, a, n_win, n_total, o_part, ml);
    check_launch("mqa_partial");
}

template <class W, class C>
void launch_partial_batch(const MqaBatchArgs& a, int row0, int tile_rows, int n_win, int n_total, float* o_part,
                          float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * tile_rows <= sms)
        kernels::launch_pdl(mqa_partial_batch_kernel<W, C, 8>, dim3(n_total, kAttnHeads / 8, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    else
        kernels::launch_pdl(mqa_partial_batch_kernel<W, C, 16>, dim3(n_total, kAttnHeads / 16, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    check_launch("mqa_partial_batch");
}

template <class W, class C>
void launch_partial_batch_dev(const MqaBatchDevArgs& a, int row0, int tile_rows, int n_win, int n_total, float* o_part,
                              float* ml, cudaStream_t s) {
    const int sms = sm_count_dev();
    if (n_total * (kAttnHeads / 8) * tile_rows <= sms)
        kernels::launch_pdl(mqa_partial_batch_dev_kernel<W, C, 8>, dim3(n_total, kAttnHeads / 8, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    else
        kernels::launch_pdl(mqa_partial_batch_dev_kernel<W, C, 16>, dim3(n_total, kAttnHeads / 16, tile_rows),
                            dim3(kBlockThreads), 0, s, a, row0, n_win, n_total, o_part, ml);
    check_launch("mqa_partial_batch_dev");
}

}  // namespace

void rope_rows(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos, const RopeTable& rope,
               bool inverse, void* stream) {
    kernels::launch_pdl(rope_rows_kernel, dim3(n_rows), dim3(32), 0, (cudaStream_t) stream, rows, n_rows, row_stride,
                        rows_per_pos, pos, rope, inverse);
    check_launch("rope_rows");
}

namespace {
int win_chunks() { return (kAttnWindow + kAttnChunk - 1) / kAttnChunk; }
int sel_chunks(int n_sel) { return (n_sel + kAttnChunk - 1) / kAttnChunk; }

template <bool kPacked>
void launch_tc_single(const MqaArgs& a, int total_tiles, int n_splits, float* workspace, cudaStream_t s) {
    constexpr int kGroups = kAttnHeads / kTcHeads;
    if (n_splits == 1) {
        kernels::launch_pdl(mqa_tc_kernel<kPacked, true>, dim3(kGroups, a.n_tokens), dim3(kBlockThreads), 0, s, a,
                            total_tiles, 1, nullptr, nullptr);
        check_launch("mqa_tc_fused");
        return;
    }
    __half* o_part = reinterpret_cast<__half*>(workspace);
    float* ml = workspace + (size_t) a.n_tokens * kAttnHeads * n_splits * (kAttnHeadDim / 2);
    kernels::launch_pdl(mqa_tc_kernel<kPacked, false>, dim3(kGroups, a.n_tokens, n_splits), dim3(kBlockThreads), 0, s,
                        a, total_tiles, n_splits, o_part, ml);
    check_launch("mqa_tc_partial");
    kernels::launch_pdl(mqa_merge_fp16_kernel, dim3(kAttnHeads, a.n_tokens), dim3(256), 0, s, o_part, ml, n_splits,
                        a.sinks, a.pos, a.rope, a.out, static_cast<kernels::Q81Fm*>(a.out_q8));
    check_launch("mqa_merge_fp16");
}

template <bool kPacked>
void launch_tc_batch(const MqaBatchArgs& a, int ws_cap, int total_tiles, int max_chunks, int n_splits, float* workspace,
                     cudaStream_t s) {
    constexpr int kGroups = kAttnHeads / kTcHeads;
    if (n_splits == 1) {
        kernels::launch_pdl(mqa_tc_batch_kernel<kPacked, true>, dim3(kGroups, a.n_rows), dim3(kBlockThreads), 0, s, a,
                            0, total_tiles, 1, nullptr, nullptr);
        check_launch("mqa_tc_fused_batch");
        return;
    }
    const int eff_cap = mqa_tc::mqa_tc_eff_cap(ws_cap, a.n_rows, max_chunks, n_splits);
    for (int r0 = 0; r0 < a.n_rows; r0 += eff_cap) {
        const int tr = std::min(eff_cap, a.n_rows - r0);
        __half* o_part = reinterpret_cast<__half*>(workspace);
        float* ml = workspace + (size_t) tr * kAttnHeads * n_splits * (kAttnHeadDim / 2);
        kernels::launch_pdl(mqa_tc_batch_kernel<kPacked, false>, dim3(kGroups, tr, n_splits), dim3(kBlockThreads), 0, s,
                            a, r0, total_tiles, n_splits, o_part, ml);
        check_launch("mqa_tc_partial_batch");
        float* out_t = a.out ? (a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim) : nullptr;
        kernels::Q81Fm* out_q8_t =
            a.out_q8 ? (static_cast<kernels::Q81Fm*>(a.out_q8) + (size_t) r0 * kAttnHeads * (kAttnHeadDim / 32))
                     : nullptr;
        kernels::launch_pdl(mqa_merge_fp16_kernel, dim3(kAttnHeads, tr), dim3(256), 0, s, o_part, ml, n_splits, a.sinks,
                            a.qpos + r0, a.rope, out_t, out_q8_t);
        check_launch("mqa_merge_fp16");
    }
}

template <bool kPacked>
void launch_tc_batch_dev(const MqaBatchDevArgs& a, int ws_cap, int total_tiles, int max_chunks, int n_splits,
                         float* workspace, cudaStream_t s) {
    constexpr int kGroups = kAttnHeads / kTcHeads;
    if (n_splits == 1) {
        kernels::launch_pdl(mqa_tc_batch_dev_kernel<kPacked, true>, dim3(kGroups, a.n_rows), dim3(kBlockThreads), 0, s,
                            a, 0, total_tiles, 1, nullptr, nullptr);
        check_launch("mqa_tc_fused_batch_dev");
        return;
    }
    const int eff_cap = mqa_tc::mqa_tc_eff_cap(ws_cap, a.n_rows, max_chunks, n_splits);
    for (int r0 = 0; r0 < a.n_rows; r0 += eff_cap) {
        const int tr = std::min(eff_cap, a.n_rows - r0);
        __half* o_part = reinterpret_cast<__half*>(workspace);
        float* ml = workspace + (size_t) tr * kAttnHeads * n_splits * (kAttnHeadDim / 2);
        kernels::launch_pdl(mqa_tc_batch_dev_kernel<kPacked, false>, dim3(kGroups, tr, n_splits), dim3(kBlockThreads),
                            0, s, a, r0, total_tiles, n_splits, o_part, ml);
        check_launch("mqa_tc_partial_batch_dev");
        float* out_t = a.out ? (a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim) : nullptr;
        kernels::Q81Fm* out_q8_t =
            a.out_q8 ? (static_cast<kernels::Q81Fm*>(a.out_q8) + (size_t) r0 * kAttnHeads * (kAttnHeadDim / 32))
                     : nullptr;
        kernels::launch_pdl(mqa_merge_fp16_kernel, dim3(kAttnHeads, tr), dim3(256), 0, s, o_part, ml, n_splits, a.sinks,
                            a.qpos + r0, a.rope, out_t, out_q8_t);
        check_launch("mqa_merge_fp16");
    }
}
}  // namespace

size_t sparse_mqa_workspace_floats(int n_tokens, int n_sel) {
    const size_t n_chunks = (size_t) win_chunks() + sel_chunks(n_sel);
    return (size_t) n_tokens * kAttnHeads * n_chunks * (kAttnHeadDim + 2);
}

void sparse_mqa(const MqaArgs& a, float* workspace, void* stream) {
    if (a.n_tokens < 1 || a.n_tokens > kAttnMaxTokens) throw std::invalid_argument("sparse_mqa: n_tokens");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa: n_sel");
    if (a.win_cap < 1) throw std::invalid_argument("sparse_mqa: win_cap");
    if (!a.out && !a.out_q8) throw std::invalid_argument("sparse_mqa: null out and out_q8");
    if (!a.pos) throw std::invalid_argument("sparse_mqa: null pos");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    const int eff_sel = sparse ? a.n_sel : 0;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(eff_sel);
    const int total_tiles = kWinTilesMax + (eff_sel + kTcTile - 1) / kTcTile;

    // window and compressed chunks share one launch
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;
    if (w == LatentType::Fp8 && c == LatentType::Fp4) {
        const int n_splits = mqa_tc::choose_tc_splits(a.n_tokens, eff_sel, n_chunks, sm_count_dev());
        launch_tc_single<true>(a, total_tiles, n_splits, workspace, s);
        return;
    }
    if (w == LatentType::F16 && c == LatentType::F16) {
        const int n_splits = mqa_tc::choose_tc_splits(a.n_tokens, eff_sel, n_chunks, sm_count_dev());
        launch_tc_single<false>(a, total_tiles, n_splits, workspace, s);
        return;
    }
    float* o_part = workspace;
    float* ml = workspace + (size_t) a.n_tokens * kAttnHeads * n_chunks * kAttnHeadDim;
    if (w == LatentType::F16 && c == LatentType::F32) launch_partial<RowF16, RowF32>(a, nw, n_chunks, o_part, ml, s);
    else if (w == LatentType::F32 && c == LatentType::F32) launch_partial<RowF32, RowF32>(a, nw, n_chunks, o_part, ml, s);
    else throw std::invalid_argument("sparse_mqa: latent types");
    kernels::launch_pdl(mqa_merge_kernel, dim3(kAttnHeads, a.n_tokens), dim3(256), 0, s, o_part, ml, n_chunks, a.sinks,
                        a.pos, a.rope, a.out, static_cast<kernels::Q81Fm*>(a.out_q8));
    check_launch("mqa_merge");
}

void sparse_mqa_batch(const MqaBatchArgs& a, int ws_cap, float* workspace, void* stream) {
    if (a.n_rows < 1 || a.n_rows > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch: n_rows");
    if (a.n_segs < 1 || a.n_segs > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch: n_segs");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa_batch: n_sel");
    if (a.win_cap < 1 || a.pos_stride < 1 || ws_cap < 1) throw std::invalid_argument("sparse_mqa_batch: bad stride/cap");
    if (!a.out && !a.out_q8) throw std::invalid_argument("sparse_mqa_batch: null out and out_q8");
    if (!a.qpos) throw std::invalid_argument("sparse_mqa_batch: null qpos");
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    for (int r = 0; r < a.n_rows; ++r) {
        const int si = a.row_seg[r];
        if (si >= a.n_segs || a.row_local[r] >= a.pos_stride || a.seg[si].win == nullptr || a.seg[si].dpos == nullptr ||
            (sparse && a.seg[si].comp == nullptr))
            throw std::invalid_argument("sparse_mqa_batch: bad segment");
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int eff_sel = sparse ? a.n_sel : 0;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(eff_sel);
    const int total_tiles = kWinTilesMax + (eff_sel + kTcTile - 1) / kTcTile;
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;

    if (w == LatentType::Fp8 && c == LatentType::Fp4) {
        const int n_splits = mqa_tc::choose_tc_splits(a.n_rows, eff_sel, n_chunks, sm_count_dev());
        launch_tc_batch<true>(a, ws_cap, total_tiles, n_chunks, n_splits, workspace, s);
        return;
    }
    if (w == LatentType::F16 && c == LatentType::F16) {
        const int n_splits = mqa_tc::choose_tc_splits(a.n_rows, eff_sel, n_chunks, sm_count_dev());
        launch_tc_batch<false>(a, ws_cap, total_tiles, n_chunks, n_splits, workspace, s);
        return;
    }

    for (int r0 = 0; r0 < a.n_rows; r0 += ws_cap) {
        const int tr = std::min(ws_cap, a.n_rows - r0);
        float* o_part = workspace;
        float* ml = workspace + (size_t) tr * kAttnHeads * n_chunks * kAttnHeadDim;
        if (w == LatentType::F16 && c == LatentType::F32) launch_partial_batch<RowF16, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else if (w == LatentType::F32 && c == LatentType::F32) launch_partial_batch<RowF32, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else throw std::invalid_argument("sparse_mqa_batch: latent types");
        float* out_t = a.out ? (a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim) : nullptr;
        kernels::Q81Fm* out_q8_t =
            a.out_q8 ? (static_cast<kernels::Q81Fm*>(a.out_q8) + (size_t) r0 * kAttnHeads * (kAttnHeadDim / 32))
                     : nullptr;
        kernels::launch_pdl(mqa_merge_kernel, dim3(kAttnHeads, tr), dim3(256), 0, s, o_part, ml, n_chunks, a.sinks,
                            a.qpos + r0, a.rope, out_t, out_q8_t);
        check_launch("mqa_merge");
    }
}

void sparse_mqa_batch_dev(const MqaBatchDevArgs& a, int ws_cap, float* workspace, void* stream) {
    if (a.n_rows < 1 || a.n_rows > kAttnMaxRows) throw std::invalid_argument("sparse_mqa_batch_dev: n_rows");
    if (a.n_sel > 512 || a.n_sel < 0) throw std::invalid_argument("sparse_mqa_batch_dev: n_sel");
    if (a.win_cap < 1 || a.pos_stride < 1 || ws_cap < 1) throw std::invalid_argument("sparse_mqa_batch_dev: bad stride/cap");
    if (!a.out && !a.out_q8) throw std::invalid_argument("sparse_mqa_batch_dev: null out and out_q8");
    if (!a.qpos) throw std::invalid_argument("sparse_mqa_batch_dev: null qpos");
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    if (!a.seg_win || !a.seg_dpos || !a.row_seg || !a.row_local || (sparse && !a.seg_comp))
        throw std::invalid_argument("sparse_mqa_batch_dev: null device table");
    cudaStream_t s = (cudaStream_t) stream;
    const int eff_sel = sparse ? a.n_sel : 0;
    const int nw = win_chunks();
    const int n_chunks = nw + sel_chunks(eff_sel);
    const int total_tiles = kWinTilesMax + (eff_sel + kTcTile - 1) / kTcTile;
    const LatentType w = a.win_type,
                     c = sparse ? a.comp_type : w == LatentType::Fp8 ? LatentType::Fp4 : w == LatentType::F16 ? LatentType::F16 : LatentType::F32;

    if (w == LatentType::Fp8 && c == LatentType::Fp4) {
        const int n_splits = mqa_tc::choose_tc_splits(a.n_rows, eff_sel, n_chunks, sm_count_dev());
        launch_tc_batch_dev<true>(a, ws_cap, total_tiles, n_chunks, n_splits, workspace, s);
        return;
    }
    if (w == LatentType::F16 && c == LatentType::F16) {
        const int n_splits = mqa_tc::choose_tc_splits(a.n_rows, eff_sel, n_chunks, sm_count_dev());
        launch_tc_batch_dev<false>(a, ws_cap, total_tiles, n_chunks, n_splits, workspace, s);
        return;
    }

    for (int r0 = 0; r0 < a.n_rows; r0 += ws_cap) {
        const int tr = std::min(ws_cap, a.n_rows - r0);
        float* o_part = workspace;
        float* ml = workspace + (size_t) tr * kAttnHeads * n_chunks * kAttnHeadDim;
        if (w == LatentType::F16 && c == LatentType::F32) launch_partial_batch_dev<RowF16, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else if (w == LatentType::F32 && c == LatentType::F32) launch_partial_batch_dev<RowF32, RowF32>(a, r0, tr, nw, n_chunks, o_part, ml, s);
        else throw std::invalid_argument("sparse_mqa_batch_dev: latent types");
        float* out_t = a.out ? (a.out + (size_t) r0 * kAttnHeads * kAttnHeadDim) : nullptr;
        kernels::Q81Fm* out_q8_t =
            a.out_q8 ? (static_cast<kernels::Q81Fm*>(a.out_q8) + (size_t) r0 * kAttnHeads * (kAttnHeadDim / 32))
                     : nullptr;
        kernels::launch_pdl(mqa_merge_kernel, dim3(kAttnHeads, tr), dim3(256), 0, s, o_part, ml, n_chunks, a.sinks,
                            a.qpos + r0, a.rope, out_t, out_q8_t);
        check_launch("mqa_merge");
    }
}

}  // namespace basalt::models::deepseek41
