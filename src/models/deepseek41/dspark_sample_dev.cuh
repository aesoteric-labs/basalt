// src/models/deepseek41/dspark_sample_dev.cuh - shared device helpers for DSpark argmax and stochastic sampling
// (shared by dspark_kernels.cu and dspark_cand_kernels.cu; no __global__ kernels).
#pragma once

#include "models/deepseek41/dspark_kernels.hpp"

#include "../../kernels/cuda/philox.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::deepseek41::dspark_dev {

constexpr int kMarkovRank = 256;
constexpr int kBatchArgmaxBlocks = 128;

struct BatchArgmaxWs {
    float val[kBatchArgmaxBlocks];
    int32_t idx[kBatchArgmaxBlocks];
    unsigned done;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void dspark_argmax_slot_dev(const float* __restrict__ x, int n_vocab,
                                                       int32_t* __restrict__ out_tok, BatchArgmaxWs* __restrict__ ws) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    __shared__ bool last;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n_vocab; i += (int) (gridDim.x * blockDim.x)) {
        const float v = x[i];
        if (argmax_better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = (int) (blockDim.x >> 5);
        bv = (int) threadIdx.x < nw ? sv[threadIdx.x] : -INFINITY;
        bi = (int) threadIdx.x < nw ? si[threadIdx.x] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (threadIdx.x == 0) {
            ws->val[blockIdx.x] = bv;
            ws->idx[blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = (int) threadIdx.x; b < (int) gridDim.x; b += 32) {
        const float v = *(volatile float*) &ws->val[b];
        const int i = *(volatile int32_t*) &ws->idx[b];
        if (argmax_better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (threadIdx.x == 0) *out_tok = bi;
}

constexpr int kSamplePerLane = 32;                                 // logits per lane, in registers
constexpr int kSampleWarpSpan = 32 * kSamplePerLane;               // 1,024 logits per warp
constexpr int kSampleWarps = 4;
constexpr int kSampleBlockSpan = kSampleWarps * kSampleWarpSpan;   // 4,096 logits per block
constexpr int kSampleMaxBlocks = 64;                               // covers n_vocab <= 262,144

__device__ __forceinline__ int ds_sample_k(int32_t top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kDsparkQMax) ? (int) top_k : kDsparkQMax;
    if (k > n_vocab) k = n_vocab;
    return k < 1 ? 1 : k;
}

__device__ __forceinline__ void ds_take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void ds_warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        ds_take_first(bv, bi, ov, oi);
    }
}

template <typename Sink>
__device__ __forceinline__ void ds_warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                    Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        ds_take_first(bv, bi, hv[1], hi[1]);
        ds_warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000);
                }
            }
        }
    }
}

// Single-warp tail shared by full-vocab and candidate-scoped sampling: applies top_p -> min_p -> temperature ->
// FP64 softmax over `sel_ids[0..n_valid)`, exports `(q_ids_out, q_p_out)`, and draws `*pick_out` via Philox.
__device__ __forceinline__ void dspark_sample_finalize_dev(int32_t* sel_ids, float* sel_logit, double* ex, int n_valid,
                                                           const DsparkDrawMeta& m, int step_i,
                                                           int32_t* __restrict__ pick_out,
                                                           int32_t* __restrict__ q_ids_out,
                                                           float* __restrict__ q_p_out) {
    const int lane = (int) (threadIdx.x & 31);
    if (n_valid == 0) {
        if (lane == 0) {
            sel_ids[0] = 0;
            sel_logit[0] = 0.0f;
        }
        n_valid = 1;
    }
    __syncwarp();

    if (!(m.temperature > 0.0f)) {
        for (int i = lane; i < kDsparkQMax; i += 32) {
            q_ids_out[i] = i == 0 ? sel_ids[0] : -1;
            q_p_out[i] = i == 0 ? 1.0f : 0.0f;
        }
        if (lane == 0) *pick_out = sel_ids[0];
        return;
    }

    int n_keep = n_valid;
    const float mx = sel_logit[0];
    if (m.top_p < 1.0f && n_keep > 1) {
        for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) {
            for (int i = 0; i < n_keep; ++i) sum += ex[i];
        }
        sum = __shfl_sync(0xffffffffu, sum, 0);
        __syncwarp();
        for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = n_keep;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if (cum >= (double) m.top_p) {
                    cut = i + 1;
                    break;
                }
            }
        }
        cut = __shfl_sync(0xffffffffu, cut, 0);
        const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
        if (cut < mk) cut = mk < n_keep ? mk : n_keep;
        if (cut < n_keep) n_keep = cut;
        __syncwarp();
    }
    if (m.min_p > 0.0f && n_keep > 1) {
        const float thresh = mx + logf(m.min_p);
        for (int i = 1; i < n_keep; ++i) {
            if (sel_logit[i] < thresh) {
                n_keep = i;
                break;
            }
        }
    }
    const float inv_t = 1.0f / m.temperature;
    if (inv_t != 1.0f) {
        for (int i = lane; i < n_keep; i += 32) sel_logit[i] *= inv_t;
        __syncwarp();
    }
    const float smx = sel_logit[0];
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0) {
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    }
    sum = __shfl_sync(0xffffffffu, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = sum > 0.0 ? ex[i] / sum : (i == 0 ? 1.0 : 0.0);
    __syncwarp();

    for (int i = lane; i < kDsparkQMax; i += 32) {
        q_ids_out[i] = i < n_keep ? sel_ids[i] : -1;
        q_p_out[i] = i < n_keep ? (float) ex[i] : 0.0f;
    }
    if (lane == 0) {
        const float u = basalt::kernels::philox_uniform(
            m.seed, (uint64_t) (m.pos + 1 + step_i), basalt::kernels::kPhiloxDraft);
        double cum = 0.0;
        int pi = n_keep - 1;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((double) u < cum) {
                pi = i;
                break;
            }
        }
        *pick_out = sel_ids[pi];
    }
}

__device__ __forceinline__ void dspark_sample_part_dev(const float* __restrict__ logits, int n_vocab,
                                                       const DsparkDrawMeta* __restrict__ meta,
                                                       int2* __restrict__ cand, int blk_x) {
    const int k = ds_sample_k(meta->top_k, n_vocab);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = blk_x * kSampleBlockSpan;
    const int lo = blo + warp * kSampleWarpSpan;

    float s[kSamplePerLane];
#pragma unroll
    for (int j = 0; j < kSamplePerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? logits[v] : __int_as_float(0xff800000);
    }

    __shared__ int2 wl[kSampleWarps][kDsparkQMax];
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSamplePerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        ds_take_first(b0, i0, b1, i1);
        ds_warp_first(b0, i0);
        if (i0 >= n_vocab) break;
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + (size_t) blk_x * kDsparkQMax;
        ds_warp_merge_lists(&wl[0][0], kSampleWarps, kDsparkQMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

__device__ __forceinline__ void dspark_sample_merge_dev(const int2* __restrict__ cand, int n_blocks, int n_vocab,
                                                        const DsparkDrawMeta* __restrict__ meta, int step_i,
                                                        int32_t* __restrict__ pick_out,
                                                        int32_t* __restrict__ q_ids_out,
                                                        float* __restrict__ q_p_out) {
    const DsparkDrawMeta m = *meta;
    const int k = ds_sample_k(m.top_k, n_vocab);
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSampleMaxBlocks * kDsparkQMax];
    __shared__ int32_t sel_ids[kDsparkQMax];
    __shared__ float sel_logit[kDsparkQMax];
    __shared__ double ex[kDsparkQMax];

    for (int b = 0; b < n_blocks; ++b) {
        for (int r = lane; r < k; r += 32) lists[b * kDsparkQMax + r] = cand[(size_t) b * kDsparkQMax + r];
    }
    __syncwarp();

    int n_valid = 0;
    ds_warp_merge_lists(lists, n_blocks, kDsparkQMax, k, n_vocab, [&](int i, float v, int id) {
        if (id < n_vocab) {
            if (lane == 0) {
                sel_ids[i] = id;
                sel_logit[i] = v;
            }
            ++n_valid;
        }
    });
    dspark_sample_finalize_dev(sel_ids, sel_logit, ex, n_valid, m, step_i, pick_out, q_ids_out, q_p_out);
}

}  // namespace basalt::models::deepseek41::dspark_dev
