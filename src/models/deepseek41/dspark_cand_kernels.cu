// src/models/deepseek41/dspark_cand_kernels.cu - candidate-scoped DSpark Markov bias, argmax, and stochastic sampling
// over exact-rescored verify-head candidates, with graph-capturable GPU overflow fallbacks.
#include "models/deepseek41/dspark_cand_policy.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/dspark_sample_dev.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

using namespace dspark_dev;

constexpr int kFallbackBiasBlocks = 128;

__device__ __forceinline__ bool cand_overflowed_dev(uint32_t cnt, int cand_cap) {
    return cnt == 0u || cnt > (uint32_t) cand_cap;
}

__device__ __forceinline__ float walk_bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ float walk_w2_dot(const uint16_t* __restrict__ w2, int32_t tok,
                                             const float* __restrict__ s_w1p, int lane) {
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) tok * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc += __uint_as_float(words[j] << 16) * s_w1p[lane * 8 + 2 * j];
        acc += __uint_as_float(words[j] & 0xffff0000u) * s_w1p[lane * 8 + 2 * j + 1];
    }
    return warp_sum(acc);
}

// Bitwise identical to k_conf / k_conf_batch (256 threads, 8 warps).
__device__ __forceinline__ void walk_conf_step(const float* __restrict__ conf_w, const float* __restrict__ h,
                                               const float* __restrict__ s_w1p, int n_hidden, float* __restrict__ red,
                                               float* __restrict__ out_conf) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sum = 0.f;
    for (int i = tid; i < n_hidden; i += 256) sum += conf_w[i] * h[i];
    sum += conf_w[n_hidden + tid] * s_w1p[tid];
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        *out_conf = 1.f / (1.f + expf(-t));
    }
}

// Single-launch fused greedy n-step Markov walk: 1 CTA of 256 threads (8 warps) per slot.
// Zero intermediate w1p or cand_col global round-trips; ~1.2 KiB shared memory; transparent full-vocab overflow fallback.
__global__ void __launch_bounds__(256)
k_dspark_markov_walk_cands_greedy(const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
                                  const float* __restrict__ conf_w, const float* __restrict__ hcout,
                                  int h_rows_per_slot, int n_hidden, const int32_t* __restrict__ cand_ids,
                                  const float* __restrict__ cand_logits, const uint32_t* __restrict__ cand_count,
                                  int cand_cap, const float* __restrict__ logits, int n_vocab, int slot_logit_rows,
                                  int n_steps, int32_t* __restrict__ dtok_batch, int tok_stride,
                                  float* __restrict__ dconf_batch, int conf_stride) {
    const int s = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w1p[kMarkovRank];
    __shared__ float red[8];
    __shared__ float sv[8];
    __shared__ int32_t si[8];

    int32_t* tok_row = dtok_batch + (size_t) s * tok_stride;
    for (int step_i = 0; step_i < n_steps; ++step_i) {
        int32_t prev_tok = tok_row[step_i];
        if (prev_tok < 0 || prev_tok >= n_vocab) prev_tok = 0;
        s_w1p[tid] = walk_bf16f(w1[(size_t) prev_tok * kMarkovRank + tid]);
        __syncthreads();

        const float* h_step = hcout + ((size_t) s * h_rows_per_slot + step_i) * n_hidden;
        walk_conf_step(conf_w, h_step, s_w1p, n_hidden, red, dconf_batch + (size_t) s * conf_stride + step_i);

        const int col_idx = s * slot_logit_rows + step_i;
        const uint32_t cnt_u = cand_count[col_idx];
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        if (!cand_overflowed_dev(cnt_u, cand_cap)) {
            const int cnt = (int) cnt_u;
            const int32_t* cids = cand_ids + (size_t) col_idx * cand_cap;
            const float* clogs = cand_logits + (size_t) col_idx * cand_cap;
            for (int k = warp; k < cnt; k += 8) {
                const int32_t id = cids[k];
                const float dot = walk_w2_dot(w2, id, s_w1p, lane);
                if (lane == 0) {
                    const float v = clogs[k] + dot;
                    if (argmax_better(v, id, bv, bi)) bv = v, bi = id;
                }
            }
        } else {
            const float* row_l = logits + (size_t) col_idx * n_vocab;
            for (int v_id = warp; v_id < n_vocab; v_id += 8) {
                const float dot = walk_w2_dot(w2, v_id, s_w1p, lane);
                if (lane == 0) {
                    const float v = row_l[v_id] + dot;
                    if (argmax_better(v, v_id, bv, bi)) bv = v, bi = v_id;
                }
            }
        }
        if (lane == 0) sv[warp] = bv, si[warp] = bi;
        __syncthreads();
        if (warp == 0) {
            bv = lane < 8 ? sv[lane] : -INFINITY;
            bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
            for (int o = 4; o; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, o);
                const int oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
            }
            if (lane == 0) tok_row[step_i + 1] = (bi == 0x7fffffff ? 0 : bi);
        }
        __syncthreads();
    }
}

// Single-launch fused stochastic/mixed n-step Markov walk: 1 CTA of 256 threads (8 warps) per slot.
// Computes candidate-scoped Markov bias in shared memory, extracts canonical order-independent top-k via
// 8 warps + merge, and runs dspark_sample_finalize_dev; falls back in-kernel to full-vocab on overflow.
__global__ void __launch_bounds__(256)
k_dspark_markov_walk_cands_stochastic(const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
                                      const float* __restrict__ conf_w, const float* __restrict__ hcout,
                                      int h_rows_per_slot, int n_hidden, const int32_t* __restrict__ cand_ids,
                                      const float* __restrict__ cand_logits, const uint32_t* __restrict__ cand_count,
                                      int cand_cap, const float* __restrict__ logits, int n_vocab, int slot_logit_rows,
                                      int n_steps, const DsparkDrawMeta* __restrict__ meta_batch,
                                      int32_t* __restrict__ dtok_batch, int tok_stride,
                                      float* __restrict__ dconf_batch, int conf_stride,
                                      int32_t* __restrict__ q_ids_batch, float* __restrict__ q_p_batch,
                                      float* __restrict__ col_fallback) {
    const int s = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const DsparkDrawMeta meta = meta_batch[s];
    const int top_k = ds_sample_k(meta.top_k, n_vocab);

    __shared__ float s_w1p[kMarkovRank];
    __shared__ float red[8];
    __shared__ int32_t s_ids[kDsparkCandCap];
    __shared__ float s_vals[kDsparkCandCap];
    __shared__ int2 wl[8][kDsparkQMax];
    __shared__ int32_t sel_ids[kDsparkQMax];
    __shared__ float sel_logit[kDsparkQMax];
    __shared__ double ex[kDsparkQMax];

    int32_t* tok_row = dtok_batch + (size_t) s * tok_stride;
    for (int step_i = 0; step_i < n_steps; ++step_i) {
        int32_t prev_tok = tok_row[step_i];
        if (prev_tok < 0 || prev_tok >= n_vocab) prev_tok = 0;
        s_w1p[tid] = walk_bf16f(w1[(size_t) prev_tok * kMarkovRank + tid]);
        __syncthreads();

        const float* h_step = hcout + ((size_t) s * h_rows_per_slot + step_i) * n_hidden;
        walk_conf_step(conf_w, h_step, s_w1p, n_hidden, red, dconf_batch + (size_t) s * conf_stride + step_i);

        const int col_idx = s * slot_logit_rows + step_i;
        const uint32_t cnt_u = cand_count[col_idx];
        const bool overflow = cand_overflowed_dev(cnt_u, cand_cap);
        if (!overflow) {
            const int cnt = (int) cnt_u;
            const int32_t* cids = cand_ids + (size_t) col_idx * cand_cap;
            const float* clogs = cand_logits + (size_t) col_idx * cand_cap;
            for (int k = warp; k < cnt; k += 8) {
                const int32_t id = cids[k];
                const float dot = walk_w2_dot(w2, id, s_w1p, lane);
                if (lane == 0) {
                    s_ids[k] = id;
                    s_vals[k] = clogs[k] + dot;
                }
            }
            __syncthreads();
            float prev_v = __int_as_float(0x7f800000);
            int prev_i = -1;
            int found = 0;
            for (; found < top_k; ++found) {
                float bv = __int_as_float(0xff800000);
                int bi = n_vocab;
                for (int idx = tid; idx < cnt; idx += 256) {
                    const float v = s_vals[idx];
                    const int id = s_ids[idx];
                    if (v < prev_v || (v == prev_v && id > prev_i)) ds_take_first(bv, bi, v, id);
                }
                ds_warp_first(bv, bi);
                if (bi >= n_vocab) break;
                if (lane == 0) wl[warp][found] = make_int2(bi, __float_as_int(bv));
                prev_v = bv;
                prev_i = bi;
            }
            for (int r = found + lane; r < top_k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
        } else {
            const float* row_l = logits + (size_t) col_idx * n_vocab;
            float* col_s = col_fallback + (size_t) s * n_vocab;
            for (int v_id = warp; v_id < n_vocab; v_id += 8) {
                const float dot = walk_w2_dot(w2, v_id, s_w1p, lane);
                if (lane == 0) col_s[v_id] = row_l[v_id] + dot;
            }
            __syncthreads();
            float prev_v = __int_as_float(0x7f800000);
            int prev_i = -1;
            int found = 0;
            for (; found < top_k; ++found) {
                float bv = __int_as_float(0xff800000);
                int bi = n_vocab;
                for (int v_id = tid; v_id < n_vocab; v_id += 256) {
                    const float v = col_s[v_id];
                    if (v < prev_v || (v == prev_v && v_id > prev_i)) ds_take_first(bv, bi, v, v_id);
                }
                ds_warp_first(bv, bi);
                if (bi >= n_vocab) break;
                if (lane == 0) wl[warp][found] = make_int2(bi, __float_as_int(bv));
                prev_v = bv;
                prev_i = bi;
            }
            for (int r = found + lane; r < top_k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
        }
        __syncthreads();

        if (warp == 0) {
            int n_valid = 0;
            ds_warp_merge_lists(&wl[0][0], 8, kDsparkQMax, top_k, n_vocab, [&](int i, float v, int id) {
                if (id < n_vocab) {
                    if (lane == 0) {
                        sel_ids[i] = id;
                        sel_logit[i] = v;
                    }
                    ++n_valid;
                }
            });
            const size_t q_off = ((size_t) s * slot_logit_rows + step_i) * kDsparkQMax;
            dspark_sample_finalize_dev(sel_ids, sel_logit, ex, n_valid, meta, step_i, tok_row + step_i + 1,
                                       q_ids_batch + q_off, q_p_batch + q_off);
        }
        __syncthreads();
    }
}

// One warp per compact candidate index k < cnt for slot s = blockIdx.y.
// Reads w2 only at the exact-rescored vocab ids instead of scanning the full vocabulary.
__global__ void __launch_bounds__(256)
k_markov_bias_cands_batch(const uint16_t* __restrict__ w2, const float* __restrict__ w1p_batch,
                          const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_logits,
                          const uint32_t* __restrict__ cand_count, int cand_cap, int slot_logit_rows, int step_i,
                          float* __restrict__ cand_col) {
    const int s = (int) blockIdx.y;
    const int col_idx = s * slot_logit_rows + step_i;
    const uint32_t cnt_u = cand_count[col_idx];
    if (cand_overflowed_dev(cnt_u, cand_cap)) return;
    const int cnt = (int) cnt_u;
    const int block_warp0 = (int) blockIdx.x * 8;
    if (block_warp0 >= cnt) return;

    __shared__ float p[kMarkovRank];
    p[threadIdx.x] = w1p_batch[(size_t) s * kMarkovRank + threadIdx.x];
    __syncthreads();

    const int k = block_warp0 + (int) (threadIdx.x >> 5);
    if (k >= cnt) return;
    const int lane = (int) (threadIdx.x & 31);
    const size_t cand_off = (size_t) col_idx * cand_cap + k;
    const int32_t tok = cand_ids[cand_off];
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) tok * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc += __uint_as_float(words[j] << 16) * p[lane * 8 + 2 * j];
        acc += __uint_as_float(words[j] & 0xffff0000u) * p[lane * 8 + 2 * j + 1];
    }
    acc = warp_sum(acc);
    if (lane == 0) cand_col[(size_t) s * cand_cap + k] = cand_logits[cand_off] + acc;
}

// Persistent-grid overflow fallback for full-vocab Markov bias: exits immediately unless at least one slot at `step_i`
// overflowed `cand_cap` (or produced 0 candidates). Computes only overflowing slots, bitwise identical to full bias.
__global__ void __launch_bounds__(256)
k_markov_bias_fallback_batch(const uint16_t* __restrict__ w2, const float* __restrict__ w1p_batch,
                             const float* __restrict__ logits, int n_vocab, int n_slots, int slot_logit_rows,
                             int step_i, const uint32_t* __restrict__ cand_count, int cand_cap,
                             float* __restrict__ col_batch) {
    unsigned mask = 0u;
    for (int s = 0; s < n_slots; ++s) {
        if (cand_overflowed_dev(cand_count[(size_t) s * slot_logit_rows + step_i], cand_cap)) mask |= (1u << s);
    }
    if (mask == 0u) return;

    __shared__ float p[kDsparkMaxBatchSlots][kMarkovRank];
    const int total = n_slots * kMarkovRank;
    for (int i = (int) threadIdx.x; i < total; i += (int) blockDim.x) p[i / kMarkovRank][i % kMarkovRank] = w1p_batch[i];
    __syncthreads();

    const int lane = (int) (threadIdx.x & 31);
    const int warps_per_block = (int) (blockDim.x >> 5);
    const int warp_start = (int) blockIdx.x * warps_per_block + (int) (threadIdx.x >> 5);
    const int warp_stride = (int) gridDim.x * warps_per_block;
    for (int v = warp_start; v < n_vocab; v += warp_stride) {
        const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        float wv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wv[2 * j] = __uint_as_float(words[j] << 16);
            wv[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
        }
#pragma unroll 1
        for (int s = 0; s < n_slots; ++s) {
            if (!(mask & (1u << s))) continue;
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += wv[2 * j] * p[s][lane * 8 + 2 * j];
                acc += wv[2 * j + 1] * p[s][lane * 8 + 2 * j + 1];
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                col_batch[(size_t) s * n_vocab + v] =
                    logits[((size_t) s * slot_logit_rows + step_i) * n_vocab + v] + acc;
            }
        }
    }
}

// One 4-warp CTA per slot: exact lowest-vocab-id argmax over compact candidates.
__global__ void __launch_bounds__(128)
k_argmax_cands_batch(const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_col,
                     const uint32_t* __restrict__ cand_count, int cand_cap, int slot_logit_rows, int step_i,
                     int32_t* __restrict__ dtok_batch, int tok_stride, int dst_offset) {
    const int s = (int) blockIdx.x;
    const int col_idx = s * slot_logit_rows + step_i;
    const uint32_t cnt_u = cand_count[col_idx];
    if (cand_overflowed_dev(cnt_u, cand_cap)) return;
    const int cnt = (int) cnt_u;

    const int32_t* src_ids = cand_ids + (size_t) col_idx * cand_cap;
    const float* src_vals = cand_col + (size_t) s * cand_cap;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int idx = (int) threadIdx.x; idx < cnt; idx += 128) {
        const float v = src_vals[idx];
        const int id = src_ids[idx];
        if (argmax_better(v, id, bv, bi)) bv = v, bi = id;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    if (lane == 0) sv[warp] = bv, si[warp] = bi;
    __syncthreads();
    if (warp == 0) {
        bv = lane < 4 ? sv[lane] : -INFINITY;
        bi = lane < 4 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 2; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) dtok_batch[(size_t) s * tok_stride + dst_offset] = (bi == 0x7fffffff ? 0 : bi);
    }
}

__global__ void __launch_bounds__(256)
k_argmax_fallback_batch(const float* __restrict__ col_batch, int n_vocab, int slot_logit_rows, int step_i,
                        const uint32_t* __restrict__ cand_count, int cand_cap, int32_t* __restrict__ dtok_batch,
                        int tok_stride, int dst_offset, BatchArgmaxWs* __restrict__ ws_all) {
    const int s = (int) blockIdx.y;
    if (!cand_overflowed_dev(cand_count[(size_t) s * slot_logit_rows + step_i], cand_cap)) return;
    dspark_argmax_slot_dev(col_batch + (size_t) s * n_vocab, n_vocab,
                           dtok_batch + (size_t) s * tok_stride + dst_offset, ws_all + s);
}

// One 4-warp CTA per slot: order-independent top-k selection over unordered compact candidates (larger logit, smaller
// vocab id), followed by the exact top_p -> min_p -> temperature -> FP64 softmax -> Philox draw.
__global__ void __launch_bounds__(128)
k_dspark_sample_cands_batch(const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_col,
                            const uint32_t* __restrict__ cand_count, int cand_cap, int n_vocab,
                            const DsparkDrawMeta* __restrict__ meta_batch, int step_i, int slot_logit_rows,
                            int32_t* __restrict__ dtok_batch, int tok_stride, int q_rows_per_slot,
                            int32_t* __restrict__ q_ids_batch, float* __restrict__ q_p_batch) {
    const int s = (int) blockIdx.x;
    const int col_idx = s * slot_logit_rows + step_i;
    const uint32_t cnt_u = cand_count[col_idx];
    if (cand_overflowed_dev(cnt_u, cand_cap)) return;
    const int cnt = (int) cnt_u;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const DsparkDrawMeta* meta = meta_batch + s;
    const int k = ds_sample_k(meta->top_k, n_vocab);

    __shared__ int32_t s_ids[kDsparkCandCap];
    __shared__ float s_vals[kDsparkCandCap];
    __shared__ int2 wl[4][kDsparkQMax];
    __shared__ int32_t sel_ids[kDsparkQMax];
    __shared__ float sel_logit[kDsparkQMax];
    __shared__ double ex[kDsparkQMax];

    const int32_t* src_ids = cand_ids + (size_t) col_idx * cand_cap;
    const float* src_vals = cand_col + (size_t) s * cand_cap;
    for (int idx = tid; idx < cnt; idx += 128) {
        s_ids[idx] = src_ids[idx];
        s_vals[idx] = src_vals[idx];
    }
    __syncthreads();

    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 admits every non-NaN logit
    int prev_i = -1;
    int found = 0;
    for (; found < k; ++found) {
        float bv = __int_as_float(0xff800000);
        int bi = n_vocab;
        for (int idx = tid; idx < cnt; idx += 128) {
            const float v = s_vals[idx];
            const int id = s_ids[idx];
            if (v < prev_v || (v == prev_v && id > prev_i)) ds_take_first(bv, bi, v, id);
        }
        ds_warp_first(bv, bi);
        if (bi >= n_vocab) break;
        if (lane == 0) wl[warp][found] = make_int2(bi, __float_as_int(bv));
        prev_v = bv;
        prev_i = bi;
    }
    for (int r = found + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
    __syncthreads();

    if (warp == 0) {
        int n_valid = 0;
        ds_warp_merge_lists(&wl[0][0], 4, kDsparkQMax, k, n_vocab, [&](int i, float v, int id) {
            if (id < n_vocab) {
                if (lane == 0) {
                    sel_ids[i] = id;
                    sel_logit[i] = v;
                }
                ++n_valid;
            }
        });
        const size_t q_off = ((size_t) s * q_rows_per_slot + step_i) * kDsparkQMax;
        dspark_sample_finalize_dev(sel_ids, sel_logit, ex, n_valid, *meta, step_i,
                                   dtok_batch + (size_t) s * tok_stride + step_i + 1, q_ids_batch + q_off,
                                   q_p_batch + q_off);
    }
}

__global__ void __launch_bounds__(kSampleWarps * 32)
k_dspark_sample_part_fallback_batch(const float* __restrict__ col_batch, int n_vocab,
                                    const DsparkDrawMeta* __restrict__ meta_batch, int step_i, int slot_logit_rows,
                                    const uint32_t* __restrict__ cand_count, int cand_cap,
                                    int2* __restrict__ cand_all) {
    const int s = (int) blockIdx.y;
    if (!cand_overflowed_dev(cand_count[(size_t) s * slot_logit_rows + step_i], cand_cap)) return;
    dspark_sample_part_dev(col_batch + (size_t) s * n_vocab, n_vocab, meta_batch + s,
                           cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, (int) blockIdx.x);
}

__global__ void __launch_bounds__(32)
k_dspark_sample_merge_fallback_batch(const int2* __restrict__ cand_all, int n_blocks, int n_vocab,
                                     const DsparkDrawMeta* __restrict__ meta_batch, int step_i, int slot_logit_rows,
                                     const uint32_t* __restrict__ cand_count, int cand_cap,
                                     int32_t* __restrict__ dtok_batch, int tok_stride, int q_rows_per_slot,
                                     int32_t* __restrict__ q_ids_batch, float* __restrict__ q_p_batch) {
    const int s = (int) blockIdx.x;
    if (!cand_overflowed_dev(cand_count[(size_t) s * slot_logit_rows + step_i], cand_cap)) return;
    const size_t q_off = ((size_t) s * q_rows_per_slot + step_i) * kDsparkQMax;
    dspark_sample_merge_dev(cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, n_blocks, n_vocab, meta_batch + s,
                            step_i, dtok_batch + (size_t) s * tok_stride + step_i + 1, q_ids_batch + q_off,
                            q_p_batch + q_off);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void dspark_markov_bias_cands_batch(const uint16_t* w2, const float* w1p_batch, const int32_t* cand_ids,
                                    const float* cand_logits, const uint32_t* cand_count, int cand_cap, int n_slots,
                                    int slot_logit_rows, int step_i, float* cand_col, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots || cand_cap < 1 || cand_cap > kDsparkCandCap)
        throw std::invalid_argument("dspark_markov_bias_cands_batch: shape");
    const unsigned gx = (unsigned) ((cand_cap + 7) / 8);
    k_markov_bias_cands_batch<<<dim3(gx, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        w2, w1p_batch, cand_ids, cand_logits, cand_count, cand_cap, slot_logit_rows, step_i, cand_col);
    check("dspark_markov_bias_cands_batch");
}

void dspark_markov_bias_fallback_batch(const uint16_t* w2, const float* w1p_batch, const float* logits, int n_vocab,
                                       int n_slots, int slot_logit_rows, int step_i, const uint32_t* cand_count,
                                       int cand_cap, float* col_batch, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots || n_vocab <= 0 || cand_cap < 1)
        throw std::invalid_argument("dspark_markov_bias_fallback_batch: shape");
    k_markov_bias_fallback_batch<<<kFallbackBiasBlocks, 256, 0, (cudaStream_t) stream>>>(
        w2, w1p_batch, logits, n_vocab, n_slots, slot_logit_rows, step_i, cand_count, cand_cap, col_batch);
    check("dspark_markov_bias_fallback_batch");
}

void dspark_argmax_cands_batch(const int32_t* cand_ids, const float* cand_col, const uint32_t* cand_count, int cand_cap,
                               int n_slots, int slot_logit_rows, int step_i, int32_t* dtok_batch, int tok_stride,
                               int dst_offset, void* stream) {
    if (n_slots < 1 || cand_cap < 1 || cand_cap > kDsparkCandCap)
        throw std::invalid_argument("dspark_argmax_cands_batch: shape");
    k_argmax_cands_batch<<<(unsigned) n_slots, 128, 0, (cudaStream_t) stream>>>(
        cand_ids, cand_col, cand_count, cand_cap, slot_logit_rows, step_i, dtok_batch, tok_stride, dst_offset);
    check("dspark_argmax_cands_batch");
}

void dspark_argmax_fallback_batch(const float* col_batch, int n_vocab, int n_slots, int slot_logit_rows, int step_i,
                                  const uint32_t* cand_count, int cand_cap, int32_t* dtok_batch, int tok_stride,
                                  int dst_offset, void* workspace, void* stream) {
    if (n_slots <= 0 || n_vocab <= 0 || cand_cap < 1)
        throw std::invalid_argument("dspark_argmax_fallback_batch: shape");
    int blocks = (n_vocab + 255) / 256;
    if (blocks > kBatchArgmaxBlocks) blocks = kBatchArgmaxBlocks;
    k_argmax_fallback_batch<<<dim3((unsigned) blocks, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        col_batch, n_vocab, slot_logit_rows, step_i, cand_count, cand_cap, dtok_batch, tok_stride, dst_offset,
        static_cast<BatchArgmaxWs*>(workspace));
    check("dspark_argmax_fallback_batch");
}

void dspark_sample_cands_batch(const int32_t* cand_ids, const float* cand_col, const uint32_t* cand_count, int cand_cap,
                               int n_vocab, const DsparkDrawMeta* meta_batch, int step_i, int n_slots,
                               int slot_logit_rows, int32_t* dtok_batch, int tok_stride, int q_rows_per_slot,
                               int32_t* q_ids_batch, float* q_p_batch, void* stream) {
    if (n_vocab <= 0 || n_slots <= 0 || cand_cap < 1 || cand_cap > kDsparkCandCap)
        throw std::invalid_argument("dspark_sample_cands_batch: shape");
    k_dspark_sample_cands_batch<<<(unsigned) n_slots, 128, 0, (cudaStream_t) stream>>>(
        cand_ids, cand_col, cand_count, cand_cap, n_vocab, meta_batch, step_i, slot_logit_rows, dtok_batch, tok_stride,
        q_rows_per_slot, q_ids_batch, q_p_batch);
    check("dspark_sample_cands_batch");
}

void dspark_sample_fallback_batch(const float* col_batch, int n_vocab, const DsparkDrawMeta* meta_batch, int step_i,
                                  int n_slots, int slot_logit_rows, const uint32_t* cand_count, int cand_cap,
                                  int32_t* dtok_batch, int tok_stride, int q_rows_per_slot, int32_t* q_ids_batch,
                                  float* q_p_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots <= 0 || cand_cap < 1)
        throw std::invalid_argument("dspark_sample_fallback_batch: shape");
    const int n_blocks = (n_vocab + kSampleBlockSpan - 1) / kSampleBlockSpan;
    if (n_blocks > kSampleMaxBlocks) throw std::invalid_argument("dspark_sample_fallback_batch: vocab exceeds 262144");
    auto* cand = static_cast<int2*>(workspace);
    k_dspark_sample_part_fallback_batch<<<dim3((unsigned) n_blocks, (unsigned) n_slots), kSampleWarps * 32, 0,
                                          (cudaStream_t) stream>>>(
        col_batch, n_vocab, meta_batch, step_i, slot_logit_rows, cand_count, cand_cap, cand);
    k_dspark_sample_merge_fallback_batch<<<(unsigned) n_slots, 32, 0, (cudaStream_t) stream>>>(
        cand, n_blocks, n_vocab, meta_batch, step_i, slot_logit_rows, cand_count, cand_cap, dtok_batch, tok_stride,
        q_rows_per_slot, q_ids_batch, q_p_batch);
    check("dspark_sample_fallback_batch");
}

void dspark_markov_walk_cands_batch(const uint16_t* w1, const uint16_t* w2, const float* conf_w,
                                    const float* hcout, int h_rows_per_slot, int n_hidden,
                                    const int32_t* cand_ids, const float* cand_logits, const uint32_t* cand_count,
                                    int cand_cap, const float* logits, int n_vocab, int n_slots,
                                    int slot_logit_rows, int n_steps, bool draw_stochastic,
                                    const DsparkDrawMeta* meta_batch, int32_t* dtok_batch, int tok_stride,
                                    float* dconf_batch, int conf_stride, int32_t* q_ids_batch, float* q_p_batch,
                                    float* col_fallback, void* stream) {
    if (n_steps <= 0) return;
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots || n_vocab <= 0 || cand_cap < 1 || cand_cap > kDsparkCandCap ||
        n_hidden <= 0 || n_steps > slot_logit_rows)
        throw std::invalid_argument("dspark_markov_walk_cands_batch: shape");
    if (draw_stochastic) {
        if (!meta_batch || !q_ids_batch || !q_p_batch || !col_fallback)
            throw std::invalid_argument("dspark_markov_walk_cands_batch: stochastic buffers");
        k_dspark_markov_walk_cands_stochastic<<<(unsigned) n_slots, 256, 0, (cudaStream_t) stream>>>(
            w1, w2, conf_w, hcout, h_rows_per_slot, n_hidden, cand_ids, cand_logits, cand_count, cand_cap, logits,
            n_vocab, slot_logit_rows, n_steps, meta_batch, dtok_batch, tok_stride, dconf_batch, conf_stride,
            q_ids_batch, q_p_batch, col_fallback);
        check("dspark_markov_walk_cands_stochastic");
    } else {
        k_dspark_markov_walk_cands_greedy<<<(unsigned) n_slots, 256, 0, (cudaStream_t) stream>>>(
            w1, w2, conf_w, hcout, h_rows_per_slot, n_hidden, cand_ids, cand_logits, cand_count, cand_cap, logits,
            n_vocab, slot_logit_rows, n_steps, dtok_batch, tok_stride, dconf_batch, conf_stride);
        check("dspark_markov_walk_cands_greedy");
    }
}

}  // namespace basalt::models::deepseek41
