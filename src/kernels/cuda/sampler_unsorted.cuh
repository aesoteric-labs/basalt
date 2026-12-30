// src/kernels/cuda/sampler_unsorted.cuh - 2-launch unsorted sampler for full-vocabulary (`top_k == 0` or `>= n_vocab`)
// OpenAI/Anthropic-default sampling (`top_p >= 1.0f`, `0.0f <= min_p <= 1.0f`, no top_ids/kobold list filters).
// Replaces `sample_wide`'s 10-14 launches + 248K CUB radix sort + 50 MiB buffer with 2 launches, ~384 KiB workspace,
// and 1.016x (min_p == 0) or 2.016x (min_p > 0) vocabulary reads. Capturable in CUDA graphs once reserved.
#pragma once

#include "sampler_wide.cuh"

#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr int kUnsortedBlockSpan = kSplitBlockSpan;   // 4,096 logits per block (512-byte penalty bitmap)
constexpr int kUnsortedThreads = 256;                 // 8 warps, 16 logits per thread
constexpr int kUnsortedPerThread = kUnsortedBlockSpan / kUnsortedThreads;   // 16
constexpr int kUnsortedMaxBlocks = kSplitMaxBlocks;   // 64 blocks -> covers n_vocab <= 262,144
constexpr int kUnsortedMaxRows = kSplitMaxRows;       // 256 rows
constexpr int kUnsortedMaxQ = 64;

struct alignas(16) UnsortedBlock {
    double sum;    // block temperature-scaled exp sum (relative to block max or global max)
    float max_v;   // block max selectable penalised logit (-inf if none)
    int last_id;   // highest selectable vocab id in block (-1 if none)
};

// Eligible for the 2-launch unsorted path: whole-vocabulary (`top_k <= 0 || top_k >= n_vocab`), `top_p >= 1.0f`,
// `0.0f <= min_p <= 1.0f`, no kept-list output, no narrow-only filters, and within block/row workspace bounds.
inline bool sampler_unsorted_eligible(const SamplerParams& p, int n_tokens, int n_vocab, int k) {
    if (k != n_vocab || k <= kSelMax) return false;
    if (p.top_p < 1.0f || p.min_p < 0.0f || p.min_p > 1.0f) return false;
    if (p.top_ids != nullptr || p.n_top > 0) return false;
    if (p.top_a > 0.0f || (p.tfs_z > 0.0f && p.tfs_z < 1.0f) || (p.typical_p > 0.0f && p.typical_p < 1.0f) ||
        p.xtc_prob > 0.0f || p.dyna_low != p.dyna_high || p.smooth_factor > 0.0f)
        return false;
    if (n_tokens <= 0 || n_tokens > kUnsortedMaxRows) return false;
    const int n_blocks = (n_vocab + kUnsortedBlockSpan - 1) / kUnsortedBlockSpan;
    return n_blocks >= 1 && n_blocks <= kUnsortedMaxBlocks;
}

__device__ __forceinline__ const int* unsorted_hist_row(const int* __restrict__ history, int history_len, int t,
                                                        const SamplerParams& p, int& hlen) {
    const int* hrow = history ? history + (size_t) t * history_len : nullptr;
    hlen = 0;
    if (hrow) {
        hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    return hrow;
}

__device__ __forceinline__ void unsorted_load_block_smem(const float* __restrict__ l, int n_vocab,
                                                         const int* __restrict__ hrow, int hlen, int blo,
                                                         const SamplerParams& p, unsigned int* __restrict__ bits,
                                                         float* __restrict__ sh_s, float& t_max, int& t_last) {
    const float ninf = __int_as_float(0xff800000);
    const bool use_bits = hrow != nullptr && hlen > 0;
    if (use_bits) {
        for (int w = (int) threadIdx.x; w < kUnsortedBlockSpan / 32; w += kUnsortedThreads) bits[w] = 0u;
        __syncthreads();
        for (int i = (int) threadIdx.x; i < hlen; i += kUnsortedThreads) {
            const int h = hrow[i];
            if (h >= blo && h < n_vocab && h - blo < kUnsortedBlockSpan)
                atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
        }
        __syncthreads();
    }
    t_max = ninf;
    t_last = -1;
    for (int off = (int) threadIdx.x; off < kUnsortedBlockSpan; off += kUnsortedThreads) {
        const int v = blo + off;
        float s = v < n_vocab ? masked_logit(l, v, p) : ninf;
        if (use_bits && v < n_vocab && (bits[off >> 5] & (1u << (off & 31))) && token_allowed(p, v))
            s = apply_penalties(s, history_count(hrow, hlen, v), p);
        if (!(s > ninf)) s = ninf;   // canonicalize NaN and -inf
        else {
            if (s > t_max) t_max = s;
            if (v > t_last) t_last = v;
        }
        sh_s[off] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ float unsorted_eval_one(const float* __restrict__ l, int n_vocab,
                                                   const int* __restrict__ hrow, int hlen, int v,
                                                   const SamplerParams& p) {
    const float ninf = __int_as_float(0xff800000);
    if (v < 0 || v >= n_vocab) return ninf;
    float s = masked_logit(l, v, p);
    if (hrow != nullptr && hlen > 0 && token_allowed(p, v)) {
        const int c = history_count(hrow, hlen, v);
        if (c > 0) s = apply_penalties(s, c, p);
    }
    return (s > ninf) ? s : ninf;
}

__device__ __forceinline__ void unsorted_reduce_max_last(float t_max, int t_last, float* __restrict__ sh_m,
                                                         int* __restrict__ sh_l, float& bmax, int& blast) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_down_sync(kFullMask, t_max, o);
        const int ol = __shfl_down_sync(kFullMask, t_last, o);
        if (om > t_max) t_max = om;
        if (ol > t_last) t_last = ol;
    }
    if (lane == 0) {
        sh_m[warp] = t_max;
        sh_l[warp] = t_last;
    }
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? sh_m[lane] : __int_as_float(0xff800000);
        int li = lane < 8 ? sh_l[lane] : -1;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_down_sync(kFullMask, m, o);
            const int ol = __shfl_down_sync(kFullMask, li, o);
            if (om > m) m = om;
            if (ol > li) li = ol;
        }
        if (lane == 0) {
            sh_m[0] = m;
            sh_l[0] = li;
        }
    }
    __syncthreads();
    bmax = sh_m[0];
    blast = sh_l[0];
}

// Contiguous 16-element-per-thread sum of `exp((s * inv_t) - smx)` for `s >= thresh` over `sh_s[0..4096)`.
__device__ __forceinline__ double unsorted_block_sum_smem(const float* __restrict__ sh_s, float inv_t, float smx,
                                                          float thresh, double* __restrict__ sh_tsum) {
    const int tid = (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    const int base = tid * kUnsortedPerThread;
    double ts = 0.0;
#pragma unroll
    for (int j = 0; j < kUnsortedPerThread; ++j) {
        const float s = sh_s[base + j];
        if (s > ninf && s >= thresh) ts += exp((double) (s * inv_t) - (double) smx);
    }
    sh_tsum[tid] = ts;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < kUnsortedThreads; ++i) tot += sh_tsum[i];
        sh_tsum[0] = tot;
    }
    __syncthreads();
    return sh_tsum[0];
}

// Shared stage-2 pick routine (256 threads in 1 CTA for row `t`): reduces `n_blocks <= 64` block summaries,
// writes optional `qprob[t]`, resolves plain or drawn-draft speculative pick, and re-reads ONLY the single
// winning 4,096-logit block `win_b` from global memory. Reuses caller-owned shared arrays (`sh_s`, `sh_tsum`, `bits`)
// so `sampler_unsorted_minp_pick_kernel` stays at ~20.5 KiB total static shared memory.
__device__ void unsorted_pick_row_dev(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                                      int history_len, const SamplerParams& p, int n_blocks,
                                      const UnsortedBlock* __restrict__ row_blocks, bool already_global_scale,
                                      float gmax_in, int t, int* __restrict__ out, const int* __restrict__ query,
                                      int nq, float* __restrict__ qprob, float* __restrict__ sh_s,
                                      double* __restrict__ sh_tsum, unsigned int* __restrict__ bits) {
    const int tid = (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    const float* l = logits + (size_t) t * n_vocab;
    int hlen = 0;
    const int* hrow = unsorted_hist_row(history, history_len, t, p, hlen);

    __shared__ UnsortedBlock sh_blk[kUnsortedMaxBlocks];
    __shared__ double sh_w[kUnsortedMaxBlocks];
    __shared__ double sh_pre[kUnsortedMaxBlocks];
    __shared__ int sh_win_b;
    __shared__ int sh_residual;
    __shared__ double sh_target;
    __shared__ double sh_base_cum;
    __shared__ double sh_total;
    __shared__ float sh_gmax;
    __shared__ float sh_thresh;
    __shared__ int sh_done_early;

    if (tid < n_blocks) {
        if (already_global_scale) {
            sh_blk[tid].sum = __ldcg(&row_blocks[tid].sum);
            sh_blk[tid].max_v = __ldcg(&row_blocks[tid].max_v);
            sh_blk[tid].last_id = __ldcg(&row_blocks[tid].last_id);
        } else {
            sh_blk[tid] = row_blocks[tid];
        }
    }
    __syncthreads();

    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;

    if (tid == 0) {
        sh_done_early = 0;
        sh_residual = 0;
        sh_win_b = -1;
        sh_target = 0.0;
        sh_base_cum = 0.0;
        float gmax = already_global_scale ? gmax_in : ninf;
        int glast = -1;
        for (int b = 0; b < n_blocks; ++b) {
            if (!already_global_scale && sh_blk[b].max_v > gmax) gmax = sh_blk[b].max_v;
            if (sh_blk[b].last_id > glast) glast = sh_blk[b].last_id;
        }
        sh_gmax = gmax;
        sh_thresh = (p.min_p > 0.0f && gmax > ninf) ? (gmax + logf(p.min_p)) : ninf;
        if (!(gmax > ninf)) {
            out[t] = 0;
            if (qprob != nullptr && t < nq) qprob[t] = 0.0f;
            sh_done_early = 1;
        } else {
            const float smx = gmax * inv_t;
            double total = 0.0;
            for (int b = 0; b < n_blocks; ++b) {
                double w = 0.0;
                if (sh_blk[b].max_v > ninf && sh_blk[b].sum > 0.0) {
                    w = already_global_scale
                            ? sh_blk[b].sum
                            : sh_blk[b].sum * exp((double) (sh_blk[b].max_v * inv_t) - (double) smx);
                }
                sh_pre[b] = total;
                sh_w[b] = w;
                total += w;
            }
            sh_total = total;
            if (qprob != nullptr && t < nq) {
                const float sq = unsorted_eval_one(l, n_vocab, hrow, hlen, query[t], p);
                qprob[t] = (sq > ninf && sq >= sh_thresh && total > 0.0 && isfinite(total))
                               ? (float) (exp((double) (sq * inv_t) - (double) smx) / total)
                               : 0.0f;
            }
            if (!(total > 0.0) || !isfinite(total)) {
                if (t < p.n_drawn && p.drawn_alpha != nullptr) p.drawn_alpha[t] = 0.0f;
                out[t] = glast >= 0 ? glast : 0;
                sh_done_early = 1;
            } else if (t < p.n_drawn && p.drafts != nullptr && p.q_ids != nullptr && p.q_p != nullptr && p.q_n > 0) {
                const int d = p.drafts[t];
                const int qn = p.q_n < kUnsortedMaxQ ? p.q_n : kUnsortedMaxQ;
                const int* qi = p.q_ids + (size_t) t * p.q_n;
                const float* qp = p.q_p + (size_t) t * p.q_n;
                double qd = 0.0;
                for (int j = 0; j < qn; ++j)
                    if (qi[j] == d) { qd = (double) qp[j]; break; }
                const float sd = unsorted_eval_one(l, n_vocab, hrow, hlen, d, p);
                const double pd = (sd > ninf && sd >= sh_thresh) ? (exp((double) (sd * inv_t) - (double) smx) / total) : 0.0;
                if (p.drawn_alpha != nullptr) p.drawn_alpha[t] = drawn_accept_alpha(pd, qd);
                const float keep = philox_uniform(p.seed, row_counter(p, t), kPhiloxKeep);
                if (qd > 0.0 && (pd >= qd || (double) keep * qd < pd)) {
                    out[t] = d;
                    sh_done_early = 1;
                } else {
                    for (int b = 0; b < n_blocks; ++b) sh_w[b] = sh_w[b] / total;
                    for (int j = 0; j < qn; ++j) {
                        const int v = qi[j];
                        if (v < 0 || v >= n_vocab) continue;
                        // Deduplicate if the same id appears more than once in q_ids.
                        bool dup = false;
                        for (int k = 0; k < j; ++k)
                            if (qi[k] == v) { dup = true; break; }
                        if (dup) continue;
                        const float sv = unsorted_eval_one(l, n_vocab, hrow, hlen, v, p);
                        if (sv > ninf && sv >= sh_thresh && qp[j] > 0.0f) {
                            const double pv = exp((double) (sv * inv_t) - (double) smx) / total;
                            const double ov = fmin(pv, (double) qp[j]);
                            sh_w[v / kUnsortedBlockSpan] -= ov;
                        }
                    }
                    double rtot = 0.0;
                    for (int b = 0; b < n_blocks; ++b) {
                        if (sh_w[b] < 0.0) sh_w[b] = 0.0;
                        sh_pre[b] = rtot;
                        rtot += sh_w[b];
                    }
                    if (rtot > 0.0) {
                        const double rthr = (double) philox_uniform(p.seed, row_counter(p, t)) * rtot;
                        int wb = -1;
                        for (int b = 0; b < n_blocks; ++b) {
                            if (sh_w[b] > 0.0) {
                                wb = b;
                                if (rthr < sh_pre[b] + sh_w[b]) break;
                            }
                        }
                        if (wb < 0) {
                            out[t] = glast >= 0 ? glast : 0;
                            sh_done_early = 1;
                        } else {
                            sh_win_b = wb;
                            sh_target = rthr;
                            sh_base_cum = sh_pre[wb];
                            sh_residual = 1;
                        }
                    } else {
                        // p == q up to rounding: fall back to plain draw.
                        for (int b = 0; b < n_blocks; ++b) sh_w[b] = sh_blk[b].sum > 0.0 && sh_blk[b].max_v > ninf
                            ? (already_global_scale ? sh_blk[b].sum
                                                    : sh_blk[b].sum * exp((double) (sh_blk[b].max_v * inv_t) - (double) smx))
                            : 0.0;
                        double acc = 0.0;
                        for (int b = 0; b < n_blocks; ++b) { sh_pre[b] = acc; acc += sh_w[b]; }
                        const double thr = (double) philox_uniform(p.seed, row_counter(p, t)) * total;
                        int wb = -1;
                        for (int b = 0; b < n_blocks; ++b) {
                            if (sh_w[b] > 0.0) {
                                wb = b;
                                if (thr < sh_pre[b] + sh_w[b]) break;
                            }
                        }
                        if (wb < 0) {
                            out[t] = glast >= 0 ? glast : 0;
                            sh_done_early = 1;
                        } else {
                            sh_win_b = wb;
                            sh_target = thr;
                            sh_base_cum = sh_pre[wb];
                        }
                    }
                }
            } else {
                const double thr = (double) philox_uniform(p.seed, row_counter(p, t)) * total;
                int wb = -1;
                for (int b = 0; b < n_blocks; ++b) {
                    if (sh_w[b] > 0.0) {
                        wb = b;
                        if (thr < sh_pre[b] + sh_w[b]) break;
                    }
                }
                if (wb < 0) {
                    out[t] = glast >= 0 ? glast : 0;
                    sh_done_early = 1;
                } else {
                    sh_win_b = wb;
                    sh_target = thr;
                    sh_base_cum = sh_pre[wb];
                }
            }
        }
    }
    __syncthreads();
    if (sh_done_early) return;

    const int wb = sh_win_b;
    const int blo = wb * kUnsortedBlockSpan;
    const float gmax = sh_gmax;
    const float smx = gmax * inv_t;
    const float thresh = sh_thresh;
    const double total = sh_total;
    const bool residual = sh_residual != 0;

    float dummy_m = ninf;
    int dummy_l = -1;
    unsorted_load_block_smem(l, n_vocab, hrow, hlen, blo, p, bits, sh_s, dummy_m, dummy_l);

    const int* qi = residual ? (p.q_ids + (size_t) t * p.q_n) : nullptr;
    const float* qp = residual ? (p.q_p + (size_t) t * p.q_n) : nullptr;
    const int qn = residual ? (p.q_n < kUnsortedMaxQ ? p.q_n : kUnsortedMaxQ) : 0;

    const int base = tid * kUnsortedPerThread;
    double ts = 0.0;
#pragma unroll
    for (int j = 0; j < kUnsortedPerThread; ++j) {
        const float s = sh_s[base + j];
        if (s > ninf && s >= thresh) {
            double w = exp((double) (s * inv_t) - (double) smx);
            if (residual) {
                w /= total;
                const int v = blo + base + j;
                double qv = 0.0;
                for (int q = 0; q < qn; ++q)
                    if (qi[q] == v) { qv = qp[q] > 0.0f ? (double) qp[q] : 0.0; break; }
                w = fmax(w - qv, 0.0);
            }
            ts += w;
        }
    }
    sh_tsum[tid] = ts;
    __syncthreads();

    if (tid == 0) {
        const double target = sh_target;
        double cum = sh_base_cum;
        int win_tid = -1;
        double win_cum = cum;
        for (int i = 0; i < kUnsortedThreads; ++i) {
            if (sh_tsum[i] > 0.0) {
                win_tid = i;
                win_cum = cum;
                if (target < cum + sh_tsum[i]) break;
            }
            cum += sh_tsum[i];
        }
        int pick = sh_blk[wb].last_id >= 0 ? sh_blk[wb].last_id : 0;
        if (win_tid >= 0) {
            const int wbase = win_tid * kUnsortedPerThread;
            double c = win_cum;
            for (int j = 0; j < kUnsortedPerThread; ++j) {
                const float s = sh_s[wbase + j];
                if (s > ninf && s >= thresh) {
                    double w = exp((double) (s * inv_t) - (double) smx);
                    if (residual) {
                        w /= total;
                        const int v = blo + wbase + j;
                        double qv = 0.0;
                        for (int q = 0; q < qn; ++q)
                            if (qi[q] == v) { qv = qp[q] > 0.0f ? (double) qp[q] : 0.0; break; }
                        w = fmax(w - qv, 0.0);
                        if (!(w > 0.0)) continue;
                    }
                    pick = blo + wbase + j;
                    c += w;
                    if (target < c) break;
                }
            }
        }
        out[t] = pick;
    }
}

// Mode A (min_p == 0): Launch 1 - per-block max + FP64 temp-scaled sum + highest live id.
__global__ void __launch_bounds__(kUnsortedThreads)
sampler_unsorted_stats_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                              int history_len, const SamplerParams p, int n_blocks,
                              UnsortedBlock* __restrict__ blocks) {
    const int t = (int) blockIdx.y;
    const int b = (int) blockIdx.x;
    const int blo = b * kUnsortedBlockSpan;
    const float* l = logits + (size_t) t * n_vocab;
    int hlen = 0;
    const int* hrow = unsorted_hist_row(history, history_len, t, p, hlen);

    __shared__ unsigned int bits[kUnsortedBlockSpan / 32];
    __shared__ float sh_s[kUnsortedBlockSpan];
    __shared__ float sh_m[8];
    __shared__ int sh_l[8];
    __shared__ double sh_tsum[kUnsortedThreads];

    float t_max = __int_as_float(0xff800000);
    int t_last = -1;
    unsorted_load_block_smem(l, n_vocab, hrow, hlen, blo, p, bits, sh_s, t_max, t_last);
    float bmax = t_max;
    int blast = t_last;
    unsorted_reduce_max_last(t_max, t_last, sh_m, sh_l, bmax, blast);

    const float ninf = __int_as_float(0xff800000);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    double bsum = 0.0;
    if (bmax > ninf) bsum = unsorted_block_sum_smem(sh_s, inv_t, bmax * inv_t, ninf, sh_tsum);
    if (threadIdx.x == 0) blocks[(size_t) t * n_blocks + b] = UnsortedBlock{bsum, bmax, blast};
}

// Mode A (min_p == 0): Launch 2 - reduce 64 blocks and re-read ONLY the single winning block.
__global__ void __launch_bounds__(kUnsortedThreads)
sampler_unsorted_pick_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                             int history_len, const SamplerParams p, int n_blocks,
                             const UnsortedBlock* __restrict__ blocks, int* __restrict__ out,
                             const int* __restrict__ query, int nq, float* __restrict__ qprob) {
    __shared__ float sh_s[kUnsortedBlockSpan];
    __shared__ double sh_tsum[kUnsortedThreads];
    __shared__ unsigned int bits[kUnsortedBlockSpan / 32];
    const int t = (int) blockIdx.x;
    unsorted_pick_row_dev(logits, n_vocab, history, history_len, p, n_blocks, blocks + (size_t) t * n_blocks,
                          /*already_global_scale=*/false, __int_as_float(0xff800000), t, out, query, nq, qprob, sh_s,
                          sh_tsum, bits);
}

// Mode B (0 < min_p <= 1): Launch 1 - per-block max; last block writes row_gmax[t].
__global__ void __launch_bounds__(kUnsortedThreads)
sampler_unsorted_max_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                            int history_len, const SamplerParams p, int n_blocks, UnsortedBlock* __restrict__ blocks,
                            float* __restrict__ row_gmax, unsigned* __restrict__ done) {
    const int t = (int) blockIdx.y;
    const int b = (int) blockIdx.x;
    const int blo = b * kUnsortedBlockSpan;
    const float* l = logits + (size_t) t * n_vocab;
    int hlen = 0;
    const int* hrow = unsorted_hist_row(history, history_len, t, p, hlen);

    __shared__ unsigned int bits[kUnsortedBlockSpan / 32];
    __shared__ float sh_s[kUnsortedBlockSpan];
    __shared__ float sh_m[8];
    __shared__ int sh_l[8];
    __shared__ int last;

    float t_max = __int_as_float(0xff800000);
    int t_last = -1;
    unsorted_load_block_smem(l, n_vocab, hrow, hlen, blo, p, bits, sh_s, t_max, t_last);
    float bmax = t_max;
    int blast = t_last;
    unsorted_reduce_max_last(t_max, t_last, sh_m, sh_l, bmax, blast);
    if (threadIdx.x == 0) {
        blocks[(size_t) t * n_blocks + b] = UnsortedBlock{0.0, bmax, blast};
        __threadfence();
        const unsigned limit = (unsigned) n_blocks - 1;
        last = atomicInc(&done[t], limit) == limit;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) {
        float gm = __int_as_float(0xff800000);
        const UnsortedBlock* rb = blocks + (size_t) t * n_blocks;
        for (int i = 0; i < n_blocks; ++i) {
            const float mv = __ldcg(&rb[i].max_v);
            if (mv > gm) gm = mv;
        }
        row_gmax[t] = gm;
    }
}

// Mode B (0 < min_p <= 1): Launch 2 - per-block sum above `gmax + logf(min_p)`; last block picks from winning block.
__global__ void __launch_bounds__(kUnsortedThreads)
sampler_unsorted_minp_pick_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history,
                                  int history_len, const SamplerParams p, int n_blocks,
                                  UnsortedBlock* __restrict__ blocks, const float* __restrict__ row_gmax,
                                  unsigned* __restrict__ done, int* __restrict__ out, const int* __restrict__ query,
                                  int nq, float* __restrict__ qprob) {
    const int t = (int) blockIdx.y;
    const int b = (int) blockIdx.x;
    const int blo = b * kUnsortedBlockSpan;
    const float* l = logits + (size_t) t * n_vocab;
    const float ninf = __int_as_float(0xff800000);
    const float gmax = row_gmax[t];
    const float thresh = gmax > ninf ? (gmax + logf(p.min_p)) : ninf;
    int hlen = 0;
    const int* hrow = unsorted_hist_row(history, history_len, t, p, hlen);

    __shared__ unsigned int bits[kUnsortedBlockSpan / 32];
    __shared__ float sh_s[kUnsortedBlockSpan];
    __shared__ float sh_m[8];
    __shared__ int sh_l[8];
    __shared__ double sh_tsum[kUnsortedThreads];
    __shared__ int last;

    float bmax = ninf;
    int blast = -1;
    double bsum = 0.0;
    if (gmax > ninf) {
        float t_max = ninf;
        int t_last = -1;
        unsorted_load_block_smem(l, n_vocab, hrow, hlen, blo, p, bits, sh_s, t_max, t_last);
        // Track highest surviving id >= thresh in this block.
        int t_surv_last = -1;
        for (int off = (int) threadIdx.x; off < kUnsortedBlockSpan; off += kUnsortedThreads) {
            const float s = sh_s[off];
            if (s > ninf && s >= thresh && blo + off > t_surv_last) t_surv_last = blo + off;
        }
        unsorted_reduce_max_last(t_max, t_surv_last, sh_m, sh_l, bmax, blast);
        const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
        if (blast >= 0) bsum = unsorted_block_sum_smem(sh_s, inv_t, gmax * inv_t, thresh, sh_tsum);
    }
    if (threadIdx.x == 0) {
        blocks[(size_t) t * n_blocks + b] = UnsortedBlock{bsum, bmax, blast};
        __threadfence();
        const unsigned limit = (unsigned) n_blocks - 1;
        last = atomicInc(&done[t], limit) == limit;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    unsorted_pick_row_dev(logits, n_vocab, history, history_len, p, n_blocks, blocks + (size_t) t * n_blocks,
                          /*already_global_scale=*/true, gmax, t, out, query, nq, qprob, sh_s, sh_tsum, bits);
}

struct UnsortedBuffers {
    UnsortedBlock* blocks = nullptr;
    float* gmax = nullptr;
    unsigned* done = nullptr;
};

bool unsorted_buffers_get(void* stream, bool allow_alloc, UnsortedBuffers& out) {
    struct Slot {
        int device;
        void* stream;
        UnsortedBlock* blocks;
        float* gmax;
        unsigned* done;
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lock(mu);
    for (const Slot& sl : slots) {
        if (sl.device == device && sl.stream == stream) {
            out = {sl.blocks, sl.gmax, sl.done};
            return true;
        }
    }
    if (!allow_alloc) return false;
    UnsortedBlock* blocks = nullptr;
    float* gmax = nullptr;
    unsigned* done = nullptr;
    const size_t blk_bytes = (size_t) kUnsortedMaxRows * kUnsortedMaxBlocks * sizeof(UnsortedBlock);
    if (cudaMalloc(&blocks, blk_bytes) != cudaSuccess ||
        cudaMalloc(&gmax, kUnsortedMaxRows * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&done, kUnsortedMaxRows * sizeof(unsigned)) != cudaSuccess ||
        cudaMemsetAsync(done, 0, kUnsortedMaxRows * sizeof(unsigned), (cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        if (blocks) cudaFree(blocks);
        if (gmax) cudaFree(gmax);
        if (done) cudaFree(done);
        return false;
    }
    slots.push_back({device, stream, blocks, gmax, done});
    out = {blocks, gmax, done};
    return true;
}

bool sample_unsorted(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                     const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream) {
    UnsortedBuffers buf{};
    if (!unsorted_buffers_get(stream, !stream_capturing(stream), buf)) return false;
    const int n_blocks = (n_vocab + kUnsortedBlockSpan - 1) / kUnsortedBlockSpan;
    const cudaStream_t cs = (cudaStream_t) stream;
    const dim3 grid((unsigned) n_blocks, (unsigned) n_tokens);
    if (p.min_p <= 0.0f) {
        sampler_unsorted_stats_kernel<<<grid, kUnsortedThreads, 0, cs>>>(logits, n_vocab, history, history_len, p,
                                                                         n_blocks, buf.blocks);
        sampler_unsorted_pick_kernel<<<(unsigned) n_tokens, kUnsortedThreads, 0, cs>>>(
            logits, n_vocab, history, history_len, p, n_blocks, buf.blocks, out, query, n_query, qprob);
    } else {
        sampler_unsorted_max_kernel<<<grid, kUnsortedThreads, 0, cs>>>(logits, n_vocab, history, history_len, p,
                                                                       n_blocks, buf.blocks, buf.gmax, buf.done);
        sampler_unsorted_minp_pick_kernel<<<grid, kUnsortedThreads, 0, cs>>>(
            logits, n_vocab, history, history_len, p, n_blocks, buf.blocks, buf.gmax, buf.done, out, query, n_query,
            qprob);
    }
    return true;
}

}  // namespace
}  // namespace basalt::kernels
