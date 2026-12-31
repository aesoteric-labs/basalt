// src/models/deepseek41/kernels/attn_index_dev_group.cuh - graph-capturable dense-step bypass and multi-row
// request-grouped decode indexer kernels for attn_index.cu (indexer_rank_batch_dev + dense bypass helpers).
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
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
#pragma once

#include "attn_index_dense.cuh"
#include "attn_index_l2.cuh"
#include "attn_index_batch.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kDevGroupMaxTok = kMaxT;  // max rows grouped per CTA (8)

// Device-resident plan carved from the front of `workspace` inside indexer_rank_batch_dev.
// Fixed-size, 256-byte aligned, populated and consumed purely on device (zero H2D/D2H/memset/conditionals).
struct alignas(256) DevIdxPlan {
    int32_t any_sparse;
    int32_t n_groups;
    int32_t total_tiles;
    int32_t pad0;
    uint8_t row_dense[kMaxRows];
    uint8_t grp_seg[kMaxRows];
    uint8_t grp_nr[kMaxRows];
    uint8_t grp_all_blks[kMaxRows];
    uint8_t grp_rows[kMaxRows][kDevGroupMaxTok];
    int32_t grp_n_eff[kMaxRows];
    int32_t grp_n_work[kMaxRows];
    int32_t grp_tile_off[kMaxRows + 1];
    int32_t grp_union_cap[kMaxRows];
    size_t grp_union_off[kMaxRows];
};

__global__ void __launch_bounds__(kDenseThreads)
dense_bypass_dev_kernel(int mode, int max_n_comp, int score_ld, const int32_t* qpos, int ratio, int block_size,
                        int32_t* __restrict__ out_ids, int32_t* __restrict__ out_n, int32_t* cand_ids, int32_t* cand_n,
                        const DevIdxPlan* plan) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = (int) blockIdx.x;
    if (!plan->row_dense[r]) return;
    dense_bypass_write_row(mode, max_n_comp, score_ld, qpos[r], ratio, block_size, out_ids + (size_t) r * kTopK,
                           out_n + r, cand_ids ? (cand_ids + (size_t) r * kMaxCandBlocks) : nullptr,
                           cand_n ? (cand_n + r) : nullptr);
}

// ---- conditional GEMV + dense-aware RoPE/select wrappers ------------------------------------------------------

template <int kTok>
__global__ void __launch_bounds__(32 * kGemvWarps)
gemv_bf16_cond_kernel(const uint16_t* __restrict__ w, const float* x, int n_tokens, int in, int out,
                      float* __restrict__ y, const int32_t* active_flag) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    if (!*active_flag) return;
    const int n_chunks = (n_tokens + kTok - 1) / kTok;
    const int g = blockIdx.x * kGemvWarps + (threadIdx.x >> 5);
    const int row = g / n_chunks;
    if (row >= out) return;
    const int t0 = (g - row * n_chunks) * kTok;
    gemv_bf16_row_multi<kTok>(w, x, in, out, row, t0, min(kTok, n_tokens - t0), y);
}

__global__ void idx_rope_round_dev_kernel(float* iq, const int32_t* pos, const float* __restrict__ freq,
                                          const uint8_t* row_dense) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.x;
    if (row_dense[t]) return;
    const int c = threadIdx.x;
    float* v = iq + ((size_t) t * kIdxHeads + blockIdx.y) * kIdxDim;
    float o = v[c];
    const float other = __shfl_xor_sync(0xffffffffu, o, 1);
    if (c >= kIdxDim - kRopeDim) {
        float x0 = (c & 1) ? other : o, x1 = (c & 1) ? o : other;
        rotate_pair(x0, x1, (float) pos[t], freq[(c - (kIdxDim - kRopeDim)) >> 1]);
        o = (c & 1) ? x1 : x0;
    }
    v[c] = rows::round_fp4p(o);
}

__global__ void __launch_bounds__(kTopkThreads)
select_begin_dev_kernel(const float* s, int n, int K, int32_t* __restrict__ out, int out_ld,
                        int32_t* __restrict__ out_n, const int32_t* pos, int ratio, int block_size, SelState* st,
                        size_t stride, const uint8_t* row_dense, int r0) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = blockIdx.y;
    SelState* dst = sel_state(st, stride, t);
    if (row_dense && row_dense[r0 + t]) {
        if (threadIdx.x == 0) dst->mode0 = kSelDone;
        return;
    }
    const int rows = sel_rows(n, pos + t, ratio, block_size);
    select_begin_stage(s + (size_t) n * t, rows, K, out + (size_t) out_ld * t, out_ld, out_n + t, dst);
}

// ---- device classification & request-group planning -----------------------------------------------------------

__global__ void __launch_bounds__(64)
dev_idx_classify_kernel(int mode, int n_rows, int max_n_comp, int score_ld, int ratio, int block_size, int cand_cap,
                        const int32_t* qpos, const int32_t* cand_ids, const int32_t* cand_n, DevIdxPlan* plan) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ int s_warp_sparse[2];
    const int r = (int) threadIdx.x;
    bool sparse = false;
    if (r < n_rows) {
        const int nv = max(0, min(max_n_comp, (qpos[r] + 1) / ratio));
        const int n_blk = (max_n_comp + block_size - 1) / block_size;
        bool dense = false;
        if (mode == 0) {
            dense = (nv <= kTopK);
        } else if (mode == 1) {
            const int n_eff_blk = (nv + block_size - 1) / block_size;
            dense = (nv <= kTopK) && (n_eff_blk <= cand_cap);
        } else {
            const int cn = cand_n[r];
            const bool all_blks = (cn >= n_blk);
            if (all_blks) {
                const int eff_nv = (score_ld > 0) ? min(nv, score_ld) : nv;
                dense = (eff_nv <= kTopK);
            } else {
                const int max_ci = min(score_ld, max(0, cn) * block_size);
                if (max_ci <= kTopK) {
                    dense = true;
                } else if (nv <= kTopK) {
                    const int32_t* cids = cand_ids + (size_t) r * kMaxCandBlocks;
                    int valid_cnt = 0;
                    const int n_cb = (max_ci + block_size - 1) / block_size;
                    for (int i = 0; i < n_cb && valid_cnt <= kTopK; ++i) {
                        const int b = cids[i];
                        if (b >= 0) {
                            const int lo = b * block_size;
                            if (lo < nv) {
                                const int lim = min(block_size, max_ci - i * block_size);
                                valid_cnt += min(lim, nv - lo);
                            }
                        }
                    }
                    dense = (valid_cnt <= kTopK);
                }
            }
        }
        plan->row_dense[r] = dense ? 1 : 0;
        sparse = !dense;
    }
    const int warp = r >> 5;
    const int lane = r & 31;
    const uint32_t m = __ballot_sync(0xffffffffu, sparse);
    if (lane == 0) s_warp_sparse[warp] = (m != 0u) ? 1 : 0;
    __syncthreads();
    if (r == 0) {
        plan->any_sparse = (s_warp_sparse[0] | s_warp_sparse[1]) ? 1 : 0;
        plan->n_groups = 0;
        plan->total_tiles = 0;
    }
}

__global__ void __launch_bounds__(32)
dev_idx_build_groups_kernel(int is_l2, int r0, int nr, int max_n_comp, int score_ld, int ratio, int block_size,
                            int cand_cap, int group_cap, size_t union_ws_bytes, const int32_t* qpos,
                            const uint8_t* row_seg, const int32_t* cand_n, DevIdxPlan* plan) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    if (threadIdx.x != 0) return;
    if (!plan->any_sparse) {
        plan->n_groups = 0;
        plan->total_tiles = 0;
        plan->grp_tile_off[0] = 0;
        return;
    }
    const int n_blk = (max_n_comp + block_size - 1) / block_size;
    int ng = 0;
    for (int loc = 0; loc < nr; ++loc) {
        const int r = r0 + loc;
        if (plan->row_dense[r]) continue;
        const uint8_t seg = row_seg[r];
        const int nv = max(0, min(max_n_comp, (qpos[r] + 1) / ratio));
        const uint8_t ab = (!is_l2 || cand_n[r] >= n_blk) ? 1 : 0;
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (plan->grp_seg[g] == seg && plan->grp_all_blks[g] == ab && (int) plan->grp_nr[g] < group_cap) {
                found = g;
                break;
            }
        }
        if (found < 0) {
            found = ng++;
            plan->grp_seg[found] = seg;
            plan->grp_nr[found] = 0;
            plan->grp_all_blks[found] = ab;
            plan->grp_n_eff[found] = 0;
            plan->grp_union_cap[found] = 0;
            plan->grp_union_off[found] = 0;
        }
        const int t = plan->grp_nr[found]++;
        plan->grp_rows[found][t] = static_cast<uint8_t>(loc);
        if (nv > plan->grp_n_eff[found]) plan->grp_n_eff[found] = nv;
    }

    size_t union_cursor = 0;
    if (is_l2) {
        const int orig_ng = ng;
        for (int g = 0; g < orig_ng; ++g) {
            if (plan->grp_all_blks[g] || plan->grp_nr[g] <= 1) continue;
            const int nt = plan->grp_nr[g];
            const int u_cap = max(1, min(n_blk, nt * cand_cap));
            const size_t need = l2_union_seg_bytes(u_cap);
            if (union_cursor + need <= union_ws_bytes) {
                plan->grp_union_off[g] = union_cursor;
                plan->grp_union_cap[g] = u_cap;
                union_cursor += need;
            } else {
                // Gracefully split into single-row groups (0 union bytes required) if workspace is tight.
                const int r_first = r0 + plan->grp_rows[g][0];
                plan->grp_nr[g] = 1;
                plan->grp_n_eff[g] = max(0, min(max_n_comp, (qpos[r_first] + 1) / ratio));
                plan->grp_union_cap[g] = 0;
                plan->grp_union_off[g] = 0;
                for (int t = 1; t < nt; ++t) {
                    const int loc_t = plan->grp_rows[g][t];
                    const int rt = r0 + loc_t;
                    const int g2 = ng++;
                    plan->grp_seg[g2] = plan->grp_seg[g];
                    plan->grp_nr[g2] = 1;
                    plan->grp_all_blks[g2] = 0;
                    plan->grp_rows[g2][0] = static_cast<uint8_t>(loc_t);
                    plan->grp_n_eff[g2] = max(0, min(max_n_comp, (qpos[rt] + 1) / ratio));
                    plan->grp_union_cap[g2] = 0;
                    plan->grp_union_off[g2] = 0;
                }
            }
        }
    }

    plan->n_groups = ng;
    int off = 0;
    plan->grp_tile_off[0] = 0;
    for (int g = 0; g < ng; ++g) {
        int nw = 0;
        if (plan->grp_union_cap[g] > 0) {
            nw = 0;  // finalized after l2_union_cands_dev_kernel
        } else if (plan->grp_all_blks[g]) {
            nw = min(plan->grp_n_eff[g], score_ld);
        } else {
            const int r = r0 + plan->grp_rows[g][0];
            nw = min(score_ld, max(0, cand_n[r]) * block_size);
        }
        plan->grp_n_work[g] = nw;
        off += (nw + kTcRows - 1) / kTcRows;
        plan->grp_tile_off[g + 1] = off;
    }
    plan->total_tiles = off;
}

// ---- Level-2 per-group candidate union (device-indirect row list) ---------------------------------------------

__global__ void __launch_bounds__(kL2UnionThreads)
l2_union_cands_dev_kernel(int r0, int max_n_comp, int score_ld, int block_size, const int32_t* cand_ids,
                          const int32_t* cand_n, uint8_t* union_ws, DevIdxPlan* plan) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int g = (int) blockIdx.x;
    if (g >= plan->n_groups) return;
    const int union_cap = plan->grp_union_cap[g];
    if (union_cap <= 0) return;

    __shared__ uint32_t s_bits[kL2BitWords];
    __shared__ uint16_t s_off[kL2BitWords];
    __shared__ int wsum[32];
    __shared__ int s_new_n;

    const int tid = threadIdx.x;
    const int nt = plan->grp_nr[g];
    const int n_blk = (max_n_comp + block_size - 1) / block_size;
    const int max_slots = min(kMaxCandBlocks, (score_ld + block_size - 1) / block_size);
    L2UnionPtrs u = l2_union_carve(union_ws + plan->grp_union_off[g], union_cap);

    if (n_blk <= kL2BitWords * 32) {
        const int n_words = (n_blk + 31) >> 5;
        for (int i = tid; i < n_words; i += kL2UnionThreads) s_bits[i] = 0u;
        __syncthreads();

        for (int t = 0; t < nt; ++t) {
            const int r = r0 + plan->grp_rows[g][t];
            const int32_t* yt = cand_ids + (size_t) r * kMaxCandBlocks;
            const int yn = min(max(0, cand_n[r]), max_slots);
            for (int j = tid; j < yn; j += kL2UnionThreads) {
                const int32_t b = yt[j];
                if (b >= 0 && b < n_blk) atomicOr(&s_bits[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();

        int total_u = 0;
        for (int w0 = 0; w0 < n_words; w0 += kL2UnionThreads) {
            const int wi = w0 + tid;
            const uint32_t mask = (wi < n_words) ? s_bits[wi] : 0u;
            int chunk_tot;
            const int pref = block_scan_i32(__popc(mask), chunk_tot, wsum);
            if (wi < n_words) {
                const int base = total_u + pref;
                s_off[wi] = static_cast<uint16_t>(base);
                uint32_t m = mask;
                int k = 0;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    if (base + k < union_cap) u.blk_a[base + k] = (wi << 5) + bit;
                    m &= m - 1u;
                    ++k;
                }
            }
            total_u += chunk_tot;
            __syncthreads();
        }

        const int n_union = min(total_u, union_cap);
        const uint4 none4 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        for (int i = tid; i < n_union; i += kL2UnionThreads) reinterpret_cast<uint4*>(u.slot_a)[i] = none4;
        __syncthreads();

        for (int t = 0; t < nt; ++t) {
            const int r = r0 + plan->grp_rows[g][t];
            const int32_t* yt = cand_ids + (size_t) r * kMaxCandBlocks;
            const int yn = min(max(0, cand_n[r]), max_slots);
            for (int j = tid; j < yn; j += kL2UnionThreads) {
                const int32_t b = yt[j];
                if (b >= 0 && b < n_blk) {
                    const int wi = b >> 5;
                    const uint32_t bit_mask = (1u << (b & 31)) - 1u;
                    const int pos = static_cast<int>(s_off[wi]) + __popc(s_bits[wi] & bit_mask);
                    if (pos < n_union) u.slot_a[(size_t) pos * kMaxT + t] = static_cast<uint16_t>(j);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            u.hdr->all_blks = 0;
            u.hdr->n_union = n_union;
            plan->grp_n_work[g] = n_union * block_size;
        }
        return;
    }

    int32_t* cur_blk = u.blk_a;
    uint16_t* cur_slot = u.slot_a;
    int32_t* nxt_blk = u.blk_b;
    uint16_t* nxt_slot = u.slot_b;

    const int r_first = r0 + plan->grp_rows[g][0];
    const int32_t* y0 = cand_ids + (size_t) r_first * kMaxCandBlocks;
    int cur_n = min(min(max(0, cand_n[r_first]), max_slots), union_cap);
    for (int i = tid; i < cur_n; i += kL2UnionThreads) {
        cur_blk[i] = y0[i];
        uint4 s4 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        s4.x = (s4.x & 0xffff0000u) | static_cast<uint32_t>(i);
        reinterpret_cast<uint4*>(cur_slot)[i] = s4;
    }
    __syncthreads();

    for (int t = 1; t < nt; ++t) {
        const int r = r0 + plan->grp_rows[g][t];
        const int32_t* yt = cand_ids + (size_t) r * kMaxCandBlocks;
        const int yn = min(max(0, cand_n[r]), max_slots);
        if (yn <= 0) continue;
        if (tid == 0) s_new_n = 0;
        __syncthreads();

        for (int j0 = 0; j0 < yn; j0 += kL2UnionThreads) {
            const int j = j0 + tid;
            bool is_new = false;
            int32_t b = -1;
            if (j < yn) {
                b = yt[j];
                const int lo = lower_bound_i32(cur_blk, cur_n, b);
                if (lo < cur_n && cur_blk[lo] == b) {
                    cur_slot[(size_t) lo * kMaxT + t] = static_cast<uint16_t>(j);
                } else {
                    is_new = true;
                }
            }
            int tot;
            const int rank = block_scan(is_new ? 1 : 0, tot, wsum);
            if (is_new && s_new_n + rank < union_cap) {
                u.new_blk[s_new_n + rank] = b;
                u.new_slot[s_new_n + rank] = static_cast<uint16_t>(j);
            }
            __syncthreads();
            if (tid == 0) s_new_n = min(union_cap, s_new_n + tot);
            __syncthreads();
        }

        const int new_n = min(s_new_n, union_cap - cur_n);
        if (new_n <= 0) continue;

        for (int i = tid; i < cur_n; i += kL2UnionThreads) {
            const int32_t b = cur_blk[i];
            const int pos = i + lower_bound_i32(u.new_blk, new_n, b);
            nxt_blk[pos] = b;
            reinterpret_cast<uint4*>(nxt_slot)[pos] = reinterpret_cast<const uint4*>(cur_slot)[i];
        }
        for (int j = tid; j < new_n; j += kL2UnionThreads) {
            const int32_t b = u.new_blk[j];
            const int pos = j + lower_bound_i32(cur_blk, cur_n, b);
            nxt_blk[pos] = b;
            reinterpret_cast<uint4*>(nxt_slot)[pos] = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
            nxt_slot[(size_t) pos * kMaxT + t] = u.new_slot[j];
        }
        __syncthreads();

        int32_t* tb = cur_blk; cur_blk = nxt_blk; nxt_blk = tb;
        uint16_t* ts = cur_slot; cur_slot = nxt_slot; nxt_slot = ts;
        cur_n += new_n;
    }

    if (cur_blk != u.blk_a) {
        for (int i = tid; i < cur_n; i += kL2UnionThreads) {
            u.blk_a[i] = cur_blk[i];
            reinterpret_cast<uint4*>(u.slot_a)[i] = reinterpret_cast<const uint4*>(cur_slot)[i];
        }
        __syncthreads();
    }
    if (tid == 0) {
        u.hdr->all_blks = 0;
        u.hdr->n_union = cur_n;
        plan->grp_n_work[g] = cur_n * block_size;
    }
}

__global__ void __launch_bounds__(32)
dev_idx_finalize_l2_tiles_kernel(DevIdxPlan* plan) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    if (threadIdx.x != 0) return;
    const int ng = plan->n_groups;
    int off = 0;
    plan->grp_tile_off[0] = 0;
    for (int g = 0; g < ng; ++g) {
        off += (plan->grp_n_work[g] + kTcRows - 1) / kTcRows;
        plan->grp_tile_off[g + 1] = off;
    }
    plan->total_tiles = off;
}

// ---- Multi-row request-grouped device-indirect MXFP4 tensor-core scorer ---------------------------------------
// Loads each 64-key tile of a request's `comp_ik` ONCE via 2-stage cp.async and scores all `nt <= kTok` speculative
// rows of that request together. Flat contiguous tile partitioning across gridDim.x CTAs ensures full SM occupancy
// for both speculative (C=4 x K=6) and non-speculative / heterogeneous-context decode batches.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 4 : kTok == 4 ? 3 : kTok <= 6 ? 2 : 1)
#else
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 5 : kTok == 4 ? 4 : kTok == 6 ? 3 : 2)
#endif
idx_score_grouped_dev_tc_kernel(const float* iq, const float* iw, const int32_t* qpos,
                                const void* const* seg_comp_ik, int r0, int max_n_comp, int score_ld, int ratio,
                                int block_size, const int32_t* cand_ids, float w_scale, uint8_t* union_ws,
                                const DevIdxPlan* plan, float* __restrict__ scores) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int total_tiles = plan->total_tiles;
    if (total_tiles <= 0) return;
    const int flat_lo = (int) (((int64_t) blockIdx.x * total_tiles) / gridDim.x);
    const int flat_hi = (int) (((int64_t) (blockIdx.x + 1) * total_tiles) / gridDim.x);
    if (flat_lo >= flat_hi) return;

    constexpr int kThreads = kTok * 64;
    extern __shared__ __align__(128) unsigned char tc_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(tc_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);
    uint16_t* Bs_bf16 = reinterpret_cast<uint16_t*>(part + (size_t) kTok * 2 * kTcRows);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tok = warp >> 1;
    const int half = warp & 1;

    const int ng = plan->n_groups;
    int g = 0;
    while (g < ng && plan->grp_tile_off[g + 1] <= flat_lo) ++g;

    int flat_cur = flat_lo;
    while (flat_cur < flat_hi && g < ng) {
        const int g_tile_start = plan->grp_tile_off[g];
        const int g_tile_end = plan->grp_tile_off[g + 1];
        if (g_tile_end <= flat_cur) { ++g; continue; }

        const int loc_tile_lo = flat_cur - g_tile_start;
        const int loc_tile_hi = min(flat_hi, g_tile_end) - g_tile_start;
        const int nt = plan->grp_nr[g];
        const uint8_t* ik = static_cast<const uint8_t*>(seg_comp_ik[plan->grp_seg[g]]);
        const bool all_blks = plan->grp_all_blks[g] != 0;
        const int n_eff = plan->grp_n_eff[g];
        const int n_work = plan->grp_n_work[g];
        const int u_cap = plan->grp_union_cap[g];

        const int loc_row = (tok < nt) ? (int) plan->grp_rows[g][tok] : 0;
        const int glob_row = r0 + loc_row;
        QueryMxfp4 q;
        load_q_mxfp4(iq, glob_row, half, tok < nt, q);
        const float w0 = (tok < nt) ? (iw[glob_row * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
        const float w1 = (tok < nt) ? (iw[glob_row * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
        const int nv_tok = (tok < nt) ? max(0, min(max_n_comp, (qpos[glob_row] + 1) / ratio)) : 0;

        const int32_t* ublk = nullptr;
        const uint16_t* uslot = nullptr;
        const int32_t* cids0 = nullptr;
        if (!all_blks) {
            if (u_cap > 0) {
                L2UnionPtrs u = l2_union_carve(union_ws + plan->grp_union_off[g], u_cap);
                ublk = u.blk_a;
                uslot = u.slot_a;
            } else {
                const int r_first = r0 + plan->grp_rows[g][0];
                cids0 = cand_ids + (size_t) r_first * kMaxCandBlocks;
            }
        }

        auto load_b = [&](int stage_idx, int tile_base) {
            constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kThreads - 1) / kThreads;
            uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
            for (int iter = 0; iter < kLoadIters; ++iter) {
                const int i = tid + iter * kThreads;
                if (i < kTcRows * kIdxRowChunks) {
                    const int r = i / kIdxRowChunks;
                    const int c = i - r * kIdxRowChunks;
                    const int ci = tile_base + r;
                    int j = -1;
                    if (ci < n_work) {
                        if (all_blks) {
                            j = ci;
                        } else {
                            const int bi = ci / block_size;
                            const int blk = ublk ? ublk[bi] : cids0[bi];
                            j = (blk >= 0) ? (blk * block_size + (ci - bi * block_size)) : -1;
                        }
                    }
                    const bool ok = (j >= 0 && j < n_eff);
                    cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                                 ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                                 ok ? 16 : 0);
                }
            }
        };

        load_b(0, loc_tile_lo * kTcRows);
        cp_commit();
        int stage = 0;

        for (int tile = loc_tile_lo; tile < loc_tile_hi; ++tile) {
            const int cur = stage;
            const int nxt = stage ^ 1;
            if (tile + 1 < loc_tile_hi) load_b(nxt, (tile + 1) * kTcRows);
            cp_commit();
            cp_wait<1>();
            __syncthreads();

            const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
            score_tile64_mxfp4<kThreads>(q, Bcur, Bs_bf16, tok < nt, w0, w1, part + (tok * 2 + half) * kTcRows);
            __syncthreads();

            if (half == 1 && tok < nt) {
                const float* p0 = part + (tok * 2) * kTcRows;
                const float* p1 = p0 + kTcRows;
                float* out_row = scores + (size_t) loc_row * score_ld;
                const int base = tile * kTcRows;
#pragma unroll
                for (int off = 0; off < kTcRows; off += 32) {
                    const int jj = off + lane;
                    const int ci = base + jj;
                    if (ci < n_work) {
                        if (all_blks) {
                            out_row[ci] = (ci < nv_tok) ? (p0[jj] + p1[jj]) : -INFINITY;
                        } else if (ublk) {
                            const int bi = ci / block_size;
                            const uint16_t slot = uslot[(size_t) bi * kMaxT + tok];
                            if (slot != kL2SlotNone) {
                                const int b_off = ci - bi * block_size;
                                const int dst_idx = (int) slot * block_size + b_off;
                                if (dst_idx < score_ld) {
                                    const int j = ublk[bi] * block_size + b_off;
                                    out_row[dst_idx] = (j >= 0 && j < nv_tok) ? (p0[jj] + p1[jj]) : -INFINITY;
                                }
                            }
                        } else {
                            const int bi = ci / block_size;
                            const int blk = cids0[bi];
                            const int j = (blk >= 0) ? (blk * block_size + (ci - bi * block_size)) : -1;
                            out_row[ci] = (j >= 0 && j < nv_tok) ? (p0[jj] + p1[jj]) : -INFINITY;
                        }
                    }
                }
            }
            stage ^= 1;
        }
        cp_wait<0>();
        __syncthreads();

        flat_cur = min(flat_hi, g_tile_end);
        ++g;
    }
}

// ---- Host launch helpers for indexer_rank_batch_dev -----------------------------------------------------------

template <int kTok>
void launch_idx_score_grouped_dev_tc(int max_tiles, int sms, cudaStream_t s, const float* iq, const float* iw,
                                     const int32_t* qpos, const void* const* seg_comp_ik, int r0, int max_n_comp,
                                     int score_ld, int ratio, int block_size, const int32_t* cand_ids, float w_scale,
                                     uint8_t* union_ws, const DevIdxPlan* plan, float* scores) {
    static_assert(tc_smem_bytes<kTok>() <= 49152, "MXFP4 grouped dev indexer smem fits in default 48 KB dynamic shared memory");
    constexpr int kBlocksPerSm = kTok == 2 ? 5 : kTok == 4 ? 4 : kTok == 6 ? 3 : 2;
    const int num_ctas = std::max(1, std::min(max_tiles, kBlocksPerSm * sms));
    kernels::launch_pdl(idx_score_grouped_dev_tc_kernel<kTok>, dim3(num_ctas), dim3(kTok * 64),
                        tc_smem_bytes_dev<kTok>(), s, iq, iw, qpos, seg_comp_ik, r0, max_n_comp, score_ld, ratio,
                        block_size, cand_ids, w_scale, union_ws, plan, scores);
}

void gemv_bf16_cond(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y,
                    const int32_t* active_flag, cudaStream_t s) {
    auto launch = [&]<int kTok>() {
        const int n_chunks = (n_tokens + kTok - 1) / kTok;
        kernels::launch_pdl(gemv_bf16_cond_kernel<kTok>, dim3((out * n_chunks + kGemvWarps - 1) / kGemvWarps),
                            dim3(32 * kGemvWarps), 0, s, w, x, n_tokens, in, out, y, active_flag);
    };
    if (n_tokens == 1) launch.template operator()<1>();
    else if (n_tokens == 2) launch.template operator()<2>();
    else if (n_tokens <= 4) launch.template operator()<4>();
    else launch.template operator()<8>();
    check_launch("gemv_bf16_cond");
}

void select_top_per_row_dev(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n,
                            const int32_t* pos, int ratio, int block_size, SelState* st, int n_tok,
                            const uint8_t* row_dense, int r0, cudaStream_t s) {
    if (n <= kSelOneBlock) {
        kernels::launch_pdl(topk_per_row_kernel, dim3(n_tok), dim3(kTopkThreads), 0, s, scores, n, K, out, out_ld,
                            out_n, pos, ratio, block_size, row_dense, r0);
        return;
    }
    const size_t stride = align256_sz(sizeof(SelState));
    const int n4 = (n + 3) >> 2;
    const int grid_h = std::max(1, std::min((n4 + kSelHistThreads - 1) / kSelHistThreads, kSelBlocks));
    const int grid_c = std::max(1, std::min((n4 + kSelThreads - 1) / kSelThreads, kSelBlocks));
    kernels::launch_pdl(select_begin_dev_kernel, dim3(1, n_tok), dim3(kTopkThreads), 0, s, scores, n, K, out, out_ld,
                        out_n, pos, ratio, block_size, st, stride, row_dense, r0);
    kernels::launch_pdl(select_hist12_kernel, dim3(grid_h, n_tok), dim3(kSelHistThreads), 0, s, scores, n, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_collect1_kernel, dim3(grid_c, n_tok), dim3(kSelThreads), 0, s, scores, n, K, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_collect2_kernel, dim3(grid_c, n_tok), dim3(kSelThreads), 0, s, scores, n, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_final_kernel, dim3(1, n_tok), dim3(kTopkThreads), 0, s, scores, n, out, out_ld, out_n,
                        pos, ratio, block_size, st, stride);
}

void run_indexer_rank_batch_dev(const IndexerBatchDevArgs& a, const float* qr, const int32_t* qpos, float* iq_buf,
                                const float* iw_buf, void* workspace, size_t workspace_bytes, cudaStream_t s) {
    uint8_t* ws_raw = static_cast<uint8_t*>(workspace);
    const uintptr_t ws_base_addr = reinterpret_cast<uintptr_t>(ws_raw);
    const size_t align_pad = (256u - (ws_base_addr & 255u)) & 255u;
    uint8_t* ws_aligned = ws_raw + align_pad;
    const size_t ws_cap = workspace_bytes > align_pad ? (workspace_bytes - align_pad) : 0u;
    if (ws_cap <= sizeof(DevIdxPlan)) throw std::invalid_argument("indexer_rank_batch_dev: workspace too small");

    DevIdxPlan* plan = reinterpret_cast<DevIdxPlan*>(ws_aligned);
    uint8_t* ws_body = ws_aligned + sizeof(DevIdxPlan);
    const size_t body_cap = ws_cap - sizeof(DevIdxPlan);

    const int mode_i = a.mode == IndexMode::Full ? 0 : (a.mode == IndexMode::Level1 ? 1 : 2);
    const int cand_cap = std::min(a.cand_blocks, kMaxCandBlocks);
    const int n_blk_max = (a.max_n_comp + a.block_size - 1) / a.block_size;
    const int score_ld_l2 = std::min(a.max_n_comp, cand_cap * a.block_size);
    const int score_ld_mode = (a.mode == IndexMode::Level2) ? score_ld_l2 : a.max_n_comp;

    // 1) Classify every row on-device for dense-step bypass and immediately emit all dense rows.
    kernels::launch_pdl(dev_idx_classify_kernel, dim3(1), dim3(64), 0, s, mode_i, a.n_rows, a.max_n_comp, score_ld_mode,
                        a.ratio, a.block_size, cand_cap, qpos, a.cand_ids, a.cand_n, plan);
    check_launch("dev_idx_classify");
    kernels::launch_pdl(dense_bypass_dev_kernel, dim3(a.n_rows), dim3(kDenseThreads), 0, s, mode_i, a.max_n_comp,
                        score_ld_mode, qpos, a.ratio, a.block_size, a.out_ids, a.out_n, a.cand_ids, a.cand_n, plan);
    check_launch("dense_bypass_dev");

    // 2) Skip w_q GEMV completely when all rows are dense; skip RoPE/rounding per dense row.
    gemv_bf16_cond(a.w_q, qr, a.n_rows, 1280, kIdxHeads * kIdxDim, iq_buf, &plan->any_sparse, s);
    kernels::launch_pdl(idx_rope_round_dev_kernel, dim3(a.n_rows, kIdxHeads), dim3(kIdxDim), 0, s, iq_buf, qpos,
                        a.rope_freq, plan->row_dense);
    check_launch("idx_rope_round_batch_dev");

    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    const int sms = device_sms();

    auto launch_grouped = [&](int nr, int r0, int score_ld, int max_work_per_row, uint8_t* union_ws,
                              float* scores_base) {
        const int max_tiles = std::max(1, ((max_work_per_row + kTcRows - 1) / kTcRows) * nr);
        if (nr == 2) {
            launch_idx_score_grouped_dev_tc<2>(max_tiles, sms, s, iq_buf, iw_buf, qpos, a.seg_comp_ik, r0, a.max_n_comp,
                                               score_ld, a.ratio, a.block_size, a.cand_ids, w_scale, union_ws, plan,
                                               scores_base);
        } else if (nr <= 4) {
            launch_idx_score_grouped_dev_tc<4>(max_tiles, sms, s, iq_buf, iw_buf, qpos, a.seg_comp_ik, r0, a.max_n_comp,
                                               score_ld, a.ratio, a.block_size, a.cand_ids, w_scale, union_ws, plan,
                                               scores_base);
        } else if (nr == 5) {
            launch_idx_score_grouped_dev_tc<5>(max_tiles, sms, s, iq_buf, iw_buf, qpos, a.seg_comp_ik, r0, a.max_n_comp,
                                               score_ld, a.ratio, a.block_size, a.cand_ids, w_scale, union_ws, plan,
                                               scores_base);
        } else if (nr == 6) {
            launch_idx_score_grouped_dev_tc<6>(max_tiles, sms, s, iq_buf, iw_buf, qpos, a.seg_comp_ik, r0, a.max_n_comp,
                                               score_ld, a.ratio, a.block_size, a.cand_ids, w_scale, union_ws, plan,
                                               scores_base);
        } else {
            launch_idx_score_grouped_dev_tc<8>(max_tiles, sms, s, iq_buf, iw_buf, qpos, a.seg_comp_ik, r0, a.max_n_comp,
                                               score_ld, a.ratio, a.block_size, a.cand_ids, w_scale, union_ws, plan,
                                               scores_base);
        }
    };

    if (a.mode == IndexMode::Level2) {
        auto l2_scores_bytes = [&](int nr) { return align256_sz((size_t) nr * (size_t) score_ld_l2 * sizeof(float)); };
        auto l2_ideal_union = [&](int nr) -> size_t {
            if (nr < 2) return 0u;
            const size_t max_u = std::min((size_t) (nr / 2) * (size_t) n_blk_max, (size_t) nr * (size_t) cand_cap);
            return l2_union_seg_bytes((int) std::max<size_t>(1u, max_u)) + (size_t) (nr / 2) * 512u;
        };
        int tile_rows = 0;
        for (int nr = 1; nr <= a.n_rows; ++nr) {
            if (l2_scores_bytes(nr) + l2_ideal_union(nr) <= body_cap) tile_rows = nr;
            else break;
        }
        if (tile_rows < 2) {
            tile_rows = 0;
            for (int nr = 1; nr <= a.n_rows; ++nr) {
                if (l2_scores_bytes(nr) <= body_cap) tile_rows = nr;
                else break;
            }
        }
        if (tile_rows < 1) throw std::invalid_argument("indexer_rank_batch_dev: workspace too small for Level2");

        for (int r0 = 0; r0 < a.n_rows; r0 += tile_rows) {
            const int nr = std::min(tile_rows, a.n_rows - r0);
            float* scores_base = reinterpret_cast<float*>(ws_body);
            const size_t sb = l2_scores_bytes(nr);
            uint8_t* union_ws = ws_body + sb;
            const size_t union_cap_bytes = body_cap > sb ? (body_cap - sb) : 0u;
            if (nr == 1) {
                const int n_tiles = (score_ld_l2 + kTcRows - 1) / kTcRows;
                const int gx = std::max(1, std::min(n_tiles, std::max(kL2Blocks, 6 * sms)));
                kernels::launch_pdl(idx_score_l2_tc_dev_kernel, dim3(gx, 1), dim3(kL2Threads), l2_smem_bytes_dev(), s, iq_buf,
                                    iw_buf, qpos, a.seg_comp_ik, a.row_seg, r0, a.max_n_comp, score_ld_l2, a.ratio,
                                    a.block_size, a.cand_ids, a.cand_n, w_scale, plan->row_dense, scores_base);
                check_launch("idx_score_l2_tc_dev");
            } else {
                const int group_cap = std::min(nr, kDevGroupMaxTok);
                kernels::launch_pdl(dev_idx_build_groups_kernel, dim3(1), dim3(32), 0, s, 1, r0, nr, a.max_n_comp,
                                    score_ld_l2, a.ratio, a.block_size, cand_cap, group_cap, union_cap_bytes, qpos,
                                    a.row_seg, a.cand_n, plan);
                check_launch("dev_idx_build_groups_l2");
                kernels::launch_pdl(l2_union_cands_dev_kernel, dim3(nr), dim3(kL2UnionThreads), 0, s, r0, a.max_n_comp,
                                    score_ld_l2, a.block_size, a.cand_ids, a.cand_n, union_ws, plan);
                check_launch("l2_union_cands_dev");
                kernels::launch_pdl(dev_idx_finalize_l2_tiles_kernel, dim3(1), dim3(32), 0, s, plan);
                check_launch("dev_idx_finalize_l2_tiles");
                launch_grouped(nr, r0, score_ld_l2, n_blk_max * a.block_size, union_ws, scores_base);
                check_launch("idx_score_l2_grouped_dev");
            }
            kernels::launch_pdl(topk_l2_dev_kernel, dim3(nr), dim3(kTopkThreads), 0, s, scores_base, a.max_n_comp,
                                score_ld_l2, kTopK, a.out_ids, kTopK, a.out_n, qpos, r0, a.ratio, a.block_size,
                                a.cand_ids, a.cand_n, plan->row_dense);
            check_launch("topk_l2_dev");
        }
    } else {
        const size_t sel_per_row = align256_sz(sizeof(SelState));
        auto bytes_for = [&](int nr) {
            const size_t sb = align256_sz((size_t) nr * (size_t) a.max_n_comp * sizeof(float));
            const size_t bb =
                a.mode == IndexMode::Level1 ? align256_sz((size_t) nr * (size_t) n_blk_max * sizeof(float)) : 0u;
            return sb + bb + (size_t) nr * sel_per_row;
        };
        int tile_rows = 0;
        for (int nr = 1; nr <= a.n_rows; ++nr) {
            if (bytes_for(nr) <= body_cap) tile_rows = nr;
            else break;
        }
        if (tile_rows < 1) throw std::invalid_argument("indexer_rank_batch_dev: workspace too small");

        for (int r0 = 0; r0 < a.n_rows; r0 += tile_rows) {
            const int nr = std::min(tile_rows, a.n_rows - r0);
            float* scores_base = reinterpret_cast<float*>(ws_body);
            const size_t scores_bytes = align256_sz((size_t) nr * (size_t) a.max_n_comp * sizeof(float));
            float* bscore_base = reinterpret_cast<float*>(ws_body + scores_bytes);
            const size_t bscore_bytes =
                a.mode == IndexMode::Level1 ? align256_sz((size_t) nr * (size_t) n_blk_max * sizeof(float)) : 0u;
            SelState* sel_base = reinterpret_cast<SelState*>(ws_body + scores_bytes + bscore_bytes);

            if (nr == 1) {
                const int n_tiles = (a.max_n_comp + kTcRows - 1) / kTcRows;
                const int gx = std::max(1, std::min(n_tiles, 6 * sms));
                kernels::launch_pdl(idx_score_l2_tc_dev_kernel, dim3(gx, 1), dim3(kL2Threads), l2_smem_bytes_dev(), s, iq_buf,
                                    iw_buf, qpos, a.seg_comp_ik, a.row_seg, r0, a.max_n_comp, a.max_n_comp, a.ratio,
                                    a.block_size, (const int32_t*) nullptr, (const int32_t*) nullptr, w_scale,
                                    plan->row_dense, scores_base);
                check_launch("idx_score_full_dev");
            } else {
                const int group_cap = std::min(nr, kDevGroupMaxTok);
                kernels::launch_pdl(dev_idx_build_groups_kernel, dim3(1), dim3(32), 0, s, 0, r0, nr, a.max_n_comp,
                                    a.max_n_comp, a.ratio, a.block_size, cand_cap, group_cap, (size_t) 0, qpos,
                                    a.row_seg, (const int32_t*) nullptr, plan);
                check_launch("dev_idx_build_groups_full");
                launch_grouped(nr, r0, a.max_n_comp, a.max_n_comp, nullptr, scores_base);
                check_launch("idx_score_full_grouped_dev");
            }
            if (a.mode == IndexMode::Level1) {
                const int max_bx = std::max(1, (2 * sms + nr - 1) / nr);
                dim3 gb(std::max(1, std::min((n_blk_max + 127) / 128, max_bx)), nr);
                kernels::launch_pdl(block_max_dev_kernel, gb, dim3(128), 0, s, scores_base, qpos + r0, a.max_n_comp,
                                    n_blk_max, a.ratio, a.block_size, plan->row_dense, r0, bscore_base);
                select_top_per_row_dev(bscore_base, n_blk_max, cand_cap, a.cand_ids + (size_t) r0 * kMaxCandBlocks,
                                       kMaxCandBlocks, a.cand_n + r0, qpos + r0, a.ratio, a.block_size, sel_base, nr,
                                       plan->row_dense, r0, s);
                check_launch("cand_blocks_dev");
            }
            select_top_per_row_dev(scores_base, a.max_n_comp, kTopK, a.out_ids + (size_t) r0 * kTopK, kTopK,
                                   a.out_n + r0, qpos + r0, a.ratio, 0, sel_base, nr, plan->row_dense, r0, s);
            check_launch("idx_topk_dev");
        }
    }

    if (a.seg_dfly_sel && a.row_local) {
        kernels::launch_pdl(copy_dfly_sel_dev_kernel, dim3(a.n_rows), dim3(256), 0, s, a.out_ids, a.row_seg,
                            a.row_local, a.seg_dfly_sel);
        check_launch("copy_dfly_sel_dev");
    }
}

}  // namespace
}  // namespace basalt::models::deepseek41
