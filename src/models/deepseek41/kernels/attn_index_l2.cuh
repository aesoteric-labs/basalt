// src/models/deepseek41/kernels/attn_index_l2.cuh - shared-key Level-2 indexer kernels and multi-segment batched
// indexer kernels of attn_index.cu.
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

#include "attn_index_score.cuh"
#include "attn_index_select.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

// ---- Level-2 union workspace layout ---------------------------------------------------------------------------

constexpr uint16_t kL2SlotNone = 0xffffu;
static_assert(kMaxT * sizeof(uint16_t) == sizeof(uint4), "L2 slot rows must match uint4 width");

struct alignas(16) L2UnionHdr {
    int32_t n_union;
    int32_t all_blks;
    int32_t pad[2];
};

__host__ __device__ __forceinline__ constexpr size_t align16_sz(size_t n) { return (n + 15u) & ~static_cast<size_t>(15u); }
__host__ __device__ __forceinline__ constexpr size_t align256_sz(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

__host__ __device__ __forceinline__ constexpr size_t l2_union_seg_bytes(int cap) {
    const size_t blk_b = align16_sz((size_t) cap * sizeof(int32_t));
    const size_t nslot_b = align16_sz((size_t) cap * sizeof(uint16_t));
    const size_t slot_b = align16_sz((size_t) cap * (size_t) kMaxT * sizeof(uint16_t));
    return align256_sz(sizeof(L2UnionHdr) + 3u * blk_b + nslot_b + 2u * slot_b);
}

struct L2UnionPtrs {
    L2UnionHdr* hdr;
    int32_t* blk_a;
    int32_t* blk_b;
    int32_t* new_blk;
    uint16_t* new_slot;
    uint16_t* slot_a;   // [cap][kMaxT]: candidate index in token t's cand_ids, or kL2SlotNone
    uint16_t* slot_b;
};

__device__ __forceinline__ L2UnionPtrs l2_union_carve(uint8_t* base, int cap) {
    const size_t blk_b = align16_sz((size_t) cap * sizeof(int32_t));
    const size_t nslot_b = align16_sz((size_t) cap * sizeof(uint16_t));
    const size_t slot_b = align16_sz((size_t) cap * (size_t) kMaxT * sizeof(uint16_t));
    L2UnionPtrs u;
    u.hdr = reinterpret_cast<L2UnionHdr*>(base);
    uint8_t* p = base + sizeof(L2UnionHdr);
    u.blk_a = reinterpret_cast<int32_t*>(p);     p += blk_b;
    u.blk_b = reinterpret_cast<int32_t*>(p);     p += blk_b;
    u.new_blk = reinterpret_cast<int32_t*>(p);   p += blk_b;
    u.new_slot = reinterpret_cast<uint16_t*>(p); p += nslot_b;
    u.slot_a = reinterpret_cast<uint16_t*>(p);   p += slot_b;
    u.slot_b = reinterpret_cast<uint16_t*>(p);
    return u;
}

// ---- Multi-segment batch descriptors --------------------------------------------------------------------------

struct SegScoreDesc {
    const uint8_t* comp_ik[kMaxRows];
    int32_t row0[kMaxRows];
    int32_t nr[kMaxRows];
    int32_t n_comp[kMaxRows];
    int32_t n_blk[kMaxRows];
    size_t score_off[kMaxRows];
    size_t bscore_off[kMaxRows];
    uint8_t row_seg[kMaxRows];
    uint8_t row_local[kMaxRows];
};
static_assert(sizeof(SegScoreDesc) <= 3584, "SegScoreDesc must fit in CUDA kernel parameter space");

struct SelBatchDesc {
    size_t score_off[kMaxRows];
    int32_t n[kMaxRows];
};
static_assert(sizeof(SelBatchDesc) <= 2048, "SelBatchDesc must fit in CUDA kernel parameter space");

struct L2BatchDesc {
    const uint8_t* comp_ik[kMaxRows];
    int32_t row0[kMaxRows];
    int32_t nr[kMaxRows];
    int32_t n_comp[kMaxRows];
    int32_t score_ld[kMaxRows];
    int32_t union_cap[kMaxRows];
    size_t score_off[kMaxRows];
    size_t union_off[kMaxRows];
    uint8_t row_seg[kMaxRows];
    uint8_t row_local[kMaxRows];
};
static_assert(sizeof(L2BatchDesc) <= 3584, "L2BatchDesc must fit in CUDA kernel parameter space");

// ---- Level-2 sorted union-merge across speculative tokens of a segment ----------------------------------------

constexpr int kL2UnionThreads = 512;
constexpr int kL2BitWords = 4096;  // covers up to 131,072 blocks (2M context at block_size=16) in shared memory

__device__ __forceinline__ int lower_bound_i32(const int32_t* arr, int n, int32_t val) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ int block_scan_i32(int v, int& total, int* wsum) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    int base = 0, tot = 0;
    for (int i = 0; i < nw; ++i) {
        if (i < warp) base += wsum[i];
        tot += wsum[i];
    }
    total = tot;
    return base + x - v;
}

// Stage (512 threads): merge `nr` sorted ascending candidate-block lists into unique ascending `blk_a[0..n_union)`
// with compact per-token output slot indices `slot_a[u * kMaxT + t]` (kL2SlotNone if block u is absent for token t).
// Because each token's score is scattered straight into its own compact [0..cand_n[t] * block_size) range, top-k
// never scans more than cand_n[t] * block_size floats regardless of union size.
__device__ void l2_union_cands_stage(const int32_t* cand_ids, const int32_t* cand_n, int nr, int n_blk,
                                     uint8_t* union_base, int union_cap) {
    __shared__ uint32_t s_bits[kL2BitWords];
    __shared__ uint16_t s_off[kL2BitWords];
    __shared__ int wsum[32];
    __shared__ int s_new_n;

    const int tid = threadIdx.x;
    L2UnionPtrs u = l2_union_carve(union_base, union_cap);

    bool all_blks = true;
    for (int t = 0; t < nr; ++t) {
        if (cand_n[t] < n_blk) {
            all_blks = false;
            break;
        }
    }
    if (all_blks) {
        if (tid == 0) {
            u.hdr->all_blks = 1;
            u.hdr->n_union = n_blk;
        }
        return;
    }

    if (n_blk <= kL2BitWords * 32) {
        const int n_words = (n_blk + 31) >> 5;
        for (int i = tid; i < n_words; i += kL2UnionThreads) s_bits[i] = 0u;
        __syncthreads();

        for (int t = 0; t < nr; ++t) {
            const int32_t* yt = cand_ids + (size_t) t * kMaxCandBlocks;
            const int yn = cand_n[t];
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

        for (int t = 0; t < nr; ++t) {
            const int32_t* yt = cand_ids + (size_t) t * kMaxCandBlocks;
            const int yn = cand_n[t];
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
        }
        return;
    }

    int32_t* cur_blk = u.blk_a;
    uint16_t* cur_slot = u.slot_a;
    int32_t* nxt_blk = u.blk_b;
    uint16_t* nxt_slot = u.slot_b;

    int cur_n = min(cand_n[0], union_cap);
    for (int i = tid; i < cur_n; i += kL2UnionThreads) {
        cur_blk[i] = cand_ids[i];
        uint4 s4 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        s4.x = (s4.x & 0xffff0000u) | static_cast<uint32_t>(i);
        reinterpret_cast<uint4*>(cur_slot)[i] = s4;
    }
    __syncthreads();

    for (int t = 1; t < nr; ++t) {
        const int32_t* yt = cand_ids + (size_t) t * kMaxCandBlocks;
        const int yn = cand_n[t];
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
            const int r = block_scan(is_new ? 1 : 0, tot, wsum);
            if (is_new && s_new_n + r < union_cap) {
                u.new_blk[s_new_n + r] = b;
                u.new_slot[s_new_n + r] = static_cast<uint16_t>(j);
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
    }
}

__global__ void __launch_bounds__(kL2UnionThreads)
l2_union_cands_batch_kernel(const int32_t* cand_ids, const int32_t* cand_n, int block_size,
                            uint8_t* union_ws, L2BatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int s = blockIdx.x;
    const int r0 = desc.row0[s];
    const int n_blk = (desc.n_comp[s] + block_size - 1) / block_size;
    l2_union_cands_stage(cand_ids + (size_t) r0 * kMaxCandBlocks, cand_n + r0, desc.nr[s], n_blk,
                         union_ws + desc.union_off[s], desc.union_cap[s]);
}

// ---- Shared-key Level-2 tensor-core scorer (batched across segments & speculative tokens) ---------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 4 : kTok == 4 ? 3 : kTok == 5 ? 2 : 1)
#else
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 6 : kTok == 4 ? 4 : kTok == 5 ? 3 : 2)
#endif
idx_score_l2_shared_batch_tc_kernel(const float* iq, const float* iw, const int32_t* qpos,
                                    int ratio, int block_size, float w_scale,
                                    uint8_t* union_ws, float* __restrict__ scores, L2BatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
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

    const int s = blockIdx.y;
    const int r0 = desc.row0[s];
    const int nt = desc.nr[s];
    const int n_comp = desc.n_comp[s];
    const int score_ld = desc.score_ld[s];
    const uint8_t* ik = desc.comp_ik[s];
    const int32_t* pos = qpos + r0;

    L2UnionPtrs u = l2_union_carve(union_ws + desc.union_off[s], desc.union_cap[s]);
    const bool all_blks = u.hdr->all_blks != 0;
    const int n_union = u.hdr->n_union;
    const int n_eff = eff_rows(pos, nt, ratio, n_comp);
    const int n_rows_u = all_blks ? n_eff : (n_union * block_size);
    if (blockIdx.x * kTcRows >= n_rows_u) return;

    const int32_t* ublk = u.blk_a;
    const uint16_t* uslot = u.slot_a;

    QueryMxfp4 q;
    load_q_mxfp4(iq, r0 + tok, half, tok < nt, q);
    const float w0 = tok < nt ? (iw[(r0 + tok) * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(r0 + tok) * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? min(n_comp, (pos[tok] + 1) / ratio) : 0;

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
                if (ci < n_rows_u) {
                    if (all_blks) {
                        j = ci;
                    } else {
                        const int bi = ci / block_size;
                        j = ublk[bi] * block_size + (ci - bi * block_size);
                    }
                }
                const bool ok = (j >= 0 && j < n_eff);
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    float* seg_scores = scores + desc.score_off[s];
    for (int base = blockIdx.x * kTcRows; base < n_rows_u; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_rows_u) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
        score_tile64_mxfp4<kThreads>(q, Bcur, Bs_bf16, tok < nt, w0, w1, part + (tok * 2 + half) * kTcRows);
        __syncthreads();
        if (half == 1 && tok < nt) {
            const float* p0 = part + (tok * 2) * kTcRows;
            const float* p1 = p0 + kTcRows;
            float* out_row = seg_scores + (size_t) tok * score_ld;
#pragma unroll
            for (int off = 0; off < kTcRows; off += 32) {
                const int jj = off + lane;
                const int ci = base + jj;
                if (ci < n_rows_u) {
                    if (all_blks) {
                        if (ci < nv_tok) out_row[ci] = p0[jj] + p1[jj];
                    } else {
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
                    }
                }
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Single-token-per-segment batched Level-2 (or Full/Level1 when cand_ids == nullptr) scorer: 4 warps per block.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
__global__ void __launch_bounds__(kL2Threads, 3)
#else
__global__ void __launch_bounds__(kL2Threads, 6)
#endif
idx_score_l2_batch1_tc_kernel(const float* iq, const float* iw, const int32_t* qpos,
                              int ratio, int block_size, const int32_t* cand_ids, const int32_t* cand_n,
                              float w_scale, float* __restrict__ scores, L2BatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    extern __shared__ __align__(128) unsigned char l2_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(l2_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);
    uint16_t* Bs_bf16 = reinterpret_cast<uint16_t*>(part + (size_t) 2 * kTcRows);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int half = warp & 1;
    const int n_half = warp >> 1;

    const int s = blockIdx.y;
    const int r0 = desc.row0[s];
    const int n_comp = desc.n_comp[s];
    const uint8_t* ik = desc.comp_ik[s];
    const int nv = min(n_comp, (qpos[r0] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_ids ? cand_n[r0] : n_blk;
    const bool all_blks = !cand_ids || cn >= n_blk;
    const int n_cand = all_blks ? nv : min(n_comp, cn * block_size);
    if (blockIdx.x * kTcRows >= n_cand) return;

    const int32_t* cids = cand_ids ? cand_ids + (size_t) r0 * kMaxCandBlocks : nullptr;
    QueryMxfp4 q;
    load_q_mxfp4(iq, r0, half, true, q);
    const float w0 = iw[r0 * kIdxHeads + half * 16 + group] * w_scale;
    const float w1 = iw[r0 * kIdxHeads + half * 16 + group + 8] * w_scale;
    float* out_row = scores + desc.score_off[s];

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kL2Threads - 1) / kL2Threads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kL2Threads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int ci = tile_base + r;
                int j = -1;
                if (ci < n_cand) j = all_blks ? ci : (cids[ci / block_size] * block_size + (ci % block_size));
                const bool ok = (j >= 0 && j < nv);
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kTcRows; base < n_cand; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_cand) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const int n_base = n_half * 32;
        const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
        unpack_keys_to_bf16<kTcRows, kL2Threads>(Bcur, 0, Bs_bf16);
        __syncthreads();
#endif
        score_keys_mxfp4<4>(q, Bcur, n_base, Bs_bf16, n_base, w0, w1, part + half * kTcRows);

        __syncthreads();
        if (half == 1) {
            const int jj = n_base + lane;
            const int ci = base + jj;
            if (ci < n_cand) {
                const int j = all_blks ? ci : (cids[ci / block_size] * block_size + (ci % block_size));
                out_row[ci] = (j >= 0 && j < nv) ? (part[jj] + part[kTcRows + jj]) : -INFINITY;
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Batched Level-2 top-k over all rows of all segments in one launch (gridDim.x = R_g).
// Each token's compact score buffer holds exactly cand_n[r] * block_size (or nv when all_blks) entries.
__global__ void __launch_bounds__(kTopkThreads)
topk_l2_shared_batch_kernel(const float* scores, int K, int32_t* __restrict__ out, int out_ld,
                            int32_t* __restrict__ out_n, const int32_t* qpos, int ratio, int block_size,
                            const int32_t* cand_ids, const int32_t* cand_n, L2BatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.x;
    const int s = desc.row_seg[r];
    const int loc = desc.row_local[r];
    const int r_global = desc.row0[s] + loc;
    const int n_comp = desc.n_comp[s];
    const int nv = min(n_comp, (qpos[r_global] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_n[r_global];
    const bool all_blks = cn >= n_blk;
    const int n_rows = all_blks ? nv : min(n_comp, cn * block_size);
    const float* row_s = scores + desc.score_off[s] + (size_t) loc * desc.score_ld[s];
    topk_block_impl(row_s, n_rows, K, out + (size_t) r_global * out_ld, out_ld, out_n + r_global,
                    all_blks ? nullptr : (cand_ids + (size_t) r_global * kMaxCandBlocks), block_size);
}

// ---- Multi-segment batched Full / Level-1 kernels -------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 4 : kTok == 4 ? 3 : kTok == 5 ? 2 : 1)
#else
template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 6 : kTok == 4 ? 4 : kTok == 5 ? 3 : 2)
#endif
idx_score_seg_batch_tc_kernel(const float* iq, const float* iw, const int32_t* qpos,
                              int ratio, float w_scale, float* __restrict__ scores, SegScoreDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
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

    const int s = blockIdx.y;
    const int r0 = desc.row0[s];
    const int nt = desc.nr[s];
    const int n_comp = desc.n_comp[s];
    const uint8_t* ik = desc.comp_ik[s];
    const int32_t* pos = qpos + r0;
    const int n_eff = eff_rows(pos, nt, ratio, n_comp);
    if (blockIdx.x * kTcRows >= n_eff) return;

    QueryMxfp4 q;
    load_q_mxfp4(iq, r0 + tok, half, tok < nt, q);
    const float w0 = tok < nt ? (iw[(r0 + tok) * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(r0 + tok) * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? ((pos[tok] + 1) / ratio) : 0;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kThreads - 1) / kThreads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kThreads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int j = tile_base + r;
                const bool ok = j < n_eff;
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    float* seg_scores = scores + desc.score_off[s];
    for (int base = blockIdx.x * kTcRows; base < n_eff; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_eff) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
        score_tile64_mxfp4<kThreads>(q, Bcur, Bs_bf16, tok < nt, w0, w1, part + (tok * 2 + half) * kTcRows);
        __syncthreads();
        if (half == 1 && tok < nt) {
            const float* p0 = part + (tok * 2) * kTcRows;
            const float* p1 = p0 + kTcRows;
            float* out_row = seg_scores + (size_t) tok * n_comp;
#pragma unroll
            for (int off = 0; off < kTcRows; off += 32) {
                const int jj = off + lane;
                const int j = base + jj;
                if (j < n_eff) out_row[j] = j < nv_tok ? (p0[jj] + p1[jj]) : -INFINITY;
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

__global__ void block_max_seg_batch_kernel(const float* scores, const int32_t* qpos, int ratio, int block_size,
                                           float* __restrict__ bscore, SegScoreDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int s = desc.row_seg[r];
    const int loc = desc.row_local[r];
    const int r0 = desc.row0[s];
    const int n_comp = desc.n_comp[s];
    const int n_blk = desc.n_blk[s];
    const int n_eff = eff_rows(qpos + r0, desc.nr[s], ratio, n_comp);
    const int n_eff_blk = (n_eff + block_size - 1) / block_size;
    const int nv = (qpos[r0 + loc] + 1) / ratio;
    const int newest_blk = nv > 0 ? (nv - 1) / block_size : -1;
    const float* sc = scores + desc.score_off[s] + (size_t) loc * n_comp;
    float* bs = bscore + desc.bscore_off[s] + (size_t) loc * n_blk;
    const int stride = gridDim.x * blockDim.x;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < n_eff_blk; b += stride) {
        float m = -INFINITY;
        for (int j = b * block_size; j < min(n_eff, (b + 1) * block_size); ++j) m = fmaxf(m, sc[j]);
        if (b == newest_blk) m += 1e30f;
        bs[b] = m;
    }
}

// Single-block top-k batched across multiple segments (used when max_n <= kSelOneBlock).
__global__ void __launch_bounds__(kTopkThreads)
topk_seg_batch_kernel(const float* s_base, int K, int32_t* __restrict__ out, int out_ld,
                      int32_t* __restrict__ out_n, const int32_t* pos, int ratio, int block_size,
                      SelBatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.x;
    const int rows = sel_rows(desc.n[r], pos + r, ratio, block_size);
    topk_block(s_base + desc.score_off[r], rows, K, out + (size_t) out_ld * r, out_ld, out_n + r);
}

// Multi-segment batched wrappers around select_*_stage (gridDim.y = R_g across all batched segments).
__global__ void __launch_bounds__(kTopkThreads)
select_begin_batch_kernel(const float* s_base, int K, int32_t* __restrict__ out, int out_ld,
                          int32_t* __restrict__ out_n, const int32_t* pos, int ratio, int block_size,
                          SelState* st, size_t stride, SelBatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int rows = sel_rows(desc.n[r], pos + r, ratio, block_size);
    select_begin_stage(s_base + desc.score_off[r], rows, K, out + (size_t) out_ld * r, out_ld, out_n + r,
                       sel_state(st, stride, r));
}

__global__ void __launch_bounds__(kSelHistThreads)
select_hist12_batch_kernel(const float* s_base, const int32_t* pos, int ratio, int block_size,
                           SelState* st, size_t stride, SelBatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int rows = sel_rows(desc.n[r], pos + r, ratio, block_size);
    select_hist12_stage(s_base + desc.score_off[r], rows, blockIdx.x, gridDim.x, sel_state(st, stride, r));
}

__global__ void __launch_bounds__(kSelThreads)
select_collect1_batch_kernel(const float* s_base, int K, const int32_t* pos, int ratio, int block_size,
                             SelState* st, size_t stride, SelBatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int rows = sel_rows(desc.n[r], pos + r, ratio, block_size);
    select_collect1_stage(s_base + desc.score_off[r], rows, K, blockIdx.x, gridDim.x, sel_state(st, stride, r));
}

__global__ void __launch_bounds__(kSelThreads)
select_collect2_batch_kernel(const float* s_base, const int32_t* pos, int ratio, int block_size,
                             SelState* st, size_t stride, SelBatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int rows = sel_rows(desc.n[r], pos + r, ratio, block_size);
    select_collect2_stage(s_base + desc.score_off[r], rows, blockIdx.x, gridDim.x, sel_state(st, stride, r));
}

__global__ void __launch_bounds__(kTopkThreads)
select_final_batch_kernel(const float* s_base, int32_t* __restrict__ out, int out_ld,
                          int32_t* __restrict__ out_n, const int32_t* pos, int ratio, int block_size,
                          SelState* st, size_t stride, SelBatchDesc desc) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int rows = sel_rows(desc.n[r], pos + r, ratio, block_size);
    select_final_stage(s_base + desc.score_off[r], rows, out + (size_t) out_ld * r, out_ld, out_n + r,
                       sel_state(st, stride, r));
}

}  // namespace
}  // namespace basalt::models::deepseek41
