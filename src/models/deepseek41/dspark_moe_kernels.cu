// src/models/deepseek41/dspark_moe_kernels.cu - MXFP4 MoE kernels of the DSpark drafter (see dspark_kernels.hpp).
#include "models/deepseek41/dspark_kernels.hpp"

#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kRowsPerBlock = 8;        // one warp per output row
constexpr int kRowGroups = 4;           // rows per warp in k_down (32 output rows per block)
constexpr int kGateUpRowGroups = 8;     // rows per warp in k_gate_up (32 output rows = one q8_1 block per block)
constexpr int kMoeGroupTileM = 5;       // max pairs per CTA tile in grouped MXFP4 MoE kernels (<= 30 KiB SMEM -> 2-3 CTAs/SM)
constexpr int kMoeGroupMaxExperts = 128;

struct DsparkMoeTile {
    int32_t expert;   // >= 0 for active expert, -1 for dead-pair zeroing tile
    int32_t offset;   // start index in sorted_pairs[]
    int32_t count;    // 1..kMoeGroupTileM
};

struct DsparkMoeGroupHdr {
    int32_t n_tiles;
    int32_t pairs_stride;   // int32 stride from sorted_pairs[] to tiles[]
    int32_t pad[2];
};

inline int dspark_moe_max_tiles(int pairs, int n_experts, bool has_live) {
    const int groups = pairs < (n_experts + (has_live ? 1 : 0)) ? pairs : (n_experts + (has_live ? 1 : 0));
    return groups + (pairs - groups) / kMoeGroupTileM;
}

// q8_1 activations as the native quantizer writes them: per 32 values an fp16 scale (and sum), then 32 int8.
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};

// One q8_1 block in shared memory with its bytes in the order an MXFP4 block's nibbles come (x[0], x[16], x[1],
// x[17], ...) and its scale; 48 bytes, so the lanes' 16-byte reads (one block each) do not share a bank.
struct XBlock {
    int4 lo, hi;
    float d;
    float pad[3];
};

// Stages `nb` q8_1 blocks into `xs` in nibble order.
__device__ __forceinline__ void stage_q8(const Q81* __restrict__ x, int nb, XBlock* xs) {
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const int* q = reinterpret_cast<const int*>(x[b].qs);
        int w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int a = q[i], c = q[i + 4];   // x[4i..4i+3], x[4i+16..4i+19]
            w[2 * i] = (int) __byte_perm(a, c, 0x5140);
            w[2 * i + 1] = (int) __byte_perm(a, c, 0x7362);
        }
        xs[b].lo = make_int4(w[0], w[1], w[2], w[3]);
        xs[b].hi = make_int4(w[4], w[5], w[6], w[7]);
        xs[b].d = __low2float(x[b].ds);
    }
}

// E2M1 values doubled to signed bytes via register prmt.b32, matching the 4-nibble lookup bit-for-bit.
__device__ __forceinline__ uint32_t mx4_four(uint32_t x) {
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a) : "r"(0x8281807fu), "r"(0x8b878583u), "r"(x));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b) : "r"(0x7d7e7f7fu), "r"(0x74787a7cu), "r"(x ^ 0x8888u));
    return a + b - 0x7f7f7f7fu;
}

__device__ __forceinline__ int2 mx4_signed_pair(uint32_t word) {
    const uint32_t a = mx4_four(word), b = mx4_four(word >> 16);
    return make_int2((int) __byte_perm(a, b, 0x6420), (int) __byte_perm(a, b, 0x7531));
}

__device__ __forceinline__ int e2m1x4(uint32_t q) { return (int) mx4_four(q); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

#include "models/deepseek41/dspark_moe_cpasync.cuh"

// The words of one MXFP4 row in global memory (4-byte aligned, `nb` blocks of 17 bytes) a lane needs: blocks lane,
// lane + 32, ... A block starts at byte 17 * b, so its misalignment is b & 3. The caller pads the matrix by 16 bytes:
// the last block reads up to three bytes past its end.
template <int ITERS>
__device__ __forceinline__ void row_load(const unsigned char* row, int nb, int lane, uint32_t (&w)[ITERS][5]) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b < nb) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row + ((size_t) b * kMxfp4BlockBytes & ~(size_t) 3));
#pragma unroll
            for (int k = 0; k < 5; ++k) w[it][k] = __ldg(p + k);
        }
    }
}

// Dot of a row row_load fetched with staged q8_1 activations; every lane gets the sum. A funnel shift lines each
// block's 16 nibble bytes up; their int8 values meet the activations in dp4a, the block's sum takes both scales.
template <int ITERS>
__device__ __forceinline__ float row_dot(const uint32_t (&w)[ITERS][5], const XBlock* xs, int nb, int lane) {
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const int sh = (b & 3) * 8;
        const float scale = mxfp4_scale((uint8_t) ((w[it][0] >> sh) & 0xff));
        const int4 lo = xs[b].lo, hi = xs[b].hi;
        const int xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n = __funnelshift_rc(w[it][k], w[it][k + 1], sh + 8);   // nibble bytes 4k..4k+3
            s = __dp4a(e2m1x4(n), xw[2 * k], s);
            s = __dp4a(e2m1x4(n >> 16), xw[2 * k + 1], s);
        }
        acc += scale * (xs[b].d * (float) s);
    }
    return warp_sum(acc);
}

// Grid (n_ff / 32, pairs): the block's 8 warps are 4 rows x (gate, up), kGateUpRowGroups (8) times over the activation
// row it staged once; the next group's weights load while this one's dots run, and warp 0 quantizes the 32 outputs
// directly into one q8_1 block.
template <int ITERS>
__global__ void __launch_bounds__(256) k_gate_up(const unsigned char* __restrict__ gw,
                                                 const unsigned char* __restrict__ uw,
                                                 const void* const* __restrict__ gw_ptrs,
                                                 const void* const* __restrict__ uw_ptrs, int n_in, int n_ff,
                                                 const Q81* x, const int32_t* ids, int k,
                                                 float clamp, const int32_t* live, int live_stride,
                                                 kernels::Q81Fm* __restrict__ h_q8) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ float res[kGateUpRowGroups][8];
    const int nb = n_in / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y, t = pair / k, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (live) {
        const int lim = live_stride > 0 ? live[t / live_stride] : *live;
        const int loc = live_stride > 0 ? (t % live_stride) : t;
        if (loc >= lim) return;   // a row nothing reads
    }
    const int e = ids[pair];
    const int r0 = blockIdx.x * kGateUpRowGroups * (kRowsPerBlock / 2);
    const unsigned char* e_base =
        (gw_ptrs && uw_ptrs)
            ? reinterpret_cast<const unsigned char*>((warp & 1) ? uw_ptrs[e] : gw_ptrs[e])
            : (((warp & 1) ? uw : gw) + (size_t) e * (size_t) n_ff * row_bytes);
    const unsigned char* w0 = e_base + (size_t) (r0 + (warp >> 1)) * row_bytes;
    const size_t step = (size_t) (kRowsPerBlock / 2) * row_bytes;   // the warp's row of the next group
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8(x + (size_t) t * nb, nb, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kGateUpRowGroups; ++q) {
        if (q + 1 < kGateUpRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        const float v = row_dot<ITERS>(w[q & 1], xs, nb, lane);
        if (lane == 0) res[q][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < kGateUpRowGroups * (kRowsPerBlock / 2)) {
        const int q = threadIdx.x / (kRowsPerBlock / 2), i = threadIdx.x % (kRowsPerBlock / 2);
        const float g = fminf(res[q][2 * i], clamp);
        const float u = fminf(fmaxf(res[q][2 * i + 1], -clamp), clamp);
        const float hi = g / (1.f + __expf(-g)) * u;
        kernels::q8_1_store_fm(hi, h_q8, (size_t) pair * (size_t) (n_ff / 32) + (size_t) blockIdx.x, threadIdx.x);
    }
}

// Grid (n_out / (8 * kRowGroups), pairs): one warp per output row, kRowGroups rows per warp.
template <int ITERS>
__global__ void __launch_bounds__(256) k_down(const unsigned char* __restrict__ dw,
                                              const void* const* __restrict__ dw_ptrs, int n_ff, int n_out,
                                              const Q81* h, const int32_t* ids, int k,
                                              const int32_t* live, int live_stride, float* __restrict__ d) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    extern __shared__ __align__(16) unsigned char smem[];
    const int nb = n_ff / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * kRowGroups * kRowsPerBlock + warp;
    if (live) {
        const int t = pair / k;
        const int lim = live_stride > 0 ? live[t / live_stride] : *live;
        const int loc = live_stride > 0 ? (t % live_stride) : t;
        if (loc >= lim) {   // a row nothing reads: zeros, so the sums after it stay finite
            if (lane == 0)
                for (int q = 0; q < kRowGroups; ++q) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = 0.f;
            return;
        }
    }
    const int e = ids[pair];
    const unsigned char* e_base =
        dw_ptrs ? reinterpret_cast<const unsigned char*>(dw_ptrs[e]) : (dw + (size_t) e * (size_t) n_out * row_bytes);
    const unsigned char* w0 = e_base + (size_t) r0 * row_bytes;
    const size_t step = (size_t) kRowsPerBlock * row_bytes;   // the warp's row of the next group
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8(h + (size_t) pair * nb, nb, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kRowGroups; ++q) {
        if (q + 1 < kRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        const float v = row_dot<ITERS>(w[q & 1], xs, nb, lane);
        if (lane == 0) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = v;
    }
}

// 1-CTA counting sort of `pairs = n_tokens * k` routed pairs by expert ID into fixed-cap tiles of <= kMoeGroupTileM.
// Dead pairs (filtered by `live`) are collected in bucket `n_experts` and emitted as tiles with `expert = -1`.
__global__ void __launch_bounds__(128)
k_dspark_moe_group(const int32_t* ids, int n_tokens, int k, int n_experts,
                   const int32_t* live, int live_stride, DsparkMoeGroupHdr* __restrict__ hdr) {
    kernels::pdl_wait();
    __shared__ int32_t counts[kMoeGroupMaxExperts + 1];
    __shared__ int32_t base_off[kMoeGroupMaxExperts + 1];
    __shared__ int32_t cursor[kMoeGroupMaxExperts + 1];
    __shared__ int32_t tile_off[kMoeGroupMaxExperts + 1];
    const int tid = (int) threadIdx.x;
    const int pairs = n_tokens * k;
    const int pairs_stride = (pairs + 3) & ~3;
    const int n_buckets = n_experts + 1;
    for (int i = tid; i < n_buckets; i += 128) counts[i] = 0;
    __syncthreads();

    for (int p = tid; p < pairs; p += 128) {
        int bucket = n_experts;
        bool is_live = true;
        if (live) {
            const int t = p / k;
            const int lim = live_stride > 0 ? live[t / live_stride] : *live;
            const int loc = live_stride > 0 ? (t % live_stride) : t;
            is_live = (loc < lim);
        }
        if (is_live) {
            const int e = ids[p];
            if (e >= 0 && e < n_experts) bucket = e;
        }
        atomicAdd(&counts[bucket], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int p_off = 0, t_off = 0;
        for (int b = 0; b < n_buckets; ++b) {
            const int c = counts[b];
            base_off[b] = p_off;
            cursor[b] = p_off;
            tile_off[b] = t_off;
            p_off += c;
            if (c > 0) t_off += (c + kMoeGroupTileM - 1) / kMoeGroupTileM;
        }
        hdr->n_tiles = t_off;
        hdr->pairs_stride = pairs_stride;
    }
    __syncthreads();

    int32_t* sorted_pairs = reinterpret_cast<int32_t*>(hdr + 1);
    DsparkMoeTile* tiles = reinterpret_cast<DsparkMoeTile*>(sorted_pairs + pairs_stride);

    for (int p = tid; p < pairs; p += 128) {
        int bucket = n_experts;
        bool is_live = true;
        if (live) {
            const int t = p / k;
            const int lim = live_stride > 0 ? live[t / live_stride] : *live;
            const int loc = live_stride > 0 ? (t % live_stride) : t;
            is_live = (loc < lim);
        }
        if (is_live) {
            const int e = ids[p];
            if (e >= 0 && e < n_experts) bucket = e;
        }
        const int pos = atomicAdd(&cursor[bucket], 1);
        sorted_pairs[pos] = p;
    }

    for (int b = tid; b < n_buckets; b += 128) {
        const int c = counts[b];
        if (c <= 0) continue;
        const int p0 = base_off[b];
        const int t0 = tile_off[b];
        const int expert = b < n_experts ? b : -1;
        for (int off = 0, ti = 0; off < c; off += kMoeGroupTileM, ++ti) {
            const int cnt = c - off < kMoeGroupTileM ? (c - off) : kMoeGroupTileM;
            tiles[t0 + ti] = DsparkMoeTile{expert, p0 + off, cnt};
        }
    }
    __syncthreads();
    kernels::pdl_launch_dependents();
}

// Stages `count` (<= kMoeGroupTileM) q8_1 rows into bank-conflict-free SoA SMEM (36 bytes/block, nibble order).
__device__ __forceinline__ void stage_q8_multi(const Q81* __restrict__ x, const int32_t* __restrict__ sorted_pairs,
                                               int tile_offset, int count, int k_div, int nb,
                                               int4* __restrict__ xs_lo, int4* __restrict__ xs_hi,
                                               float* __restrict__ xs_d) {
    const int total = count * nb;
    for (int idx = (int) threadIdx.x; idx < total; idx += 256) {
        const int m = idx / nb;
        const int b = idx - m * nb;
        const int pair = sorted_pairs[tile_offset + m];
        const int src_row = k_div > 1 ? (pair / k_div) : pair;
        const Q81& xb = x[(size_t) src_row * nb + b];
        const int* q = reinterpret_cast<const int*>(xb.qs);
        int w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int a = q[i], c = q[i + 4];
            w[2 * i] = (int) __byte_perm(a, c, 0x5140);
            w[2 * i + 1] = (int) __byte_perm(a, c, 0x7362);
        }
        xs_lo[idx] = make_int4(w[0], w[1], w[2], w[3]);
        xs_hi[idx] = make_int4(w[4], w[5], w[6], w[7]);
        xs_d[idx] = __low2float(xb.ds);
    }
}

// Multi-token dot of one MXFP4 weight row (already loaded via `row_load`) against `count` staged q8_1 rows:
// dequantizes each MXFP4 block's 8 int8x4 weight words once and dots against all `count` rows via bank-conflict-free
// LDS.128 from SoA SMEM. Compile-time unrolled over `m` for zero local spills. Bitwise identical per row to `row_dot`.
template <int ITERS>
__device__ __forceinline__ void row_dot_multi_smem(const uint32_t (&w)[ITERS][5],
                                                   const int4* __restrict__ xs_lo,
                                                   const int4* __restrict__ xs_hi,
                                                   const float* __restrict__ xs_d,
                                                   int nb, int lane, int count, float (&out)[kMoeGroupTileM]) {
#pragma unroll
    for (int m = 0; m < kMoeGroupTileM; ++m) out[m] = 0.f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const int sh = (b & 3) * 8;
        const float scale = mxfp4_scale((uint8_t) ((w[it][0] >> sh) & 0xff));
        int dw[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n = __funnelshift_rc(w[it][k], w[it][k + 1], sh + 8);
            dw[2 * k] = e2m1x4(n);
            dw[2 * k + 1] = e2m1x4(n >> 16);
        }
#pragma unroll
        for (int m = 0; m < kMoeGroupTileM; ++m) {
            if (m < count) {
                const int idx = m * nb + b;
                const int4 lo = xs_lo[idx];
                const int4 hi = xs_hi[idx];
                int s = 0;
                s = __dp4a(dw[0], lo.x, s);
                s = __dp4a(dw[1], lo.y, s);
                s = __dp4a(dw[2], lo.z, s);
                s = __dp4a(dw[3], lo.w, s);
                s = __dp4a(dw[4], hi.x, s);
                s = __dp4a(dw[5], hi.y, s);
                s = __dp4a(dw[6], hi.z, s);
                s = __dp4a(dw[7], hi.w, s);
                out[m] += scale * (xs_d[idx] * (float) s);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < kMoeGroupTileM; ++m) {
        if (m < count) out[m] = warp_sum(out[m]);
    }
}

// Grouped gate+up+SwiGLU+Q8_1: grid (n_ff / 32, max_tiles). Each active tile reads expert e's MXFP4 weights once
// across `count` (1..kMoeGroupTileM) pairs and quantizes all `count` outputs in parallel across warps 0..count-1.
template <int ITERS>
__global__ void __launch_bounds__(256, 2)
k_gate_up_grouped(const unsigned char* __restrict__ gw, const unsigned char* __restrict__ uw,
                  const void* const* __restrict__ gw_ptrs, const void* const* __restrict__ uw_ptrs, int n_in, int n_ff,
                  const Q81* x, int k, float clamp, const DsparkMoeGroupHdr* hdr,
                  kernels::Q81Fm* __restrict__ h_q8) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ float res[kMoeGroupTileM][kGateUpRowGroups][8];
    __shared__ int32_t s_pair_ids[kMoeGroupTileM];
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= hdr->n_tiles) return;
    const int32_t* sorted_pairs = reinterpret_cast<const int32_t*>(hdr + 1);
    const DsparkMoeTile tile = reinterpret_cast<const DsparkMoeTile*>(sorted_pairs + hdr->pairs_stride)[tile_idx];
    const int e = tile.expert;
    if (e < 0) return;
    const int count = tile.count;
    const int nb = n_in / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    if ((int) threadIdx.x < count) s_pair_ids[threadIdx.x] = sorted_pairs[tile.offset + (int) threadIdx.x];
    int4* xs_lo = reinterpret_cast<int4*>(smem);
    int4* xs_hi = xs_lo + count * nb;
    float* xs_d = reinterpret_cast<float*>(xs_hi + count * nb);

    const int r0 = (int) blockIdx.x * kGateUpRowGroups * (kRowsPerBlock / 2);
    const unsigned char* e_base =
        (gw_ptrs && uw_ptrs)
            ? reinterpret_cast<const unsigned char*>((warp & 1) ? uw_ptrs[e] : gw_ptrs[e])
            : (((warp & 1) ? uw : gw) + (size_t) e * (size_t) n_ff * row_bytes);
    const unsigned char* w0 = e_base + (size_t) (r0 + (warp >> 1)) * row_bytes;
    const size_t step = (size_t) (kRowsPerBlock / 2) * row_bytes;
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8_multi(x, sorted_pairs, tile.offset, count, k, nb, xs_lo, xs_hi, xs_d);
    __syncthreads();
#pragma unroll 2
    for (int q = 0; q < kGateUpRowGroups; ++q) {
        if (q + 1 < kGateUpRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        float v[kMoeGroupTileM];
        row_dot_multi_smem<ITERS>(w[q & 1], xs_lo, xs_hi, xs_d, nb, lane, count, v);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < kMoeGroupTileM; ++m) {
                if (m < count) res[m][q][warp] = v[m];
            }
        }
    }
    __syncthreads();
    if (warp < count) {
        const int q = lane / (kRowsPerBlock / 2), i = lane % (kRowsPerBlock / 2);
        const float g = fminf(res[warp][q][2 * i], clamp);
        const float u = fminf(fmaxf(res[warp][q][2 * i + 1], -clamp), clamp);
        const float hi = g / (1.f + __expf(-g)) * u;
        const int pair = s_pair_ids[warp];
        kernels::q8_1_store_fm(hi, h_q8, (size_t) pair * (size_t) (n_ff / 32) + (size_t) blockIdx.x, lane);
    }
}

// Grouped down projection: grid (n_out / 32, max_tiles). Active tiles share one load of expert e's MXFP4 weights
// across `count` pairs; dead tiles (`expert < 0`) zero `d[pair]` matching ungrouped `k_down`.
template <int ITERS>
__global__ void __launch_bounds__(256, 2)
k_down_grouped(const unsigned char* __restrict__ dw, const void* const* __restrict__ dw_ptrs, int n_ff, int n_out,
               const Q81* h, const DsparkMoeGroupHdr* hdr, float* __restrict__ d) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    extern __shared__ __align__(16) unsigned char smem[];
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= hdr->n_tiles) return;
    const int32_t* sorted_pairs = reinterpret_cast<const int32_t*>(hdr + 1);
    const DsparkMoeTile tile = reinterpret_cast<const DsparkMoeTile*>(sorted_pairs + hdr->pairs_stride)[tile_idx];
    const int e = tile.expert;
    const int count = tile.count;
    if (e < 0) {
        constexpr int kBlockRows = kRowGroups * kRowsPerBlock;
        const int r_base = (int) blockIdx.x * kBlockRows;
        const int total = count * kBlockRows;
        for (int idx = (int) threadIdx.x; idx < total; idx += 256) {
            const int m = idx / kBlockRows;
            const int r = idx - m * kBlockRows;
            const int pair = sorted_pairs[tile.offset + m];
            d[(size_t) pair * n_out + r_base + r] = 0.f;
        }
        return;
    }
    const int nb = n_ff / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    int32_t pair_ids[kMoeGroupTileM];
#pragma unroll
    for (int m = 0; m < kMoeGroupTileM; ++m) {
        pair_ids[m] = m < count ? sorted_pairs[tile.offset + m] : 0;
    }
    int4* xs_lo = reinterpret_cast<int4*>(smem);
    int4* xs_hi = xs_lo + count * nb;
    float* xs_d = reinterpret_cast<float*>(xs_hi + count * nb);

    const int r0 = (int) blockIdx.x * kRowGroups * kRowsPerBlock + warp;
    const unsigned char* e_base =
        dw_ptrs ? reinterpret_cast<const unsigned char*>(dw_ptrs[e]) : (dw + (size_t) e * (size_t) n_out * row_bytes);
    const unsigned char* w0 = e_base + (size_t) r0 * row_bytes;
    const size_t step = (size_t) kRowsPerBlock * row_bytes;
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8_multi(h, sorted_pairs, tile.offset, count, 1, nb, xs_lo, xs_hi, xs_d);
    __syncthreads();
#pragma unroll 2
    for (int q = 0; q < kRowGroups; ++q) {
        if (q + 1 < kRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        float v[kMoeGroupTileM];
        row_dot_multi_smem<ITERS>(w[q & 1], xs_lo, xs_hi, xs_d, nb, lane, count, v);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < kMoeGroupTileM; ++m) {
                if (m < count) d[(size_t) pair_ids[m] * n_out + r0 + q * kRowsPerBlock] = v[m];
            }
        }
    }
}

__global__ void __launch_bounds__(128)
k_record_routed_ids(const int32_t* ids, int pairs, int k, const int32_t* live,
                    int live_stride, int32_t* __restrict__ out_ids) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    for (int p = (int) threadIdx.x; p < pairs; p += 128) {
        bool is_live = true;
        if (live) {
            const int t = p / k;
            const int lim = live_stride > 0 ? live[t / live_stride] : *live;
            const int loc = live_stride > 0 ? (t % live_stride) : t;
            is_live = (loc < lim);
        }
        out_ids[p] = is_live ? ids[p] : -1;
    }
}

__global__ void k_combine(const float* d, const float* w, const float* shared,
                          int k, int n, float* __restrict__ out) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float s = 0.f;
    for (int j = 0; j < k; ++j) s += w[t * k + j] * d[((size_t) t * k + j) * n + i];
    out[(size_t) t * n + i] = s + shared[(size_t) t * n + i];
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

size_t dspark_moe_group_workspace_bytes(int max_tokens, int k, int max_experts) {
    const int pairs = max_tokens * k > 0 ? max_tokens * k : 1;
    const int pairs_stride = (pairs + 3) & ~3;
    const int experts = max_experts > 0 ? (max_experts < kMoeGroupMaxExperts ? max_experts : kMoeGroupMaxExperts) : 1;
    const int max_tiles = dspark_moe_max_tiles(pairs, experts, true);
    return sizeof(DsparkMoeGroupHdr) + (size_t) pairs_stride * sizeof(int32_t) +
           (size_t) max_tiles * sizeof(DsparkMoeTile);
}

void dspark_moe_group(const int32_t* ids, int n_tokens, int k, int n_experts, const int32_t* live_rows,
                      int live_stride, void* group_ws, void* stream) {
    if (n_tokens <= 0 || k <= 0 || n_experts <= 0 || n_experts > kMoeGroupMaxExperts || !group_ws)
        throw std::invalid_argument("dspark_moe_group: shape");
    kernels::launch_pdl(k_dspark_moe_group, dim3(1), dim3(128), 0, (cudaStream_t) stream, ids, n_tokens, k, n_experts,
                        live_rows, live_stride, static_cast<DsparkMoeGroupHdr*>(group_ws));
    check("dspark_moe_group");
}

void dspark_record_routed_ids(const int32_t* ids, int n_tokens, int k, const int32_t* live_rows, int live_stride,
                              int32_t* out_ids, void* stream) {
    if (n_tokens <= 0 || k <= 0 || !ids || !out_ids) return;
    kernels::launch_pdl(k_record_routed_ids, dim3(1), dim3(128), 0, (cudaStream_t) stream, ids, n_tokens * k, k,
                        live_rows, live_stride, out_ids);
    check("dspark_record_routed_ids");
}

void dspark_moe_gate_up(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1, const int32_t* ids,
                        int n_tokens, int k, float clamp, const int32_t* live_rows, void* h_q8_1, void* stream,
                        int live_stride, const void* group_ws, int n_experts,
                        const void* const* gate_ptrs, const void* const* up_ptrs) {
    const int nb = n_in / kMxfp4BlockElems;
    if (n_in % kMxfp4BlockElems || n_in > 6144 || n_ff % (kGateUpRowGroups * (kRowsPerBlock / 2)))
        throw std::invalid_argument("dspark_moe_gate_up: shape");
    const int iters = (nb + 31) / 32;
    const size_t grouped_smem = (size_t) kMoeGroupTileM * (size_t) nb * 36;
    const int max_tiles = (n_tokens > 0 && k > 0 && n_experts > 0)
                              ? dspark_moe_max_tiles(n_tokens * k, n_experts, true)
                              : 0;
    if (group_ws && n_experts > 0 && n_experts <= kMoeGroupMaxExperts && k > 0 && max_tiles <= 65535) {
        if (!gate_ptrs && !up_ptrs && n_in >= 1024 && (n_in % 1024) == 0 && (n_ff % 32) == 0 &&
            (reinterpret_cast<uintptr_t>(gate_w) & 15u) == 0u && (reinterpret_cast<uintptr_t>(up_w) & 15u) == 0u) {
            const dim3 grid((unsigned) (n_ff / 32), (unsigned) max_tiles);
            kernels::launch_pdl(k_gate_up_cpasync, grid, dim3(512), 0, (cudaStream_t) stream,
                                static_cast<const uint8_t*>(gate_w), static_cast<const uint8_t*>(up_w), n_in, n_ff,
                                static_cast<const Q81*>(x_q8_1), k, clamp,
                                static_cast<const DsparkMoeGroupHdr*>(group_ws), static_cast<kernels::Q81Fm*>(h_q8_1));
            check("dspark_moe_gate_up_cpasync");
            return;
        }
        if (n_tokens > 2 && grouped_smem <= 46080) {
            const dim3 grid((unsigned) (n_ff / (kGateUpRowGroups * (kRowsPerBlock / 2))), (unsigned) max_tiles);
            auto kern = iters <= 3 ? k_gate_up_grouped<3> : iters <= 5 ? k_gate_up_grouped<5> : k_gate_up_grouped<6>;
            kernels::launch_pdl(kern, grid, dim3(256), grouped_smem, (cudaStream_t) stream,
                                (const unsigned char*) gate_w, (const unsigned char*) up_w, gate_ptrs, up_ptrs, n_in,
                                n_ff, (const Q81*) x_q8_1, k, clamp, static_cast<const DsparkMoeGroupHdr*>(group_ws),
                                static_cast<kernels::Q81Fm*>(h_q8_1));
            check("dspark_moe_gate_up_grouped");
            return;
        }
    }
    const size_t smem = (size_t) nb * sizeof(XBlock);
    const dim3 grid(n_ff / (kGateUpRowGroups * (kRowsPerBlock / 2)), n_tokens * k);
    auto kern = iters <= 3 ? k_gate_up<3> : iters <= 5 ? k_gate_up<5> : k_gate_up<6>;
    kernels::launch_pdl(kern, grid, dim3(256), smem, (cudaStream_t) stream, (const unsigned char*) gate_w,
                        (const unsigned char*) up_w, gate_ptrs, up_ptrs, n_in, n_ff, (const Q81*) x_q8_1, ids, k, clamp,
                        live_rows, live_stride, static_cast<kernels::Q81Fm*>(h_q8_1));
    check("dspark_moe_gate_up");
}

void dspark_moe_down(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const int32_t* ids, int n_tokens, int k,
                     const int32_t* live_rows, float* d, void* stream, int live_stride,
                     const void* group_ws, int n_experts, const void* const* down_ptrs) {
    const int nb = n_ff / kMxfp4BlockElems;
    if (n_ff % kMxfp4BlockElems || n_ff > 6144 || n_out % (kRowGroups * kRowsPerBlock))
        throw std::invalid_argument("dspark_moe_down: shape");
    const int iters = (nb + 31) / 32;
    const size_t grouped_smem = (size_t) kMoeGroupTileM * (size_t) nb * 36;
    const int max_tiles = (n_tokens > 0 && k > 0 && n_experts > 0)
                              ? dspark_moe_max_tiles(n_tokens * k, n_experts, true)
                              : 0;
    if (group_ws && n_experts > 0 && n_experts <= kMoeGroupMaxExperts && k > 0 && max_tiles <= 65535) {
        if (!down_ptrs && n_ff == 2304 && (n_out % 16) == 0 && (reinterpret_cast<uintptr_t>(down_w) & 15u) == 0u) {
            const dim3 grid((unsigned) (n_out / 16), (unsigned) max_tiles);
            kernels::launch_pdl(k_down_cpasync<kDownBlks2304>, grid, dim3(256), 0, (cudaStream_t) stream,
                                static_cast<const uint8_t*>(down_w), n_out, static_cast<const Q81*>(h_q8_1),
                                static_cast<const DsparkMoeGroupHdr*>(group_ws), d);
            check("dspark_moe_down_cpasync");
            return;
        }
        if (n_tokens > 2 && grouped_smem <= 46080) {
            const dim3 grid((unsigned) (n_out / (kRowGroups * kRowsPerBlock)), (unsigned) max_tiles);
            auto kern = iters <= 3 ? k_down_grouped<3> : iters <= 5 ? k_down_grouped<5> : k_down_grouped<6>;
            kernels::launch_pdl(kern, grid, dim3(256), grouped_smem, (cudaStream_t) stream,
                                (const unsigned char*) down_w, down_ptrs, n_ff, n_out, (const Q81*) h_q8_1,
                                static_cast<const DsparkMoeGroupHdr*>(group_ws), d);
            check("dspark_moe_down_grouped");
            return;
        }
    }
    const size_t smem = (size_t) nb * sizeof(XBlock);
    const dim3 grid(n_out / (kRowGroups * kRowsPerBlock), n_tokens * k);
    auto kern = iters <= 3 ? k_down<3> : iters <= 5 ? k_down<5> : k_down<6>;
    kernels::launch_pdl(kern, grid, dim3(256), smem, (cudaStream_t) stream, (const unsigned char*) down_w, down_ptrs,
                        n_ff, n_out, (const Q81*) h_q8_1, ids, k, live_rows, live_stride, d);
    check("dspark_moe_down");
}

void dspark_moe_combine(const float* d, const float* w, const float* shared, int n_tokens, int k, int n, float* out,
                        void* stream) {
    const dim3 grid((n + 255) / 256, n_tokens);
    kernels::launch_pdl(k_combine, grid, dim3(256), 0, (cudaStream_t) stream, d, w, shared, k, n, out);
    check("dspark_moe_combine");
}

}  // namespace basalt::models::deepseek41
