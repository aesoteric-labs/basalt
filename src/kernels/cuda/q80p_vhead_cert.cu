// src/kernels/cuda/q80p_vhead_cert.cu - in-place certified two-stage verify head over bit-planed Q8_0 weights
// (`q80p_pack`, 0 extra proxy VRAM), supporting 1..64 columns via INT8 tensor-core screening over the in-place
// `scales` + 2-bit `top` plane, `VheadColCert` (top-p / min-p certification), and `VheadCandOut` (compact exact
// candidate list export for DSpark Markov narrowing).
//
// Built with --use_fast_math like q80p_vhead.cu and q80_vhead.cu.
#include "basalt/kernels/q80p_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80p.cuh"
#include "basalt/kernels/q80p_dot.cuh"
#include "basalt/log.hpp"
#include "vhead_score.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

using namespace vhead_detail;

// Fixed-threshold 2-bit MSB plane (`64 * (top - 1.5)`) has slightly wider error tail than per-block fitted 2-bit
// proxies (`VDELTA = 4.0`); +0.75 margin eliminates rank-64 misses while keeping rescored counts ~1.6% of vocab.
constexpr float kTop2Delta = 4.75f;

template <int NB>
constexpr int kTcWarps = (NB == 160) ? 8 : 4;  // 8 warps (256 thr) for NB=160; 4 warps (128 thr) for NB=64, 80
template <int NB>
constexpr int kTcBpw = NB / kTcWarps<NB>;       // 20 for NB=160, 20 for NB=80, 16 for NB=64
template <int NB>
constexpr int kTcThreads = kTcWarps<NB> * WARP;

// Shared-memory tile strides chosen so 16 rows x 8-row MMA broadcasts hit distinct banks (zero bank conflicts).
template <int NB>
constexpr int kTopStride = NB + 1;  // odd uint2 stride -> row stride = 2*(NB+1) banks = 2 mod 32
template <int NB>
constexpr int kScStride = NB + 2;   // even half stride -> 4-byte aligned, odd bank stride = (NB+2)/2 mod 32

template <int NB>
constexpr int kTopVecLoads = (8 * NB) / kTcThreads<NB>;                    // exact: 5 (NB=160,80), 4 (NB=64)
template <int NB>
constexpr int kScVecLoads = (2 * NB + kTcThreads<NB> - 1) / kTcThreads<NB>;  // 2 (NB=160,80), 1 (NB=64)

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ uint32_t pack_xmeta(half ds_lo, int sum_q) {
    const uint16_t dd_bits = __half_as_ushort(ds_lo);
    const uint16_t sum_bits = (uint16_t) (int16_t) sum_q;
    return (uint32_t) dd_bits | ((uint32_t) sum_bits << 16);
}

// Per-thread register prefetch buffer for one 16-row tile of `top` (8 B/blk) + `scales` (2 B/blk).
// Only reads 10/34 (29.4%) of the bit-planed Q8_0 matrix in place, 100% coalesced via 16-byte __ldcs loads.
template <int NB>
struct Top2TileBuf {
    uint4 top[kTopVecLoads<NB>];
    uint4 sc[kScVecLoads<NB>];
};

template <int NB>
__device__ __forceinline__ void tile_load(const uint8_t* __restrict__ w, int tile, int n_out, int tid,
                                          Top2TileBuf<NB>& buf) {
    constexpr int NT = kTcThreads<NB>;
    constexpr int kTopPairs = NB / 2;   // uint4s per row of `top`
    constexpr int kScOcts = NB / 8;     // uint4s per row of `scales`
    constexpr size_t RB = q80p::row_bytes(NB);
    const int r0 = tile * 16;
#pragma unroll
    for (int k = 0; k < kTopVecLoads<NB>; ++k) {
        const int it = tid + k * NT;
        const int lr = it / kTopPairs;
        const int b2 = it - lr * kTopPairs;
        const int r = min(r0 + lr, n_out - 1);
        buf.top[k] = __ldcs(reinterpret_cast<const uint4*>(w + (size_t) r * RB + q80p::top_at(NB)) + b2);
    }
#pragma unroll
    for (int k = 0; k < kScVecLoads<NB>; ++k) {
        const int it = tid + k * NT;
        if (it < 16 * kScOcts) {
            const int lr = it / kScOcts;
            const int b8 = it - lr * kScOcts;
            const int r = min(r0 + lr, n_out - 1);
            buf.sc[k] = __ldcs(reinterpret_cast<const uint4*>(w + (size_t) r * RB + q80p::kScales) + b8);
        }
    }
}

template <int NB>
__device__ __forceinline__ void tile_store(const Top2TileBuf<NB>& buf, int tid, uint2 (&top_s)[16][kTopStride<NB>],
                                           half (&sc_s)[16][kScStride<NB>]) {
    constexpr int NT = kTcThreads<NB>;
    constexpr int kTopPairs = NB / 2;
    constexpr int kScOcts = NB / 8;
#pragma unroll
    for (int k = 0; k < kTopVecLoads<NB>; ++k) {
        const int it = tid + k * NT;
        const int lr = it / kTopPairs;
        const int b2 = it - lr * kTopPairs;
        top_s[lr][2 * b2] = make_uint2(buf.top[k].x, buf.top[k].y);
        top_s[lr][2 * b2 + 1] = make_uint2(buf.top[k].z, buf.top[k].w);
    }
#pragma unroll
    for (int k = 0; k < kScVecLoads<NB>; ++k) {
        const int it = tid + k * NT;
        if (it < 16 * kScOcts) {
            const int lr = it / kScOcts;
            const int b8 = it - lr * kScOcts;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sc_s[lr][8 * b8]);
            dst[0] = buf.sc[k].x;
            dst[1] = buf.sc[k].y;
            dst[2] = buf.sc[k].z;
            dst[3] = buf.sc[k].w;
        }
    }
}

// Flush one disjoint chunk of tiles' column maxima (16 lanes per column) into the histogram and reset vmax.
template <int NC>
__device__ __forceinline__ void emit_tc_max(float& vmax, const int* bad, int lane, int ocol, VScratch* vs) {
#pragma unroll
    for (int o = 8; o; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
    if ((lane & 15) == 0 && ocol < NC && !bad[ocol] && vcert_is_finite(vmax)) {
        const float mc = fminf(fmaxf(vmax, -1000.0f), 1000.0f);
        const int bin = min(VHIST - 1, max(0, (int) floorf(mc * VBIN) + VHIST / 2));
        atomicAdd(&vs->hist[ocol][bin], 1u);
    }
    vmax = __int_as_float(0xff800000);
}

// Stage 1 (1..8 columns): INT8 tensor-core (`mma.sync.aligned.m16n8k32`) screen directly over in-place `q80p`
// `scales` and 2-bit `top` plane (0 extra proxy VRAM). Each warp owns `kTcBpw<NB>` blocks of every 16-row tile,
// keeps its column B fragments in registers, reduces across warps in fixed warp order, and emits disjoint tile-chunk
// maxima into `vs->hist`. `x` has no __restrict__ so nvcc never hoists loads above `pdl_wait`.
template <int NB, int NC>
__global__ void __launch_bounds__(kTcThreads<NB>)
q80p_tc_screen_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* __restrict__ y, int n_out,
                      VScratch* __restrict__ vs, const int* col_from) {
    constexpr int WARPS = kTcWarps<NB>;
    constexpr int BPW = kTcBpw<NB>;
    constexpr int THREADS = kTcThreads<NB>;
    __shared__ uint2 top_s[16][kTopStride<NB>];
    __shared__ half sc_s[16][kScStride<NB>];
    __shared__ uint2 xf[NB][4];           // packed {half dd, int16 sum(q)} per col pair (matches wide kernel)
    __shared__ float red[WARPS][16][9];
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int sh = 2 * t;
    const int n_tiles = (n_out + 15) / 16;
    int tile = blockIdx.x;
    Top2TileBuf<NB> cur;
    if (tile < n_tiles) tile_load<NB>(w, tile, n_out, tid, cur);   // constant weights via __ldcs before wait
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    if (tid < NC) bad[tid] = 0;
    __syncthreads();
    for (int i = tid; i < NB * 8; i += THREADS) {
        const int b = i >> 3, col = i & 7;
        uint32_t pk = 0u;
        if (col < NC) {
            const Q81Block* blk = x + (size_t) col * NB + b;
            const int* q = reinterpret_cast<const int*>(blk->qs);
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
            const half dh = __low2half(blk->ds);
            pk = pack_xmeta(dh, sum);
            if ((__half_as_ushort(dh) & 0x7c00u) == 0x7c00u) bad[col] = 1;
        }
        reinterpret_cast<uint32_t*>(&xf[b][col >> 1])[col & 1] = pk;
    }
    uint32_t bf[BPW][2];
#pragma unroll
    for (int jj = 0; jj < BPW; ++jj) {
        const int b = warp * BPW + jj;
        if (g < NC) {
            const int* q = reinterpret_cast<const int*>(x[(size_t) g * NB + b].qs);
            bf[jj][0] = (uint32_t) q[t];
            bf[jj][1] = (uint32_t) q[4 + t];
        } else {
            bf[jj][0] = bf[jj][1] = 0u;
        }
    }
    __syncthreads();
    const int orow = tid & 15, ocol = tid >> 4;
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    float vmax = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += gridDim.x) {
        tile_store<NB>(cur, tid, top_s, sc_s);
        __syncthreads();
        const int nt = tile + gridDim.x;
        Top2TileBuf<NB> nxt;
        if (nt < n_tiles) tile_load<NB>(w, nt, n_out, tid, nxt);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int jj = 0; jj < BPW; ++jj) {
            const int b = warp * BPW + jj;
            const uint2 t_lo = top_s[g][b];
            const uint2 t_hi = top_s[g + 8][b];
            const uint32_t a[4] = {
                (t_lo.x >> sh) & 0x03030303u,
                (t_hi.x >> sh) & 0x03030303u,
                (t_lo.y >> sh) & 0x03030303u,
                (t_hi.y >> sh) & 0x03030303u,
            };
            int c[4];
            mma_s8(c, a, bf[jj][0], bf[jj][1]);
            const uint2 pk = xf[b][t];
            const float fx = 64.0f * __half2float(__ushort_as_half((uint16_t) (pk.x & 0xffffu)));
            const float fy = 64.0f * __half2float(__ushort_as_half((uint16_t) (pk.y & 0xffffu)));
            const float fz = -1.5f * fx * (float) (int16_t) (pk.x >> 16);
            const float fw = -1.5f * fy * (float) (int16_t) (pk.y >> 16);
            const float sw0 = __half2float(sc_s[g][b]);
            const float sw1 = __half2float(sc_s[g + 8][b]);
            acc[0] += sw0 * fmaf(fx, (float) c[0], fz);
            acc[1] += sw0 * fmaf(fy, (float) c[1], fw);
            acc[2] += sw1 * fmaf(fx, (float) c[2], fz);
            acc[3] += sw1 * fmaf(fy, (float) c[3], fw);
        }
        red[warp][g][2 * t] = acc[0];
        red[warp][g][2 * t + 1] = acc[1];
        red[warp][g + 8][2 * t] = acc[2];
        red[warp][g + 8][2 * t + 1] = acc[3];
        __syncthreads();
        const int row = tile * 16 + orow;
        if (ocol < NC && row < n_out) {
            float v = red[0][orow][ocol];
#pragma unroll
            for (int ww = 1; ww < WARPS; ++ww) v += red[ww][orow][ocol];
            y[(size_t) ocol * n_out + row] = v;
            vmax = fmaxf(vmax, v);
        }
        __syncthreads();
        cur = nxt;
        if (++sub == chunk) {
            emit_tc_max<NC>(vmax, bad, lane, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_tc_max<NC>(vmax, bad, lane, ocol, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < NC; c += WARPS) vscore_finish_col(vs, c, lane, bad[c] != 0, kTop2Delta);
    if (tid == 0) vs->done_score = 0u;
}

// Flush one disjoint chunk of tiles' column maxima across all 8-column slabs into the histogram and reset vmax_s.
__device__ __forceinline__ void emit_tc_wide_max(float (&vmax_s)[kMaxCols][16], const int* bad, int nslabs, int ncols,
                                                 int lane, int orow, int ocol, VScratch* vs) {
    for (int sl = 0; sl < nslabs; ++sl) {
        const int col = sl * 8 + ocol;
        float vm = (ocol < 8 && col < ncols) ? vmax_s[col][orow] : __int_as_float(0xff800000);
#pragma unroll
        for (int o = 8; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        if ((lane & 15) == 0 && ocol < 8 && col < ncols && !bad[col] && vcert_is_finite(vm)) {
            const float mc = fminf(fmaxf(vm, -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(mc * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[col][bin], 1u);
        }
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
}

// Stage 1 (9..64 columns): reads each 16-row tile of in-place `scales` + `top` ONCE into shared memory and sweeps
// 8-column slabs over L2-resident `x_q8_1` via INT8 tensor cores (`mma.sync.aligned.m16n8k32`), using the exact same
// grid, tile assignment, MMA order, warp reduction, and histogram chunks as `q80p_tc_screen_kernel` so every column
// is bitwise width-invariant across 1..64.
template <int NB>
__global__ void __launch_bounds__(kTcThreads<NB>)
q80p_tc_screen_wide_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* __restrict__ y, int n_out,
                           int ncols, VScratch* __restrict__ vs, const int* col_from) {
    constexpr int WARPS = kTcWarps<NB>;
    constexpr int BPW = kTcBpw<NB>;
    constexpr int THREADS = kTcThreads<NB>;
    extern __shared__ __align__(16) uint2 xf_dyn[];   // [nslabs][NB][4]: packed {half dd, int16 sum(q)} per col pair
    __shared__ uint2 top_s[16][kTopStride<NB>];
    __shared__ half sc_s[16][kScStride<NB>];
    __shared__ float red[WARPS][16][9];
    __shared__ float vmax_s[kMaxCols][16];
    __shared__ int bad[kMaxCols];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int sh = 2 * t;
    const int n_tiles = (n_out + 15) / 16;
    int tile = blockIdx.x;
    Top2TileBuf<NB> cur;
    if (tile < n_tiles) tile_load<NB>(w, tile, n_out, tid, cur);   // constant weights via __ldcs before wait
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= ncols) return;
    const int nslabs = (ncols + 7) >> 3;
    const int orow = tid & 15, ocol = tid >> 4;
    if (tid < ncols) bad[tid] = 0;
    __syncthreads();
    for (int sl = 0; sl < nslabs; ++sl) {
        for (int i = tid; i < NB * 8; i += THREADS) {
            const int b = i >> 3, lc = i & 7, col = sl * 8 + lc;
            uint32_t pk = 0u;
            if (col < ncols) {
                const Q81Block* blk = x + (size_t) col * NB + b;
                const int* q = reinterpret_cast<const int*>(blk->qs);
                int sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
                const half dh = __low2half(blk->ds);
                pk = pack_xmeta(dh, sum);
                if ((__half_as_ushort(dh) & 0x7c00u) == 0x7c00u) bad[col] = 1;
            }
            reinterpret_cast<uint32_t*>(&xf_dyn[((size_t) sl * NB + b) * 4 + (lc >> 1)])[lc & 1] = pk;
        }
        const int col = sl * 8 + ocol;
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
    __syncthreads();
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    for (; tile < n_tiles; tile += gridDim.x) {
        tile_store<NB>(cur, tid, top_s, sc_s);
        __syncthreads();
        const int nt = tile + gridDim.x;
        Top2TileBuf<NB> nxt;
        if (nt < n_tiles) tile_load<NB>(w, nt, n_out, tid, nxt);
        const int row = tile * 16 + orow;
        for (int sl = 0; sl < nslabs; ++sl) {
            const int c0 = sl * 8;
            const int col_g = c0 + g;
            const bool valid_g = col_g < ncols;
            const Q81Block* xg = valid_g ? (x + (size_t) col_g * NB + warp * BPW) : nullptr;
            const uint2* xf_sl = xf_dyn + ((size_t) sl * NB + warp * BPW) * 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int jj = 0; jj < BPW; ++jj) {
                const int b = warp * BPW + jj;
                const uint2 t_lo = top_s[g][b];
                const uint2 t_hi = top_s[g + 8][b];
                const uint32_t a[4] = {
                    (t_lo.x >> sh) & 0x03030303u,
                    (t_hi.x >> sh) & 0x03030303u,
                    (t_lo.y >> sh) & 0x03030303u,
                    (t_hi.y >> sh) & 0x03030303u,
                };
                uint32_t b0 = 0u, b1 = 0u;
                if (valid_g) {
                    const int* q = reinterpret_cast<const int*>(xg[jj].qs);
                    b0 = (uint32_t) __ldg(q + t);
                    b1 = (uint32_t) __ldg(q + 4 + t);
                }
                int c[4];
                mma_s8(c, a, b0, b1);
                const uint2 pk = xf_sl[jj * 4 + t];
                const float fx = 64.0f * __half2float(__ushort_as_half((uint16_t) (pk.x & 0xffffu)));
                const float fy = 64.0f * __half2float(__ushort_as_half((uint16_t) (pk.y & 0xffffu)));
                const float fz = -1.5f * fx * (float) (int16_t) (pk.x >> 16);
                const float fw = -1.5f * fy * (float) (int16_t) (pk.y >> 16);
                const float sw0 = __half2float(sc_s[g][b]);
                const float sw1 = __half2float(sc_s[g + 8][b]);
                acc[0] += sw0 * fmaf(fx, (float) c[0], fz);
                acc[1] += sw0 * fmaf(fy, (float) c[1], fw);
                acc[2] += sw1 * fmaf(fx, (float) c[2], fz);
                acc[3] += sw1 * fmaf(fy, (float) c[3], fw);
            }
            red[warp][g][2 * t] = acc[0];
            red[warp][g][2 * t + 1] = acc[1];
            red[warp][g + 8][2 * t] = acc[2];
            red[warp][g + 8][2 * t + 1] = acc[3];
            __syncthreads();
            if (ocol < 8 && c0 + ocol < ncols && row < n_out) {
                float v = red[0][orow][ocol];
#pragma unroll
                for (int ww = 1; ww < WARPS; ++ww) v += red[ww][orow][ocol];
                y[(size_t) (c0 + ocol) * n_out + row] = v;
                vmax_s[c0 + ocol][orow] = fmaxf(vmax_s[c0 + ocol][orow], v);
            }
            __syncthreads();
        }
        cur = nxt;
        if (++sub == chunk) {
            emit_tc_wide_max(vmax_s, bad, nslabs, ncols, lane, orow, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_tc_wide_max(vmax_s, bad, nslabs, ncols, lane, orow, ocol, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < ncols; c += WARPS) vscore_finish_col(vs, c, lane, bad[c] != 0, kTop2Delta);
    if (tid == 0) vs->done_score = 0u;
}

template <int NB>
constexpr size_t tc_wide_smem(int ncols) {
    return (size_t) ((ncols + 7) / 8) * (size_t) NB * 4 * sizeof(uint2);
}
static_assert(tc_wide_smem<160>(kMaxCols) + sizeof(uint2) * 16 * kTopStride<160> + sizeof(half) * 16 * kScStride<160> +
                  sizeof(float) * (kTcWarps<160> * 16 * 9 + kMaxCols * 16) + sizeof(int) * kMaxCols + 64u <=
                  99u * 1024u,
              "max wide tc screen total smem must fit within the 99 KiB opt-in limit");

// One bit-planed Q8_0 row's exact logit by one warp, bitwise identical to `q80p::row_dot` and `q80p_mmvq`.
template <int NB>
__device__ __forceinline__ float q80p_row_one(const uint8_t* __restrict__ row, const int2* __restrict__ xq,
                                              const float* __restrict__ xd, int lane) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < q80p::kBlk<NB>; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            const uint4 nib = __ldg(reinterpret_cast<const uint4*>(row + q80p::nib_at(NB)) + b);
            const uint2 tp = __ldg(reinterpret_cast<const uint2*>(row + q80p::top_at(NB)) + b);
            const uint2 lw = __ldg(reinterpret_cast<const uint2*>(row + q80p::low_at(NB)) + b);
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(row + q80p::kScales) + b));
            const uint32_t n4[4] = {nib.x, nib.y, nib.z, nib.w};
            const uint32_t t2[2] = {tp.x, tp.y};
            const uint32_t l2[2] = {lw.x, lw.y};
            int sumi = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                int v0, v1;
                q80p::codes(n4[p], t2[p >> 1], l2[p >> 1], p, v0, v1);
                const int2 e = xq[b * 4 + p];
                sumi = DP4A(v0, e.x, sumi);
                sumi = DP4A(v1, e.y, sumi);
            }
            const float dd = __fmul_rn(dw, xd[b]);
            acc = i == 0 ? __fmul_rn(dd, __int2float_rn(sumi)) : __fmaf_rn(dd, __int2float_rn(sumi), acc);
        }
    }
    return q80p::chain_warp_sum(acc);
}

// Stage 2: scans `y` in slabs of up to 8 columns, accumulates per-column `VheadColCert` over pruned and rescored rows,
// rescores every row `!(y < thr[col])` bitwise identically to `q80p_mmvq`, and optionally exports compact
// `(row, exact_logit)` pairs into `VheadCandOut`.
template <int NB>
__global__ void __launch_bounds__(VRESCORE, 1)
q80p_cert_rescore_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                         int n_out, int ncols, VScratch* __restrict__ vs, const int* __restrict__ col_from,
                         int32_t* __restrict__ cand_ids, float* __restrict__ cand_logits,
                         uint32_t* __restrict__ cand_count, int cand_cap) {
    constexpr size_t RB = q80p::row_bytes(NB);
    const int slab_max = ncols < 8 ? ncols : 8;
    extern __shared__ __align__(16) int2 xq[];   // [slab_max][NB * 4] int2 qs, then [slab_max][NB] float d, then list
    float* xd = reinterpret_cast<float*>(xq + (size_t) slab_max * NB * 4);
    uint32_t* list = reinterpret_cast<uint32_t*>(xd + (size_t) slab_max * NB);
    __shared__ float thr[8];
    __shared__ VrescoreSlabCert sc_cert;
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    const int n4 = n_out / 4;
    constexpr int step = VRESCORE;
    for (int c0 = (cf / 8) * 8; c0 < ncols; c0 += 8) {
        const int sc = min(8, ncols - c0);
        const int sc_from = max(0, cf - c0);
        for (int i = tid; i < sc * NB * 4; i += blockDim.x) {
            const int blk_local = i >> 2, pos = i & 3;
            const Q81Block* blk = x + (size_t) c0 * NB + blk_local;
            const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * pos;
            xq[i] = make_int2(__ldg(q8), __ldg(q8 + 1));
            if (pos == 0) {
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
                xd[blk_local] = __low2float(*reinterpret_cast<const half2*>(&dsb));
            }
        }
        if (tid < sc) thr[tid] = __ldcg(&vs->thr[c0 + tid]);
        vrescore_cert_init(sc_cert, vs, c0, sc, tid);
        if (tid == 0) count = 0u;
        __syncthreads();
        const int total = sc * n4;
        for (int i0 = sc_from * n4 + blockIdx.x * step; i0 < total; i0 += gridDim.x * step) {
            const int i = i0 + tid;
            unsigned m = 0u;
            int col = 0, r4 = 0;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < total) {
                col = i / n4;
                r4 = i - col * n4;
                v = __ldcg(reinterpret_cast<const float4*>(y + (size_t) (c0 + col) * n_out) + r4);
                const float th = thr[col];
                m = (!(v.x < th) ? 1u : 0u) | (!(v.y < th) ? 2u : 0u) | (!(v.z < th) ? 4u : 0u) |
                    (!(v.w < th) ? 8u : 0u);
            }
            vrescore_cert_pruned_step(sc_cert, col, i < total, v, m, lane);
            const int cnt = __popc(m);
            int pre = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, pre, o);
                if (lane >= o) pre += u;
            }
            const int wtot = __shfl_sync(0xffffffffu, pre, 31);
            bool full = false;
            if (wtot > 0) {
                unsigned base = 0;
                if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
                base = __shfl_sync(0xffffffffu, base, 31);
                full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
                base += (unsigned) (pre - cnt);
                for (int b = 0; b < 4; ++b)
                    if (m & (1u << b)) list[base++] = ((uint32_t) col << 18) | (uint32_t) (4 * r4 + b);
            }
            if (__syncthreads_or(full) || i0 + gridDim.x * step >= total) {
                const unsigned n = count;
                for (unsigned c = (unsigned) warp; c < n; c += VRESCORE / 32) {
                    const uint32_t e = list[c];
                    const int row = (int) (e & 0x3ffffu), cc = (int) (e >> 18);
                    const float ve = q80p_row_one<NB>(w + (size_t) row * RB, xq + (size_t) cc * NB * 4,
                                                      xd + (size_t) cc * NB, lane);
                    if (lane == 0) {
                        const int col_idx = c0 + cc;
                        float* dst = y + (size_t) col_idx * n_out + row;
                        const float v_ap = *dst;
                        *dst = ve;
                        vrescore_cert_rescored_one(sc_cert, cc, v_ap, ve);
                        if (cand_ids != nullptr) {
                            const uint32_t pos = atomicAdd(&cand_count[col_idx], 1u);
                            if (pos < (uint32_t) cand_cap) {
                                cand_ids[(size_t) col_idx * cand_cap + pos] = row;
                                cand_logits[(size_t) col_idx * cand_cap + pos] = ve;
                            }
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) count = 0u;
                __syncthreads();
            }
        }
        __syncthreads();
        vrescore_cert_flush(sc_cert, vs, c0, sc, sc_from, tid);
        __syncthreads();
    }
}

template <int NB>
constexpr size_t q80p_rescore_smem(int ncols) {
    return (size_t) ncols * (size_t) NB * (4 * sizeof(int2) + sizeof(float)) + VLIST * sizeof(uint32_t);
}
static_assert(q80p_rescore_smem<160>(8) + sizeof(VrescoreSlabCert) + 64u <= 99u * 1024u,
              "max q80p cert rescore total smem must fit within the 99 KiB opt-in limit");

template <int NB>
void q80p_cert_prepare_impl(int& screen_grid, int& n_sms) {
    static int grids[64][2] = {};
    static std::atomic<bool> ready[64];
    const int dev = cur_device("q80p_vhead_cert");
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            int sms = 0, per_sm = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            const cudaError_t we = cudaFuncSetAttribute(q80p_tc_screen_wide_kernel<NB>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) tc_wide_smem<NB>(kMaxCols));
            if (we != cudaSuccess) {
                basalt::log::error("basalt", "q80p_vhead_cert: wide screen shared-memory opt-in failed: %s",
                                   cudaGetErrorString(we));
                std::abort();
            }
            if (cudaFuncSetAttribute(q80p_tc_screen_wide_kernel<NB>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                (void) cudaGetLastError();
            if constexpr (q80p_rescore_smem<NB>(8) > 48u * 1024u) {
                const cudaError_t ae = cudaFuncSetAttribute(
                    q80p_cert_rescore_kernel<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int) q80p_rescore_smem<NB>(8));
                if (ae != cudaSuccess) {
                    basalt::log::error("basalt", "q80p_vhead_cert: rescore shared-memory opt-in failed: %s",
                                       cudaGetErrorString(ae));
                    std::abort();
                }
            }
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q80p_tc_screen_kernel<NB, 8>, kTcThreads<NB>, 0);
            if (sms <= 0) sms = 1;
            if (per_sm <= 0) per_sm = 1;
            grids[dev][0] = sms * per_sm;
            grids[dev][1] = sms;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    screen_grid = grids[dev][0];
    n_sms = grids[dev][1];
}

template <int NB, int NC>
void launch_screen_narrow(const void* w, const void* x, float* y, int n_out, unsigned grid, VScratch* vs,
                          const int* col_from, cudaStream_t s) {
    launch_pdl(q80p_tc_screen_kernel<NB, NC>, dim3(grid), dim3(kTcThreads<NB>), 0, s, (const uint8_t*) w,
               (const Q81Block*) x, y, n_out, vs, col_from);
}

template <int NB>
void q80p_cert_dispatch(const void* weights, const void* x_q8_1, float* y, int n_out, int ncols, VScratch* vs,
                        const int* col_from, const VheadCandOut* cands, cudaStream_t s) {
    int screen_max = 0, n_sms = 0;
    q80p_cert_prepare_impl<NB>(screen_max, n_sms);
    const int n_tiles = std::max(1, (n_out + 15) / 16);
    const unsigned sgrid = (unsigned) std::min(screen_max, n_tiles);
    const bool emit_cands =
        cands != nullptr && cands->cap > 0 && cands->ids != nullptr && cands->logits != nullptr && cands->count != nullptr;
    if (emit_cands) cudaMemsetAsync(cands->count, 0, (size_t) ncols * sizeof(uint32_t), s);
    switch (ncols) {
        case 1: launch_screen_narrow<NB, 1>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        case 2: launch_screen_narrow<NB, 2>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        case 3: launch_screen_narrow<NB, 3>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        case 4: launch_screen_narrow<NB, 4>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        case 5: launch_screen_narrow<NB, 5>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        case 6: launch_screen_narrow<NB, 6>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        case 7: launch_screen_narrow<NB, 7>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        case 8: launch_screen_narrow<NB, 8>(weights, x_q8_1, y, n_out, sgrid, vs, col_from, s); break;
        default:
            launch_pdl(q80p_tc_screen_wide_kernel<NB>, dim3(sgrid), dim3(kTcThreads<NB>), tc_wide_smem<NB>(ncols), s,
                       (const uint8_t*) weights, (const Q81Block*) x_q8_1, y, n_out, ncols, vs, col_from);
            break;
    }
    const int slab_max = ncols < 8 ? ncols : 8;
    launch_pdl(q80p_cert_rescore_kernel<NB>, dim3((unsigned) n_sms), dim3(VRESCORE), q80p_rescore_smem<NB>(slab_max), s,
               (const uint8_t*) weights, (const Q81Block*) x_q8_1, y, n_out, ncols, vs, col_from,
               emit_cands ? cands->ids : nullptr, emit_cands ? cands->logits : nullptr,
               emit_cands ? cands->count : nullptr, emit_cands ? cands->cap : 0);
}

}  // namespace

size_t q80p_vhead_cert_scratch_bytes() { return sizeof(VScratch); }

bool q80p_vhead_cert_supported(int n_in, int n_out, int ncols) {
    const int nb = n_in / 32;
    return n_in > 0 && (n_in % 32) == 0 && (nb == 64 || nb == 80 || nb == 160) && n_out > 0 && (n_out % 4) == 0 &&
           n_out <= (1 << 18) && ncols >= 1 && ncols <= kQ80pVheadMaxCols;
}

void q80p_vhead_cert_prepare(int n_in) {
    const int nb = n_in / 32;
    int sgrid = 0, n_sms = 0;
    if (nb == 64) q80p_cert_prepare_impl<64>(sgrid, n_sms);
    else if (nb == 80) q80p_cert_prepare_impl<80>(sgrid, n_sms);
    else if (nb == 160) q80p_cert_prepare_impl<160>(sgrid, n_sms);
}

void q80p_vhead_cert(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* scratch,
                     void* stream, const int* col_from, const VheadCandOut* cands) {
    if (!q80p_vhead_cert_supported(n_in, n_out, ncols) || !weights || !x_q8_1 || !y || !scratch) {
        basalt::log::error("basalt", "q80p_vhead_cert: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out,
                           ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    const int nb = n_in / 32;
    if (nb == 64) q80p_cert_dispatch<64>(weights, x_q8_1, y, n_out, ncols, vs, col_from, cands, s);
    else if (nb == 80) q80p_cert_dispatch<80>(weights, x_q8_1, y, n_out, ncols, vs, col_from, cands, s);
    else q80p_cert_dispatch<160>(weights, x_q8_1, y, n_out, ncols, vs, col_from, cands, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q80p_vhead_cert: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

const VheadColCert* q80p_vhead_certs(const void* scratch) {
    return scratch != nullptr ? static_cast<const VScratch*>(scratch)->cert : nullptr;
}

}  // namespace basalt::kernels
