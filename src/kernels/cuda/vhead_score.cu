// src/kernels/cuda/vhead_score.cu - shared 2-bit int8 tensor-core proxy scoring pass for q6k_vhead and q80_vhead.
//
// Built with --use_fast_math like native_mmvq.cu.
#include "vhead_score.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <atomic>
#include <cstdlib>

namespace basalt::kernels::vhead_detail {
namespace {

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// Flush one disjoint chunk of tiles' column maxima (16 lanes per column) into the histogram and reset vmax.
template <int NC>
__device__ __forceinline__ void emit_vscore_max(float& vmax, int lane, int ocol, VScratch* vs) {
#pragma unroll
    for (int o = 8; o; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
    if ((lane & 15) == 0 && ocol < NC && vmax > __int_as_float(0xff800000)) {
        const int bin = min(VHIST - 1, max(0, (int) floorf(vmax * VBIN) + VHIST / 2));
        atomicAdd(&vs->hist[ocol][bin], 1u);
    }
    vmax = __int_as_float(0xff800000);
}

// Approximate logits of every row into y, persistent blocks of WARPS warps (4 for BPR=10, 8 for BPR=20);
// warp w holds groups 20w..20w+19 of every tile (its column fragments stay in registers) and the block adds the
// partial sums in warp order. Each block flushes disjoint tile-group maxima into the histogram so even GPUs with
// fewer than VKEEP active blocks collect >> VKEEP maxima.
template <int BPR, int NC>
__global__ void __launch_bounds__(v_warps(BPR) * WARP) vhead_score_kernel(const uint4* __restrict__ wq,
                                                                          const uint4* __restrict__ sc,
                                                                          const Q81Block* __restrict__ x,
                                                                          float* __restrict__ y, int n_out,
                                                                          VScratch* __restrict__ vs,
                                                                          const int* __restrict__ col_from) {
    constexpr int XBLK = v_xblk(BPR);
    constexpr int VQ = v_quads(BPR);
    constexpr int WARPS = v_warps(BPR);
    constexpr int THREADS = WARPS * WARP;
    static_assert(WARPS * 5 == VQ && WARPS >= 4, "five quads per warp, at least 128 threads for 8 output columns");
    __shared__ float4 xf[XBLK][4];   // per group and column pair: the two scales, then -1.5 x scale x sum of q
    __shared__ float red[WARPS][16][9];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[5], cs[5];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {   // constant data: read before the wait
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * 5 + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * 5 + j) * 8 + g);
        }
    }
    pdl_wait();
    // no column's pick is used: every block leaves at once (no histogram entry, so the scratch stays clear)
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    for (int i = tid; i < XBLK * 8; i += THREADS) {
        const int grp = i >> 3, col = i & 7;
        float dd = 0.0f, xs = 0.0f;
        if (col < NC) {
            const Q81Block* b = x + (size_t) col * XBLK + grp;
            const int* q = reinterpret_cast<const int*>(b->qs);
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
            dd = __low2float(b->ds);
            xs = -1.5f * dd * (float) sum;
        }
        float* f = reinterpret_cast<float*>(&xf[grp][col >> 1]);
        f[col & 1] = dd;
        f[2 + (col & 1)] = xs;
    }
    uint32_t bf[20][2];
#pragma unroll
    for (int j = 0; j < 20; ++j) {
        const int grp = warp * 20 + j;
        if (g < NC) {
            const int* q = reinterpret_cast<const int*>(x[(size_t) g * XBLK + grp].qs);
            bf[j][0] = (uint32_t) __ldg(q + t);
            bf[j][1] = (uint32_t) __ldg(q + 4 + t);
        } else {
            bf[j][0] = bf[j][1] = 0u;
        }
    }
    __syncthreads();
    const int orow = tid & 15, ocol = tid >> 4;
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    float vmax = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        uint4 nw[5], ns[5];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * 5 + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * 5 + j) * 8 + g);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u, (ww[k] >> 4) & 0x03030303u,
                                       (ww[k] >> 6) & 0x03030303u};
                int c[4];
                mma_s8(c, a, bf[jj][0], bf[jj][1]);
                const float4 f = xf[warp * 20 + jj][t];
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                acc[0] += s2.x * fmaf(f.x, (float) c[0], f.z);
                acc[1] += s2.x * fmaf(f.y, (float) c[1], f.w);
                acc[2] += s2.y * fmaf(f.x, (float) c[2], f.z);
                acc[3] += s2.y * fmaf(f.y, (float) c[3], f.w);
            }
        }
        red[warp][g][2 * t] = acc[0];
        red[warp][g][2 * t + 1] = acc[1];
        red[warp][g + 8][2 * t] = acc[2];
        red[warp][g + 8][2 * t + 1] = acc[3];
        __syncthreads();
        if (ocol < NC) {
            float v = red[0][orow][ocol];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) v += red[w][orow][ocol];
            y[(size_t) ocol * n_out + (size_t) tile * 16 + orow] = v;
            vmax = fmaxf(vmax, v);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 5; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        if (++sub == chunk) {
            emit_vscore_max<NC>(vmax, lane, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_max<NC>(vmax, lane, ocol, vs);
    // the last block: each column's threshold, the lower edge of the bin holding the 64th largest chunk maximum
    // (so at or below the 64th largest logit) less VDELTA; then the histogram is cleared
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < NC; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than VKEEP maxima, or the lowest bin: every row
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

// Flush one disjoint chunk of tiles' column maxima across all 8-column slabs into the histogram and reset vmax_s.
__device__ __forceinline__ void emit_vscore_wide_max(float (&vmax_s)[kMaxCols][16], int nslabs, int ncols,
                                                     int lane, int orow, int ocol, VScratch* vs) {
    for (int sl = 0; sl < nslabs; ++sl) {
        const int col = sl * 8 + ocol;
        float vm = (ocol < 8 && col < ncols) ? vmax_s[col][orow] : __int_as_float(0xff800000);
#pragma unroll
        for (int o = 8; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        if ((lane & 15) == 0 && ocol < 8 && col < ncols && vm > __int_as_float(0xff800000)) {
            const int bin = min(VHIST - 1, max(0, (int) floorf(vm * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[col][bin], 1u);
        }
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
}

// Approximate logits for 9..kMaxCols columns: reads the 2-bit proxy tiles once per block (keeping cw[5]/cs[5] in
// registers) and sweeps 8-column slabs over L2-resident x_q8_1, using the exact same grid, tile assignment, MMA
// summation order and disjoint-chunk histogram bins as vhead_score_kernel<BPR, 1> so every column is width-invariant.
template <int BPR>
__global__ void __launch_bounds__(v_warps(BPR) * WARP) vhead_score_wide_kernel(const uint4* __restrict__ wq,
                                                                               const uint4* __restrict__ sc,
                                                                               const Q81Block* __restrict__ x,
                                                                               float* __restrict__ y, int n_out,
                                                                               int ncols, VScratch* __restrict__ vs,
                                                                               const int* __restrict__ col_from) {
    constexpr int XBLK = v_xblk(BPR);
    constexpr int VQ = v_quads(BPR);
    constexpr int WARPS = v_warps(BPR);
    constexpr int THREADS = WARPS * WARP;
    static_assert(WARPS * 5 == VQ && WARPS >= 4, "five quads per warp, at least 128 threads for 8 output columns");
    extern __shared__ __align__(16) uint2 xf_dyn[];   // [nslabs][XBLK][4]: packed {half dd, int16 sum(q)} per col pair
    __shared__ float red[WARPS][16][9];
    __shared__ float vmax_s[kMaxCols][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[5], cs[5];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {   // constant data: read before the wait
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * 5 + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * 5 + j) * 8 + g);
        }
    }
    pdl_wait();
    // no column's pick is used: every block leaves at once (no histogram entry, so the scratch stays clear)
    if (col_from != nullptr && *(volatile const int*) col_from >= ncols) return;
    const int nslabs = (ncols + 7) >> 3;
    const int orow = tid & 15, ocol = tid >> 4;
    for (int sl = 0; sl < nslabs; ++sl) {
        for (int i = tid; i < XBLK * 8; i += THREADS) {
            const int grp = i >> 3, lc = i & 7, col = sl * 8 + lc;
            uint32_t pk = 0u;
            if (col < ncols) {
                const Q81Block* b = x + (size_t) col * XBLK + grp;
                const int* q = reinterpret_cast<const int*>(b->qs);
                int sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
                const uint16_t dd_bits = __half_as_ushort(__low2half(b->ds));
                const uint16_t sum_bits = (uint16_t) (int16_t) sum;
                pk = (uint32_t) dd_bits | ((uint32_t) sum_bits << 16);
            }
            reinterpret_cast<uint32_t*>(&xf_dyn[((size_t) sl * XBLK + grp) * 4 + (lc >> 1)])[lc & 1] = pk;
        }
        const int col = sl * 8 + ocol;
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
    __syncthreads();
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        uint4 nw[5], ns[5];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * 5 + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * 5 + j) * 8 + g);
            }
        }
        for (int sl = 0; sl < nslabs; ++sl) {
            const int c0 = sl * 8;
            const int col_g = c0 + g;
            const bool valid_g = col_g < ncols;
            const Q81Block* xg = valid_g ? (x + (size_t) col_g * XBLK + warp * 20) : nullptr;
            const uint2* xf_sl = xf_dyn + ((size_t) sl * XBLK + warp * 20) * 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
                const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int jj = j * 4 + k;
                    const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u,
                                           (ww[k] >> 4) & 0x03030303u, (ww[k] >> 6) & 0x03030303u};
                    uint32_t b0 = 0u, b1 = 0u;
                    if (valid_g) {
                        const int* q = reinterpret_cast<const int*>(xg[jj].qs);
                        b0 = (uint32_t) __ldg(q + t);
                        b1 = (uint32_t) __ldg(q + 4 + t);
                    }
                    int c[4];
                    mma_s8(c, a, b0, b1);
                    const uint2 pk = xf_sl[jj * 4 + t];
                    const float fx = __half2float(__ushort_as_half((uint16_t) (pk.x & 0xffffu)));
                    const float fy = __half2float(__ushort_as_half((uint16_t) (pk.y & 0xffffu)));
                    const float fz = -1.5f * fx * (float) (int16_t) (pk.x >> 16);
                    const float fw = -1.5f * fy * (float) (int16_t) (pk.y >> 16);
                    const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                    acc[0] += s2.x * fmaf(fx, (float) c[0], fz);
                    acc[1] += s2.x * fmaf(fy, (float) c[1], fw);
                    acc[2] += s2.y * fmaf(fx, (float) c[2], fz);
                    acc[3] += s2.y * fmaf(fy, (float) c[3], fw);
                }
            }
            red[warp][g][2 * t] = acc[0];
            red[warp][g][2 * t + 1] = acc[1];
            red[warp][g + 8][2 * t] = acc[2];
            red[warp][g + 8][2 * t + 1] = acc[3];
            __syncthreads();
            if (ocol < 8 && c0 + ocol < ncols) {
                float v = red[0][orow][ocol];
#pragma unroll
                for (int w = 1; w < WARPS; ++w) v += red[w][orow][ocol];
                y[(size_t) (c0 + ocol) * n_out + (size_t) tile * 16 + orow] = v;
                vmax_s[c0 + ocol][orow] = fmaxf(vmax_s[c0 + ocol][orow], v);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 5; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        if (++sub == chunk) {
            emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, vs);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < ncols; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

template <int BPR>
constexpr size_t vscore_wide_smem(int ncols) {
    return (size_t) ((ncols + 7) / 8) * (size_t) v_xblk(BPR) * 4 * sizeof(uint2);
}
static_assert(vscore_wide_smem<20>(kMaxCols) + sizeof(float) * (v_warps(20) * 16 * 9 + kMaxCols * 16) + 64 <=
                  99u * 1024u,
              "max wide-score total smem must fit within the 99 KiB opt-in limit");

template <int BPR>
int vscore_prepare_and_grid() {
    static std::atomic<int> grid_max[64];
    const int dev = cur_device("vhead_score");
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        gm = grid_max[dev].load(std::memory_order_relaxed);
        if (gm == 0) {
            const cudaError_t we = cudaFuncSetAttribute(
                vhead_score_wide_kernel<BPR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int) vscore_wide_smem<BPR>(kMaxCols));
            if (we != cudaSuccess) {
                basalt::log::error("basalt", "vhead_score: shared-memory opt-in failed: %s", cudaGetErrorString(we));
                std::abort();
            }
            if constexpr (v_warps(BPR) < 8) {
                // Multi-block-per-SM shapes (BPR=10) need >64 KiB shared memory at wide ncols.
                if (cudaFuncSetAttribute(vhead_score_wide_kernel<BPR>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                    (void) cudaGetLastError();
            }
            int sms = 0, per_sm = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, vhead_score_kernel<BPR, 8>, v_warps(BPR) * WARP, 0);
            gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
            grid_max[dev].store(gm, std::memory_order_release);
        }
    }
    return gm;
}

template <int BPR>
int vscore_grid(int n_out) {
    const int gm = vscore_prepare_and_grid<BPR>();
    const int tiles = n_out / 16;
    return tiles < gm ? tiles : gm;
}

template <int BPR, int NC>
void vscore_launch(const void* proxy, const void* x, float* y, int n_out, VScratch* vs, const int* col_from,
                   cudaStream_t s) {
    const unsigned grid = (unsigned) vscore_grid<BPR>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(BPR, n_out));
    launch_pdl(vhead_score_kernel<BPR, NC>, dim3(grid), dim3(v_warps(BPR) * WARP), 0, s, wq, sc, (const Q81Block*) x, y,
               n_out, vs, col_from);
}

template <int BPR>
void vscore_wide_launch(const void* proxy, const void* x, float* y, int n_out, int ncols, VScratch* vs,
                        const int* col_from, cudaStream_t s) {
    const unsigned grid = (unsigned) vscore_grid<BPR>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(BPR, n_out));
    launch_pdl(vhead_score_wide_kernel<BPR>, dim3(grid), dim3(v_warps(BPR) * WARP), vscore_wide_smem<BPR>(ncols), s, wq,
               sc, (const Q81Block*) x, y, n_out, ncols, vs, col_from);
}

template <int BPR>
void vscore_dispatch(const void* proxy, const void* x_q8_1, float* y, int n_out, int ncols, VScratch* vs,
                     const int* col_from, cudaStream_t s) {
    switch (ncols) {
        case 1: vscore_launch<BPR, 1>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 2: vscore_launch<BPR, 2>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 3: vscore_launch<BPR, 3>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 4: vscore_launch<BPR, 4>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 5: vscore_launch<BPR, 5>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 6: vscore_launch<BPR, 6>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 7: vscore_launch<BPR, 7>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 8: vscore_launch<BPR, 8>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        default: vscore_wide_launch<BPR>(proxy, x_q8_1, y, n_out, ncols, vs, col_from, s); break;
    }
}

}  // namespace

int cur_device(const char* who) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "%s: device %d out of range", who, dev);
        std::abort();
    }
    return dev;
}

std::mutex& vhead_mutex() {
    static std::mutex m;
    return m;
}

void vhead_score_prepare(int bpr) {
    if (bpr == 10) (void) vscore_prepare_and_grid<10>();
    else (void) vscore_prepare_and_grid<20>();
}

void vhead_score_run(int bpr, const void* proxy, const void* x_q8_1, float* y, int n_out, int ncols, VScratch* vs,
                     const int* col_from, cudaStream_t s) {
    if (bpr == 10) vscore_dispatch<10>(proxy, x_q8_1, y, n_out, ncols, vs, col_from, s);
    else vscore_dispatch<20>(proxy, x_q8_1, y, n_out, ncols, vs, col_from, s);
}

}  // namespace basalt::kernels::vhead_detail
