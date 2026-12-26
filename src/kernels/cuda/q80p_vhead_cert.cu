// src/kernels/cuda/q80p_vhead_cert.cu - in-place certified two-stage verify head over bit-planed Q8_0 weights
// (`q80p_pack`, 0 extra proxy VRAM), supporting 1..64 columns, `VheadColCert` (top-p / min-p certification),
// and `VheadCandOut` (compact exact candidate list export for DSpark Markov narrowing).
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

constexpr int kScreenWarps = 8;
constexpr int kScreenThreads = kScreenWarps * WARP;

// Lane L holds blocks L, L + 32, ... of a bit-planed Q8_0 row: only fp16 scales and the contiguous 2-bit `top` plane
// (10 bytes per 32-value block = 29.4% of the matrix, reading zero bytes of `nib` or `low`).
template <int NB>
struct Top2Row {
    static constexpr int N = q80p::kBlk<NB>;
    uint2 top[N];
    float d[N];
};

template <int NB>
__device__ __forceinline__ void top2_load(const uint8_t* __restrict__ row, int lane, Top2Row<NB>& r) {
#pragma unroll
    for (int i = 0; i < Top2Row<NB>::N; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            r.top[i] = __ldcs(reinterpret_cast<const uint2*>(row + q80p::top_at(NB)) + b);
            r.d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row + q80p::kScales) + b));
        }
    }
}

__device__ __forceinline__ int top2_dp4a_block(uint2 tp, int4 a, int4 e) {
    int u = 0;
    u = DP4A((int) (tp.x & 0x03030303u), a.x, u);
    u = DP4A((int) ((tp.x >> 2) & 0x03030303u), a.y, u);
    u = DP4A((int) ((tp.x >> 4) & 0x03030303u), a.z, u);
    u = DP4A((int) ((tp.x >> 6) & 0x03030303u), a.w, u);
    u = DP4A((int) (tp.y & 0x03030303u), e.x, u);
    u = DP4A((int) ((tp.y >> 2) & 0x03030303u), e.y, u);
    u = DP4A((int) ((tp.y >> 4) & 0x03030303u), e.z, u);
    u = DP4A((int) ((tp.y >> 6) & 0x03030303u), e.w, u);
    return u;
}

__device__ __forceinline__ uint32_t pack_xmeta(half ds_lo, int sum_q) {
    const uint16_t dd_bits = __half_as_ushort(ds_lo);
    const uint16_t sum_bits = (uint16_t) (int16_t) sum_q;
    return (uint32_t) dd_bits | ((uint32_t) sum_bits << 16);
}

__device__ __forceinline__ void unpack_xmeta(uint32_t pk, float& fx, float& fy) {
    const float d = __half2float(__ushort_as_half((uint16_t) (pk & 0xffffu)));
    const int sum_q = (int) (int16_t) (pk >> 16);
    fx = 64.0f * d;
    fy = -1.5f * (float) sum_q;
}

__device__ __forceinline__ void emit_hist_val(float m, int col, VScratch* vs) {
    if (vcert_is_finite(m)) {
        const float mc = fminf(fmaxf(m, -1000.0f), 1000.0f);
        const int bin = min(VHIST - 1, max(0, (int) floorf(mc * VBIN) + VHIST / 2));
        atomicAdd(&vs->hist[col][bin], 1u);
    }
}

template <int NB, int NC>
constexpr size_t kTop2NarrowSmem = (size_t) NC * (size_t) NB * (2 * sizeof(int4) + sizeof(uint32_t));
static_assert(kTop2NarrowSmem<160, 8> <= 46u * 1024u, "narrow top2 screen smem fits in 48 KiB default smem");

// Stage 1 (1..8 columns): reads only `scales` and `top` (bits 6..7) once per row, writes unbiased 2-bit approximate
// logits `64 * (top - 1.5)` into `y`, emits disjoint warp-chunk maxima into `vs->hist`, and sets `vs->thr` +
// `vs->cert` in the last arriving block. `x` has no __restrict__ so nvcc never hoists loads above `pdl_wait`.
template <int NB, int NC>
__global__ void __launch_bounds__(kScreenThreads)
q80p_top2_screen_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* __restrict__ y, int n_out,
                        VScratch* __restrict__ vs, const int* col_from) {
    extern __shared__ __align__(16) uint8_t smem[];
    int4* const sx = reinterpret_cast<int4*>(smem);                                // [NC][2][NB]
    uint32_t* const smeta = reinterpret_cast<uint32_t*>(sx + (size_t) NC * 2 * NB);  // [NC][NB]
    __shared__ float vmax_s[kScreenWarps][NC];
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * kScreenWarps + warp, stride = gridDim.x * kScreenWarps;
    constexpr size_t RB = q80p::row_bytes(NB);
    Top2Row<NB> cur;
    if (row0 < n_out) top2_load<NB>(w + (size_t) row0 * RB, lane, cur);   // constant weights via __ldcs before wait
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    if (tid < NC) bad[tid] = 0;
    if (lane < NC) vmax_s[warp][lane] = __int_as_float(0xff800000);
    __syncthreads();
    for (int i = tid; i < NC * NB; i += kScreenThreads) {
        const int j = i / NB, b = i % NB;
        const Q81Block* blk = x + (size_t) j * NB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8], sum = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = q[t];
            sum = DP4A(v[t], 0x01010101, sum);
        }
        const half dh = __low2half(blk->ds);
        sx[(size_t) (j * 2 + 0) * NB + b] = make_int4(v[0], v[1], v[2], v[3]);
        sx[(size_t) (j * 2 + 1) * NB + b] = make_int4(v[4], v[5], v[6], v[7]);
        smeta[(size_t) j * NB + b] = pack_xmeta(dh, sum);
        if ((__half_as_ushort(dh) & 0x7c00u) == 0x7c00u) bad[j] = 1;
    }
    __syncthreads();
    const int chunk = max(1, n_out / VTARGET);
    int sub = 0;
    for (int row = row0; row < n_out; row += stride) {
        const int nrow = row + stride;
        Top2Row<NB> nxt;
        if (nrow < n_out) top2_load<NB>(w + (size_t) nrow * RB, lane, nxt);
        float acc[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < Top2Row<NB>::N; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a = sx[(size_t) (j * 2 + 0) * NB + b];
                    const int4 e = sx[(size_t) (j * 2 + 1) * NB + b];
                    const int u = top2_dp4a_block(cur.top[i], a, e);
                    float fx, fy;
                    unpack_xmeta(smeta[(size_t) j * NB + b], fx, fy);
                    acc[j] = fmaf(cur.d[i] * fx, (float) u + fy, acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = q80p::chain_warp_sum(acc[j]);
            if (lane == 0) {
                y[(size_t) j * n_out + row] = v;
                vmax_s[warp][j] = fmaxf(vmax_s[warp][j], v);
            }
        }
        cur = nxt;
        if (++sub == chunk) {
            __syncwarp();
            if (lane < NC) {
                if (!bad[lane]) emit_hist_val(vmax_s[warp][lane], lane, vs);
                vmax_s[warp][lane] = __int_as_float(0xff800000);
            }
            __syncwarp();
            sub = 0;
        }
    }
    if (sub > 0) {
        __syncwarp();
        if (lane < NC && !bad[lane]) emit_hist_val(vmax_s[warp][lane], lane, vs);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < NC; c += kScreenWarps) vscore_finish_col(vs, c, lane, bad[c] != 0);
    if (tid == 0) vs->done_score = 0u;
}

template <int NB>
constexpr size_t top2_wide_smem(int ncols) {
    return (size_t) ncols * (size_t) NB * sizeof(uint32_t);
}
static_assert(top2_wide_smem<160>(kMaxCols) + sizeof(float) * kScreenWarps * (kMaxCols + 1) +
                  sizeof(int) * kMaxCols + 64u <= 48u * 1024u,
              "wide top2 screen smem fits in 48 KiB default smem");

// Stage 1 (9..64 columns): reads `scales` and `top` ONCE per row and sweeps 8-column slabs over L2-resident `x_q8_1`,
// using the exact same grid, row assignment, chunk size, FP32 ops, and warp reduction tree as the narrow kernel so
// every column is bitwise width-invariant across 1..64.
template <int NB>
__global__ void __launch_bounds__(kScreenThreads)
q80p_top2_screen_wide_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* __restrict__ y, int n_out,
                             int ncols, VScratch* __restrict__ vs, const int* col_from) {
    extern __shared__ __align__(16) uint32_t smeta[];   // [ncols][NB]
    __shared__ float vmax_s[kScreenWarps][kMaxCols + 1];
    __shared__ int bad[kMaxCols];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * kScreenWarps + warp, stride = gridDim.x * kScreenWarps;
    constexpr size_t RB = q80p::row_bytes(NB);
    Top2Row<NB> cur;
    if (row0 < n_out) top2_load<NB>(w + (size_t) row0 * RB, lane, cur);   // constant weights via __ldcs before wait
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= ncols) return;
    if (tid < ncols) bad[tid] = 0;
    for (int c = lane; c < ncols; c += 32) vmax_s[warp][c] = __int_as_float(0xff800000);
    __syncthreads();
    for (int i = tid; i < ncols * NB; i += kScreenThreads) {
        const int j = i / NB, b = i % NB;
        const Q81Block* blk = x + (size_t) j * NB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int sum = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) sum = DP4A(q[t], 0x01010101, sum);
        const half dh = __low2half(blk->ds);
        smeta[(size_t) j * NB + b] = pack_xmeta(dh, sum);
        if ((__half_as_ushort(dh) & 0x7c00u) == 0x7c00u) bad[j] = 1;
    }
    __syncthreads();
    const int chunk = max(1, n_out / VTARGET);
    int sub = 0;
    for (int row = row0; row < n_out; row += stride) {
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int sc = min(8, ncols - c0);
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int i = 0; i < Top2Row<NB>::N; ++i) {
                const int b = lane + 32 * i;
                if (b < NB) {
                    const uint2 tp = cur.top[i];
                    const float dw = cur.d[i];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < sc) {
                            const int col = c0 + j;
                            const int* q = reinterpret_cast<const int*>(x[(size_t) col * NB + b].qs);
                            const int4 a = make_int4(q[0], q[1], q[2], q[3]);
                            const int4 e = make_int4(q[4], q[5], q[6], q[7]);
                            const int u = top2_dp4a_block(tp, a, e);
                            float fx, fy;
                            unpack_xmeta(smeta[(size_t) col * NB + b], fx, fy);
                            acc[j] = fmaf(dw * fx, (float) u + fy, acc[j]);
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < sc) {
                    const float v = q80p::chain_warp_sum(acc[j]);
                    if (lane == 0) {
                        const int col = c0 + j;
                        y[(size_t) col * n_out + row] = v;
                        vmax_s[warp][col] = fmaxf(vmax_s[warp][col], v);
                    }
                }
            }
        }
        const int nrow = row + stride;
        if (nrow < n_out) top2_load<NB>(w + (size_t) nrow * RB, lane, cur);
        if (++sub == chunk) {
            __syncwarp();
            for (int c = lane; c < ncols; c += 32) {
                if (!bad[c]) emit_hist_val(vmax_s[warp][c], c, vs);
                vmax_s[warp][c] = __int_as_float(0xff800000);
            }
            __syncwarp();
            sub = 0;
        }
    }
    if (sub > 0) {
        __syncwarp();
        for (int c = lane; c < ncols; c += 32)
            if (!bad[c]) emit_hist_val(vmax_s[warp][c], c, vs);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < ncols; c += kScreenWarps) vscore_finish_col(vs, c, lane, bad[c] != 0);
    if (tid == 0) vs->done_score = 0u;
}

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
__global__ void __launch_bounds__(VRESCORE)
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
            if constexpr (q80p_rescore_smem<NB>(8) > 48u * 1024u) {
                const cudaError_t ae = cudaFuncSetAttribute(
                    q80p_cert_rescore_kernel<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int) q80p_rescore_smem<NB>(8));
                if (ae != cudaSuccess) {
                    basalt::log::error("basalt", "q80p_vhead_cert: shared-memory opt-in failed: %s",
                                       cudaGetErrorString(ae));
                    std::abort();
                }
            }
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q80p_top2_screen_kernel<NB, 8>, kScreenThreads,
                                                          kTop2NarrowSmem<NB, 8>);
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
    launch_pdl(q80p_top2_screen_kernel<NB, NC>, dim3(grid), dim3(kScreenThreads), kTop2NarrowSmem<NB, NC>, s,
               (const uint8_t*) w, (const Q81Block*) x, y, n_out, vs, col_from);
}

template <int NB>
void q80p_cert_dispatch(const void* weights, const void* x_q8_1, float* y, int n_out, int ncols, VScratch* vs,
                        const int* col_from, const VheadCandOut* cands, cudaStream_t s) {
    int screen_max = 0, n_sms = 0;
    q80p_cert_prepare_impl<NB>(screen_max, n_sms);
    const int row_blocks = std::max(1, (n_out + kScreenWarps - 1) / kScreenWarps);
    const unsigned sgrid = (unsigned) std::min(screen_max, row_blocks);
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
            launch_pdl(q80p_top2_screen_wide_kernel<NB>, dim3(sgrid), dim3(kScreenThreads), top2_wide_smem<NB>(ncols), s,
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
