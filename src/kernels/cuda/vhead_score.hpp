// src/kernels/cuda/vhead_score.hpp - shared geometry, scratch layout, and 2-bit proxy scoring dispatch for
// q6k_vhead.cu and q80_vhead.cu. Host/device declarations only (no __global__ kernels).
#pragma once

#include "basalt/kernels/vhead_cert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace basalt::kernels::vhead_detail {

inline constexpr int kMaxCols = 64;
inline constexpr int QK = 256;
inline constexpr int Q8K = 32;
inline constexpr int WARP = 32;
inline constexpr int VHIST = 1024;          // bins per column of the disjoint-chunk maximum histogram
inline constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
inline constexpr int VRESCORE = 512;        // threads of a rescoring block
inline constexpr int VLIST = 8 * VRESCORE;  // its list: two scan steps of 4 rows per thread
inline constexpr float VDELTA = 4.0f;       // rescored: within this of the column's 64th best (approximate) logit
inline constexpr int VKEEP = 64;            // the sampler's widest list
inline constexpr int VTARGET = 2048;        // target disjoint tile-group maxima in the histogram (independent of SM count)

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[kMaxCols][VHIST];
    float thr[kMaxCols];
    unsigned done_score;
    VheadColCert cert[kMaxCols];
};

#if defined(__CUDACC__)
__device__ __forceinline__ bool vcert_is_finite(float x) { return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u; }
__device__ __forceinline__ bool vcert_is_neginf(float x) { return __float_as_uint(x) == 0xff800000u; }
__device__ __forceinline__ uint32_t vcert_float_to_ord(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float vcert_ord_to_float(uint32_t o) {
    return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}
__device__ __forceinline__ void vcert_atomic_max_float(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr;
    while (__int_as_float(old) < val) {
        const int assumed = old;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

struct VrescoreSlabCert {
    double zp[8], zr[8], se[8], s2[8];
    float mref[8];
    unsigned np[8], nr[8], mp_ord[8], me_bits[8], ov[8];
};

__device__ __forceinline__ void vrescore_cert_init(VrescoreSlabCert& s, const VScratch* vs, int c0, int sc, int tid) {
    if (tid < sc) {
        s.zp[tid] = 0.0;
        s.zr[tid] = 0.0;
        s.se[tid] = 0.0;
        s.s2[tid] = 0.0;
        s.mref[tid] = __ldcg(&vs->cert[c0 + tid].m_ref);
        s.np[tid] = 0u;
        s.nr[tid] = 0u;
        s.mp_ord[tid] = 0u;
        s.me_bits[tid] = 0u;
        s.ov[tid] = 0u;
    }
}

__device__ __forceinline__ void vrescore_cert_pruned_elem(float x, float mref, float& zp, float& mp, unsigned& np,
                                                          unsigned& ov) {
    ++np;
    if (vcert_is_finite(x)) {
        const float d = x - mref;
        if (d <= 80.0f) zp += __expf(d);
        else ov = 1u;
        mp = fmaxf(mp, x);
    } else if (!vcert_is_neginf(x)) {
        ov = 1u;
    }
}

__device__ __forceinline__ void vrescore_cert_pruned_step(VrescoreSlabCert& s, int col, bool valid, float4 v,
                                                          unsigned m, int lane) {
    float zp = 0.0f;
    float mp = __int_as_float(0xff800000);
    unsigned np = 0u, ov = 0u;
    if (valid && m != 0xfu) {
        const float mref = s.mref[col];
        if (!(m & 1u)) vrescore_cert_pruned_elem(v.x, mref, zp, mp, np, ov);
        if (!(m & 2u)) vrescore_cert_pruned_elem(v.y, mref, zp, mp, np, ov);
        if (!(m & 4u)) vrescore_cert_pruned_elem(v.z, mref, zp, mp, np, ov);
        if (!(m & 8u)) vrescore_cert_pruned_elem(v.w, mref, zp, mp, np, ov);
    }
    const int col0 = __shfl_sync(0xffffffffu, col, 0);
    if (__all_sync(0xffffffffu, valid && col == col0)) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            zp += __shfl_xor_sync(0xffffffffu, zp, o);
            mp = fmaxf(mp, __shfl_xor_sync(0xffffffffu, mp, o));
            np += __shfl_xor_sync(0xffffffffu, np, o);
            ov |= __shfl_xor_sync(0xffffffffu, ov, o);
        }
        if (lane == 0) {
            if (np > 0u) {
                atomicAdd(&s.zp[col0], (double) zp);
                atomicAdd(&s.np[col0], np);
                if (vcert_is_finite(mp)) atomicMax(&s.mp_ord[col0], vcert_float_to_ord(mp));
            }
            if (ov) atomicOr(&s.ov[col0], 1u);
        }
    } else if (valid) {
        if (np > 0u) {
            atomicAdd(&s.zp[col], (double) zp);
            atomicAdd(&s.np[col], np);
            if (vcert_is_finite(mp)) atomicMax(&s.mp_ord[col], vcert_float_to_ord(mp));
        }
        if (ov) atomicOr(&s.ov[col], 1u);
    }
}

__device__ __forceinline__ void vrescore_cert_rescored_one(VrescoreSlabCert& s, int cc, float v_ap, float v_ex) {
    if (!vcert_is_finite(v_ex) || !vcert_is_finite(v_ap)) {
        atomicOr(&s.ov[cc], 1u);
        return;
    }
    const double diff = (double) v_ex - (double) s.mref[cc];
    if (diff > 500.0) {
        atomicOr(&s.ov[cc], 1u);
        return;
    }
    const double ez = diff > -700.0 ? exp(diff) : 0.0;
    const float err = v_ex - v_ap;
    atomicAdd(&s.zr[cc], ez);
    atomicAdd(&s.se[cc], (double) err);
    atomicAdd(&s.s2[cc], (double) err * (double) err);
    atomicAdd(&s.nr[cc], 1u);
    if (err > 0.0f) atomicMax(&s.me_bits[cc], __float_as_uint(err));
}

__device__ __forceinline__ void vscore_finish_col(VScratch* vs, int c, int lane, bool bad = false,
                                                  float delta = VDELTA) {
    unsigned run = 0, row_v = 0, max_row_v = 0;
    int row = -1, max_row = -1;
#pragma unroll
    for (int i = VHIST / 32 - 1; i >= 0; --i) {
        const unsigned vi = __ldcg(&vs->hist[c][i * 32 + lane]);
        const unsigned ti = __reduce_add_sync(0xffffffffu, vi);
        if (max_row < 0 && ti > 0u) { max_row = i; max_row_v = vi; }
        if (row < 0) {
            if (run + ti >= (unsigned) VKEEP) { row = i; row_v = vi; }
            else run += ti;
        }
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
    int max_bin = -1;
    if (max_row >= 0) {
        const unsigned mm = __ballot_sync(0xffffffffu, max_row_v > 0u);
        max_bin = max_row * 32 + 31 - __clz((int) mm);
    }
    if (lane == 0) {   // fewer than VKEEP maxima, the lowest bin, or non-finite input: every row
        const float th = (bin > 0 && !bad) ? (float) (bin - VHIST / 2) / VBIN - delta : __int_as_float(0xff800000);
        vs->thr[c] = th;
        VheadColCert& cert = vs->cert[c];
        cert.thr = th;
        cert.m_ref = (max_bin >= 0 && !bad) ? (float) (max_bin + 1 - VHIST / 2) / VBIN : 0.0f;
        cert.max_pruned_proxy = __int_as_float(0xff800000);
        cert.max_pos_err = 0.0f;
        cert.z_rescored = 0.0;
        cert.z_pruned = 0.0;
        cert.sum_err = 0.0;
        cert.sum_sq_err = 0.0;
        cert.n_pruned = 0u;
        cert.n_rescored = 0u;
        cert.overflow = (max_bin >= 0 && !bad) ? 0u : 1u;
        cert.pad = 0u;
    }
    for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
}

__device__ __forceinline__ void vrescore_cert_flush(const VrescoreSlabCert& s, VScratch* vs, int c0, int sc,
                                                    int sc_from, int tid) {
    if (tid >= sc_from && tid < sc) {
        VheadColCert& dst = vs->cert[c0 + tid];
        if (s.np[tid] > 0u) {
            atomicAdd(&dst.z_pruned, s.zp[tid]);
            atomicAdd(&dst.n_pruned, s.np[tid]);
            if (s.mp_ord[tid] > 0u) vcert_atomic_max_float(&dst.max_pruned_proxy, vcert_ord_to_float(s.mp_ord[tid]));
        }
        if (s.nr[tid] > 0u) {
            atomicAdd(&dst.z_rescored, s.zr[tid]);
            atomicAdd(&dst.sum_err, s.se[tid]);
            atomicAdd(&dst.sum_sq_err, s.s2[tid]);
            atomicAdd(&dst.n_rescored, s.nr[tid]);
            if (s.me_bits[tid] > 0u) atomicMax(reinterpret_cast<unsigned*>(&dst.max_pos_err), s.me_bits[tid]);
        }
        if (s.ov[tid] != 0u) atomicOr(&dst.overflow, 1u);
    }
}
#endif

__host__ __device__ constexpr int v_xblk(int bpr) { return bpr * (QK / Q8K); }
__host__ __device__ constexpr int v_quads(int bpr) { return bpr * 2; }
__host__ __device__ constexpr int v_warps(int bpr) { return v_quads(bpr) / 5; }   // 5 quads (20 groups) per warp
__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
__host__ __device__ inline size_t vlevels_bytes(int bpr, int64_t n) { return vtiles(n) * (size_t) v_quads(bpr) * 32 * 16; }
__host__ __device__ inline size_t vproxy_bytes_bpr(int bpr, int64_t n) {
    return vlevels_bytes(bpr, n) + vtiles(n) * (size_t) v_quads(bpr) * 8 * 16;
}

constexpr int vhead_bpr(int n_in) {
    if (n_in <= 0 || (n_in % QK) != 0) return 0;
    const int bpr = n_in / QK;
    return (bpr == 10 || bpr == 20) ? bpr : 0;
}

inline bool vhead_shape_supported(int n_in, int n_out, int ncols) {
    return vhead_bpr(n_in) != 0 && n_out > 0 && n_out % 16 == 0 && n_out <= (1 << 18) && ncols >= 1 &&
           ncols <= kMaxCols;
}

int cur_device(const char* who);
std::mutex& vhead_mutex();

/// Primes shared-memory opt-in attributes and persistent grid size for `bpr` on the current device (safe to call
/// outside CUDA graph capture at pack time).
void vhead_score_prepare(int bpr);

/// Runs the 2-bit proxy scoring pass (`1..64` columns) into `y` and populates `vs->thr[0..ncols)` on stream `s`.
void vhead_score_run(int bpr, const void* proxy, const void* x_q8_1, float* y, int n_out, int ncols, VScratch* vs,
                     const int* col_from, cudaStream_t s);

}  // namespace basalt::kernels::vhead_detail
