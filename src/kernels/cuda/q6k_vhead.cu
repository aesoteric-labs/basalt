// src/kernels/cuda/q6k_vhead.cu - see include/basalt/kernels/q6k_vhead.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q6_K x q8_1 dot this repeats on rescored rows.
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "vhead_score.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

using namespace vhead_detail;

constexpr int VT = 4;   // virtual threads per lane: native_mmvq's four warps of one row

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KBlock) == 210);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// the 16-bit loads of native_mmvq's load_int_b2: blocks are only two-byte aligned
__device__ __forceinline__ int load_b2(const void* ptr, int i32) {
    const uint16_t* x = static_cast<const uint16_t*>(ptr);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// native_mmvq's Q6KTraits::load for lane `iqs`: the weight half of one virtual thread's dot
struct W6 {
    int vl, vh;
    int sc;      // the two signed scales, bytes 0 and 1
    float d;
};
__device__ __forceinline__ W6 q6_load(const Q6KBlock* __restrict__ b, int iqs) {
    W6 r;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    r.vl = load_b2(b->ql, iqs);
    r.vh = load_b2(b->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    r.sc = (int) (uint8_t) b->scales[scale_offset] | ((int) (uint8_t) b->scales[scale_offset + 4] << 8);
    r.d = __half2float(b->d);
    return r;
}

// a column in shared memory: per q8_1 block b and position p (0..7), {q[p], the block's scale as float}
__device__ __forceinline__ float q6_apply(const W6& r, const int2* __restrict__ x, int kby, int iqs) {
    const int bo = 4 * (iqs / 16) + (iqs % 16) / 8;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 e = x[(kby + bo + 2 * i) * 8 + iqs % 8];
        const int sc = (int) (int8_t) (r.sc >> (8 * i));
        const int vil = (r.vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += __int_as_float(e.y) * (DP4A(vi, e.x, 0) * sc);
    }
    return r.d * sumf;
}

// One row's logit by one warp in native_mmvq's exact 4-warp order (warp v owns kbx = v, v + 4, ...).
template <int BPR>
__device__ __forceinline__ float q6k_row_one(const Q6KBlock* __restrict__ w, const int2* __restrict__ x, int lane) {
    float p[VT] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int v = 0; v < VT; ++v) {
#pragma unroll
        for (int kbx = v; kbx < BPR; kbx += VT)
            p[v] += q6_apply(q6_load(w + kbx, lane), x, kbx * (QK / Q8K), lane);
    }
    float t = p[0];
#pragma unroll
    for (int v = 1; v < VT; ++v) t += p[v];
    return warp_sum(t);
}

// Copy layout, per tile of 16 rows and quad q of 32-weight groups (groups 4q..4q+3): one uint4 of levels per lane of
// an m16n8k32 A fragment (word k: group 4q+k), then per row pair (g, g + 8) a uint4 of four half2 scales. Word k of
// lane (g, t) holds the levels of rows g and g + 8 at k-offsets 4t..4t+3 and 16+4t..16+4t+3: register r of the
// fragment is (word >> 2r) & 0x03030303.
template <int BPR>
__global__ void q6k_vproxy_pack_kernel(const Q6KBlock* __restrict__ q6, int64_t n, uint32_t* __restrict__ wq,
                                       __half* __restrict__ sc) {
    constexpr int XBLK = v_xblk(BPR);
    constexpr int VQ = v_quads(BPR);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * XBLK) return;
    const int64_t row = i / XBLK;
    const int g = (int) (i % XBLK);
    const Q6KBlock* b = q6 + (size_t) row * BPR + g / 8;
    const float d = __half2float(b->d);
    float w[32];
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int k = (g % 8) * 32 + l;
        const int h = k / 128, quarter = (k % 128) / 32, ll = k % 32;
        const int lo = (b->ql[64 * h + ll + 32 * (quarter & 1)] >> (4 * (quarter >> 1))) & 0xF;
        const int hi = (b->qh[32 * h + ll] >> (2 * quarter)) & 3;
        w[l] = d * (float) b->scales[8 * h + ll / 16 + 2 * quarter] * (float) ((lo | (hi << 4)) - 32);
    }
    float sh;
    const __half hs = px::fit_group<true>(w, sh);
    const size_t tile = (size_t) (row >> 4);
    const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, k = g % 4;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0u;
#pragma unroll
        for (int half = 0; half < 2; ++half)   // registers hi8 (k-offsets 4t..) and 2 + hi8 (16 + 4t..)
#pragma unroll
            for (int bb = 0; bb < 4; ++bb)
                word |= (uint32_t) px::level(w[16 * half + 4 * t + bb], sh) << (8 * bb + 2 * (2 * half + hi8));
        atomicOr(wq + ((tile * VQ + q) * 32 + gg * 4 + t) * 4 + k, word);
    }
    sc[(((tile * VQ + q) * 8 + gg) * 4 + k) * 2 + hi8] = hs;
}

// The rows at or above their column's threshold, rescored exactly (native_mmvq's bits). Each block scans its slots of
// 4 rows and lists its rows in shared memory in slabs of up to 8 columns (keeping shared memory within 96 KiB for any
// ncols <= kQ6kVheadMaxCols); whenever another scan step could overflow the list, and at the end of each slab, the
// block's warps rescore the list, a warp per (row, column). Every listed row is rescored whatever the count, so a
// column's rows are the same bits at every window width.
template <int BPR>
__global__ void __launch_bounds__(VRESCORE) q6k_vrescore_kernel(const Q6KBlock* __restrict__ w,
                                                                const Q81Block* __restrict__ x, float* __restrict__ y,
                                                                int n_out, int ncols, VScratch* __restrict__ vs,
                                                                const int* __restrict__ col_from,
                                                                int32_t* __restrict__ cand_ids,
                                                                float* __restrict__ cand_logits,
                                                                uint32_t* __restrict__ cand_count, int cand_cap) {
    constexpr int XBLK = v_xblk(BPR);
    const int slab_max = ncols < 8 ? ncols : 8;
    extern __shared__ __align__(16) int2 xv[];   // up to 8 columns' q8_1 values, then the block's list
    uint32_t* list = reinterpret_cast<uint32_t*>(xv + (size_t) slab_max * XBLK * 8);
    __shared__ float thr[8];
    __shared__ VrescoreSlabCert sc_cert;
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();
    // the columns below `cf` keep their approximate logits: their picks are discarded
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    const int n4 = n_out / 4;
    constexpr int step = VRESCORE;
    for (int c0 = (cf / 8) * 8; c0 < ncols; c0 += 8) {
        const int sc = min(8, ncols - c0);
        const int sc_from = max(0, cf - c0);
        for (int i = tid; i < sc * XBLK * 8; i += blockDim.x) {
            const int b = c0 * XBLK + i / 8, pos = i % 8;
            const Q81Block* blk = x + b;
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
            xv[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                              __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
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
            bool full = false;   // the list cannot take another step
            if (wtot > 0) {
                unsigned base = 0;
                if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
                base = __shfl_sync(0xffffffffu, base, 31);
                full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
                base += (unsigned) (pre - cnt);
                for (int b = 0; b < 4; ++b)
                    if (m & (1u << b)) list[base++] = ((uint32_t) col << 18) | (uint32_t) (4 * r4 + b);
            }
            // one decision per block, taken after every write of the step; the count is read only inside, where
            // nothing writes it before the reset's barrier
            if (__syncthreads_or(full) || i0 + gridDim.x * step >= total) {
                const unsigned n = count;
                for (unsigned c = (unsigned) warp; c < n; c += VRESCORE / 32) {
                    const uint32_t e = list[c];
                    const int row = (int) (e & 0x3ffffu), cc = (int) (e >> 18);
                    const float ve = q6k_row_one<BPR>(w + (size_t) row * BPR, xv + (size_t) cc * XBLK * 8, lane);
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

template <int BPR>
constexpr size_t vrescore_smem(int ncols) {
    return (size_t) ncols * (size_t) v_xblk(BPR) * 8 * sizeof(int2) + VLIST * sizeof(uint32_t);
}
static_assert(vrescore_smem<20>(8) + sizeof(VrescoreSlabCert) + 64u <= 99u * 1024u,
              "max Q6_K rescore total smem must fit within the 99 KiB opt-in limit");

template <int BPR>
int q6k_vrescore_prepare() {
    static int sms[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = cur_device("q6k_vhead");
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            const cudaError_t ae = cudaFuncSetAttribute(
                q6k_vrescore_kernel<BPR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) vrescore_smem<BPR>(8));
            if (ae != cudaSuccess) {
                basalt::log::error("basalt", "q6k_vhead: shared-memory opt-in failed: %s", cudaGetErrorString(ae));
                std::abort();
            }
            if (sms[dev] <= 0) sms[dev] = 1;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    return sms[dev];
}

template <int BPR>
void vhead_dispatch(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_out, int ncols,
                    VScratch* vs, const int* col_from, const VheadCandOut* cands, cudaStream_t s) {
    const int n_sms = q6k_vrescore_prepare<BPR>();
    const bool emit_cands =
        cands != nullptr && cands->cap > 0 && cands->ids != nullptr && cands->logits != nullptr && cands->count != nullptr;
    if (emit_cands) cudaMemsetAsync(cands->count, 0, (size_t) ncols * sizeof(uint32_t), s);
    vhead_score_run(BPR, proxy, x_q8_1, y, n_out, ncols, vs, col_from, s);
    const int slab_max = ncols < 8 ? ncols : 8;
    launch_pdl(q6k_vrescore_kernel<BPR>, dim3((unsigned) n_sms), dim3(VRESCORE), vrescore_smem<BPR>(slab_max), s,
               (const Q6KBlock*) weights, (const Q81Block*) x_q8_1, y, n_out, ncols, vs, col_from,
               emit_cands ? cands->ids : nullptr, emit_cands ? cands->logits : nullptr,
               emit_cands ? cands->count : nullptr, emit_cands ? cands->cap : 0);
}

template <int BPR>
void vproxy_pack_dispatch(const void* q6k_rows, int64_t n, void* proxy, cudaStream_t s) {
    vhead_score_prepare(BPR);
    (void) q6k_vrescore_prepare<BPR>();
    cudaMemsetAsync(proxy, 0, vlevels_bytes(BPR, n), s);
    const int64_t total = n * v_xblk(BPR);
    q6k_vproxy_pack_kernel<BPR><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        (const Q6KBlock*) q6k_rows, n, (uint32_t*) proxy, (__half*) ((char*) proxy + vlevels_bytes(BPR, n)));
}

}  // namespace

size_t q6k_vproxy_bytes(int n_in, int64_t n) {
    const int bpr = vhead_bpr(n_in);
    if (!bpr || n <= 0 || n % 16 != 0) return 0;
    return vproxy_bytes_bpr(bpr, n);
}

void q6k_vproxy_pack(const void* q6k_rows, int n_in, int64_t n, void* proxy, void* stream) {
    const int bpr = vhead_bpr(n_in);
    if (!bpr || n <= 0 || n % 16 != 0) {
        basalt::log::error("basalt", "q6k_vproxy_pack: unsupported shape (n_in %d, rows %lld)", n_in, (long long) n);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (bpr == 10) vproxy_pack_dispatch<10>(q6k_rows, n, proxy, s);
    else vproxy_pack_dispatch<20>(q6k_rows, n, proxy, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vproxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t q6k_vhead_scratch_bytes() { return sizeof(VScratch); }

bool q6k_vhead_supported(int n_in, int n_out, int ncols) { return vhead_shape_supported(n_in, n_out, ncols); }

void q6k_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* scratch, void* stream, const int* col_from, const VheadCandOut* cands) {
    const int bpr = vhead_bpr(n_in);
    if (!q6k_vhead_supported(n_in, n_out, ncols) || !proxy || !weights || !x_q8_1 || !y || !scratch) {
        basalt::log::error("basalt", "q6k_vhead: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (bpr == 10) vhead_dispatch<10>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, cands, s);
    else vhead_dispatch<20>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, cands, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

const VheadColCert* q6k_vhead_certs(const void* scratch) {
    return scratch != nullptr ? static_cast<const VScratch*>(scratch)->cert : nullptr;
}

}  // namespace basalt::kernels
