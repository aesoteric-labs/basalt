// src/prefill/dense_tc_q8_sm86.cu - exact block-32 Q8_0 x Q8_1 Tensor Core GEMM (mma.m16n8k32.s8) for sm_80+.
// Uses 2-stage cp.async.cg pipelining over 128-element K tiles (4 Q8_0 / Q8_1 blocks per stage) in 36 KiB SMEM
// (2 CTAs/SM on sm_86 and sm_120 with zero shared-memory opt-in) and in-place int32->f32 per-block rescaling
// in strict ascending K order (0-ULP exact to block-32 Q8_0 x Q8_1, batch-width and token-position invariant).
#include "basalt/prefill/dense_tc_gemm.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::dense_tc {
namespace {

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 128;      // 4 blocks of 32 values per stage
constexpr int kST = 2;
constexpr int kWM = 2;
constexpr int kWN = 4;        // 8 warps = 256 threads
constexpr int kQ80B = 34;     // Q8_0 block: fp16 d + 32 int8 qs
constexpr int kQ81B = 36;     // Q8_1 block: half2 (d, d*sum) + 32 int8 qs
constexpr int kRowA = 144;    // 9 x 16B: holds 136B (4 Q8_0 blocks) at offset 0 (even step) or 8 (odd step), odd bank stride
constexpr int kRowB = 144;    // 9 x 16B: exact 4 Q8_1 blocks (4 * 36B), odd bank stride
constexpr int kStageA = kBM * kRowA;
constexpr int kStageB = kBN * kRowB;
constexpr int kSmemBytes = kST * (kStageA + kStageB);   // 36,864 B (36 KiB -> 2 CTAs/SM)

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill dense_tc_q8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(su(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ void mma_s8_zero(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
#endif

__device__ __forceinline__ void q8_block32_gemm_stage(unsigned bx, unsigned by, unsigned bz, unsigned tid_u,
                                                      uint8_t* smem, const uint8_t* __restrict__ w,
                                                      const uint8_t* __restrict__ x, float* __restrict__ out, int rows,
                                                      int cols, int n_tokens, int n_groups, int ld_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TM = kBM / kWM;       // 32
    constexpr int TN = kBN / kWN;       // 16
    constexpr int MI = TM / 16;         // 2
    constexpr int NI = TN / 8;          // 2
    constexpr int kChunks = 9;          // 144 / 16

    const int row0 = (int) bx * kBM;
    const int tok0 = (int) by * kBN;
    const int grp = (int) bz;
    const int nvalid_n = min(kBN, n_tokens - tok0);
    if (nvalid_n <= 0) return;

    const int nb32 = cols >> 5;
    const int k_steps = cols / kBK;     // even (cols % 256 == 0)
    const size_t w_row_bytes = (size_t) nb32 * kQ80B;
    const size_t x_row_bytes = (size_t) nb32 * kQ81B;
    const uint8_t* const w_base = w + ((size_t) grp * (size_t) rows + (size_t) row0) * w_row_bytes;

    uint8_t* const sa = smem;
    uint8_t* const sb = smem + kST * kStageA;

    const int tid = (int) tid_u;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q4 = lane & 3;
    const int wr = warp / kWN;
    const int wc = warp % kWN;

    auto load_stage = [&](int st, int step) {
        // Pair of 128-value steps covers one 256-value super-block (272 B = 17 x 16B).
        // Even step copies [0, 144) (blocks 0..3 at +0); odd step copies [128, 272) (blocks 4..7 at +8).
        const size_t a_off = (size_t) (step >> 1) * (size_t) (8 * kQ80B) + (size_t) ((step & 1) ? 128 : 0);
        const size_t b_off = (size_t) step * (size_t) kRowB;
        uint8_t* const da = sa + st * kStageA;
        uint8_t* const db = sb + st * kStageB;
#pragma unroll
        for (int e = tid; e < kBM * kChunks; e += 256) {
            const int r = e / kChunks;
            const int j = e - r * kChunks;
            cp16z(da + r * kRowA + j * 16, w_base + (size_t) r * w_row_bytes + a_off + (size_t) (j * 16), true);
        }
#pragma unroll
        for (int e = tid; e < kBN * kChunks; e += 256) {
            const int n = e / kChunks;
            const int j = e - n * kChunks;
            const bool valid = n < nvalid_n;
            const int t_idx = tok0 + (valid ? n : 0);
            const size_t x_row = (size_t) t_idx * (size_t) n_groups + (size_t) grp;
            cp16z(db + n * kRowB + j * 16, x + x_row * x_row_bytes + b_off + (size_t) (j * 16), valid);
        }
        cp_commit();
    };

    if (k_steps > 0) load_stage(0, 0);

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }

    for (int step = 0; step < k_steps; ++step) {
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < k_steps) load_stage((step + 1) & 1, step + 1);

        const int st = step & 1;
        const int a_shift = (step & 1) ? 8 : 0;
        const uint8_t* const ca = sa + st * kStageA + a_shift;
        const uint8_t* const cb = sb + st * kStageB;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t a0[MI], a1[MI], a2[MI], a3[MI];
            float dw0[MI], dw1[MI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r = wr * TM + mi * 16 + g;
                const uint8_t* const bp0 = ca + r * kRowA + k * kQ80B;
                const uint8_t* const bp1 = bp0 + 8 * kRowA;
                dw0[mi] = __half2float(*reinterpret_cast<const __half*>(bp0));
                dw1[mi] = __half2float(*reinterpret_cast<const __half*>(bp1));
                if (k & 1) {
                    a0[mi] = ld32(bp0 + 2 + 4 * q4);
                    a1[mi] = ld32(bp1 + 2 + 4 * q4);
                    a2[mi] = ld32(bp0 + 18 + 4 * q4);
                    a3[mi] = ld32(bp1 + 18 + 4 * q4);
                } else {
                    a0[mi] = ld32_b2(bp0 + 2 + 4 * q4);
                    a1[mi] = ld32_b2(bp1 + 2 + 4 * q4);
                    a2[mi] = ld32_b2(bp0 + 18 + 4 * q4);
                    a3[mi] = ld32_b2(bp1 + 18 + 4 * q4);
                }
            }

#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int n_base = wc * TN + ni * 8;
                const uint8_t* const xbp = cb + (n_base + g) * kRowB + k * kQ81B;
                const uint32_t b0 = ld32(xbp + 4 + 4 * q4);
                const uint32_t b1 = ld32(xbp + 20 + 4 * q4);
                const float dx0 = __half2float(*reinterpret_cast<const __half*>(cb + (n_base + 2 * q4) * kRowB + k * kQ81B));
                const float dx1 =
                    __half2float(*reinterpret_cast<const __half*>(cb + (n_base + 2 * q4 + 1) * kRowB + k * kQ81B));
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    int c[4];
                    mma_s8_zero(c, a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    acc[mi][ni][0] = fmaf((float) c[0], dw0[mi] * dx0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf((float) c[1], dw0[mi] * dx1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf((float) c[2], dw1[mi] * dx0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf((float) c[3], dw1[mi] * dx1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    // In-place int32->f32 rescaled epilogue: write directly to out[t * ld_dst + grp * rows + r].
    const int col_base = grp * rows + row0;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
        const int t0 = tok0 + wc * TN + ni * 8 + 2 * q4;
        const int t1 = t0 + 1;
        const bool ok0 = t0 < n_tokens;
        const bool ok1 = t1 < n_tokens;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int r_lo = col_base + wr * TM + mi * 16 + g;
            const int r_hi = r_lo + 8;
            if (ok0) {
                out[(size_t) t0 * (size_t) ld_dst + (size_t) r_lo] = acc[mi][ni][0];
                out[(size_t) t0 * (size_t) ld_dst + (size_t) r_hi] = acc[mi][ni][2];
            }
            if (ok1) {
                out[(size_t) t1 * (size_t) ld_dst + (size_t) r_lo] = acc[mi][ni][1];
                out[(size_t) t1 * (size_t) ld_dst + (size_t) r_hi] = acc[mi][ni][3];
            }
        }
    }
#else
    (void) bx; (void) by; (void) bz; (void) tid_u; (void) smem; (void) w; (void) x; (void) out; (void) rows;
    (void) cols; (void) n_tokens; (void) n_groups; (void) ld_dst;
#endif
}

__global__ __launch_bounds__(256, 2) void k_q8_block32_gemm(const uint8_t* __restrict__ w,
                                                            const uint8_t* __restrict__ x, float* __restrict__ out,
                                                            int rows, int cols, int n_tokens, int n_groups,
                                                            int ld_dst) {
    extern __shared__ __align__(128) uint8_t smem[];
    q8_block32_gemm_stage(blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, smem, w, x, out, rows, cols, n_tokens,
                          n_groups, ld_dst);
}

}  // namespace

bool q8_block32_gemm_grouped(const void* w_q8_0, const void* x_q8_1, float* out, int rows, int cols, int n_tokens,
                             int n_groups, int ld_dst, void* stream) {
    if (!w_q8_0 || !x_q8_1 || !out || rows <= 0 || cols <= 0 || n_tokens <= 0 || n_groups <= 0) return false;
    if ((rows % kBM) != 0 || (cols % 256) != 0 || ld_dst < n_groups * rows) return false;
    if ((((uintptr_t) w_q8_0 & 15u) != 0) || (((uintptr_t) x_q8_1 & 15u) != 0)) return false;

    const dim3 grid((unsigned) (rows / kBM), (unsigned) ((n_tokens + kBN - 1) / kBN), (unsigned) n_groups);
    k_q8_block32_gemm<<<grid, 256, kSmemBytes, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(w_q8_0), static_cast<const uint8_t*>(x_q8_1), out, rows, cols, n_tokens, n_groups,
        ld_dst);
    ck("q8_block32_gemm_grouped");
    return true;
}

}  // namespace basalt::prefill::dense_tc
