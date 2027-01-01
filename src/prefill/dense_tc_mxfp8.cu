// src/prefill/dense_tc_mxfp8.cu - transient-slab zero-VRAM Q8_0 -> MXFP8 (VEC32_UE8M0) cuBLASLt GEMM (sm_120/121)
// and the top-level sensitivity-gated dense prefill Tensor Core dispatcher.
#include "basalt/prefill/dense_tc_gemm.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/stq_fp16_gemm.hpp"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::prefill::dense_tc {
namespace {

#if CUDART_VERSION >= 12080
constexpr int kQ80B = 34;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill dense_tc_mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ size_t dev_scale_offset_128x4(int64_t row, int64_t kb, int64_t k_tiles) {
    const int64_t r_tile = row >> 7;
    const int64_t r_in = row & 127;
    const int64_t sub_m = r_in >> 5;
    const int64_t r32 = r_in & 31;
    const int64_t k_tile = kb >> 2;
    const int64_t k4 = kb & 3;
    return (size_t) ((r_tile * k_tiles + k_tile) * 512 + r32 * 16 + sub_m * 4 + k4);
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& sb, float& inv) {
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        if (sb == 0u) inv = __uint_as_float(0x7F000000u);
        else if (sb == 254u) inv = __uint_as_float(0x00400000u);
        else inv = __uint_as_float((uint32_t) (254u - sb) << 23);
    } else {
        sb = 0u;
        inv = 0.0f;
    }
}

// One warp per 32-element Q8_0 block: decodes Q8_0 into E4M3 codes [slab_rows][cols] and 128x4 swizzled UE8M0 scales.
__device__ __forceinline__ void q8_0_to_mxfp8_stage(unsigned bx, unsigned tid_u, const uint8_t* __restrict__ w_q8_0,
                                                    int64_t row0, int64_t rows, int64_t nb, int64_t k_tiles,
                                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales_128x4) {
    const int64_t b = (((int64_t) bx * 256 + (int64_t) tid_u) >> 5);
    if (b >= rows * nb) return;
    const int lane = (int) (tid_u & 31u);
    const int64_t r = b / nb;
    const int64_t kb = b - r * nb;
    const uint8_t* const bp = w_q8_0 + ((row0 + r) * nb + kb) * kQ80B;
    const float d_w = __half2float(__ushort_as_half((uint16_t) bp[0] | ((uint16_t) bp[1] << 8)));
    const int8_t q = (int8_t) bp[2 + lane];
    int aq = q < 0 ? -(int) q : (int) q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) aq = max(aq, __shfl_xor_sync(0xffffffffu, aq, off));
    const float amax = fabsf(d_w) * (float) aq;
    uint8_t sb = 0u;
    float inv = 0.0f;
    ue8m0_from_amax(amax, sb, inv);
    const float val = d_w * (float) q * inv;
    codes[(r * nb + kb) * 32 + lane] = (uint8_t) __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) scales_128x4[dev_scale_offset_128x4(r, kb, k_tiles)] = sb;
}

__global__ void k_q8_0_to_mxfp8(const uint8_t* __restrict__ w_q8_0, int64_t row0, int64_t rows, int64_t nb,
                                int64_t k_tiles, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales_128x4) {
    q8_0_to_mxfp8_stage(blockIdx.x, threadIdx.x, w_q8_0, row0, rows, nb, k_tiles, codes, scales_128x4);
}

// One warp per 32-element activation block: quantizes FP32 x[(t * n_groups + grp) * cols] to E4M3 codes [T][cols]
// and 128x4 swizzled UE8M0 scales. Tail padded rows in [T, T_pad) get zeroed scales.
__device__ __forceinline__ void f32_to_mxfp8_stage(unsigned bx, unsigned tid_u, const float* __restrict__ x,
                                                   int64_t n_tokens, int64_t n_pad, int64_t nb, int64_t k_tiles,
                                                   int n_groups, int grp, uint8_t* __restrict__ codes,
                                                   uint8_t* __restrict__ scales_128x4) {
    const int64_t b = (((int64_t) bx * 256 + (int64_t) tid_u) >> 5);
    if (b >= n_pad * nb) return;
    const int lane = (int) (tid_u & 31u);
    const int64_t t = b / nb;
    const int64_t kb = b - t * nb;
    if (t >= n_tokens) {
        if (lane == 0) scales_128x4[dev_scale_offset_128x4(t, kb, k_tiles)] = 0u;
        return;
    }
    const int64_t src_row = t * (int64_t) n_groups + (int64_t) grp;
    const float v = x[(src_row * nb + kb) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    uint8_t sb = 0u;
    float inv = 0.0f;
    ue8m0_from_amax(amax, sb, inv);
    codes[(t * nb + kb) * 32 + lane] = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) scales_128x4[dev_scale_offset_128x4(t, kb, k_tiles)] = sb;
}

__global__ void k_f32_to_mxfp8(const float* __restrict__ x, int64_t n_tokens, int64_t n_pad, int64_t nb,
                               int64_t k_tiles, int n_groups, int grp, uint8_t* __restrict__ codes,
                               uint8_t* __restrict__ scales_128x4) {
    f32_to_mxfp8_stage(blockIdx.x, threadIdx.x, x, n_tokens, n_pad, nb, k_tiles, n_groups, grp, codes, scales_128x4);
}

// Per-device lazily created cuBLASLt handle (one per GPU avoids repeated init).
cublasLtHandle_t device_lt_handle(int dev) {
    static std::mutex mu;
    static cublasLtHandle_t handles[64] = {};
    if (dev < 0 || dev >= 64) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (!handles[dev]) {
        if (cublasLtCreate(&handles[dev]) != CUBLAS_STATUS_SUCCESS) {
            handles[dev] = nullptr;
            return nullptr;
        }
    }
    return handles[dev];
}

// Pre-resolved cuBLASLt descriptors and algorithm for one slab height `m`. Resolved for all distinct slab heights
// (main slab and optional tail slab) before launching any kernel, avoiding both per-slab heuristic overhead and
// partial writes on unsupported shapes.
struct LtSlabPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_lay = nullptr;
    cublasLtMatrixLayout_t b_lay = nullptr;
    cublasLtMatrixLayout_t c_lay = nullptr;
    cublasLtMatrixLayout_t d_lay = nullptr;
    cublasLtMatmulAlgo_t algo{};
    cudaDataType_t c_type = CUDA_R_32F;
    bool valid = false;

    ~LtSlabPlan() { destroy(); }
    LtSlabPlan() = default;
    LtSlabPlan(const LtSlabPlan&) = delete;
    LtSlabPlan& operator=(const LtSlabPlan&) = delete;

    void destroy() {
        if (d_lay) cublasLtMatrixLayoutDestroy(d_lay);
        if (c_lay) cublasLtMatrixLayoutDestroy(c_lay);
        if (b_lay) cublasLtMatrixLayoutDestroy(b_lay);
        if (a_lay) cublasLtMatrixLayoutDestroy(a_lay);
        if (desc) cublasLtMatmulDescDestroy(desc);
        desc = nullptr;
        a_lay = b_lay = c_lay = d_lay = nullptr;
        valid = false;
    }

    bool init(cublasLtHandle_t lt, const uint8_t* w_sc, const uint8_t* x_sc, int m, int n, int k, int ld_y,
              size_t ws_bytes) {
        destroy();
        const cublasOperation_t op_a = CUBLAS_OP_T;
        const cublasOperation_t op_b = CUBLAS_OP_N;
        const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        const void* a_sc_ptr = w_sc;
        const void* b_sc_ptr = x_sc;

        cublasLtMatmulPreference_t pref = nullptr;
        auto fail = [&] {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            destroy();
            return false;
        };

        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof op_a) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof op_b) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof sc_mode) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof sc_mode) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof a_sc_ptr) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof b_sc_ptr) !=
                CUBLAS_STATUS_SUCCESS) {
            return fail();
        }

        if (cublasLtMatrixLayoutCreate(&a_lay, CUDA_R_8F_E4M3, (uint64_t) k, (uint64_t) m, (int64_t) k) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&b_lay, CUDA_R_8F_E4M3, (uint64_t) k, (uint64_t) n, (int64_t) k) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&d_lay, CUDA_R_32F, (uint64_t) m, (uint64_t) n, (int64_t) ld_y) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                 sizeof ws_bytes) != CUBLAS_STATUS_SUCCESS) {
            return fail();
        }

        cublasLtMatmulHeuristicResult_t res{};
        int got = 0;
        const cudaDataType_t c_types[2] = {CUDA_R_32F, CUDA_R_16BF};
        for (cudaDataType_t ct : c_types) {
            if (c_lay) {
                cublasLtMatrixLayoutDestroy(c_lay);
                c_lay = nullptr;
            }
            if (cublasLtMatrixLayoutCreate(&c_lay, ct, (uint64_t) m, (uint64_t) n, (int64_t) ld_y) !=
                CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            got = 0;
            if (cublasLtMatmulAlgoGetHeuristic(lt, desc, a_lay, b_lay, c_lay, d_lay, pref, 1, &res, &got) ==
                    CUBLAS_STATUS_SUCCESS &&
                got > 0 && res.state == CUBLAS_STATUS_SUCCESS) {
                c_type = ct;
                algo = res.algo;
                valid = true;
                break;
            }
            got = 0;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        if (!valid) {
            destroy();
            return false;
        }
        return true;
    }

    bool run(cublasLtHandle_t lt, const uint8_t* w_e4m3, const uint8_t* x_e4m3, float* y_dst, void* ws,
             size_t ws_bytes, cudaStream_t st) const {
        const float alpha = 1.0f, beta = 0.0f;
        // Pass C == D only when C and D share the same datatype; pass nullptr when C is BF16 and beta == 0.
        const void* const c_ptr = (c_type == CUDA_R_32F) ? static_cast<const void*>(y_dst) : nullptr;
        return cublasLtMatmul(lt, desc, &alpha, w_e4m3, a_lay, x_e4m3, b_lay, &beta, c_ptr, c_lay, y_dst, d_lay, &algo,
                              ws, ws_bytes, st) == CUBLAS_STATUS_SUCCESS;
    }
};
#endif

}  // namespace

bool mxfp8_transient_gemm_grouped(const void* w_q8_0, const float* x_f32, float* out, int rows, int cols, int n_tokens,
                                  int n_groups, int ld_dst, void* scratch, size_t scratch_bytes, void* stream) {
#if CUDART_VERSION < 12080
    (void) w_q8_0; (void) x_f32; (void) out; (void) rows; (void) cols; (void) n_tokens; (void) n_groups; (void) ld_dst;
    (void) scratch; (void) scratch_bytes; (void) stream;
    return false;
#else
    if (!w_q8_0 || !x_f32 || !out || !scratch || rows <= 0 || cols <= 0 || n_tokens <= 0 || n_groups <= 0) return false;
    if ((rows % 128) != 0 || (cols % 128) != 0 || ld_dst < n_groups * rows || (ld_dst & 3) != 0) return false;
    if ((((uintptr_t) scratch & 15u) != 0) || (((uintptr_t) out & 15u) != 0)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (stq_fp16::device_cc_cached(dev) < 120) return false;

    const Mxfp8SlabPlan plan = plan_mxfp8_slab(rows, cols, n_tokens, scratch_bytes);
    if (plan.slab_rows < 128) return false;

    cublasLtHandle_t lt = device_lt_handle(dev);
    if (!lt) return false;

    uint8_t* const base = static_cast<uint8_t*>(scratch);
    uint8_t* const act_codes = base;
    uint8_t* const act_scales = act_codes + plan.act_codes_bytes;
    uint8_t* const w_codes = act_scales + plan.act_scales_bytes;
    uint8_t* const w_scales = w_codes + plan.w_codes_bytes;
    void* const lt_ws = w_scales + plan.w_scales_bytes;

    // Resolve cuBLASLt descriptors & heuristics for both the full slab and optional tail slab BEFORE launching
    // any kernels so an unsupported shape leaves `out` and `scratch` completely untouched.
    const int full_sr = plan.slab_rows;
    const int tail_sr = rows % full_sr;
    LtSlabPlan full_plan, tail_plan;
    if (!full_plan.init(lt, w_scales, act_scales, full_sr, n_tokens, cols, ld_dst, plan.lt_ws_bytes)) return false;
    if (tail_sr > 0 && !tail_plan.init(lt, w_scales, act_scales, tail_sr, n_tokens, cols, ld_dst, plan.lt_ws_bytes))
        return false;

    cudaStream_t st = (cudaStream_t) stream;
    const int64_t nb = cols >> 5;
    const int64_t k_tiles = (nb + 3) >> 2;
    const int64_t n_pad = ((int64_t) n_tokens + 127) & ~int64_t(127);
    const size_t group_w_bytes = (size_t) rows * (size_t) nb * kQ80B;
    const auto* w_bytes = static_cast<const uint8_t*>(w_q8_0);

    for (int grp = 0; grp < n_groups; ++grp) {
        const int64_t act_blocks = n_pad * nb;
        k_f32_to_mxfp8<<<(unsigned) ((act_blocks + 7) / 8), 256, 0, st>>>(x_f32, n_tokens, n_pad, nb, k_tiles, n_groups,
                                                                          grp, act_codes, act_scales);
        ck("f32_to_mxfp8");

        const uint8_t* const w_grp = w_bytes + (size_t) grp * group_w_bytes;
        for (int r0 = 0; r0 < rows; r0 += full_sr) {
            const int sr = (rows - r0) < full_sr ? (rows - r0) : full_sr;
            const int64_t w_blocks = (int64_t) sr * nb;
            k_q8_0_to_mxfp8<<<(unsigned) ((w_blocks + 7) / 8), 256, 0, st>>>(w_grp, r0, sr, nb, k_tiles, w_codes,
                                                                             w_scales);
            ck("q8_0_to_mxfp8");
            const LtSlabPlan& lp = (sr == full_sr) ? full_plan : tail_plan;
            if (!lp.run(lt, w_codes, act_codes, out + (size_t) grp * (size_t) rows + r0, lt_ws, plan.lt_ws_bytes, st)) {
                return false;
            }
        }
    }
    return true;
#endif
}

bool try_dense_tc_grouped(ProjRole role, int layer, const void* w, int weight_type, const float* x_f32, float* out,
                          int rows, int cols, int n_tokens, int n_groups, int ld_dst, bool reproducible, void* scratch,
                          size_t scratch_bytes, void* stream) {
    if (!w || !x_f32 || !out || !scratch || rows <= 0 || cols <= 0 || n_tokens <= 0 || n_groups <= 0) return false;
    const int cc = stq_fp16::device_cc_cached(-1);
    const DenseTcBackend backend = select_backend(role, layer, weight_type, rows, cols, n_tokens, cc, reproducible);
    if (backend == DenseTcBackend::None) return false;

    if (backend == DenseTcBackend::Mxfp8CublasLt) {
        if (mxfp8_transient_gemm_grouped(w, x_f32, out, rows, cols, n_tokens, n_groups, ld_dst, scratch, scratch_bytes,
                                         stream)) {
            return true;
        }
        // Fallback if cuBLASLt MXFP8 heuristic was unavailable or scratch was smaller than one slab:
        // try exact block-32 Q8_0 x Q8_1 TC if alignment/role allow.
        if (!role_allows_q8_tc(role) || n_tokens < kMinTokensQ8Mma || (rows % 64) != 0 || (cols % 256) != 0) {
            return false;
        }
    }

    const int total_cols = n_tokens * n_groups;
    const size_t row_q8_bytes = kernels::native_q8_1_bytes(cols, 1);
    const size_t q8_need = (size_t) total_cols * row_q8_bytes;
    if (q8_need > scratch_bytes || (((uintptr_t) w & 15u) != 0) || (((uintptr_t) scratch & 15u) != 0)) return false;
    // native_quantize_q8_1 enforces 1 <= ncols <= 320; columns quantize independently into contiguous Q8_1 rows.
    constexpr int kMaxQuantCols = 320;
    auto* const q8_dst = static_cast<uint8_t*>(scratch);
    for (int c0 = 0; c0 < total_cols; c0 += kMaxQuantCols) {
        const int nc = (total_cols - c0) < kMaxQuantCols ? (total_cols - c0) : kMaxQuantCols;
        kernels::native_quantize_q8_1(x_f32 + (size_t) c0 * (size_t) cols, q8_dst + (size_t) c0 * row_q8_bytes, cols,
                                      nc, stream);
    }
    return q8_block32_gemm_grouped(w, scratch, out, rows, cols, n_tokens, n_groups, ld_dst, stream);
}

}  // namespace basalt::prefill::dense_tc
