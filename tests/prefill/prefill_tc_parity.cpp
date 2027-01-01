// tests/prefill/prefill_tc_parity.cpp - GPU parity and side-by-side A/B microbench for:
// 1. STQ/EXL3 FP16-acc prefill: row-scaled CUBLAS_COMPUTE_16F + fused inverse-scale clamped SwiGLU + FP16->FP32 down
//    rescale vs CUBLAS_COMPUTE_32F and CPU FP64, plus token-position invariance and A/B throughput comparison.
// 2. Dense prefill Tensor Cores (sm_120+): transient-slab zero-VRAM Q8_0->MXFP8 (VEC32_UE8M0) cuBLASLt (single
//    non-128 T, large T=1024, and grouped wo_a) vs CPU FP64 and prefill::mmq, plus A/B throughput comparison.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/dense_tc_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/stq_fp16_gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace sf16 = basalt::prefill::stq_fp16;
namespace dtc = basalt::prefill::dense_tc;
namespace mmq = basalt::prefill::mmq;

namespace {

int g_fail = 0;
void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (count > 0) ck(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    }
    explicit DevBuf(const std::vector<T>& h) : DevBuf(h.size()) {
        if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    std::vector<T> down() const {
        std::vector<T> out(n);
        if (n > 0) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return out;
    }
};

struct Err {
    double max_abs = 0.0;
    double rms_rel = 0.0;
};

template <class RefT>
Err compare(const std::vector<float>& got, const std::vector<RefT>& ref) {
    Err e;
    double sq_err = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        sq_err += d * d;
        sq_ref += (double) ref[i] * (double) ref[i];
    }
    e.rms_rel = sq_ref > 0.0 ? std::sqrt(sq_err / sq_ref) : e.max_abs;
    return e;
}

std::vector<float> randn(size_t n, uint32_t seed, float sd) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

std::vector<uint16_t> to_f16_bits(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __half_as_ushort(__float2half_rn(v[i]));
    return out;
}

std::vector<uint8_t> make_q8_0(const std::vector<float>& src, int rows, int cols) {
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols);
    std::vector<uint8_t> out((size_t) rows * rb);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (int r = 0; r < rows; ++r) tr->from_float_ref(src.data() + (size_t) r * cols, out.data() + (size_t) r * rb, cols);
    return out;
}

std::vector<float> deq_q8_0(const std::vector<uint8_t>& w, int rows, int cols) {
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols);
    std::vector<float> out((size_t) rows * cols);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (int r = 0; r < rows; ++r) tr->to_float(w.data() + (size_t) r * rb, out.data() + (size_t) r * cols, cols);
    return out;
}

template <class Fn>
double bench_us(Fn&& fn, cudaStream_t st, int iters = 20) {
    for (int i = 0; i < 3; ++i) fn();
    ck(cudaStreamSynchronize(st), "warmup");
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "ev a");
    ck(cudaEventCreate(&b), "ev b");
    ck(cudaEventRecord(a, st), "rec a");
    for (int i = 0; i < iters; ++i) fn();
    ck(cudaEventRecord(b, st), "rec b");
    ck(cudaEventSynchronize(b), "sync b");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double) ms * 1000.0 / (double) iters;
}

void test_stq_fp16_path(cudaStream_t st) {
    constexpr int H = 5120, FF = 2304, T = 256;
    constexpr float kLimit = 10.0f;
    const int exp_rows[4] = {28, 64, 96, 140};
    const int total_rows = 28 + 64 + 96 + 140;

    std::vector<float> x = randn((size_t) T * H, 101, 1.0f);
    for (int t = 0; t < T; ++t) x[(size_t) t * H + (t % H)] = (t & 1) ? 180.0f : -210.0f;

    std::vector<uint16_t> w_gu_h[4], w_dn_h[4];
    for (int j = 0; j < 4; ++j) {
        w_gu_h[j] = to_f16_bits(randn((size_t) 2 * FF * H, 200u + (uint32_t) j, 0.04f));
        w_dn_h[j] = to_f16_bits(randn((size_t) H * FF, 300u + (uint32_t) j, 0.04f));
    }
    std::vector<int32_t> tok((size_t) total_rows);
    for (int i = 0; i < total_rows; ++i) tok[(size_t) i] = (i * 37 + 5) % T;

    DevBuf<float> dx(x);
    DevBuf<uint16_t> dx_f16((size_t) T * H), d_x_gathered((size_t) total_rows * H), dh_f16((size_t) total_rows * FF),
        dgu_f16((size_t) total_rows * std::max(2 * FF, H));
    DevBuf<float> dx_scale(T), d_row_scale(total_rows), dh_scale(total_rows), dgu_f32((size_t) total_rows * 2 * FF);
    DevBuf<float> dout_ref((size_t) total_rows * H), dout_a((size_t) total_rows * H);
    DevBuf<int32_t> dtok(tok);
    DevBuf<uint16_t> dw_gu0(w_gu_h[0]), dw_gu1(w_gu_h[1]), dw_gu2(w_gu_h[2]), dw_gu3(w_gu_h[3]);
    DevBuf<uint16_t> dw_dn0(w_dn_h[0]), dw_dn1(w_dn_h[1]), dw_dn2(w_dn_h[2]), dw_dn3(w_dn_h[3]);
    const uint16_t* w_gu_p[4] = {dw_gu0.p, dw_gu1.p, dw_gu2.p, dw_gu3.p};
    const uint16_t* w_dn_p[4] = {dw_dn0.p, dw_dn1.p, dw_dn2.p, dw_dn3.p};

    cublasHandle_t blas = nullptr;
    expect(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    expect(cublasSetStream(blas, st) == CUBLAS_STATUS_SUCCESS, "cublasSetStream");

    const float one = 1.0f, zero = 0.0f;
    const uint16_t h_one = 0x3c00u, h_zero = 0x0000u;
    sf16::cast_f32_to_f16_rowscaled(dx.p, dx_f16.p, dx_scale.p, T, H, st);
    const std::vector<uint16_t> x_unscaled_h = to_f16_bits(x);

    // Reference 1: CUBLAS_COMPUTE_32F
    int off = 0;
    for (int j = 0; j < 4; ++j) {
        const int nr = exp_rows[j];
        std::vector<uint16_t> g_h((size_t) nr * H);
        for (int r = 0; r < nr; ++r)
            std::memcpy(&g_h[(size_t) r * H], &x_unscaled_h[(size_t) tok[(size_t) (off + r)] * H], (size_t) H * 2);
        DevBuf<uint16_t> dg(g_h);
        expect(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, nr, H, &one, w_gu_p[j], CUDA_R_16F, H, dg.p,
                            CUDA_R_16F, H, &zero, dgu_f32.p, CUDA_R_32F, 2 * FF, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
               "ref gu");
        ck(cudaStreamSynchronize(st), "ref gu sync");
        const std::vector<float> gu_host = dgu_f32.down();
        std::vector<uint16_t> h_host((size_t) nr * FF);
        for (int r = 0; r < nr; ++r) {
            for (int k = 0; k < FF; ++k) {
                float g = std::min(gu_host[(size_t) r * 2 * FF + 2 * k], kLimit);
                float u = std::clamp(gu_host[(size_t) r * 2 * FF + 2 * k + 1], -kLimit, kLimit);
                h_host[(size_t) r * FF + k] = __half_as_ushort(__float2half_rn(g / (1.0f + std::exp(-g)) * u));
            }
        }
        DevBuf<uint16_t> dh_ref(h_host);
        expect(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, H, nr, FF, &one, w_dn_p[j], CUDA_R_16F, FF, dh_ref.p,
                            CUDA_R_16F, FF, &zero, dout_ref.p + (size_t) off * H, CUDA_R_32F, H, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
               "ref dn");
        off += nr;
    }

    // Reference 2: CPU FP64 for row 0 of expert 0 (first 64 output channels)
    std::vector<double> cpu_h(FF), cpu_out(64);
    const int tok0 = tok[0];
    for (int k = 0; k < FF; ++k) {
        double g = 0.0, u = 0.0;
        for (int c = 0; c < H; ++c) {
            const double xv = (double) x[(size_t) tok0 * H + c];
            g += (double) __half2float(__ushort_as_half(w_gu_h[0][(size_t) (2 * k) * H + c])) * xv;
            u += (double) __half2float(__ushort_as_half(w_gu_h[0][(size_t) (2 * k + 1) * H + c])) * xv;
        }
        g = std::min(g, (double) kLimit);
        u = std::clamp(u, -(double) kLimit, (double) kLimit);
        cpu_h[(size_t) k] = g / (1.0 + std::exp(-g)) * u;
    }
    for (int r = 0; r < 64; ++r) {
        double s = 0.0;
        for (int k = 0; k < FF; ++k)
            s += (double) __half2float(__ushort_as_half(w_dn_h[0][(size_t) r * FF + k])) * cpu_h[(size_t) k];
        cpu_out[(size_t) r] = s;
    }

    // Row-scaled CUBLAS_COMPUTE_16F path
    auto run_f16_path = [&] {
        int o = 0;
        for (int j = 0; j < 4; ++j) {
            const int nr = exp_rows[j];
            sf16::gather_f16_with_scales(dx_f16.p, dx_scale.p, dtok.p + o, d_x_gathered.p, d_row_scale.p, nr, H, st);
            expect(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, nr, H, &h_one, w_gu_p[j], CUDA_R_16F, H,
                                d_x_gathered.p, CUDA_R_16F, H, &h_zero, dgu_f16.p, CUDA_R_16F, 2 * FF,
                                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                   "f16 gu");
            sf16::swiglu_interleaved_clamped_f16_rowscaled(dgu_f16.p, d_row_scale.p, dh_f16.p, dh_scale.p, nr, FF,
                                                           kLimit, st);
            expect(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, H, nr, FF, &h_one, w_dn_p[j], CUDA_R_16F, FF, dh_f16.p,
                                CUDA_R_16F, FF, &h_zero, dgu_f16.p, CUDA_R_16F, H, CUBLAS_COMPUTE_16F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                   "f16 dn");
            sf16::rescale_f16_to_f32(dgu_f16.p, dh_scale.p, dout_a.p + (size_t) o * H, nr, H, st);
            o += nr;
        }
    };
    run_f16_path();
    ck(cudaStreamSynchronize(st), "stq f16 sync");

    const std::vector<float> ref_h = dout_ref.down(), got_a = dout_a.down();
    const Err ea = compare(got_a, ref_h);
    const Err ea_cpu = compare(std::vector<float>(got_a.begin(), got_a.begin() + 64), cpu_out);
    std::printf("STQ CublasF16RowScaled vs F32 ref: rel RMS %.3e max abs %.3e; vs FP64: rel RMS %.3e\n", ea.rms_rel,
                ea.max_abs, ea_cpu.rms_rel);
    expect(ea.rms_rel < 5e-3 && ea_cpu.rms_rel < 5e-3, "STQ CublasF16RowScaled rel RMS < 5e-3");

    // Verify gather_f16_unscale round-trip matches direct FP16 quantization closely
    {
        DevBuf<uint16_t> d_unsc((size_t) exp_rows[0] * H);
        sf16::gather_f16_unscale(dx_f16.p, dx_scale.p, dtok.p, d_unsc.p, exp_rows[0], H, st);
        ck(cudaStreamSynchronize(st), "unscale sync");
        const std::vector<uint16_t> u_h = d_unsc.down();
        std::vector<float> got_u((size_t) exp_rows[0] * H), ref_u((size_t) exp_rows[0] * H);
        for (int r = 0; r < exp_rows[0]; ++r) {
            const int tr = tok[(size_t) r];
            for (int c = 0; c < H; ++c) {
                got_u[(size_t) r * H + c] = __half2float(__ushort_as_half(u_h[(size_t) r * H + c]));
                ref_u[(size_t) r * H + c] = __half2float(__ushort_as_half(x_unscaled_h[(size_t) tr * H + c]));
            }
        }
        const Err eu = compare(got_u, ref_u);
        std::printf("  gather_f16_unscale round-trip vs direct FP16: rel RMS %.3e\n", eu.rms_rel);
        expect(eu.rms_rel < 1e-3, "gather_f16_unscale round-trip < 1e-3");
    }

    // Side-by-side A/B microbench: CUBLAS_COMPUTE_32F baseline vs row-scaled CUBLAS_COMPUTE_16F
    auto run_f32_gemms = [&] {
        int o = 0;
        for (int j = 0; j < 4; ++j) {
            const int nr = exp_rows[j];
            sf16::gather_f16_with_scales(dx_f16.p, dx_scale.p, dtok.p + o, d_x_gathered.p, d_row_scale.p, nr, H, st);
            cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, nr, H, &one, w_gu_p[j], CUDA_R_16F, H, d_x_gathered.p,
                         CUDA_R_16F, H, &zero, dgu_f32.p, CUDA_R_32F, 2 * FF, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, H, nr, FF, &one, w_dn_p[j], CUDA_R_16F, FF, dh_f16.p,
                         CUDA_R_16F, FF, &zero, dout_ref.p + (size_t) o * H, CUDA_R_32F, H, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            o += nr;
        }
    };
    const double flops = 2.0 * (double) total_rows * (2.0 * FF * H + (double) H * FF);
    const double us_f32 = bench_us(run_f32_gemms, st);
    const double us_f16 = bench_us(run_f16_path, st);
    std::printf("  STQ F32 baseline  (4 experts, %d rows): %.1f us (%.1f TFLOP/s)\n", total_rows, us_f32,
                flops / (us_f32 * 1e6));
    std::printf("  STQ F16 rowscaled (4 experts, %d rows): %.1f us (%.1f TFLOP/s, %.2fx vs F32)\n", total_rows, us_f16,
                flops / (us_f16 * 1e6), us_f32 / us_f16);
    cublasDestroy(blas);
}

void test_dense_tc_mxfp8(cudaStream_t st, int cc) {
    if (cc < 120) {
        expect(dtc::select_backend(dtc::ProjRole::WqB, 1, dtc::kGgmlTypeQ8_0, 32768, 1280, 128, cc, false) ==
                   dtc::DenseTcBackend::None,
               "sm_<120 stays on prefill::mmq");
        std::printf("dense_tc MXFP8: skipped on sm_%d (requires sm_120+; sm_%d stays on prefill::mmq)\n", cc, cc);
        return;
    }

    // 1. Single projection (shexp_gate geometry: 2304 x 5120, non-128 T=130) + A/B vs prefill::mmq
    {
        constexpr int R = 2304, C = 5120, T = 130;
        const std::vector<float> wf_src = randn((size_t) R * C, 401, 0.05f);
        const std::vector<uint8_t> wq = make_q8_0(wf_src, R, C);
        const std::vector<float> wf = deq_q8_0(wq, R, C);
        const std::vector<float> x = randn((size_t) T * C, 402, 1.0f);

        DevBuf<uint8_t> dw(wq);
        DevBuf<float> dx(x), dout_mmq((size_t) T * R), dout_mx((size_t) T * R);
        const size_t scr_bytes = 32ull << 20;
        DevBuf<uint8_t> dscr(scr_bytes);

        // Baseline: prefill::mmq on the same Q8_0 weights
        DevBuf<uint8_t> xq_mmq(mmq::q8_bytes(T, C));
        std::vector<int32_t> ih((size_t) T);
        for (int i = 0; i < T; ++i) ih[(size_t) i] = i;
        DevBuf<int32_t> ident(ih), bnd(std::vector<int32_t>{0, T});
        mmq::Context ctx;
        mmq::load(GGML_TYPE_Q8_0, R);
        auto run_mmq = [&] {
            mmq::quantize(dx.p, nullptr, xq_mmq.p, GGML_TYPE_Q8_0, C, C, T, st);
            mmq::Product mp;
            mp.w = dw.p;
            mp.type = GGML_TYPE_Q8_0;
            mp.w_rows = R;
            mp.w_cols = C;
            mp.expert_bytes = mmq::matrix_bytes(GGML_TYPE_Q8_0, R, C);
            mp.n = 1;
            mp.xq = xq_mmq.p;
            mp.bounds = bnd.p;
            mp.ids = ident.p;
            mp.total_rows = T;
            mp.max_rows = T;
            mp.dst = dout_mmq.p;
            mp.ld_dst = R;
            ctx.run(mp, st);
        };
        run_mmq();
        const bool ok_mx = dtc::mxfp8_transient_gemm(dw.p, dx.p, dout_mx.p, R, C, T, dscr.p, scr_bytes, st);
        ck(cudaStreamSynchronize(st), "mxfp8 sync");
        expect(ok_mx, "mxfp8_transient_gemm succeeds on sm_120+");
        if (ok_mx) {
            const std::vector<float> got_mx = dout_mx.down(), got_mmq = dout_mmq.down();
            std::vector<double> ref(8 * 64);
            std::vector<float> got_mx_sub;
            for (int t = 0; t < 8; ++t) {
                for (int r = 0; r < 64; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < C; ++k) s += (double) wf[(size_t) r * C + k] * (double) x[(size_t) t * C + k];
                    ref[(size_t) t * 64 + r] = s;
                    got_mx_sub.push_back(got_mx[(size_t) t * R + r]);
                }
            }
            const Err em = compare(got_mx_sub, ref);
            const Err em_mmq = compare(got_mx, got_mmq);
            std::printf("dense_tc Mxfp8CublasLt (%dx%d T=%d) vs FP64: rel RMS %.3e; vs MMQ: rel RMS %.3e\n", R, C, T,
                        em.rms_rel, em_mmq.rms_rel);
            expect(em.rms_rel < 3e-2 && em_mmq.rms_rel < 3e-2, "Mxfp8CublasLt matches FP64 and MMQ within MXFP8 error");

            const double flops = 2.0 * (double) T * (double) R * (double) C;
            const double us_mmq = bench_us(run_mmq, st);
            const double us_mx = bench_us(
                [&] { dtc::mxfp8_transient_gemm(dw.p, dx.p, dout_mx.p, R, C, T, dscr.p, scr_bytes, st); }, st);
            std::printf("  MMQ baseline   (%dx%d T=%d): %.1f us (%.1f TFLOP/s)\n", R, C, T, us_mmq,
                        flops / (us_mmq * 1e6));
            std::printf("  Mxfp8CublasLt  (%dx%d T=%d): %.1f us (%.1f TFLOP/s, %.2fx vs MMQ)\n", R, C, T, us_mx,
                        flops / (us_mx * 1e6), us_mmq / us_mx);
        }
    }

    // 2. Grouped block-diagonal projection (wo_a geometry: 8 groups x 1024 x 4096, T=73)
    {
        constexpr int G = 8, R = 1024, C = 4096, T = 73;
        const std::vector<float> wf_src = randn((size_t) G * R * C, 501, 0.04f);
        const std::vector<uint8_t> wq = make_q8_0(wf_src, G * R, C);
        const std::vector<float> wf = deq_q8_0(wq, G * R, C);
        const std::vector<float> x = randn((size_t) T * G * C, 502, 1.0f);

        DevBuf<uint8_t> dw(wq);
        DevBuf<float> dx(x), dout_mx((size_t) T * G * R);
        const size_t scr_bytes = 32ull << 20;
        DevBuf<uint8_t> dscr(scr_bytes);
        expect(dtc::try_dense_tc_grouped(dtc::ProjRole::WoA, 1, dw.p, dtc::kGgmlTypeQ8_0, dx.p, dout_mx.p, R, C, T, G,
                                         G * R, /*reproducible=*/false, dscr.p, scr_bytes, st),
               "try_dense_tc_grouped wo_a MXFP8");
        ck(cudaStreamSynchronize(st), "wo_a mxfp8 sync");
        const std::vector<float> got_mx = dout_mx.down();
        std::vector<double> ref;
        std::vector<float> sub_mx;
        for (int t = 0; t < 4; ++t) {
            for (int g = 0; g < G; ++g) {
                for (int r = 0; r < 16; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < C; ++k) {
                        s += (double) wf[((size_t) g * R + r) * C + k] * (double) x[((size_t) t * G + g) * C + k];
                    }
                    ref.push_back(s);
                    sub_mx.push_back(got_mx[(size_t) t * G * R + (size_t) g * R + r]);
                }
            }
        }
        const Err emg = compare(sub_mx, ref);
        std::printf("dense_tc wo_a MXFP8 grouped (8x%dx%d T=%d) vs FP64: rel RMS %.3e\n", R, C, T, emg.rms_rel);
        expect(emg.rms_rel < 3e-2, "wo_a MXFP8 grouped matches FP64");
    }

    // 3. Large-T single projection (wq_b-like K=1280, T=1024)
    {
        constexpr int R = 512, C = 1280, T = 1024;
        const std::vector<float> wf_src = randn((size_t) R * C, 601, 0.04f);
        const std::vector<uint8_t> wq = make_q8_0(wf_src, R, C);
        const std::vector<float> wf = deq_q8_0(wq, R, C);
        const std::vector<float> x = randn((size_t) T * C, 602, 1.0f);

        DevBuf<uint8_t> dw(wq);
        DevBuf<float> dx(x), dout_mx((size_t) T * R);
        const size_t scr_bytes = 8ull << 20;
        DevBuf<uint8_t> dscr(scr_bytes);
        expect(dtc::try_dense_tc(dtc::ProjRole::WqB, 1, dw.p, dtc::kGgmlTypeQ8_0, dx.p, dout_mx.p, R, C, T,
                                 /*reproducible=*/false, dscr.p, scr_bytes, st),
               "try_dense_tc wq_b MXFP8 T=1024");
        ck(cudaStreamSynchronize(st), "wq_b mxfp8 T=1024 sync");
        const std::vector<float> got_mx = dout_mx.down();
        std::vector<double> ref;
        std::vector<float> sub_mx;
        for (int t : {0, 319, 320, 640, 1023}) {
            for (int r = 0; r < 32; ++r) {
                double s = 0.0;
                for (int k = 0; k < C; ++k) s += (double) wf[(size_t) r * C + k] * (double) x[(size_t) t * C + k];
                ref.push_back(s);
                sub_mx.push_back(got_mx[(size_t) t * R + r]);
            }
        }
        const Err elg = compare(sub_mx, ref);
        std::printf("dense_tc wq_b MXFP8 (%dx%d T=%d) vs FP64: rel RMS %.3e\n", R, C, T, elg.rms_rel);
        expect(elg.rms_rel < 3e-2, "wq_b MXFP8 T=1024 matches FP64");
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("prefill_tc_parity: skipped (no CUDA device)\n");
        return 77;
    }
    const int cc = sf16::device_cc_cached(0);
    if (cc < 80) {
        std::printf("prefill_tc_parity: skipped (requires sm_80+, got sm_%d)\n", cc);
        return 77;
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream create");
    test_stq_fp16_path(st);
    test_dense_tc_mxfp8(st, cc);
    cudaStreamDestroy(st);
    std::printf(g_fail ? "FAILED (%d failures)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
