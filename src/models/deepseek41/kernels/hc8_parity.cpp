// src/models/deepseek41/kernels/hc8_parity.cpp - GPU parity & microbench for repacked hc8 hyper-connection mixes
// (`hc_mixes_hc8`, `hc_mixes_hc8_prompt`, `hc8_repack_q8_0`, `hc8_repack_q8_0_inplace`) and fused
// `hc_post_pre_rms_norm` at DeepSeek-V4.1 geometry (D = 5120, FLAT = 20480, 24 mixes).
#include "basalt/core/loader.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace dstest;
using namespace basalt::models::deepseek41;

namespace {

constexpr int D = 5120;
constexpr int FLAT = 4 * D;
constexpr size_t kElems = (size_t) kHcCoef * FLAT;

std::vector<double> ref_coef(const float* x, const std::vector<float>& fn, const std::vector<float>& scale,
                             const std::vector<float>& base, const HcArgs& a) {
    double ss = 0.0;
    for (int i = 0; i < FLAT; ++i) ss += (double) x[i] * (double) x[i];
    const double rs = 1.0 / std::sqrt(ss / (double) FLAT + a.rms_eps);
    double mix[24];
    for (int m = 0; m < 24; ++m) {
        double acc = 0.0;
        for (int i = 0; i < FLAT; ++i) acc += (double) fn[(size_t) m * FLAT + i] * (double) x[i];
        mix[m] = acc * rs;
    }
    auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    std::vector<double> c(24);
    for (int i = 0; i < 4; ++i) {
        c[i] = sig(mix[i] * scale[0] + base[i]) + a.hc_eps;
        c[4 + i] = 2.0 * sig(mix[4 + i] * scale[1] + base[4 + i]);
    }
    double m4[4][4];
    for (int s = 0; s < 4; ++s) {
        double mx = -1e300, sum = 0.0;
        for (int d = 0; d < 4; ++d) {
            m4[s][d] = mix[8 + s * 4 + d] * scale[2] + base[8 + s * 4 + d];
            mx = std::max(mx, m4[s][d]);
        }
        for (int d = 0; d < 4; ++d) {
            m4[s][d] = std::exp(m4[s][d] - mx);
            sum += m4[s][d];
        }
        for (int d = 0; d < 4; ++d) m4[s][d] = m4[s][d] / sum + a.hc_eps;
    }
    auto cols = [&] {
        for (int d = 0; d < 4; ++d) {
            double sum = 0.0;
            for (int s = 0; s < 4; ++s) sum += m4[s][d];
            for (int s = 0; s < 4; ++s) m4[s][d] /= sum + a.hc_eps;
        }
    };
    auto rows = [&] {
        for (int s = 0; s < 4; ++s) {
            double sum = 0.0;
            for (int d = 0; d < 4; ++d) sum += m4[s][d];
            for (int d = 0; d < 4; ++d) m4[s][d] /= sum + a.hc_eps;
        }
    };
    cols();
    for (int it = 1; it < a.sinkhorn_iters; ++it) {
        rows();
        cols();
    }
    for (int s = 0; s < 4; ++s)
        for (int d = 0; d < 4; ++d) c[8 + s * 4 + d] = m4[s][d];
    return c;
}

std::vector<float> dequant_hc8(const std::vector<uint8_t>& hc8) {
    std::vector<float> out(kElems);
    for (size_t b = 0; b < kElems / 32; ++b) {
        uint16_t dh = 0;
        std::memcpy(&dh, hc8.data() + kElems + b * 2, 2);
        const float d = basalt::kernels::f32_from_f16(dh);
        for (int i = 0; i < 32; ++i) out[b * 32 + (size_t) i] = (float) (int8_t) hc8[b * 32 + (size_t) i] * d;
    }
    return out;
}

std::vector<float> run_hc8(const Dev<uint8_t>& dfn, const Dev<float>& dsc, const Dev<float>& dbs,
                           const std::vector<float>& x, int T, const HcArgs& a) {
    Dev<float> dx(x), ws(hc_mixes_workspace_floats(T)), coef((size_t) T * kHcCoef);
    check(cudaMemset(ws.p, 0, basalt::kernels::kHc8CounterBytes), "hc8 ws zero");
    hc_mixes_hc8(dx.p, dfn.p, dsc.p, dbs.p, T, a, ws.p, coef.p, nullptr);
    return coef.down();
}

}  // namespace

int main() {
    Verdict v;
    HcArgs a;

    const auto fn_f32 = randn(kElems, 11, 0.01f);
    const std::vector<float> scale = {0.4f, 0.3f, 0.5f};
    const auto base = randn(24, 12, 0.5f);
    const auto norm_w = randn(D, 15, 0.2f, 1.0f);

    // 1. Repack parity: CPU quantize_f32_q8_0 + GPU hc8_repack_q8_0_inplace == CPU quantize_f32_hc8 (bitwise)
    const size_t n_blocks = kElems / 32;
    std::vector<uint8_t> q8_h(n_blocks * 34), hc8_cpu(hc8_matrix_bytes(kElems));
    basalt::core::quantize_f32_q8_0(fn_f32.data(), kElems, q8_h.data());
    basalt::core::quantize_f32_hc8(fn_f32.data(), kElems, hc8_cpu.data());
    Dev<uint8_t> d_hc8(q8_h);
    {
        std::pair<void*, int64_t> item{d_hc8.p, (int64_t) n_blocks};
        std::string rerr;
        const bool ok = hc8_repack_q8_0_inplace(&item, 1, rerr);
        v.expect(ok, "hc8_repack_q8_0_inplace");
        const auto got = d_hc8.down();
        const bool exact = std::memcmp(got.data(), hc8_cpu.data(), hc8_cpu.size()) == 0;
        std::printf("hc8_repack_q8_0_inplace vs CPU quantize_f32_hc8: %s\n", exact ? "bitwise identical" : "DIFFERS");
        v.expect(exact, "hc8 repack bitwise match");
    }

    const auto fn_dq = dequant_hc8(hc8_cpu);
    Dev<float> d_fn_f32(fn_f32), d_sc(scale), d_bs(base), d_nw(norm_w);

    // 2. Accuracy vs double dequantized-hc8 reference AND vs original FP32 hc_mixes across decode + prompt widths
    const int Tbig = 520;
    const auto x_h = randn((size_t) Tbig * FLAT, 13, 1.5f);
    const auto f_h = randn((size_t) Tbig * D, 14, 1.0f);
    const auto coef_big = run_hc8(d_hc8, d_sc, d_bs, x_h, Tbig, a);

    double err_vs_dq64 = 0.0, err_vs_f32 = 0.0, sq_vs_f32 = 0.0, col_dev = 0.0;
    size_t n_checked = 0;
    for (int t : {0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 255, 511, 519}) {
        const auto rdq = ref_coef(&x_h[(size_t) t * FLAT], fn_dq, scale, base, a);
        const auto rf32 = ref_coef(&x_h[(size_t) t * FLAT], fn_f32, scale, base, a);
        for (int i = 0; i < 24; ++i) {
            err_vs_dq64 = std::max(err_vs_dq64, std::fabs((double) coef_big[(size_t) t * 24 + i] - rdq[i]));
            const double df = std::fabs((double) coef_big[(size_t) t * 24 + i] - rf32[i]);
            err_vs_f32 = std::max(err_vs_f32, df);
            sq_vs_f32 += df * df;
            ++n_checked;
        }
        for (int d = 0; d < 4; ++d) {
            double s = 0.0;
            for (int sr = 0; sr < 4; ++sr) s += coef_big[(size_t) t * 24 + 8 + sr * 4 + d];
            col_dev = std::max(col_dev, std::fabs(s - 1.0));
        }
    }
    const double rms_vs_f32 = std::sqrt(sq_vs_f32 / (double) n_checked);
    std::printf("hc_mixes_hc8 T=%d: max abs vs dq-fp64 %.3g (col sum dev %.3g), vs f32-fp64 max %.3g rms %.3g\n",
                Tbig, err_vs_dq64, col_dev, err_vs_f32, rms_vs_f32);
    v.expect(err_vs_dq64 < 2e-5, "hc_mixes_hc8 error vs dequantized fp64");
    v.expect(err_vs_f32 < 3.5e-3 && rms_vs_f32 < 1e-3, "hc_mixes_hc8 error vs original fp32");

    // 3. Bitwise width & position independence across ALL decode (1..64), chunked (65..127), and prompt (128..520) sizes
    bool width_indep = true;
    for (int T : {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 48, 63, 64, 65, 71, 127, 128, 129, 256, 512, 513}) {
        for (int start : {0, 1, 3, 5}) {
            if (start + T > Tbig) continue;
            std::vector<float> xs(x_h.begin() + (size_t) start * FLAT, x_h.begin() + (size_t) (start + T) * FLAT);
            const auto c = run_hc8(d_hc8, d_sc, d_bs, xs, T, a);
            if (std::memcmp(c.data(), &coef_big[(size_t) start * 24], (size_t) T * 24 * 4) != 0) {
                std::printf("DIFFERS at T=%d start=%d\n", T, start);
                width_indep = false;
            }
        }
    }
    std::printf("hc_mixes_hc8 width/position independence (T=1..513): %s\n",
                width_indep ? "bitwise identical" : "DIFFERS");
    v.expect(width_indep, "hc_mixes_hc8 width/position independence");

    // 4. Fused hc_post_pre_rms_norm vs unfused hc_post + hc_pre_rms_norm (bitwise identical, plus null x_out/cur)
    bool fused_exact = true;
    for (int T : {1, 2, 6, 16, 48, 64}) {
        for (int start : {0, 3}) {
            std::vector<float> xs(x_h.begin() + (size_t) start * FLAT, x_h.begin() + (size_t) (start + T) * FLAT);
            std::vector<float> fs(f_h.begin() + (size_t) start * D, f_h.begin() + (size_t) (start + T) * D);
            std::vector<float> cs(coef_big.begin() + (size_t) start * 24, coef_big.begin() + (size_t) (start + T) * 24);
            Dev<float> dx(xs), df(fs), dc(cs);
            Dev<float> xo_ref((size_t) T * FLAT), cur_ref((size_t) T * D), nrm_ref((size_t) T * D);
            Dev<float> xo_fus((size_t) T * FLAT), cur_fus((size_t) T * D), nrm_fus((size_t) T * D), nrm_head((size_t) T * D);
            hc_post(df.p, dx.p, dc.p, kHcCoef, T, D, xo_ref.p, nullptr);
            hc_pre_rms_norm(xo_ref.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, cur_ref.p, nrm_ref.p, nullptr);
            hc_post_pre_rms_norm(df.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, xo_fus.p, cur_fus.p, nrm_fus.p, nullptr);
            hc_post_pre_rms_norm(df.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, nullptr, nullptr, nrm_head.p, nullptr);
            const auto xo0 = xo_ref.down(), xo1 = xo_fus.down();
            const auto c0 = cur_ref.down(), c1 = cur_fus.down();
            const auto n0 = nrm_ref.down(), n1 = nrm_fus.down(), n2 = nrm_head.down();
            if (std::memcmp(xo0.data(), xo1.data(), xo0.size() * 4) != 0 ||
                std::memcmp(c0.data(), c1.data(), c0.size() * 4) != 0 ||
                std::memcmp(n0.data(), n1.data(), n0.size() * 4) != 0 ||
                std::memcmp(n0.data(), n2.data(), n0.size() * 4) != 0) {
                fused_exact = false;
            }
        }
    }
    std::printf("hc_post_pre_rms_norm vs hc_post + hc_pre_rms_norm: %s\n",
                fused_exact ? "bitwise identical" : "DIFFERS");
    v.expect(fused_exact, "hc_post_pre_rms_norm bitwise identity");

    // 4b. hc_post_pre_rms_norm_fused (Q8_1 + out_copy + mapped out_host + deferred dev wsum) + rms_norm_rows_q8 + hc_pre_rms_norm_q8
    {
        bool sinks_exact = true;
        bool wsum_exact = true;
        bool pre_q8_exact = true;
        cudaStream_t st4b = nullptr;
        check(cudaStreamCreateWithFlags(&st4b, cudaStreamNonBlocking), "hc8 4b stream");
        float* h_stage = nullptr;
        float* d_stage = nullptr;
        check(cudaHostAlloc((void**) &h_stage, (size_t) 16 * D * sizeof(float),
                            cudaHostAllocPortable | cudaHostAllocMapped),
              "hc8 mapped stage");
        check(cudaHostGetDevicePointer((void**) &d_stage, h_stage, 0), "hc8 mapped dev ptr");
        const size_t q8_row = basalt::kernels::native_q8_1_bytes(D, 1);
        for (int T : {1, 2, 4, 6, 8, 16}) {
            std::vector<float> xs(x_h.begin(), x_h.begin() + (size_t) T * FLAT);
            std::vector<float> fs(f_h.begin(), f_h.begin() + (size_t) T * D);
            std::vector<float> cs(coef_big.begin(), coef_big.begin() + (size_t) T * 24);
            Dev<float> dx(xs), df(fs), dc(cs);
            Dev<float> xo_ref((size_t) T * FLAT), cur_ref((size_t) T * D), nrm_ref((size_t) T * D);
            Dev<float> xo_fus((size_t) T * FLAT), cur_fus((size_t) T * D), nrm_fus((size_t) T * D);
            Dev<float> copy_fus((size_t) T * D);
            Dev<uint8_t> q8_ref((size_t) T * q8_row), q8_fus((size_t) T * q8_row);
            hc_post_pre_rms_norm(df.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, xo_ref.p, cur_ref.p, nrm_ref.p,
                                 st4b);
            basalt::kernels::native_quantize_q8_1(nrm_ref.p, q8_ref.p, D, T, st4b);
            check(cudaStreamSynchronize(st4b), "hc8 q8 ref sync");
            std::fill(h_stage, h_stage + (size_t) T * D, -7.f);
            HcNormSinks sinks{q8_fus.p, copy_fus.p, d_stage};
            hc_post_pre_rms_norm_fused(df.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, xo_fus.p, cur_fus.p, nrm_fus.p,
                                       sinks, HcPostDevWsum{}, st4b);
            check(cudaStreamSynchronize(st4b), "hc8 fused sinks sync");
            const auto nr0 = nrm_ref.down(), nr1 = nrm_fus.down(), cp1 = copy_fus.down();
            const auto q0 = q8_ref.down(), q1 = q8_fus.down();
            const auto x0 = xo_ref.down(), x1 = xo_fus.down();
            if (std::memcmp(x0.data(), x1.data(), x0.size() * 4) != 0 ||
                std::memcmp(nr0.data(), nr1.data(), nr0.size() * 4) != 0 ||
                std::memcmp(nr0.data(), cp1.data(), nr0.size() * 4) != 0 ||
                std::memcmp(nr0.data(), h_stage, nr0.size() * 4) != 0 ||
                std::memcmp(q0.data(), q1.data(), q0.size()) != 0) {
                sinks_exact = false;
            }
            // Deferred wsum (both n_misses == 0 with dropped -1 entry and n_misses == 1 fallback reading f)
            constexpr int K = 6;
            const auto ex_rows_h = randn((size_t) T * K * D, 90 + T);
            const auto sh_h = randn((size_t) T * D, 190 + T);
            const auto w_h = randn((size_t) T * K, 290 + T, 0.3f, 0.25f);
            std::vector<int32_t> ids_h((size_t) T * K);
            for (int r = 0; r < T * K; ++r) ids_h[(size_t) r] = (r % 7 == 5) ? -1 : (r * 13) % 384;
            std::vector<float> f_wsum((size_t) T * D);
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < D; ++i) {
                    float s = 0.f;
                    for (int k = 0; k < K; ++k) {
                        const int r = t * K + k;
                        const float vr = ids_h[(size_t) r] >= 0 ? ex_rows_h[(size_t) r * D + i] : 0.f;
                        s = std::fma(w_h[(size_t) r], vr, s);
                    }
                    f_wsum[(size_t) t * D + i] = s + sh_h[(size_t) t * D + i];
                }
            }
            Dev<float> dex(ex_rows_h), dsh(sh_h), dw(w_h), df_ws(f_wsum);
            Dev<int32_t> dids(ids_h), dmiss0(std::vector<int32_t>{0}), dmiss1(std::vector<int32_t>{1});
            Dev<float> nrm_ws_ref((size_t) T * D), nrm_ws_got((size_t) T * D), nrm_miss_got((size_t) T * D);
            Dev<uint8_t> q8_ws_ref((size_t) T * q8_row), q8_ws_got((size_t) T * q8_row);
            hc_post_pre_rms_norm(df_ws.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, xo_ref.p, cur_ref.p, nrm_ws_ref.p,
                                 st4b);
            basalt::kernels::native_quantize_q8_1(nrm_ws_ref.p, q8_ws_ref.p, D, T, st4b);
            HcPostDevWsum ws0{dex.p, dw.p, dids.p, dmiss0.p, dsh.p, K};
            hc_post_pre_rms_norm_fused(df.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, xo_fus.p, cur_fus.p,
                                       nrm_ws_got.p, HcNormSinks{q8_ws_got.p, nullptr, nullptr}, ws0, st4b);
            HcPostDevWsum ws1{dex.p, dw.p, dids.p, dmiss1.p, dsh.p, K};
            hc_post_pre_rms_norm_fused(df.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, nullptr, nullptr,
                                       nrm_miss_got.p, HcNormSinks{}, ws1, st4b);
            check(cudaStreamSynchronize(st4b), "hc8 ws sync");
            const auto wn0 = nrm_ws_ref.down(), wn1 = nrm_ws_got.down(), mn1 = nrm_miss_got.down();
            const auto wq0 = q8_ws_ref.down(), wq1 = q8_ws_got.down();
            if (std::memcmp(wn0.data(), wn1.data(), wn0.size() * 4) != 0 ||
                std::memcmp(wq0.data(), wq1.data(), wq0.size()) != 0 ||
                std::memcmp(nr0.data(), mn1.data(), nr0.size() * 4) != 0) {
                wsum_exact = false;
            }
            // rms_norm_rows_q8 and hc_pre_rms_norm_q8
            Dev<float> rn_ref((size_t) T * D), rn_got((size_t) T * D), hp_ref((size_t) T * D), hp_got((size_t) T * D);
            Dev<uint8_t> rq_ref((size_t) T * q8_row), rq_got((size_t) T * q8_row), hq_ref((size_t) T * q8_row),
                hq_got((size_t) T * q8_row);
            rms_norm_rows(df.p, d_nw.p, T, D, 1e-20f, rn_ref.p, st4b);
            basalt::kernels::native_quantize_q8_1(rn_ref.p, rq_ref.p, D, T, st4b);
            rms_norm_rows_q8(df.p, d_nw.p, T, D, 1e-20f, rn_got.p, rq_got.p, st4b);
            hc_pre_rms_norm(dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, cur_ref.p, hp_ref.p, st4b);
            basalt::kernels::native_quantize_q8_1(hp_ref.p, hq_ref.p, D, T, st4b);
            hc_pre_rms_norm_q8(dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, cur_fus.p, hp_got.p, hq_got.p, st4b);
            check(cudaStreamSynchronize(st4b), "hc8 pre/rms q8 sync");
            const auto r0v = rn_ref.down(), r1v = rn_got.down();
            const auto rq0 = rq_ref.down(), rq1 = rq_got.down();
            const auto h0v = hp_ref.down(), h1v = hp_got.down();
            const auto hq0 = hq_ref.down(), hq1 = hq_got.down();
            if (std::memcmp(r0v.data(), r1v.data(), r0v.size() * 4) != 0 ||
                std::memcmp(rq0.data(), rq1.data(), rq0.size()) != 0 ||
                std::memcmp(h0v.data(), h1v.data(), h0v.size() * 4) != 0 ||
                std::memcmp(hq0.data(), hq1.data(), hq0.size()) != 0) {
                pre_q8_exact = false;
            }
        }
        cudaFreeHost(h_stage);
        cudaStreamDestroy(st4b);
        std::printf("hc_post_pre_rms_norm_fused sinks (Q8_1+copy+host): %s | deferred wsum: %s | pre/rms q8: %s\n",
                    sinks_exact ? "bitwise" : "DIFFERS", wsum_exact ? "bitwise" : "DIFFERS",
                    pre_q8_exact ? "bitwise" : "DIFFERS");
        v.expect(sinks_exact, "hc_post_pre_rms_norm_fused Q8_1+copy+host bitwise identity");
        v.expect(wsum_exact, "hc_post_pre_rms_norm_fused deferred wsum bitwise identity");
        v.expect(pre_q8_exact, "rms_norm_rows_q8 + hc_pre_rms_norm_q8 bitwise identity");
    }

    // 5. CUDA Graph capture + multi-replay with PdlScope(true) for hc_mixes_hc8 and hc_post_pre_rms_norm
    bool graph_ok = true;
    for (int Tg : {1, 6, 48}) {
        std::vector<float> xg(x_h.begin(), x_h.begin() + (size_t) Tg * FLAT);
        std::vector<float> fg(f_h.begin(), f_h.begin() + (size_t) Tg * D);
        Dev<float> dx(xg), df(fg), ws(hc_mixes_workspace_floats(Tg)), dc((size_t) Tg * kHcCoef);
        check(cudaMemset(ws.p, 0, basalt::kernels::kHc8CounterBytes), "hc8 graph ws zero");
        Dev<float> xo((size_t) Tg * FLAT), cur((size_t) Tg * D), nrm((size_t) Tg * D);
        Dev<float> xo_ref((size_t) Tg * FLAT), cur_ref((size_t) Tg * D), nrm_ref((size_t) Tg * D);
        hc_post_pre_rms_norm(df.p, dx.p, Dev<float>(std::vector<float>(coef_big.begin(), coef_big.begin() + (size_t) Tg * 24)).p,
                             kHcCoef, d_nw.p, Tg, D, 1e-20f, xo_ref.p, cur_ref.p, nrm_ref.p, nullptr);
        cudaStream_t st = nullptr;
        check(cudaStreamCreate(&st), "hc8 graph stream");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "hc8 cap begin");
        {
            basalt::kernels::PdlScope pdl(true, /*first_plain=*/true);
            hc_mixes_hc8(dx.p, d_hc8.p, d_sc.p, d_bs.p, Tg, a, ws.p, dc.p, st);
            hc_post_pre_rms_norm(df.p, dx.p, dc.p, kHcCoef, d_nw.p, Tg, D, 1e-20f, xo.p, cur.p, nrm.p, st);
        }
        check(cudaStreamEndCapture(st, &g), "hc8 cap end");
        check(cudaGraphInstantiateWithFlags(&ge, g, 0), "hc8 inst");
        cudaGraphDestroy(g);
        for (int rep = 0; rep < 3; ++rep) {
            check(cudaGraphLaunch(ge, st), "hc8 graph launch");
            check(cudaStreamSynchronize(st), "hc8 graph sync");
            const auto cg = dc.down();
            const auto ng = nrm.down(), nr = nrm_ref.down();
            if (std::memcmp(cg.data(), coef_big.data(), (size_t) Tg * 24 * 4) != 0 ||
                std::memcmp(ng.data(), nr.data(), ng.size() * 4) != 0) {
                graph_ok = false;
            }
        }
        cudaGraphExecDestroy(ge);
        cudaStreamDestroy(st);
    }
    std::printf("CUDA graph + PDL multi-replay (T=1,6,48): %s\n", graph_ok ? "bitwise identical" : "DIFFERS");
    v.expect(graph_ok, "hc8 + hc_post_pre_rms_norm graph capture + PDL");

    // 6. Microbench: hc_mixes_hc8 vs hc_mixes (F32), and hc_post_pre_rms_norm vs hc_post + hc_pre_rms_norm
    for (int T : {1, 4, 6, 16, 32, 48, 64, 256, 512}) {
        std::vector<float> xs(x_h.begin(), x_h.begin() + (size_t) T * FLAT);
        std::vector<float> fs(f_h.begin(), f_h.begin() + (size_t) T * D);
        Dev<float> dx(xs), df(fs), ws(hc_mixes_workspace_floats(T)), ws_hc8(hc_mixes_workspace_floats(T)), dc((size_t) T * 24);
        check(cudaMemset(ws_hc8.p, 0, basalt::kernels::kHc8CounterBytes), "hc8 bench ws zero");
        Dev<float> xo((size_t) T * FLAT), cur((size_t) T * D), nrm((size_t) T * D);
        const double f32_us = bench_stream_us(
            [&](void* st) { hc_mixes(dx.p, d_fn_f32.p, d_sc.p, d_bs.p, T, a, ws.p, dc.p, st); });
        const double hc8_us = bench_stream_us(
            [&](void* st) { hc_mixes_hc8(dx.p, d_hc8.p, d_sc.p, d_bs.p, T, a, ws_hc8.p, dc.p, st); });
        const double hc8_bytes = (double) hc8_matrix_bytes(kElems) + (double) T * FLAT * 4.0;
        const double sep_us = bench_stream_us([&](void* st) {
            hc_post(df.p, dx.p, dc.p, kHcCoef, T, D, xo.p, st);
            hc_pre_rms_norm(xo.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, cur.p, nrm.p, st);
        });
        const double fus_us = bench_stream_us([&](void* st) {
            hc_post_pre_rms_norm(df.p, dx.p, dc.p, kHcCoef, d_nw.p, T, D, 1e-20f, xo.p, cur.p, nrm.p, st);
        });
        const double fus_bytes = (double) T * (D + FLAT + FLAT + D + D) * 4.0 + (double) D * 4.0;
        std::printf("bench T=%3d | mixes: f32 %6.2f us vs hc8 %6.2f us (%5.1f GB/s, %.2fx) | post+pre+norm: sep %6.2f us vs fused %6.2f us (%5.1f GB/s, %.2fx)\n",
                    T, f32_us, hc8_us, hc8_bytes / (hc8_us * 1e-6) / 1e9, f32_us / hc8_us,
                    sep_us, fus_us, fus_bytes / (fus_us * 1e-6) / 1e9, sep_us / fus_us);
    }

    std::printf(v.failures ? "hc8_parity: FAILED\n" : "hc8_parity: ok\n");
    return v.failures ? 1 : 0;
}
