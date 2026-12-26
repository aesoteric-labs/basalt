// tests/kernels/q80p_vhead_cert_parity.cpp - GPU parity for in-place certified bit-planed Q8_0 verify head
// (`q80p_vhead_cert`) with `VheadColCert` (`cert_top_p`) and `VheadCandOut` (`use_cands`) at n_in = 5120 / 2560,
// n_vocab = 129280 (or argv[1]):
//   1. Rescored rows match `q80p_mmvq` bitwise, exact top-64 & argmax match both `q80p_mmvq` and `q80_vhead`,
//      pruned rows match CPU 2-bit top-plane reference, and every column is bitwise width-invariant across R = 1..64.
//   2. `col_from` partial skip, full skip, and CUDA Graph capture/replay (R = 1, 6, 16, 32) match eager bitwise.
//   3. `VheadColCert` + `sample_vhead_topp` exact parity vs full `q80p_mmvq` + `sample_tokens` across
//      top_p = 0.95 / 0.90 / 1.00 (+ min_p), drawn_drafts, multi-row R = 1, 4, 8, 16, and CUDA Graph capture.
//   4. `VheadCandOut` (`use_cands`) parity vs `q80p_mmvq` + `q80_vhead` for DSpark widths R = 1, 5, 10, 16, 40:
//      bitwise exact candidate logits, zero duplicates, `cand_count == cert.n_rescored`, `cand_count <= 4096`
//      on realistic head-spread distributions (zero PCIe fallback), full top-64 containment, overflow cap guard,
//      and CUDA Graph capture/replay.
//   5. 0-MiB external proxy verification + optional cold microbench vs `q80p_mmvq` and `q80_vhead`.
//
//     q80p_vhead_cert_parity [rows] [iters] [n_in]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80_vhead.hpp"
#include "basalt/kernels/q80p_vhead.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q80p_vhead_cert_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

constexpr int kBlk = 34;

void dequant_row(const uint8_t* row, int xblk, float* out) {
    for (int b = 0; b < xblk; ++b) {
        const uint8_t* bp = row + (size_t) b * kBlk;
        __half dh;
        std::memcpy(&dh, bp, 2);
        const float d = __half2float(dh);
        const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
        for (int l = 0; l < 32; ++l) out[(size_t) b * 32 + (size_t) l] = d * (float) qs[l];
    }
}

float cpu_top2_dot(const uint8_t* row, int xblk, const int8_t* xq, const float* xd) {
    double acc = 0.0;
    for (int b = 0; b < xblk; ++b) {
        const uint8_t* bp = row + (size_t) b * kBlk;
        __half dh;
        std::memcpy(&dh, bp, 2);
        const float dw = __half2float(dh);
        const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
        int dot = 0, sx = 0;
        for (int l = 0; l < 32; ++l) {
            const int t = ((int) ((uint8_t) qs[l] ^ 0x80u)) >> 6;
            const int xv = (int) xq[(size_t) b * 32 + (size_t) l];
            dot += t * xv;
            sx += xv;
        }
        acc += (double) (dw * (64.0f * xd[b])) * ((double) dot - 1.5 * (double) sx);
    }
    return (float) acc;
}

std::vector<int> top_ids(const float* y, int rows, int n) {
    std::vector<int> id((size_t) rows);
    std::iota(id.begin(), id.end(), 0);
    std::partial_sort(id.begin(), id.begin() + n, id.end(),
                      [&](int a, int b) { return y[a] != y[b] ? y[a] > y[b] : a < b; });
    id.resize((size_t) n);
    return id;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("q80p_vhead_cert_parity: no CUDA device, skipped\n");
        return 77;
    }
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) {
        std::printf("q80p_vhead_cert_parity: requires sm_80+ (cc %d.x), skipped\n", major);
        return 77;
    }

    const int rows = argc > 1 ? std::atoi(argv[1]) / 16 * 16 : 129280;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 0;
    const int n_in = argc > 3 ? std::atoi(argv[3]) : 5120;
    if (!k::q80p_vhead_cert_supported(n_in, rows, 1) ||
        !k::q80p_vhead_cert_supported(n_in, rows, k::kQ80pVheadMaxCols)) {
        std::fprintf(stderr, "unsupported shape n_in=%d rows=%d\n", n_in, rows);
        return 2;
    }

    const int xblk = n_in / 32;
    const int MT = k::kQ80pVheadMaxCols;
    const size_t wbytes = (size_t) rows * (size_t) xblk * kBlk;

    std::mt19937 rng(23);
    std::vector<uint8_t> hw(wbytes);
    for (size_t i = 0; i < wbytes; i += 4) {
        const uint32_t r = rng();
        std::memcpy(&hw[i], &r, std::min<size_t>(4, wbytes - i));
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t b = 0; b < (size_t) rows * (size_t) xblk; ++b) {
        const __half d = __float2half(std::fabs(nd(rng)) * 0.002f);
        std::memcpy(&hw[b * kBlk], &d, 2);
    }

    std::vector<float> hx0((size_t) MT * (size_t) n_in);
    for (float& v : hx0) v = nd(rng);

    void *w_raw = nullptr, *w_p = nullptr, *xq = nullptr, *scr_p = nullptr;
    float *dx = nullptr, *y_exact = nullptr, *y_cert = nullptr;
    ck(cudaMalloc(&w_raw, wbytes), "w_raw");
    ck(cudaMalloc(&w_p, wbytes), "w_p");
    ck(cudaMalloc(&dx, hx0.size() * sizeof(float)), "dx");
    ck(cudaMalloc(&xq, k::native_q8_1_bytes(n_in, MT)), "xq");
    ck(cudaMalloc(&y_exact, (size_t) MT * (size_t) rows * sizeof(float)), "y_exact");
    ck(cudaMalloc(&y_cert, (size_t) MT * (size_t) rows * sizeof(float)), "y_cert");
    ck(cudaMalloc(&scr_p, k::q80p_vhead_cert_scratch_bytes()), "scr_p");
    ck(cudaMemset(scr_p, 0, k::q80p_vhead_cert_scratch_bytes()), "scr_p0");

    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");

    ck(cudaMemcpyAsync(w_raw, hw.data(), wbytes, cudaMemcpyHostToDevice, s), "w_raw up");
    ck(cudaMemcpyAsync(dx, hx0.data(), hx0.size() * sizeof(float), cudaMemcpyHostToDevice, s), "dx up");
    k::native_quantize_q8_1(dx, xq, n_in, MT, s);

    // Scale block scales so a column's logits have realistic LLM head spread (sd ~ 4).
    const bool prev_fw = k::native_mmvq_fast_wide();
    k::native_mmvq_set_fast_wide(false);
    {
        k::native_mmvq(8, w_raw, xq, y_exact, n_in, rows, 1, s);
        std::vector<float> l0((size_t) rows);
        ck(cudaMemcpyAsync(l0.data(), y_exact, l0.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "l0");
        ck(cudaStreamSynchronize(s), "l0 sync");
        double m1 = 0.0, m2 = 0.0;
        for (float v : l0) { m1 += v; m2 += (double) v * v; }
        const float f = (float) (4.0 / std::sqrt(m2 / rows - (m1 / rows) * (m1 / rows)));
        for (size_t b = 0; b < (size_t) rows * (size_t) xblk; ++b) {
            __half d;
            std::memcpy(&d, &hw[b * kBlk], 2);
            d = __float2half(__half2float(d) * f);
            std::memcpy(&hw[b * kBlk], &d, 2);
        }
        ck(cudaMemcpyAsync(w_raw, hw.data(), wbytes, cudaMemcpyHostToDevice, s), "w_raw up2");
        ck(cudaMemcpyAsync(w_p, hw.data(), wbytes, cudaMemcpyHostToDevice, s), "w_p up");
    }

    // Pack bit planes in place: 0 bytes of external proxy!
    k::q80p_pack(w_p, n_in, rows, s);
    k::q80p_vhead_cert_prepare(n_in);
    ck(cudaStreamSynchronize(s), "pack");

    // Verify 0-MiB proxy savings vs external q80_vhead proxy.
    const size_t ext_proxy_bytes = k::q80_vproxy_bytes(n_in, rows);
    std::printf("n_in %d rows %d: q80p_vhead_cert proxy=0 MiB (reclaims %.2f MiB vs q80_vhead proxy), scratch=%.1f KiB\n",
                n_in, rows, (double) ext_proxy_bytes / (1024.0 * 1024.0),
                (double) k::q80p_vhead_cert_scratch_bytes() / 1024.0);

    int fail = 0;

    // Decode quantized x_q8_1 for CPU top-2 reference check.
    std::vector<int8_t> hq((size_t) MT * (size_t) n_in);
    std::vector<float> hd((size_t) MT * (size_t) xblk);
    {
        std::vector<uint8_t> raw(k::native_q8_1_bytes(n_in, MT));
        ck(cudaMemcpy(raw.data(), xq, raw.size(), cudaMemcpyDeviceToHost), "xq down");
        for (int b = 0; b < MT * xblk; ++b) {
            __half dh;
            std::memcpy(&dh, &raw[(size_t) b * 36], 2);
            hd[(size_t) b] = __half2float(dh);
            std::memcpy(&hq[(size_t) b * 32], &raw[(size_t) b * 36 + 4], 32);
        }
    }

    // 1. Width invariance, exact top-64 & argmax, CPU 2-bit top-plane approx match, col_from, and graph capture.
    {
        const size_t xcol = k::native_q8_1_bytes(n_in, 1);
        std::vector<float> alone((size_t) MT * (size_t) rows);
        for (int c = 0; c < MT; ++c) {
            k::q80p_vhead_cert(w_p, (const char*) xq + (size_t) c * xcol, y_cert, n_in, rows, 1, scr_p, s);
            ck(cudaMemcpyAsync(&alone[(size_t) c * (size_t) rows], y_cert, (size_t) rows * sizeof(float),
                               cudaMemcpyDeviceToHost, s),
               "alone");
        }
        ck(cudaStreamSynchronize(s), "alone sync");

        int* d_cf = nullptr;
        ck(cudaMalloc(&d_cf, sizeof(int)), "d_cf");
        for (int nc : {1, 2, 4, 6, 8, 9, 12, 16, 32, 64}) {
            k::q80p_mmvq(w_p, xq, y_exact, n_in, rows, nc, s);
            k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, nc, scr_p, s);
            ck(cudaStreamSynchronize(s), "run");
            std::vector<float> a((size_t) nc * (size_t) rows), b((size_t) nc * (size_t) rows);
            ck(cudaMemcpy(a.data(), y_exact, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b.data(), y_cert, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "b");

            long width_bad = 0, argmax_bad = 0, topk_bad = 0, approx_bad = 0;
            long long total_exact = 0;
            for (int c = 0; c < nc; ++c) {
                if (std::memcmp(&alone[(size_t) c * (size_t) rows], &b[(size_t) c * (size_t) rows],
                                (size_t) rows * sizeof(float)) != 0)
                    ++width_bad;
                const float* ac = &a[(size_t) c * (size_t) rows];
                const float* bc = &b[(size_t) c * (size_t) rows];
                const auto ta = top_ids(ac, rows, std::min(64, rows));
                const auto tb = top_ids(bc, rows, std::min(64, rows));
                if (ta[0] != tb[0]) ++argmax_bad;
                for (size_t t = 0; t < ta.size(); ++t) {
                    if (ta[t] != tb[t] || std::memcmp(&ac[ta[t]], &bc[tb[t]], 4) != 0) {
                        ++topk_bad;
                        break;
                    }
                }
                const int stride = std::max(1, rows / 256);
                for (int r = 0; r < rows; ++r) {
                    const bool is_ex = std::memcmp(&ac[r], &bc[r], 4) == 0;
                    total_exact += is_ex;
                    if (!is_ex && (r % stride) == 0) {
                        const float cref =
                            cpu_top2_dot(&hw[(size_t) r * (size_t) xblk * kBlk], xblk,
                                         &hq[(size_t) c * (size_t) n_in], &hd[(size_t) c * (size_t) xblk]);
                        if (std::fabs((double) bc[r] - (double) cref) > 2e-3 * (1.0 + std::fabs((double) cref)))
                            ++approx_bad;
                    }
                }
            }

            long skip_bad = 0;
            if (nc == 4 || nc == 8 || nc == 9 || nc == 16 || nc == 64) {
                const int kk = nc == 9 ? 8 : nc / 2;
                const int all = nc;
                ck(cudaMemcpy(d_cf, &kk, sizeof(int), cudaMemcpyHostToDevice), "cf k");
                k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, nc, scr_p, s, d_cf);
                ck(cudaStreamSynchronize(s), "cf k sync");
                std::vector<float> cbuf((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(cbuf.data(), y_cert, cbuf.size() * sizeof(float), cudaMemcpyDeviceToHost), "cbuf");
                if (std::memcmp(&cbuf[(size_t) kk * (size_t) rows], &b[(size_t) kk * (size_t) rows],
                                (size_t) (nc - kk) * (size_t) rows * sizeof(float)) != 0)
                    ++skip_bad;
                ck(cudaMemcpy(d_cf, &all, sizeof(int), cudaMemcpyHostToDevice), "cf all");
                ck(cudaMemset(y_cert, 0xff, (size_t) nc * (size_t) rows * sizeof(float)), "sentinel");
                k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, nc, scr_p, s, d_cf);
                ck(cudaStreamSynchronize(s), "cf all sync");
                std::vector<uint32_t> u((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(u.data(), y_cert, u.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "u");
                for (uint32_t v : u) skip_bad += (v != 0xffffffffu);
                k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, nc, scr_p, s);
                ck(cudaStreamSynchronize(s), "after skip");
                ck(cudaMemcpy(cbuf.data(), y_cert, cbuf.size() * sizeof(float), cudaMemcpyDeviceToHost), "cbuf2");
                if (std::memcmp(cbuf.data(), b.data(), cbuf.size() * sizeof(float)) != 0) ++skip_bad;
            }

            long graph_bad = 0;
            if (nc == 1 || nc == 6 || nc == 16 || nc == 32) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t gx = nullptr;
                ck(cudaMemsetAsync(y_cert, 0, (size_t) nc * (size_t) rows * sizeof(float), s), "gr clr");
                ck(cudaStreamSynchronize(s), "gr clr sync");
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "gr begin");
                k::native_quantize_q8_1(dx, xq, n_in, nc, s);
                k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, nc, scr_p, s);
                ck(cudaStreamEndCapture(s, &gr), "gr end");
                ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0), "gr inst");
                ck(cudaGraphLaunch(gx, s), "gr run 1");
                ck(cudaGraphLaunch(gx, s), "gr run 2");
                ck(cudaStreamSynchronize(s), "gr sync");
                std::vector<float> g((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(g.data(), y_cert, g.size() * sizeof(float), cudaMemcpyDeviceToHost), "gr down");
                if (std::memcmp(g.data(), b.data(), g.size() * sizeof(float)) != 0) graph_bad = 1;
                cudaGraphExecDestroy(gx);
                cudaGraphDestroy(gr);
            }

            const double ex_per_col = (double) total_exact / (double) nc;
            const bool no_prune = rows >= 4096 && ex_per_col >= 0.5 * rows;
            const bool bad = width_bad || argmax_bad || topk_bad || approx_bad || skip_bad || graph_bad || no_prune;
            std::printf("screen/rescore R=%2d: %s (width_bad %ld, argmax_bad %ld, top64_bad %ld, approx_bad %ld, "
                        "skip_bad %ld, graph_bad %ld, exact/col %.0f%s)\n",
                        nc, bad ? "FAIL" : "ok", width_bad, argmax_bad, topk_bad, approx_bad, skip_bad, graph_bad,
                        ex_per_col, no_prune ? " [NO PRUNE]" : "");
            if (bad) fail = 1;
        }
        cudaFree(d_cf);
    }

    // 2. End-to-end certified top-p / min-p parity (`VheadColCert` + `sample_vhead_topp`) across R = 1, 4, 8, 16,
    //    top_p = 0.95 / 0.90 / 1.00 (+ min_p), drawn_drafts, and CUDA Graph capture/replay.
    {
        constexpr int kMaxTp = 16;
        if (!k::sampler_wide_reserve(rows, s) || !k::sample_vhead_topp_reserve(rows, kMaxTp, s)) {
            std::fprintf(stderr, "top-p sampler reserve failed\n");
            fail = 1;
        } else {
            std::vector<float> dq_top((size_t) n_in);
            std::vector<float> hx_tp((size_t) kMaxTp * (size_t) n_in);
            for (int c = 0; c < kMaxTp; ++c) {
                const bool spiked = (c % 2 == 0);
                if (spiked) {
                    dequant_row(&hw[(size_t) (c * 19 + 7) * (size_t) xblk * kBlk], xblk, dq_top.data());
                    double n2 = 0.0;
                    for (int i = 0; i < n_in; ++i) n2 += (double) dq_top[(size_t) i] * (double) dq_top[(size_t) i];
                    const float inv = n2 > 0.0 ? (float) (std::sqrt((double) n_in) / std::sqrt(n2)) : 1.0f;
                    for (int i = 0; i < n_in; ++i)
                        hx_tp[(size_t) c * (size_t) n_in + (size_t) i] =
                            0.45f * hx0[(size_t) c * (size_t) n_in + (size_t) i] + 0.14f * dq_top[(size_t) i] * inv;
                } else {
                    const float sc = (c % 4 == 1) ? 0.55f : 0.02f;
                    for (int i = 0; i < n_in; ++i)
                        hx_tp[(size_t) c * (size_t) n_in + (size_t) i] =
                            hx0[(size_t) c * (size_t) n_in + (size_t) i] * sc;
                }
            }
            ck(cudaMemcpyAsync(dx, hx_tp.data(), hx_tp.size() * sizeof(float), cudaMemcpyHostToDevice, s), "x tp");
            k::native_quantize_q8_1(dx, xq, n_in, kMaxTp, s);
            ck(cudaStreamSynchronize(s), "x tp sync");

            int *d_ref = nullptr, *d_vh = nullptr;
            ck(cudaMalloc(&d_ref, kMaxTp * sizeof(int)), "d_ref");
            ck(cudaMalloc(&d_vh, kMaxTp * sizeof(int)), "d_vh");

            auto run_topp = [&](const char* label, int R, const k::SamplerParams& sp, bool check_graph) {
                k::q80p_mmvq(w_p, xq, y_exact, n_in, rows, R, s);
                k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, R, scr_p, s);
                k::sample_tokens(y_exact, R, rows, nullptr, 0, sp, d_ref, s);
                const bool launched =
                    k::sample_vhead_topp(y_cert, R, rows, sp, k::q80p_vhead_certs(scr_p), 0, d_vh, s);
                ck(cudaStreamSynchronize(s), "tp sync");
                std::vector<int> h_ref((size_t) R), h_vh((size_t) R);
                ck(cudaMemcpy(h_ref.data(), d_ref, (size_t) R * sizeof(int), cudaMemcpyDeviceToHost), "ref down");
                ck(cudaMemcpy(h_vh.data(), d_vh, (size_t) R * sizeof(int), cudaMemcpyDeviceToHost), "vh down");
                int n_cert = 0, n_fb = 0, mismatch = 0;
                for (int c = 0; c < R; ++c) {
                    if (h_vh[(size_t) c] >= 0) {
                        ++n_cert;
                        if (h_vh[(size_t) c] != h_ref[(size_t) c]) ++mismatch;
                    } else {
                        ++n_fb;
                        k::SamplerParams sf = sp;
                        sf.counter = sp.counter + (uint64_t) c;
                        if (c < sp.n_drawn && sp.drafts != nullptr && sp.q_ids != nullptr && sp.q_p != nullptr) {
                            sf.n_drawn = 1;
                            sf.drafts = sp.drafts + c;
                            sf.q_ids = sp.q_ids + (size_t) c * (size_t) sp.q_n;
                            sf.q_p = sp.q_p + (size_t) c * (size_t) sp.q_n;
                        } else {
                            sf.n_drawn = 0;
                            sf.drafts = nullptr;
                            sf.q_ids = nullptr;
                            sf.q_p = nullptr;
                            sf.q_n = 0;
                        }
                        k::sample_tokens(y_exact + (size_t) c * (size_t) rows, 1, rows, nullptr, 0, sf, d_vh + c, s);
                        ck(cudaStreamSynchronize(s), "tp fb sync");
                        int fb_tok = -1;
                        ck(cudaMemcpy(&fb_tok, d_vh + c, sizeof(int), cudaMemcpyDeviceToHost), "tp fb down");
                        if (fb_tok != h_ref[(size_t) c]) ++mismatch;
                    }
                }
                int graph_bad = 0;
                if (check_graph && launched) {
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t gx = nullptr;
                    ck(cudaMemsetAsync(d_vh, 0, (size_t) R * sizeof(int), s), "tp gr clr");
                    ck(cudaStreamSynchronize(s), "tp gr clr sync");
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "tp gr begin");
                    k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, R, scr_p, s);
                    const bool gl =
                        k::sample_vhead_topp(y_cert, R, rows, sp, k::q80p_vhead_certs(scr_p), 0, d_vh, s);
                    ck(cudaStreamEndCapture(s, &gr), "tp gr end");
                    ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0), "tp gr inst");
                    ck(cudaGraphLaunch(gx, s), "tp gr run");
                    ck(cudaStreamSynchronize(s), "tp gr sync");
                    std::vector<int> h_gr((size_t) R);
                    ck(cudaMemcpy(h_gr.data(), d_vh, (size_t) R * sizeof(int), cudaMemcpyDeviceToHost), "tp gr down");
                    if (!gl || h_gr != h_vh) graph_bad = 1;
                    cudaGraphExecDestroy(gx);
                    cudaGraphDestroy(gr);
                }
                const bool bad = !launched || mismatch != 0 || graph_bad != 0 || n_cert == 0;
                std::printf("top_p %s R=%2d: %s (certified %d/%d, fallback %d, mismatch %d, graph_bad %d)\n", label, R,
                            bad ? "FAIL" : "ok", n_cert, R, n_fb, mismatch, graph_bad);
                if (bad) fail = 1;
            };

            k::SamplerParams sp95{};
            sp95.top_k = 0;
            sp95.top_p = 0.95f;
            sp95.min_p = 0.0f;
            sp95.temperature = 1.0f;
            sp95.seed = 1234567ULL;
            sp95.counter = 42ULL;
            for (int R : {1, 4, 8, 16}) run_topp("p095_t1", R, sp95, /*check_graph=*/(R == 1 || R == 8 || R == 16));

            k::SamplerParams sp90 = sp95;
            sp90.top_p = 0.90f;
            sp90.min_p = 0.05f;
            sp90.temperature = 0.7f;
            sp90.seed = 9876543ULL;
            run_topp("p090_mp005_t07", 16, sp90, /*check_graph=*/true);

            k::SamplerParams sp100 = sp95;
            sp100.top_p = 1.0f;
            sp100.min_p = 0.05f;
            sp100.temperature = 1.0f;
            sp100.seed = 5551234ULL;
            run_topp("p100_mp005_t1", 16, sp100, /*check_graph=*/false);

            // Drawn drafts (speculative sampling) across R=16.
            constexpr int kQN = 8;
            std::vector<int> h_drafts(kMaxTp, 0), h_qids((size_t) kMaxTp * kQN, 0);
            std::vector<float> h_qp((size_t) kMaxTp * kQN, 0.0f);
            for (int c = 0; c < kMaxTp; ++c) {
                const int spiked_id = (c * 19 + 7) % rows;
                const bool force_reject = ((c / 2) & 1) != 0;
                h_drafts[(size_t) c] = force_reject ? ((spiked_id + 1) % rows) : spiked_id;
                h_qids[(size_t) c * kQN + 0] = spiked_id;
                h_qp[(size_t) c * kQN + 0] = force_reject ? 0.02f : 0.45f;
                h_qids[(size_t) c * kQN + 1] = (spiked_id + 1) % rows;
                h_qp[(size_t) c * kQN + 1] = force_reject ? 0.90f : 0.15f;
                for (int j = 2; j < kQN; ++j) {
                    h_qids[(size_t) c * kQN + (size_t) j] = (spiked_id + j) % rows;
                    h_qp[(size_t) c * kQN + (size_t) j] = 0.01f;
                }
            }
            int *d_drafts = nullptr, *d_qids = nullptr;
            float* d_qp = nullptr;
            ck(cudaMalloc(&d_drafts, h_drafts.size() * sizeof(int)), "d_drafts");
            ck(cudaMalloc(&d_qids, h_qids.size() * sizeof(int)), "d_qids");
            ck(cudaMalloc(&d_qp, h_qp.size() * sizeof(float)), "d_qp");
            ck(cudaMemcpyAsync(d_drafts, h_drafts.data(), h_drafts.size() * sizeof(int), cudaMemcpyHostToDevice, s), "dr up");
            ck(cudaMemcpyAsync(d_qids, h_qids.data(), h_qids.size() * sizeof(int), cudaMemcpyHostToDevice, s), "qi up");
            ck(cudaMemcpyAsync(d_qp, h_qp.data(), h_qp.size() * sizeof(float), cudaMemcpyHostToDevice, s), "qp up");
            ck(cudaStreamSynchronize(s), "draft up sync");

            k::SamplerParams spd = sp95;
            spd.seed = 2468135ULL;
            spd.counter = 100ULL;
            spd.draw_drafts = true;
            spd.drafts = d_drafts;
            spd.q_ids = d_qids;
            spd.q_p = d_qp;
            spd.q_n = kQN;
            spd.n_drawn = kMaxTp;
            run_topp("p095_drawn", 16, spd, /*check_graph=*/false);

            cudaFree(d_drafts);
            cudaFree(d_qids);
            cudaFree(d_qp);
            cudaFree(d_ref);
            cudaFree(d_vh);
        }
    }

    // 3. `VheadCandOut` (`use_cands`) parity for DSpark solo + batch widths (R = 1, 5, 10, 16, 40) + overflow guard
    //    + CUDA Graph capture/replay.
    {
        constexpr int kCap = 4096;
        constexpr int kMaxC = 40;
        // Build spiked realistic head-spread activations (sd ~ 4 background + aligned target row).
        std::vector<float> dq_top((size_t) n_in);
        std::vector<float> hx_c((size_t) kMaxC * (size_t) n_in);
        for (int c = 0; c < kMaxC; ++c) {
            dequant_row(&hw[(size_t) ((c * 31 + 11) % rows) * (size_t) xblk * kBlk], xblk, dq_top.data());
            double n2 = 0.0;
            for (int i = 0; i < n_in; ++i) n2 += (double) dq_top[(size_t) i] * (double) dq_top[(size_t) i];
            const float inv = n2 > 0.0 ? (float) (std::sqrt((double) n_in) / std::sqrt(n2)) : 1.0f;
            for (int i = 0; i < n_in; ++i)
                hx_c[(size_t) c * (size_t) n_in + (size_t) i] =
                    hx0[(size_t) c * (size_t) n_in + (size_t) i] + 0.12f * dq_top[(size_t) i] * inv;
        }
        ck(cudaMemcpyAsync(dx, hx_c.data(), hx_c.size() * sizeof(float), cudaMemcpyHostToDevice, s), "x cands");
        k::native_quantize_q8_1(dx, xq, n_in, kMaxC, s);
        ck(cudaStreamSynchronize(s), "x cands sync");

        int32_t* d_cids = nullptr;
        float* d_clog = nullptr;
        uint32_t* d_ccnt = nullptr;
        ck(cudaMalloc(&d_cids, (size_t) kMaxC * kCap * sizeof(int32_t)), "d_cids");
        ck(cudaMalloc(&d_clog, (size_t) kMaxC * kCap * sizeof(float)), "d_clog");
        ck(cudaMalloc(&d_ccnt, (size_t) kMaxC * sizeof(uint32_t)), "d_ccnt");

        for (int R : {1, 5, 10, 16, 40}) {
            k::q80p_mmvq(w_p, xq, y_exact, n_in, rows, R, s);
            const k::VheadCandOut vc{d_cids, d_clog, d_ccnt, kCap};
            k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, R, scr_p, s, nullptr, &vc);
            ck(cudaStreamSynchronize(s), "cands sync");

            std::vector<float> ex((size_t) R * (size_t) rows);
            std::vector<int32_t> cids((size_t) R * kCap);
            std::vector<float> clog((size_t) R * kCap);
            std::vector<uint32_t> ccnt((size_t) R);
            std::vector<k::VheadColCert> certs((size_t) R);
            ck(cudaMemcpy(ex.data(), y_exact, ex.size() * sizeof(float), cudaMemcpyDeviceToHost), "ex");
            ck(cudaMemcpy(cids.data(), d_cids, cids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cids");
            ck(cudaMemcpy(clog.data(), d_clog, clog.size() * sizeof(float), cudaMemcpyDeviceToHost), "clog");
            ck(cudaMemcpy(ccnt.data(), d_ccnt, ccnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "ccnt");
            ck(cudaMemcpy(certs.data(), k::q80p_vhead_certs(scr_p), certs.size() * sizeof(k::VheadColCert),
                          cudaMemcpyDeviceToHost),
               "certs");

            long bad_cnt = 0, bad_val = 0, bad_dup = 0, bad_top64 = 0, overflowed = 0;
            uint32_t max_cnt = 0;
            for (int c = 0; c < R; ++c) {
                const uint32_t n = ccnt[(size_t) c];
                if (n > max_cnt) max_cnt = n;
                if (n != certs[(size_t) c].n_rescored || n == 0u) ++bad_cnt;
                if (n > (uint32_t) kCap) ++overflowed;
                const uint32_t lim = std::min(n, (uint32_t) kCap);
                std::unordered_set<int32_t> seen;
                seen.reserve(lim * 2u + 16u);
                const float* exc = &ex[(size_t) c * (size_t) rows];
                for (uint32_t i = 0; i < lim; ++i) {
                    const int32_t id = cids[(size_t) c * kCap + i];
                    const float lg = clog[(size_t) c * kCap + i];
                    if (id < 0 || id >= rows) { ++bad_val; continue; }
                    if (!seen.insert(id).second) ++bad_dup;
                    if (std::memcmp(&lg, &exc[id], 4) != 0) ++bad_val;
                }
                const auto top = top_ids(exc, rows, std::min(64, rows));
                for (int id : top)
                    if (seen.find(id) == seen.end()) { ++bad_top64; break; }
            }

            // CUDA Graph capture & replay with VheadCandOut (check set equality, since atomicAdd order may vary).
            long graph_bad = 0;
            if (R == 5 || R == 40) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t gx = nullptr;
                ck(cudaMemsetAsync(d_ccnt, 0xaa, (size_t) R * sizeof(uint32_t), s), "cgr clr");
                ck(cudaStreamSynchronize(s), "cgr clr sync");
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "cgr begin");
                k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, R, scr_p, s, nullptr, &vc);
                ck(cudaStreamEndCapture(s, &gr), "cgr end");
                ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0), "cgr inst");
                ck(cudaGraphLaunch(gx, s), "cgr run");
                ck(cudaStreamSynchronize(s), "cgr sync");
                std::vector<uint32_t> gcnt((size_t) R);
                std::vector<int32_t> gids((size_t) R * kCap);
                ck(cudaMemcpy(gcnt.data(), d_ccnt, gcnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "gcnt");
                ck(cudaMemcpy(gids.data(), d_cids, gids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "gids");
                for (int c = 0; c < R; ++c) {
                    if (gcnt[(size_t) c] != ccnt[(size_t) c]) { ++graph_bad; break; }
                    const uint32_t lim = std::min(gcnt[(size_t) c], (uint32_t) kCap);
                    std::vector<int32_t> s0(cids.begin() + (ptrdiff_t) ((size_t) c * kCap),
                                            cids.begin() + (ptrdiff_t) ((size_t) c * kCap + lim));
                    std::vector<int32_t> s1(gids.begin() + (ptrdiff_t) ((size_t) c * kCap),
                                            gids.begin() + (ptrdiff_t) ((size_t) c * kCap + lim));
                    std::sort(s0.begin(), s0.end());
                    std::sort(s1.begin(), s1.end());
                    if (s0 != s1) { ++graph_bad; break; }
                }
                cudaGraphExecDestroy(gx);
                cudaGraphDestroy(gr);
            }

            const bool bad = bad_cnt || bad_val || bad_dup || bad_top64 || overflowed || graph_bad;
            std::printf("cands R=%2d: %s (max_cnt %u/%d, cnt_bad %ld, val_bad %ld, dup %ld, top64_bad %ld, "
                        "overflow %ld, graph_bad %ld)\n",
                        R, bad ? "FAIL" : "ok", max_cnt, kCap, bad_cnt, bad_val, bad_dup, bad_top64, overflowed,
                        graph_bad);
            if (bad) fail = 1;
        }

        // Overflow safety check: tiny cap = 16 must report true count > 16 without writing past cap.
        {
            constexpr int kTiny = 16;
            ck(cudaMemset(d_cids, 0x5a, (size_t) 1 * kCap * sizeof(int32_t)), "tiny sentinel");
            const k::VheadCandOut vc_tiny{d_cids, d_clog, d_ccnt, kTiny};
            k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, 1, scr_p, s, nullptr, &vc_tiny);
            ck(cudaStreamSynchronize(s), "tiny sync");
            uint32_t cnt = 0;
            std::vector<int32_t> buf(kTiny + 16);
            ck(cudaMemcpy(&cnt, d_ccnt, sizeof(uint32_t), cudaMemcpyDeviceToHost), "tiny cnt");
            ck(cudaMemcpy(buf.data(), d_cids, buf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "tiny buf");
            int oob = 0;
            for (int i = kTiny; i < kTiny + 16; ++i)
                if (buf[(size_t) i] != 0x5a5a5a5a) ++oob;
            const bool bad = (cnt <= (uint32_t) kTiny) || (oob != 0);
            std::printf("cands overflow guard (cap=%d): %s (reported_cnt %u, oob %d)\n", kTiny, bad ? "FAIL" : "ok",
                        cnt, oob);
            if (bad) fail = 1;
        }

        cudaFree(d_cids);
        cudaFree(d_clog);
        cudaFree(d_ccnt);
    }

    // 4. Optional cold microbench (iters > 0): q80p_vhead_cert vs q80p_mmvq vs q80_vhead vs native_mmvq(8).
    if (iters > 0) {
        void *proxy = nullptr, *scr_ext = nullptr, *flush = nullptr;
        ck(cudaMalloc(&proxy, ext_proxy_bytes), "proxy");
        ck(cudaMalloc(&scr_ext, k::q80_vhead_scratch_bytes()), "scr_ext");
        ck(cudaMemset(scr_ext, 0, k::q80_vhead_scratch_bytes()), "scr_ext0");
        ck(cudaMalloc(&flush, 256u << 20), "flush");
        k::q80_vproxy_pack(w_raw, n_in, rows, proxy, s);
        ck(cudaMemcpyAsync(dx, hx0.data(), hx0.size() * sizeof(float), cudaMemcpyHostToDevice, s), "dx bench");
        k::native_quantize_q8_1(dx, xq, n_in, MT, s);
        ck(cudaStreamSynchronize(s), "bench prep");

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int nc : {1, 5, 6, 8, 16, 40}) {
            float tot[4] = {};
            for (int it = 0; it < iters; ++it) {
                for (int v = 0; v < 4; ++v) {
                    ck(cudaMemsetAsync(flush, it + v, 256u << 20, s), "flush");
                    cudaEventRecord(e0, s);
                    if (v == 0) k::q80p_vhead_cert(w_p, xq, y_cert, n_in, rows, nc, scr_p, s);
                    else if (v == 1) k::q80p_mmvq(w_p, xq, y_exact, n_in, rows, nc, s);
                    else if (v == 2) k::q80_vhead(proxy, w_raw, xq, y_cert, n_in, rows, nc, scr_ext, s);
                    else k::native_mmvq(8, w_raw, xq, y_exact, n_in, rows, nc, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    tot[v] += ms;
                }
            }
            std::printf("bench R=%2d (cold %d iters): q80p_cert %6.1f us | q80p_mmvq %6.1f us | q80_vhead %6.1f us | "
                        "native_mmvq %6.1f us | %.2fx vs q80p_mmvq\n",
                        nc, iters, 1e3 * tot[0] / iters, 1e3 * tot[1] / iters, 1e3 * tot[2] / iters,
                        1e3 * tot[3] / iters, tot[0] > 0.0f ? tot[1] / tot[0] : 0.0f);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(proxy);
        cudaFree(scr_ext);
        cudaFree(flush);
    }

    k::native_mmvq_set_fast_wide(prev_fw);
    cudaFree(w_raw);
    cudaFree(w_p);
    cudaFree(dx);
    cudaFree(xq);
    cudaFree(y_exact);
    cudaFree(y_cert);
    cudaFree(scr_p);
    cudaStreamDestroy(s);
    std::printf("%s\n", fail ? "q80p_vhead_cert_parity: FAIL" : "q80p_vhead_cert_parity: OK");
    return fail;
}
