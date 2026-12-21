// tests/kernels/q80_vhead_parity.cpp - the shared two-stage Q8_0 verify head (q80_vhead) against native_mmvq(8) exact
// and a CPU reference, for n_in 2560 or 5120, on random Q8_0 rows scaled to a head's logit spread and quantized random
// columns, 1..64 columns:
//   - the copy: a CPU fit of the dequantized rows gives the same levels and scales (a few boundary levels may differ
//     under fast math);
//   - the rows near each column's top are exact (the bits of native_mmvq type 8 exact layout), every other row is the
//     CPU score of the copy, and both argmax and top-64 match the exact head;
//   - every column is bitwise the column computed alone, at every width;
//   - with the first k columns marked discarded (`col_from`), the others keep the full call's bits and the first k
//     keep their approximate scores; with every column discarded nothing is written, and the next call is exact again;
//   - CUDA Graph capture and replay (R = 1, 6, 32, 64) matches eager q80_vhead bitwise;
// for two sets of columns (spread and flat), then a cold microbench vs native_mmvq(8) exact and fast-wide.
//   q80_vproxy_parity [rows] [iters] [n_in] [spread|flat]    (iters 0: no microbench, e.g. under compute-sanitizer)
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80_vhead.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

constexpr int kBlk = 34;

// ggml's Q8_0 layout, one row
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

int level(float w, float sh) { return std::min(3, std::max(0, (int) std::floor(w / sh + 2.0f))); }

// head_proxy.cuh's fit_group<true> on the CPU: the levels and the stored scale
float fit_group(const float* w, int* q) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        q[l] = level(w[l], sh);
        ww += w[l] * w[l];
        wr += w[l] * ((float) q[l] - 1.5f) * sh;
    }
    return wr > 0.0f ? __half2float(__float2half(sh * std::sqrt(ww / wr))) : sh;
}

// The copy's level and scale of (row, group, l) as vhead_score.cu lays them out.
struct Copy {
    const std::vector<uint32_t>& w;
    const std::vector<__half>& s;
    int vq;
    int lvl(int64_t row, int g, int l) const {
        const size_t tile = (size_t) (row >> 4);
        const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        const int half = l / 16, t = (l % 16) / 4, bb = l % 4;
        const uint32_t word = w[((tile * (size_t) vq + (size_t) q) * 32 + (size_t) (gg * 4 + t)) * 4 + (size_t) kk];
        return (int) ((word >> (8 * bb + 2 * (2 * half + hi8))) & 3u);
    }
    float scale(int64_t row, int g) const {
        const size_t tile = (size_t) (row >> 4);
        const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        return __half2float(s[(((tile * (size_t) vq + (size_t) q) * 8 + (size_t) gg) * 4 + (size_t) kk) * 2 + (size_t) hi8]);
    }
};
}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) / 16 * 16 : 129280;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 40;
    int n_in = 5120;
    std::string only;
    for (int a = 3; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg == "spread" || arg == "flat") only = arg;
        else n_in = std::atoi(argv[a]);
    }
    if (!k::q80_vhead_supported(n_in, rows, 1)) {
        std::fprintf(stderr, "unsupported shape n_in=%d rows=%d\n", n_in, rows);
        return 2;
    }
    const int bpr = n_in / 256;
    const int xblk = n_in / 32;
    const int vq = bpr * 2;
    const int MT = k::kQ80VheadMaxCols;
    const size_t wbytes = (size_t) rows * (size_t) xblk * kBlk;
    std::mt19937 rng(17);
    std::vector<uint8_t> hw(wbytes);
    for (size_t i = 0; i < wbytes; i += 4) {
        const uint32_t r = rng();
        std::memcpy(&hw[i], &r, std::min<size_t>(4, wbytes - i));
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t b = 0; b < (size_t) rows * (size_t) xblk; ++b) {
        const __half d = __float2half(std::fabs(nd(rng)) * 0.002f);
        std::memcpy(&hw[b * kBlk], &d, 2);
    }
    void *w = nullptr, *xq = nullptr, *proxy = nullptr, *scratch = nullptr;
    float *x = nullptr, *y0 = nullptr, *y1 = nullptr;
    ck(cudaMalloc(&w, wbytes), "w");
    ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up");
    std::vector<float> hx((size_t) MT * (size_t) n_in);
    for (auto& v : hx) v = nd(rng);
    ck(cudaMalloc(&x, hx.size() * 4), "x");
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
    const std::vector<float> hx0 = hx;
    ck(cudaMalloc(&xq, k::native_q8_1_bytes(n_in, MT)), "xq");
    ck(cudaMalloc(&y0, (size_t) MT * (size_t) rows * 4), "y0");
    ck(cudaMalloc(&y1, (size_t) MT * (size_t) rows * 4), "y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    k::native_quantize_q8_1(x, xq, n_in, MT, s);
    // scale the block scales so a column's logits spread like a head's (sd 4)
    const bool prev_fw = k::native_mmvq_fast_wide();
    k::native_mmvq_set_fast_wide(false);
    {
        k::native_mmvq(8, w, xq, y0, n_in, rows, 1, s);
        std::vector<float> l0((size_t) rows);
        ck(cudaMemcpy(l0.data(), y0, l0.size() * 4, cudaMemcpyDeviceToHost), "l0");
        double m1 = 0, m2 = 0;
        for (float v : l0) { m1 += v; m2 += (double) v * v; }
        const float f = (float) (4.0 / std::sqrt(m2 / rows - (m1 / rows) * (m1 / rows)));
        for (size_t b = 0; b < (size_t) rows * (size_t) xblk; ++b) {
            __half d;
            std::memcpy(&d, &hw[b * kBlk], 2);
            d = __float2half(__half2float(d) * f);
            std::memcpy(&hw[b * kBlk], &d, 2);
        }
        ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up2");
    }
    const size_t pb = k::q80_vproxy_bytes(n_in, rows);
    ck(cudaMalloc(&proxy, pb), "proxy");
    ck(cudaMalloc(&scratch, k::q80_vhead_scratch_bytes()), "scratch");
    ck(cudaMemset(scratch, 0, k::q80_vhead_scratch_bytes()), "scratch0");
    k::q80_vproxy_pack(w, n_in, rows, proxy, s);
    ck(cudaStreamSynchronize(s), "pack");
    int fail = 0;

    // the copy against the CPU fit
    const size_t lv_words = (size_t) rows / 16 * (size_t) vq * 32 * 4;
    std::vector<uint32_t> hwq(lv_words);
    std::vector<__half> hsc((size_t) rows / 16 * (size_t) vq * 8 * 8);
    ck(cudaMemcpy(hwq.data(), proxy, lv_words * 4, cudaMemcpyDeviceToHost), "copy w");
    ck(cudaMemcpy(hsc.data(), (char*) proxy + lv_words * 4, hsc.size() * 2, cudaMemcpyDeviceToHost), "copy s");
    const Copy cp{hwq, hsc, vq};
    {
        std::vector<float> dq((size_t) n_in);
        int q[32];
        long lv_bad = 0, sc_bad = 0, n_lv = 0;
        for (int r = 0; r < rows; r += std::max(1, rows / 3000)) {
            dequant_row(&hw[(size_t) r * (size_t) xblk * kBlk], xblk, dq.data());
            for (int g = 0; g < xblk; ++g) {
                const float sc = fit_group(&dq[(size_t) g * 32], q);
                sc_bad += std::fabs(sc - cp.scale(r, g)) > 1e-3f * std::fabs(sc);
                for (int l = 0; l < 32; ++l) lv_bad += q[l] != cp.lvl(r, g, l);
                n_lv += 32;
            }
        }
        std::printf("n_in %d rows %d proxy %.1f MiB (vs Q8_0 %.1f MiB): %ld of %ld levels and %ld scales differ from CPU fit\n",
                    n_in, rows, (double) pb / (1024.0 * 1024.0), (double) wbytes / (1024.0 * 1024.0), lv_bad, n_lv, sc_bad);
        if (lv_bad > n_lv / 1000 || sc_bad > n_lv / 32 / 100) fail = 1;
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    void* flush = nullptr;
    ck(cudaMalloc(&flush, 256u << 20), "flush");
    int* d_cf = nullptr;
    ck(cudaMalloc(&d_cf, sizeof(int)), "col_from");
    const std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 32, 40, 48, 64};
    auto run_set = [&](const char* set, const float* scale) {
        for (int c = 0; c < MT; ++c)
            for (int i = 0; i < n_in; ++i)
                hx[(size_t) c * (size_t) n_in + (size_t) i] = hx0[(size_t) c * (size_t) n_in + (size_t) i] * scale[c & 7];
        ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x set");
        k::native_quantize_q8_1(x, xq, n_in, MT, s);
        ck(cudaStreamSynchronize(s), "quantize");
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
        std::vector<float> approx((size_t) MT * (size_t) rows);
        {
            std::vector<int> lv((size_t) n_in);
            std::vector<float> sc((size_t) xblk);
            std::vector<long> sq((size_t) MT * (size_t) xblk, 0);
            for (int c = 0; c < MT; ++c)
                for (int i = 0; i < n_in; ++i)
                    sq[(size_t) c * (size_t) xblk + (size_t) (i / 32)] += hq[(size_t) c * (size_t) n_in + (size_t) i];
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < xblk; ++g) {
                    sc[(size_t) g] = cp.scale(r, g);
                    for (int l = 0; l < 32; ++l) lv[(size_t) g * 32 + (size_t) l] = cp.lvl(r, g, l);
                }
                for (int c = 0; c < MT; ++c) {
                    double acc = 0;
                    const int8_t* qc = &hq[(size_t) c * (size_t) n_in];
                    for (int g = 0; g < xblk; ++g) {
                        int p = 0;
                        for (int l = 0; l < 32; ++l) p += lv[(size_t) g * 32 + (size_t) l] * qc[g * 32 + l];
                        acc += (double) sc[(size_t) g] * hd[(size_t) c * (size_t) xblk + (size_t) g] *
                               ((double) p - 1.5 * (double) sq[(size_t) c * (size_t) xblk + (size_t) g]);
                    }
                    approx[(size_t) c * (size_t) rows + (size_t) r] = (float) acc;
                }
            }
        }

        std::vector<double> exact_rows(MT + 1, 0);
        const size_t xcol = k::native_q8_1_bytes(n_in, 1);
        std::vector<float> alone((size_t) MT * (size_t) rows);
        for (int c = 0; c < MT; ++c) {
            k::q80_vhead(proxy, w, (const char*) xq + (size_t) c * xcol, y1, n_in, rows, 1, scratch, s);
            ck(cudaMemcpy(&alone[(size_t) c * (size_t) rows], y1, (size_t) rows * 4, cudaMemcpyDeviceToHost), "alone");
        }
        std::vector<int> idx_a((size_t) rows), idx_b((size_t) rows);
        for (int nc : widths) {
            k::native_mmvq_set_fast_wide(false);
            k::native_mmvq(8, w, xq, y0, n_in, rows, nc, s);
            k::q80_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
            ck(cudaStreamSynchronize(s), "sync");
            std::vector<float> a((size_t) nc * (size_t) rows), b((size_t) nc * (size_t) rows);
            ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "b");
            long width_bad = 0;
            for (int c = 0; c < nc; ++c)
                width_bad += std::memcmp(&alone[(size_t) c * (size_t) rows], &b[(size_t) c * (size_t) rows], (size_t) rows * 4) != 0;
            long missed = 0, off_cpu = 0, n_exact = 0, argmax_bad = 0, topk_bad = 0;
            double max_dev = 0;
            for (int c = 0; c < nc; ++c) {
                const float* ap = &approx[(size_t) c * (size_t) rows];
                const float* ac = &a[(size_t) c * (size_t) rows];
                const float* bc = &b[(size_t) c * (size_t) rows];
                std::vector<float> srt(ap, ap + rows);
                std::nth_element(srt.begin(), srt.begin() + 63, srt.end(), std::greater<float>());
                const float must = srt[63] - 3.99f;
                int am = 0, bm = 0;
                for (int r = 0; r < rows; ++r) {
                    const bool exact = std::memcmp(&ac[r], &bc[r], 4) == 0;
                    n_exact += exact;
                    if (ap[r] >= must && !exact) ++missed;
                    if (!exact) {
                        const double dv = std::fabs((double) bc[r] - (double) ap[r]);
                        max_dev = std::max(max_dev, dv);
                        off_cpu += dv > 2e-3 * (1.0 + std::fabs((double) ap[r]));
                    }
                    if (ac[r] > ac[am]) am = r;
                    if (bc[r] > bc[bm]) bm = r;
                }
                argmax_bad += am != bm;
                // Check exact top-64 match (ids and bitwise logits)
                const int ktop = std::min(64, rows);
                std::iota(idx_a.begin(), idx_a.end(), 0);
                std::iota(idx_b.begin(), idx_b.end(), 0);
                auto cmp_a = [&](int u, int v) { return ac[u] != ac[v] ? ac[u] > ac[v] : u < v; };
                auto cmp_b = [&](int u, int v) { return bc[u] != bc[v] ? bc[u] > bc[v] : u < v; };
                std::partial_sort(idx_a.begin(), idx_a.begin() + ktop, idx_a.end(), cmp_a);
                std::partial_sort(idx_b.begin(), idx_b.begin() + ktop, idx_b.end(), cmp_b);
                for (int t = 0; t < ktop; ++t) {
                    if (idx_a[(size_t) t] != idx_b[(size_t) t] ||
                        std::memcmp(&ac[idx_a[(size_t) t]], &bc[idx_b[(size_t) t]], 4) != 0) {
                        ++topk_bad;
                        break;
                    }
                }
            }
            exact_rows[nc] = (double) n_exact / nc;
            long skip_bad = 0;
            if (nc == 4 || nc == 8 || nc == 9 || nc == 16 || nc == 40 || nc == 64) {
                const int kk = nc == 9 ? 8 : nc == 16 ? 10 : nc == 40 ? 21 : nc / 2;
                const int all = nc;
                ck(cudaMemcpy(d_cf, &kk, sizeof(int), cudaMemcpyHostToDevice), "col_from k");
                k::q80_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip k");
                std::vector<float> c((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(c.data(), y1, c.size() * 4, cudaMemcpyDeviceToHost), "c");
                skip_bad += std::memcmp(&c[(size_t) kk * (size_t) rows], &b[(size_t) kk * (size_t) rows],
                                        (size_t) (nc - kk) * (size_t) rows * 4) != 0;
                for (int col = 0; col < kk; ++col)
                    for (int r = 0; r < rows; ++r) {
                        const double ap = approx[(size_t) col * (size_t) rows + (size_t) r];
                        skip_bad += std::fabs((double) c[(size_t) col * (size_t) rows + (size_t) r] - ap) >
                                    2e-3 * (1.0 + std::fabs(ap));
                    }
                ck(cudaMemcpy(d_cf, &all, sizeof(int), cudaMemcpyHostToDevice), "col_from all");
                ck(cudaMemset(y1, 0xff, (size_t) nc * (size_t) rows * 4), "sentinel");
                k::q80_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip all");
                std::vector<uint32_t> u((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(u.data(), y1, u.size() * 4, cudaMemcpyDeviceToHost), "u");
                for (uint32_t v : u) skip_bad += v != 0xffffffffu;
                k::q80_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaStreamSynchronize(s), "after skip");
                ck(cudaMemcpy(c.data(), y1, c.size() * 4, cudaMemcpyDeviceToHost), "c2");
                skip_bad += std::memcmp(c.data(), b.data(), c.size() * 4) != 0;
            }
            // CUDA Graph capture & replay parity for representative solo + batch widths
            long graph_bad = 0;
            if (nc == 1 || nc == 6 || nc == 32 || nc == 64) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ck(cudaMemsetAsync(y1, 0, (size_t) nc * (size_t) rows * 4, s), "graph clear");
                ck(cudaStreamSynchronize(s), "graph clear sync");
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "begin capture");
                k::native_quantize_q8_1(x, xq, n_in, nc, s);
                k::q80_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaStreamEndCapture(s, &graph), "end capture");
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                ck(cudaGraphLaunch(exec, s), "graph launch 1");
                ck(cudaGraphLaunch(exec, s), "graph launch 2");
                ck(cudaStreamSynchronize(s), "graph sync");
                std::vector<float> g((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(g.data(), y1, g.size() * 4, cudaMemcpyDeviceToHost), "g down");
                graph_bad = std::memcmp(g.data(), b.data(), g.size() * 4) != 0 ? 1 : 0;
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
            }
            float tot[3] = {0, 0, 0};
            for (int it = 0; it < iters; ++it)
                for (int v = 0; v < 3; ++v) {
                    if (v == 2 && nc <= 8) continue;
                    ck(cudaMemsetAsync(flush, it, 256u << 20, s), "flush");
                    cudaEventRecord(e0, s);
                    if (v == 0) {
                        k::native_mmvq_set_fast_wide(false);
                        k::native_mmvq(8, w, xq, y0, n_in, rows, nc, s);
                    } else if (v == 1) {
                        k::q80_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                    } else {
                        k::native_mmvq_set_fast_wide(true);
                        k::native_mmvq(8, w, xq, y0, n_in, rows, nc, s);
                    }
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms;
                    cudaEventElapsedTime(&ms, e0, e1);
                    tot[v] += ms;
                }
            k::native_mmvq_set_fast_wide(false);
            const double u0 = iters > 0 ? 1e3 * tot[0] / iters : 0.0;
            const double u1 = iters > 0 ? 1e3 * tot[1] / iters : 0.0;
            const double u2 = iters > 0 && nc > 8 ? 1e3 * tot[2] / iters : 0.0;
            const bool no_prune = std::strcmp(set, "spread") == 0 && rows >= 4096 && exact_rows[nc] >= 0.5 * rows;
            const bool bad = missed || off_cpu || argmax_bad || topk_bad || width_bad || skip_bad || graph_bad || no_prune;
            if (nc > 8) {
                std::printf("%s n_in %d ncols %2d: %s (missed %ld, approx_err %ld, max_dev %.2e, argmax_bad %ld, "
                            "top64_bad %ld, width_bad %ld, skip_bad %ld, graph_bad %ld; exact/col %.0f%s) | "
                            "cold: mmvq_exact %6.1f us | mmvq_fast %6.1f us | q80_vhead %6.1f us | %.2fx vs exact, %.2fx vs fast\n",
                            set, n_in, nc, bad ? "FAIL" : "ok", missed, off_cpu, max_dev, argmax_bad, topk_bad,
                            width_bad, skip_bad, graph_bad, exact_rows[nc], no_prune ? " [NO PRUNING]" : "", u0, u2, u1,
                            u1 > 0.0 ? u0 / u1 : 0.0, u1 > 0.0 ? u2 / u1 : 0.0);
            } else {
                std::printf("%s n_in %d ncols %2d: %s (missed %ld, approx_err %ld, max_dev %.2e, argmax_bad %ld, "
                            "top64_bad %ld, width_bad %ld, skip_bad %ld, graph_bad %ld; exact/col %.0f%s) | "
                            "cold: mmvq_exact %6.1f us | q80_vhead %6.1f us | %.2fx\n",
                            set, n_in, nc, bad ? "FAIL" : "ok", missed, off_cpu, max_dev, argmax_bad, topk_bad,
                            width_bad, skip_bad, graph_bad, exact_rows[nc], no_prune ? " [NO PRUNING]" : "", u0, u1,
                            u1 > 0.0 ? u0 / u1 : 0.0);
            }
            if (bad) fail = 1;
        }
    };
    const float spread[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const float flat[8] = {0.02f, 1, 0.1f, 1, 0.3f, 1, 0.02f, 1};
    if (only.empty() || only == "spread") run_set("spread", spread);
    if (only.empty() || only == "flat") run_set("flat", flat);

    // End-to-end certified top-p (top_k=0, top_p=0.95) parity: q80_vhead + sample_vhead_topp (with exact fallback on
    // -1) vs full native_mmvq(8) + sample_tokens (sample_wide), across spiked spread columns, flat high-entropy
    // columns, min_p, temperature != 1.0, drawn_drafts, and CUDA Graph capture/replay.
    {
        constexpr int kNC = 8;
        if (!k::sampler_wide_reserve(rows, s) || !k::sample_vhead_topp_reserve(rows, kNC, s)) {
            std::fprintf(stderr, "top-p sampler reserve failed\n");
            fail = 1;
        } else {
            // Craft 8 activations: cols 0..3 spiked (strong alignment with a few weight rows -> sharp nucleus),
            // cols 4..7 flat/high-entropy (small scale or unspiked -> forces fallback or n_pruned==0).
            std::vector<float> dq_top((size_t) n_in);
            std::vector<float> hx_tp((size_t) kNC * (size_t) n_in);
            for (int c = 0; c < kNC; ++c) {
                if (c < 4) {
                    dequant_row(&hw[(size_t) (c * 17 + 3) * (size_t) xblk * kBlk], xblk, dq_top.data());
                    double n2 = 0.0;
                    for (int i = 0; i < n_in; ++i) n2 += (double) dq_top[(size_t) i] * (double) dq_top[(size_t) i];
                    const float inv = n2 > 0.0 ? (float) (std::sqrt((double) n_in) / std::sqrt(n2)) : 1.0f;
                    for (int i = 0; i < n_in; ++i)
                        hx_tp[(size_t) c * (size_t) n_in + (size_t) i] =
                            0.45f * hx0[(size_t) c * (size_t) n_in + (size_t) i] + 0.14f * dq_top[(size_t) i] * inv;
                } else {
                    const float sc = (c == 4 || c == 5) ? 0.55f : 0.02f;
                    for (int i = 0; i < n_in; ++i)
                        hx_tp[(size_t) c * (size_t) n_in + (size_t) i] =
                            hx0[(size_t) c * (size_t) n_in + (size_t) i] * sc;
                }
            }
            ck(cudaMemcpy(x, hx_tp.data(), hx_tp.size() * 4, cudaMemcpyHostToDevice), "x tp");
            k::native_quantize_q8_1(x, xq, n_in, kNC, s);
            k::native_mmvq_set_fast_wide(false);
            k::native_mmvq(8, w, xq, y0, n_in, rows, kNC, s);
            k::q80_vhead(proxy, w, xq, y1, n_in, rows, kNC, scratch, s);

            int *d_out_ref = nullptr, *d_out_vh = nullptr;
            ck(cudaMalloc(&d_out_ref, kNC * sizeof(int)), "out_ref");
            ck(cudaMalloc(&d_out_vh, kNC * sizeof(int)), "out_vh");

            auto check_topp_case = [&](const char* label, const k::SamplerParams& sp, bool check_graph) {
                k::sample_tokens(y0, kNC, rows, nullptr, 0, sp, d_out_ref, s);
                const bool launched =
                    k::sample_vhead_topp(y1, kNC, rows, sp, k::q80_vhead_certs(scratch), 0, d_out_vh, s);
                ck(cudaStreamSynchronize(s), "tp sync");
                std::vector<int> h_ref(kNC), h_vh(kNC);
                ck(cudaMemcpy(h_ref.data(), d_out_ref, kNC * sizeof(int), cudaMemcpyDeviceToHost), "ref down");
                ck(cudaMemcpy(h_vh.data(), d_out_vh, kNC * sizeof(int), cudaMemcpyDeviceToHost), "vh down");
                int n_cert = 0, n_fb = 0, mismatch = 0;
                for (int c = 0; c < kNC; ++c) {
                    if (h_vh[c] >= 0) {
                        ++n_cert;
                        if (h_vh[c] != h_ref[c]) ++mismatch;
                    } else {
                        ++n_fb;
                        // Exercise exact single-row fallback with shifted counter & drawn_drafts slices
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
                        k::sample_tokens(y0 + (size_t) c * (size_t) rows, 1, rows, nullptr, 0, sf, d_out_vh + c, s);
                        ck(cudaStreamSynchronize(s), "tp fb sync");
                        int fb_tok = -1;
                        ck(cudaMemcpy(&fb_tok, d_out_vh + c, sizeof(int), cudaMemcpyDeviceToHost), "tp fb down");
                        if (fb_tok != h_ref[c]) ++mismatch;
                    }
                }
                int graph_mismatch = 0;
                if (check_graph && launched) {
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t gx = nullptr;
                    ck(cudaMemsetAsync(d_out_vh, 0, kNC * sizeof(int), s), "tp gr clear");
                    ck(cudaStreamSynchronize(s), "tp gr clear sync");
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "tp gr begin");
                    k::q80_vhead(proxy, w, xq, y1, n_in, rows, kNC, scratch, s);
                    const bool gl =
                        k::sample_vhead_topp(y1, kNC, rows, sp, k::q80_vhead_certs(scratch), 0, d_out_vh, s);
                    ck(cudaStreamEndCapture(s, &gr), "tp gr end");
                    ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0), "tp gr inst");
                    ck(cudaGraphLaunch(gx, s), "tp gr run");
                    ck(cudaStreamSynchronize(s), "tp gr sync");
                    std::vector<int> h_gr(kNC);
                    ck(cudaMemcpy(h_gr.data(), d_out_vh, kNC * sizeof(int), cudaMemcpyDeviceToHost), "tp gr down");
                    if (!gl || h_gr != h_vh) graph_mismatch = 1;
                    cudaGraphExecDestroy(gx);
                    cudaGraphDestroy(gr);
                }
                const bool bad = !launched || mismatch != 0 || graph_mismatch != 0 || n_cert == 0;
                std::printf("top_p %s n_in %d: %s (certified %d/%d, fallback %d, mismatch %d, graph_bad %d)\n", label,
                            n_in, bad ? "FAIL" : "ok", n_cert, kNC, n_fb, mismatch, graph_mismatch);
                if (bad) fail = 1;
            };

            k::SamplerParams sp1{};
            sp1.top_k = 0;
            sp1.top_p = 0.95f;
            sp1.min_p = 0.0f;
            sp1.temperature = 1.0f;
            sp1.seed = 1234567ULL;
            sp1.counter = 42ULL;
            check_topp_case("k0_p095_t1", sp1, /*check_graph=*/true);

            k::SamplerParams sp2 = sp1;
            sp2.temperature = 0.7f;
            sp2.min_p = 0.05f;
            sp2.seed = 9876543ULL;
            check_topp_case("k0_p095_mp005_t07", sp2, /*check_graph=*/false);

            // Drawn drafts (speculative sampling): cover both draft acceptance (cols 0, 2) and residual draw
            // (cols 1, 3), plus shifted fallback on flat cols 4..7.
            constexpr int kQN = 8;
            std::vector<int> h_drafts(kNC, 0), h_qids((size_t) kNC * kQN, 0);
            std::vector<float> h_qp((size_t) kNC * kQN, 0.0f);
            for (int c = 0; c < kNC; ++c) {
                const int spiked_id = (c < 4) ? (c * 17 + 3) : (c * 5 + 1);
                const bool force_reject = (c & 1) != 0;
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
            ck(cudaMemcpy(d_drafts, h_drafts.data(), h_drafts.size() * sizeof(int), cudaMemcpyHostToDevice), "drafts up");
            ck(cudaMemcpy(d_qids, h_qids.data(), h_qids.size() * sizeof(int), cudaMemcpyHostToDevice), "qids up");
            ck(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * sizeof(float), cudaMemcpyHostToDevice), "qp up");

            k::SamplerParams sp3 = sp1;
            sp3.seed = 2468135ULL;
            sp3.counter = 100ULL;
            sp3.draw_drafts = true;
            sp3.drafts = d_drafts;
            sp3.q_ids = d_qids;
            sp3.q_p = d_qp;
            sp3.q_n = kQN;
            sp3.n_drawn = kNC;
            check_topp_case("k0_p095_drawn_drafts", sp3, /*check_graph=*/false);

            cudaFree(d_drafts);
            cudaFree(d_qids);
            cudaFree(d_qp);
            cudaFree(d_out_ref);
            cudaFree(d_out_vh);
        }
    }

    k::native_mmvq_set_fast_wide(prev_fw);
    std::printf("%s\n", fail ? "q80_vproxy_parity: FAIL" : "q80_vproxy_parity: OK");
    return fail;
}
