// tests/kernels/dense_tc_q8_parity.cpp - GPU parity for shared Q8_0 dense_tc, dense_tc_pair, dense_sk_q8 (including
// n_in % 512 == 256 shapes and sm_86+), and fused native_swiglu_clamped_quantize_q8_1.
//
//     dense_tc_q8_parity [--bench]
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    return false;
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return static_cast<uint16_t>(((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

double h2f(uint16_t h) {
    const int e = (h >> 10) & 31;
    const int m = h & 1023;
    const double v = e == 0 ? std::ldexp(static_cast<double>(m), -24)
                            : std::ldexp(static_cast<double>(1024 + m), e - 25);
    return (h >> 15) ? -v : v;
}

std::vector<uint8_t> make_q80_weights(int n_in, int n_out, std::mt19937& rng) {
    const std::size_t wb = k::native_mmvq_weight_bytes(8, n_in, n_out);
    std::vector<uint8_t> w(wb);
    for (auto& b : w) b = static_cast<uint8_t>(rng() & 0xffu);
    const std::size_t nb = wb / 34;
    for (std::size_t i = 0; i < nb; ++i) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[i * 34], &h, 2);
    }
    return w;
}

double cpu_q80_dot(const uint8_t* w_row, const uint8_t* xq_col, int n_in) {
    const int nb = n_in / 32;
    double sum = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w_row + static_cast<std::size_t>(b) * 34;
        const uint8_t* xb = xq_col + static_cast<std::size_t>(b) * 36;
        uint16_t dwh = 0, dxh = 0;
        std::memcpy(&dwh, wb, 2);
        std::memcpy(&dxh, xb, 2);
        long dot = 0;
        for (int i = 0; i < 32; ++i) dot += static_cast<long>(static_cast<int8_t>(wb[2 + i])) *
                                            static_cast<int8_t>(xb[4 + i]);
        sum += h2f(dwh) * h2f(dxh) * static_cast<double>(dot);
    }
    return sum;
}

struct Shape {
    const char* name;
    int n_in;
    int n_out;
};

constexpr Shape kShapes[] = {
    {"5120->1280", 5120, 1280},
    {"1280->32768", 1280, 32768},
    {"5120->2304", 5120, 2304},
    {"2304->5120", 2304, 5120},
    {"8192->5120", 8192, 5120},
    {"2048->4096", 2048, 4096},
};

constexpr int kWidths[] = {1, 4, 6, 12, 16, 24, 32};

bool check_shape(const Shape& sh, cudaStream_t s) {
    constexpr int kMaxT = 32;
    std::mt19937 rng(12345u + static_cast<unsigned>(sh.n_in) * 17u + static_cast<unsigned>(sh.n_out));
    const std::vector<uint8_t> hw = make_q80_weights(sh.n_in, sh.n_out, rng);
    std::vector<float> hx(static_cast<std::size_t>(kMaxT) * sh.n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : hx) v = nd(rng);

    const std::size_t qcol = k::native_q8_1_bytes(sh.n_in, 1);
    const std::size_t ybytes = static_cast<std::size_t>(kMaxT) * sh.n_out * sizeof(float);
    void *dw = nullptr, *xq = nullptr, *xrep = nullptr;
    float *dx = nullptr, *ynat = nullptr, *ygot = nullptr;
    if (!ck(cudaMalloc(&dw, hw.size()), "malloc w") || !ck(cudaMalloc(&xq, qcol * kMaxT), "malloc xq") ||
        !ck(cudaMalloc(&xrep, qcol * kMaxT), "malloc xrep") ||
        !ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "malloc dx") ||
        !ck(cudaMalloc(&ynat, ybytes), "malloc ynat") || !ck(cudaMalloc(&ygot, ybytes), "malloc ygot")) {
        cudaFree(dw); cudaFree(xq); cudaFree(xrep); cudaFree(dx); cudaFree(ynat); cudaFree(ygot);
        return false;
    }

    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    k::native_quantize_q8_1(dx, xq, sh.n_in, kMaxT, s);

    std::vector<uint8_t> hxq(qcol * kMaxT);
    cudaMemcpyAsync(hxq.data(), xq, hxq.size(), cudaMemcpyDeviceToHost, s);
    // Replicated column 0 across all kMaxT positions for position-invariance checks.
    for (int j = 0; j < kMaxT; ++j)
        cudaMemcpyAsync(static_cast<uint8_t*>(xrep) + j * qcol, xq, qcol, cudaMemcpyDeviceToDevice, s);

    for (int j = 0; j < kMaxT; ++j) {
        k::native_mmvq(8, dw, static_cast<const uint8_t*>(xq) + j * qcol,
                       ynat + static_cast<std::size_t>(j) * sh.n_out, sh.n_in, sh.n_out, 1, s);
    }
    if (!ck(cudaStreamSynchronize(s), "prep")) return false;

    std::vector<float> hnat(static_cast<std::size_t>(kMaxT) * sh.n_out);
    cudaMemcpy(hnat.data(), ynat, ybytes, cudaMemcpyDeviceToHost);

    // Sample up to 512 rows evenly across n_out for the CPU float64 oracle.
    std::vector<int> sample_rows;
    const int step = std::max(1, sh.n_out / 512);
    for (int r = 0; r < sh.n_out; r += step) sample_rows.push_back(r);
    if (sample_rows.back() != sh.n_out - 1) sample_rows.push_back(sh.n_out - 1);
    const std::size_t row_bytes = static_cast<std::size_t>(sh.n_in / 32) * 34;
    std::vector<double> cpu_ref(static_cast<std::size_t>(kMaxT) * sample_rows.size());
    for (int j = 0; j < kMaxT; ++j)
        for (std::size_t si = 0; si < sample_rows.size(); ++si)
            cpu_ref[static_cast<std::size_t>(j) * sample_rows.size() + si] =
                cpu_q80_dot(&hw[static_cast<std::size_t>(sample_rows[si]) * row_bytes], &hxq[j * qcol], sh.n_in);

    bool ok = true;

    // 1. dense_sk_q8 across all four layout trees and all T in kWidths.
    if (!k::dense_sk_q8_supported(sh.n_in, 1, sh.n_out, 0, dw, nullptr, xq)) {
        std::printf("%-12s FAIL: dense_sk_q8_supported returned false\n", sh.name);
        ok = false;
    }
    const k::DenseTcLayout layouts[] = {k::DenseTcLayout::tile, k::DenseTcLayout::one,
                                        k::DenseTcLayout::split1, k::DenseTcLayout::split2};
    for (const auto lay : layouts) {
        std::vector<float> base(static_cast<std::size_t>(kMaxT) * sh.n_out);
        cudaMemsetAsync(ygot, 0xff, ybytes, s);
        k::dense_sk_q8(lay, dw, ygot, sh.n_out, nullptr, nullptr, 0, xq, sh.n_in, kMaxT, s);
        cudaMemcpyAsync(base.data(), ygot, ybytes, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "sk_q8 base")) return false;

        long long width_diff = 0, pos_diff = 0, nonfinite = 0;
        for (float v : base) nonfinite += !std::isfinite(v);
        for (int T : kWidths) {
            cudaMemsetAsync(ygot, 0xff, ybytes, s);
            k::dense_sk_q8(lay, dw, ygot, sh.n_out, nullptr, nullptr, 0, xq, sh.n_in, T, s);
            std::vector<float> cur(static_cast<std::size_t>(T) * sh.n_out);
            cudaMemcpyAsync(cur.data(), ygot, cur.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            if (!ck(cudaStreamSynchronize(s), "sk_q8 T")) return false;
            if (std::memcmp(cur.data(), base.data(), cur.size() * sizeof(float)) != 0) ++width_diff;
        }
        // Position invariance: column 0 placed at every position 0..kMaxT-1.
        cudaMemsetAsync(ygot, 0xff, ybytes, s);
        k::dense_sk_q8(lay, dw, ygot, sh.n_out, nullptr, nullptr, 0, xrep, sh.n_in, kMaxT, s);
        std::vector<float> ypos(static_cast<std::size_t>(kMaxT) * sh.n_out);
        cudaMemcpyAsync(ypos.data(), ygot, ybytes, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "sk_q8 pos")) return false;
        for (int j = 0; j < kMaxT; ++j)
            if (std::memcmp(&ypos[static_cast<std::size_t>(j) * sh.n_out], base.data(),
                            static_cast<std::size_t>(sh.n_out) * sizeof(float)) != 0)
                ++pos_diff;

        double max_nat = 0.0, max_nat_ref = 0.0, max_cpu = 0.0, max_cpu_ref = 0.0;
        for (std::size_t i = 0; i < base.size(); ++i) {
            max_nat = std::max(max_nat, std::fabs(static_cast<double>(base[i]) - static_cast<double>(hnat[i])));
            max_nat_ref = std::max(max_nat_ref, std::fabs(static_cast<double>(hnat[i])));
        }
        for (int j = 0; j < kMaxT; ++j)
            for (std::size_t si = 0; si < sample_rows.size(); ++si) {
                const double ref = cpu_ref[static_cast<std::size_t>(j) * sample_rows.size() + si];
                const double got = static_cast<double>(base[static_cast<std::size_t>(j) * sh.n_out + sample_rows[si]]);
                max_cpu = std::max(max_cpu, std::fabs(got - ref));
                max_cpu_ref = std::max(max_cpu_ref, std::fabs(ref));
            }
        const double rel_nat = max_nat / std::max(max_nat_ref, 1e-30);
        const double rel_cpu = max_cpu / std::max(max_cpu_ref, 1e-30);
        const bool pass = width_diff == 0 && pos_diff == 0 && nonfinite == 0 && rel_nat < 1e-4 && rel_cpu < 1e-4;
        if (lay == k::DenseTcLayout::split1 || !pass) {
            std::printf("sk_q8 %-11s tree=%d: width/pos/nan=%lld/%lld/%lld  vs native max=%.2e (rel=%.2e)  "
                        "vs f64 max=%.2e (rel=%.2e)  %s\n",
                        sh.name, static_cast<int>(lay), width_diff, pos_diff, nonfinite,
                        max_nat, rel_nat, max_cpu, rel_cpu, pass ? "PASS" : "FAIL");
        }
        ok = ok && pass;
    }

    // 2. dense_tc for n_in % 512 == 0: bitwise invariant across T = 1, 4, 6, 16, 32 and matches dense_sk_q8.
    if (sh.n_in % 512 == 0) {
        if (!k::dense_tc_supported(8, sh.n_in, sh.n_out, dw)) {
            std::printf("dtc   %-11s FAIL: dense_tc_supported returned false\n", sh.name);
            ok = false;
        }
        std::vector<float> base(static_cast<std::size_t>(kMaxT) * sh.n_out);
        cudaMemsetAsync(ygot, 0xff, ybytes, s);
        k::dense_tc(8, dw, xq, ygot, sh.n_in, sh.n_out, kMaxT, s);
        cudaMemcpyAsync(base.data(), ygot, ybytes, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "dtc base")) return false;

        long long width_diff = 0, pos_diff = 0, nonfinite = 0;
        for (float v : base) nonfinite += !std::isfinite(v);
        for (int T : kWidths) {
            cudaMemsetAsync(ygot, 0xff, ybytes, s);
            k::dense_tc(8, dw, xq, ygot, sh.n_in, sh.n_out, T, s);
            std::vector<float> cur(static_cast<std::size_t>(T) * sh.n_out);
            cudaMemcpyAsync(cur.data(), ygot, cur.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            if (!ck(cudaStreamSynchronize(s), "dtc T")) return false;
            if (std::memcmp(cur.data(), base.data(), cur.size() * sizeof(float)) != 0) ++width_diff;
        }
        cudaMemsetAsync(ygot, 0xff, ybytes, s);
        k::dense_tc(8, dw, xrep, ygot, sh.n_in, sh.n_out, kMaxT, s);
        std::vector<float> ypos(static_cast<std::size_t>(kMaxT) * sh.n_out);
        cudaMemcpyAsync(ypos.data(), ygot, ybytes, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "dtc pos")) return false;
        for (int j = 0; j < kMaxT; ++j)
            if (std::memcmp(&ypos[static_cast<std::size_t>(j) * sh.n_out], base.data(),
                            static_cast<std::size_t>(sh.n_out) * sizeof(float)) != 0)
                ++pos_diff;

        double max_nat = 0.0, max_nat_ref = 0.0, max_cpu = 0.0, max_cpu_ref = 0.0;
        for (std::size_t i = 0; i < base.size(); ++i) {
            max_nat = std::max(max_nat, std::fabs(static_cast<double>(base[i]) - static_cast<double>(hnat[i])));
            max_nat_ref = std::max(max_nat_ref, std::fabs(static_cast<double>(hnat[i])));
        }
        for (int j = 0; j < kMaxT; ++j)
            for (std::size_t si = 0; si < sample_rows.size(); ++si) {
                const double ref = cpu_ref[static_cast<std::size_t>(j) * sample_rows.size() + si];
                const double got = static_cast<double>(base[static_cast<std::size_t>(j) * sh.n_out + sample_rows[si]]);
                max_cpu = std::max(max_cpu, std::fabs(got - ref));
                max_cpu_ref = std::max(max_cpu_ref, std::fabs(ref));
            }
        const double rel_nat = max_nat / std::max(max_nat_ref, 1e-30);
        const double rel_cpu = max_cpu / std::max(max_cpu_ref, 1e-30);
        const bool pass = width_diff == 0 && pos_diff == 0 && nonfinite == 0 && rel_nat < 1e-4 && rel_cpu < 1e-4;
        std::printf("dtc   %-11s lay=%d:  width/pos/nan=%lld/%lld/%lld  vs native max=%.2e (rel=%.2e)  "
                    "vs f64 max=%.2e (rel=%.2e)  %s\n",
                    sh.name, static_cast<int>(k::dense_tc_layout(8, sh.n_in, sh.n_out, dw)),
                    width_diff, pos_diff, nonfinite, max_nat, rel_nat, max_cpu, rel_cpu, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    cudaFree(dw); cudaFree(xq); cudaFree(xrep); cudaFree(dx); cudaFree(ynat); cudaFree(ygot);
    return ok;
}

bool check_pairs(cudaStream_t s) {
    constexpr int kMaxT = 32;
    struct PairCase {
        const char* name;
        int n_in, n_out0, n_out1;
        bool test_dense_tc_pair;
    };
    const PairCase cases[] = {
        {"5120->2304+2304", 5120, 2304, 2304, false},
        {"2304->5120+5120", 2304, 5120, 5120, false},
        {"2048->4096+4096", 2048, 4096, 4096, true},
    };
    bool ok = true;
    for (const auto& c : cases) {
        std::mt19937 rng(777u + static_cast<unsigned>(c.n_in));
        const auto w0 = make_q80_weights(c.n_in, c.n_out0, rng);
        const auto w1 = make_q80_weights(c.n_in, c.n_out1, rng);
        std::vector<float> hx(static_cast<std::size_t>(kMaxT) * c.n_in);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : hx) v = nd(rng);
        const std::size_t qcol = k::native_q8_1_bytes(c.n_in, 1);
        void *dw0 = nullptr, *dw1 = nullptr, *xq = nullptr;
        float *dx = nullptr, *y0 = nullptr, *y1 = nullptr, *r0 = nullptr, *r1 = nullptr;
        if (!ck(cudaMalloc(&dw0, w0.size()), "pair w0") || !ck(cudaMalloc(&dw1, w1.size()), "pair w1") ||
            !ck(cudaMalloc(&xq, qcol * kMaxT), "pair xq") ||
            !ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "pair dx") ||
            !ck(cudaMalloc(&y0, static_cast<std::size_t>(kMaxT) * c.n_out0 * 4), "pair y0") ||
            !ck(cudaMalloc(&y1, static_cast<std::size_t>(kMaxT) * c.n_out1 * 4), "pair y1") ||
            !ck(cudaMalloc(&r0, static_cast<std::size_t>(kMaxT) * c.n_out0 * 4), "pair r0") ||
            !ck(cudaMalloc(&r1, static_cast<std::size_t>(kMaxT) * c.n_out1 * 4), "pair r1")) {
            return false;
        }
        cudaMemcpy(dw0, w0.data(), w0.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dw1, w1.data(), w1.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        k::native_quantize_q8_1(dx, xq, c.n_in, kMaxT, s);

        // Single-matrix reference via dense_sk_q8(split1) vs paired dense_sk_q8(split1).
        k::dense_sk_q8(k::DenseTcLayout::split1, dw0, r0, c.n_out0, nullptr, nullptr, 0, xq, c.n_in, kMaxT, s);
        k::dense_sk_q8(k::DenseTcLayout::split1, dw1, r1, c.n_out1, nullptr, nullptr, 0, xq, c.n_in, kMaxT, s);
        std::vector<float> hr0(static_cast<std::size_t>(kMaxT) * c.n_out0);
        std::vector<float> hr1(static_cast<std::size_t>(kMaxT) * c.n_out1);
        cudaMemcpyAsync(hr0.data(), r0, hr0.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(hr1.data(), r1, hr1.size() * 4, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "pair ref")) return false;

        long long diff = 0;
        for (int T : kWidths) {
            cudaMemsetAsync(y0, 0xff, hr0.size() * 4, s);
            cudaMemsetAsync(y1, 0xff, hr1.size() * 4, s);
            k::dense_sk_q8(k::DenseTcLayout::split1, dw0, y0, c.n_out0, dw1, y1, c.n_out1, xq, c.n_in, T, s);
            std::vector<float> g0(static_cast<std::size_t>(T) * c.n_out0);
            std::vector<float> g1(static_cast<std::size_t>(T) * c.n_out1);
            cudaMemcpyAsync(g0.data(), y0, g0.size() * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(g1.data(), y1, g1.size() * 4, cudaMemcpyDeviceToHost, s);
            if (!ck(cudaStreamSynchronize(s), "pair sk_q8")) return false;
            diff += std::memcmp(g0.data(), hr0.data(), g0.size() * 4) != 0;
            diff += std::memcmp(g1.data(), hr1.data(), g1.size() * 4) != 0;
        }
        std::printf("sk_q8 pair %-15s: bitwise vs single across T=1,4,6,16,32: %s (%lld)\n",
                    c.name, diff == 0 ? "PASS" : "FAIL", diff);
        ok = ok && (diff == 0);

        if (c.test_dense_tc_pair) {
            std::vector<float> b0(hr0.size()), b1(hr1.size());
            k::dense_tc_pair(8, dw0, y0, c.n_out0, 8, dw1, y1, c.n_out1, xq, c.n_in, kMaxT, s);
            cudaMemcpyAsync(b0.data(), y0, b0.size() * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(b1.data(), y1, b1.size() * 4, cudaMemcpyDeviceToHost, s);
            if (!ck(cudaStreamSynchronize(s), "dtc pair base")) return false;
            long long pdiff = 0;
            for (int T : kWidths) {
                cudaMemsetAsync(y0, 0xff, b0.size() * 4, s);
                cudaMemsetAsync(y1, 0xff, b1.size() * 4, s);
                k::dense_tc_pair(8, dw0, y0, c.n_out0, 8, dw1, y1, c.n_out1, xq, c.n_in, T, s);
                std::vector<float> g0(static_cast<std::size_t>(T) * c.n_out0);
                std::vector<float> g1(static_cast<std::size_t>(T) * c.n_out1);
                cudaMemcpyAsync(g0.data(), y0, g0.size() * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(g1.data(), y1, g1.size() * 4, cudaMemcpyDeviceToHost, s);
                if (!ck(cudaStreamSynchronize(s), "dtc pair T")) return false;
                pdiff += std::memcmp(g0.data(), b0.data(), g0.size() * 4) != 0;
                pdiff += std::memcmp(g1.data(), b1.data(), g1.size() * 4) != 0;
            }
            std::printf("dtc   pair %-15s: bitwise across T=1,4,6,16,32: %s (%lld)\n",
                        c.name, pdiff == 0 ? "PASS" : "FAIL", pdiff);
            ok = ok && (pdiff == 0);
        }
        cudaFree(dw0); cudaFree(dw1); cudaFree(xq); cudaFree(dx);
        cudaFree(y0); cudaFree(y1); cudaFree(r0); cudaFree(r1);
    }
    return ok;
}

bool check_swiglu_clamped_q8_1(cudaStream_t s) {
    constexpr int kNin = 2304;
    constexpr int kMaxT = 32;
    constexpr float kLimit = 7.0f;
    std::mt19937 rng(98765u);
    std::normal_distribution<float> nd(0.0f, 5.0f);   // wide enough to exercise clamping past +-7
    std::vector<float> hg(static_cast<std::size_t>(kMaxT) * kNin);
    std::vector<float> hu(static_cast<std::size_t>(kMaxT) * kNin);
    for (float& v : hg) v = nd(rng);
    for (float& v : hu) v = nd(rng);

    const std::size_t qbytes = k::native_q8_1_bytes(kNin, kMaxT);
    const std::size_t qcol = k::native_q8_1_bytes(kNin, 1);
    float *dg = nullptr, *du = nullptr, *dh = nullptr;
    void *xq_fused = nullptr, *xq_ref = nullptr;
    if (!ck(cudaMalloc(&dg, hg.size() * 4), "sg dg") || !ck(cudaMalloc(&du, hu.size() * 4), "sg du") ||
        !ck(cudaMalloc(&dh, hg.size() * 4), "sg dh") || !ck(cudaMalloc(&xq_fused, qbytes), "sg qf") ||
        !ck(cudaMalloc(&xq_ref, qbytes), "sg qr")) {
        return false;
    }
    cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(du, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    // 1. limit == 0.0f must be bitwise identical to native_swiglu_quantize_q8_1.
    k::native_swiglu_clamped_quantize_q8_1(dg, du, 0.0f, xq_fused, kNin, kMaxT, s);
    k::native_swiglu_quantize_q8_1(dg, du, xq_ref, kNin, kMaxT, s);
    std::vector<uint8_t> hf(qbytes), hr(qbytes);
    cudaMemcpyAsync(hf.data(), xq_fused, qbytes, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(hr.data(), xq_ref, qbytes, cudaMemcpyDeviceToHost, s);
    if (!ck(cudaStreamSynchronize(s), "sg limit0")) return false;
    const bool eq0 = (hf == hr);

    // 2. limit == 7.0f vs two-step (swiglu_clamped + native_quantize_q8_1) and CPU double reference.
    k::native_swiglu_clamped_quantize_q8_1(dg, du, kLimit, xq_fused, kNin, kMaxT, s);
    k::swiglu_clamped(dg, du, kLimit, dh, kMaxT, kNin, kNin, s);
    k::native_quantize_q8_1(dh, xq_ref, kNin, kMaxT, s);
    cudaMemcpyAsync(hf.data(), xq_fused, qbytes, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(hr.data(), xq_ref, qbytes, cudaMemcpyDeviceToHost, s);
    if (!ck(cudaStreamSynchronize(s), "sg limit7")) return false;

    // Width invariance across T = 1, 4, 6, 16, 32.
    long long width_diff = 0;
    for (int T : kWidths) {
        std::vector<uint8_t> cur(qcol * T);
        cudaMemsetAsync(xq_ref, 0xff, qcol * T, s);
        k::native_swiglu_clamped_quantize_q8_1(dg, du, kLimit, xq_ref, kNin, T, s);
        cudaMemcpyAsync(cur.data(), xq_ref, qcol * T, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "sg T")) return false;
        if (std::memcmp(cur.data(), hf.data(), qcol * T) != 0) ++width_diff;
    }

    // Compare dequantized values of fused vs two-step and vs double reference.
    double max_2step = 0.0, max_cpu = 0.0, max_ref = 0.0;
    const int nblk = (kMaxT * kNin) / 32;
    for (int b = 0; b < nblk; ++b) {
        uint16_t df_h = 0, dr_h = 0;
        std::memcpy(&df_h, &hf[static_cast<std::size_t>(b) * 36], 2);
        std::memcpy(&dr_h, &hr[static_cast<std::size_t>(b) * 36], 2);
        const double df = h2f(df_h), dr = h2f(dr_h);
        for (int i = 0; i < 32; ++i) {
            const int idx = b * 32 + i;
            const double gv = std::min(static_cast<double>(hg[idx]), static_cast<double>(kLimit));
            const double uv = std::clamp(static_cast<double>(hu[idx]), -static_cast<double>(kLimit),
                                         static_cast<double>(kLimit));
            const double exact = (gv / (1.0 + std::exp(-gv))) * uv;
            const double vf = df * static_cast<double>(static_cast<int8_t>(hf[static_cast<std::size_t>(b) * 36 + 4 + i]));
            const double vr = dr * static_cast<double>(static_cast<int8_t>(hr[static_cast<std::size_t>(b) * 36 + 4 + i]));
            max_2step = std::max(max_2step, std::fabs(vf - vr));
            max_cpu = std::max(max_cpu, std::fabs(vf - exact));
            max_ref = std::max(max_ref, std::fabs(exact));
        }
    }
    const bool pass = eq0 && width_diff == 0 && (max_2step / std::max(max_ref, 1e-30) < 1e-2) &&
                      (max_cpu / std::max(max_ref, 1e-30) < 1e-2);
    std::printf("swiglu_clamped_q8_1 n_in=%d: limit0_bitwise=%s width_diff=%lld vs_2step=%.2e vs_f64=%.2e (rel=%.2e) %s\n",
                kNin, eq0 ? "yes" : "NO", width_diff, max_2step, max_cpu, max_cpu / std::max(max_ref, 1e-30),
                pass ? "PASS" : "FAIL");
    cudaFree(dg); cudaFree(du); cudaFree(dh); cudaFree(xq_fused); cudaFree(xq_ref);
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    (void) argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("dense_tc_q8_parity: no CUDA device, skipped\n");
        return 77;
    }
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) {
        std::printf("dense_tc_q8_parity: requires sm_80+ (device cc %d.x), skipped\n", major);
        return 77;
    }
    cudaStream_t s = nullptr;
    if (!ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream")) return 1;

    bool ok = true;
    for (const auto& sh : kShapes) ok = check_shape(sh, s) && ok;
    ok = check_pairs(s) && ok;
    ok = check_swiglu_clamped_q8_1(s) && ok;

    cudaStreamDestroy(s);
    std::printf("dense_tc_q8_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
