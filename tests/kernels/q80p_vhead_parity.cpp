// tests/kernels/q80p_vhead_parity.cpp - GPU parity for shared bit-planed Q8_0 verify head (q80p_vhead) at n_in = 5120
// (n_vocab = 129280 by default): pack/unpack round-trip, q80p_mmvq (rows and wide passes) vs CPU chain reference and
// float64, and q80p_vhead two-stage screening/rescoring exact top-K contract at K = 0, 1, 20, 64.
//
//     q80p_vhead_parity [n_vocab]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80p_vhead.hpp"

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
#include <thread>
#include <vector>

namespace k = basalt::kernels;

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    return false;
}

constexpr int kNin = 5120;
constexpr int kNb = kNin / 32;   // 160
constexpr int kBlk = 34;
constexpr std::size_t kRowBytes = static_cast<std::size_t>(kNb) * kBlk;

void quantize_row(const float* w, uint8_t* out) {
    for (int b = 0; b < kNb; ++b) {
        float amax = 0.0f;
        for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[b * 32 + l]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const __half dh = __float2half(d);
        std::memcpy(out + static_cast<std::size_t>(b) * kBlk, &dh, 2);
        for (int l = 0; l < 32; ++l) {
            out[static_cast<std::size_t>(b) * kBlk + 2 + l] =
                static_cast<uint8_t>(static_cast<int8_t>(std::lround(w[b * 32 + l] * id)));
        }
    }
}

float chain_ref(const uint8_t* row, const uint8_t* xq) {
    float st[32];
    for (int s = 0; s < 32; ++s) {
        float acc = 0.0f;
        bool first = true;
        for (int b = s; b < kNb; b += 32) {
            __half dw, dx;
            std::memcpy(&dw, row + static_cast<std::size_t>(b) * kBlk, 2);
            std::memcpy(&dx, xq + static_cast<std::size_t>(b) * 36, 2);
            int si = 0;
            for (int l = 0; l < 32; ++l) {
                si += static_cast<int>(static_cast<int8_t>(row[static_cast<std::size_t>(b) * kBlk + 2 + l])) *
                      static_cast<int>(static_cast<int8_t>(xq[static_cast<std::size_t>(b) * 36 + 4 + l]));
            }
            const float dd = __half2float(dw) * __half2float(dx);
            acc = first ? dd * static_cast<float>(si) : std::fmaf(dd, static_cast<float>(si), acc);
            first = false;
        }
        st[s] = acc;
    }
    for (int o = 16; o > 0; o >>= 1)
        for (int s = 0; s < o; ++s) st[s] = st[s] + st[s + o];
    return st[0];
}

double dot_f64(const uint8_t* row, const uint8_t* xq) {
    double sum = 0.0;
    for (int b = 0; b < kNb; ++b) {
        __half dw, dx;
        std::memcpy(&dw, row + static_cast<std::size_t>(b) * kBlk, 2);
        std::memcpy(&dx, xq + static_cast<std::size_t>(b) * 36, 2);
        long long si = 0;
        for (int l = 0; l < 32; ++l) {
            si += static_cast<long long>(static_cast<int8_t>(row[static_cast<std::size_t>(b) * kBlk + 2 + l])) *
                  static_cast<int8_t>(xq[static_cast<std::size_t>(b) * 36 + 4 + l]);
        }
        sum += static_cast<double>(__half2float(dw)) * static_cast<double>(__half2float(dx)) * static_cast<double>(si);
    }
    return sum;
}

std::vector<int> top_ids(const float* y, int rows, int n) {
    std::vector<int> id(static_cast<std::size_t>(rows));
    std::iota(id.begin(), id.end(), 0);
    std::partial_sort(id.begin(), id.begin() + n, id.end(),
                      [&](int a, int b) { return y[a] > y[b] || (y[a] == y[b] && a < b); });
    id.resize(static_cast<std::size_t>(n));
    return id;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("q80p_vhead_parity: no CUDA device, skipped\n");
        return 77;
    }
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) {
        std::printf("q80p_vhead_parity: requires sm_80+ (device cc %d.x), skipped\n", major);
        return 77;
    }

    const int rows = argc > 1 ? std::atoi(argv[1]) : 129280;
    constexpr int kMaxVheadT = 8;
    constexpr int kWideT = 16;

    if (!k::q80p_supported(kNin, 1) || !k::q80p_supported(kNin, kMaxVheadT)) {
        std::fprintf(stderr, "q80p_vhead_parity: q80p_supported(5120, 1..8) returned false\n");
        return 1;
    }

    cudaStream_t s = nullptr;
    if (!ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream")) return 1;

    std::mt19937_64 rng(5120u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx(static_cast<std::size_t>(kWideT) * kNin);
    for (float& v : hx) v = nd(rng);

    std::vector<uint8_t> hw(static_cast<std::size_t>(rows) * kRowBytes);
    // Fill weights quickly in parallel, leaning 64 rows per column toward each column for realistic logit spread.
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    {
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nt; ++t) {
            th.emplace_back([&, t] {
                std::mt19937_64 trng(5120u + 131u * t);
                std::normal_distribution<float> tnd(0.0f, 0.02f);
                std::vector<float> row(kNin);
                for (int r = static_cast<int>(t); r < rows; r += static_cast<int>(nt)) {
                    for (int i = 0; i < kNin; ++i) row[i] = tnd(trng);
                    if (r < kMaxVheadT * 64) {
                        const int c = r / 64;
                        const float gain = 0.01f + 0.03f * static_cast<float>(r % 64) / 63.0f;
                        for (int i = 0; i < kNin; ++i) row[i] += gain * hx[static_cast<std::size_t>(c) * kNin + i];
                    }
                    quantize_row(row.data(), &hw[static_cast<std::size_t>(r) * kRowBytes]);
                }
            });
        }
        for (auto& x : th) x.join();
    }

    const std::size_t xbytes = k::native_q8_1_bytes(kNin, kWideT);
    const std::size_t xcol = k::native_q8_1_bytes(kNin, 1);
    void *dw = nullptr, *xq = nullptr, *scr = nullptr;
    float *dxf = nullptr, *dy = nullptr, *dnat = nullptr;
    int* dk = nullptr;
    if (!ck(cudaMalloc(&dw, hw.size()), "malloc w") || !ck(cudaMalloc(&xq, xbytes), "malloc xq") ||
        !ck(cudaMalloc(&scr, k::q80p_vhead_scratch_bytes()), "malloc scr") ||
        !ck(cudaMalloc(&dxf, hx.size() * sizeof(float)), "malloc xf") ||
        !ck(cudaMalloc(&dy, static_cast<std::size_t>(kWideT) * rows * sizeof(float)), "malloc dy") ||
        !ck(cudaMalloc(&dnat, static_cast<std::size_t>(rows) * sizeof(float)), "malloc dnat") ||
        !ck(cudaMalloc(&dk, sizeof(int)), "malloc dk")) {
        return 1;
    }

    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxf, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(scr, 0, k::q80p_vhead_scratch_bytes());
    cudaDeviceSynchronize();

    k::native_quantize_q8_1(dxf, xq, kNin, kWideT, s);
    k::native_mmvq(8, dw, xq, dnat, kNin, rows, 1, s);
    std::vector<uint8_t> hxq(xbytes);
    std::vector<float> hnat0(static_cast<std::size_t>(rows));
    cudaMemcpyAsync(hxq.data(), xq, xbytes, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(hnat0.data(), dnat, hnat0.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (!ck(cudaStreamSynchronize(s), "prep")) return 1;

    bool ok = true;

    // 1. Pack / unpack round-trip bitwise identity.
    k::q80p_pack(dw, kNin, rows, s);
    k::q80p_unpack(dw, kNin, rows, s);
    std::vector<uint8_t> roundtrip(hw.size());
    cudaMemcpyAsync(roundtrip.data(), dw, hw.size(), cudaMemcpyDeviceToHost, s);
    if (!ck(cudaStreamSynchronize(s), "unpack")) return 1;
    const bool rt_ok = (roundtrip == hw);
    std::printf("q80p pack/unpack (n_in=%d, rows=%d): %s\n", kNin, rows, rt_ok ? "PASS" : "FAIL");
    ok = ok && rt_ok;

    // Re-pack for all subsequent tests.
    k::q80p_pack(dw, kNin, rows, s);
    if (!ck(cudaStreamSynchronize(s), "repack")) return 1;

    // 2. Exact CPU chain_ref table on sampled rows + full table for vhead columns via q80p_mmvq(T=1).
    std::vector<float> exact(static_cast<std::size_t>(kWideT) * rows);
    for (int c = 0; c < kWideT; ++c) {
        k::q80p_mmvq(dw, static_cast<const uint8_t*>(xq) + c * xcol, dy, kNin, rows, 1, s);
        cudaMemcpyAsync(&exact[static_cast<std::size_t>(c) * rows], dy, static_cast<std::size_t>(rows) * sizeof(float),
                        cudaMemcpyDeviceToHost, s);
    }
    if (!ck(cudaStreamSynchronize(s), "mmvq solo")) return 1;

    // Verify sampled rows bitwise against CPU chain_ref and within float error vs f64 and native_mmvq.
    long long chain_diff = 0;
    double max_f64 = 0.0, max_f64_ref = 0.0, max_nat = 0.0, max_nat_ref = 0.0;
    const int step = std::max(1, rows / 256);
    for (int r = 0; r < rows; r += step) {
        const float cref = chain_ref(&hw[static_cast<std::size_t>(r) * kRowBytes], hxq.data());
        if (std::memcmp(&cref, &exact[r], 4) != 0) ++chain_diff;
        const double dref = dot_f64(&hw[static_cast<std::size_t>(r) * kRowBytes], hxq.data());
        max_f64 = std::max(max_f64, std::fabs(static_cast<double>(exact[r]) - dref));
        max_f64_ref = std::max(max_f64_ref, std::fabs(dref));
    }
    for (int r = 0; r < rows; ++r) {
        max_nat = std::max(max_nat, std::fabs(static_cast<double>(exact[r]) - static_cast<double>(hnat0[r])));
        max_nat_ref = std::max(max_nat_ref, std::fabs(static_cast<double>(hnat0[r])));
    }
    const bool chain_ok = chain_diff == 0 && (max_f64 / std::max(max_f64_ref, 1e-30) < 1e-5) &&
                          (max_nat / std::max(max_nat_ref, 1e-30) < 1e-5);
    std::printf("q80p_mmvq T=1 vs chain_ref: diff=%lld  vs f64 rel=%.2e  vs native rel=%.2e  %s\n",
                chain_diff, max_f64 / std::max(max_f64_ref, 1e-30), max_nat / std::max(max_nat_ref, 1e-30),
                chain_ok ? "PASS" : "FAIL");
    ok = ok && chain_ok;

    // 3. q80p_mmvq width invariance across rows kernel (T = 4) and wide MMA kernel (T = 6, 8, 16).
    for (int T : {4, 6, 8, kWideT}) {
        std::vector<float> got(static_cast<std::size_t>(T) * rows);
        cudaMemsetAsync(dy, 0xff, got.size() * sizeof(float), s);
        k::q80p_mmvq(dw, xq, dy, kNin, rows, T, s);
        cudaMemcpyAsync(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "mmvq wide")) return 1;
        const bool same = std::memcmp(got.data(), exact.data(), got.size() * sizeof(float)) == 0;
        std::printf("q80p_mmvq T=%2d bitwise vs T=1: %s\n", T, same ? "PASS" : "FAIL");
        ok = ok && same;
    }

    // 4. q80p_vhead two-stage screening + rescoring at K = 0, 1, 20, 64 and T = 1, 4, 6, 8.
    for (int keep : {0, 1, 20, 64}) {
        cudaMemcpyAsync(dk, &keep, sizeof(int), cudaMemcpyHostToDevice, s);
        std::vector<float> got8;
        for (int T : {8, 6, 4, 1}) {
            std::vector<float> got(static_cast<std::size_t>(T) * rows);
            cudaMemsetAsync(dy, 0xff, got.size() * sizeof(float), s);
            k::q80p_vhead(dw, xq, dy, kNin, rows, T, dk, scr, s);
            cudaMemcpyAsync(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            if (!ck(cudaStreamSynchronize(s), "vhead")) return 1;
            if (T == 8) got8 = got;
            if (keep == 0) {
                const bool same = std::memcmp(got.data(), exact.data(), got.size() * sizeof(float)) == 0;
                if (!same) {
                    std::printf("q80p_vhead K=0 T=%d: FAIL (not bitwise exact)\n", T);
                    ok = false;
                }
            } else {
                const bool width_same = std::memcmp(got.data(), got8.data(), got.size() * sizeof(float)) == 0;
                long long bad_top = 0, bad_bound = 0;
                for (int c = 0; c < T; ++c) {
                    const float* ex = &exact[static_cast<std::size_t>(c) * rows];
                    const float* gv = &got[static_cast<std::size_t>(c) * rows];
                    const auto ref_top = top_ids(ex, rows, keep);
                    const auto got_top = top_ids(gv, rows, keep);
                    if (ref_top != got_top) ++bad_top;
                    for (int id : ref_top)
                        if (std::memcmp(&ex[id], &gv[id], 4) != 0) ++bad_top;
                    const float kth = ex[ref_top.back()];
                    std::vector<uint8_t> is_top(static_cast<std::size_t>(rows), 0);
                    for (int id : ref_top) is_top[static_cast<std::size_t>(id)] = 1;
                    for (int r = 0; r < rows; ++r) {
                        if (!is_top[static_cast<std::size_t>(r)] && (gv[r] < ex[r] || gv[r] > kth)) {
                            if (std::memcmp(&gv[r], &ex[r], 4) != 0) ++bad_bound;
                        }
                    }
                }
                const bool pass = width_same && bad_top == 0 && bad_bound == 0;
                if (!pass || T == 8) {
                    std::printf("q80p_vhead K=%2d T=%d: width_same=%s top_diff=%lld bound_diff=%lld %s\n",
                                keep, T, width_same ? "yes" : "NO", bad_top, bad_bound, pass ? "PASS" : "FAIL");
                }
                ok = ok && pass;
            }
        }
    }

    cudaFree(dw); cudaFree(xq); cudaFree(scr); cudaFree(dxf); cudaFree(dy); cudaFree(dnat); cudaFree(dk);
    cudaStreamDestroy(s);
    std::printf("q80p_vhead_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
