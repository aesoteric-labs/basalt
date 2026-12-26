// src/models/deepseek41/hc8_test.cpp - CPU unit tests for repacked hc8 quantization, F32ToQ8_0 loader conversion,
// VRAM accounting, and double-precision mHC numerical accuracy on DeepSeek-V4.1 geometry.
#include "basalt/core/loader.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/platform/file.hpp"
#include "models/deepseek41/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

std::vector<double> ref_mhc_coef(const float* x, const std::vector<float>& fn, const float scale[3],
                                 const std::vector<float>& base, int flat, double rms_eps, double hc_eps, int iters) {
    double ss = 0.0;
    for (int i = 0; i < flat; ++i) ss += (double) x[i] * (double) x[i];
    const double rs = 1.0 / std::sqrt(ss / (double) flat + rms_eps);
    double mix[24];
    for (int m = 0; m < 24; ++m) {
        double acc = 0.0;
        for (int i = 0; i < flat; ++i) acc += (double) fn[(size_t) m * flat + i] * (double) x[i];
        mix[m] = acc * rs;
    }
    auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    std::vector<double> c(24);
    for (int i = 0; i < 4; ++i) {
        c[i] = sig(mix[i] * scale[0] + base[i]) + hc_eps;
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
        for (int d = 0; d < 4; ++d) m4[s][d] = m4[s][d] / sum + hc_eps;
    }
    auto cols = [&] {
        for (int d = 0; d < 4; ++d) {
            double sum = 0.0;
            for (int s = 0; s < 4; ++s) sum += m4[s][d];
            for (int s = 0; s < 4; ++s) m4[s][d] /= sum + hc_eps;
        }
    };
    auto rows = [&] {
        for (int s = 0; s < 4; ++s) {
            double sum = 0.0;
            for (int d = 0; d < 4; ++d) sum += m4[s][d];
            for (int d = 0; d < 4; ++d) m4[s][d] /= sum + hc_eps;
        }
    };
    cols();
    for (int it = 1; it < iters; ++it) {
        rows();
        cols();
    }
    for (int s = 0; s < 4; ++s)
        for (int d = 0; d < 4; ++d) c[8 + s * 4 + d] = m4[s][d];
    return c;
}

void test_quant_layout_and_edge_cases() {
    using namespace basalt::core;
    using namespace basalt::kernels;

    constexpr uint64_t kBlocks = 128;
    constexpr uint64_t kN = kBlocks * 32;
    std::vector<float> src(kN, 0.0f);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    for (uint64_t i = 0; i < kN; ++i) src[i] = nd(rng);
    // Block 0: all zeros
    std::fill(src.begin(), src.begin() + 32, 0.0f);
    // Block 1: negative maximum
    src[32] = -3.5f;
    // Block 2: tiny subnormals that underflow fp16 scale to 0
    for (int i = 0; i < 32; ++i) src[64 + i] = 1e-12f * (float) (i - 16);
    // Block 3: uniform constant value
    for (int i = 0; i < 32; ++i) src[96 + i] = 0.125f;

    std::vector<uint8_t> q8(kBlocks * 34), hc8(hc8_matrix_bytes(kN));
    quantize_f32_q8_0(src.data(), kN, q8.data());
    quantize_f32_hc8(src.data(), kN, hc8.data());

    bool bit_exact = true;
    bool bounds_ok = true;
    double max_err = 0.0;
    for (uint64_t b = 0; b < kBlocks; ++b) {
        const uint8_t* blk = q8.data() + b * 34;
        const uint8_t* sc_p = hc8.data() + kN + b * 2;
        if (blk[0] != sc_p[0] || blk[1] != sc_p[1]) bit_exact = false;
        uint16_t dh = 0;
        std::memcpy(&dh, sc_p, 2);
        const float d = f32_from_f16(dh);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + (uint64_t) i]));
        for (int i = 0; i < 32; ++i) {
            const uint8_t c_q8 = blk[2 + i];
            const uint8_t c_hc8 = hc8[b * 32 + (uint64_t) i];
            if (c_q8 != c_hc8) bit_exact = false;
            const int q = (int) (int8_t) c_hc8;
            if (q < -127 || q > 127) bounds_ok = false;
            const double err = std::fabs((double) q * (double) d - (double) src[b * 32 + (uint64_t) i]);
            if (b != 2 && amax > 0.0f) max_err = std::max(max_err, err / (double) amax);
        }
    }
    expect(bit_exact, "quantize_f32_hc8 matches quantize_f32_q8_0 bit-for-bit");
    expect(bounds_ok, "all quantized codes stay within [-127, 127]");
    expect(max_err < 0.0045, "per-block relative quantization error <= 0.5/127");
    expect(conv_out_bytes(Conv::F32ToQ8_0, kN * 4) == hc8_matrix_bytes(kN), "conv_out_bytes(F32ToQ8_0) == hc8_matrix_bytes");
}

void test_loader_f32_to_q8_0() {
    using namespace basalt::core;
    constexpr uint64_t kN = (1ull << 20) + 128;  // > 4 MiB F32 -> crosses Loader's 4 MiB conversion chunk
    std::vector<float> vals(kN);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.015f);
    for (uint64_t i = 0; i < kN; ++i) vals[i] = (i % 4096 < 32) ? 0.0f : nd(rng);

    const auto tmp = std::filesystem::temp_directory_path() / "basalt_ds41_hc8_f32q8_test.bin";
    {
        std::FILE* fp = basalt::platform::open_file_utf8(tmp.string(), "wb");
        expect(fp != nullptr, "open temp file for F32ToQ8_0 loader test");
        if (!fp) return;
        const size_t nw = std::fwrite(vals.data(), sizeof(float), vals.size(), fp);
        std::fclose(fp);
        expect(nw == vals.size(), "write temp file for F32ToQ8_0 loader test");
    }

    std::vector<uint8_t> want(conv_out_bytes(Conv::F32ToQ8_0, kN * 4));
    quantize_f32_q8_0(vals.data(), kN, want.data());

    std::vector<uint8_t> got(want.size(), 0);
    LoadPlan plan;
    LoadItem it;
    it.file = plan.file(tmp.string());
    it.off = 0;
    it.bytes = kN * 4;
    it.host = got.data();
    it.conv = Conv::F32ToQ8_0;
    plan.add(it);
    Loader loader(4);
    std::string err;
    const bool ok = loader.run(plan, err);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    expect(ok, "Loader::run(Conv::F32ToQ8_0) succeeded");
    expect(std::memcmp(got.data(), want.data(), want.size()) == 0, "Loader F32ToQ8_0 matches quantize_f32_q8_0 bit-for-bit");
}

void test_vram_accounting_and_mhc_accuracy() {
    using namespace basalt::kernels;
    using namespace basalt::models::deepseek41;

    constexpr int kLayers = 40;
    constexpr int kFlat = 4 * 5120;
    constexpr uint64_t kElems = (uint64_t) kHcCoef * kFlat;
    constexpr uint64_t kF32Bytes = kElems * 4;
    constexpr uint64_t kHc8Bytes = hc8_matrix_bytes(kElems);
    expect(kF32Bytes == 1966080ull, "single F32 hc_fn matrix is 1,966,080 B");
    expect(kHc8Bytes == 522240ull, "single hc8 hc_fn matrix is 522,240 B");
    expect(kHc8Bytes % 256 == 0, "hc8 matrix bytes 256-byte aligned");

    uint64_t f32_total = 0, hc8_total = 0;
    for (int l = 0; l < kLayers; ++l) {
        for (const char* suf : {"hc_attn_fn.weight", "hc_ffn_fn.weight"}) {
            const std::string name = "blk." + std::to_string(l) + "." + suf;
            expect(is_hc_fn_name(name), "is_hc_fn_name matches hc_*_fn.weight");
            expect(is_hc_fn_f32(name, 0, kF32Bytes), "is_hc_fn_f32 matches F32 hc_*_fn.weight");
            f32_total += kF32Bytes;
            hc8_total += kHc8Bytes;
        }
        expect(!is_hc_fn_name("blk." + std::to_string(l) + ".hc_attn_scale.weight"), "scale not hc_fn");
        expect(!is_hc_fn_name("blk." + std::to_string(l) + ".hc_ffn_base.weight"), "base not hc_fn");
    }
    expect(!is_hc_fn_f32("blk.0.hc_attn_fn.weight", 0, 16), "tiny synthetic tensor stays F32");
    expect(f32_total - hc8_total == 115507200ull, "40L x 2 hc8 reclaims exact 115,507,200 B (110.16 MiB)");

    // Numerical accuracy on real DeepSeek-V4.1 geometry [24, 20480]
    std::mt19937 rng(123);
    std::normal_distribution<float> wn(0.0f, 0.01f), xn(0.0f, 1.5f), bn(0.0f, 0.5f);
    std::vector<float> fn(kElems), x(kFlat), base(24);
    for (float& v : fn) v = wn(rng);
    for (float& v : x) v = xn(rng);
    for (float& v : base) v = bn(rng);
    const float scale[3] = {0.4f, 0.3f, 0.5f};

    std::vector<uint8_t> hc8(kHc8Bytes);
    basalt::core::quantize_f32_hc8(fn.data(), kElems, hc8.data());
    std::vector<float> fn_dq(kElems);
    for (uint64_t b = 0; b < kElems / 32; ++b) {
        uint16_t dh = 0;
        std::memcpy(&dh, hc8.data() + kElems + b * 2, 2);
        const float d = f32_from_f16(dh);
        for (int i = 0; i < 32; ++i) fn_dq[b * 32 + (uint64_t) i] = (float) (int8_t) hc8[b * 32 + (uint64_t) i] * d;
    }
    const auto c_f32 = ref_mhc_coef(x.data(), fn, scale, base, kFlat, 1e-20, 1e-6, 20);
    const auto c_hc8 = ref_mhc_coef(x.data(), fn_dq, scale, base, kFlat, 1e-20, 1e-6, 20);
    double max_diff = 0.0, sum_sq = 0.0;
    for (int i = 0; i < 24; ++i) {
        const double d = std::fabs(c_hc8[i] - c_f32[i]);
        max_diff = std::max(max_diff, d);
        sum_sq += d * d;
    }
    const double rms_diff = std::sqrt(sum_sq / 24.0);
    std::printf("ds41_hc8_test: 40L VRAM reclaim = %llu B (%.2f MiB), coef vs F32: max abs %.3g, rms %.3g\n",
                (unsigned long long) (f32_total - hc8_total), (double) (f32_total - hc8_total) / 1048576.0, max_diff,
                rms_diff);
    expect(max_diff < 2.5e-3 && rms_diff < 1e-3, "hc8 mHC coef diff vs F32 within group-32 INT8 bound");
}

}  // namespace

int main() {
    test_quant_layout_and_edge_cases();
    test_loader_f32_to_q8_0();
    test_vram_accounting_and_mhc_accuracy();
    if (g_fail) {
        std::printf("ds41_hc8_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_hc8_test: ok\n");
    return 0;
}
