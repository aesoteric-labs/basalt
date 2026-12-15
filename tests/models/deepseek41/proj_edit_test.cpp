// tests/models/deepseek41/proj_edit_test.cpp - host unit tests for --proj-edit (.npz and .safetensors).
#include "models/deepseek41/proj_edit.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void push_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back((uint8_t) (v & 0xff));
    b.push_back((uint8_t) ((v >> 8) & 0xff));
}

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}

void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}

std::vector<uint8_t> make_npy_2d_f32(int d0, int d1, bool fortran_order, const std::vector<float>& vals,
                                     const char* descr = "<f4", uint8_t major = 1) {
    std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': " +
                      (fortran_order ? "True" : "False") + ", 'shape': (" + std::to_string(d0) + ", " +
                      std::to_string(d1) + "), }";
    const size_t pre = major == 1 ? 10 : 12;
    while ((pre + hdr.size() + 1) % 64 != 0) hdr.push_back(' ');
    hdr.push_back('\n');

    std::vector<uint8_t> out;
    out.insert(out.end(), {0x93, 'N', 'U', 'M', 'P', 'Y', major, 0});
    if (major == 1) push_u16(out, (uint16_t) hdr.size());
    else push_u32(out, (uint32_t) hdr.size());
    out.insert(out.end(), hdr.begin(), hdr.end());
    const size_t base = out.size();
    out.resize(base + vals.size() * 4);
    std::memcpy(out.data() + base, vals.data(), vals.size() * 4);
    return out;
}

struct ZipEntryIn {
    std::string name;
    std::vector<uint8_t> data;
    uint16_t method = 0;
    uint16_t flags = 0;
};

std::vector<uint8_t> make_raw_npy(const std::string& raw_hdr, const std::vector<float>& vals) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0});
    push_u16(out, (uint16_t) raw_hdr.size());
    out.insert(out.end(), raw_hdr.begin(), raw_hdr.end());
    const size_t base = out.size();
    out.resize(base + vals.size() * 4);
    std::memcpy(out.data() + base, vals.data(), vals.size() * 4);
    return out;
}

std::vector<uint8_t> build_zip(const std::vector<ZipEntryIn>& entries, bool zip64_eocd = false) {
    std::vector<uint8_t> out;
    std::vector<uint32_t> lfh_offs;
    for (const auto& e : entries) {
        lfh_offs.push_back((uint32_t) out.size());
        push_u32(out, 0x04034b50u);
        push_u16(out, 20);
        push_u16(out, e.flags);
        push_u16(out, e.method);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u32(out, 0);
        push_u32(out, (uint32_t) e.data.size());
        push_u32(out, (uint32_t) e.data.size());
        push_u16(out, (uint16_t) e.name.size());
        push_u16(out, 0);
        out.insert(out.end(), e.name.begin(), e.name.end());
        out.insert(out.end(), e.data.begin(), e.data.end());
    }
    const uint32_t cd_off = (uint32_t) out.size();
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        push_u32(out, 0x02014b50u);
        push_u16(out, 20);
        push_u16(out, 20);
        push_u16(out, e.flags);
        push_u16(out, e.method);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u32(out, 0);
        push_u32(out, (uint32_t) e.data.size());
        push_u32(out, (uint32_t) e.data.size());
        push_u16(out, (uint16_t) e.name.size());
        push_u16(out, 0);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u32(out, 0);
        push_u32(out, lfh_offs[i]);
        out.insert(out.end(), e.name.begin(), e.name.end());
    }
    const uint32_t cd_sz = (uint32_t) out.size() - cd_off;
    push_u32(out, 0x06054b50u);
    push_u16(out, 0);
    push_u16(out, 0);
    push_u16(out, zip64_eocd ? 0xFFFFu : (uint16_t) entries.size());
    push_u16(out, zip64_eocd ? 0xFFFFu : (uint16_t) entries.size());
    push_u32(out, zip64_eocd ? 0xFFFFFFFFu : cd_sz);
    push_u32(out, zip64_eocd ? 0xFFFFFFFFu : cd_off);
    push_u16(out, 0);
    return out;
}

std::vector<uint8_t> build_safetensors(const std::string& json_hdr, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out;
    push_u64(out, (uint64_t) json_hdr.size());
    out.insert(out.end(), json_hdr.begin(), json_hdr.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

struct TempDir {
    std::filesystem::path dir;
    TempDir() {
        std::random_device rd;
        dir = std::filesystem::temp_directory_path() / ("basalt_proj_edit_test_" + std::to_string(rd()));
        std::filesystem::create_directories(dir);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string write(const std::string& name, const std::vector<uint8_t>& bytes) const {
        const auto p = dir / name;
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
        return p.string();
    }
};

void test_npz_orders_and_v2(const TempDir& tmp) {
    constexpr int D = 16, r = 3, L = 4;
    // Reference column-major B[k * D + i]
    std::vector<float> B_col(r * D);
    std::vector<float> B_row(D * r);
    for (int i = 0; i < D; ++i) {
        for (int k = 0; k < r; ++k) {
            const float v = 0.01f * (float) (i + 1) + 0.1f * (float) (k + 1);
            B_col[(size_t) k * D + i] = v;
            B_row[(size_t) i * r + k] = v;
        }
    }
    const std::vector<float> sc_c = {0.5f, 0.0f, 0.0f, 1.25f, 0.75f, 0.25f, 0.0f, 0.0f};
    const std::vector<float> sc_f = {0.5f, 0.0f, 0.75f, 0.0f, 0.0f, 1.25f, 0.25f, 0.0f};

    // Case 1: Q F-order, scales C-order
    const std::string p1 = tmp.write("f_c.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(D, r, true, B_col)},
        {"scales.npy", make_npy_2d_f32(L, 2, false, sc_c)},
    }));
    ProjEditHost h1;
    std::string err;
    check(load_proj_edit(p1, L, D, h1, err), "npz F/C load");
    check(h1.shared_basis && h1.n_bases == 1 && h1.min_rank == r && h1.max_rank == r, "npz F/C metadata");
    check(h1.active_wo_b == 2 && h1.active_shexp == 2, "npz F/C active counts");
    check(h1.max_norm_err > 1e-2 && h1.max_orth_err > 1e-2, "npz non-orthonormal diagnostics populated");
    check(h1.bases == B_col, "npz F/C column-major basis exact match");
    check(h1.scale_wo_b[0] == 0.5f && h1.scale_wo_b[2] == 0.75f && h1.scale_shexp[1] == 1.25f &&
              h1.scale_shexp[2] == 0.25f,
          "npz F/C scales exact match");

    // Case 2: Q C-order, scales F-order, NPY v2.0
    const std::string p2 = tmp.write("c_f_v2.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(D, r, false, B_row, "<f4", 2)},
        {"scales.npy", make_npy_2d_f32(L, 2, true, sc_f, "<f4", 2)},
    }));
    ProjEditHost h2;
    check(load_proj_edit(p2, L, D, h2, err), "npz C/F v2 load");
    check(h2.bases == h1.bases && h2.scale_wo_b == h1.scale_wo_b && h2.scale_shexp == h1.scale_shexp,
          "npz C/F produces identical ProjEditHost as F/C");
}

void test_safetensors_per_layer_and_shared(const TempDir& tmp) {
    constexpr int D = 8, r = 2, L = 4;
    // Per-layer bases for layers 1 and 3, strengths with shape [1] and []
    std::vector<float> b1_row(D * r), b3_row(D * r);
    for (int i = 0; i < D; ++i) {
        for (int k = 0; k < r; ++k) {
            b1_row[(size_t) i * r + k] = (float) (i + 1) * 0.1f + (float) k;
            b3_row[(size_t) i * r + k] = (float) (i + 1) * 0.2f - (float) k;
        }
    }
    const float s1_wo = 0.42f, s3_sh = 1.15f;
    std::vector<uint8_t> payload;
    auto add_f = [&](const float* p, size_t n) -> std::pair<size_t, size_t> {
        const size_t lo = payload.size();
        payload.resize(lo + n * 4);
        std::memcpy(payload.data() + lo, p, n * 4);
        return {lo, payload.size()};
    };
    const auto o_b1 = add_f(b1_row.data(), b1_row.size());
    const auto o_b3 = add_f(b3_row.data(), b3_row.size());
    const auto o_s1 = add_f(&s1_wo, 1);
    const auto o_s3 = add_f(&s3_sh, 1);
    const std::string hdr =
        "{\"__metadata__\":{\"formula\":\"test\"},"
        "\"basis.layer1\":{\"dtype\":\"F32\",\"shape\":[8,2],\"data_offsets\":[" +
        std::to_string(o_b1.first) + "," + std::to_string(o_b1.second) + "]},"
        "\"basis.layer3\":{\"dtype\":\"F32\",\"shape\":[8,2],\"data_offsets\":[" +
        std::to_string(o_b3.first) + "," + std::to_string(o_b3.second) + "]},"
        "\"strength.layer1.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" +
        std::to_string(o_s1.first) + "," + std::to_string(o_s1.second) + "]},"
        "\"strength.layer3.ffn.shared_experts.w2\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[" +
        std::to_string(o_s3.first) + "," + std::to_string(o_s3.second) + "]}}";
    const std::string p1 = tmp.write("per_layer.safetensors", build_safetensors(hdr, payload));
    ProjEditHost h;
    std::string err;
    check(load_proj_edit(p1, L, D, h, err), "safetensors per-layer load");
    check(!h.shared_basis && h.n_bases == 2 && h.active_wo_b == 1 && h.active_shexp == 1, "safetensors per-layer stats");
    check(h.layer_basis[0] == -1 && h.layer_basis[1] == 0 && h.layer_basis[2] == -1 && h.layer_basis[3] == 1,
          "safetensors per-layer slot mapping");
    check(h.scale_wo_b[1] == s1_wo && h.scale_shexp[3] == s3_sh && h.scale_wo_b[0] == 0.0f,
          "safetensors per-layer strengths");
    // Verify column-major transpose
    const size_t off3 = h.basis_offset[1];
    bool transpose_ok = true;
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < r; ++k)
            if (h.bases[off3 + (size_t) k * D + i] != b3_row[(size_t) i * r + k]) transpose_ok = false;
    check(transpose_ok, "safetensors row-major to column-major transpose");

    // Shared basis + scalar strength
    std::vector<uint8_t> spayload;
    auto add_sf = [&](const float* p, size_t n) -> std::pair<size_t, size_t> {
        const size_t lo = spayload.size();
        spayload.resize(lo + n * 4);
        std::memcpy(spayload.data() + lo, p, n * 4);
        return {lo, spayload.size()};
    };
    const auto so_b = add_sf(b1_row.data(), b1_row.size());
    const auto so_s = add_sf(&s1_wo, 1);
    const std::string shdr =
        "{\"basis\":{\"dtype\":\"F32\",\"shape\":[8,2],\"data_offsets\":[" +
        std::to_string(so_b.first) + "," + std::to_string(so_b.second) + "]},"
        "\"strength.layer2.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[" +
        std::to_string(so_s.first) + "," + std::to_string(so_s.second) + "]}}";
    const std::string p2 = tmp.write("shared.safetensors", build_safetensors(shdr, spayload));
    ProjEditHost hs;
    check(load_proj_edit(p2, L, D, hs, err), "safetensors shared basis load");
    check(hs.shared_basis && hs.n_bases == 1 && hs.layer_basis[2] == 0 && hs.active_wo_b == 1 && hs.active_shexp == 0,
          "safetensors shared basis metadata");
}

void test_math_identity() {
    // Verify y - s * B(B^T y) == (W - s * B B^T W) x to < 1e-6 for random W, x, orthonormal B, s.
    constexpr int D = 256, K = 64, r = 4;
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> W(D * K), x(K), B(r * D);
    for (double& v : W) v = nd(rng) * 0.1;
    for (double& v : x) v = nd(rng);
    // Gram-Schmidt orthonormal basis B[k][i]
    for (int k = 0; k < r; ++k) {
        for (int i = 0; i < D; ++i) B[(size_t) k * D + i] = nd(rng);
        for (int j = 0; j < k; ++j) {
            double dot = 0.0;
            for (int i = 0; i < D; ++i) dot += B[(size_t) k * D + i] * B[(size_t) j * D + i];
            for (int i = 0; i < D; ++i) B[(size_t) k * D + i] -= dot * B[(size_t) j * D + i];
        }
        double norm = 0.0;
        for (int i = 0; i < D; ++i) norm += B[(size_t) k * D + i] * B[(size_t) k * D + i];
        norm = std::sqrt(norm);
        for (int i = 0; i < D; ++i) B[(size_t) k * D + i] /= norm;
    }

    const float s = 1.37f;
    // y = W x in FP32
    std::vector<float> y_hook(D, 0.0f);
    for (int i = 0; i < D; ++i) {
        double acc = 0.0;
        for (int j = 0; j < K; ++j) acc += W[(size_t) i * K + j] * x[j];
        y_hook[i] = (float) acc;
    }
    // Runtime hook: y' = y - s * B (B^T y)
    std::vector<double> c(r, 0.0);
    for (int k = 0; k < r; ++k)
        for (int i = 0; i < D; ++i) c[k] += (double) (float) B[(size_t) k * D + i] * (double) y_hook[i];
    for (int i = 0; i < D; ++i) {
        float yi = y_hook[i];
        for (int k = 0; k < r; ++k) yi -= (float) ((double) s * c[k]) * (float) B[(size_t) k * D + i];
        y_hook[i] = yi;
    }

    // Explicit weight edit: W' = W - s * B B^T W, then y_mod = W' x
    std::vector<double> BtW(r * K, 0.0);
    for (int k = 0; k < r; ++k)
        for (int j = 0; j < K; ++j)
            for (int i = 0; i < D; ++i) BtW[(size_t) k * K + j] += B[(size_t) k * D + i] * W[(size_t) i * K + j];
    double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
    for (int i = 0; i < D; ++i) {
        double ym = 0.0;
        for (int j = 0; j < K; ++j) {
            double corr = 0.0;
            for (int k = 0; k < r; ++k) corr += B[(size_t) k * D + i] * BtW[(size_t) k * K + j];
            const double w_mod = W[(size_t) i * K + j] - (double) s * corr;
            ym += w_mod * x[j];
        }
        const double diff = std::abs((double) y_hook[i] - ym);
        max_abs = std::max(max_abs, diff);
        sum_err2 += diff * diff;
        sum_ref2 += ym * ym;
    }
    const double rel_l2 = std::sqrt(sum_err2) / std::max(std::sqrt(sum_ref2), 1e-12);
    std::printf("math identity: max_abs=%.3e rel_l2=%.3e\n", max_abs, rel_l2);
    check(max_abs < 1e-6 && rel_l2 < 1e-6, "math identity y - s B(B^T y) == (W - s B B^T W) x < 1e-6");
}

void test_error_cases(const TempDir& tmp) {
    ProjEditHost h;
    std::string err;
    auto expect_fail = [&](const std::string& path, int exp_l, int exp_d, const char* label) {
        err.clear();
        const bool ok = load_proj_edit(path, exp_l, exp_d, h, err);
        if (ok || err.empty()) {
            std::fprintf(stderr, "FAIL: expected error for %s (ok=%d err='%s')\n", label, (int) ok, err.c_str());
            ++g_fail;
        }
    };

    expect_fail((tmp.dir / "does_not_exist.npz").string(), 4, 8, "missing file");
    expect_fail(tmp.write("tiny.npz", {1, 2, 3}), 4, 8, "tiny file");

    const std::vector<float> q(16, 0.25f);
    const std::vector<float> sc_ok = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> sc_zero = {0.0f, 0.0f, 0.0f, 0.0f};

    // Compressed NPZ (deflate method 8)
    expect_fail(tmp.write("deflate.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q), 8},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok), 0},
    })), 2, 8, "compressed npz");

    // Zip64 sentinel
    expect_fail(tmp.write("zip64.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q)},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok)},
    }, /*zip64_eocd=*/true)), 2, 8, "zip64 npz");

    // Truncated NPZ
    auto good_zip = build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q)},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok)},
    });
    std::vector<uint8_t> trunc_zip(good_zip.begin(), good_zip.end() - 10);
    expect_fail(tmp.write("trunc.npz", trunc_zip), 2, 8, "truncated npz");

    // Missing scales.npy
    expect_fail(tmp.write("no_scales.npz", build_zip({{"Q.npy", make_npy_2d_f32(8, 2, true, q)}})), 2, 8, "missing scales.npy");

    // Wrong dtype
    expect_fail(tmp.write("bad_dtype.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q, "<f8")},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok)},
    })), 2, 8, "bad npy dtype");

    // NaN in Q
    std::vector<float> q_nan = q;
    q_nan[3] = std::numeric_limits<float>::quiet_NaN();
    expect_fail(tmp.write("q_nan.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q_nan)},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok)},
    })), 2, 8, "NaN in Q.npy");

    // Inf in scales
    std::vector<float> sc_inf = sc_ok;
    sc_inf[1] = std::numeric_limits<float>::infinity();
    expect_fail(tmp.write("sc_inf.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q)},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_inf)},
    })), 2, 8, "Inf in scales.npy");

    // Zero active strengths
    expect_fail(tmp.write("zero.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q)},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_zero)},
    })), 2, 8, "zero active npz");

    // Dimension & layer mismatch
    const std::string p_good = tmp.write("good.npz", good_zip);
    expect_fail(p_good, 2, 16, "npz embd mismatch");
    expect_fail(p_good, 4, 8, "npz layer mismatch");

    // Rank > 16
    std::vector<float> q_big(8 * 17, 0.1f);
    expect_fail(tmp.write("rank17.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 17, true, q_big)},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok)},
    })), 2, 8, "rank 17 npz");

    // Safetensors errors: oversized header, bad JSON, out-of-bounds offsets, bad dtype, NaN, missing basis, bad key
    std::vector<uint8_t> big_hdr;
    push_u64(big_hdr, 32ull << 20);
    big_hdr.resize(32, '{');
    expect_fail(tmp.write("big.safetensors", big_hdr), 2, 8, "oversized safetensors header");

    expect_fail(tmp.write("badjson.safetensors", build_safetensors("{not json", {})), 2, 8, "invalid safetensors json");

    expect_fail(tmp.write("oob.safetensors", build_safetensors(
        "{\"basis\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"strength.layer0.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32,36]}}",
        std::vector<uint8_t>(20, 0))), 2, 8, "safetensors oob offsets");

    expect_fail(tmp.write("bf16.safetensors", build_safetensors(
        "{\"basis\":{\"dtype\":\"BF16\",\"shape\":[8,1],\"data_offsets\":[0,16]}}",
        std::vector<uint8_t>(16, 0))), 2, 8, "safetensors non-F32 dtype");

    // Safetensors missing basis for active layer
    std::vector<uint8_t> st_pay(8 * 4 + 4, 0);
    const float one = 1.0f;
    std::memcpy(st_pay.data() + 32, &one, 4);
    expect_fail(tmp.write("nobasis.safetensors", build_safetensors(
        "{\"basis.layer0\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"strength.layer1.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32,36]}}",
        st_pay)), 2, 8, "safetensors active layer missing basis");

    // Safetensors layer out of range
    expect_fail(tmp.write("layer_oob.safetensors", build_safetensors(
        "{\"basis.layer0\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"strength.layer0.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32,36]},"
        "\"strength.layer5.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32,36]}}",
        st_pay)), 4, 8, "safetensors layer index >= expected_layers");

    // Safetensors NaN in strength
    std::vector<uint8_t> st_nan = st_pay;
    const float nanv = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(st_nan.data() + 32, &nanv, 4);
    expect_fail(tmp.write("nan.safetensors", build_safetensors(
        "{\"basis.layer0\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"strength.layer0.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32,36]}}",
        st_nan)), 2, 8, "safetensors NaN strength");

    // Safetensors unrecognized key
    expect_fail(tmp.write("badkey.safetensors", build_safetensors(
        "{\"basis.layer0\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"random.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32,36]}}",
        st_pay)), 2, 8, "safetensors unrecognized key");

    // Safetensors aliased / overlapping tensor spans (memory amplification DoS guard)
    expect_fail(tmp.write("aliased.safetensors", build_safetensors(
        "{\"basis.layer0\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"basis.layer1\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"strength.layer0.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32,36]}}",
        st_pay)), 2, 8, "safetensors aliased offsets");
    expect_fail(tmp.write("partial_overlap.safetensors", build_safetensors(
        "{\"basis.layer0\":{\"dtype\":\"F32\",\"shape\":[8,1],\"data_offsets\":[0,32]},"
        "\"strength.layer0.attn.wo_b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[28,32]}}",
        st_pay)), 2, 8, "safetensors partially overlapping offsets");

    // Directory path rejected cleanly (not a regular file)
    expect_fail(tmp.dir.string(), 2, 8, "directory path");

    // Encrypted ZIP entry (general-purpose bit 0)
    expect_fail(tmp.write("encrypted.npz", build_zip({
        {"Q.npy", make_npy_2d_f32(8, 2, true, q), 0, 1},
        {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok), 0, 0},
    })), 2, 8, "encrypted npz entry");

    // NPY header dict strictness: unclosed dict, missing comma, duplicate key, trailing garbage, 3D shape
    auto expect_bad_npy = [&](const char* fname, const std::string& raw_hdr, const char* label) {
        expect_fail(tmp.write(fname, build_zip({
            {"Q.npy", make_raw_npy(raw_hdr, q)},
            {"scales.npy", make_npy_2d_f32(2, 2, false, sc_ok)},
        })), 2, 8, label);
    };
    expect_bad_npy("npy_unclosed.npz", "{'descr': '<f4', 'fortran_order': False, 'shape': (8, 2)", "npy unclosed dict");
    expect_bad_npy("npy_nocomma.npz", "{'descr': '<f4' 'fortran_order': False, 'shape': (8, 2)}", "npy missing comma");
    expect_bad_npy("npy_dupkey.npz", "{'descr': '<f4', 'descr': '<f4', 'fortran_order': False, 'shape': (8, 2)}", "npy duplicate key");
    expect_bad_npy("npy_trailing.npz", "{'descr': '<f4', 'fortran_order': False, 'shape': (8, 2)} JUNK", "npy trailing garbage");
    expect_bad_npy("npy_3d.npz", "{'descr': '<f4', 'fortran_order': False, 'shape': (8, 2, 1)}", "npy 3d shape");
}

}  // namespace

int main(int argc, char** argv) {
    TempDir tmp;
    test_npz_orders_and_v2(tmp);
    test_safetensors_per_layer_and_shared(tmp);
    test_math_identity();
    test_error_cases(tmp);

    // Optional ad-hoc verification against real files passed on CLI (not hardcoded in tests).
    for (int i = 1; i < argc; ++i) {
        ProjEditHost h;
        std::string err;
        const bool ok = load_proj_edit(argv[i], 40, 5120, h, err);
        if (!ok) {
            std::fprintf(stderr, "FAIL real file %s: %s\n", argv[i], err.c_str());
            ++g_fail;
            continue;
        }
        std::printf("real file %s: layers=%d embd=%d rank=%d..%d %s bases=%d active_wo_b=%d active_shexp=%d "
                    "max_|norm-1|=%.3e max_|dot|=%.3e\n",
                    argv[i], h.n_layers, h.n_embd, h.min_rank, h.max_rank,
                    h.shared_basis ? "shared" : "per-layer", h.n_bases, h.active_wo_b, h.active_shexp,
                    h.max_norm_err, h.max_orth_err);
    }

    if (g_fail) {
        std::fprintf(stderr, "proj_edit_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("proj_edit_test: PASS\n");
    return 0;
}
