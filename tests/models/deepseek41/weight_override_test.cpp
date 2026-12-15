// tests/models/deepseek41/weight_override_test.cpp - CPU unit tests for DeepSeek-V4.1 load-time dense tensor
// overrides: safetensors parsing & hardening, directory loading, HF -> GGUF mapping, FP8 block-scale decoding,
// Q8_0/Q6_K/BF16/F16/F32 conversion parity, and fail-closed error paths. Runs without a GPU.
#include "models/deepseek41/weight_override.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::deepseek41;
namespace fs = std::filesystem;

int g_fail = 0;
int g_case = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        path = fs::path(basalt::platform::temp_dir()) /
               ("basalt_ds41_wo_test_" + std::string(tag) + "_" + std::to_string(++g_case));
        std::error_code ec;
        fs::remove_all(path, ec);
        basalt::platform::make_dirs(path.string());
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string file(const std::string& name) const { return (path / name).string(); }
};

struct RawTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

bool write_bytes_file(const std::string& path, const void* data, size_t n) {
    const int fd = basalt::platform::open_write_utf8(path);
    if (fd < 0) return false;
    const bool ok = n == 0 || basalt::platform::pwrite_all(fd, data, (uint64_t) n, 0);
    basalt::platform::close_fd(fd);
    return ok;
}

bool write_safetensors_raw_header(const std::string& path, const std::string& header_json,
                                  const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> buf(8 + header_json.size() + payload.size());
    const uint64_t hlen = (uint64_t) header_json.size();
    for (int i = 0; i < 8; ++i) buf[(size_t) i] = (uint8_t) ((hlen >> (i * 8)) & 0xFFu);
    std::memcpy(buf.data() + 8, header_json.data(), header_json.size());
    if (!payload.empty()) std::memcpy(buf.data() + 8 + header_json.size(), payload.data(), payload.size());
    return write_bytes_file(path, buf.data(), buf.size());
}

bool write_safetensors(const std::string& path, const std::vector<RawTensor>& tensors,
                       bool with_metadata = true) {
    std::string hdr = "{";
    bool first = true;
    if (with_metadata) {
        hdr += R"("__metadata__":{"format":"pt"})";
        first = false;
    }
    std::vector<uint8_t> payload;
    for (const RawTensor& t : tensors) {
        if (!first) hdr += ",";
        first = false;
        const uint64_t lo = (uint64_t) payload.size();
        payload.insert(payload.end(), t.data.begin(), t.data.end());
        const uint64_t hi = (uint64_t) payload.size();
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) hdr += ",";
            hdr += std::to_string(t.shape[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(lo) + "," + std::to_string(hi) + "]}";
    }
    hdr += "}";
    return write_safetensors_raw_header(path, hdr, payload);
}

std::vector<uint8_t> pack_f32(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 4);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<uint8_t> pack_f16(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = basalt::kernels::f16_from_f32(v[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

std::vector<uint8_t> pack_bf16(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = basalt::kernels::bf16_from_f32(v[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

// Reference OCP FP8 E4M3FN decode (for building test expectations independently of weight_override.cpp).
float ref_e4m3_decode(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0x0F;
    const int m = b & 0x07;
    if (e == 0) return sign * (float) m * std::ldexp(1.0f, -9);
    return sign * (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, e - 7);
}

// Reference ggml quantize_row_q8_0_ref (for exact parity check on normal blocks).
void ref_quantize_q8_0(const float* x, size_t n, uint8_t* dst) {
    for (size_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + (size_t) j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t d16 = basalt::kernels::f16_from_f32(d);
        uint8_t* blk = dst + b * 34;
        std::memcpy(blk, &d16, 2);
        for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (int8_t) std::round(x[b * 32 + (size_t) j] * id);
    }
}

void test_name_mapping() {
    // HF DeepSeek-V4.1 patterns (with and without model. prefix, attn and self_attn)
    check(map_override_tensor_name("layers.0.attn.wo_b.weight") == "blk.0.attn_output_b.weight",
          "map layers.0.attn.wo_b.weight");
    check(map_override_tensor_name("model.layers.37.self_attn.wo_b.weight") == "blk.37.attn_output_b.weight",
          "map model.layers.37.self_attn.wo_b.weight");
    check(map_override_tensor_name("layers.12.ffn.shared_experts.w2.weight") == "blk.12.ffn_down_shexp.weight",
          "map layers.12.ffn.shared_experts.w2.weight");
    check(map_override_tensor_name("model.layers.5.ffn.shared_experts.w1.weight") == "blk.5.ffn_gate_shexp.weight",
          "map model.layers.5.ffn.shared_experts.w1.weight");
    check(map_override_tensor_name("layers.39.ffn.shared_experts.w3.weight") == "blk.39.ffn_up_shexp.weight",
          "map layers.39.ffn.shared_experts.w3.weight");

    // Direct GGUF names pass through verbatim
    check(map_override_tensor_name("blk.3.attn_output_b.weight") == "blk.3.attn_output_b.weight",
          "direct GGUF attn_output_b passthrough");
    check(map_override_tensor_name("blk.7.ffn_down_shexp.weight") == "blk.7.ffn_down_shexp.weight",
          "direct GGUF ffn_down_shexp passthrough");
    check(map_override_tensor_name("output.weight") == "output.weight", "direct GGUF output.weight passthrough");
    // Non-matching HF names pass through unchanged (and will fail pack lookup if unknown)
    check(map_override_tensor_name("layers.x.attn.wo_b.weight") == "layers.x.attn.wo_b.weight",
          "non-numeric layer stays unmapped");
}

void test_q8_0_and_q6_k_quantizers() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    // 1. Q8_0 exact parity with ggml quantize_row_q8_0_ref on normal random values
    const size_t n = 1024;
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = dist(rng);
    // Include an all-zero block
    for (size_t i = 64; i < 96; ++i) x[i] = 0.0f;

    std::vector<uint8_t> got_q8(n / 32 * 34, 0xAA);
    std::vector<uint8_t> ref_q8(n / 32 * 34, 0x55);
    std::string err;
    check(quantize_f32_q8_0(x.data(), n, got_q8.data(), err), "quantize_f32_q8_0 normal");
    ref_quantize_q8_0(x.data(), n, ref_q8.data());
    check(got_q8 == ref_q8, "Q8_0 exact bitwise parity with ggml quantize_row_q8_0_ref");

    // 2. Q8_0 subnormal d16 == 0 guard (amax = 1e-8f -> d = 7.87e-11 -> d16 == 0; also 1e-39f)
    std::vector<float> tiny(64, 0.0f);
    for (int j = 0; j < 32; ++j) tiny[(size_t) j] = (j % 2 ? 1.0f : -1.0f) * 1e-8f;
    for (int j = 32; j < 64; ++j) tiny[(size_t) j] = (j % 2 ? 1.0f : -1.0f) * 1e-39f;
    std::vector<uint8_t> tiny_q8(2 * 34, 0xFF);
    check(quantize_f32_q8_0(tiny.data(), 64, tiny_q8.data(), err), "quantize_f32_q8_0 subnormal succeeds");
    bool all_zero = true;
    for (uint8_t b : tiny_q8)
        if (b != 0) all_zero = false;
    check(all_zero, "Q8_0 subnormal d16 == 0 zeros d16 and all qs");

    // 3. Q6_K roundtrip dequantization parity via basalt::dequantize_q6_K
    const size_t n6 = 256 * 8;
    std::vector<float> x6(n6);
    for (size_t i = 0; i < n6; ++i) x6[i] = dist(rng);
    // Block 1: all zeros; Block 2: subnormal tiny values; Block 3: negative-dominant values
    for (size_t i = 256; i < 512; ++i) x6[i] = 0.0f;
    for (size_t i = 512; i < 768; ++i) x6[i] = 1e-9f * (float) ((int) (i % 7) - 3);
    for (size_t i = 768; i < 1024; ++i) x6[i] = -3.0f - 0.01f * (float) (i - 768);

    std::vector<uint8_t> got_q6(n6 / 256 * 210, 0xCC);
    check(quantize_f32_q6_k(x6.data(), n6, got_q6.data(), err), "quantize_f32_q6_k succeeds");

    // Subnormal and zero blocks must encode as clean zeros
    bool blk1_zero = true, blk2_zero = true;
    for (size_t i = 0; i < 210; ++i) {
        if (got_q6[210 + i] != 0) blk1_zero = false;
        if (got_q6[420 + i] != 0) blk2_zero = false;
    }
    check(blk1_zero, "Q6_K zero super-block is all zero");
    check(blk2_zero, "Q6_K subnormal d16 == 0 super-block is all zero");

    // Dequantize all blocks with basalt::dequantize_q6_K and verify tight roundtrip accuracy
    std::vector<float> dq(n6, 0.0f);
    for (size_t b = 0; b < n6 / 256; ++b) {
        basalt::dequantize_q6_K(got_q6.data() + b * 210, dq.data() + b * 256);
    }
    double max_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (size_t i = 0; i < n6; ++i) {
        const double e = std::fabs((double) dq[i] - (double) x6[i]);
        max_abs_err = std::max(max_abs_err, e);
        sum_sq_err += e * e;
        sum_sq_ref += (double) x6[i] * (double) x6[i];
    }
    const double rel_rmse = std::sqrt(sum_sq_err / sum_sq_ref);
    check(max_abs_err < 0.12, "Q6_K roundtrip max abs error within 6-bit bound");
    check(rel_rmse < 0.015, "Q6_K roundtrip relative RMSE < 1.5%");
}

void test_single_file_all_dtypes() {
    TempDir tmp("single");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // Create tensors covering F32, F16, BF16, F8_E4M3 + F8_E8M0, F8_E4M3 + F32 (32x32), F8_E4M3 + F32 (128x128)
    // Target dtypes: F32 (0), F16 (1), BF16 (30), Q8_0 (8), Q6_K (14)
    std::vector<float> f32_vals(64 * 256);
    for (float& v : f32_vals) v = dist(rng);

    std::vector<float> f16_vals(32 * 64);
    for (float& v : f16_vals) v = basalt::kernels::f32_from_f16(basalt::kernels::f16_from_f32(dist(rng)));

    std::vector<float> bf16_vals(32 * 256);
    for (float& v : bf16_vals) v = basalt::kernels::f32_from_bf16(basalt::kernels::bf16_from_f32(dist(rng)));

    // F8_E4M3 [64, 256] with F8_E8M0 [2, 8] (32x32) using .weight_scale_inv naming
    std::vector<uint8_t> fp8_a(64 * 256);
    for (size_t i = 0; i < fp8_a.size(); ++i) {
        uint8_t code = (uint8_t) (rng() & 0xFFu);
        if ((code & 0x7Fu) == 0x7Fu) code = 0x38u;   // avoid NaN
        fp8_a[i] = code;
    }
    std::vector<uint8_t> e8m0_a(2 * 8);
    const uint8_t exps[] = {120, 123, 125, 126, 127, 128, 129, 130};
    for (size_t i = 0; i < e8m0_a.size(); ++i) e8m0_a[i] = exps[i % 8];

    // F8_E4M3 [64, 64] with F32 [2, 2] (32x32) using _scale_inv naming
    std::vector<uint8_t> fp8_b(64 * 64);
    for (size_t i = 0; i < fp8_b.size(); ++i) {
        uint8_t code = (uint8_t) (rng() & 0x7Eu);
        fp8_b[i] = code;
    }
    std::vector<float> f32_scale_32 = {0.25f, 0.5f, 0.125f, 0.75f};

    // F8_E4M3 [256, 256] (65536 elements -> exercises multi-threaded conversion!) with F32 [2, 2] (128x128)
    std::vector<uint8_t> fp8_c(256 * 256);
    for (size_t i = 0; i < fp8_c.size(); ++i) {
        uint8_t code = (uint8_t) (rng() & 0xFFu);
        if ((code & 0x7Fu) == 0x7Fu) code = 0x30u;
        fp8_c[i] = code;
    }
    std::vector<float> f32_scale_128 = {0.01f, 0.02f, 0.03f, 0.04f};

    const std::string st_path = tmp.file("single.safetensors");
    check(write_safetensors(st_path, {
        {"blk.0.attn_norm.weight", "F32", {64, 256}, pack_f32(f32_vals)},
        {"blk.0.ffn_norm.weight", "F16", {32, 64}, pack_f16(f16_vals)},
        {"model.layers.1.ffn.shared_experts.w1.weight", "BF16", {32, 256}, pack_bf16(bf16_vals)},
        {"layers.2.attn.wo_b.weight", "F8_E4M3", {64, 256}, fp8_a},
        {"layers.2.attn.wo_b.weight_scale_inv", "F8_E8M0", {2, 8}, e8m0_a},
        {"blk.3.attn_output_b.weight", "F8_E4M3", {64, 64}, fp8_b},
        {"blk.3.attn_output_b_scale_inv", "F32", {2, 2}, pack_f32(f32_scale_32)},
        {"layers.4.ffn.shared_experts.w2.weight", "F8_E4M3", {256, 256}, fp8_c},
        {"layers.4.ffn.shared_experts.w2.scale", "F32", {2, 2}, pack_f32(f32_scale_128)},
    }), "write single.safetensors");

    WeightOverrideSet set;
    std::string err;
    check(open_weight_overrides(st_path, set, err), "open single.safetensors");
    check(set.overrides.size() == 6, "single.safetensors resolved 6 weight overrides");

    // GGUF shapes are innermost-first [ne0, ne1] = [cols, rows]!
    std::map<std::string, OverrideTarget> targets = {
        {"blk.0.attn_norm.weight", {0, {256, 64}, 64 * 256 * 4}},              // F32
        {"blk.0.ffn_norm.weight", {1, {64, 32}, 32 * 64 * 2}},                 // F16
        {"blk.1.ffn_gate_shexp.weight", {30, {256, 32}, 32 * 256 * 2}},        // BF16
        {"blk.2.attn_output_b.weight", {14, {256, 64}, 64 * 210}},             // Q6_K
        {"blk.3.attn_output_b.weight", {8, {64, 64}, 64 * 2 * 34}},            // Q8_0
        {"blk.4.ffn_down_shexp.weight", {8, {256, 256}, 256 * 8 * 34}},        // Q8_0 (multi-threaded)
    };
    check(validate_weight_overrides(set, targets, err), "validate single.safetensors against targets");

    // Verify F32 target exact match
    std::vector<uint8_t> out;
    check(materialize_weight_override(set, set.overrides.at("blk.0.attn_norm.weight"),
                                      targets.at("blk.0.attn_norm.weight"), out, err), "materialize F32->F32");
    check(out == pack_f32(f32_vals), "F32->F32 bitwise exact");

    // Verify F16 target exact match
    check(materialize_weight_override(set, set.overrides.at("blk.0.ffn_norm.weight"),
                                      targets.at("blk.0.ffn_norm.weight"), out, err), "materialize F16->F16");
    check(out == pack_f16(f16_vals), "F16->F16 bitwise exact");

    // Verify BF16 target exact match
    check(materialize_weight_override(set, set.overrides.at("blk.1.ffn_gate_shexp.weight"),
                                      targets.at("blk.1.ffn_gate_shexp.weight"), out, err), "materialize BF16->BF16");
    check(out == pack_bf16(bf16_vals), "BF16->BF16 bitwise exact");

    // Verify F8_E4M3 + F8_E8M0 -> Q6_K exact parity with independent decode + dequantize_q6_K RMSE
    check(materialize_weight_override(set, set.overrides.at("blk.2.attn_output_b.weight"),
                                      targets.at("blk.2.attn_output_b.weight"), out, err), "materialize FP8+E8M0->Q6_K");
    {
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (size_t r = 0; r < 64; ++r) {
            std::vector<float> ref_row(256);
            for (size_t c = 0; c < 256; ++c) {
                const float sc = std::ldexp(1.0f, (int) e8m0_a[(r / 32) * 8 + (c / 32)] - 127);
                ref_row[c] = ref_e4m3_decode(fp8_a[r * 256 + c]) * sc;
            }
            std::vector<uint8_t> ref_q6(210);
            check(quantize_f32_q6_k(ref_row.data(), 256, ref_q6.data(), err), "ref quantize_f32_q6_k row");
            if (std::memcmp(out.data() + r * 210, ref_q6.data(), 210) != 0) {
                check(false, "FP8+E8M0 -> Q6_K row bitwise parity");
                break;
            }
            float dq[256];
            basalt::dequantize_q6_K(out.data() + r * 210, dq);
            for (size_t c = 0; c < 256; ++c) {
                const double e = (double) dq[c] - (double) ref_row[c];
                sum_sq_err += e * e;
                sum_sq_ref += (double) ref_row[c] * (double) ref_row[c];
            }
        }
        const double rel_rmse = std::sqrt(sum_sq_err / sum_sq_ref);
        check(rel_rmse < 0.02, "FP8+E8M0 -> Q6_K dequantize_q6_K relative RMSE < 2%");
    }

    // Verify F8_E4M3 + F32 (32x32) -> Q8_0 exact parity against ref_quantize_q8_0
    check(materialize_weight_override(set, set.overrides.at("blk.3.attn_output_b.weight"),
                                      targets.at("blk.3.attn_output_b.weight"), out, err), "materialize FP8+F32(32)->Q8_0");
    {
        std::vector<float> ref_w(64 * 64);
        for (size_t r = 0; r < 64; ++r)
            for (size_t c = 0; c < 64; ++c)
                ref_w[r * 64 + c] = ref_e4m3_decode(fp8_b[r * 64 + c]) * f32_scale_32[(r / 32) * 2 + (c / 32)];
        std::vector<uint8_t> ref_q8(64 * 2 * 34);
        ref_quantize_q8_0(ref_w.data(), ref_w.size(), ref_q8.data());
        check(out == ref_q8, "FP8+F32(32) -> Q8_0 bitwise parity");
    }

    // Verify F8_E4M3 + F32 (128x128) -> Q8_0 multi-threaded exact parity
    check(materialize_weight_override(set, set.overrides.at("blk.4.ffn_down_shexp.weight"),
                                      targets.at("blk.4.ffn_down_shexp.weight"), out, err), "materialize FP8+F32(128)->Q8_0");
    {
        std::vector<float> ref_w(256 * 256);
        for (size_t r = 0; r < 256; ++r)
            for (size_t c = 0; c < 256; ++c)
                ref_w[r * 256 + c] = ref_e4m3_decode(fp8_c[r * 256 + c]) * f32_scale_128[(r / 128) * 2 + (c / 128)];
        std::vector<uint8_t> ref_q8(256 * 8 * 34);
        ref_quantize_q8_0(ref_w.data(), ref_w.size(), ref_q8.data());
        check(out == ref_q8, "FP8+F32(128) multi-threaded -> Q8_0 bitwise parity");
    }
}

void test_multi_file_directory() {
    // Mimics multi-file weight + companion scale directory layout (e.g. weights file + scales.safetensors)
    TempDir tmp("dir");
    std::mt19937 rng(99);

    std::vector<uint8_t> w0(64 * 64), w1(64 * 64);
    for (uint8_t& b : w0) {
        b = (uint8_t) (rng() & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b = 0x20u;
    }
    for (uint8_t& b : w1) {
        b = (uint8_t) (rng() & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b = 0x28u;
    }
    std::vector<uint8_t> s0 = {125, 126, 127, 128};
    std::vector<uint8_t> s1 = {124, 125, 126, 127};
    std::vector<uint8_t> s_unused = {127, 127, 127, 127};

    // Non-safetensors file in the same directory must be ignored
    const std::string readme = tmp.file("README.txt");
    check(write_bytes_file(readme, "notes\n", 6), "write README.txt");

    // Weight file + companion scales file with U8/F8_E8M0 scales (and an extra unused scale key)
    check(write_safetensors(tmp.file("patch.safetensors"), {
        {"layers.0.attn.wo_b.weight", "F8_E4M3", {64, 64}, w0},
        {"model.layers.1.attn.wo_b.weight", "F8_E4M3", {64, 64}, w1},
    }), "write patch.safetensors");
    check(write_safetensors(tmp.file("scales.safetensors"), {
        {"layers.0.attn.wo_b.scale", "F8_E8M0", {2, 2}, s0},
        {"layers.1.attn.wo_b.scale", "U8", {2, 2}, s1},      // tests model. prefix fallback + U8 scale dtype
        {"layers.9.attn.wo_b.scale", "F8_E8M0", {2, 2}, s_unused},
    }), "write scales.safetensors");

    WeightOverrideSet set;
    std::string err;
    check(open_weight_overrides(tmp.path.string(), set, err), "open multi-file directory");
    check(set.files.size() == 2, "directory discovered 2 safetensors files");
    check(set.files[0].find("patch.safetensors") != std::string::npos &&
          set.files[1].find("scales.safetensors") != std::string::npos,
          "directory files loaded in sorted filename order");
    check(set.overrides.size() == 2, "directory resolved 2 weight overrides");

    std::map<std::string, OverrideTarget> targets = {
        {"blk.0.attn_output_b.weight", {8, {64, 64}, 64 * 2 * 34}},
        {"blk.1.attn_output_b.weight", {0, {64, 64}, 64 * 64 * 4}},
    };
    check(validate_weight_overrides(set, targets, err), "validate multi-file directory overrides");

    std::vector<uint8_t> out;
    check(materialize_weight_override(set, set.overrides.at("blk.1.attn_output_b.weight"),
                                      targets.at("blk.1.attn_output_b.weight"), out, err),
          "materialize U8 scale override to F32");
    for (size_t r = 0; r < 64; ++r) {
        for (size_t c = 0; c < 64; ++c) {
            float got = 0.0f;
            std::memcpy(&got, out.data() + (r * 64 + c) * 4, 4);
            const float want = ref_e4m3_decode(w1[r * 64 + c]) * std::ldexp(1.0f, (int) s1[(r / 32) * 2 + (c / 32)] - 127);
            if (std::fabs(got - want) > 1e-6f) {
                check(false, "U8 scale FP8 decode exact value");
                return;
            }
        }
    }
    check(true, "U8 scale FP8 decode exact values");
}

void test_error_cases() {
    std::string err;
    WeightOverrideSet set;

    // 1. Missing file/dir
    check(!open_weight_overrides("/nonexistent/path/to/overrides.safetensors", set, err),
          "missing file fails closed");

    // 2. Empty directory (no .safetensors files)
    {
        TempDir tmp("empty");
        check(!open_weight_overrides(tmp.path.string(), set, err), "empty dir fails closed");
    }

    // 3. Oversized header (> 16 MiB)
    {
        TempDir tmp("bighdr");
        const std::string p = tmp.file("big.safetensors");
        uint8_t buf[16]{};
        const uint64_t bad_len = (16ull << 20) + 1;
        for (int i = 0; i < 8; ++i) buf[i] = (uint8_t) ((bad_len >> (i * 8)) & 0xFFu);
        check(write_bytes_file(p, buf, sizeof buf), "write oversized header file");
        check(!open_weight_overrides(p, set, err), "header > 16 MiB rejected");
    }

    // 4. Truncated shape array (sh->count != sh->items.size(), > 64 dimensions)
    {
        TempDir tmp("rank65");
        const std::string p = tmp.file("rank65.safetensors");
        std::string sh = "[";
        for (int i = 0; i < 65; ++i) {
            if (i > 0) sh += ",";
            sh += "1";
        }
        sh += "]";
        const std::string hdr = R"({"blk.0.attn_norm.weight":{"dtype":"F32","shape":)" + sh +
                                R"(,"data_offsets":[0,4]}})";
        check(write_safetensors_raw_header(p, hdr, std::vector<uint8_t>(4, 0)), "write rank-65 file");
        check(!open_weight_overrides(p, set, err), "sh->count != sh->items.size() rejected");
    }

    // 5. Overlapping non-empty data_offsets within a file
    {
        TempDir tmp("overlap");
        const std::string p = tmp.file("overlap.safetensors");
        const std::string hdr =
            R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}})";
        check(write_safetensors_raw_header(p, hdr, std::vector<uint8_t>(24, 0)), "write overlapping file");
        check(!open_weight_overrides(p, set, err), "overlapping data_offsets rejected");
    }

    // 6. Duplicate keys across files in a directory
    {
        TempDir tmp("dup");
        const std::vector<float> z(32, 1.0f);
        check(write_safetensors(tmp.file("a.safetensors"), {{"blk.0.attn_norm.weight", "F32", {32}, pack_f32(z)}}),
              "write dup a");
        check(write_safetensors(tmp.file("b.safetensors"), {{"blk.0.attn_norm.weight", "F32", {32}, pack_f32(z)}}),
              "write dup b");
        check(!open_weight_overrides(tmp.path.string(), set, err), "duplicate keys across files rejected");
    }

    // 7. Duplicate mapped target keys (HF + direct GGUF)
    {
        TempDir tmp("dupmap");
        const std::vector<float> z(32 * 32, 0.5f);
        const std::string p = tmp.file("dupmap.safetensors");
        check(write_safetensors(p, {
            {"layers.0.attn.wo_b.weight", "F32", {32, 32}, pack_f32(z)},
            {"blk.0.attn_output_b.weight", "F32", {32, 32}, pack_f32(z)},
        }), "write dup mapped keys");
        check(!open_weight_overrides(p, set, err), "duplicate mapped target keys rejected");
    }

    // 8. Missing scale for F8_E4M3
    {
        TempDir tmp("noscale");
        const std::string p = tmp.file("noscale.safetensors");
        check(write_safetensors(p, {{"layers.0.attn.wo_b.weight", "F8_E4M3", {32, 32}, std::vector<uint8_t>(32 * 32, 0x38)}}),
              "write fp8 without scale");
        check(!open_weight_overrides(p, set, err), "missing scale for F8_E4M3 rejected");
    }

    // 9. 0xFF E8M0 scale rejected during materialization
    {
        TempDir tmp("badscale");
        const std::string p = tmp.file("badscale.safetensors");
        check(write_safetensors(p, {
            {"layers.0.attn.wo_b.weight", "F8_E4M3", {32, 32}, std::vector<uint8_t>(32 * 32, 0x38)},
            {"layers.0.attn.wo_b.scale", "F8_E8M0", {1, 1}, {0xFFu}},
        }), "write 0xFF scale file");
        check(open_weight_overrides(p, set, err), "0xFF scale header parses");
        const OverrideTarget tgt{8, {32, 32}, 32 * 34};
        std::vector<uint8_t> out;
        check(!materialize_weight_override(set, set.overrides.at("blk.0.attn_output_b.weight"), tgt, out, err),
              "0xFF E8M0 scale rejected");
    }

    // 10. NaN / Inf weights rejected (F32, F16, BF16, F8_E4M3, and F32 scale)
    {
        TempDir tmp("nonfinite");
        std::vector<float> bad_nan(32, 1.0f);
        bad_nan[7] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> bad_inf(32, 1.0f);
        bad_inf[3] = std::numeric_limits<float>::infinity();

        const std::string p_nan = tmp.file("nan.safetensors");
        check(write_safetensors(p_nan, {{"blk.0.attn_norm.weight", "F32", {32}, pack_f32(bad_nan)}}), "write F32 NaN");
        check(open_weight_overrides(p_nan, set, err), "open F32 NaN");
        std::vector<uint8_t> out;
        check(!materialize_weight_override(set, set.overrides.at("blk.0.attn_norm.weight"), {0, {32}, 32 * 4}, out, err),
              "F32 NaN weight rejected");

        const std::string p_inf = tmp.file("inf.safetensors");
        check(write_safetensors(p_inf, {{"blk.0.attn_norm.weight", "F32", {32}, pack_f32(bad_inf)}}), "write F32 Inf");
        check(open_weight_overrides(p_inf, set, err), "open F32 Inf");
        check(!materialize_weight_override(set, set.overrides.at("blk.0.attn_norm.weight"), {0, {32}, 32 * 4}, out, err),
              "F32 Inf weight rejected");

        // F16 Inf
        std::vector<uint8_t> f16_inf(32 * 2, 0);
        const uint16_t inf16 = 0x7C00u;
        std::memcpy(f16_inf.data() + 4, &inf16, 2);
        const std::string p_f16 = tmp.file("f16inf.safetensors");
        check(write_safetensors(p_f16, {{"blk.0.attn_norm.weight", "F16", {32}, f16_inf}}), "write F16 Inf");
        check(open_weight_overrides(p_f16, set, err), "open F16 Inf");
        check(!materialize_weight_override(set, set.overrides.at("blk.0.attn_norm.weight"), {0, {32}, 32 * 4}, out, err),
              "F16 Inf weight rejected");

        // BF16 NaN
        std::vector<uint8_t> bf16_nan(32 * 2, 0);
        const uint16_t nanbf = 0x7FC0u;
        std::memcpy(bf16_nan.data() + 6, &nanbf, 2);
        const std::string p_bf16 = tmp.file("bf16nan.safetensors");
        check(write_safetensors(p_bf16, {{"blk.0.attn_norm.weight", "BF16", {32}, bf16_nan}}), "write BF16 NaN");
        check(open_weight_overrides(p_bf16, set, err), "open BF16 NaN");
        check(!materialize_weight_override(set, set.overrides.at("blk.0.attn_norm.weight"), {0, {32}, 32 * 4}, out, err),
              "BF16 NaN weight rejected");

        // F8_E4M3 NaN (0x7F)
        std::vector<uint8_t> fp8_nan(32 * 32, 0x38u);
        fp8_nan[17] = 0x7Fu;
        const std::string p_fp8 = tmp.file("fp8nan.safetensors");
        check(write_safetensors(p_fp8, {
            {"layers.0.attn.wo_b.weight", "F8_E4M3", {32, 32}, fp8_nan},
            {"layers.0.attn.wo_b.scale", "F8_E8M0", {1, 1}, {127u}},
        }), "write FP8 NaN");
        check(open_weight_overrides(p_fp8, set, err), "open FP8 NaN");
        check(!materialize_weight_override(set, set.overrides.at("blk.0.attn_output_b.weight"), {8, {32, 32}, 32 * 34}, out, err),
              "F8_E4M3 NaN weight rejected");

        // F32 Inf scale
        std::vector<float> inf_s = {std::numeric_limits<float>::infinity()};
        const std::string p_f32s = tmp.file("f32scaleinf.safetensors");
        check(write_safetensors(p_f32s, {
            {"layers.0.attn.wo_b.weight", "F8_E4M3", {32, 32}, std::vector<uint8_t>(32 * 32, 0x38u)},
            {"layers.0.attn.wo_b.scale", "F32", {1, 1}, pack_f32(inf_s)},
        }), "write F32 Inf scale");
        check(open_weight_overrides(p_f32s, set, err), "open F32 Inf scale");
        check(!materialize_weight_override(set, set.overrides.at("blk.0.attn_output_b.weight"), {8, {32, 32}, 32 * 34}, out, err),
              "F32 Inf scale rejected");
    }

    // 11. Shape mismatch ([ne1, ne0] vs [rows, cols]), unknown target tensor, file-backed tensor, unsupported target dtype
    {
        TempDir tmp("validate");
        const std::vector<float> z(32 * 64, 0.25f);
        const std::string p = tmp.file("shape.safetensors");
        check(write_safetensors(p, {{"layers.0.attn.wo_b.weight", "F32", {32, 64}, pack_f32(z)}}), "write shape test");
        check(open_weight_overrides(p, set, err), "open shape test");

        // Transposed target shape (GGUF [32, 64] means rows=64, cols=32 != [32, 64])
        std::map<std::string, OverrideTarget> bad_shape = {
            {"blk.0.attn_output_b.weight", {8, {32, 64}, 64 * 34}},
        };
        check(!validate_weight_overrides(set, bad_shape, err), "transposed shape mismatch rejected");

        // Unknown target tensor
        std::map<std::string, OverrideTarget> missing_tgt = {
            {"blk.1.attn_output_b.weight", {8, {64, 32}, 32 * 2 * 34}},
        };
        check(!validate_weight_overrides(set, missing_tgt, err), "unknown target tensor rejected");

        // Unsupported target dtype (Q4_K = 12)
        std::map<std::string, OverrideTarget> bad_dtype = {
            {"blk.0.attn_output_b.weight", {12, {64, 32}, 32 * 144}},
        };
        check(!validate_weight_overrides(set, bad_dtype, err), "unsupported target dtype rejected");

        // File-backed tensor refusal
        const std::string p_embd = tmp.file("embd.safetensors");
        check(write_safetensors(p_embd, {{"token_embd.weight", "F32", {32, 64}, pack_f32(z)}}), "write embd override");
        check(open_weight_overrides(p_embd, set, err), "open embd override");
        std::map<std::string, OverrideTarget> embd_tgt = {
            {"token_embd.weight", {8, {64, 32}, 32 * 2 * 34}},
        };
        check(!validate_weight_overrides(set, embd_tgt, err), "file-backed token_embd.weight rejected");
    }
}

}  // namespace

int main() {
    test_name_mapping();
    test_q8_0_and_q6_k_quantizers();
    test_single_file_all_dtypes();
    test_multi_file_directory();
    test_error_cases();
    if (g_fail) {
        std::fprintf(stderr, "ds41_weight_override_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_weight_override_test: PASS\n");
    return 0;
}
