// src/models/deepseek41/dfly_test.cpp - CPU unit tests for DeepSeek-V4.1 DFly2 metadata, MXFP4 repacking,
// geometry validation, VRAM byte accounting, and tap source-row resolution. Runs without a GPU.
#include "models/deepseek41/dfly_meta.hpp"
#include "models/deepseek41/dspark_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::deepseek41;

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

// Reference OCP E2M1 values (doubled, matching kvalues_mxfp4 in dspark_kernels.cu)
constexpr double kE2m1Doubled[16] = {
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
    -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
};

double mxfp4_half_scale(uint8_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
    float f = 0.f;
    std::memcpy(&f, &bits, 4);
    return (double) f;
}

double ocp_e8m0_scale(uint8_t e) {
    return std::ldexp(1.0, (int) e - 127);
}

void test_mxfp4_repack() {
    std::mt19937 rng(42);
    const int rows = 7;
    const int cols = 256;
    const int nb = cols / 32;
    std::vector<uint8_t> codes((size_t) rows * (size_t) (cols / 2));
    std::vector<uint8_t> scales((size_t) rows * (size_t) nb);
    std::vector<uint8_t> packed((size_t) rows * mxfp4_row_bytes(cols), 0xCC);

    // Cover every E2M1 nibble and representative E8M0 scale exponents (including 0, 1, 2, 126, 127, 128, 254).
    const uint8_t test_exps[] = {0, 1, 2, 118, 126, 127, 128, 140, 254};
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < cols / 2; ++i) {
            if (r == 0 && i < 16) {
                codes[(size_t) r * (size_t) (cols / 2) + (size_t) i] =
                    (uint8_t) ((i & 0xF) | (((15 - i) & 0xF) << 4));
            } else {
                codes[(size_t) r * (size_t) (cols / 2) + (size_t) i] = (uint8_t) (rng() & 0xFFu);
            }
        }
        for (int b = 0; b < nb; ++b) {
            scales[(size_t) r * (size_t) nb + (size_t) b] = test_exps[(r * nb + b) % (sizeof(test_exps) / sizeof(test_exps[0]))];
        }
    }

    dfly_repack_mxfp4_rows(codes.data(), scales.data(), rows, cols, packed.data());

    std::vector<float> x((size_t) cols);
    for (int i = 0; i < cols; ++i) x[(size_t) i] = ((float) (rng() % 2001) - 1000.f) * 0.001f;

    for (int r = 0; r < rows; ++r) {
        // Reference directly from HF (codes, scales)
        double ref_dot = 0.0;
        for (int c = 0; c < cols; ++c) {
            const uint8_t byte = codes[(size_t) r * (size_t) (cols / 2) + (size_t) (c / 2)];
            const uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0x0Fu);
            const double val = (kE2m1Doubled[nib] * 0.5) * ocp_e8m0_scale(scales[(size_t) r * (size_t) nb + (size_t) (c / 32)]);
            ref_dot += val * (double) x[(size_t) c];
        }
        // Decoded as ggml MXFP4 (identical to dspark_kernels.cu / dspark_parity.cpp)
        double got_dot = 0.0;
        const uint8_t* row_p = packed.data() + (size_t) r * mxfp4_row_bytes(cols);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row_p + (size_t) b * kMxfp4BlockBytes;
            const double sc = mxfp4_half_scale(blk[0]);
            for (int j = 0; j < 16; ++j) {
                got_dot += sc * kE2m1Doubled[blk[1 + j] & 0x0Fu] * (double) x[(size_t) (b * 32 + j)];
                got_dot += sc * kE2m1Doubled[blk[1 + j] >> 4] * (double) x[(size_t) (b * 32 + j + 16)];
            }
        }
        const double diff = std::fabs(ref_dot - got_dot);
        const double tol = 1e-12 * std::max(1.0, std::fabs(ref_dot));
        check(diff <= tol, "dfly_repack_mxfp4_rows exact dot parity");
    }
}

void test_source_row() {
    // Window [100..105] (6 tokens):
    check(dfly_source_row(100, 6, 106) == 5, "all accepted -> row 5");
    check(dfly_source_row(100, 6, 103) == 2, "partial accept -> row 2");
    check(dfly_source_row(100, 6, 101) == 0, "zero drafts accepted -> row 0");
    check(dfly_source_row(100, 6, 100) == -1, "anchor before window -> -1");
    check(dfly_source_row(100, 6, 107) == -1, "anchor past window -> -1");
    check(dfly_source_row(-1, 0, 10) == -1, "invalidated tap -> -1");
    check(dfly_source_row(0, 1, 0) == -1, "anchor pos 0 -> -1");
    check(dfly_source_row(0, 1, 1) == 0, "anchor pos 1 after pos 0 -> row 0");
}

Geometry make_dsv41_geometry() {
    Geometry g;
    g.n_layers = 40;
    g.n_embd = 5120;
    g.n_vocab = 129280;
    g.n_head = 64;
    g.head_dim = 512;
    g.rope_dim = 64;
    g.q_lora = 1280;
    g.window = 128;
    g.o_groups = 8;
    g.o_lora = 1024;
    g.n_expert = 384;
    g.n_used = 6;
    g.n_ff_exp = 2304;
    g.n_shared = 1;
    g.weight_scale = 1.5f;
    g.rms_eps = 1e-20f;
    g.hc_eps = 1e-6f;
    g.sinkhorn_iters = 20;
    g.idx_heads = 32;
    g.idx_dim = 128;
    g.idx_top_k = 512;
    g.rope_base = 10000.f;
    g.comp_rope_base = 160000.f;
    g.context_length = 1048576;
    g.yarn_factor = 16.f;
    g.yarn_beta_fast = 32.f;
    g.yarn_beta_slow = 1.f;
    g.yarn_orig_ctx = 65536;
    g.compress_ratio.assign(40, 1);
    g.compress_ratio[0] = 0;
    g.compress_ratio[1] = 0;
    for (int l = 2; l < 20; ++l) g.compress_ratio[(size_t) l] = 2;
    return g;
}

DflyConfig make_valid_dfly_config() {
    DflyConfig c;
    c.n_layers = 3;
    c.mask_token_id = 128799;
    c.target_kv_layers = {28, 32, 36};
    c.target_index_layers = {28, 32, 36};
    c.corr_source_layer = 2;
    return c;
}

void test_geometry_and_bytes() {
    const Geometry g = make_dsv41_geometry();
    const DflyConfig c = make_valid_dfly_config();
    std::string err;
    check(dfly_validate_with_geometry(c, g, err), "valid DS-V4.1 DFly2 config validates");

    // Weight bytes sanity: ~8.05 - 8.20 GB (7.22 GB MXFP4 experts + ~0.88 GB Q8_0/F32 dense)
    const uint64_t wb = dfly_weight_bytes(c);
    check(wb > 7500000000ull && wb < 9000000000ull, "dfly_weight_bytes in expected 7.5-9.0 GB range");

    // Negative cases
    {
        DflyConfig bad = c;
        bad.target_kv_layers[0] = 14;   // ratio-2 layer
        check(!dfly_validate_with_geometry(bad, g, err), "ratio-2 target_kv_layer rejected");
    }
    {
        DflyConfig bad = c;
        bad.target_index_layers[1] = 30;   // not an index source
        check(!dfly_validate_with_geometry(bad, g, err), "non-index-source target_index_layer rejected");
    }
    {
        DflyConfig bad = c;
        bad.rope_theta = 10000.f;
        check(!dfly_validate_with_geometry(bad, g, err), "mismatched RoPE theta rejected");
    }
    {
        DflyConfig bad = c;
        bad.n_embd = 4096;
        check(!dfly_validate_with_geometry(bad, g, err), "mismatched hidden_size rejected");
    }
}

void test_checkpoint_errors() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "basalt_ds41_dfly_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto write_text = [&](const std::string& name, const std::string& content) {
        std::ofstream f(tmp / name, std::ios::binary);
        f.write(content.data(), (std::streamsize) content.size());
    };

    DflyCheckpoint ck;
    std::string err;

    // Missing config.json
    check(!parse_dfly_checkpoint(tmp.string(), ck, err), "missing config.json fails");

    // Wrong architecture
    write_text("config.json", R"({"architectures":["WrongModel"],"dfly_config":{}})");
    check(!parse_dfly_checkpoint(tmp.string(), ck, err), "wrong architecture fails");

    // causal_block=true rejected
    write_text("config.json", R"({
      "architectures":["DFlyDeepseekV41DraftModel"],
      "dfly_config":{"block_size":6,"causal_block":true,"mtp_fusion":"slot0","mask_token_id":128799,
                     "target_kv_layers":[28,32,36],"target_index_layers":[28,32,36]}
    })");
    check(!parse_dfly_checkpoint(tmp.string(), ck, err), "causal_block=true fails");

    fs::remove_all(tmp, ec);

    // Optional live checkpoint metadata check when real weights are present on disk
    const char* env_dir = std::getenv("BASALT_DFLY2_DIR");
    const std::string real_dir =
        env_dir && *env_dir ? std::string(env_dir) : "/home/vladimir/llm-experiments/aeso-engine-gate-20261206/dfly2-b6";
    if (fs::exists(fs::path(real_dir) / "config.json")) {
        std::string rerr;
        DflyCheckpoint real_ck;
        const bool parsed = parse_dfly_checkpoint(real_dir, real_ck, rerr);
        if (!parsed) std::fprintf(stderr, "real checkpoint parse error: %s\n", rerr.c_str());
        check(parsed, "real DS-V4.1-Flash-DFly2-B6 checkpoint parses and verifies all 2392 tensors");
        if (parsed) {
            const Geometry g = make_dsv41_geometry();
            check(dfly_validate_with_geometry(real_ck.cfg, g, rerr), "real DFly2 config matches DS-V4.1 geometry");
            check(real_ck.cfg.n_layers == 3 && real_ck.cfg.block_size == 6 && real_ck.cfg.mask_token_id == 128799,
                  "real DFly2 core fields match");
            check(real_ck.cfg.corr_source_layer == 2, "real DFly2 source_layer=-1 resolves to 2");
            std::printf("real DFly2 checkpoint verified (%zu shards, %zu tensors, %.2f GiB GPU weights)\n",
                        real_ck.shards.size(), real_ck.tensors.size(),
                        (double) dfly_weight_bytes(real_ck.cfg) / (double) (1ull << 30));
        }
    }
}

}  // namespace

int main() {
    test_mxfp4_repack();
    test_source_row();
    test_geometry_and_bytes();
    test_checkpoint_errors();
    if (g_fail) {
        std::fprintf(stderr, "ds41_dfly_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_dfly_test: PASS\n");
    return 0;
}
