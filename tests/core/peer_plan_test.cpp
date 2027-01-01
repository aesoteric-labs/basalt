// tests/core/peer_plan_test.cpp - CPU unit tests for peer decode active-token row compaction, Q8_1 compact wire
// quantization, and on-peer weighted top-K reduction CSR planning (include/basalt/core/peer_plan.hpp).
#include "basalt/core/peer_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

void test_empty_and_sparse_compaction() {
    std::string err;
    basalt::core::PeerActivePlan ap;
    const int32_t ids_empty[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    check(basalt::core::build_peer_active_plan(ids_empty, 2, 4, nullptr, nullptr, nullptr, ap, err), "null kind empty");
    check(ap.n_active == 0 && ap.res_groups == 0 && ap.res_rows == 0 && ap.fetch_rows == 0, "null kind zero work");

    // 32 tokens x 8 experts = 256 entries, only 4 tokens (t = 2, 11, 19, 30) hit peer experts -> 8x input compaction!
    constexpr int kT = 32, kK = 8;
    std::vector<int32_t> ids((size_t) kT * kK, 0);
    std::vector<int32_t> kind((size_t) kT * kK, 0);
    std::vector<float> w((size_t) kT * kK, 0.0f);
    for (int i = 0; i < kT * kK; ++i) {
        ids[(size_t) i] = i % 64;
        w[(size_t) i] = 0.05f * (float) ((i % 7) + 1);
    }
    // Token 2: 3 resident peer hits (k = 1, 4, 7)
    kind[2 * kK + 1] = 2; ids[2 * kK + 1] = 10;
    kind[2 * kK + 4] = 2; ids[2 * kK + 4] = 20;
    kind[2 * kK + 7] = 2; ids[2 * kK + 7] = 10;   // same expert as k=1 on another slot (or repeated)
    // Token 11: 1 fetched peer hit (k = 3)
    kind[11 * kK + 3] = 3; ids[11 * kK + 3] = 42;
    // Token 19: mixed resident (k = 0, 5) + fetched (k = 2, 6)
    kind[19 * kK + 0] = 2; ids[19 * kK + 0] = 20;
    kind[19 * kK + 2] = 3; ids[19 * kK + 2] = 42;
    kind[19 * kK + 5] = 2; ids[19 * kK + 5] = 30;
    kind[19 * kK + 6] = 3; ids[19 * kK + 6] = 43;
    // Token 30: 2 resident peer hits (k = 2, 5)
    kind[30 * kK + 2] = 2; ids[30 * kK + 2] = 30;
    kind[30 * kK + 5] = 2; ids[30 * kK + 5] = 10;

    check(basalt::core::build_peer_active_plan(ids.data(), kT, kK, kind.data(), w.data(), nullptr, ap, err),
          "sparse mixed plan");
    check(ap.n_active == 4, "4 active tokens out of 32 (8x compaction)");
    check(ap.active_tok == std::vector<int32_t>({2, 11, 19, 30}), "sorted active_tok");
    check(ap.tok_to_compact[2] == 0 && ap.tok_to_compact[11] == 1 && ap.tok_to_compact[19] == 2 &&
              ap.tok_to_compact[30] == 3 && ap.tok_to_compact[0] == -1 && ap.tok_to_compact[31] == -1,
          "tok_to_compact mapping");
    check(ap.res_groups == 3 && ap.res_rows == 7, "3 resident groups, 7 resident rows");
    check(ap.fetch_groups == 2 && ap.fetch_rows == 3, "2 fetched groups, 3 fetched rows");
    check(ap.reduce && ap.reduce_start.size() == 5 && ap.reduce_src.size() == 10 && ap.reduce_dst.size() == 4,
          "reduction CSR covers all 10 peer rows across 4 active tokens");

    // Verify fetched dst rows are disjoint from resident rows [0..7) -> [7..10).
    for (int32_t d : ap.res_dst) check(d >= 0 && d < 7, "res_dst in [0, 7)");
    for (int32_t d : ap.fetch_dst) check(d >= 7 && d < 10, "fetch_dst in [7, 10)");

    // Verify ascending k order in reduction CSR for mixed token 19 (compact index 2: k=0, 2, 5, 6).
    check(ap.reduce_start[2] == 4 && ap.reduce_start[3] == 8, "token 19 has 4 peer entries");
    check(ap.reduce_w[4] == w[19 * kK + 0] && ap.reduce_w[5] == w[19 * kK + 2] &&
              ap.reduce_w[6] == w[19 * kK + 5] && ap.reduce_w[7] == w[19 * kK + 6],
          "token 19 reduction weights in exact ascending k order");

    // Verify capacity refusal.
    check(!basalt::core::build_peer_active_plan(ids.data(), kT, kK, kind.data(), nullptr, nullptr, ap, err, 64),
          "refuses window exceeding max_entries");
}

void test_q8_1_cpu_quantizer() {
    constexpr int64_t kCols = 256;
    std::vector<float> x(kCols, 0.0f);
    std::vector<uint8_t> q8((size_t) (kCols / 32) * 36, 0xAA);

    // Block 0: all zeros -> d=0, s=0, qs=0
    // Block 1: exact +/- values with known sum
    for (int j = 0; j < 32; ++j) x[32 + j] = (float) (j - 16) * 0.25f;
    // Block 2: huge value > 65504 to verify finite half clamp (no inf/NaN!)
    for (int j = 0; j < 32; ++j) x[64 + j] = 10000.0f;   // sum = 320000 > 65504 -> clamped to 65504
    // Blocks 3..7: normal random distribution
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int64_t i = 96; i < kCols; ++i) x[(size_t) i] = nd(rng);

    basalt::core::quantize_q8_1_row_cpu(x.data(), q8.data(), kCols);

    // Block 0 check
    uint16_t d0 = 0, s0 = 0;
    std::memcpy(&d0, q8.data(), 2);
    std::memcpy(&s0, q8.data() + 2, 2);
    check(d0 == 0 && s0 == 0, "zero block has zero d and s");
    bool zq = true;
    for (int j = 0; j < 32; ++j) zq = zq && q8[(size_t) (4 + j)] == 0;
    check(zq, "zero block has zero qs");

    // Block 2 check: sum clamped to finite 65504 (f16 0x7BFF)
    uint16_t s2 = 0;
    std::memcpy(&s2, q8.data() + 2 * 36 + 2, 2);
    check(s2 == 0x7BFFu, "overflowing sum clamped to finite half max (65504)");

    // Dequantization accuracy check on blocks 1 and 3..7
    float max_err = 0.0f;
    for (int b = 1; b < (int) (kCols / 32); ++b) {
        if (b == 2) continue;
        uint16_t db = 0, sb = 0;
        std::memcpy(&db, q8.data() + (size_t) b * 36, 2);
        std::memcpy(&sb, q8.data() + (size_t) b * 36 + 2, 2);
        const float d = basalt::kernels::f32_from_f16(db);
        const float s = basalt::kernels::f32_from_f16(sb);
        float ref_sum = 0.0f;
        const int8_t* qs = reinterpret_cast<const int8_t*>(q8.data() + (size_t) b * 36 + 4);
        for (int j = 0; j < 32; ++j) {
            const float xv = x[(size_t) (b * 32 + j)];
            ref_sum += xv;
            max_err = std::fmax(max_err, std::fabs(xv - d * (float) qs[j]));
        }
        check(std::fabs(s - ref_sum) <= 0.01f * std::fmax(1.0f, std::fabs(ref_sum)), "q8_1 block sum matches");
    }
    check(max_err < 0.05f, "q8_1 dequant max error within 0.5*d");
}

void test_randomized_reduction_equivalence() {
    std::mt19937 rng(98765);
    constexpr int kExp = 32;
    constexpr int kWidth = 64;
    // Fixed per-expert outputs for each token: expert_out[(t * kExp + e) * kWidth + c]
    for (int trial = 0; trial < 200; ++trial) {
        const int T = (int) (rng() % 24) + 1;
        const int K = (int) (rng() % 8) + 1;
        std::vector<int32_t> ids((size_t) T * K), kind((size_t) T * K);
        std::vector<float> w((size_t) T * K);
        std::vector<int32_t> custom_dst((size_t) T, -1);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < K; ++j) {
                const size_t idx = (size_t) (t * K + j);
                ids[idx] = (int32_t) (rng() % kExp);
                const int r = (int) (rng() % 10);
                kind[idx] = r < 4 ? 0 : (r < 8 ? 2 : 3);   // 40% non-peer, 40% resident peer, 20% fetched peer
                w[idx] = ud(rng);
                if (kind[idx] != 0 && custom_dst[(size_t) t] < 0) custom_dst[(size_t) t] = (int32_t) idx;
            }
        }
        const bool use_override = (trial % 2) == 1;
        basalt::core::PeerActivePlan ap;
        std::string err;
        check(basalt::core::build_peer_active_plan(ids.data(), T, K, kind.data(), w.data(),
                                                   use_override ? custom_dst.data() : nullptr, ap, err),
              "random plan builds");

        // Synthesize deterministic per-(token, expert) output vectors and populate peer d_out_ via compacted plan.
        auto synth = [](int tok, int exp, int c) -> float {
            return std::sin((float) (tok * 13 + exp * 7 + c * 3 + 1)) * 0.5f;
        };
        const int total_rows = ap.res_rows + ap.fetch_rows;
        std::vector<float> d_out((size_t) total_rows * kWidth, 0.0f);
        for (int g = 0; g < ap.res_groups; ++g) {
            const int32_t eid = ap.res_experts[(size_t) g];
            for (int r = ap.res_start[(size_t) g]; r < ap.res_start[(size_t) g + 1]; ++r) {
                const int orig_tok = ap.active_tok[(size_t) ap.res_tok[(size_t) r]];
                const int dst_r = ap.res_dst[(size_t) r];
                for (int c = 0; c < kWidth; ++c) d_out[(size_t) dst_r * kWidth + (size_t) c] = synth(orig_tok, eid, c);
            }
        }
        for (int g = 0; g < ap.fetch_groups; ++g) {
            const int32_t eid = ap.fetch_experts[(size_t) g];
            for (int r = ap.fetch_start[(size_t) g]; r < ap.fetch_start[(size_t) g + 1]; ++r) {
                const int orig_tok = ap.active_tok[(size_t) ap.fetch_tok[(size_t) r]];
                const int dst_r = ap.fetch_dst[(size_t) r];
                for (int c = 0; c < kWidth; ++c) d_out[(size_t) dst_r * kWidth + (size_t) c] = synth(orig_tok, eid, c);
            }
        }

        const int out_slots = use_override ? (T * K) : T;
        std::vector<float> got((size_t) out_slots * kWidth, -99.0f);
        basalt::core::peer_reduce_reference_cpu(ap, d_out.data(), kWidth, got.data());

        // Compare against naive ascending-k sum over all peer entries per token: must be BIT-FOR-BIT identical!
        for (int t = 0; t < T; ++t) {
            bool any_peer = false;
            std::vector<float> ref(kWidth, 0.0f);
            for (int j = 0; j < K; ++j) {
                const size_t idx = (size_t) (t * K + j);
                if (kind[idx] != 2 && kind[idx] != 3) continue;
                any_peer = true;
                for (int c = 0; c < kWidth; ++c) ref[(size_t) c] = std::fmaf(w[idx], synth(t, ids[idx], c), ref[(size_t) c]);
            }
            if (!any_peer) {
                if (!use_override) {
                    for (int c = 0; c < kWidth; ++c)
                        check(got[(size_t) t * kWidth + (size_t) c] == -99.0f, "inactive token untouched");
                }
                continue;
            }
            const int dst_idx = use_override ? custom_dst[(size_t) t] : t;
            check(std::memcmp(got.data() + (size_t) dst_idx * kWidth, ref.data(), (size_t) kWidth * sizeof(float)) == 0,
                  "reduced token row bitwise identical to naive ascending-k FP32 sum");
        }
    }
}

}  // namespace

int main() {
    test_empty_and_sparse_compaction();
    test_q8_1_cpu_quantizer();
    test_randomized_reduction_equivalence();
    std::printf(g_fails == 0 ? "peer_plan_test: ok\n" : "peer_plan_test: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
