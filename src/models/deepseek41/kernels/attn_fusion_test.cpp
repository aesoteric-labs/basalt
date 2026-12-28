// CPU unit tests for DeepSeek-V4.1 attention RoPE and Q8_1 epilogue fusion invariants:
// - MqaArgs / MqaBatchArgs / MqaBatchDevArgs defaults & parameter-space size
// - Exact IEEE-754 butterfly equivalence between 32-lane (q8_1_store_fm), 16-lane (q8_1_store_fm_pair),
//   and 4-lane (q8_1_store_fm_quad) reduction trees
// - Bijection of the 32-row wo_a_grouped_q80_mma epilogue slot mapping (r16, lcol) <-> (tt, f, sl_lane)
// - Scratch sizing invariants for in-place Q8_1 reuse of oa_scratch and xq_scratch across R = 1..64
// - Q-RoPE float4 index mapping onto dims 448..511 and pairs 0..31.
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Simulate 32-lane butterfly reduction (o = 16, 8, 4, 2, 1) as in q8_1_store_fm.
float reduce_32(const float x[32]) {
    float a[32];
    std::memcpy(a, x, sizeof(a));
    for (int o = 16; o > 0; o >>= 1) {
        float b[32];
        for (int l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ o];
        std::memcpy(a, b, sizeof(a));
    }
    return a[0];
}

// Simulate 16-lane pair reduction (q8_1_store_fm_pair): lane16 holds (2*lane16, 2*lane16+1).
float reduce_16_pair(const float x[32]) {
    float s0[16], s1[16];
    for (int l = 0; l < 16; ++l) {
        s0[l] = x[2 * l];
        s1[l] = x[2 * l + 1];
    }
    for (int o = 8; o > 0; o >>= 1) {
        float n0[16], n1[16];
        for (int l = 0; l < 16; ++l) {
            n0[l] = s0[l] + s0[l ^ o];
            n1[l] = s1[l] + s1[l ^ o];
        }
        std::memcpy(s0, n0, sizeof(s0));
        std::memcpy(s1, n1, sizeof(s1));
    }
    return s0[0] + s1[0];
}

// Simulate 4-lane quad reduction (q8_1_store_fm_quad): q4 holds (8*j+2*q4, 8*j+2*q4+1) for j=0..3.
float reduce_4_quad(const float x[32]) {
    float se[4], so[4];
    for (int q4 = 0; q4 < 4; ++q4) {
        const float v0[4] = {x[0 + 2 * q4], x[8 + 2 * q4], x[16 + 2 * q4], x[24 + 2 * q4]};
        const float v1[4] = {x[1 + 2 * q4], x[9 + 2 * q4], x[17 + 2 * q4], x[25 + 2 * q4]};
        se[q4] = (v0[0] + v0[2]) + (v0[1] + v0[3]);
        so[q4] = (v1[0] + v1[2]) + (v1[1] + v1[3]);
    }
    for (int o : {2, 1}) {
        float ne[4], no[4];
        for (int q4 = 0; q4 < 4; ++q4) {
            ne[q4] = se[q4] + se[q4 ^ o];
            no[q4] = so[q4] + so[q4 ^ o];
        }
        std::memcpy(se, ne, sizeof(se));
        std::memcpy(so, no, sizeof(so));
    }
    return se[0] + so[0];
}

void test_args_defaults() {
    MqaArgs a{};
    MqaBatchArgs ba{};
    MqaBatchDevArgs da{};
    check(a.out == nullptr && a.out_q8 == nullptr && !a.apply_q_rope, "MqaArgs defaults");
    check(ba.out == nullptr && ba.out_q8 == nullptr && !ba.apply_q_rope, "MqaBatchArgs defaults");
    check(da.out == nullptr && da.out_q8 == nullptr && !da.apply_q_rope, "MqaBatchDevArgs defaults");
    check(sizeof(MqaBatchArgs) <= 4096, "MqaBatchArgs fits kernel param limit");
    check(kAttnHeadDim % 32 == 0 && kAttnOutRank % 32 == 0 && kAttnRopeDim == 64 && kAttnNopeDim == 448,
          "attention Q8_1 and RoPE block geometry");
}

void test_butterfly_trees() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.5f);
    for (int iter = 0; iter < 1000; ++iter) {
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = dist(rng);
        if (iter == 0) std::memset(x, 0, sizeof(x));
        if (iter == 1) {
            for (int i = 0; i < 32; ++i) x[i] = (i & 1) ? 1e3f : -1e-3f;
        }
        if (iter == 2) {
            for (int i = 0; i < 32; ++i) x[i] = (i % 3 == 0) ? 1e4f : -3333.333f;
        }
        const float r32 = reduce_32(x);
        const float r16 = reduce_16_pair(x);
        const float r4 = reduce_4_quad(x);
        check(f32_bits(r32) == f32_bits(r16), "q8_1_store_fm_pair matches q8_1_store_fm sum bitwise");
        check(f32_bits(r32) == f32_bits(r4), "q8_1_store_fm_quad matches q8_1_store_fm sum bitwise");
    }
}

void test_mma_epilogue_bijection() {
    for (int nt : {1, 2, 4, 6, 8}) {
        const int nc = 8 * nt;
        const int slots = 128 * nt;
        std::vector<int> seen((size_t) slots, 0);
        for (int lcol = 0; lcol < nc; ++lcol) {
            for (int r16 = 0; r16 < 16; ++r16) {
                const int tt = lcol >> 3;
                const int f = ((r16 >> 3) << 1) | (lcol & 1);
                const int sl_lane = ((r16 & 7) << 2) | ((lcol & 7) >> 1);
                const int slot = (tt * 4 + f) * 32 + sl_lane;
                check(slot >= 0 && slot < slots, "slot in range");
                const int dec_lane = slot & 31;
                const int dec_f = (slot >> 5) & 3;
                const int dec_tt = slot >> 7;
                const int dec_row = (dec_lane >> 2) + 8 * (dec_f >> 1);
                const int dec_lcol = 8 * dec_tt + 2 * (dec_lane & 3) + (dec_f & 1);
                check(dec_row == r16 && dec_lcol == lcol, "MMA epilogue inverse coordinate matches forward");
                ++seen[(size_t) slot];
            }
        }
        for (int s = 0; s < slots; ++s) check(seen[(size_t) s] == 1, "MMA epilogue slot visited exactly once");
    }
}

void test_scratch_and_qrope_mapping() {
    constexpr size_t kQ81BlockBytes = 36;
    constexpr int kOutWidth = kAttnGroups * kAttnOutRank;
    for (int R = 1; R <= kAttnMaxRows; ++R) {
        const size_t oa_f32_bytes = (size_t) R * kOutWidth * sizeof(float);
        const size_t oa_q8_bytes = (size_t) R * (kOutWidth / 32) * kQ81BlockBytes;
        const size_t attn_q8_bytes = (size_t) R * (kAttnHeads * kAttnHeadDim / 32) * kQ81BlockBytes;
        check(oa_f32_bytes >= oa_q8_bytes, "oa_scratch holds fused oa_q8 blocks");
        check(attn_q8_bytes >= oa_q8_bytes, "xq_scratch sized for attn_q8 also covers oa_q8");
    }
    std::vector<int> pair_seen(kAttnRopeDim / 2, 0);
    for (int e4 = 0; e4 < kAttnHeadDim / 4; ++e4) {
        if (e4 >= kAttnNopeDim / 4) {
            const int p0 = (e4 - kAttnNopeDim / 4) * 2;
            check(p0 >= 0 && p0 + 1 < kAttnRopeDim / 2, "q_rope pair index in bounds");
            check(4 * e4 == kAttnNopeDim + 2 * p0, "q_rope dim matches rope_rows");
            ++pair_seen[(size_t) p0];
            ++pair_seen[(size_t) (p0 + 1)];
        }
    }
    for (int p = 0; p < kAttnRopeDim / 2; ++p) check(pair_seen[(size_t) p] == 1, "every q_rope pair covered once");
}

// Host mirror of attn_index_topk.cuh::order_key (integer-bit canonicalization of -0.0f and +0.0f).
uint32_t order_key_cpu(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) == 0u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

void test_order_key_signed_zero() {
    auto from_bits = [](uint32_t u) {
        float f = 0.f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    const float neg_inf = -INFINITY;
    const float neg_max = -FLT_MAX;
    const float neg_one = -1.0f;
    const float neg_min = from_bits(0x80000001u);  // -FLT_TRUE_MIN
    const float neg_zero = from_bits(0x80000000u);
    const float pos_zero = from_bits(0x00000000u);
    const float pos_min = from_bits(0x00000001u);  // +FLT_TRUE_MIN
    const float pos_one = 1.0f;
    const float pos_max = FLT_MAX;
    const float pos_inf = INFINITY;

    check(order_key_cpu(neg_zero) == 0x80000000u, "order_key(-0.0f) == 0x80000000u");
    check(order_key_cpu(pos_zero) == 0x80000000u, "order_key(+0.0f) == 0x80000000u");
    check(order_key_cpu(neg_zero) == order_key_cpu(pos_zero), "-0.0f and +0.0f produce identical radix keys");
    const float ordered[] = {neg_inf, neg_max, neg_one, neg_min, neg_zero, pos_min, pos_one, pos_max, pos_inf};
    for (size_t i = 0; i + 1 < std::size(ordered); ++i) {
        check(order_key_cpu(ordered[i]) < order_key_cpu(ordered[i + 1]), "order_key strictly monotone across boundaries");
    }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1000.f, 1000.f);
    for (int i = 0; i < 10000; ++i) {
        const float a = (i % 97 == 0) ? neg_zero : (i % 97 == 1 ? pos_zero : dist(rng));
        const float b = (i % 89 == 0) ? pos_zero : (i % 89 == 1 ? neg_zero : dist(rng));
        const uint32_t ka = order_key_cpu(a), kb = order_key_cpu(b);
        if (a < b) check(ka < kb, "order_key preserves <");
        else if (a > b) check(ka > kb, "order_key preserves >");
        else check(ka == kb, "order_key preserves == (including signed zeros)");
    }
}

void test_dense_bypass_and_grouping_invariants() {
    auto dense_ok = [](IndexMode m, int nv, int bs, int cand_blocks, int cn, int n_blk) {
        const int cand_cap = std::min(cand_blocks, kMaxCandBlocks);
        if (m == IndexMode::Full) return nv <= kTopK;
        if (m == IndexMode::Level1) return nv <= kTopK && ((nv + bs - 1) / bs) <= cand_cap;
        const bool all_blks = cn >= n_blk;
        return all_blks ? (nv <= kTopK) : (cn * bs <= kTopK);
    };
    check(dense_ok(IndexMode::Full, 0, 8, 2048, 0, 100), "Full dense at nv=0");
    check(dense_ok(IndexMode::Full, 512, 8, 2048, 0, 100), "Full dense at nv=512");
    check(!dense_ok(IndexMode::Full, 513, 8, 2048, 0, 100), "Full sparse at nv=513");
    check(dense_ok(IndexMode::Level1, 512, 8, 64, 0, 100), "Level1 dense at nv=512, cand=64");
    check(!dense_ok(IndexMode::Level1, 512, 8, 63, 0, 100), "Level1 not dense when n_eff_blk > cand_blocks");
    check(dense_ok(IndexMode::Level2, 512, 8, 2048, 64, 8192), "Level2 dense when cn*bs <= kTopK even if cn < n_blk");
    check(!dense_ok(IndexMode::Level2, 600, 8, 2048, 65, 8192), "Level2 sparse when cn*bs > kTopK");
    // Level2 all_blks (cn >= n_blk) with cand_blocks < n_blk clamps eff_nv to score_ld = min(n_comp, cand_cap * bs).
    auto l2_all_blks_eff_nv = [](int nv, int score_ld) { return (score_ld > 0) ? std::min(nv, score_ld) : nv; };
    check(l2_all_blks_eff_nv(200, 64) == 64, "Level2 all_blks clamps eff_nv to score_ld");
    check(l2_all_blks_eff_nv(40, 64) == 40, "Level2 all_blks preserves nv when nv <= score_ld");
    check(l2_all_blks_eff_nv(200, 0) == 200, "Level2 all_blks leaves nv unchanged if score_ld == 0");

    // Verify contiguous flat-tile partition covers every (group, tile) exactly once across heterogeneous workloads.
    for (int num_ctas : {1, 4, 17, 168, 512}) {
        const std::vector<int> tiles = {0, 1, 3, 256, 7, 1024, 64};
        std::vector<int> off(tiles.size() + 1, 0);
        for (size_t i = 0; i < tiles.size(); ++i) off[i + 1] = off[i] + tiles[i];
        const int total = off.back();
        std::vector<int> hits((size_t) total, 0);
        for (int b = 0; b < num_ctas; ++b) {
            const int lo = (int) (((int64_t) b * total) / num_ctas);
            const int hi = (int) (((int64_t) (b + 1) * total) / num_ctas);
            int g = 0;
            while (g < (int) tiles.size() && off[(size_t) g + 1] <= lo) ++g;
            int cur = lo;
            while (cur < hi && g < (int) tiles.size()) {
                if (off[(size_t) g + 1] <= cur) { ++g; continue; }
                const int end = std::min(hi, off[(size_t) g + 1]);
                for (int t = cur; t < end; ++t) ++hits[(size_t) t];
                cur = end;
                ++g;
            }
        }
        for (int t = 0; t < total; ++t) check(hits[(size_t) t] == 1, "flat tile visited exactly once");
    }
}

}  // namespace

int main() {
    test_args_defaults();
    test_butterfly_trees();
    test_mma_epilogue_bijection();
    test_scratch_and_qrope_mapping();
    test_order_key_signed_zero();
    test_dense_bypass_and_grouping_invariants();
    if (g_fail) {
        std::printf("ds41_attn_fusion_test: FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("ds41_attn_fusion_test: PASS\n");
    return 0;
}
