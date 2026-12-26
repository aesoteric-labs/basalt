// CPU unit tests for DeepSeek-V4.1 attention RoPE and Q8_1 epilogue fusion invariants:
// - MqaArgs / MqaBatchArgs / MqaBatchDevArgs defaults & parameter-space size
// - Exact IEEE-754 butterfly equivalence between 32-lane (q8_1_store_fm), 16-lane (q8_1_store_fm_pair),
//   and 4-lane (q8_1_store_fm_quad) reduction trees
// - Bijection of the 32-row wo_a_grouped_q80_mma epilogue slot mapping (r16, lcol) <-> (tt, f, sl_lane)
// - Scratch sizing invariants for in-place Q8_1 reuse of oa_scratch and xq_scratch across R = 1..64
// - Q-RoPE float4 index mapping onto dims 448..511 and pairs 0..31.
#include "basalt/models/deepseek41/attn.hpp"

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

}  // namespace

int main() {
    test_args_defaults();
    test_butterfly_trees();
    test_mma_epilogue_bijection();
    test_scratch_and_qrope_mapping();
    if (g_fail) {
        std::printf("ds41_attn_fusion_test: FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("ds41_attn_fusion_test: PASS\n");
    return 0;
}
