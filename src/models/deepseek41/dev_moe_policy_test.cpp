// src/models/deepseek41/dev_moe_policy_test.cpp - CPU unit tests for DeepSeek-V4.1 device-side routed STQ MoE policy,
// status encoding, eligibility guards, and reference grouping planner.
#include "models/deepseek41/dev_moe_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace ds = basalt::models::deepseek41;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                               \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

void test_status_encoding_and_gen() {
    CHECK(ds::dev_moe_next_gen(0u) == 1u);
    CHECK(ds::dev_moe_next_gen(1u) == 2u);
    CHECK(ds::dev_moe_next_gen(0xfffffffeu) == 0xffffffffu);
    CHECK(ds::dev_moe_next_gen(0xffffffffu) == 1u);   // wraps skipping 0

    const uint64_t w0 = ds::dev_moe_pack_status(42u, 0u, 384u);
    CHECK(ds::dev_moe_status_gen(w0) == 42u);
    CHECK(ds::dev_moe_status_misses(w0) == 0u);
    CHECK(ds::dev_moe_status_groups(w0) == 384u);

    const uint64_t w1 = ds::dev_moe_pack_status(0xffffffffu, 512u, 0u);
    CHECK(ds::dev_moe_status_gen(w1) == 0xffffffffu);
    CHECK(ds::dev_moe_status_misses(w1) == 512u);
    CHECK(ds::dev_moe_status_groups(w1) == 0u);

    const uint64_t w2 = ds::dev_moe_pack_status(7u, 19u, 123u);
    CHECK(ds::dev_moe_status_gen(w2) == 7u);
    CHECK(ds::dev_moe_status_misses(w2) == 19u);
    CHECK(ds::dev_moe_status_groups(w2) == 123u);
}

void test_eligibility_and_grid() {
    // DeepSeek-V4.1 real geometry: 5120 x 2304, 384 experts, top-6, R = 1..64.
    CHECK(ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 6, 1, 64, true, true));
    CHECK(ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 6, 32, 64, true, true));
    CHECK(ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 6, 64, 64, true, true));
    // Guard rejections
    CHECK(!ds::dev_moe_layer_eligible(false, 5120, 2304, 384, 6, 1, 64, true, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 6, 1, 64, false, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 6, 1, 64, true, false));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 6, 0, 64, true, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 6, 65, 64, true, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2304, 513, 6, 1, 64, true, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5100, 2304, 384, 6, 1, 64, true, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2300, 384, 6, 1, 64, true, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 9, 1, 64, true, true));
    CHECK(!ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 8, 65, 65, true, true));   // 65 * 8 > 512
    CHECK(ds::dev_moe_layer_eligible(true, 5120, 2304, 384, 8, 64, 64, true, true));    // 64 * 8 == 512

    // Grid Y sizing
    CHECK(ds::dev_moe_grid_groups(0, 384) == 0);
    CHECK(ds::dev_moe_grid_groups(6, 384) == 6);
    CHECK(ds::dev_moe_grid_groups(48, 384) == 48);
    CHECK(ds::dev_moe_grid_groups(192, 384) == 128);
    CHECK(ds::dev_moe_grid_groups(384, 384) == 128);
    CHECK(ds::dev_moe_grid_groups(200, 64) == 64);
}

void test_ref_plan_cases() {
    constexpr int n_exp = 384;
    constexpr int K = 6;
    std::vector<uint64_t> ptab(n_exp, 0ull);
    for (int e = 0; e < n_exp; ++e) ptab[(size_t) e] = 0x100000ull + (uint64_t) e * 4096ull;

    // 1. All-hits with duplicate experts across tokens: descending row-count order (32-bin stable) & ascending entries.
    {
        // Expert 42 appears 4x (first=4), expert 10 appears 3x (first=0), expert 7 appears 3x (first=5),
        // expert 5 appears 2x (first=1), and experts 383/0/200/99 appear 1x (first=2,3,12,14).
        // Put the heavy expert (42, 4x) late in the array to verify it jumps to group 0 ahead of earlier experts.
        const int32_t ids[16] = {10, 5, 383, 0, 42, 7, 5, 42, 10, 7, 42, 10, 200, 42, 99, 7};
        ds::DevMoeRefPlan p;
        ds::dev_moe_build_ref_plan(ids, 16, K, ptab.data(), n_exp, p);
        CHECK(p.n_hits == 16);
        CHECK(p.n_misses == 0);
        CHECK(p.n_dropped == 0);
        CHECK(p.n_groups == 8);
        CHECK(p.max_group_rows == 4);   // expert 42 appears 4x at indices 4, 7, 10, 13
        // Group 0: expert 42 (count 4)
        CHECK(p.grp_ptr[0] == ptab[42]);
        CHECK(p.grp_start[0] == 0 && p.grp_start[1] == 4);
        CHECK(p.ent_dst[0] == 4 && p.ent_dst[1] == 7 && p.ent_dst[2] == 10 && p.ent_dst[3] == 13);
        // Group 1 & 2: count 3 -> expert 10 (first=0) before expert 7 (first=5)
        CHECK(p.grp_ptr[1] == ptab[10]);
        CHECK(p.grp_start[1] == 4 && p.grp_start[2] == 7);
        CHECK(p.ent_dst[4] == 0 && p.ent_dst[5] == 8 && p.ent_dst[6] == 11);
        CHECK(p.ent_tok[4] == 0 && p.ent_tok[5] == 1 && p.ent_tok[6] == 1);
        CHECK(p.grp_ptr[2] == ptab[7]);
        CHECK(p.grp_start[2] == 7 && p.grp_start[3] == 10);
        CHECK(p.ent_dst[7] == 5 && p.ent_dst[8] == 9 && p.ent_dst[9] == 15);
        // Group 3: count 2 -> expert 5
        CHECK(p.grp_ptr[3] == ptab[5]);
        CHECK(p.grp_start[3] == 10 && p.grp_start[4] == 12);
        CHECK(p.ent_dst[10] == 1 && p.ent_dst[11] == 6);
        // Groups 4..7: count 1 in stable first-occurrence order (383, 0, 200, 99)
        CHECK(p.grp_ptr[4] == ptab[383]);
        CHECK(p.grp_ptr[5] == ptab[0]);
        CHECK(p.grp_ptr[6] == ptab[200]);
        CHECK(p.grp_ptr[7] == ptab[99]);
        CHECK(p.grp_start[p.n_groups] == 16);
    }

    // 2. Partial residency + dropped (-1) + invalid OOB expert id (treated as miss so host reports error).
    {
        std::vector<uint64_t> partial = ptab;
        partial[5] = 0ull;
        partial[100] = 0ull;
        const int32_t ids[12] = {10, 5, -1, 0, 42, 999, 5, 100, 10, -1, 200, -5};
        ds::DevMoeRefPlan p;
        ds::dev_moe_build_ref_plan(ids, 12, K, partial.data(), n_exp, p);
        CHECK(p.n_dropped == 2);
        CHECK(p.n_misses == 5);   // 5 (x2), 100 (x1), 999 (OOB), -5 (invalid < -1)
        CHECK(p.n_hits == 5);     // 10 (x2), 0, 42, 200
        CHECK(p.n_groups == 4);
        CHECK(p.grp_start[p.n_groups] == 5);
        CHECK(p.grp_ptr[0] == partial[10]);
        CHECK(p.ent_dst[0] == 0 && p.ent_dst[1] == 8);
    }

    // 3. All misses -> n_groups == 0, n_hits == 0, grp_start[0] == 0.
    {
        std::vector<uint64_t> empty(n_exp, 0ull);
        const int32_t ids[6] = {1, 2, 3, 4, 5, 6};
        ds::DevMoeRefPlan p;
        ds::dev_moe_build_ref_plan(ids, 6, K, empty.data(), n_exp, p);
        CHECK(p.n_groups == 0);
        CHECK(p.n_hits == 0);
        CHECK(p.n_misses == 6);
        CHECK(p.n_dropped == 0);
        CHECK(p.grp_start[0] == 0);
    }

    // 4. All dropped (-1) -> n_misses == 0, n_hits == 0, n_dropped == 6.
    {
        const int32_t ids[6] = {-1, -1, -1, -1, -1, -1};
        ds::DevMoeRefPlan p;
        ds::dev_moe_build_ref_plan(ids, 6, K, ptab.data(), n_exp, p);
        CHECK(p.n_groups == 0);
        CHECK(p.n_hits == 0);
        CHECK(p.n_misses == 0);
        CHECK(p.n_dropped == 6);
        CHECK(p.grp_start[0] == 0);
    }

    // 4b. Bin-0 saturation (cnt >= 32) stability + multi-chunk warp-0 sort (n_groups > 32).
    {
        std::vector<int32_t> ids;
        // First insert 40 unique single-occurrence experts (indices 0..39 -> experts 100..139).
        for (int i = 0; i < 40; ++i) ids.push_back(100 + i);
        // Then two heavy experts in bin 0: expert 50 (35x, first=40) before expert 60 (40x, first=75).
        // Both saturate bin 0 (`cnt >= 32`), so first-occurrence order places 50 at group 0 and 60 at group 1,
        // ahead of a 12x expert 70 at group 2 and all 40 single-occurrence experts in groups 3..42.
        for (int i = 0; i < 35; ++i) ids.push_back(50);
        for (int i = 0; i < 40; ++i) ids.push_back(60);
        for (int i = 0; i < 12; ++i) ids.push_back(70);
        ds::DevMoeRefPlan p;
        ds::dev_moe_build_ref_plan(ids.data(), (int) ids.size(), K, ptab.data(), n_exp, p);
        CHECK(p.n_groups == 43);
        CHECK(p.max_group_rows == 40);
        CHECK(p.grp_ptr[0] == ptab[50] && p.grp_start[0] == 0 && p.grp_start[1] == 35);
        CHECK(p.grp_ptr[1] == ptab[60] && p.grp_start[1] == 35 && p.grp_start[2] == 75);
        CHECK(p.grp_ptr[2] == ptab[70] && p.grp_start[2] == 75 && p.grp_start[3] == 87);
        for (int i = 0; i < 40; ++i) {
            CHECK(p.grp_ptr[3 + i] == ptab[100 + i]);
            CHECK(p.grp_start[3 + i] == 87 + i && p.grp_start[4 + i] == 88 + i);
        }
    }

    // 5. Randomized stress across R = 1, 4, 8, 32, 64 at K = 6, n_expert = 384 (including wide groups > 8 entries).
    std::mt19937 rng(0xD541u);
    for (int R : {1, 4, 8, 32, 64}) {
        const int n_entries = R * K;
        std::vector<uint64_t> mix(n_exp, 0ull);
        for (int e = 0; e < n_exp; ++e)
            if ((rng() & 3u) != 0u) mix[(size_t) e] = 0x200000ull + (uint64_t) e * 1024ull;   // 75% resident
        std::vector<int32_t> ids((size_t) n_entries);
        for (int t = 0; t < R; ++t) {
            // Mix hot experts (0..15 -> forces wide groups > 8 at R=64) and uniform experts.
            for (int k = 0; k < K; ++k) {
                if (k == K - 1 && (rng() % 11u) == 0u) ids[(size_t) (t * K + k)] = -1;
                else if (k < 2) ids[(size_t) (t * K + k)] = (int32_t) (rng() % 16u);
                else ids[(size_t) (t * K + k)] = (int32_t) (rng() % (unsigned) n_exp);
            }
        }
        ds::DevMoeRefPlan p;
        ds::dev_moe_build_ref_plan(ids.data(), n_entries, K, mix.data(), n_exp, p);
        CHECK(p.n_hits + p.n_misses + p.n_dropped == n_entries);
        CHECK(p.grp_start[0] == 0);
        CHECK(p.grp_start[p.n_groups] == p.n_hits);
        std::vector<int> seen((size_t) n_entries, 0);
        for (int g = 0; g < p.n_groups; ++g) {
            CHECK(p.grp_start[g] < p.grp_start[g + 1]);
            const int cnt = p.grp_start[g + 1] - p.grp_start[g];
            if (g > 0) {
                const int prev_cnt = p.grp_start[g] - p.grp_start[g - 1];
                CHECK(ds::dev_moe_count_sort_bin(prev_cnt) <= ds::dev_moe_count_sort_bin(cnt));
                if (ds::dev_moe_count_sort_bin(prev_cnt) == ds::dev_moe_count_sort_bin(cnt)) {
                    CHECK(p.ent_dst[p.grp_start[g - 1]] < p.ent_dst[p.grp_start[g]]);
                }
            }
            const int exp0 = ids[(size_t) p.ent_dst[p.grp_start[g]]];
            CHECK(exp0 >= 0 && exp0 < n_exp && mix[(size_t) exp0] == p.grp_ptr[g]);
            for (int e = p.grp_start[g]; e < p.grp_start[g + 1]; ++e) {
                const int d = p.ent_dst[e];
                CHECK(d >= 0 && d < n_entries);
                CHECK(ids[(size_t) d] == exp0);
                CHECK(p.ent_tok[e] == d / K);
                if (e > p.grp_start[g]) CHECK(p.ent_dst[e - 1] < d);
                ++seen[(size_t) d];
            }
        }
        for (int j = 0; j < n_entries; ++j) {
            const int32_t eid = ids[(size_t) j];
            const bool expect_hit = eid >= 0 && eid < n_exp && mix[(size_t) eid] != 0ull;
            CHECK(seen[(size_t) j] == (expect_hit ? 1 : 0));
        }
    }
}

void test_pred_prefetch_policy_and_filter() {
    // 1. Eligibility guards: zero-overhead bypass when VRAM holds all experts (has_ram_experts=false),
    //    peer mode (has_peers=true), frozen tier, missing ptab/pred scratch, or invalid geometry.
    CHECK(ds::dev_moe_pred_eligible(5120, 384, 8, 1, 64, true, true, true, false, false));
    CHECK(ds::dev_moe_pred_eligible(5120, 384, 8, 64, 64, true, true, true, false, false));
    CHECK(!ds::dev_moe_pred_eligible(5120, 384, 8, 24, 64, true, true, false, false, false));   // off_card_share == 0
    CHECK(!ds::dev_moe_pred_eligible(5120, 384, 8, 24, 64, true, true, true, true, false));     // peer mode
    CHECK(!ds::dev_moe_pred_eligible(5120, 384, 8, 24, 64, true, true, true, false, true));     // frozen
    CHECK(!ds::dev_moe_pred_eligible(5120, 384, 8, 24, 64, false, true, true, false, false));   // !pred_ready
    CHECK(!ds::dev_moe_pred_eligible(5120, 384, 8, 24, 64, true, false, true, false, false));   // !ptab_ready
    CHECK(!ds::dev_moe_pred_eligible(5120, 384, 8, 0, 64, true, true, true, false, false));
    CHECK(!ds::dev_moe_pred_eligible(5120, 384, 8, 65, 64, true, true, true, false, false));

    // 2. All-hit layer -> zero predicted off-card misses.
    constexpr int n_exp = 384;
    std::vector<uint64_t> all_res(n_exp, 0x10000ull);
    {
        const int32_t ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t out[ds::kDevPredMaxMisses] = {};
        int written = -1, total = -1;
        ds::dev_moe_filter_pred_misses(ids, 8, all_res.data(), n_exp, out, ds::kDevPredMaxMisses, written, total);
        CHECK(written == 0 && total == 0);
    }

    // 3. Partial residency + duplicates + dropped (-1) + OOB: ranked by descending frequency, tie-broken by first index.
    {
        std::vector<uint64_t> partial = all_res;
        partial[10] = 0ull;   // freq 2, first=1
        partial[25] = 0ull;   // freq 3, first=2
        partial[7] = 0ull;    // freq 2, first=0 (beats 10 on tie)
        partial[300] = 0ull;  // freq 1, first=6
        const int32_t ids[12] = {7, 10, 25, 99, -1, 25, 300, 10, 7, 25, 500, -3};
        int32_t out[ds::kDevPredMaxMisses] = {};
        int written = 0, total = 0;
        ds::dev_moe_filter_pred_misses(ids, 12, partial.data(), n_exp, out, ds::kDevPredMaxMisses, written, total);
        CHECK(written == 4 && total == 4);
        CHECK(out[0] == 25 && out[1] == 7 && out[2] == 10 && out[3] == 300);

        // Truncation at max_out = 2 keeps top-2 most-shared off-card misses while reporting exact total.
        int32_t top2[2] = {};
        ds::dev_moe_filter_pred_misses(ids, 12, partial.data(), n_exp, top2, 2, written, total);
        CHECK(written == 2 && total == 4 && top2[0] == 25 && top2[1] == 7);

        // Score-aware ranking (`pred_rw`): equal multiplicity breaks by descending router-weight sum before first index.
        // Here expert 10 has freq 2 and sum 1.20 > expert 7 (freq 2, sum 0.40), so 10 beats 7 despite appearing later.
        const float rw[12] = {0.20f, 0.60f, 0.10f, 0.50f, 0.0f, 0.10f, 0.90f, 0.60f, 0.20f, 0.10f, 0.50f, 0.0f};
        ds::dev_moe_filter_pred_misses(ids, 12, partial.data(), n_exp, out, ds::kDevPredMaxMisses, written, total, rw);
        CHECK(written == 4 && total == 4);
        CHECK(out[0] == 25 && out[1] == 10 && out[2] == 7 && out[3] == 300);

        // Single-occurrence misses: higher-score later-token expert (300, w=0.80) beats weaker earlier-token expert (7, w=0.05).
        const int32_t single_ids[4] = {7, 10, 300, 25};
        const float single_rw[4] = {0.05f, 0.40f, 0.80f, 0.40f};
        ds::dev_moe_filter_pred_misses(single_ids, 4, partial.data(), n_exp, out, 4, written, total, single_rw);
        CHECK(written == 4 && out[0] == 300 && out[1] == 10 && out[2] == 25 && out[3] == 7);

        // Weight quantization handles NaN, Inf, negative, and clamped values deterministically.
        CHECK(ds::dev_moe_pred_weight_q(0.0f) == 0u);
        CHECK(ds::dev_moe_pred_weight_q(-1.0f) == 0u);
        CHECK(ds::dev_moe_pred_weight_q(std::numeric_limits<float>::quiet_NaN()) == 0u);
        CHECK(ds::dev_moe_pred_weight_q(std::numeric_limits<float>::infinity()) == 0u);
        CHECK(ds::dev_moe_pred_weight_q(1.0f) == 65536u);
        CHECK(ds::dev_moe_pred_weight_q(32.0f) == (16u << 16));
    }

    // 4. Randomized stress against brute-force reference + lossless hit/miss bookkeeping check.
    std::mt19937 rng(0xB412u);
    for (int R : {1, 4, 16, 32, 64}) {
        const int n_entries = R * 8;
        std::vector<uint64_t> ptab(n_exp, 0ull);
        for (int e = 0; e < n_exp; ++e)
            if ((rng() % 100u) < 45u) ptab[(size_t) e] = 0x300000ull + (uint64_t) e * 4096ull;   // 45% VRAM tier
        std::vector<int32_t> pred_ids((size_t) n_entries);
        for (int j = 0; j < n_entries; ++j) pred_ids[(size_t) j] = (int32_t) (rng() % (unsigned) n_exp);
        int32_t out[ds::kDevPredMaxMisses] = {};
        int written = 0, total = 0;
        ds::dev_moe_filter_pred_misses(pred_ids.data(), n_entries, ptab.data(), n_exp, out, ds::kDevPredMaxMisses,
                                       written, total);
        CHECK(written == std::min(total, ds::kDevPredMaxMisses));
        std::vector<int> freq(n_exp, 0), first(n_exp, n_entries + 1);
        for (int j = 0; j < n_entries; ++j) {
            const int e = pred_ids[(size_t) j];
            if (ptab[(size_t) e] == 0ull) {
                ++freq[(size_t) e];
                if (j < first[(size_t) e]) first[(size_t) e] = j;
            }
        }
        int expected_total = 0;
        for (int e = 0; e < n_exp; ++e) expected_total += freq[(size_t) e] > 0;
        CHECK(total == expected_total);
        for (int o = 0; o < written; ++o) {
            CHECK(out[o] >= 0 && out[o] < n_exp && ptab[(size_t) out[o]] == 0ull && freq[(size_t) out[o]] > 0);
            if (o > 0) {
                const int a = out[o - 1], b = out[o];
                CHECK(freq[(size_t) a] > freq[(size_t) b] ||
                      (freq[(size_t) a] == freq[(size_t) b] && first[(size_t) a] < first[(size_t) b]));
            }
        }
        // Pack status word round-trip for mapped-host publication.
        const uint32_t gen = ds::dev_moe_next_gen((uint32_t) R);
        const uint64_t status = ds::dev_moe_pack_status(gen, (uint32_t) written, (uint32_t) total);
        CHECK(ds::dev_moe_status_gen(status) == gen);
        CHECK(ds::dev_moe_status_misses(status) == (uint32_t) written);
        CHECK(ds::dev_moe_status_groups(status) == (uint32_t) total);
    }
}

void test_stage_span_planner() {
    ds::DevMoeStageSpan spans[ds::kDevStageMaxSpans]{};
    const auto all_true = [](int) { return true; };
    const auto no_eng = [](int) { return false; };

    // 1. Not ready or empty range -> 0 spans.
    CHECK(ds::plan_dev_moe_stage_spans(0, 40, false, all_true, all_true, no_eng, spans, ds::kDevStageMaxSpans) == 0);
    CHECK(ds::plan_dev_moe_stage_spans(10, 10, true, all_true, all_true, no_eng, spans, ds::kDevStageMaxSpans) == 0);
    CHECK(ds::plan_dev_moe_stage_spans(0, 40, true, all_true, all_true, no_eng, nullptr, ds::kDevStageMaxSpans) == 0);

    // 2. Single-GPU 40 layers, no Engram -> 1 whole-stage span [0, 40).
    {
        const int n = ds::plan_dev_moe_stage_spans(0, 40, true, all_true, all_true, no_eng, spans, ds::kDevStageMaxSpans);
        CHECK(n == 1 && spans[0].lo == 0 && spans[0].hi == 40);
    }

    // 3. Single-GPU 40 layers, Engram at {1, 15} -> 3 spans [0, 1), [1, 15), [15, 40).
    {
        const auto eng_1_15 = [](int il) { return il == 1 || il == 15; };
        const int n = ds::plan_dev_moe_stage_spans(0, 40, true, all_true, all_true, eng_1_15, spans, ds::kDevStageMaxSpans);
        CHECK(n == 3);
        CHECK(spans[0].lo == 0 && spans[0].hi == 1);
        CHECK(spans[1].lo == 1 && spans[1].hi == 15);
        CHECK(spans[2].lo == 15 && spans[2].hi == 40);
    }

    // 4. Engram at layer 0 (start of span) does NOT force an empty prefix span -> [0, 15), [15, 40).
    {
        const auto eng_0_15 = [](int il) { return il == 0 || il == 15; };
        const int n = ds::plan_dev_moe_stage_spans(0, 40, true, all_true, all_true, eng_0_15, spans, ds::kDevStageMaxSpans);
        CHECK(n == 2);
        CHECK(spans[0].lo == 0 && spans[0].hi == 15);
        CHECK(spans[1].lo == 15 && spans[1].hi == 40);
    }

    // 5. 3-stage split (0..14, 14..27, 27..40) with Engram at {1, 15}.
    {
        const auto eng_1_15 = [](int il) { return il == 1 || il == 15; };
        const int n0 = ds::plan_dev_moe_stage_spans(0, 14, true, all_true, all_true, eng_1_15, spans, ds::kDevStageMaxSpans);
        CHECK(n0 == 2 && spans[0].lo == 0 && spans[0].hi == 1 && spans[1].lo == 1 && spans[1].hi == 14);
        const int n1 = ds::plan_dev_moe_stage_spans(14, 27, true, all_true, all_true, eng_1_15, spans, ds::kDevStageMaxSpans);
        CHECK(n1 == 2 && spans[0].lo == 14 && spans[0].hi == 15 && spans[1].lo == 15 && spans[1].hi == 27);
        const int n2 = ds::plan_dev_moe_stage_spans(27, 40, true, all_true, all_true, eng_1_15, spans, ds::kDevStageMaxSpans);
        CHECK(n2 == 1 && spans[0].lo == 27 && spans[0].hi == 40);
    }

    // 6. Mixed eligibility: non-capturable layer 12, non-dev_moe layer 25 -> cleanly skipped, neighbors stay merged.
    {
        const auto cap = [](int il) { return il != 12; };
        const auto dm = [](int il) { return il != 25; };
        const int n = ds::plan_dev_moe_stage_spans(0, 40, true, cap, dm, no_eng, spans, ds::kDevStageMaxSpans);
        CHECK(n == 3);
        CHECK(spans[0].lo == 0 && spans[0].hi == 12);
        CHECK(spans[1].lo == 13 && spans[1].hi == 25);
        CHECK(spans[2].lo == 26 && spans[2].hi == 40);
    }

    // 7. Bounded max_spans truncation.
    {
        const auto eng_even = [](int il) { return (il & 1) == 0; };
        const int n = ds::plan_dev_moe_stage_spans(0, 20, true, all_true, all_true, eng_even, spans, 2);
        CHECK(n == 2 && spans[0].lo == 0 && spans[0].hi == 2 && spans[1].lo == 2 && spans[1].hi == 4);
    }

    // 8. Stage-end background promotion piece budget cap (`dev_moe_stage_pump_pieces`).
    {
        CHECK(ds::dev_moe_stage_pump_pieces(0, 8) == 0);
        CHECK(ds::dev_moe_stage_pump_pieces(14, 0) == 0);
        CHECK(ds::dev_moe_stage_pump_pieces(1, 4) == 6);
        CHECK(ds::dev_moe_stage_pump_pieces(4, 6) == 32);
        CHECK(ds::dev_moe_stage_pump_pieces(14, 24) == ds::kDevMoeStagePumpMaxPieces);
        CHECK(ds::dev_moe_stage_pump_pieces(25, 24) == ds::kDevMoeStagePumpMaxPieces);
        CHECK(ds::dev_moe_stage_pump_pieces(40, 24) == ds::kDevMoeStagePumpMaxPieces);
    }

    // 9. Router-picked paced L2 bulk prefetch prefix byte sizing (`dev_moe_l2_prefetch_bytes`).
    {
        CHECK(ds::dev_moe_l2_prefetch_bytes(0u, ds::kDevMoeL2PrefetchMaxBytesPerExpert) == 0u);
        CHECK(ds::dev_moe_l2_prefetch_bytes(15u, ds::kDevMoeL2PrefetchMaxBytesPerExpert) == 0u);
        CHECK(ds::dev_moe_l2_prefetch_bytes(16u, ds::kDevMoeL2PrefetchMaxBytesPerExpert) == 16u);
        CHECK(ds::dev_moe_l2_prefetch_bytes(65539u, ds::kDevMoeL2PrefetchMaxBytesPerExpert) == 65536u);
        CHECK(ds::dev_moe_l2_prefetch_bytes(8u << 20, ds::kDevMoeL2PrefetchMaxBytesPerExpert) ==
              ds::kDevMoeL2PrefetchMaxBytesPerExpert);
        CHECK((ds::dev_moe_l2_prefetch_bytes(1234567u, 999999u) & 15u) == 0u);
    }
}

void test_lookahead2_and_progressive_policy() {
    // 1. 2-layer folded lookahead eligibility (`il -> il + 2`).
    CHECK(ds::dev_moe_lookahead2_eligible(0, 0, 40, 5120, 384, 6, 8, 64, true, true, true, false, false, false));
    CHECK(ds::dev_moe_lookahead2_eligible(37, 0, 40, 5120, 384, 6, 8, 64, true, true, true, false, false, false));
    CHECK(!ds::dev_moe_lookahead2_eligible(38, 0, 40, 5120, 384, 6, 8, 64, true, true, true, false, false, false));  // il+2 OOB
    CHECK(!ds::dev_moe_lookahead2_eligible(10, 0, 40, 5120, 384, 6, 8, 64, true, true, true, false, false, true));   // target all on main
    CHECK(!ds::dev_moe_lookahead2_eligible(10, 0, 40, 5120, 384, 6, 8, 64, false, true, true, false, false, false)); // !la2_ready
    CHECK(!ds::dev_moe_lookahead2_eligible(10, 0, 40, 5120, 384, 6, 8, 64, true, true, false, false, false, false)); // no RAM experts
    CHECK(!ds::dev_moe_lookahead2_eligible(10, 0, 40, 5120, 384, 6, 8, 64, true, true, true, true, false, false));   // peer mode
    CHECK(!ds::dev_moe_lookahead2_eligible(10, 0, 40, 5120, 384, 6, 8, 64, true, true, true, false, true, false));   // frozen
    // Split card range [14, 27): il=24 -> target 26 ok, il=25 -> target 27 OOB.
    CHECK(ds::dev_moe_lookahead2_eligible(24, 14, 13, 5120, 384, 6, 4, 64, true, true, true, false, false, false));
    CHECK(!ds::dev_moe_lookahead2_eligible(25, 14, 13, 5120, 384, 6, 4, 64, true, true, true, false, false, false));

    // 2. Dynamic overlap-window trigger (`dev_moe_use_lookahead2`).
    constexpr uint64_t kBlob6MiB = 6ull * 1024ull * 1024ull;
    CHECK(!ds::dev_moe_use_lookahead2(0.025, 0ull, 0.10));          // zero blob bytes
    CHECK(!ds::dev_moe_use_lookahead2(0.025, kBlob6MiB, 0.10, 0));  // zero expected misses
    CHECK(ds::dev_moe_use_lookahead2(0.0, kBlob6MiB, 0.0));         // warmup: overlap unknown -> allow
    // 6 MiB @ 0.025 ms/MiB = 0.15 ms > 0.75 * 0.15 ms -> trigger 2-layer lookahead.
    CHECK(ds::dev_moe_use_lookahead2(0.025, kBlob6MiB, 0.15));
    // 6 MiB @ 0.025 ms/MiB = 0.15 ms <= 0.75 * 0.50 ms (0.375 ms) -> 1-layer window hides miss, skip depth-2.
    CHECK(!ds::dev_moe_use_lookahead2(0.025, kBlob6MiB, 0.50));
    // Multiple misses (3 x 0.15 ms = 0.45 ms > 0.375 ms) -> trigger depth-2.
    CHECK(ds::dev_moe_use_lookahead2(0.025, kBlob6MiB, 0.50, 3));

    // 3. Folded residual + RMSNorm equivalence: dot(W[e], prep(x, sh, norm_w)) == dot(W[e] * norm_w, prep(x, sh, 1)).
    {
        constexpr int T = 3, D = 128, E = 8;
        std::mt19937 rng(0x11A2u);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(T * D), sh(T * D), nw(D), w(E * D);
        for (float& v : x) v = nd(rng);
        for (float& v : sh) v = nd(rng) * 0.3f;
        for (float& v : nw) v = 0.5f + std::abs(nd(rng));
        for (float& v : w) v = nd(rng) * 0.1f;
        std::vector<float> out_gained(T * D), out_unit(T * D);
        ds::dev_moe_folded_lookahead_prep_ref(x.data(), sh.data(), nw.data(), T, D, 1e-6f, 1.0f, out_gained.data());
        ds::dev_moe_folded_lookahead_prep_ref(x.data(), sh.data(), nullptr, T, D, 1e-6f, 1.0f, out_unit.data());
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < E; ++e) {
                double d1 = 0.0, d2 = 0.0;
                for (int i = 0; i < D; ++i) {
                    d1 += (double) w[(size_t) e * D + i] * (double) out_gained[(size_t) t * D + i];
                    d2 += (double) (w[(size_t) e * D + i] * nw[(size_t) i]) * (double) out_unit[(size_t) t * D + i];
                }
                CHECK(std::abs(d1 - d2) < 1e-5);
            }
        }
    }

    // 4. Progressive `[gate+up+tail]` / `[down]` split descriptor (`dev_moe_plan_progressive_split`).
    {
        // EXL3 / STQ-PAIR1: [gate+up | down | vec(44544 B)]
        const uint64_t vec_b = 6ull * (5120ull + 2304ull);
        const uint64_t gu_b = 4ull * 1024ull * 1024ull;
        const uint64_t dn_b = 2ull * 1024ull * 1024ull;
        const auto s = ds::dev_moe_plan_progressive_split(gu_b + dn_b + vec_b, gu_b, vec_b);
        CHECK(s.valid && s.gu_bytes == gu_b && s.down_off == gu_b && s.down_bytes == dn_b &&
              s.tail_off == gu_b + dn_b && s.tail_bytes == vec_b);
        CHECK(s.gu_bytes + s.down_bytes + s.tail_bytes == gu_b + dn_b + vec_b);

        // NVFP4: 16-byte global scale tail.
        const auto nv = ds::dev_moe_plan_progressive_split(3000016ull, 2000000ull, 16ull);
        CHECK(nv.valid && nv.gu_bytes == 2000000ull && nv.down_bytes == 1000000ull && nv.tail_off == 3000000ull &&
              nv.tail_bytes == 16ull);

        // Plain GGUF: 0-byte tail.
        const auto gg = ds::dev_moe_plan_progressive_split(3000000ull, 2000000ull, 0ull);
        CHECK(gg.valid && gg.gu_bytes == 2000000ull && gg.down_bytes == 1000000ull && gg.tail_bytes == 0ull);

        // Invalid/degenerate blobs rejected cleanly.
        CHECK(!ds::dev_moe_plan_progressive_split(0ull, 0ull, 0ull).valid);
        CHECK(!ds::dev_moe_plan_progressive_split(1024ull, 0ull, 0ull).valid);
        CHECK(!ds::dev_moe_plan_progressive_split(1024ull, 1024ull, 0ull).valid);
        CHECK(!ds::dev_moe_plan_progressive_split(1024ull, 1000ull, 64ull).valid);   // down_off >= tail_off
        CHECK(!ds::dev_moe_plan_progressive_split(1024ull, 512ull, 2048ull).valid);  // tail > total
    }
}

}  // namespace

int main() {
    test_status_encoding_and_gen();
    test_eligibility_and_grid();
    test_ref_plan_cases();
    test_pred_prefetch_policy_and_filter();
    test_stage_span_planner();
    test_lookahead2_and_progressive_policy();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds41_dev_moe_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_dev_moe_policy_test: ok\n");
    return 0;
}
