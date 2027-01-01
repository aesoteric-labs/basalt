// src/models/deepseek41/prefill_joined_plan_test.cpp - CPU unit tests for mmq_resident_sort,
// pe128 exponential prompt-end recency warm (single & multi-segment), and joined-chunk MoE prefill planning.
#include "basalt/core/prefill_recency.hpp"
#include "basalt/core/tier_policy.hpp"
#include "models/deepseek41/prefill_joined_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::models::deepseek41::prefillp;
namespace rec = basalt::core::policy;

namespace {

int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL prefill_joined_plan_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

Dims make_ds41_stq_dims() {
    Dims d;
    d.n_embd = 5120;
    d.n_used = 8;
    d.n_expert = 256;
    d.n_ff_exp = 2048;
    d.n_shared = 1;
    d.engram_cols = 4096;
    d.engram_row_bytes = 2048;
    d.expert_blob_bytes = 15ull << 20;
    d.attn_fixed_bytes = 524ull << 20;
    d.attn_token_bytes = 10268;
    d.stq_dq_bytes = 133ull << 20;
    d.all_stq = true;
    return d;
}

Dims make_ds41_mmq_dims() {
    Dims d = make_ds41_stq_dims();
    d.stq_dq_bytes = 0;
    d.all_stq = false;
    return d;
}

int64_t mmq_padded_row_work(const std::vector<int>& order, const std::vector<int64_t>& rows, int group_cap,
                            int64_t max_group_rows) {
    int64_t work = 0;
    for (size_t i = 0; i < order.size();) {
        int nb = 0;
        int64_t sum = 0, mx = 0;
        while (i + (size_t) nb < order.size() && nb < group_cap) {
            const int64_t c = rows[(size_t) order[i + (size_t) nb]];
            if (nb > 0 && sum + c > max_group_rows) break;
            sum += c;
            mx = std::max(mx, c);
            ++nb;
        }
        work += (int64_t) nb * mx;
        i += (size_t) nb;
    }
    return work;
}

void test_mmq_resident_sort() {
    // 1. Readiness tier priority: VRAM (0) -> pinned RAM (1) -> peer (2) -> file (3), ascending row count, then ID.
    CHECK(expert_readiness_tier(true, false, false) == ExpertReadinessTier::Vram);
    CHECK(expert_readiness_tier(true, true, true) == ExpertReadinessTier::Vram);
    CHECK(expert_readiness_tier(false, true, false) == ExpertReadinessTier::PinnedRam);
    CHECK(expert_readiness_tier(false, false, true) == ExpertReadinessTier::Peer);
    CHECK(expert_readiness_tier(false, false, false) == ExpertReadinessTier::File);

    std::vector<int> used = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<ExpertReadinessTier> tiers = {
        ExpertReadinessTier::File,       // 0: file, 5 rows
        ExpertReadinessTier::PinnedRam,  // 1: ram, 100 rows
        ExpertReadinessTier::Vram,       // 2: vram, 40 rows
        ExpertReadinessTier::Vram,       // 3: vram, 10 rows
        ExpertReadinessTier::PinnedRam,  // 4: ram, 10 rows
        ExpertReadinessTier::Vram,       // 5: vram, 10 rows (tie with 3 -> 3 before 5)
        ExpertReadinessTier::File,       // 6: file, 2 rows
        ExpertReadinessTier::PinnedRam,  // 7: ram, 50 rows
        ExpertReadinessTier::Peer,       // 8: peer, 20 rows (ahead of file even with more rows)
    };
    std::vector<int64_t> rows = {5, 100, 40, 10, 10, 10, 2, 50, 20};

    sort_prefill_experts_by_readiness(
        used,
        [&](int e) { return tiers[(size_t) e]; },
        [&](int e) { return rows[(size_t) e]; });

    const std::vector<int> expect = {3, 5, 2, 4, 7, 1, 8, 6, 0};
    CHECK(used == expect);

    // 2. Ascending row-count grouping strictly reduces MMQ max_rows padding on skewed expert loads (256 experts).
    constexpr int NE = 256;
    std::vector<int> raw_order(NE), sorted_order(NE);
    std::vector<int64_t> skewed_rows(NE);
    for (int e = 0; e < NE; ++e) {
        raw_order[(size_t) e] = e;
        sorted_order[(size_t) e] = e;
        skewed_rows[(size_t) e] = (e % 16 == 0) ? 200 : (2 + (e % 5));
    }
    sort_prefill_experts_by_readiness(
        sorted_order,
        [](int) { return ExpertReadinessTier::PinnedRam; },
        [&](int e) { return skewed_rows[(size_t) e]; });
    const int64_t raw_work = mmq_padded_row_work(raw_order, skewed_rows, kStageExperts, kStageRows);
    const int64_t sorted_work = mmq_padded_row_work(sorted_order, skewed_rows, kStageExperts, kStageRows);
    CHECK(sorted_work * 2 < raw_work);

    // 3. Empty and single-element lists are handled cleanly.
    std::vector<int> empty_used;
    sort_prefill_experts_by_readiness(
        empty_used, [](int) { return ExpertReadinessTier::Vram; }, [](int) { return int64_t{1}; });
    CHECK(empty_used.empty());
}

void test_pe128_recency_weights_and_ranking() {
    // 1. Exact exponential half-life checks.
    CHECK(std::fabs(rec::prefill_recency_weight(0) - 1.0f) < 1e-6f);
    CHECK(std::fabs(rec::prefill_recency_weight(128) - 0.5f) < 1e-6f);
    CHECK(std::fabs(rec::prefill_recency_weight(256) - 0.25f) < 1e-6f);
    CHECK(std::fabs(rec::prefill_recency_weight(512) - 0.0625f) < 1e-6f);
    CHECK(rec::prefill_recency_weight(rec::kPrefillRecencyHorizon) == 0.0f);
    CHECK(rec::prefill_recency_weight(15000) == 0.0f);

    // 2. End-of-prompt expert beats an expert used heavily 15,000 tokens earlier (whereas flat histogram picks the old one).
    constexpr int T = 16000;
    constexpr int K = 8;
    constexpr int NE = 16;
    std::vector<std::vector<int32_t>> by(NE);
    for (int t = 0; t < 500; ++t) by[1].push_back(t * K);
    for (int t = 14500; t < 14600; ++t) by[2].push_back(t * K);
    for (int t = T - 4; t < T; ++t) by[3].push_back(t * K);

    CHECK(by[1].size() > by[2].size() && by[2].size() > by[3].size());

    std::vector<float> pe_row(NE, 0.0f);
    rec::accumulate_pe128_hist_row(pe_row.data(), NE, T, K, by);
    CHECK(pe_row[3] > 3.9f && pe_row[3] < 4.0f);
    CHECK(pe_row[2] > 0.01f && pe_row[2] < 0.2f);
    CHECK(pe_row[1] == 0.0f);
    CHECK(pe_row[3] > pe_row[2] && pe_row[2] > pe_row[1]);

    // 3. Integration with plan_prefill_warm_swaps: pe128 promotes end-of-prompt expert 3 into the lone VRAM slot.
    std::vector<uint8_t> eligible(NE, 1);
    eligible[0] = 0;
    std::vector<uint64_t> ebytes(NE, 1024);
    std::vector<uint16_t> looks(NE, 0);
    std::vector<uint64_t> stamp(NE, 1);
    std::vector<rec::PrefillWarmSlot> dyn_slots = {{/*slot=*/0, /*owner=*/0, /*cap=*/1024, /*busy=*/false}};

    const auto swaps_pe = rec::plan_prefill_warm_swaps(false, NE, pe_row.data(), eligible.data(), ebytes.data(),
                                                       looks.data(), stamp.data(), dyn_slots, /*max_swaps=*/1);
    CHECK(swaps_pe.size() == 1);
    if (!swaps_pe.empty()) CHECK(swaps_pe[0].incoming == 3);

    std::vector<float> flat_row(NE, 0.0f);
    for (int e = 0; e < NE; ++e) flat_row[(size_t) e] = (float) by[(size_t) e].size();
    const auto swaps_flat = rec::plan_prefill_warm_swaps(false, NE, flat_row.data(), eligible.data(), ebytes.data(),
                                                         looks.data(), stamp.data(), dyn_slots, /*max_swaps=*/1);
    CHECK(swaps_flat.size() == 1);
    if (!swaps_flat.empty()) CHECK(swaps_flat[0].incoming == 1);
}

void test_pe128_chunk_invariance_and_multi_segment() {
    // 1. Single-prompt multi-chunk invariance.
    constexpr int T = 2048;
    constexpr int K = 4;
    constexpr int NE = 32;
    std::vector<int> token_expert((size_t) T * K);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < K; ++s) token_expert[(size_t) t * K + (size_t) s] = (t * 7 + s * 5 + (t / 97)) % NE;

    auto run_chunks_hist = [&](const std::vector<int>& chunk_lens) {
        std::vector<float> row(NE, 0.0f);
        int pos = 0;
        for (int len : chunk_lens) {
            std::vector<std::vector<int32_t>> by(NE);
            for (int t = 0; t < len; ++t)
                for (int s = 0; s < K; ++s)
                    by[(size_t) token_expert[(size_t) (pos + t) * K + (size_t) s]].push_back(t * K + s);
            rec::accumulate_pe128_hist_row(row.data(), NE, len, K, by);
            pos += len;
        }
        CHECK(pos == T);
        return row;
    };

    const std::vector<float> single = run_chunks_hist({2048});
    const std::vector<float> two_halves = run_chunks_hist({1024, 1024});
    const std::vector<float> uneven = run_chunks_hist({512, 768, 256, 384, 128});

    for (int e = 0; e < NE; ++e) {
        CHECK(std::fabs(single[(size_t) e] - two_halves[(size_t) e]) < 1e-4f);
        CHECK(std::fabs(single[(size_t) e] - uneven[(size_t) e]) < 1e-4f);
    }

    // 2. Coalesced multi-prompt batch: every segment's own end token receives weight 1.0 (not crushed by later segments).
    const int seg_lens[2] = {1024, 1024};
    std::vector<std::vector<int32_t>> seg_by(NE);
    seg_by[4].push_back(1023 * K);  // end of segment 0
    seg_by[5].push_back(2047 * K);  // end of segment 1
    seg_by[6].push_back(0 * K);     // start of segment 0 (dist 1023 -> 2^{-1023/128} ~= 0.0039)
    std::vector<float> seg_row(NE, 0.0f);
    rec::accumulate_pe128_hist_segments(seg_row.data(), NE, 2048, K, seg_by, seg_lens, 2);
    CHECK(std::fabs(seg_row[4] - 1.0f) < 1e-6f);
    CHECK(std::fabs(seg_row[5] - 1.0f) < 1e-6f);
    CHECK(seg_row[6] > 0.003f && seg_row[6] < 0.005f);
}

void test_joined_moe_chunk_splitting() {
    const auto s1 = plan_joined_moe_chunks(512, 512);
    CHECK(s1.size() == 1 && s1[0].offset == 0 && s1[0].tokens == 512);

    const auto s2 = plan_joined_moe_chunks(1024, 512);
    CHECK(s2.size() == 2);
    if (s2.size() == 2) {
        CHECK(s2[0].offset == 0 && s2[0].tokens == 512);
        CHECK(s2[1].offset == 512 && s2[1].tokens == 512);
    }

    const auto s3 = plan_joined_moe_chunks(724, 512);
    CHECK(s3.size() == 2);
    if (s3.size() == 2) {
        CHECK(s3[0].offset == 0 && s3[0].tokens <= 512 && s3[0].tokens >= 256);
        CHECK(s3[1].offset == s3[0].tokens && s3[1].tokens <= 512 && s3[1].tokens >= 256);
        CHECK(s3[0].tokens + s3[1].tokens == 724);
    }

    const auto s4 = plan_joined_moe_chunks(2048, 512);
    CHECK(s4.size() == 4);
    int cursor = 0;
    for (const JoinedSubChunk& sc : s4) {
        CHECK(sc.offset == cursor);
        CHECK(sc.tokens > 0 && sc.tokens <= 512);
        cursor += sc.tokens;
    }
    CHECK(cursor == 2048);

    CHECK(plan_joined_moe_chunks(0, 512).empty());
    CHECK(plan_joined_moe_chunks(512, 0).empty());
}

void test_joined_moe_workspace_planner() {
    const Dims stq = make_ds41_stq_dims();
    const uint64_t margin = kMargin;

    const uint64_t full_1024 = chunk_bytes(stq, 1024, 1024);
    const uint64_t joined_1024 = joined_chunk_bytes(stq, 1024, 512, 1024);
    CHECK(joined_1024 < full_1024);
    CHECK(full_1024 - joined_1024 > (200ull << 20));

    const uint64_t tight_free = joined_1024 + margin + (32ull << 20);
    CHECK(tight_free < full_1024 + margin);
    const Fit base_fit = plan_chunk(stq, tight_free, margin, 1024, kMaxChunk, kMinChunk);
    CHECK(base_fit.chunk == 512);
    const JoinedWorkspacePlan jp =
        plan_joined_moe_workspace(stq, tight_free, margin, 1024, base_fit.chunk, kMaxChunk, kMinChunk);
    CHECK(jp.joined && jp.moe_cap == 1024 && jp.attn_cap == 512);

    const uint64_t full_4096 = chunk_bytes(stq, 4096, 4096);
    const uint64_t joined_4096 = joined_chunk_bytes(stq, 4096, 512, 4096);
    CHECK(joined_4096 < full_4096);
    const uint64_t tight_4096 = joined_4096 + margin + (16ull << 20);
    CHECK(tight_4096 < full_4096 + margin);
    const Fit base_4096 = plan_chunk(stq, tight_4096, margin, 4096, kMaxChunk, kMinChunk);
    CHECK(base_4096.chunk == 2048);
    const JoinedWorkspacePlan jp4 =
        plan_joined_moe_workspace(stq, tight_4096, margin, 4096, base_4096.chunk, kMaxChunk, kMinChunk);
    CHECK(jp4.joined && jp4.moe_cap == 4096 && jp4.attn_cap == 512);

    // Abundant VRAM: strict no-op.
    const uint64_t plenty = full_4096 + margin + (4ull << 30);
    const Fit plenty_fit = plan_chunk(stq, plenty, margin, 4096, kMaxChunk, kMinChunk);
    CHECK(plenty_fit.chunk == 4096);
    const JoinedWorkspacePlan jp_none =
        plan_joined_moe_workspace(stq, plenty, margin, 4096, plenty_fit.chunk, kMaxChunk, kMinChunk);
    CHECK(!jp_none.joined);

    // Rescue base_chunk == 0 when min_chunk fails full AttnBatch but fits joined.
    const Fit fail_min = plan_chunk(stq, tight_free, margin, 1024, kMaxChunk, 1024);
    CHECK(fail_min.chunk == 0);
    const JoinedWorkspacePlan jp_rescue =
        plan_joined_moe_workspace(stq, tight_free, margin, 1024, fail_min.chunk, kMaxChunk, 1024);
    CHECK(jp_rescue.joined && jp_rescue.moe_cap == 1024 && jp_rescue.attn_cap == 512);

    // MMQ pack also gets fixed AttnBatch savings under tight VRAM.
    const Dims mmq = make_ds41_mmq_dims();
    const uint64_t mmq_full = chunk_bytes(mmq, 2048, 2048);
    const uint64_t mmq_joined = joined_chunk_bytes(mmq, 2048, 512, 2048);
    CHECK(mmq_joined < mmq_full);
    const uint64_t mmq_tight = mmq_joined + margin + (16ull << 20);
    CHECK(mmq_tight < mmq_full + margin);
    const Fit mf = plan_chunk(mmq, mmq_tight, margin, 2048, kMaxChunk, kMinChunk);
    const JoinedWorkspacePlan mjp =
        plan_joined_moe_workspace(mmq, mmq_tight, margin, 2048, mf.chunk, kMaxChunk, kMinChunk);
    CHECK(mjp.joined && mjp.moe_cap == 2048 && mjp.attn_cap == 512);
}

}  // namespace

int main() {
    test_mmq_resident_sort();
    test_pe128_recency_weights_and_ranking();
    test_pe128_chunk_invariance_and_multi_segment();
    test_joined_moe_chunk_splitting();
    test_joined_moe_workspace_planner();
    if (g_fail) {
        std::fprintf(stderr, "prefill_joined_plan_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_joined_plan_test: ok\n");
    return 0;
}
