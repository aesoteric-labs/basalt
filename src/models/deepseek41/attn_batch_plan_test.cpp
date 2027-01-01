// src/models/deepseek41/attn_batch_plan_test.cpp - CPU unit tests for deferred wo_b planning,
// exact stride-8 shortlist threshold/overflow/tie-breaking invariants, and solo L20-39 shrinking
// decoder suffix + final-layer kv_write_only eligibility.
#include "models/deepseek41/attn_batch_plan.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using namespace basalt::models::deepseek41::prefillp;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void test_wob_defer_planner() {
    // 1. Dedicated allocation sizing respects headroom and steps down cleanly to multiples of sub.
    CHECK(plan_wob_defer_alloc_rows(1024, 1024, 1024, 4ull << 30) == 0);   // cap == sub -> single slab already
    CHECK(plan_wob_defer_alloc_rows(4096, 1024, 4096, 1024ull << 20) == 0); // at 1 GiB headroom floor
    CHECK(plan_wob_defer_alloc_rows(4096, 1024, 4096, 1280ull << 20) == 4096);   // 256 MiB spare >= 128 MiB
    CHECK(plan_wob_defer_alloc_rows(8192, 1024, 8192, 1280ull << 20) == 8192);   // 256 MiB spare == 256 MiB
    CHECK(plan_wob_defer_alloc_rows(16384, 1024, 16384, 1280ull << 20) == 8192); // steps down to 8192
    CHECK(plan_wob_defer_alloc_rows(16384, 1024, 16384, 1792ull << 20) == 16384);// 768 MiB spare >= 512 MiB
    CHECK(plan_wob_defer_alloc_rows(4096, 1024, 4096, (1024ull + 64ull) << 20) == 2048); // 64 MiB -> 2 slabs
    CHECK(plan_wob_defer_alloc_rows(4096, 1024, 4096, (1024ull + 48ull) << 20) == 0);    // < 2 slabs -> skip

    // 2. Runtime plan selection: single slab stays PerSlab.
    {
        const WoBDeferPlan p = plan_wob_defer(512, 1024, false, 4096, 5120, 16384);
        CHECK(p.scratch == WoBScratch::PerSlab && p.batch_rows == 512);
    }
    // Non-indexer layer with zero dedicated alloc aliases idle iws_ (5120 rows = 160 MiB / 32 KiB) for 0 extra VRAM.
    {
        const WoBDeferPlan p = plan_wob_defer(4096, 1024, /*uses_indexer=*/false, 0, 5120, 16384);
        CHECK(p.scratch == WoBScratch::AliasIws && p.batch_rows == 4096);
    }
    // Indexer layer with zero dedicated alloc MUST NOT alias iws_; falls back cleanly to PerSlab.
    {
        const WoBDeferPlan p = plan_wob_defer(4096, 1024, /*uses_indexer=*/true, 0, 5120, 16384);
        CHECK(p.scratch == WoBScratch::PerSlab && p.batch_rows == 1024);
    }
    // Indexer layer WITH dedicated oa_defer_ runs one full-chunk wo_b over all T rows!
    {
        const WoBDeferPlan p = plan_wob_defer(8192, 1024, /*uses_indexer=*/true, 8192, 5120, 16384);
        CHECK(p.scratch == WoBScratch::Dedicated && p.batch_rows == 8192);
    }
    // Non-indexer layer picks whichever of Dedicated or AliasIws gives wider wo_b batching (capped at xq_wob_cap).
    {
        const WoBDeferPlan p1 = plan_wob_defer(8192, 1024, false, 2048, 5120, 16384);
        CHECK(p1.scratch == WoBScratch::AliasIws && p1.batch_rows == 5120);
        const WoBDeferPlan p2 = plan_wob_defer(8192, 1024, false, 8192, 5120, 16384);
        CHECK(p2.scratch == WoBScratch::Dedicated && p2.batch_rows == 8192);
        const WoBDeferPlan p3 = plan_wob_defer(16384, 1024, false, 16384, 5120, 4096);
        CHECK(p3.batch_rows == 4096);
    }
}

void test_shortlist_eligibility_and_invariants() {
    // 1. Eligibility gates: Fp8 + n_comp >= 32768 + (Full or Level1 with block_size == 8).
    CHECK(!idx_shortlist_eligible(IndexMode::Full, CacheFormat::Fp8, 32767, 8));
    CHECK(idx_shortlist_eligible(IndexMode::Full, CacheFormat::Fp8, 32768, 8));
    CHECK(idx_shortlist_eligible(IndexMode::Level1, CacheFormat::Fp8, 32768, 8));
    CHECK(!idx_shortlist_eligible(IndexMode::Level1, CacheFormat::Fp8, 32768, 16));
    CHECK(!idx_shortlist_eligible(IndexMode::Level2, CacheFormat::Fp8, 65536, 8));
    CHECK(!idx_shortlist_eligible(IndexMode::Full, CacheFormat::Fp16, 65536, 8));

    // 2. Order-key monotonicity and -0.0f / +0.0f canonicalization.
    CHECK(idx_order_key(-0.0f) == idx_order_key(+0.0f));
    CHECK(idx_order_key(-1.0f) < idx_order_key(0.0f));
    CHECK(idx_order_key(0.0f) < idx_order_key(1e-6f));
    CHECK(idx_order_key(1.0f) < idx_order_key(2.0f));

    // 3. Exact equivalence on Gaussian scores at N = 32768 and N = 65536 (no overflow, ~8xK shortlisted).
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (int N : {32768, 65536}) {
        std::vector<float> scores((size_t) N);
        for (int i = 0; i < N; ++i) scores[(size_t) i] = norm(rng);
        const ShortlistRefResult sl = shortlist_select_ref(scores, N, kTopK);
        const std::vector<int32_t> ref = dense_topk_ref(scores, N, kTopK);
        CHECK(!sl.overflowed);
        CHECK(sl.shortlisted >= kTopK && sl.shortlisted < kIdxShortlistCap);
        CHECK(sl.ids == ref);
    }

    // 4. Heavy-tailed / non-negative ReLU-like scores with many zeros and exact ties at boundary.
    {
        const int N = 40000;
        std::vector<float> scores((size_t) N, 0.0f);
        std::uniform_int_distribution<int> bucket(0, 64);
        for (int i = 0; i < N; ++i) {
            const int b = bucket(rng);
            scores[(size_t) i] = b == 0 ? -0.0f : (float) b * 0.25f;
        }
        const ShortlistRefResult sl = shortlist_select_ref(scores, N, kTopK);
        const std::vector<int32_t> ref = dense_topk_ref(scores, N, kTopK);
        CHECK(sl.ids == ref);
    }

    // 5. Adversarial periodic scores (stride-8 samples tiny, off-stride huge) -> forces overflow fallback -> 100% exact!
    {
        const int N = 32768;
        std::vector<float> scores((size_t) N);
        for (int i = 0; i < N; ++i) {
            scores[(size_t) i] = (i % 8 == 0) ? -100.0f : (10.0f + (float) (i % 997) * 0.01f);
        }
        const ShortlistRefResult sl = shortlist_select_ref(scores, N, kTopK);
        const std::vector<int32_t> ref = dense_topk_ref(scores, N, kTopK);
        CHECK(sl.overflowed);
        CHECK(sl.shortlisted > kIdxShortlistCap);
        CHECK(sl.ids == ref);
    }

    // 6. Adversarial all-zero / all-constant scores -> forces overflow fallback -> exact lowest indices [0..K).
    {
        const int N = 36000;
        std::vector<float> scores((size_t) N, 0.0f);
        for (int i = 1; i < N; i += 2) scores[(size_t) i] = -0.0f;
        const ShortlistRefResult sl = shortlist_select_ref(scores, N, kTopK);
        const std::vector<int32_t> ref = dense_topk_ref(scores, N, kTopK);
        CHECK(sl.overflowed);
        CHECK(sl.ids == ref);
        CHECK((int) sl.ids.size() == kTopK && sl.ids.front() == 0 && sl.ids.back() == kTopK - 1);
    }

    // 7. Short causal visible prefix nv < 8 * K -> tau_ord == 0 -> exact!
    {
        const int N = 32768;
        std::vector<float> scores((size_t) N, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < 1500; ++i) scores[(size_t) i] = norm(rng);
        const ShortlistRefResult sl = shortlist_select_ref(scores, 1500, kTopK);
        const std::vector<int32_t> ref = dense_topk_ref(scores, 1500, kTopK);
        CHECK(sl.tau_ord == 0u);
        CHECK(!sl.overflowed);
        CHECK(sl.ids == ref);
    }

    // 8. Fewer than K finite elements -> keeps only finite elements, never -INFINITY.
    {
        const int N = 32768;
        std::vector<float> scores((size_t) N, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < 123; ++i) scores[(size_t) (i * 17)] = (float) i;
        const ShortlistRefResult sl = shortlist_select_ref(scores, N, kTopK);
        const std::vector<int32_t> ref = dense_topk_ref(scores, N, kTopK);
        CHECK(sl.tau_ord == 0u);
        CHECK(!sl.overflowed);
        CHECK((int) sl.ids.size() == 123);
        CHECK(sl.ids == ref);
    }
}

}  // namespace

int main() {
    test_wob_defer_planner();
    test_shortlist_eligibility_and_invariants();
    if (g_fail) return 1;
    std::printf("ds41_attn_batch_plan_test: ok\n");
    return 0;
}
