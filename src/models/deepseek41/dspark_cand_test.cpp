// src/models/deepseek41/dspark_cand_test.cpp - CPU unit tests for candidate-scoped DSpark Markov indexing,
// order-independent top-k / argmax equivalence, overflow fallback guards, P2P feature-tap coalescing,
// DSpark slab layout/overlay, dynamic GPU expert LRU policy, and VRAM budget accounting.
#include "basalt/models/deepseek41/attn.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_cand_policy.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/dspark_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

constexpr int kRank = 256;

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return (uint16_t) (u >> 16);
}

// Mirrors k_markov_bias / k_markov_bias_cands_batch exact per-lane accumulation and warp XOR sum.
float markov_dot_warp_order(const uint16_t* w2_row, const float* w1p) {
    float lane_acc[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j) {
            acc += bf16_to_f32(w2_row[lane * 8 + 2 * j]) * w1p[lane * 8 + 2 * j];
            acc += bf16_to_f32(w2_row[lane * 8 + 2 * j + 1]) * w1p[lane * 8 + 2 * j + 1];
        }
        lane_acc[lane] = acc;
    }
    for (int m = 16; m > 0; m >>= 1) {
        float next[32];
        for (int lane = 0; lane < 32; ++lane) next[lane] = lane_acc[lane] + lane_acc[lane ^ m];
        std::memcpy(lane_acc, next, sizeof(next));
    }
    return lane_acc[0];
}

// Mirrors k_dspark_sample_cands_batch's 4-warp iterative top-k extraction + merge over unordered (id, val) pairs.
struct Pair {
    int32_t id;
    float val;
};

void take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

std::vector<Pair> gpu_mirror_cand_topk(const std::vector<int32_t>& ids, const std::vector<float>& vals, int k,
                                       int n_vocab) {
    const int cnt = (int) ids.size();
    std::vector<Pair> wl[4];
    for (int w = 0; w < 4; ++w) {
        float prev_v = std::numeric_limits<float>::infinity();
        int prev_i = -1;
        for (int found = 0; found < k; ++found) {
            float bv = -std::numeric_limits<float>::infinity();
            int bi = n_vocab;
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = w * 32 + lane;
                for (int idx = tid; idx < cnt; idx += 128) {
                    const float v = vals[(size_t) idx];
                    const int id = ids[(size_t) idx];
                    if (v < prev_v || (v == prev_v && id > prev_i)) take_first(bv, bi, v, id);
                }
            }
            if (bi >= n_vocab) break;
            wl[w].push_back({bi, bv});
            prev_v = bv;
            prev_i = bi;
        }
    }
    std::vector<Pair> out;
    size_t pos[4] = {};
    for (int i = 0; i < k; ++i) {
        float bv = -std::numeric_limits<float>::infinity();
        int bi = n_vocab;
        for (int w = 0; w < 4; ++w) {
            if (pos[w] < wl[w].size()) take_first(bv, bi, wl[w][pos[w]].val, wl[w][pos[w]].id);
        }
        if (bi >= n_vocab) break;
        out.push_back({bi, bv});
        for (int w = 0; w < 4; ++w)
            if (pos[w] < wl[w].size() && wl[w][pos[w]].id == bi) ++pos[w];
    }
    return out;
}

void test_overflow_predicate() {
    CHECK(dspark_cand_overflowed(0u, kDsparkCandCap));
    CHECK(!dspark_cand_overflowed(1u, kDsparkCandCap));
    CHECK(!dspark_cand_overflowed(256u, kDsparkCandCap));
    CHECK(!dspark_cand_overflowed((uint32_t) kDsparkCandCap, kDsparkCandCap));
    CHECK(dspark_cand_overflowed((uint32_t) kDsparkCandCap + 1u, kDsparkCandCap));
    CHECK(dspark_cand_overflowed(1u, 0));
    CHECK(dspark_cand_overflowed(1u, -4));
}

void test_markov_and_topk_permutation_invariance() {
    constexpr int V = 2048;
    constexpr int kTopK = 64;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<uint16_t> w2((size_t) V * kRank);
    for (uint16_t& x : w2) x = f32_to_bf16(dist(rng) * 0.1f);
    std::vector<float> w1p(kRank);
    for (float& x : w1p) x = dist(rng) * 0.2f;
    std::vector<float> full_logits(V);
    for (float& x : full_logits) x = dist(rng);

    // Full-vocab biased logits on a screened subset of 300 vocab ids, including deliberate ties, -inf, and NaN.
    std::vector<int32_t> cand_ids(300);
    for (int i = 0; i < 300; ++i) cand_ids[(size_t) i] = i * 6 + 3;
    std::vector<float> full_biased(V);
    for (int v = 0; v < V; ++v) full_biased[(size_t) v] = full_logits[(size_t) v] + markov_dot_warp_order(&w2[(size_t) v * kRank], w1p.data());

    std::vector<float> cand_logits(cand_ids.size());
    std::vector<float> cand_biased(cand_ids.size());
    for (size_t i = 0; i < cand_ids.size(); ++i) {
        const int32_t tok = cand_ids[i];
        cand_logits[i] = full_logits[(size_t) tok];
        cand_biased[i] = cand_logits[i] + markov_dot_warp_order(&w2[(size_t) tok * kRank], w1p.data());
        // Bitwise identical to full-vocab Markov bias on every screened candidate.
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &cand_biased[i], 4);
        std::memcpy(&b, &full_biased[(size_t) tok], 4);
        CHECK(a == b);
    }

    // Force exact ties, -inf, +inf, and NaN to stress canonical (larger logit, smaller id) tie-breaking.
    cand_biased[10] = 5.0f;
    cand_biased[20] = 5.0f;
    cand_biased[30] = 5.0f;
    cand_biased[40] = -std::numeric_limits<float>::infinity();
    cand_biased[50] = std::numeric_limits<float>::quiet_NaN();

    // Canonical CPU reference sort over non-NaN candidates.
    std::vector<Pair> ref;
    for (size_t i = 0; i < cand_ids.size(); ++i) {
        if (!std::isnan(cand_biased[i])) ref.push_back({cand_ids[i], cand_biased[i]});
    }
    std::sort(ref.begin(), ref.end(), [](const Pair& a, const Pair& b) {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    });
    if ((int) ref.size() > kTopK) ref.resize(kTopK);

    // Shuffle candidate order 10 times (simulating non-deterministic atomicAdd order across GPU blocks).
    std::vector<size_t> perm(cand_ids.size());
    std::iota(perm.begin(), perm.end(), 0);
    for (int trial = 0; trial < 10; ++trial) {
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int32_t> p_ids(perm.size());
        std::vector<float> p_vals(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) {
            p_ids[i] = cand_ids[perm[i]];
            p_vals[i] = cand_biased[perm[i]];
        }
        const std::vector<Pair> got = gpu_mirror_cand_topk(p_ids, p_vals, kTopK, V);
        CHECK(got.size() == ref.size());
        for (size_t i = 0; i < std::min(got.size(), ref.size()); ++i) {
            CHECK(got[i].id == ref[i].id);
            CHECK(got[i].val == ref[i].val);
        }
        // Greedy argmax must equal ref[0].id (smallest vocab id among the 5.0f ties).
        CHECK(!got.empty() && got[0].id == cand_ids[10] && got[0].val == 5.0f);
    }

    // Small candidate counts: cnt < top_k (including cnt == 1 and cnt == 3 with all -inf).
    {
        const std::vector<int32_t> one_id = {77};
        const std::vector<float> one_val = {-3.5f};
        const auto got = gpu_mirror_cand_topk(one_id, one_val, kTopK, V);
        CHECK(got.size() == 1 && got[0].id == 77 && got[0].val == -3.5f);
    }
    {
        const std::vector<int32_t> inf_ids = {500, 12, 99};
        const std::vector<float> inf_vals = {-std::numeric_limits<float>::infinity(),
                                             -std::numeric_limits<float>::infinity(),
                                             -std::numeric_limits<float>::infinity()};
        const auto got = gpu_mirror_cand_topk(inf_ids, inf_vals, kTopK, V);
        CHECK(got.size() == 3 && got[0].id == 12 && got[1].id == 99 && got[2].id == 500);
    }
}

void test_tap_span_coalescing_and_p2p_gate() {
    // 3-stage 14|14|12 split: layers 0..13 -> card 0, 14..27 -> card 1, 28..39 -> card 2.
    const auto card_of = [](int il) { return il < 14 ? 0 : (il < 28 ? 1 : 2); };
    const int feat_layers[5] = {2, 11, 20, 29, 38};
    TapSpan spans[8];
    const size_t n = coalesce_tap_spans(feat_layers, 5, card_of, spans, 8);
    CHECK(n == 3);
    CHECK(spans[0].card == 0 && spans[0].slot0 == 0 && spans[0].count == 2);
    CHECK(spans[1].card == 1 && spans[1].slot0 == 2 && spans[1].count == 1);
    CHECK(spans[2].card == 2 && spans[2].slot0 == 3 && spans[2].count == 2);

    // Sparse / holey feat_layers with -1 sentinel skips unused slots cleanly.
    const int sparse[5] = {2, -1, 11, 20, 38};
    const size_t ns = coalesce_tap_spans(sparse, 5, card_of, spans, 8);
    CHECK(ns == 4);
    CHECK(spans[0].card == 0 && spans[0].slot0 == 0 && spans[0].count == 1);
    CHECK(spans[1].card == 0 && spans[1].slot0 == 2 && spans[1].count == 1);
    CHECK(spans[2].card == 1 && spans[2].slot0 == 3 && spans[2].count == 1);
    CHECK(spans[3].card == 2 && spans[3].slot0 == 4 && spans[3].count == 1);

    // P2P gate: 3-card split with 6/6 P2P links enabled -> true; missing one direction -> false;
    // external --drafter-device -> false; same physical device -> true even without peer_pair.
    const int devs[3] = {2, 3, 0};
    const auto card_dev = [&](int c) { return devs[c]; };
    bool peer[3][3] = {};
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) peer[a][b] = (a != b);
    const auto peer_fn = [&](int a, int b) { return peer[a][b]; };

    CHECK(can_p2p_tap_cards(2, /*drafter_dev=*/0, feat_layers, 5, card_of, card_dev, peer_fn));
    // External --drafter-device (device 1 != card 2's device 0) -> falls back to host path
    CHECK(!can_p2p_tap_cards(2, /*drafter_dev=*/1, feat_layers, 5, card_of, card_dev, peer_fn));
    // Missing card 0 <-> card 2 link -> false
    peer[0][2] = false;
    CHECK(!can_p2p_tap_cards(2, 0, feat_layers, 5, card_of, card_dev, peer_fn));
    peer[0][2] = true;
    peer[2][1] = false;
    CHECK(!can_p2p_tap_cards(2, 0, feat_layers, 5, card_of, card_dev, peer_fn));

    // Single-device split (all cards on dev 0, no peer links) -> true via D2D
    const auto same_dev = [](int) { return 0; };
    const auto no_peer = [](int, int) { return false; };
    CHECK(can_p2p_tap_cards(2, 0, feat_layers, 5, card_of, same_dev, no_peer));

    // Overlapped Stage-2 remote-tap P2P gather eligibility:
    // Re-coalesce full 3-stage spans: card 0 (2 slots), card 1 (1 slot), card 2 (2 slots).
    const size_t n3 = coalesce_tap_spans(feat_layers, 5, card_of, spans, 8);
    CHECK(n3 == 3);
    // Entering Stage 2 with drafter on card 2: upstream cards 0 and 1 already completed -> eligible!
    CHECK(can_overlap_remote_tap_gather(/*stage=*/2, /*drafter_card=*/2, spans, n3));
    // Entering Stage 0 or Stage 1 when drafter is on card 2 -> not drafter's stage -> false
    CHECK(!can_overlap_remote_tap_gather(/*stage=*/0, /*drafter_card=*/2, spans, n3));
    CHECK(!can_overlap_remote_tap_gather(/*stage=*/1, /*drafter_card=*/2, spans, n3));
    // Drafter on card 0: downstream cards 1 and 2 have not run yet -> false
    CHECK(!can_overlap_remote_tap_gather(/*stage=*/0, /*drafter_card=*/0, spans, n3));
    // Drafter on card 1: card 2 has not run yet -> false
    CHECK(!can_overlap_remote_tap_gather(/*stage=*/1, /*drafter_card=*/1, spans, n3));
    // 2-stage split with drafter on head card 1 and remote taps on card 0 -> eligible!
    const TapSpan two_stage[2] = {{0, 0, 3}, {1, 3, 2}};
    CHECK(can_overlap_remote_tap_gather(/*stage=*/1, /*drafter_card=*/1, two_stage, 2));
    CHECK(!can_overlap_remote_tap_gather(/*stage=*/0, /*drafter_card=*/0, two_stage, 2));
    // All taps already local on drafter_card -> no remote gather needed -> false
    const TapSpan local_only[1] = {{2, 0, 5}};
    CHECK(!can_overlap_remote_tap_gather(/*stage=*/2, /*drafter_card=*/2, local_only, 1));
    CHECK(!can_overlap_remote_tap_gather(/*stage=*/2, /*drafter_card=*/2, spans, 0));
}

void test_slab_builder_alignment_and_overlay() {
    // Empty slab takes 0 bytes.
    {
        DsparkSlabBuilder empty;
        CHECK(empty.total_bytes() == 0);
        CHECK(DsparkSlabBuilder::align_up(0) == 0);
        CHECK(DsparkSlabBuilder::align_up(1) == 256);
        CHECK(DsparkSlabBuilder::align_up(256) == 256);
        CHECK(DsparkSlabBuilder::align_up(257) == 512);
    }

    // Sequential reservations are 256B aligned and strictly non-overlapping, plus 256B tail guard.
    {
        DsparkSlabBuilder sb;
        const size_t a = sb.reserve(100);
        const size_t b = sb.reserve(512);
        const size_t c = sb.reserve(1);
        CHECK(a == 0);
        CHECK(b == 256);
        CHECK(c == 768);
        CHECK((a % 256) == 0 && (b % 256) == 0 && (c % 256) == 0);
        CHECK(sb.total_bytes() == 1024 + DsparkSlabBuilder::kTailGuard);
    }

    // Mutually exclusive body/head overlay reuses the same base offset and sizes to max(branch1, branch2).
    {
        DsparkSlabBuilder sb;
        const size_t persistent = sb.reserve(4096);
        sb.begin_overlay();
        const size_t body_a = sb.reserve(18 * 1024 * 1024);
        const size_t body_b = sb.reserve(2 * 1024 * 1024);
        const size_t body_end = sb.offset;
        sb.next_overlay_branch();
        const size_t head_logits = sb.reserve(20 * 1024 * 1024);
        const size_t head_col = sb.reserve(4 * 1024 * 1024);
        const size_t head_end = sb.offset;
        sb.end_overlay();
        const size_t after = sb.reserve(512);

        CHECK(persistent == 0);
        CHECK(body_a == 4096 && head_logits == 4096);
        CHECK(body_b == body_a + 18 * 1024 * 1024);
        CHECK(head_col == head_logits + 20 * 1024 * 1024);
        CHECK(after == std::max(body_end, head_end));
        CHECK(sb.total_bytes() == after + 512 + DsparkSlabBuilder::kTailGuard);
        // Overlay saves the entire smaller branch (20 MiB).
        const size_t no_overlay = 4096 + 20 * 1024 * 1024 + 24 * 1024 * 1024 + 512 + DsparkSlabBuilder::kTailGuard;
        CHECK(no_overlay - sb.total_bytes() == 20 * 1024 * 1024);
    }
}

void test_expert_lru_hit_miss_eviction_promotion() {
    // 1. Pre-seeding preserves hotness rank: rank 0 gets highest tick, coldest seeded slot is evicted first.
    {
        DsparkExpertLru lru;
        lru.init(/*cap=*/4, /*n_exp=*/128, /*admit_thresh=*/2, /*max_prom=*/2);
        lru.seed({10, 20, 30, 40, 50});
        CHECK(lru.slot(10) == 0);
        CHECK(lru.slot(20) == 1);
        CHECK(lru.slot(30) == 2);
        CHECK(lru.slot(40) == 3);
        CHECK(lru.slot(50) == -1);

        // One-shot cold scan must NOT evict any seeded expert (admit_threshold = 2).
        std::vector<DsparkExpertPromotion> promos;
        const int32_t cold_once[6] = {50, 51, 52, -1, 200, 50};   // duplicate 50, dead -1, OOB 200
        lru.process_block(cold_once, 6, promos);
        CHECK(promos.empty());
        CHECK(lru.hits == 0 && lru.misses == 3);   // 50, 51, 52 deduplicated
        CHECK(lru.slot(40) == 3);                  // coldest still resident

        // Second miss on 50 and 51 promotes both (up to max_promote_per_block = 2), evicting 40 then 30.
        const int32_t second_miss[4] = {10, 50, 51, 52};
        lru.process_block(second_miss, 4, promos);
        CHECK(promos.size() == 2);
        CHECK(promos[0].expert == 50 && promos[0].slot == 3 && promos[0].evicted == 40);
        CHECK(promos[1].expert == 51 && promos[1].slot == 2 && promos[1].evicted == 30);
        CHECK(lru.slot(50) == 3 && lru.slot(51) == 2);
        CHECK(lru.slot(40) == -1 && lru.slot(30) == -1);
        CHECK(lru.slot(10) == 0 && lru.slot(20) == 1);
        CHECK(lru.promotions == 2 && lru.evictions == 2);

        // Next block hits 20 (refreshing its tick above 10) and misses 52 (3rd miss) -> evicts 10, NOT 20!
        const int32_t protect_hit[2] = {20, 52};
        lru.process_block(protect_hit, 2, promos);
        CHECK(promos.size() == 1);
        CHECK(promos[0].expert == 52 && promos[0].evicted == 10 && promos[0].slot == 0);
        CHECK(lru.slot(20) == 1 && lru.slot(10) == -1 && lru.slot(52) == 0);
    }

    // 2. Unseeded cache fills empty slots first before evicting anything.
    {
        DsparkExpertLru lru;
        lru.init(/*cap=*/2, /*n_exp=*/16, /*admit_thresh=*/1, /*max_prom=*/2);
        std::vector<DsparkExpertPromotion> promos;
        const int32_t b1[2] = {7, 9};
        lru.process_block(b1, 2, promos);
        CHECK(promos.size() == 2);
        CHECK(promos[0].expert == 7 && promos[0].slot == 0 && promos[0].evicted == -1);
        CHECK(promos[1].expert == 9 && promos[1].slot == 1 && promos[1].evicted == -1);
        CHECK(lru.evictions == 0 && lru.promotions == 2);
    }

    // 3. capacity == 0 (100% host-mapped): zero promotions, zero evictions, misses counted cleanly.
    {
        DsparkExpertLru lru;
        lru.init(/*cap=*/0, /*n_exp=*/128);
        lru.seed({1, 2, 3});
        std::vector<DsparkExpertPromotion> promos;
        const int32_t b[3] = {1, 2, 3};
        lru.process_block(b, 3, promos);
        lru.process_block(b, 3, promos);
        CHECK(promos.empty());
        CHECK(lru.hits == 0 && lru.misses == 6 && lru.promotions == 0);
    }

    // 3b. capacity == 1 clamps max_promote_per_block to 1 so two misses in one block never self-evict.
    {
        DsparkExpertLru lru;
        lru.init(/*cap=*/1, /*n_exp=*/16, /*admit_thresh=*/1, /*max_prom=*/2);
        std::vector<DsparkExpertPromotion> promos;
        const int32_t b[2] = {3, 5};
        lru.process_block(b, 2, promos);
        CHECK(promos.size() == 1);
        CHECK(promos[0].expert == 3 && promos[0].slot == 0 && promos[0].evicted == -1);
        CHECK(lru.slot(3) == 0 && lru.slot(5) == -1);
    }

    // 4. capacity == 128 (full VRAM): every expert hits immediately, zero misses.
    {
        DsparkExpertLru lru;
        lru.init(/*cap=*/128, /*n_exp=*/128);
        lru.seed({});
        std::vector<DsparkExpertPromotion> promos;
        std::vector<int32_t> all(128);
        std::iota(all.begin(), all.end(), 0);
        lru.process_block(all.data(), 128, promos);
        CHECK(promos.empty());
        CHECK(lru.hits == 128 && lru.misses == 0);
    }
}

void test_auto_cache_and_vram_accounting() {
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t MiB = 1ull << 20;

    // Auto-cache tiers across GPU VRAM classes (monotonic: 8 -> 10 -> 128).
    CHECK(dspark_auto_cache(12 * GiB) == 8);
    CHECK(dspark_auto_cache(32 * GiB) == 8);
    CHECK(dspark_auto_cache(47 * GiB) == 8);
    CHECK(dspark_auto_cache(48 * GiB) == 10);
    CHECK(dspark_auto_cache(60 * GiB) == 10);
    CHECK(dspark_auto_cache(85 * GiB) == 10);
    CHECK(dspark_auto_cache(128 * GiB) == 128);
    CHECK(dspark_auto_cache(180 * GiB) == 128);

    // Flag resolution semantics: 0 -> all 128, -1 -> auto, 1..128 -> explicit clamped.
    CHECK(dspark_resolve_cache_cap(0, 32 * GiB) == 128);
    CHECK(dspark_resolve_cache_cap(-1, 60 * GiB) == 10);
    CHECK(dspark_resolve_cache_cap(-1, 32 * GiB) == 8);
    CHECK(dspark_resolve_cache_cap(24, 60 * GiB) == 24);
    CHECK(dspark_resolve_cache_cap(200, 60 * GiB) == 128);

    // Static fallback rounds up to multiple of 32 for router warp width.
    CHECK(dspark_static_fallback_keep(0) == 32);
    CHECK(dspark_static_fallback_keep(16) == 32);
    CHECK(dspark_static_fallback_keep(20) == 32);
    CHECK(dspark_static_fallback_keep(33) == 64);
    CHECK(dspark_static_fallback_keep(128) == 128);

    // Exact DeepSeek-V4.1 DSpark geometry VRAM accounting:
    // Each routed MXFP4 matrix = 2304 * (5120 / 32) * 17 = 6,266,880 B (5.977 MiB).
    // Markov w1 + w2 = 2 * 129,280 * 256 * 2 = 132,382,720 B (126.25 MiB).
    constexpr uint64_t kExpMat = 2304ull * 160ull * 17ull;
    constexpr uint64_t kMarkov = 2ull * 129280ull * 256ull * 2ull;
    CHECK(kExpMat == 6266880ull);
    CHECK(kMarkov == 132382720ull);

    DsparkVramBudgetInput base_in;
    base_in.dense_weight_slab_bytes = 420ull * MiB;
    base_in.markov_total_bytes = kMarkov;
    base_in.expert_mat_bytes = kExpMat;
    base_in.head_copy_bytes = 600ull * MiB;
    base_in.scratch_slab_bytes = 40ull * MiB;
    base_in.graph_overhead_bytes = 64ull * MiB;
    base_in.n_stages = 3;
    base_in.n_experts = 128;

    // Old static-32 VRAM Markov baseline vs new LRU-20 mapped-Markov slab.
    DsparkVramBudgetInput old_in = base_in;
    old_in.cache_cap = 32;
    old_in.markov_mapped = false;
    old_in.head_on_main = true;
    const DsparkVramBreakdown old_b = dspark_compute_vram_breakdown(old_in);

    DsparkVramBudgetInput new20_in = base_in;
    new20_in.cache_cap = 20;
    new20_in.markov_mapped = true;
    new20_in.head_on_main = true;
    const DsparkVramBreakdown new20_b = dspark_compute_vram_breakdown(new20_in);

    DsparkVramBudgetInput new16_in = new20_in;
    new16_in.cache_cap = 16;
    const DsparkVramBreakdown new16_b = dspark_compute_vram_breakdown(new16_in);

    DsparkVramBudgetInput new10_in = new20_in;
    new10_in.cache_cap = 10;
    const DsparkVramBreakdown new10_b = dspark_compute_vram_breakdown(new10_in);

    DsparkVramBudgetInput new8_in = new20_in;
    new8_in.cache_cap = 8;
    const DsparkVramBreakdown new8_b = dspark_compute_vram_breakdown(new8_in);

    // Reclaimed VRAM from Markov mapping + LRU experts alone (before slab/overlay savings):
    // 20 -> 10 slots/stage reclaims exactly 538 MiB; 16 -> 8 slots/stage reclaims 430 MiB.
    const uint64_t saved20_mib = (old_b.vram_weights_bytes - new20_b.vram_weights_bytes) / MiB;
    const uint64_t saved16_mib = (old_b.vram_weights_bytes - new16_b.vram_weights_bytes) / MiB;
    const uint64_t saved20_to_10_mib = (new20_b.vram_weights_bytes - new10_b.vram_weights_bytes) / MiB;
    const uint64_t saved16_to_8_mib = (new16_b.vram_weights_bytes - new8_b.vram_weights_bytes) / MiB;
    CHECK(saved20_mib >= 760 && saved20_mib <= 785);
    CHECK(saved16_mib >= 975 && saved16_mib <= 1000);
    CHECK(saved20_to_10_mib == 538);
    CHECK(saved16_to_8_mib == 430);
    // Host mapped RAM holds Markov (126 MiB) + 3x128 experts (6,885 MiB).
    CHECK(new20_b.host_mapped_bytes > 6900ull * MiB && new20_b.host_mapped_bytes < 7100ull * MiB);

    // Full 128 VRAM residency uses 0 host bytes for experts (only 126.25 MiB for mapped Markov).
    DsparkVramBudgetInput full_in = new20_in;
    full_in.cache_cap = 128;
    const DsparkVramBreakdown full_b = dspark_compute_vram_breakdown(full_in);
    CHECK(full_b.host_mapped_bytes == kMarkov);

    // Non-head placement adds output.weight copy to weight_slab.
    DsparkVramBudgetInput other_in = new20_in;
    other_in.head_on_main = false;
    const DsparkVramBreakdown other_b = dspark_compute_vram_breakdown(other_in);
    CHECK(other_b.vram_weights_bytes >= new20_b.vram_weights_bytes + 600ull * MiB);

    // Stage-aware auto-cache & Markov VRAM residency:
    // - Single-GPU 96 GiB (40L ~180 GiB experts) and 48 GiB keep exact 10/8 LRU + mapped Markov.
    // - Multi-GPU split stage with >= 60% main-expert coverage + 2 GiB headroom (e.g. 3x 48 GiB Stage 2 = 12L ~55 GiB
    //   experts, ~44 GiB avail, or 2x 96 GiB Stage 0 = 20L ~90 GiB experts, ~88 GiB avail) promotes to 128/128 + VRAM Markov.
    // - Tight multi-GPU (3x 32 GiB or large --vram-reserve-mib) stays at 8/128 + mapped Markov.
    constexpr uint64_t kDsparkFullExp = 3ull * 3ull * DsparkSlabBuilder::align_up(128ull * kExpMat + 16ull);
    CHECK(dspark_auto_cache_for_stage(84 * GiB, 180 * GiB, kDsparkFullExp) == 10);
    CHECK(!dspark_keep_markov_in_vram(10, 128, 84 * GiB, 180 * GiB, kDsparkFullExp, kMarkov));
    CHECK(dspark_auto_cache_for_stage(36 * GiB, 180 * GiB, kDsparkFullExp) == 8);
    CHECK(dspark_auto_cache_for_stage(44 * GiB, 90 * GiB, kDsparkFullExp) == 8);
    CHECK(dspark_auto_cache_for_stage(43 * GiB, 55 * GiB, kDsparkFullExp) == 128);
    CHECK(dspark_keep_markov_in_vram(128, 128, 43 * GiB, 55 * GiB, kDsparkFullExp, kMarkov));
    CHECK(dspark_auto_cache_for_stage(13 * GiB, 55 * GiB, kDsparkFullExp) == 8);   // large --vram-reserve-mib
    CHECK(dspark_auto_cache_for_stage(28 * GiB, 55 * GiB, kDsparkFullExp) == 8);   // 3x 32 GiB
    CHECK(!dspark_keep_markov_in_vram(8, 128, 28 * GiB, 55 * GiB, kDsparkFullExp, kMarkov));
    const int mid_cap = dspark_auto_cache_for_stage(38 * GiB, 55 * GiB, kDsparkFullExp);
    CHECK(mid_cap > 8 && mid_cap < 128);
    CHECK(!dspark_keep_markov_in_vram(mid_cap, 128, 38 * GiB, 55 * GiB, kDsparkFullExp, kMarkov));
    CHECK(dspark_auto_cache_for_stage(88 * GiB, 90 * GiB, kDsparkFullExp) == 128);
    CHECK(dspark_keep_markov_in_vram(128, 128, 88 * GiB, 90 * GiB, kDsparkFullExp, kMarkov));
    // Explicit --draft-experts 8 overrides stage auto-cache.
    CHECK(dspark_resolve_cache_cap(8, 43 * GiB, 128, 55 * GiB, kDsparkFullExp) == 8);
    CHECK(dspark_resolve_cache_cap(-1, 43 * GiB, 128, 55 * GiB, kDsparkFullExp) == 128);

    // Boundary & single-GPU / dedicated-GPU conservative invariants:
    // - stage_full_exp == 0 (single-GPU compact pack or dedicated non-compute --drafter-device) stays on dspark_auto_cache.
    CHECK(dspark_auto_cache_for_stage(84 * GiB, 0, kDsparkFullExp) == 10);
    CHECK(dspark_auto_cache_for_stage(43 * GiB, 0, kDsparkFullExp) == 8);
    CHECK(!dspark_keep_markov_in_vram(128, 128, 84 * GiB, 0, kDsparkFullExp, kMarkov));
    // - dspark_full_exp == 0 and n_experts == 0 boundaries.
    CHECK(dspark_auto_cache_for_stage(43 * GiB, 55 * GiB, 0) == 8);
    CHECK(dspark_auto_cache_for_stage(43 * GiB, 55 * GiB, kDsparkFullExp, 0) == 0);
    CHECK(!dspark_keep_markov_in_vram(0, 0, 180 * GiB, 55 * GiB, kDsparkFullExp, kMarkov));
    // - >= 128 GiB abundant VRAM keeps Markov in VRAM even when stage_full_exp == 0.
    CHECK(dspark_keep_markov_in_vram(128, 128, 128 * GiB, 0, kDsparkFullExp, kMarkov));
    // - Forced --draft-experts 0 (cap == 128) on tight VRAM keeps Markov mapped when surplus does not cover it.
    CHECK(dspark_resolve_cache_cap(0, 32 * GiB, 128, 55 * GiB, kDsparkFullExp) == 128);
    CHECK(!dspark_keep_markov_in_vram(128, 128, 32 * GiB, 55 * GiB, kDsparkFullExp, kMarkov));

    // O(1) dspark_vram_for_stage helper matches dspark_compute_vram_breakdown for head and non-head cards.
    DsparkPackSizes psz{};
    psz.dense_weight_slab_bytes = 420ull * MiB;
    psz.markov_total_bytes = kMarkov;
    psz.expert_mat_bytes = kExpMat;
    psz.head_copy_bytes = 600ull * MiB;
    psz.scratch_slab_lru_bytes = 40ull * MiB;
    psz.scratch_slab_full_bytes = 38ull * MiB;
    const DsparkStageSizing h_full = dspark_vram_for_stage(psz, -1, 43 * GiB, 55 * GiB, true);
    const DsparkStageSizing o_full = dspark_vram_for_stage(psz, -1, 43 * GiB, 55 * GiB, false);
    const DsparkStageSizing h_tight = dspark_vram_for_stage(psz, -1, 28 * GiB, 55 * GiB, true);
    CHECK(h_full.cache_cap == 128 && h_full.markov_in_vram && o_full.cache_cap == 128 && o_full.markov_in_vram);
    CHECK(o_full.total_bytes >= h_full.total_bytes + 600ull * MiB);
    CHECK(h_tight.cache_cap == 8 && !h_tight.markov_in_vram && h_tight.total_bytes < h_full.total_bytes);
}

void test_vocab_prefix_2_of_32() {
    constexpr int kV = 129280;
    constexpr int32_t kMask = 128799;

    // Head-path prefix support matrix: row-major q80p_vhead_cert / mmvq support prefixing; external 2-bit proxies do not.
    CHECK(dspark_head_supports_vocab_prefix(/*use_q80p_vhead=*/true, /*use_ext_vhead=*/false));
    CHECK(dspark_head_supports_vocab_prefix(/*use_q80p_vhead=*/false, /*use_ext_vhead=*/false));
    CHECK(!dspark_head_supports_vocab_prefix(/*use_q80p_vhead=*/false, /*use_ext_vhead=*/true));

    // Delimiter classification: chat/reserved >= 128000, mask_id, negative, and OOB are ignored.
    CHECK(dspark_is_vocab_delimiter(-1, kMask, kV));
    CHECK(dspark_is_vocab_delimiter(kMask, kMask, kV));
    CHECK(dspark_is_vocab_delimiter(128803, kMask, kV));
    CHECK(dspark_is_vocab_delimiter(128804, kMask, kV));
    CHECK(dspark_is_vocab_delimiter(128822, kMask, kV));
    CHECK(dspark_is_vocab_delimiter(kV, kMask, kV));
    CHECK(!dspark_is_vocab_delimiter(0, kMask, kV));
    CHECK(!dspark_is_vocab_delimiter(kDsparkVocabPrefix - 1, kMask, kV));
    CHECK(!dspark_is_vocab_delimiter(kDsparkVocabPrefix, kMask, kV));
    CHECK(!dspark_is_vocab_delimiter(127999, kMask, kV));

    // Small vocab <= kDsparkVocabPrefix never truncates.
    DsparkVocabTracker tr;
    CHECK(tr.head_vocab(65536, kMask) == 65536);
    CHECK(tr.head_vocab(kDsparkVocabPrefix, kMask) == kDsparkVocabPrefix);

    // 0 misses + chat delimiters -> stays on kDsparkVocabPrefix (98,304).
    tr.observe_anchor(0, 128803);
    tr.observe_anchor(1, 128804);
    tr.observe_anchor(2, 128822);
    tr.observe_anchor(3, kMask);
    CHECK(tr.head_vocab(kV, kMask) == kDsparkVocabPrefix);

    // 1 rare token (>= 98,304, < 128,000) -> still prefix.
    tr.observe_anchor(4, 105000);
    CHECK(tr.head_vocab(kV, kMask) == kDsparkVocabPrefix);

    // 2nd rare token within 32 tokens -> switches immediately to full vocab (129,280).
    tr.observe_anchor(5, 112345);
    CHECK(tr.head_vocab(kV, kMask) == kV);

    // Rewind via forget_from(5) removes the 2nd rare token -> returns to prefix.
    tr.forget_from(5);
    CHECK(tr.head_vocab(kV, kMask) == kDsparkVocabPrefix);

    // Multi-token accepted draft capture via note_draft + observe_anchor records intermediate rare tokens too.
    const int32_t drafted[4] = {100, 115000, 200, 300};
    tr.note_draft(4, drafted, 4);
    // Suppose 2 drafts accepted (pos 5 = 100, pos 6 = 115000) and bonus anchor at pos 7 = 42.
    tr.observe_anchor(7, 42);
    CHECK(tr.head_vocab(kV, kMask) == kV);

    // Push 31 low-ID tokens so the earlier rare tokens expire out of the 32-token window (pos 6 still in? check exact 32).
    for (int i = 0; i < 31; ++i) tr.observe_anchor(8 + i, 500 + i);
    // Last 32 tokens are pos 7..38 (all low-ID) -> back to prefix!
    CHECK(tr.head_vocab(kV, kMask) == kDsparkVocabPrefix);

    // Single rare token at pos 39 still stays on prefix; reset clears cleanly.
    tr.observe_anchor(39, 120000);
    CHECK(tr.head_vocab(kV, kMask) == kDsparkVocabPrefix);
    tr.observe_anchor(40, 120001);
    CHECK(tr.head_vocab(kV, kMask) == kV);
    tr.reset();
    CHECK(tr.head_vocab(kV, kMask) == kDsparkVocabPrefix);
}

void test_dspark_batch_slot_bounds() {
    CHECK(kDsparkMaxBatchSlots == 16);
    CHECK(kDsparkMaxBatchSlots <= 32);
    // All S * kDsparkBlock rows at full batch width must fit device-pointer attention projections & MQA.
    const int max_rows = kDsparkMaxBatchSlots * kDsparkBlock;
    CHECK(max_rows == 80);
    CHECK(max_rows <= kAttnBatchDevMaxRows);
    // Shared memory table p[kDsparkMaxBatchSlots][256] in k_markov_bias_batch / fallback stays well under 48 KiB.
    const size_t markov_smem = (size_t) kDsparkMaxBatchSlots * (size_t) kRank * sizeof(float);
    CHECK(markov_smem == 16384u);
    CHECK(markov_smem <= 48u * 1024u);
    // Single pass covers C=1..16; C=17..32 splits into at most 2 passes.
    CHECK((16 + kDsparkMaxBatchSlots - 1) / kDsparkMaxBatchSlots == 1);
    CHECK((32 + kDsparkMaxBatchSlots - 1) / kDsparkMaxBatchSlots == 2);
}

}  // namespace

int main() {
    test_overflow_predicate();
    test_markov_and_topk_permutation_invariance();
    test_tap_span_coalescing_and_p2p_gate();
    test_slab_builder_alignment_and_overlay();
    test_expert_lru_hit_miss_eviction_promotion();
    test_auto_cache_and_vram_accounting();
    test_vocab_prefix_2_of_32();
    test_dspark_batch_slot_bounds();
    if (g_fail) return 1;
    std::printf("ds41_dspark_cand_test: ok\n");
    return 0;
}
