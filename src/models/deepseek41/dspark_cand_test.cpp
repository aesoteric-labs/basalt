// src/models/deepseek41/dspark_cand_test.cpp - CPU unit tests for candidate-scoped DSpark Markov indexing,
// order-independent top-k / argmax equivalence, overflow fallback guards, and P2P feature-tap coalescing.
#include "models/deepseek41/dspark_cand_policy.hpp"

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

}  // namespace

int main() {
    test_overflow_predicate();
    test_markov_and_topk_permutation_invariance();
    test_tap_span_coalescing_and_p2p_gate();
    if (g_fail) return 1;
    std::printf("ds41_dspark_cand_test: ok\n");
    return 0;
}
