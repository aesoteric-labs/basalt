// tests/models/deepseek41/dspark_cand_parity.cpp - GPU parity and microbench for candidate-scoped DSpark Markov
// bias, argmax, stochastic sampling, overflow/empty fallbacks, and q80_vhead / q6k_vhead VheadCandOut emission.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/kernels/q80_vhead.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/dspark_cand_policy.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/kernels/test_util.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

constexpr int kRank = 256;

int g_fail = 0;

void fail_msg(const char* what, int line) {
    basalt::log::error("basalt deepseek41", "dspark_cand_parity:%d: %s", line, what);
    ++g_fail;
}

#define CHECK(c)                             \
    do {                                     \
        if (!(c)) fail_msg(#c, __LINE__);    \
    } while (0)

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

double cpu_markov_dot_f64(const uint16_t* w2_row, const float* w1p) {
    double s = 0.0;
    for (int k = 0; k < kRank; ++k) s += (double) bf16_to_f32(w2_row[k]) * (double) w1p[k];
    return s;
}

float host_philox(uint64_t seed, uint64_t counter, uint32_t purpose) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) 0x9E3779B9u * c0;
        const uint64_t p1 = (uint64_t) 0xBB67AE85u * c2;
        const uint32_t n0 = (uint32_t) (p1 >> 32) ^ c1 ^ (uint32_t) r;
        const uint32_t n1 = (uint32_t) p1;
        const uint32_t n2 = (uint32_t) (p0 >> 32) ^ c3 ^ purpose;
        const uint32_t n3 = (uint32_t) p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

struct RefDraw {
    int32_t pick = 0;
    std::vector<int32_t> q_ids;
    std::vector<float> q_p;
};

RefDraw cpu_sample_ref_pairs(const std::vector<std::pair<float, int32_t>>& pairs, int n_vocab,
                             const DsparkDrawMeta& m, int step_i) {
    int k = (m.top_k > 0 && m.top_k < kDsparkQMax) ? (int) m.top_k : kDsparkQMax;
    if (k > n_vocab) k = n_vocab;
    if (k < 1) k = 1;
    std::vector<std::pair<float, int32_t>> items;
    items.reserve(pairs.size());
    for (const auto& p : pairs)
        if (!std::isnan(p.first)) items.push_back(p);
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    const int n_valid = std::min(k, (int) items.size());
    RefDraw out;
    out.q_ids.assign(kDsparkQMax, -1);
    out.q_p.assign(kDsparkQMax, 0.0f);
    if (n_valid == 0) {
        out.pick = 0;
        out.q_ids[0] = 0;
        out.q_p[0] = 1.0f;
        return out;
    }
    if (!(m.temperature > 0.0f)) {
        out.pick = items[0].second;
        out.q_ids[0] = items[0].second;
        out.q_p[0] = 1.0f;
        return out;
    }
    int n_keep = n_valid;
    const float mx = items[0].first;
    if (m.top_p < 1.0f && n_keep > 1) {
        std::vector<double> ex((size_t) n_keep);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            ex[(size_t) i] = std::exp((double) items[(size_t) i].first - (double) mx);
            sum += ex[(size_t) i];
        }
        int cut = n_keep;
        double cum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[(size_t) i] / sum;
            if (cum >= (double) m.top_p) {
                cut = i + 1;
                break;
            }
        }
        const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
        if (cut < mk) cut = std::min(mk, n_keep);
        if (cut < n_keep) n_keep = cut;
    }
    if (m.min_p > 0.0f && n_keep > 1) {
        const float thresh = mx + std::log(m.min_p);
        for (int i = 1; i < n_keep; ++i) {
            if (items[(size_t) i].first < thresh) {
                n_keep = i;
                break;
            }
        }
    }
    const float inv_t = 1.0f / m.temperature;
    std::vector<float> sc((size_t) n_keep);
    for (int i = 0; i < n_keep; ++i)
        sc[(size_t) i] = inv_t != 1.0f ? items[(size_t) i].first * inv_t : items[(size_t) i].first;
    const float smx = sc[0];
    std::vector<double> ex((size_t) n_keep);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        ex[(size_t) i] = std::exp((double) sc[(size_t) i] - (double) smx);
        sum += ex[(size_t) i];
    }
    for (int i = 0; i < n_keep; ++i) {
        ex[(size_t) i] = sum > 0.0 ? ex[(size_t) i] / sum : (i == 0 ? 1.0 : 0.0);
        out.q_ids[(size_t) i] = items[(size_t) i].second;
        out.q_p[(size_t) i] = (float) ex[(size_t) i];
    }
    const float u = host_philox(m.seed, (uint64_t) (m.pos + 1 + step_i), 1u);
    double cum = 0.0;
    int pi = n_keep - 1;
    for (int i = 0; i < n_keep; ++i) {
        cum += ex[(size_t) i];
        if ((double) u < cum) {
            pi = i;
            break;
        }
    }
    out.pick = items[(size_t) pi].second;
    return out;
}

// Parity over normal (< 1024), boundary (== 1024), forced-overflow (> 1024), and empty (== 0) candidate counts
// across greedy, stochastic, mixed batches, width invariance, and all-NaN clamping.
void test_cand_markov_and_sample_parity(std::mt19937& rng, cudaStream_t st) {
    constexpr int V = 129280;
    constexpr int kS = 4;
    constexpr int kN = 5;
    constexpr int kTokStride = kN + 1;
    constexpr int kCap = kDsparkCandCap;

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_w2((size_t) V * kRank);
    for (uint16_t& x : h_w2) x = f32_to_bf16(nd(rng) * 0.1f);
    std::vector<float> h_w1p((size_t) kS * kRank);
    for (float& x : h_w1p) x = nd(rng) * 0.25f;
    std::vector<float> h_logits((size_t) kS * kN * V);
    for (float& x : h_logits) x = nd(rng) * 2.0f;

    // Deliberate ties at step 0, slot 0.
    h_logits[123] = 9.0f;
    h_logits[456] = 9.0f;
    h_logits[789] = 9.0f;

    Dev<uint16_t> d_w2(h_w2);
    Dev<float> d_w1p(h_w1p);
    Dev<float> d_logits(h_logits);
    Dev<float> d_col_full((size_t) kS * V);
    Dev<float> d_col_fb((size_t) kS * V);
    Dev<float> d_cand_col((size_t) kS * kCap);
    Dev<int32_t> d_tok_full((size_t) kS * kTokStride);
    Dev<int32_t> d_tok_cand((size_t) kS * kTokStride);
    Dev<int32_t> d_qids_full((size_t) kS * kN * kDsparkQMax);
    Dev<int32_t> d_qids_cand((size_t) kS * kN * kDsparkQMax);
    Dev<float> d_qp_full((size_t) kS * kN * kDsparkQMax);
    Dev<float> d_qp_cand((size_t) kS * kN * kDsparkQMax);

    void *am_ws_full = nullptr, *am_ws_fb = nullptr, *samp_ws_full = nullptr, *samp_ws_fb = nullptr;
    const size_t am_b = dspark_argmax_batch_workspace_bytes(kS);
    const size_t sw_b = (size_t) kS * dspark_sample_workspace_bytes();
    check(cudaMalloc(&am_ws_full, am_b), "malloc am_ws_full");
    check(cudaMalloc(&am_ws_fb, am_b), "malloc am_ws_fb");
    check(cudaMalloc(&samp_ws_full, sw_b), "malloc samp_ws_full");
    check(cudaMalloc(&samp_ws_fb, sw_b), "malloc samp_ws_fb");
    check(cudaMemset(am_ws_full, 0, am_b), "memset am_ws_full");
    check(cudaMemset(am_ws_fb, 0, am_b), "memset am_ws_fb");

    // Slot 0: 256 candidates (normal), Slot 1: kCap candidates (exact cap),
    // Slot 2: kCap + 476 candidates (forced overflow -> fallback), Slot 3: 0 candidates (empty -> fallback).
    const uint32_t slot_cnts[kS] = {256u, (uint32_t) kCap, (uint32_t) kCap + 476u, 0u};
    std::vector<int32_t> h_cids((size_t) kS * kN * kCap, 0);
    std::vector<float> h_clogs((size_t) kS * kN * kCap, 0.0f);
    std::vector<uint32_t> h_ccnt((size_t) kS * kN, 0u);

    const int step_i = 2;
    for (int s = 0; s < kS; ++s) {
        const int col_idx = s * kN + step_i;
        h_ccnt[(size_t) col_idx] = slot_cnts[s];
        const int stored = (int) std::min<uint32_t>(slot_cnts[s], (uint32_t) kCap);
        std::vector<int32_t> chosen;
        chosen.reserve((size_t) stored);
        if (s == 0) {
            chosen.push_back(789);
            chosen.push_back(123);
            chosen.push_back(456);
        }
        std::unordered_set<int32_t> used(chosen.begin(), chosen.end());
        while ((int) chosen.size() < stored) {
            const int32_t v = (int32_t) (rng() % (uint32_t) V);
            if (used.insert(v).second) chosen.push_back(v);
        }
        std::shuffle(chosen.begin(), chosen.end(), rng);
        for (int k = 0; k < stored; ++k) {
            h_cids[(size_t) col_idx * kCap + (size_t) k] = chosen[(size_t) k];
            h_clogs[(size_t) col_idx * kCap + (size_t) k] =
                h_logits[((size_t) s * kN + (size_t) step_i) * V + (size_t) chosen[(size_t) k]];
        }
    }

    Dev<int32_t> d_cids(h_cids);
    Dev<float> d_clogs(h_clogs);
    Dev<uint32_t> d_ccnt(h_ccnt);

    // 1. Greedy candidate + fallback path vs full-vocab kernel and FP64 CPU reference.
    dspark_markov_bias_batch(d_w2.p, d_w1p.p, d_logits.p, V, kS, kN, step_i, d_col_full.p, st);
    dspark_argmax_batch(d_col_full.p, V, kS, d_tok_full.p, kTokStride, step_i + 1, am_ws_full, st);

    dspark_markov_bias_cands_batch(d_w2.p, d_w1p.p, d_cids.p, d_clogs.p, d_ccnt.p, kCap, kS, kN, step_i, d_cand_col.p,
                                   st);
    dspark_argmax_cands_batch(d_cids.p, d_cand_col.p, d_ccnt.p, kCap, kS, kN, step_i, d_tok_cand.p, kTokStride,
                              step_i + 1, st);
    dspark_markov_bias_fallback_batch(d_w2.p, d_w1p.p, d_logits.p, V, kS, kN, step_i, d_ccnt.p, kCap, d_col_fb.p, st);
    dspark_argmax_fallback_batch(d_col_fb.p, V, kS, kN, step_i, d_ccnt.p, kCap, d_tok_cand.p, kTokStride, step_i + 1,
                                 am_ws_fb, st);
    check(cudaStreamSynchronize(st), "sync greedy");

    const std::vector<float> col_full = d_col_full.down();
    const std::vector<float> cand_col = d_cand_col.down();
    const std::vector<int32_t> tok_full = d_tok_full.down();
    const std::vector<int32_t> tok_cand = d_tok_cand.down();

    double max_abs_cpu = 0.0, max_rel_cpu = 0.0;
    for (int s = 0; s < kS; ++s) {
        const int col_idx = s * kN + step_i;
        if (!dspark_cand_overflowed(slot_cnts[s], kCap)) {
            float bv = -std::numeric_limits<float>::infinity();
            int32_t bi = V;
            for (uint32_t k = 0; k < slot_cnts[s]; ++k) {
                const int32_t id = h_cids[(size_t) col_idx * kCap + k];
                const float got = cand_col[(size_t) s * kCap + k];
                const float ref_k = col_full[(size_t) s * V + (size_t) id];
                // Bitwise equal to full-vocab Markov bias kernel on every candidate.
                uint32_t ga = 0, gb = 0;
                std::memcpy(&ga, &got, 4);
                std::memcpy(&gb, &ref_k, 4);
                CHECK(ga == gb);
                const double logit_d = (double) h_clogs[(size_t) col_idx * kCap + k];
                const double ref_d = logit_d + cpu_markov_dot_f64(&h_w2[(size_t) id * kRank], &h_w1p[(size_t) s * kRank]);
                const double d = std::fabs((double) got - ref_d);
                const double denom = std::max(std::max(std::fabs(ref_d), std::fabs(logit_d)), 1.0);
                max_abs_cpu = std::max(max_abs_cpu, d);
                max_rel_cpu = std::max(max_rel_cpu, d / denom);
                if (got > bv || (got == bv && id < bi)) {
                    bv = got;
                    bi = id;
                }
            }
            CHECK(tok_cand[(size_t) s * kTokStride + step_i + 1] == bi);
        } else {
            // Overflow and empty slots must match full-vocab argmax bit-for-bit.
            CHECK(tok_cand[(size_t) s * kTokStride + step_i + 1] == tok_full[(size_t) s * kTokStride + step_i + 1]);
        }
    }
    CHECK(max_abs_cpu < 1e-5 && max_rel_cpu < 1e-5);

    // 2. Stochastic + mixed greedy sampling parity across normal, cap, overflow, and empty slots.
    std::vector<DsparkDrawMeta> h_meta(kS);
    h_meta[0] = DsparkDrawMeta{100, 12345ull, 32, 1, 0.8f, 0.9f, 0.05f};
    h_meta[1] = DsparkDrawMeta{200, 67890ull, 1, 1, 0.0f, 1.0f, 0.0f};   // greedy slot in stochastic batch
    h_meta[2] = DsparkDrawMeta{300, 11111ull, 64, 2, 0.7f, 0.95f, 0.02f};
    h_meta[3] = DsparkDrawMeta{400, 22222ull, 16, 1, 1.1f, 0.85f, 0.0f};
    Dev<DsparkDrawMeta> d_meta(h_meta);

    dspark_sample_batch(d_col_full.p, V, d_meta.p, step_i, kS, d_tok_full.p, kTokStride, kN, d_qids_full.p, d_qp_full.p,
                        samp_ws_full, st);
    dspark_sample_cands_batch(d_cids.p, d_cand_col.p, d_ccnt.p, kCap, V, d_meta.p, step_i, kS, kN, d_tok_cand.p,
                              kTokStride, kN, d_qids_cand.p, d_qp_cand.p, st);
    dspark_sample_fallback_batch(d_col_fb.p, V, d_meta.p, step_i, kS, kN, d_ccnt.p, kCap, d_tok_cand.p, kTokStride, kN,
                                 d_qids_cand.p, d_qp_cand.p, samp_ws_fb, st);
    check(cudaStreamSynchronize(st), "sync stochastic");

    const std::vector<int32_t> stok_full = d_tok_full.down();
    const std::vector<int32_t> stok_cand = d_tok_cand.down();
    const std::vector<int32_t> qids_full = d_qids_full.down();
    const std::vector<int32_t> qids_cand = d_qids_cand.down();
    const std::vector<float> qp_full = d_qp_full.down();
    const std::vector<float> qp_cand = d_qp_cand.down();

    for (int s = 0; s < kS; ++s) {
        const size_t q_off = ((size_t) s * kN + (size_t) step_i) * kDsparkQMax;
        if (!dspark_cand_overflowed(slot_cnts[s], kCap)) {
            std::vector<std::pair<float, int32_t>> pairs;
            const int col_idx = s * kN + step_i;
            for (uint32_t k = 0; k < slot_cnts[s]; ++k)
                pairs.push_back({cand_col[(size_t) s * kCap + k], h_cids[(size_t) col_idx * kCap + k]});
            const RefDraw ref = cpu_sample_ref_pairs(pairs, V, h_meta[(size_t) s], step_i);
            CHECK(stok_cand[(size_t) s * kTokStride + step_i + 1] == ref.pick);
            for (int q = 0; q < kDsparkQMax; ++q) {
                CHECK(qids_cand[q_off + (size_t) q] == ref.q_ids[(size_t) q]);
                CHECK(std::fabs(qp_cand[q_off + (size_t) q] - ref.q_p[(size_t) q]) <= 1e-6f);
            }
        } else {
            // Overflow and empty slots must match full-vocab dspark_sample_batch bit-for-bit.
            CHECK(stok_cand[(size_t) s * kTokStride + step_i + 1] == stok_full[(size_t) s * kTokStride + step_i + 1]);
            for (int q = 0; q < kDsparkQMax; ++q) {
                CHECK(qids_cand[q_off + (size_t) q] == qids_full[q_off + (size_t) q]);
                uint32_t qa = 0, qb = 0;
                std::memcpy(&qa, &qp_cand[q_off + (size_t) q], 4);
                std::memcpy(&qb, &qp_full[q_off + (size_t) q], 4);
                CHECK(qa == qb);
            }
        }
    }

    // 3. Batch-width invariance: slot 0 run alone (S=1) must match S=4 bit-for-bit.
    Dev<int32_t> d_tok_solo((size_t) kTokStride);
    Dev<int32_t> d_qids_solo((size_t) kN * kDsparkQMax);
    Dev<float> d_qp_solo((size_t) kN * kDsparkQMax);
    dspark_markov_bias_cands_batch(d_w2.p, d_w1p.p, d_cids.p, d_clogs.p, d_ccnt.p, kCap, 1, kN, step_i, d_cand_col.p,
                                   st);
    dspark_sample_cands_batch(d_cids.p, d_cand_col.p, d_ccnt.p, kCap, V, d_meta.p, step_i, 1, kN, d_tok_solo.p,
                              kTokStride, kN, d_qids_solo.p, d_qp_solo.p, st);
    check(cudaStreamSynchronize(st), "sync width invariance");
    const std::vector<int32_t> tok_solo = d_tok_solo.down();
    const std::vector<int32_t> qids_solo = d_qids_solo.down();
    CHECK(tok_solo[(size_t) step_i + 1] == stok_cand[(size_t) step_i + 1]);
    for (int q = 0; q < kDsparkQMax; ++q)
        CHECK(qids_solo[(size_t) step_i * kDsparkQMax + (size_t) q] == qids_cand[(size_t) step_i * kDsparkQMax + (size_t) q]);

    // 4. All-NaN guard in k_argmax_cands_batch: must clamp to 0 instead of 0x7fffffff.
    std::vector<float> h_nans((size_t) kCap, std::numeric_limits<float>::quiet_NaN());
    Dev<float> d_nans(h_nans);
    std::vector<uint32_t> h_cnt1((size_t) kN, 8u);
    Dev<uint32_t> d_cnt1(h_cnt1);
    dspark_argmax_cands_batch(d_cids.p, d_nans.p, d_cnt1.p, kCap, 1, kN, 0, d_tok_solo.p, kTokStride, 1, st);
    check(cudaStreamSynchronize(st), "sync nan guard");
    CHECK(d_tok_solo.down()[1] == 0);

    std::printf("cand_markov_sample_parity: max_abs_cpu=%.2e max_rel_cpu=%.2e\n", max_abs_cpu, max_rel_cpu);

    cudaFree(am_ws_full);
    cudaFree(am_ws_fb);
    cudaFree(samp_ws_full);
    cudaFree(samp_ws_fb);
}

// Verifies q80_vhead and q6k_vhead VheadCandOut emission against cands==nullptr and native_mmvq.
void test_vhead_cand_emission_parity(std::mt19937& rng, cudaStream_t st) {
    constexpr int kIn = 5120;
    constexpr int kOut = 4096;
    constexpr int kCols = 5;
    constexpr int kCap = kDsparkCandCap;

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) kCols * kIn);
    for (float& x : h_x) x = nd(rng);
    Dev<float> d_x(h_x);
    void* d_xq = nullptr;
    check(cudaMalloc(&d_xq, basalt::kernels::native_q8_1_bytes(kIn, kCols)), "malloc xq");
    basalt::kernels::native_quantize_q8_1(d_x.p, d_xq, kIn, kCols, st);

    // Synthetic Q8_0 weights (34 bytes per 32-element block, 160 blocks per row).
    struct Q80Block {
        __half d;
        int8_t qs[32];
    };
    const int bpr_q80 = kIn / 32;
    std::vector<Q80Block> h_q80((size_t) kOut * bpr_q80);
    for (Q80Block& b : h_q80) {
        b.d = __float2half(0.02f * (0.5f + std::fabs(nd(rng))));
        for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t) ((int) (rng() % 255u) - 127);
    }
    Dev<Q80Block> d_q80(h_q80);
    void *d_proxy80 = nullptr, *d_ws80 = nullptr;
    check(cudaMalloc(&d_proxy80, basalt::kernels::q80_vproxy_bytes(kIn, kOut)), "malloc proxy80");
    check(cudaMalloc(&d_ws80, basalt::kernels::q80_vhead_scratch_bytes()), "malloc ws80");
    check(cudaMemset(d_ws80, 0, basalt::kernels::q80_vhead_scratch_bytes()), "memset ws80");
    basalt::kernels::q80_vproxy_pack(d_q80.p, kIn, kOut, d_proxy80, st);

    Dev<float> d_y_plain((size_t) kCols * kOut);
    Dev<float> d_y_cands((size_t) kCols * kOut);
    Dev<float> d_y_exact((size_t) kCols * kOut);
    Dev<int32_t> d_cids((size_t) kCols * kCap);
    Dev<float> d_clogs((size_t) kCols * kCap);
    Dev<uint32_t> d_ccnt((size_t) kCols);

    basalt::kernels::native_mmvq(8, d_q80.p, d_xq, d_y_exact.p, kIn, kOut, kCols, st);
    basalt::kernels::q80_vhead(d_proxy80, d_q80.p, d_xq, d_y_plain.p, kIn, kOut, kCols, d_ws80, st);
    const basalt::kernels::VheadCandOut vc{d_cids.p, d_clogs.p, d_ccnt.p, kCap};
    basalt::kernels::q80_vhead(d_proxy80, d_q80.p, d_xq, d_y_cands.p, kIn, kOut, kCols, d_ws80, st, nullptr, &vc);
    check(cudaStreamSynchronize(st), "sync q80_vhead cands");

    const std::vector<float> y_plain = d_y_plain.down();
    const std::vector<float> y_cands = d_y_cands.down();
    const std::vector<float> y_exact = d_y_exact.down();
    const std::vector<int32_t> cids = d_cids.down();
    const std::vector<float> clogs = d_clogs.down();
    const std::vector<uint32_t> ccnt = d_ccnt.down();

    CHECK(std::memcmp(y_plain.data(), y_cands.data(), y_plain.size() * sizeof(float)) == 0);
    for (int c = 0; c < kCols; ++c) {
        CHECK(ccnt[(size_t) c] > 0u);
        const uint32_t n_check = std::min<uint32_t>(ccnt[(size_t) c], (uint32_t) kCap);
        std::unordered_set<int32_t> seen;
        for (uint32_t k = 0; k < n_check; ++k) {
            const int32_t id = cids[(size_t) c * kCap + k];
            CHECK(id >= 0 && id < kOut);
            CHECK(seen.insert(id).second);
            uint32_t a = 0, b = 0, ex = 0;
            std::memcpy(&a, &clogs[(size_t) c * kCap + k], 4);
            std::memcpy(&b, &y_cands[(size_t) c * kOut + (size_t) id], 4);
            std::memcpy(&ex, &y_exact[(size_t) c * kOut + (size_t) id], 4);
            CHECK(a == b && a == ex);
        }
    }

    // Synthetic Q6_K weights (210 bytes per 256-element block, 20 blocks per row).
    struct Q6KBlock {
        uint8_t ql[128];
        uint8_t qh[64];
        int8_t scales[16];
        __half d;
    };
    const int bpr_q6k = kIn / 256;
    std::vector<Q6KBlock> h_q6k((size_t) kOut * bpr_q6k);
    for (Q6KBlock& b : h_q6k) {
        for (uint8_t& v : b.ql) v = (uint8_t) (rng() & 0xffu);
        for (uint8_t& v : b.qh) v = (uint8_t) (rng() & 0xffu);
        for (int8_t& s : b.scales) s = (int8_t) ((int) (rng() % 31u) - 15);
        b.d = __float2half(0.01f);
    }
    Dev<Q6KBlock> d_q6k(h_q6k);
    void *d_proxy6k = nullptr, *d_ws6k = nullptr;
    check(cudaMalloc(&d_proxy6k, basalt::kernels::q6k_vproxy_bytes(kIn, kOut)), "malloc proxy6k");
    check(cudaMalloc(&d_ws6k, basalt::kernels::q6k_vhead_scratch_bytes()), "malloc ws6k");
    check(cudaMemset(d_ws6k, 0, basalt::kernels::q6k_vhead_scratch_bytes()), "memset ws6k");
    basalt::kernels::q6k_vproxy_pack(d_q6k.p, kIn, kOut, d_proxy6k, st);

    basalt::kernels::native_mmvq(14, d_q6k.p, d_xq, d_y_exact.p, kIn, kOut, kCols, st);
    basalt::kernels::q6k_vhead(d_proxy6k, d_q6k.p, d_xq, d_y_plain.p, kIn, kOut, kCols, d_ws6k, st);
    basalt::kernels::q6k_vhead(d_proxy6k, d_q6k.p, d_xq, d_y_cands.p, kIn, kOut, kCols, d_ws6k, st, nullptr, &vc);
    check(cudaStreamSynchronize(st), "sync q6k_vhead cands");

    const std::vector<float> y6_plain = d_y_plain.down();
    const std::vector<float> y6_cands = d_y_cands.down();
    const std::vector<float> y6_exact = d_y_exact.down();
    const std::vector<int32_t> c6_ids = d_cids.down();
    const std::vector<float> c6_logs = d_clogs.down();
    const std::vector<uint32_t> c6_cnt = d_ccnt.down();

    CHECK(std::memcmp(y6_plain.data(), y6_cands.data(), y6_plain.size() * sizeof(float)) == 0);
    for (int c = 0; c < kCols; ++c) {
        CHECK(c6_cnt[(size_t) c] > 0u);
        const uint32_t n_check = std::min<uint32_t>(c6_cnt[(size_t) c], (uint32_t) kCap);
        std::unordered_set<int32_t> seen;
        for (uint32_t k = 0; k < n_check; ++k) {
            const int32_t id = c6_ids[(size_t) c * kCap + k];
            CHECK(id >= 0 && id < kOut);
            CHECK(seen.insert(id).second);
            uint32_t a = 0, b = 0, ex = 0;
            std::memcpy(&a, &c6_logs[(size_t) c * kCap + k], 4);
            std::memcpy(&b, &y6_cands[(size_t) c * kOut + (size_t) id], 4);
            std::memcpy(&ex, &y6_exact[(size_t) c * kOut + (size_t) id], 4);
            CHECK(a == b && a == ex);
        }
    }

    std::printf("vhead_cand_emission_parity: q80_cnt[0]=%u q6k_cnt[0]=%u ok\n", ccnt[0], c6_cnt[0]);

    cudaFree(d_xq);
    cudaFree(d_proxy80);
    cudaFree(d_ws80);
    cudaFree(d_proxy6k);
    cudaFree(d_ws6k);
}

// Verifies single-launch fused n-step Markov walk (`dspark_markov_walk_cands_batch`) bit-for-bit against the
// unfused per-step launch sequence across solo (S=1), batch (S=4), greedy, stochastic/mixed, mixed overflow/empty
// steps, confidence projections, and CUDA Graph capture + replay.
void test_fused_markov_walk_parity(std::mt19937& rng, cudaStream_t st) {
    constexpr int V = 16384;
    constexpr int kHidden = 5120;
    constexpr int kS = 4;
    constexpr int kN = 5;
    constexpr int kTokStride = kN + 1;
    constexpr int kCap = kDsparkCandCap;

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_w1((size_t) V * kRank);
    std::vector<uint16_t> h_w2((size_t) V * kRank);
    for (uint16_t& x : h_w1) x = f32_to_bf16(nd(rng) * 0.25f);
    for (uint16_t& x : h_w2) x = f32_to_bf16(nd(rng) * 0.1f);
    std::vector<float> h_conf_w((size_t) (kHidden + kRank));
    for (float& x : h_conf_w) x = nd(rng) * 0.02f;
    std::vector<float> h_hcout((size_t) kS * kN * kHidden);
    for (float& x : h_hcout) x = nd(rng) * 0.5f;
    std::vector<float> h_logits((size_t) kS * kN * V);
    for (float& x : h_logits) x = nd(rng) * 2.0f;

    // Candidate counts mix normal (128, 384), exact cap (4096), forced overflow (> 4096), and empty (0) across steps.
    std::vector<int32_t> h_cids((size_t) kS * kN * kCap, 0);
    std::vector<float> h_clogs((size_t) kS * kN * kCap, 0.0f);
    std::vector<uint32_t> h_ccnt((size_t) kS * kN, 0u);
    const uint32_t cnt_pat[kS][kN] = {
        {128u, 256u, (uint32_t) kCap, 64u, 384u},
        {300u, (uint32_t) kCap + 17u, 192u, 0u, 512u},
        {(uint32_t) kCap, 96u, 0u, 256u, (uint32_t) kCap + 5u},
        {0u, 160u, 128u, 320u, 96u},
    };
    for (int s = 0; s < kS; ++s) {
        for (int step_i = 0; step_i < kN; ++step_i) {
            const int col_idx = s * kN + step_i;
            const uint32_t cnt = cnt_pat[s][step_i];
            h_ccnt[(size_t) col_idx] = cnt;
            const int stored = (int) std::min<uint32_t>(cnt, (uint32_t) kCap);
            std::vector<int32_t> chosen;
            chosen.reserve((size_t) stored);
            std::unordered_set<int32_t> used;
            while ((int) chosen.size() < stored) {
                const int32_t v = (int32_t) (rng() % (uint32_t) V);
                if (used.insert(v).second) chosen.push_back(v);
            }
            for (int k = 0; k < stored; ++k) {
                h_cids[(size_t) col_idx * kCap + (size_t) k] = chosen[(size_t) k];
                h_clogs[(size_t) col_idx * kCap + (size_t) k] =
                    h_logits[(size_t) col_idx * V + (size_t) chosen[(size_t) k]];
            }
        }
    }

    std::vector<DsparkDrawMeta> h_meta(kS);
    h_meta[0] = DsparkDrawMeta{100, 12345ull, 32, 1, 0.8f, 0.9f, 0.05f};
    h_meta[1] = DsparkDrawMeta{200, 67890ull, 1, 1, 0.0f, 1.0f, 0.0f};   // greedy slot inside stochastic batch
    h_meta[2] = DsparkDrawMeta{300, 11111ull, 64, 2, 0.7f, 0.95f, 0.02f};
    h_meta[3] = DsparkDrawMeta{400, 22222ull, 16, 1, 1.1f, 0.85f, 0.0f};

    Dev<uint16_t> d_w1(h_w1), d_w2(h_w2);
    Dev<float> d_conf_w(h_conf_w), d_hcout(h_hcout), d_logits(h_logits);
    Dev<int32_t> d_cids(h_cids);
    Dev<float> d_clogs(h_clogs);
    Dev<uint32_t> d_ccnt(h_ccnt);
    Dev<DsparkDrawMeta> d_meta(h_meta);

    Dev<float> d_w1p((size_t) kS * kRank);
    Dev<float> d_cand_col((size_t) kS * kCap);
    Dev<float> d_col_ref((size_t) kS * V), d_col_fused((size_t) kS * V);
    Dev<int32_t> d_tok_ref((size_t) kS * kTokStride), d_tok_fused((size_t) kS * kTokStride);
    Dev<float> d_conf_ref((size_t) kS * kN), d_conf_fused((size_t) kS * kN);
    Dev<int32_t> d_qids_ref((size_t) kS * kN * kDsparkQMax), d_qids_fused((size_t) kS * kN * kDsparkQMax);
    Dev<float> d_qp_ref((size_t) kS * kN * kDsparkQMax), d_qp_fused((size_t) kS * kN * kDsparkQMax);

    void *am_ws = nullptr, *samp_ws = nullptr;
    check(cudaMalloc(&am_ws, dspark_argmax_batch_workspace_bytes(kS)), "walk am_ws");
    check(cudaMalloc(&samp_ws, (size_t) kS * dspark_sample_workspace_bytes()), "walk samp_ws");
    check(cudaMemset(am_ws, 0, dspark_argmax_batch_workspace_bytes(kS)), "walk am_ws zero");

    for (bool stochastic : {false, true}) {
        for (int S : {1, kS}) {
            std::vector<int32_t> init_tok((size_t) kS * kTokStride, -1);
            for (int s = 0; s < S; ++s) init_tok[(size_t) s * kTokStride] = 42 + s * 113;
            check(cudaMemcpy(d_tok_ref.p, init_tok.data(), init_tok.size() * 4, cudaMemcpyHostToDevice), "init ref");
            check(cudaMemcpy(d_tok_fused.p, init_tok.data(), init_tok.size() * 4, cudaMemcpyHostToDevice), "init fused");
            check(cudaMemset(d_conf_ref.p, 0, d_conf_ref.n * 4), "zero conf ref");
            check(cudaMemset(d_conf_fused.p, 0, d_conf_fused.n * 4), "zero conf fused");

            // Reference: original multi-launch per-step loop.
            for (int i = 0; i < kN; ++i) {
                dspark_markov_gather_batch(d_w1.p, d_tok_ref.p, kTokStride, i, S, d_w1p.p, st);
                dspark_conf_batch(d_conf_w.p, d_hcout.p, kN, i, d_w1p.p, kHidden, S, kN, d_conf_ref.p, st);
                dspark_markov_bias_cands_batch(d_w2.p, d_w1p.p, d_cids.p, d_clogs.p, d_ccnt.p, kCap, S, kN, i,
                                               d_cand_col.p, st);
                if (stochastic) {
                    dspark_sample_cands_batch(d_cids.p, d_cand_col.p, d_ccnt.p, kCap, V, d_meta.p, i, S, kN,
                                              d_tok_ref.p, kTokStride, kN, d_qids_ref.p, d_qp_ref.p, st);
                } else {
                    dspark_argmax_cands_batch(d_cids.p, d_cand_col.p, d_ccnt.p, kCap, S, kN, i, d_tok_ref.p, kTokStride,
                                              i + 1, st);
                }
                dspark_markov_bias_fallback_batch(d_w2.p, d_w1p.p, d_logits.p, V, S, kN, i, d_ccnt.p, kCap,
                                                  d_col_ref.p, st);
                if (stochastic) {
                    dspark_sample_fallback_batch(d_col_ref.p, V, d_meta.p, i, S, kN, d_ccnt.p, kCap, d_tok_ref.p,
                                                 kTokStride, kN, d_qids_ref.p, d_qp_ref.p, samp_ws, st);
                } else {
                    dspark_argmax_fallback_batch(d_col_ref.p, V, S, kN, i, d_ccnt.p, kCap, d_tok_ref.p, kTokStride,
                                                 i + 1, am_ws, st);
                }
            }

            // Single-launch fused walk captured inside a CUDA Graph and replayed.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "walk begin capture");
            dspark_markov_walk_cands_batch(d_w1.p, d_w2.p, d_conf_w.p, d_hcout.p, kN, kHidden, d_cids.p, d_clogs.p,
                                           d_ccnt.p, kCap, d_logits.p, V, S, kN, kN, stochastic,
                                           stochastic ? d_meta.p : nullptr, d_tok_fused.p, kTokStride, d_conf_fused.p,
                                           kN, stochastic ? d_qids_fused.p : nullptr,
                                           stochastic ? d_qp_fused.p : nullptr, d_col_fused.p, st);
            check(cudaStreamEndCapture(st, &graph), "walk end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "walk instantiate");
            check(cudaGraphLaunch(exec, st), "walk replay 1");
            check(cudaStreamSynchronize(st), "walk sync");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);

            const std::vector<int32_t> tr = d_tok_ref.down(), tf = d_tok_fused.down();
            const std::vector<float> cr = d_conf_ref.down(), cf = d_conf_fused.down();
            for (int s = 0; s < S; ++s) {
                for (int i = 0; i < kN; ++i) {
                    CHECK(tr[(size_t) s * kTokStride + i + 1] == tf[(size_t) s * kTokStride + i + 1]);
                    uint32_t ca = 0, cb = 0;
                    std::memcpy(&ca, &cr[(size_t) s * kN + i], 4);
                    std::memcpy(&cb, &cf[(size_t) s * kN + i], 4);
                    CHECK(ca == cb);
                }
            }
            if (stochastic) {
                const std::vector<int32_t> qr = d_qids_ref.down(), qf = d_qids_fused.down();
                const std::vector<float> pr = d_qp_ref.down(), pf = d_qp_fused.down();
                for (int s = 0; s < S; ++s) {
                    for (int i = 0; i < kN; ++i) {
                        const size_t q0 = ((size_t) s * kN + i) * kDsparkQMax;
                        for (int q = 0; q < kDsparkQMax; ++q) {
                            CHECK(qr[q0 + q] == qf[q0 + q]);
                            uint32_t pa = 0, pb = 0;
                            std::memcpy(&pa, &pr[q0 + q], 4);
                            std::memcpy(&pb, &pf[q0 + q], 4);
                            CHECK(pa == pb);
                        }
                    }
                }
            }
        }
    }
    std::printf("fused_markov_walk_parity: greedy+stochastic solo+batch+graph+overflow ok\n");
    cudaFree(am_ws);
    cudaFree(samp_ws);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("ds41_dspark_cand_parity: skipped (no CUDA device)\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(2026);
    test_cand_markov_and_sample_parity(rng, st);
    test_vhead_cand_emission_parity(rng, st);
    test_fused_markov_walk_parity(rng, st);
    check(cudaStreamDestroy(st), "cudaStreamDestroy");
    if (g_fail) return 1;
    std::printf("ds41_dspark_cand_parity: ok\n");
    return 0;
}
