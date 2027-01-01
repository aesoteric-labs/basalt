// tests/kernels/sampler_batch_policy_test.cpp - CPU unit tests for batched sampler eligibility and per-row drawn-draft
// slicing (`sampler_rows_batchable`, `sampler_slice_drawn_row`).
#include "basalt/kernels/sampler.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

using basalt::kernels::SamplerParams;
using basalt::kernels::sampler_rows_batchable;
using basalt::kernels::sampler_slice_drawn_row;

namespace {

int failures = 0;
int checks = 0;

void check(bool cond, const char* msg) {
    ++checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

}  // namespace

int main() {
    int dummy_drafts[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    int dummy_q_ids[8 * 4] = {};
    float dummy_q_p[8 * 4] = {};
    float dummy_alpha[8] = {};
    float dummy_bias[4] = {};
    uint32_t dummy_mask[1] = {1};
    int dummy_top_ids[4] = {};
    int32_t dummy_row_offsets[4] = {0, 1, 2, 3};

    // 1. Plain sampled rows (n_drawn == 0) are batchable.
    {
        SamplerParams p{};
        p.top_k = 40;
        p.top_p = 0.95f;
        p.min_p = 0.05f;
        p.temperature = 0.7f;
        check(sampler_rows_batchable(p), "plain sampled params are batchable");
        p.draw_drafts = true;
        check(sampler_rows_batchable(p), "draw_drafts flag with n_drawn == 0 is batchable");
    }

    // 2. Speculative sampled rows (n_drawn > 0) are batchable iff drawn pointers & q_n are well-formed.
    {
        SamplerParams p{};
        p.top_k = 64;
        p.temperature = 0.8f;
        p.draw_drafts = true;
        p.n_drawn = 3;
        p.q_n = 4;
        p.drafts = dummy_drafts;
        p.q_ids = dummy_q_ids;
        p.q_p = dummy_q_p;
        p.drawn_alpha = dummy_alpha;
        check(sampler_rows_batchable(p), "well-formed drawn drafts with alpha are batchable");

        SamplerParams no_alpha = p;
        no_alpha.drawn_alpha = nullptr;
        check(sampler_rows_batchable(no_alpha), "well-formed drawn drafts without alpha are batchable");

        SamplerParams bad = p;
        bad.drafts = nullptr;
        check(!sampler_rows_batchable(bad), "n_drawn > 0 without drafts pointer is rejected");
        bad = p;
        bad.q_ids = nullptr;
        check(!sampler_rows_batchable(bad), "n_drawn > 0 without q_ids pointer is rejected");
        bad = p;
        bad.q_p = nullptr;
        check(!sampler_rows_batchable(bad), "n_drawn > 0 without q_p pointer is rejected");
        bad = p;
        bad.q_n = 0;
        check(!sampler_rows_batchable(bad), "n_drawn > 0 with q_n == 0 is rejected");
        bad = p;
        bad.n_drawn = -1;
        check(!sampler_rows_batchable(bad), "negative n_drawn is rejected");
    }

    // 3. Disqualifying sampler features remain rejected.
    {
        SamplerParams base{};
        base.temperature = 0.7f;
        auto reject = [&](auto mutate, const char* msg) {
            SamplerParams p = base;
            mutate(p);
            check(!sampler_rows_batchable(p), msg);
        };
        reject([](SamplerParams& p) { p.greedy = true; }, "greedy rejected");
        reject([](SamplerParams& p) { p.temperature = 0.0f; }, "zero temperature rejected");
        reject([](SamplerParams& p) { p.penalty_last_n = 64; }, "penalties rejected");
        reject([](SamplerParams& p) { p.think_temperature = 0.6f; }, "thinking phase rejected");
        reject([&](SamplerParams& p) { p.logit_bias = dummy_bias; }, "logit_bias rejected");
        reject([&](SamplerParams& p) { p.allow_mask = dummy_mask; }, "allow_mask rejected");
        reject([&](SamplerParams& p) { p.top_ids = dummy_top_ids; }, "top_ids rejected");
        reject([](SamplerParams& p) { p.n_top = 4; }, "n_top rejected");
        reject([](SamplerParams& p) { p.xtc_prob = 0.2f; }, "xtc rejected");
        reject([&](SamplerParams& p) { p.row_offsets = dummy_row_offsets; }, "row_offsets rejected");
    }

    // 4. Per-row slicing across a multi-segment mixed batch (speculative + plain + speculative).
    {
        struct Seg {
            SamplerParams base;
            int rows;
        };
        SamplerParams s0{};
        s0.seed = 111;
        s0.counter = 1000;
        s0.top_k = 32;
        s0.temperature = 0.7f;
        s0.draw_drafts = true;
        s0.n_drawn = 3;
        s0.q_n = 4;
        s0.drafts = dummy_drafts;
        s0.q_ids = dummy_q_ids;
        s0.q_p = dummy_q_p;
        s0.drawn_alpha = dummy_alpha;

        SamplerParams s1{};
        s1.seed = 222;
        s1.counter = 2000;
        s1.top_k = 64;
        s1.temperature = 1.0f;

        SamplerParams s2 = s0;
        s2.seed = 333;
        s2.counter = 3000;
        s2.n_drawn = 2;
        s2.drawn_alpha = nullptr;

        std::vector<Seg> segs = {{s0, 4}, {s1, 1}, {s2, 3}};
        std::vector<SamplerParams> packed(8);
        int row0 = 0;
        int drawn_off = 0;
        for (const Seg& sg : segs) {
            check(sampler_rows_batchable(sg.base), "mixed batch segment is batchable");
            const int nd = sg.rows > 1 ? sg.base.n_drawn : 0;
            for (int j = 0; j < sg.rows; ++j) {
                if (j < nd) {
                    const int d_idx = drawn_off + j;
                    sampler_slice_drawn_row(packed[(size_t) (row0 + j)], sg.base, j, sg.rows, dummy_drafts + d_idx,
                                            dummy_q_ids + (size_t) d_idx * 4, dummy_q_p + (size_t) d_idx * 4,
                                            sg.base.drawn_alpha ? dummy_alpha + d_idx : nullptr);
                } else {
                    sampler_slice_drawn_row(packed[(size_t) (row0 + j)], sg.base, j, sg.rows, nullptr, nullptr, nullptr,
                                            nullptr);
                }
            }
            drawn_off += nd;
            row0 += sg.rows;
        }
        check(drawn_off == 5 && row0 == 8, "total packed rows and drawn rows match");

        // Segment 0: rows 0..2 drawn with counters 1000..1002 and distinct device pointers, row 3 bonus plain.
        for (int j = 0; j < 3; ++j) {
            const SamplerParams& r = packed[(size_t) j];
            check(r.seed == 111 && r.counter == 1000ull + (uint64_t) j && !r.draw_drafts && r.n_drawn == 1 &&
                      r.q_n == 4 && r.drafts == dummy_drafts + j && r.q_ids == dummy_q_ids + (size_t) j * 4 &&
                      r.q_p == dummy_q_p + (size_t) j * 4 && r.drawn_alpha == dummy_alpha + j,
                  "segment 0 draft row binds exact counter and single drawn draft");
        }
        {
            const SamplerParams& bonus = packed[3];
            check(bonus.seed == 111 && bonus.counter == 1003ull && bonus.n_drawn == 0 && bonus.q_n == 0 &&
                      bonus.drafts == nullptr && bonus.q_ids == nullptr && bonus.q_p == nullptr &&
                      bonus.drawn_alpha == nullptr,
                  "segment 0 bonus row clears drawn-draft fields");
        }
        // Segment 1: single plain row at index 4.
        {
            const SamplerParams& r = packed[4];
            check(r.seed == 222 && r.counter == 2000ull && r.n_drawn == 0 && r.drafts == nullptr,
                  "segment 1 single plain row has exact counter and no drawn draft");
        }
        // Segment 2: rows 5..6 drawn (drawn_off 3..4) with null alpha, row 7 bonus plain.
        for (int j = 0; j < 2; ++j) {
            const SamplerParams& r = packed[(size_t) (5 + j)];
            const int d_idx = 3 + j;
            check(r.seed == 333 && r.counter == 3000ull + (uint64_t) j && r.n_drawn == 1 && r.q_n == 4 &&
                      r.drafts == dummy_drafts + d_idx && r.q_ids == dummy_q_ids + (size_t) d_idx * 4 &&
                      r.q_p == dummy_q_p + (size_t) d_idx * 4 && r.drawn_alpha == nullptr,
                  "segment 2 draft row preserves null alpha and exact packed offsets");
        }
        check(packed[7].seed == 333 && packed[7].counter == 3002ull && packed[7].n_drawn == 0 &&
                  packed[7].drafts == nullptr,
              "segment 2 bonus row clears drawn-draft fields");

        // Defensive check: single-row window clears drawn drafts even if base.n_drawn > 0.
        SamplerParams single{};
        sampler_slice_drawn_row(single, s0, 0, 1, dummy_drafts, dummy_q_ids, dummy_q_p, dummy_alpha);
        check(single.n_drawn == 0 && single.drafts == nullptr && single.drawn_alpha == nullptr,
              "single-row window never binds drawn drafts");
    }

    std::printf("sampler_batch_policy_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
