// src/models/deepseek41/vhead_policy_test.cpp - CPU unit test for Q6_K/Q8_0 verify-head dispatch guards, proxy
// sizing, VRAM gating, and lazy exact fallback.
#include "models/deepseek41/vhead_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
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

// Minimal deterministic stand-in for a head forward + lazy exact recompute, toggling proxy on vs off.
struct MockHeadSession {
    int n_vocab = 64;
    int n_embd = 8;
    int top_cand = 8;
    bool proxy_on = true;
    std::vector<float> W;   // [n_vocab][n_embd]
    std::vector<float> logits;
    std::vector<float> saved_x;
    VheadLazyState state;
    int exact_recomputes = 0;
    bool fail_recompute = false;

    void init() {
        W.resize((size_t) n_vocab * (size_t) n_embd);
        for (int v = 0; v < n_vocab; ++v)
            for (int k = 0; k < n_embd; ++k)
                W[(size_t) v * (size_t) n_embd + (size_t) k] = std::sin((float) (v * 13 + k * 7 + 1)) * 0.25f;
    }

    void compute_exact_rows(const std::vector<float>& x, int T, std::vector<float>& out) const {
        out.assign((size_t) T * (size_t) n_vocab, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < n_vocab; ++v) {
                float s = 0.0f;
                for (int k = 0; k < n_embd; ++k)
                    s += W[(size_t) v * (size_t) n_embd + (size_t) k] * x[(size_t) t * (size_t) n_embd + (size_t) k];
                out[(size_t) t * (size_t) n_vocab + (size_t) v] = s;
            }
        }
    }

    void run_head(const std::vector<float>& x, int T, const VheadEligibility& req) {
        VheadEligibility e = req;
        e.has_proxy = proxy_on;
        saved_x = x;
        if (vhead_eligible(e)) {
            // Two-stage verify head mock: exact scores on top_cand rows, -1e9 sentinel on pruned non-candidates
            // (real q6k_vhead leaves approximate 2-bit proxy scores on non-candidates; -1e9 exercises lazy recompute).
            std::vector<float> exact;
            compute_exact_rows(x, T, exact);
            logits.assign((size_t) T * (size_t) n_vocab, -1e9f);
            std::vector<int> idx((size_t) n_vocab);
            std::iota(idx.begin(), idx.end(), 0);
            for (int t = 0; t < T; ++t) {
                const float* row = exact.data() + (size_t) t * (size_t) n_vocab;
                std::partial_sort(idx.begin(), idx.begin() + top_cand, idx.end(),
                                  [&](int a, int b) { return row[a] > row[b]; });
                for (int c = 0; c < top_cand; ++c)
                    logits[(size_t) t * (size_t) n_vocab + (size_t) idx[(size_t) c]] = row[idx[(size_t) c]];
            }
            state.record(true, T);
        } else {
            compute_exact_rows(x, T, logits);
            state.record(false, T);
        }
    }

    bool ensure_exact(std::string& err) {
        return state.ensure_exact(
            [&](int n_rows, std::string& e) {
                if (fail_recompute) {
                    e = "simulated recompute error";
                    return false;
                }
                ++exact_recomputes;
                compute_exact_rows(saved_x, n_rows, logits);
                return true;
            },
            err);
    }

    bool resample_row(int row, int& pick, std::string& err) {
        if (!ensure_exact(err)) return false;
        const float* r = logits.data() + (size_t) row * (size_t) n_vocab;
        pick = (int) (std::max_element(r, r + n_vocab) - r);
        return true;
    }

    bool row_logprobs(int row, std::vector<float>& out, std::string& err) {
        if (!ensure_exact(err)) return false;
        const float* r = logits.data() + (size_t) row * (size_t) n_vocab;
        out.assign(r, r + n_vocab);
        return true;
    }

    bool copy_logits(int row, std::vector<float>& out, std::string& err) {
        if (!ensure_exact(err)) return false;
        const float* r = logits.data() + (size_t) row * (size_t) n_vocab;
        out.assign(r, r + n_vocab);
        return true;
    }
};

}  // namespace

int main() {
    // 1. Dispatch eligibility guards (vhead_eligible)
    {
        VheadEligibility base;
        base.has_proxy = true;
        base.has_ws = true;
        base.has_q8 = true;
        base.shape_supported = true;
        base.draw_kernel = true;
        base.greedy = true;
        CHECK(vhead_eligible(base));

        // Missing resources or unsupported shape disable vhead cleanly
        for (int k = 0; k < 5; ++k) {
            VheadEligibility e = base;
            if (k == 0) e.want_logits = true;
            if (k == 1) e.has_proxy = false;
            if (k == 2) e.has_ws = false;
            if (k == 3) e.has_q8 = false;
            if (k == 4) e.shape_supported = false;
            CHECK(!vhead_eligible(e));
        }

        // Logit bias and active penalties disable vhead; non-draw-kernel path remains eligible
        {
            VheadEligibility e = base;
            e.bias_on = true;
            CHECK(!vhead_eligible(e));
            e.draw_kernel = false;
            CHECK(vhead_eligible(e));
        }
        {
            VheadEligibility e = base;
            e.has_penalties = true;
            CHECK(!vhead_eligible(e));
        }

        // Stochastic sampling: narrow top_k (<= 64) eligible, wide top_k ineligible
        {
            VheadEligibility e = base;
            e.greedy = false;
            e.narrow_top_k = true;
            CHECK(vhead_eligible(e));
            e.narrow_top_k = false;
            CHECK(!vhead_eligible(e));
        }
    }

    // 2. Batch dispatch guards (vhead_batch_eligible)
    {
        const VheadBatchSlot all_ok[3] = {{2, true}, {0, false}, {4, true}};
        CHECK(vhead_batch_eligible(true, true, true, true, all_ok, 3));
        CHECK(!vhead_batch_eligible(false, true, true, true, all_ok, 3));
        CHECK(!vhead_batch_eligible(true, false, true, true, all_ok, 3));
        CHECK(!vhead_batch_eligible(true, true, false, true, all_ok, 3));
        CHECK(!vhead_batch_eligible(true, true, true, false, all_ok, 3));

        const VheadBatchSlot one_bad[3] = {{2, true}, {1, false}, {4, true}};
        CHECK(!vhead_batch_eligible(true, true, true, true, one_bad, 3));

        // Zero-copy batch_take guard: skip blogits_->logits_ copy only when vhead saved head_q8_ and !want_logits
        CHECK(vhead_can_skip_batch_take_copy(/*batch_head_approx=*/true, /*has_head_q8=*/true,
                                             /*has_lead_q8=*/true, /*want_logits=*/false));
        CHECK(!vhead_can_skip_batch_take_copy(false, true, true, false));
        CHECK(!vhead_can_skip_batch_take_copy(true, false, true, false));
        CHECK(!vhead_can_skip_batch_take_copy(true, true, false, false));
        CHECK(!vhead_can_skip_batch_take_copy(true, true, true, true));
    }

    // 3. Proxy ON vs OFF parity and lazy exact fallback across resample_row / row_logprobs / copy_logits
    {
        constexpr int T = 4;
        MockHeadSession on, off;
        on.init();
        off.init();
        on.proxy_on = true;
        off.proxy_on = false;

        std::vector<float> x((size_t) T * (size_t) on.n_embd);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos((float) (i * 5 + 3));

        VheadEligibility req;
        req.has_ws = true;
        req.has_q8 = true;
        req.shape_supported = true;
        req.draw_kernel = true;
        req.greedy = true;

        // (a) copy_logits guard promotes approximate rows to bitwise-exact rows once (idempotent afterwards)
        on.run_head(x, T, req);
        off.run_head(x, T, req);
        CHECK(on.state.approx && !off.state.approx);
        CHECK(on.logits != off.logits);   // non-candidate rows are sentinel -1e9 before fallback
        std::string err;
        std::vector<float> row_on, row_off;
        CHECK(on.copy_logits(2, row_on, err) && off.copy_logits(2, row_off, err));
        CHECK(row_on == row_off);
        CHECK(!on.state.approx && on.exact_recomputes == 1 && off.exact_recomputes == 0);
        // Second guard call does not recompute again
        CHECK(on.row_logprobs(3, row_on, err) && off.row_logprobs(3, row_off, err));
        CHECK(row_on == row_off && on.exact_recomputes == 1);

        // (b) resample_row guard triggers exact recompute and matches proxy-off pick
        on.run_head(x, T, req);
        CHECK(on.state.approx);
        int pick_on = -1, pick_off = -1;
        CHECK(on.resample_row(1, pick_on, err) && off.resample_row(1, pick_off, err));
        CHECK(pick_on == pick_off && !on.state.approx && on.exact_recomputes == 2);

        // (c) row_logprobs guard triggers exact recompute and matches proxy-off row
        on.run_head(x, T, req);
        CHECK(on.state.approx);
        CHECK(on.row_logprobs(0, row_on, err) && off.row_logprobs(0, row_off, err));
        CHECK(row_on == row_off && !on.state.approx && on.exact_recomputes == 3);

        // (d) Error handling: rows <= 0 or recompute failure leaves approx intact and returns false
        on.run_head(x, T, req);
        on.fail_recompute = true;
        err.clear();
        CHECK(!on.copy_logits(0, row_on, err) && !err.empty() && on.state.approx);
        on.fail_recompute = false;
        VheadLazyState bad;
        bad.record(true, 0);
        err.clear();
        CHECK(!bad.ensure_exact([](int, std::string&) { return true; }, err) && !err.empty());
    }

    // 4. Supported head types, pre-allocation headroom gating (vhead_prealloc_fits), and post-tier fallback
    //    (vhead_proxy_fits)
    {
        // Supported output.weight GGML types (Q6_K=14, Q8_0=8)
        CHECK(vhead_type_supported(14));   // Q6_K
        CHECK(vhead_type_supported(8));    // Q8_0
        CHECK(!vhead_type_supported(30));  // BF16
        CHECK(!vhead_type_supported(13));  // Q5_K

        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t kGiB = 1ull << 30;
        // 5120 x 129280 proxy (206,848,000 B = 197.27 MiB) + main ws (256 KiB) + DSpark ws (256 KiB) + 8 sessions
        constexpr uint64_t kNeed5120 = 206848000ull + 512ull * 1024ull + 8ull * 20480ull;

        // 4a. Pre-allocation gate (vhead_prealloc_fits): enables on large partial-residency GPUs (<= 2% expert VRAM),
        //     stays off on tight 24 GiB cards and when explicit_tier_cap is set.
        {
            // Local 3x48 GiB A6000 Stage 2: ~35 GiB expert VRAM (~0.56% cost) -> fits
            VheadPreallocBudget local3x;
            local3x.has_vhead_head = true;
            local3x.explicit_tier_cap = false;
            local3x.free_floor = 1 * kGiB;
            local3x.homes_reserve = 3 * kGiB;
            local3x.free_bytes = local3x.free_floor + local3x.homes_reserve + 35 * kGiB;
            local3x.need_bytes = kNeed5120;
            CHECK(vhead_prealloc_fits(local3x));

            // Nebius 1x96 GiB RTX PRO 6000: ~75 GiB expert VRAM (~0.26% cost) -> fits
            VheadPreallocBudget nebius1x = local3x;
            nebius1x.free_bytes = nebius1x.free_floor + nebius1x.homes_reserve + 75 * kGiB;
            CHECK(vhead_prealloc_fits(nebius1x));

            // Tight 24 GiB single GPU: ~8 GiB expert VRAM (< 50 * 198 MiB = 9.67 GiB) -> off (0 displaced slots)
            VheadPreallocBudget tight24 = local3x;
            tight24.free_bytes = tight24.free_floor + tight24.homes_reserve + 8 * kGiB;
            CHECK(!vhead_prealloc_fits(tight24));

            // Explicit tier cap (--expert-cache / --diag-tier-vram) -> defers to post-tier check
            VheadPreallocBudget capped = local3x;
            capped.explicit_tier_cap = true;
            CHECK(!vhead_prealloc_fits(capped));

            // Exact 50x boundary: 50 * need fits, 50 * need - 1 does not
            VheadPreallocBudget edge = local3x;
            edge.need_bytes = 200 * kMiB;
            edge.free_bytes = edge.free_floor + edge.homes_reserve + 50 * edge.need_bytes;
            CHECK(vhead_prealloc_fits(edge));
            edge.free_bytes -= 1;
            CHECK(!vhead_prealloc_fits(edge));

            // Underflow & guard checks: !has_vhead_head, need_bytes == 0, free <= floor, above_floor <= homes_reserve
            VheadPreallocBudget bad = local3x;
            bad.has_vhead_head = false;
            CHECK(!vhead_prealloc_fits(bad));
            bad = local3x;
            bad.need_bytes = 0;
            CHECK(!vhead_prealloc_fits(bad));
            bad = local3x;
            bad.free_bytes = bad.free_floor;
            CHECK(!vhead_prealloc_fits(bad));
            bad = local3x;
            bad.free_bytes = bad.free_floor + bad.homes_reserve;
            CHECK(!vhead_prealloc_fits(bad));
            bad = local3x;
            bad.need_bytes = UINT64_MAX;
            CHECK(!vhead_prealloc_fits(bad));
        }

        // 4b. Post-tier fallback gate (vhead_proxy_fits): zero displaced expert slots
        VheadProxyBudget b;
        b.has_vhead_head = true;
        b.all_experts_on_gpu = true;
        b.free_bytes = 670 * kMiB;
        b.free_floor = 0;
        b.headroom_bytes = 256 * kMiB;
        b.proxy_bytes = kNeed5120;
        CHECK(vhead_proxy_fits(b));

        // Non-Q6_K/Q8_0 head or zero proxy bytes -> off
        {
            VheadProxyBudget t = b;
            t.has_vhead_head = false;
            CHECK(!vhead_proxy_fits(t));
            t = b;
            t.proxy_bytes = 0;
            CHECK(!vhead_proxy_fits(t));
        }
        // Tight / partial-resident auto-sized card -> post-tier check stays off
        {
            VheadProxyBudget t = b;
            t.all_experts_on_gpu = false;
            t.explicit_tier_cap = false;
            t.free_bytes = 2048 * kMiB;
            CHECK(!vhead_proxy_fits(t));
        }
        // Full-resident card with insufficient headroom above free_floor -> off
        {
            VheadProxyBudget t = b;
            t.proxy_bytes = 198 * kMiB;
            t.free_bytes = 450 * kMiB;   // < 256 + 198 = 454 MiB
            CHECK(!vhead_proxy_fits(t));
            t.free_bytes = 454 * kMiB;   // exact boundary -> fits
            CHECK(vhead_proxy_fits(t));
        }
        // Underflow protection when free_bytes < free_floor
        {
            VheadProxyBudget t = b;
            t.free_floor = 1024 * kMiB;
            t.free_bytes = 900 * kMiB;
            CHECK(!vhead_proxy_fits(t));
        }
        // Explicit tier cap (--expert-cache / --diag-tier-vram) enables only when full headroom + proxy fit
        {
            VheadProxyBudget t = b;
            t.proxy_bytes = 198 * kMiB;
            t.all_experts_on_gpu = false;
            t.explicit_tier_cap = true;
            t.headroom_bytes = 512 * kMiB;
            t.free_bytes = 700 * kMiB;
            CHECK(!vhead_proxy_fits(t));
            t.free_bytes = 710 * kMiB;   // 512 + 198
            CHECK(vhead_proxy_fits(t));
        }
    }

    if (g_fail) return 1;
    std::printf("ds41_vhead_policy_test: ok\n");
    return 0;
}
