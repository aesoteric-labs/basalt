// src/models/deepseek41/vhead_policy_test.cpp - CPU unit test for Q6_K/Q8_0 verify-head dispatch guards, proxy
// sizing, VRAM gating, and lazy exact fallback.
#include "models/deepseek41/vhead_policy.hpp"
#include "basalt/kernels/vhead_cert.hpp"
#include "basalt/models/deepseek41/dense_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;
namespace bk = basalt::kernels;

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

        // Stochastic sampling: narrow top_k (<= 64) eligible, certified full-vocab top_p / min_p eligible,
        // wide uncertified top_k or extra list filters / allow_mask ineligible.
        {
            VheadEligibility e = base;
            e.greedy = false;
            e.narrow_top_k = true;
            CHECK(vhead_eligible(e));
            e.narrow_top_k = false;
            CHECK(!vhead_eligible(e));

            e.cert_top_p = true;
            CHECK(vhead_eligible(e));
            e.has_extra_filters = true;
            CHECK(!vhead_eligible(e));
            e.has_extra_filters = false;
            e.has_allow_mask = true;
            CHECK(!vhead_eligible(e));
            e.has_allow_mask = false;
            e.bias_on = true;
            CHECK(!vhead_eligible(e));
            e.bias_on = false;
            e.has_penalties = true;
            CHECK(!vhead_eligible(e));
        }

        // Q8_0 dense Tensor Core dispatch policy across all DeepSeek-V4.1 projection shapes and widths
        {
            // n_in % 512 == 0 (attn_kv 5120->512, attn_q_a 5120->1280, wo_b 8192->5120, shexp gate/up 5120->2304)
            CHECK(ds41_dense_plan(8, 5120, 1280, 1, true, true) == Ds41DenseOp::DenseTc);
            CHECK(ds41_dense_plan(8, 5120, 1280, 48, true, true) == Ds41DenseOp::DenseTc);
            CHECK(ds41_dense_plan(8, 8192, 5120, 8, true, true) == Ds41DenseOp::DenseTc);
            // n_in % 256 == 0, n_in % 512 != 0 (attn_q_b 1280->32768, shexp down 2304->5120) -> dense_sk_q8(split1)
            CHECK(ds41_dense_plan(8, 1280, 32768, 1, true, false) == Ds41DenseOp::DenseSkQ8Split1);
            CHECK(ds41_dense_plan(8, 2304, 5120, 48, true, false) == Ds41DenseOp::DenseSkQ8Split1);
            // No int8 tensor cores (has_sk_q8 == false) or non-Q8_0 (Q6_K=14, MXFP8=46) -> native_mmvq
            CHECK(ds41_dense_plan(8, 5120, 1280, 8, false, true) == Ds41DenseOp::NativeMmvq);
            CHECK(ds41_dense_plan(14, 5120, 1280, 8, true, true) == Ds41DenseOp::NativeMmvq);
            CHECK(ds41_dense_plan(46, 5120, 1280, 8, true, true) == Ds41DenseOp::NativeMmvq);
            // Paired projections (ffn_gate_shexp + ffn_up_shexp, attn_q_a + attn_kv)
            CHECK(ds41_dense_pair_plan(46, 46, 5120, 2304, 2304, 8, false, false, false) == Ds41DensePairOp::Mxfp8Pair);
            CHECK(ds41_dense_pair_plan(46, 46, 5120, 1280, 512, 8, false, false, false) == Ds41DensePairOp::Separate);
            // Narrow Q8_0 (T <= 8): uses DenseTcPair only when smem fits (has_tc_pair), else Separate (dense_tc x2)
            CHECK(ds41_dense_pair_plan(8, 8, 5120, 2304, 2304, 8, /*has_tc_pair=*/false, true, true) ==
                  Ds41DensePairOp::Separate);
            CHECK(ds41_dense_pair_plan(8, 8, 2048, 1024, 1024, 8, /*has_tc_pair=*/true, true, true) ==
                  Ds41DensePairOp::DenseTcPair);
            // Wide Q8_0 (T > 8): fuses into DenseSkQ8Pair whenever both share the same dense_tc layout tree
            CHECK(ds41_dense_pair_plan(8, 8, 5120, 2304, 2304, 16, false, true, true) ==
                  Ds41DensePairOp::DenseSkQ8Pair);
            CHECK(ds41_dense_pair_plan(8, 8, 5120, 1280, 512, 32, false, true, true) ==
                  Ds41DensePairOp::DenseSkQ8Pair);
            CHECK(ds41_dense_pair_plan(8, 8, 5120, 1280, 512, 32, false, true, false) == Ds41DensePairOp::Separate);
            CHECK(ds41_dense_pair_plan(8, 8, 2304, 1024, 1024, 16, false, true, false) ==
                  Ds41DensePairOp::DenseSkQ8Pair);

            // dense_sk_q8 SM occupancy dispatch policy (high-SM devices vs smaller SM counts)
            using basalt::kernels::DenseSkQ8Config;
            using basalt::kernels::dense_sk_q8_cta_count;
            using basalt::kernels::dense_sk_q8_pick_config;
            using basalt::kernels::dense_tc_uses_sk_q8;
            // High-SM device (188 SMs): wo_b (5120), sh_down (5120), and sh_gate+sh_up (2304+2304) double CTAs via BM=32
            CHECK(dense_sk_q8_pick_config(5120, 0, 24, 188) == DenseSkQ8Config::M32N32);
            CHECK(dense_sk_q8_cta_count(5120, 0, 24, DenseSkQ8Config::M32N32) == 160);
            CHECK(dense_sk_q8_pick_config(5120, 0, 12, 188) == DenseSkQ8Config::M32N16);
            CHECK(dense_sk_q8_cta_count(5120, 0, 12, DenseSkQ8Config::M32N16) == 160);
            CHECK(dense_sk_q8_pick_config(5120, 0, 16, 188) == DenseSkQ8Config::M32N16);
            CHECK(dense_sk_q8_pick_config(2304, 2304, 24, 188) == DenseSkQ8Config::M32N32);
            CHECK(dense_sk_q8_cta_count(2304, 2304, 24, DenseSkQ8Config::M32N32) == 144);
            CHECK(dense_sk_q8_pick_config(2304, 2304, 12, 188) == DenseSkQ8Config::M32N16);
            CHECK(dense_sk_q8_cta_count(2304, 2304, 12, DenseSkQ8Config::M32N16) == 144);
            // Already SM-saturated shapes (attn_q_b 32768 -> 512 CTAs >= 188) and wide ncols > 32 stay on BM=64
            CHECK(dense_sk_q8_pick_config(32768, 0, 24, 188) == DenseSkQ8Config::M64N32);
            CHECK(dense_sk_q8_cta_count(32768, 0, 24, DenseSkQ8Config::M64N32) == 512);
            CHECK(dense_sk_q8_pick_config(5120, 0, 48, 188) == DenseSkQ8Config::M64N64);
            // Smaller SM counts (84 SMs) stay on M64N32 for rows >= 4096, ncols <= 32
            CHECK(dense_sk_q8_pick_config(5120, 0, 24, 84) == DenseSkQ8Config::M64N32);
            CHECK(dense_sk_q8_pick_config(2304, 2304, 16, 84) == DenseSkQ8Config::M64N32);
            // Small row counts (< 4096) keep M16N32 for ncols <= 32 and M32N32 for ncols > 32
            CHECK(dense_sk_q8_pick_config(1280, 0, 16, 188) == DenseSkQ8Config::M16N32);
            CHECK(dense_sk_q8_pick_config(1280, 0, 48, 188) == DenseSkQ8Config::M32N32);
            // Single-pass dense_tc promotion for all Q8_0 wide widths (including ncols = 9..16)
            CHECK(!dense_tc_uses_sk_q8(8, 8, true));
            CHECK(dense_tc_uses_sk_q8(8, 9, true));
            CHECK(dense_tc_uses_sk_q8(8, 12, true));
            CHECK(dense_tc_uses_sk_q8(8, 16, true));
            CHECK(dense_tc_uses_sk_q8(8, 24, true));
            CHECK(!dense_tc_uses_sk_q8(8, 16, false));
            CHECK(!dense_tc_uses_sk_q8(14, 16, true));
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
        // Supported output.weight GGML types (Q6_K=14, Q8_0=8) and in-place q80p selection (0 MiB proxy)
        CHECK(vhead_type_supported(14));   // Q6_K
        CHECK(vhead_type_supported(8));    // Q8_0
        CHECK(!vhead_type_supported(30));  // BF16
        CHECK(!vhead_type_supported(13));  // Q5_K

        CHECK(vhead_uses_inplace_q80p(8, 5120, 129280));
        CHECK(vhead_uses_inplace_q80p(8, 2560, 129280));
        CHECK(vhead_uses_inplace_q80p(8, 2048, 129280));
        CHECK(!vhead_uses_inplace_q80p(14, 5120, 129280));   // Q6_K still uses external 2-bit proxy
        CHECK(!vhead_uses_inplace_q80p(30, 5120, 129280));   // BF16 unsupported
        CHECK(!vhead_uses_inplace_q80p(8, 4096, 129280));    // unsupported NB=128 falls back cleanly
        CHECK(!vhead_uses_inplace_q80p(8, 5120, 129281));    // n_vocab not multiple of 4
        CHECK(!vhead_uses_inplace_q80p(8, 5120, 0));

        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t kGiB = 1ull << 30;
        // External 5120 x 129280 proxy (206,848,000 B = 197.27 MiB) + main ws (266 KiB) + DSpark ws (266 KiB) + 8 sessions
        constexpr uint64_t kWsAndSessions = 2ull * 272384ull + 8ull * 20480ull;
        constexpr uint64_t kNeed5120 = 206848000ull + kWsAndSessions;
        // In-place q80p: 0 MiB proxy (reclaims 206,848,000 B = 197.27 MiB!)
        constexpr uint64_t kNeed5120Inplace = kWsAndSessions;
        CHECK(kNeed5120 - kNeed5120Inplace == 206848000ull);

        // 4a. Pre-allocation gate (vhead_prealloc_fits): enables on large partial-residency GPUs (<= 2% expert VRAM),
        //     stays off on tight 24 GiB cards for external proxy, and fits even on tight 24 GiB cards for 0-MiB q80p.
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

            // Tight 24 GiB single GPU: ~8 GiB expert VRAM (< 50 * 198 MiB = 9.67 GiB) -> external proxy off,
            // but 0-MiB in-place q80p (< 1 MiB scratch) fits easily!
            VheadPreallocBudget tight24 = local3x;
            tight24.free_bytes = tight24.free_floor + tight24.homes_reserve + 8 * kGiB;
            CHECK(!vhead_prealloc_fits(tight24));
            tight24.need_bytes = kNeed5120Inplace;
            CHECK(vhead_prealloc_fits(tight24));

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

    // 5. Exact top-p / min-p sufficiency certificate (vhead_cert_bounds + vhead_topp_certify)
    {
        auto exact_ref_keep = [](const std::vector<float>& logits, float top_p, float min_p, int min_keep) {
            std::vector<float> s = logits;
            std::sort(s.begin(), s.end(), std::greater<float>());
            const int n = (int) s.size();
            const float m = s[0];
            std::vector<double> ex((size_t) n);
            double total = 0.0;
            for (int i = 0; i < n; ++i) {
                ex[(size_t) i] = s[(size_t) i] > -INFINITY ? std::exp((double) s[(size_t) i] - (double) m) : 0.0;
                total += ex[(size_t) i];
            }
            int cut = n;
            if (top_p < 1.0f) {
                const double thr = (double) top_p * total;
                double cum = 0.0;
                for (int i = 0; i < n; ++i) {
                    cum += ex[(size_t) i];
                    if (cum >= thr) { cut = i + 1; break; }
                }
            }
            if (cut < min_keep) cut = std::min(min_keep, n);
            int below = n;
            if (min_p > 0.0f) {
                const float mp_thr = m + std::log(min_p);
                for (int i = 0; i < n; ++i) {
                    if (s[(size_t) i] < mp_thr) { below = i; break; }
                }
            }
            return std::min(cut, below);
        };

        auto build_cert = [](const std::vector<float>& exact, const std::vector<float>& approx, float thr,
                             bk::VheadColCert& cert, std::vector<float>& top_x, std::vector<double>& top_e) {
            float m_ap = -INFINITY;
            for (float v : approx) m_ap = std::max(m_ap, v);
            cert = {};
            cert.thr = thr;
            cert.m_ref = std::floor(m_ap * 8.0f + 1.0f) / 8.0f;
            cert.max_pruned_proxy = -INFINITY;
            std::vector<float> resc;
            for (size_t i = 0; i < exact.size(); ++i) {
                if (!(approx[i] < thr)) {
                    resc.push_back(exact[i]);
                    const float err = exact[i] - approx[i];
                    if (err > cert.max_pos_err) cert.max_pos_err = err;
                    cert.sum_err += (double) err;
                    cert.sum_sq_err += (double) err * (double) err;
                    cert.z_rescored += std::exp((double) exact[i] - (double) cert.m_ref);
                    ++cert.n_rescored;
                } else {
                    if (approx[i] > cert.max_pruned_proxy) cert.max_pruned_proxy = approx[i];
                    cert.z_pruned += std::exp((double) approx[i] - (double) cert.m_ref);
                    ++cert.n_pruned;
                }
            }
            std::sort(resc.begin(), resc.end(), std::greater<float>());
            const int K = std::min<int>((int) resc.size(), bk::kVheadTopPCandMax);
            top_x.assign((size_t) bk::kVheadTopPCandMax, -INFINITY);
            top_e.assign((size_t) bk::kVheadTopPCandMax, 0.0);
            const float m = K > 0 ? resc[0] : -INFINITY;
            for (int i = 0; i < K; ++i) {
                top_x[(size_t) i] = resc[(size_t) i];
                top_e[(size_t) i] = std::exp((double) resc[(size_t) i] - (double) m);
            }
        };

        // 5a. Full-vocab (V=129280) realistic distributions: sharp/medium certify with exact k*, flat falls back.
        std::mt19937 rng(2026);
        std::normal_distribution<float> bulk(0.0f, 2.2f);
        std::normal_distribution<float> noise(0.0f, 0.77f);
        constexpr int V = 129280;
        std::vector<float> logits((size_t) V), approx((size_t) V);
        auto run_profile = [&](const std::vector<float>& tops, float top_p, float min_p, int min_keep,
                               bool expect_cert) {
            for (int i = 0; i < V; ++i) logits[(size_t) i] = bulk(rng);
            for (size_t i = 0; i < tops.size(); ++i) logits[i] = tops[i];
            for (int i = 0; i < V; ++i) approx[(size_t) i] = logits[(size_t) i] + noise(rng);
            std::vector<float> sap = approx;
            std::nth_element(sap.begin(), sap.begin() + 63, sap.end(), std::greater<float>());
            const float thr = sap[63] - 4.0f;

            bk::VheadColCert cert{};
            std::vector<float> tx;
            std::vector<double> te;
            build_cert(logits, approx, thr, cert, tx, te);
            double z_cand = 0.0, z_tail_ub = 0.0;
            float max_pruned_ub = -INFINITY;
            const bool ok_b = bk::vhead_cert_bounds(cert, tx[0], z_cand, max_pruned_ub, z_tail_ub);
            int n_keep = 0;
            const bool ok_c = ok_b && bk::vhead_topp_certify(tx.data(), te.data(), bk::kVheadTopPCandMax, z_cand,
                                                             z_tail_ub, max_pruned_ub, top_p, min_p, min_keep, n_keep);
            const int k_ref = exact_ref_keep(logits, top_p, min_p, min_keep);
            if (ok_c) CHECK(n_keep == k_ref);
            if (expect_cert) CHECK(ok_c && n_keep == k_ref);
            else CHECK(!ok_c);
        };
        run_profile({21.0f, 16.5f, 15.0f, 14.0f}, 0.95f, 0.0f, 1, /*expect_cert=*/true);
        run_profile({19.5f, 17.0f, 15.5f, 14.5f, 13.5f}, 0.95f, 0.0f, 1, /*expect_cert=*/true);
        run_profile({18.0f, 17.2f, 16.5f, 15.8f, 15.2f, 14.7f, 14.2f, 13.8f, 13.3f}, 0.95f, 0.0f, 1, true);
        // Combined top_p + min_p where min_p cuts before top_p
        run_profile({19.5f, 18.0f, 17.0f, 14.0f}, 0.95f, 0.05f, 1, /*expect_cert=*/true);
        // min_p alone (top_p = 1.0)
        run_profile({19.5f, 18.5f, 17.5f, 14.0f}, 1.0f, 0.05f, 1, /*expect_cert=*/true);
        // Flat high-entropy row must fall back cleanly
        {
            std::vector<float> flat_tops(200);
            for (int i = 0; i < 200; ++i) flat_tops[(size_t) i] = 11.0f - 0.02f * (float) i;
            run_profile(flat_tops, 0.95f, 0.0f, 1, /*expect_cert=*/false);
        }

        // 5b. Unit corner cases: n_pruned == 0, ULP boundary, ordering violation, overflow, min_keep > 64.
        {
            std::vector<float> tx(64, -INFINITY);
            std::vector<double> te(64, 0.0);
            tx[0] = 10.0f; tx[1] = 8.0f; tx[2] = 6.0f;
            te[0] = 1.0; te[1] = std::exp(-2.0); te[2] = std::exp(-4.0);
            const double z = te[0] + te[1] + te[2];

            // n_pruned == 0 -> exact zero tail bound, certifies cleanly
            bk::VheadColCert c0{};
            c0.m_ref = 10.0f;
            c0.max_pruned_proxy = -INFINITY;
            c0.z_rescored = z;
            c0.n_rescored = 3;
            c0.n_pruned = 0;
            double zc = 0.0, zt = 0.0;
            float mpub = 0.0f;
            int nk = 0;
            CHECK(bk::vhead_cert_bounds(c0, tx[0], zc, mpub, zt) && zt == 0.0 && mpub == -INFINITY);
            CHECK(bk::vhead_topp_certify(tx.data(), te.data(), 64, zc, zt, mpub, 0.95f, 0.0f, 1, nk) && nk == 2);

            // Ordering violation: cand[nk-1] <= max_pruned_ub must reject
            CHECK(!bk::vhead_topp_certify(tx.data(), te.data(), 64, zc, 0.0, 8.0f, 0.95f, 0.0f, 1, nk));

            // ULP boundary: top_p right at S[0] / Z (exact dyadic 0.5) must reject via +/-1e-11 guard
            {
                std::vector<float> ex_x(64, -INFINITY);
                std::vector<double> ex_e(64, 0.0);
                ex_x[0] = 10.0f; ex_x[1] = 10.0f;
                ex_e[0] = 1.0; ex_e[1] = 1.0;
                CHECK(!bk::vhead_topp_certify(ex_x.data(), ex_e.data(), 64, 2.0, 0.0, -INFINITY, 0.5f, 0.0f, 1, nk));
                // Slightly above or below 0.5 (outside +/-1e-11) certifies cleanly
                CHECK(bk::vhead_topp_certify(ex_x.data(), ex_e.data(), 64, 2.0, 0.0, -INFINITY, 0.499f, 0.0f, 1, nk) &&
                      nk == 1);
                CHECK(bk::vhead_topp_certify(ex_x.data(), ex_e.data(), 64, 2.0, 0.0, -INFINITY, 0.501f, 0.0f, 1, nk) &&
                      nk == 2);
            }

            // min_keep > 64 must reject
            CHECK(!bk::vhead_topp_certify(tx.data(), te.data(), 64, zc, 0.0, -INFINITY, 0.95f, 0.0f, 65, nk));

            // overflow != 0 or n_rescored == 0 must reject
            bk::VheadColCert bad = c0;
            bad.overflow = 1u;
            CHECK(!bk::vhead_cert_bounds(bad, tx[0], zc, mpub, zt));
            bad = c0;
            bad.n_rescored = 0u;
            CHECK(!bk::vhead_cert_bounds(bad, tx[0], zc, mpub, zt));

            // min_p cuts before top_p even when top_p has not closed within top-64
            std::vector<float> wide_x(64, 5.0f);
            std::vector<double> wide_e(64, std::exp(-5.0));
            wide_x[0] = 10.0f; wide_e[0] = 1.0;
            wide_x[1] = 9.0f;  wide_e[1] = std::exp(-1.0);
            // Total mass huge (100.0), so top_p=0.95 cannot close in 64, but min_p=0.1 (thresh=7.697) cuts at b=2!
            CHECK(bk::vhead_topp_certify(wide_x.data(), wide_e.data(), 64, 100.0, 50.0, 7.0f, 0.95f, 0.1f, 1, nk) &&
                  nk == 2);
            // If max_pruned_ub >= min_p_thresh (7.697), min_p cannot certify -> must reject!
            CHECK(!bk::vhead_topp_certify(wide_x.data(), wide_e.data(), 64, 100.0, 50.0, 7.8f, 0.95f, 0.1f, 1, nk));
        }
    }

    if (g_fail) return 1;
    std::printf("ds41_vhead_policy_test: ok\n");
    return 0;
}
