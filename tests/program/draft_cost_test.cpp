// tests/program/draft_cost_test.cpp - CPU unit tests for DraftCost under partial-VRAM single-GPU regimes
// (heteroscedastic miss jitter, single- and multi-concurrency transitions, high-acceptance pos4/pos5 retention,
// outlier clamping, periodic refresh recovery, and low-acceptance pruning).
#include "program/serve/batch_plan.hpp"
#include "basalt/spec/draft_policy.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

using Joint = std::vector<std::vector<double>>;
using Rows = std::vector<int>;

double partial_vram_ms(int n_slots, int rows, double rho_true, double a, double b, double c) {
    constexpr double kE = 384.0;
    constexpr double kK = 8.0;
    const double eff = (double) n_slots + rho_true * (double) (rows - n_slots);
    const double u = kE * (1.0 - std::pow(1.0 - kK / kE, eff));
    return a + b * (double) rows + c * u;
}

Joint make_high_acc_joint(int C, std::mt19937& rng) {
    // Conditional acceptance matching pos4=77%, pos5=80% with realistic per-slot variance.
    static constexpr double kBaseCond[5] = {0.86, 0.81, 0.78, 0.77, 0.80};
    std::normal_distribution<double> jit(0.0, 0.05);
    Joint j((size_t) C);
    for (int i = 0; i < C; ++i) {
        double p = 1.0;
        j[(size_t) i].reserve(5);
        for (int k = 0; k < 5; ++k) {
            const double q = std::clamp(kBaseCond[k] + jit(rng), 0.30, 0.98);
            p *= q;
            j[(size_t) i].push_back(p);
        }
    }
    return j;
}

}  // namespace

int main() {
    using basalt::program::serve::DraftCost;
    using basalt::program::serve::should_use_draft_cost;

    // 1. Gating check for partial-VRAM single-GPU (off_card_share ~ 0.55).
    check(should_use_draft_cost(false, 6, false, false, true, 384, 0.549),
          "DraftCost: enabled for partial-VRAM single-GPU (off_card_share=0.549)");

    // 2. Single-concurrency steady C=4 with heteroscedastic right-skewed miss noise (9.5% miss rate, pos4=77%, pos5=80%):
    //    Unbiased IRLS scaling + saturating ridge must NOT collapse c->0 / rho->1.0 or choke dl_offered / pos5.
    {
        double sum_dl = 0.0;
        double sum_pos5 = 0.0;
        constexpr int kSeeds = 12;
        for (int s = 0; s < kSeeds; ++s) {
            std::mt19937 rng(997u * (unsigned) s + 17u);
            DraftCost dc;
            dc.set_experts(384, 8);
            dc.observe_draft(8.5);
            int64_t dl_sum = 0, dl_cnt = 0, pos5_cnt = 0;
            for (int rd = 0; rd < 500; ++rd) {
                const Joint joint = make_high_acc_joint(4, rng);
                const Rows sh = dc.shares(joint, 6, 64);
                int R = 0;
                for (int r : sh) R += r;
                const double base_gpu = 12.0 + 0.25 * (double) R;
                const double miss_mean = partial_vram_ms(4, R, 0.35, 0.0, 0.0, 0.65);
                const double sd = 0.40 / std::sqrt(std::max(1.0, (double) R / 4.0));
                std::normal_distribution<double> g(0.0, 1.0);
                const double mult = std::exp(-0.5 * sd * sd + sd * g(rng));
                dc.observe(4, R, base_gpu + miss_mean * mult);
                if (rd >= 100) {
                    for (int r : sh) {
                        dl_sum += (r - 1);
                        ++dl_cnt;
                        if (r == 6) ++pos5_cnt;
                    }
                }
            }
            sum_dl += (double) dl_sum / (double) dl_cnt;
            sum_pos5 += (double) pos5_cnt / (double) dl_cnt;
        }
        const double mean_dl = sum_dl / kSeeds;
        const double mean_pos5 = sum_pos5 / kSeeds;
        std::printf("  steady C=4: mean_dl=%.2f mean_pos5=%.1f%%\n", mean_dl, 100.0 * mean_pos5);
        check(mean_dl >= 4.0 && mean_pos5 >= 0.45,
              "DraftCost: steady C=4 partial-VRAM keeps high-acceptance pos4/pos5 instead of over-pruning");
    }

    // 3. Mixed concurrency ramp C=2 -> 4 -> 6 -> 8 -> 4 with heteroscedastic miss noise:
    //    Recovers temporal locality rho <= 0.50 and preserves high-acceptance pos4/pos5 across C=2..8.
    {
        std::vector<int> c_seq;
        c_seq.insert(c_seq.end(), 60, 2);
        c_seq.insert(c_seq.end(), 120, 4);
        c_seq.insert(c_seq.end(), 150, 6);
        c_seq.insert(c_seq.end(), 150, 8);
        c_seq.insert(c_seq.end(), 120, 4);
        double sum_dl = 0.0, sum_pos5 = 0.0;
        int rho_ok = 0;
        constexpr int kSeeds = 6;
        for (int s = 0; s < kSeeds; ++s) {
            std::mt19937 rng(1231u * (unsigned) s + 7u);
            DraftCost dc;
            dc.set_experts(384, 8);
            dc.observe_draft(8.5);
            int64_t dl_sum = 0, dl_cnt = 0, pos5_cnt = 0;
            for (size_t rd = 0; rd < c_seq.size(); ++rd) {
                const int C = c_seq[rd];
                const Joint joint = make_high_acc_joint(C, rng);
                const Rows sh = dc.shares(joint, 6, 64);
                int R = 0;
                for (int r : sh) R += r;
                const double base_gpu = 12.0 + 0.25 * (double) R;
                const double miss_mean = partial_vram_ms(C, R, 0.35, 0.0, 0.0, 0.65);
                const double sd = 0.40 / std::sqrt(std::max(1.0, (double) R / 4.0));
                std::normal_distribution<double> g(0.0, 1.0);
                const double mult = std::exp(-0.5 * sd * sd + sd * g(rng));
                dc.observe(C, R, base_gpu + miss_mean * mult);
                if (rd >= 100) {
                    for (int r : sh) {
                        dl_sum += (r - 1);
                        ++dl_cnt;
                        if (r == 6) ++pos5_cnt;
                    }
                }
            }
            sum_dl += (double) dl_sum / (double) dl_cnt;
            sum_pos5 += (double) pos5_cnt / (double) dl_cnt;
            if (dc.rho() <= 0.50) ++rho_ok;
        }
        const double mean_dl = sum_dl / kSeeds;
        const double mean_pos5 = sum_pos5 / kSeeds;
        std::printf("  ramp C=2..8: mean_dl=%.2f mean_pos5=%.1f%% rho_ok=%d/%d\n", mean_dl, 100.0 * mean_pos5, rho_ok,
                    kSeeds);
        check(mean_dl >= 3.8 && mean_pos5 >= 0.30 && rho_ok >= 5,
              "DraftCost: C=2..8 ramp learns locality and keeps pos4/pos5 open without over-pruning");
    }

    // 4. Recovery after a transient cold-cache / miss-spike burst:
    //    Periodic anchor refresh rescues the controller once miss cost drops back to warm steady state.
    {
        DraftCost dc;
        dc.set_experts(384, 8);
        dc.observe_draft(8.0);
        const Joint c4(4, {0.86, 0.86 * 0.81, 0.86 * 0.81 * 0.78, 0.86 * 0.81 * 0.78 * 0.77,
                           0.86 * 0.81 * 0.78 * 0.77 * 0.80});
        // Phase 1: severe miss storm (c = 3.0) forces heavy pruning.
        for (int rd = 0; rd < 80; ++rd) {
            const Rows sh = dc.shares(c4, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(4, R, partial_vram_ms(4, R, 0.50, 8.0, 0.25, 3.0));
        }
        int storm_R = 0;
        for (int r : dc.shares(c4, 6, 64)) storm_R += r;
        check(storm_R < 20, "DraftCost: heavy miss storm genuinely prunes wide drafts");
        // Phase 2: cache warms up (c drops to 0.45); periodic refresh probes re-measure full width and recover.
        for (int rd = 0; rd < 500; ++rd) {
            const Rows sh = dc.shares(c4, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(4, R, partial_vram_ms(4, R, 0.35, 14.0, 0.25, 0.45));
        }
        int warm_R = 0;
        for (int r : dc.shares(c4, 6, 64)) warm_R += r;
        check(warm_R >= 22, "DraftCost: periodic refresh recovers full pos4/pos5 after transient miss storm");
    }

    // 5. Low-acceptance junk drafts remain pruned to 1 row/slot even after high-acceptance calibration,
    //    and observe_draft clamps extreme OS/socket outlier spikes.
    {
        DraftCost dc;
        dc.set_experts(384, 8);
        for (int i = 0; i < 10; ++i) dc.observe_draft(5.0);
        dc.observe_draft(500.0);   // single extreme stall outlier must be damped
        for (int n : {2, 4, 6}) {
            for (int dl : {0, 2, 5}) {
                const int R = n * (1 + dl);
                for (int rep = 0; rep < 3; ++rep) dc.observe(n, R, partial_vram_ms(n, R, 0.35, 12.0, 0.25, 0.65));
            }
        }
        const Joint junk(4, {0.06, 0.02, 0.01, 0.005, 0.002});
        check(dc.shares(junk, 6, 64) == Rows({1, 1, 1, 1}),
              "DraftCost: low-acceptance junk drafts still prune to 1 row/slot after outlier damping");
        const Joint hi(4, {0.90, 0.90 * 0.85, 0.90 * 0.85 * 0.82, 0.90 * 0.85 * 0.82 * 0.78,
                           0.90 * 0.85 * 0.82 * 0.78 * 0.80});
        const Rows hi_sh = dc.shares(hi, 6, 64);
        int hi_sum = 0;
        for (int r : hi_sh) hi_sum += r;
        check(hi_sum == 24, "DraftCost: high-acceptance C=4 keeps all 24 rows (all pos4/pos5)");
    }

    // 6. Solo-round (active_slots == 1) gating and high-off_card_share protection:
    //    Prunes unprofitable pos5 (~8.3% joint) on partial-VRAM hosts while keeping full 5 drafts for high-acc code.
    {
        check(should_use_draft_cost(false, 6, false, false, true, 384, 0.531, false, 1),
              "DraftCost: solo round enabled on partial-VRAM host (off_card_share >= 0.15)");
        check(!should_use_draft_cost(false, 6, false, false, true, 384, 0.05, false, 1),
              "DraftCost: solo round stays disabled on full/high-hit VRAM host");
        check(!should_use_draft_cost(false, 6, false, true, false, 0, 0.0, true, 1),
              "DraftCost: solo round ignores force_full_draft when off_card_share < 0.15");
        check(!should_use_draft_cost(true, 6, false, false, true, 384, 0.531, false, 1),
              "DraftCost: solo round stays disabled under --reproducible");

        DraftCost solo;
        solo.set_experts(384, 8);
        solo.observe_draft(6.0);
        const Joint steep_solo(1, {0.736, 0.443, 0.261, 0.175, 0.083});
        const Joint high_solo(1, {0.95, 0.90, 0.85, 0.80, 0.75});
        for (int rd = 0; rd < 48; ++rd) {
            const Rows sh = solo.shares(steep_solo, 6, 64);
            solo.observe(1, sh[0], partial_vram_ms(1, sh[0], 0.35, 12.0, 0.25, 0.85));
        }
        check(solo.ready(), "DraftCost: solo round calibrates cleanly");
        const Rows steep_sh = solo.shares(steep_solo, 6, 64);
        const Rows high_sh = solo.shares(high_solo, 6, 64);
        check(steep_sh[0] < 6 && steep_sh[0] >= 3,
              "DraftCost: solo round prunes unprofitable 8.3% pos5 under partial-VRAM miss cost");
        check(high_sh[0] == 6,
              "DraftCost: solo round keeps full 5 drafts when pos5 acceptance is high");
    }

    // 7. Concurrency-bucketed C=2 low-miss -> C=6..8 convex high-miss pricing:
    //    High-concurrency miss-cost surge must not be under-priced by prior C=2 low-miss history,
    //    and returning to C=2 must retain C=2's lower marginal cost.
    {
        DraftCost dc;
        dc.set_experts(384, 8);
        dc.observe_draft(6.0);
        const auto convex_ms = [](int C, int R) {
            const double rho = 0.35;
            const double u = partial_vram_ms(C, R, rho, 0.0, 0.0, 1.0);
            // Cache overflow raises miss cost superlinearly once working set grows at C=6..8.
            const double c_eff = C <= 2 ? 0.35 : C <= 4 ? 0.65 : 1.35;
            const double b_eff = C <= 2 ? 0.20 : C <= 4 ? 0.45 : 1.40;
            return 12.0 + b_eff * (double) R + c_eff * u;
        };
        const Joint c2_steep(2, {0.736, 0.443, 0.261, 0.175, 0.083});
        const Joint c8_steep(8, {0.736, 0.443, 0.261, 0.175, 0.083});
        for (int rd = 0; rd < 120; ++rd) {
            const Rows sh = dc.shares(c2_steep, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(2, R, convex_ms(2, R));
        }
        int c2_before = 0;
        for (int r : dc.shares(c2_steep, 6, 64)) c2_before += (r - 1);
        for (int rd = 0; rd < 80; ++rd) {
            const Rows sh = dc.shares(c8_steep, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(8, R, convex_ms(8, R));
        }
        const double pred_c8_wide = dc.predict(8, 48);
        const double true_c8_wide = convex_ms(8, 48);
        const Rows c8_sh = dc.shares(c8_steep, 6, 64);
        int c8_dl = 0;
        for (int r : c8_sh) c8_dl += (r - 1);
        const double c8_mean_dl = (double) c8_dl / 8.0;
        const Rows c2_after_sh = dc.shares(c2_steep, 6, 64);
        int c2_after = 0;
        for (int r : c2_after_sh) c2_after += (r - 1);
        std::printf("  convex C=2->8: pred(8,48)=%.1f true=%.1f c8_mean_dl=%.2f c2_dl=%.2f->%.2f\n",
                    pred_c8_wide, true_c8_wide, c8_mean_dl, (double) c2_before / 2.0, (double) c2_after / 2.0);
        check(std::fabs(pred_c8_wide - true_c8_wide) / true_c8_wide < 0.10,
              "DraftCost: C=6..8 bucket predicts convex high-concurrency cost within 10% after C=2 history");
        check(c8_mean_dl <= 2.5,
              "DraftCost: C=8 prunes unprofitable pos3/pos4/pos5 drafts under convex miss cost");
        check((double) c2_after / 2.0 > c8_mean_dl,
              "DraftCost: returning to C=2 preserves C=2's lower marginal cost bucket");
    }

    // 8. Widened PCIe miss-jitter hysteresis ([0.65, 1.50], signed streak >= 8, kRefreshEvery = 256):
    //    Steady +/-30% jitter must not trigger full-width probe storms.
    {
        std::mt19937 rng(2026);
        std::uniform_real_distribution<double> jit(0.70, 1.35);
        DraftCost dc;
        dc.set_experts(384, 8);
        dc.observe_draft(6.0);
        const Joint c6_steep(6, {0.736, 0.443, 0.261, 0.175, 0.083});
        int wide_after_cal = 0;
        int steady_rounds = 0;
        for (int rd = 0; rd < 500; ++rd) {
            const Rows sh = dc.shares(c6_steep, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            const double base = partial_vram_ms(6, R, 0.35, 10.0, 1.20, 1.15);
            dc.observe(6, R, base * jit(rng));
            if (rd >= 100) {
                ++steady_rounds;
                if (R == 36) ++wide_after_cal;
            }
        }
        std::printf("  jitter C=6: wide_probes=%d/%d\n", wide_after_cal, steady_rounds);
        check(wide_after_cal <= 4,
              "DraftCost: +/-30% PCIe miss jitter does not trigger full-5-draft probe storms");
    }

    // 9. Dynamic DSpark dn trimming (next_draft_cap) + closed-loop position-calibrated DraftPolicy integration:
    //    Trims dn on calibrated steady low-acc rounds, keeps full dn during calibration/refresh/concurrency shifts,
    //    and immediately expands to 5 when a slot transitions to high-acceptance drafts.
    {
        DraftCost dc;
        dc.set_experts(384, 8);
        dc.observe_draft(6.0);
        check(dc.next_draft_cap(8, 1, 5) == 5,
              "next_draft_cap: returns full max_drafts while uncalibrated");

        // Calibrate position-aware DraftPolicy on realistic position-decay acceptance curve.
        basalt::spec::DraftPolicy pol(6, 0.03, true, 0.531);
        const float stated[5] = {0.75f, 0.72f, 0.72f, 0.72f, 0.72f};
        static constexpr float kCond[5] = {0.736f, 0.602f, 0.589f, 0.670f, 0.474f};
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (int i = 0; i < 600; ++i) {
            int a = 0;
            while (a < 5 && u(rng) < kCond[a]) ++a;
            pol.observe_chances(stated, 6, a);
        }

        // Closed-loop C=8 simulation where dn from round t caps drafts available in round t+1.
        std::vector<int> avail_dn(8, 5);
        int trimmed_rounds = 0;
        int steady_cnt = 0;
        int max_dn_steady = 0;
        for (int rd = 0; rd < 220; ++rd) {
            Joint joint(8);
            for (int i = 0; i < 8; ++i) {
                double all = 1.0;
                for (int k = 0; k < avail_dn[(size_t) i]; ++k) {
                    all *= pol.chance_rate(k, stated[k]);
                    joint[(size_t) i].push_back(all);
                }
            }
            const Rows sh = dc.shares(joint, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(8, R, partial_vram_ms(8, R, 0.35, 10.0, 1.40, 1.25));
            int batch_dn = 1;
            for (int i = 0; i < 8; ++i) {
                const int dn_i = dc.next_draft_cap(8, sh[(size_t) i] - 1, 5);
                avail_dn[(size_t) i] = dn_i;
                if (dn_i > batch_dn) batch_dn = dn_i;
            }
            if (rd >= 60 && rd < 200) {
                ++steady_cnt;
                if (batch_dn < 5) ++trimmed_rounds;
                if (batch_dn > max_dn_steady) max_dn_steady = batch_dn;
            }
        }
        std::printf("  dn trim C=8: trimmed=%d/%d max_dn_steady=%d\n", trimmed_rounds, steady_cnt, max_dn_steady);
        check(trimmed_rounds >= steady_cnt - 2 && max_dn_steady <= 4,
              "next_draft_cap: trims DSpark dn below 5 on calibrated steady C=8 rounds");
        check(dc.next_draft_cap(8, 4, 5) == 5,
              "next_draft_cap: high-acceptance slot (taken=4) gets full 5 drafts without starvation");
        check(dc.next_draft_cap(4, 1, 5) == 5,
              "next_draft_cap: concurrency drop (8 -> 4) restores full 5 drafts immediately");
        check(dc.next_draft_cap(8, 1, 5) < 5,
              "next_draft_cap: steady C=8 trims back to taken+1");

        // Advance to round 255 (one before kRefreshEvery == 256) and confirm full 5 drafts ahead of refresh.
        while (dc.next_draft_cap(8, 1, 5) < 5) {
            const Joint j(8, {0.736, 0.443, 0.261});
            const Rows sh = dc.shares(j, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(8, R, partial_vram_ms(8, R, 0.35, 10.0, 1.40, 1.25));
        }
        check(dc.next_draft_cap(8, 1, 5) == 5,
              "next_draft_cap: restores full 5 drafts ahead of periodic kRefreshEvery=256 refresh");
    }

    // 10. Two-level per-slot calibration + calibrated_batch_joint with DraftCost::shares and batch_confident_shares:
    //     High-acceptance code slot gets wider speculative window than low-acceptance prose slot while a fresh slot
    //     starts anchored to the global prior; slot reset restores global-prior allocation cleanly.
    {
        basalt::spec::DraftPolicy pol(6, 0.03, true, 0.531);
        const float stated[5] = {0.80f, 0.78f, 0.76f, 0.75f, 0.74f};
        const float mid_alpha[5] = {0.65f, 0.60f, 0.55f, 0.52f, 0.50f};
        for (int i = 0; i < 60; ++i) pol.observe_chances_rb(stated, mid_alpha, 5);

        basalt::spec::RequestSpecCalibration cal_code, cal_prose, cal_fresh;
        const float code_a[5] = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
        const float prose_a[5] = {0.28f, 0.25f, 0.22f, 0.20f, 0.18f};
        for (int i = 0; i < 30; ++i) {
            pol.observe_chances_rb(stated, code_a, 5, &cal_code);
            pol.observe_chances_rb(stated, prose_a, 5, &cal_prose);
        }

        const std::vector<const float*> chs = {stated, stated, stated};
        const std::vector<int> nd = {5, 5, 5};
        const std::vector<const basalt::spec::RequestSpecCalibration*> cals = {&cal_code, &cal_prose, &cal_fresh};
        const Joint joint = basalt::program::serve::calibrated_batch_joint(pol, chs, nd, 5, cals);
        check(joint.size() == 3 && joint[0].size() == 5 && joint[1].size() == 5 && joint[2].size() == 5,
              "calibrated_batch_joint: builds 5-draft cumulative survival vectors for all 3 slots");
        check(joint[0][4] > 0.60 && joint[1][1] < 0.25 && joint[2][0] > joint[1][0] && joint[2][0] < joint[0][0],
              "calibrated_batch_joint: separates code, fresh global-prior, and prose slots cleanly");

        // Calibrate DraftCost on partial-VRAM C=3 curve and verify per-slot width differentiation.
        DraftCost dc;
        dc.set_experts(384, 8);
        dc.observe_draft(4.0);
        for (int i = 0; i < 40; ++i) {
            const int R = 3 + (i % 16);
            dc.observe(3, R, partial_vram_ms(3, R, 0.35, 10.0, 1.40, 1.25));
        }
        const Rows dc_sh = dc.shares(joint, 6, 64);
        const Rows conf_sh = basalt::program::serve::batch_confident_shares(joint, 4, 64, 3);
        check(dc_sh[0] > dc_sh[1] && dc_sh[0] >= 5 && dc_sh[1] <= 2,
              "two-level DraftCost::shares: gives wider window to code slot and prunes prose slot");
        check(conf_sh[0] > conf_sh[1] && conf_sh[0] >= 5 && conf_sh[1] == 3,
              "two-level batch_confident_shares: widens code slot while keeping prose at kSpecMin");

        // Reset slot 0 and verify it immediately matches fresh slot 2 and null-calibration fallback identically.
        cal_code.reset();
        const Joint after_reset = basalt::program::serve::calibrated_batch_joint(pol, chs, nd, 5, cals);
        const std::vector<const basalt::spec::RequestSpecCalibration*> null_cals = {nullptr, nullptr, nullptr};
        const Joint global_only = basalt::program::serve::calibrated_batch_joint(pol, chs, nd, 5, null_cals);
        check(after_reset[0] == after_reset[2] && after_reset[0] == global_only[0],
              "two-level calibrated_batch_joint: reset and null slot_cal entries match fresh global prior");
    }

    // 11. True zero-draft (dl=0) selection under high miss cost / high drafter latency:
    //     m == 0 pays zero draft_ms_, returns next_draft_cap == 0 across consecutive zero-draft rounds,
    //     recovers immediately on concurrency drop or periodic refresh, and never traps fresh high-acc requests.
    {
        DraftCost dc;
        dc.set_experts(384, 8);
        dc.observe_draft(12.0);
        // Calibrate C=16 with high miss cost (c=2.2, b=1.6) so 1-row/slot beats speculative drafting for moderate acc.
        const Joint c16_mod(16, {0.42, 0.18, 0.08, 0.03, 0.01});
        for (int rd = 0; rd < 60; ++rd) {
            const Rows sh = dc.shares(c16_mod, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(16, R, partial_vram_ms(16, R, 0.50, 12.0, 1.6, 2.2));
        }
        const Rows zero_sh = dc.shares(c16_mod, 6, 64);
        check(zero_sh == Rows(16, 1),
              "DraftCost dl=0: chooses 1 row/slot when m=0 without draft_ms beats speculative drafting");
        check(dc.next_draft_cap(16, 0, 5) == 0,
              "DraftCost dl=0: next_draft_cap returns 0 immediately after calibrated zero-draft round");
        // Subsequent round has zero drafts offered (room == 0, slot_taken == -1): must stay at 0!
        const Joint empty16(16);
        const Rows empty_sh = dc.shares(empty16, 6, 64);
        check(empty_sh == Rows(16, 1), "DraftCost dl=0: empty-draft round runs 1 row/slot");
        check(dc.next_draft_cap(16, -1, 5) == 0,
              "DraftCost dl=0: next_draft_cap stays 0 across consecutive zero-draft rounds (slot_taken == -1)");
        // Concurrency drop immediately re-enables full drafting.
        check(dc.next_draft_cap(8, -1, 5) == 5,
              "DraftCost dl=0: concurrency drop (16 -> 8) immediately restores max_drafts");
        // Periodic refresh restores max_drafts so zero-draft mode can recover if conditions improve.
        int steps = 0;
        while (dc.next_draft_cap(16, -1, 5) == 0 && steps < 300) {
            (void) dc.shares(empty16, 6, 64);
            dc.observe(16, 16, partial_vram_ms(16, 16, 0.50, 12.0, 1.6, 2.2));
            ++steps;
        }
        check(steps < 260 && dc.next_draft_cap(16, -1, 5) == 5,
              "DraftCost dl=0: periodic kRefreshEvery restores max_drafts for recovery probing");

        // Verify m == 0 charging 0 draft_ms_ specifically flips marginal cases where draft_ms_ dominates.
        DraftCost dc_lat;
        dc_lat.set_experts(384, 8);
        dc_lat.observe_draft(20.0);
        for (int i = 0; i < 40; ++i) {
            const int R = 16 + (i % 4) * 16;
            // Flat low-miss GPU time (~25 ms + 0.5*R), but drafter itself costs 20 ms -> m=0 beats low-acc drafting.
            dc_lat.observe(16, R, 25.0 + 0.5 * (double) R);
        }
        const Joint c16_low(16, {0.30, 0.09, 0.03, 0.01, 0.003});
        check(dc_lat.shares(c16_low, 6, 64) == Rows(16, 1),
              "DraftCost dl=0: m=0 pays 0 draft_ms_ and beats drafting when drafter latency outweighs gain");
        // Same model with high acceptance still drafts (pos1..pos5 yield >2.5x tokens for <2x time).
        const Joint c16_hi(16, {0.92, 0.85, 0.78, 0.72, 0.66});
        const Rows hi_sh = dc_lat.shares(c16_hi, 6, 64);
        int hi_rows = 0;
        for (int r : hi_sh) hi_rows += r;
        check(hi_rows > 16 && dc_lat.next_draft_cap(16, 1, 5) > 0,
              "DraftCost dl=0: keeps drafting when high acceptance beats zero-draft baseline");
        // Fresh batch after idle pause (empty drafts, room == 0) following high-acc calibration must NOT return 0.
        (void) dc_lat.shares(empty16, 6, 64);
        check(dc_lat.next_draft_cap(16, -1, 5) > 0,
              "DraftCost dl=0: empty-draft round after high-acc calibration does not trap next_draft_cap at 0");
    }

    // 12. 6-bucket concurrency isolation ({1}, {2..3}, {4..5}, {6..8}, {9..15}, {16+}):
    //     C=8, C=12, and C=16 maintain separate calibrated cost buckets without cross-contamination.
    {
        DraftCost dc;
        dc.set_experts(384, 8);
        dc.observe_draft(6.0);
        const auto bucket_ms = [](int C, int R) {
            const double slope = C <= 8 ? 0.4 : C <= 15 ? 1.2 : 2.5;
            return 10.0 + slope * (double) R;
        };
        for (int C : {8, 12, 16}) {
            const Joint j((size_t) C, {0.80, 0.64, 0.51, 0.41, 0.33});
            for (int rd = 0; rd < 40; ++rd) {
                const Rows sh = dc.shares(j, 6, 64);
                int R = 0;
                for (int r : sh) R += r;
                dc.observe(C, R, bucket_ms(C, R));
            }
        }
        const double p8 = dc.predict(8, 32), t8 = bucket_ms(8, 32);
        const double p12 = dc.predict(12, 36), t12 = bucket_ms(12, 36);
        const double p16 = dc.predict(16, 48), t16 = bucket_ms(16, 48);
        std::printf("  6-bucket: C=8 %.1f/%.1f C=12 %.1f/%.1f C=16 %.1f/%.1f\n", p8, t8, p12, t12, p16, t16);
        check(std::fabs(p8 - t8) / t8 < 0.12 && std::fabs(p12 - t12) / t12 < 0.12 &&
                  std::fabs(p16 - t16) / t16 < 0.12,
              "DraftCost 6-bucket: C=8, C=12 (9..15), and C=16 (16+) calibrate independently within 12%");
    }

    // 13. Per-bucket draft_ms isolation, fresh-batch reset after idle, and non-skippable drafter guard:
    //     High-C drafter latency (18 ms at C=16) must not poison low-C (C=2, 3 ms) into zero-draft mode;
    //     note_fresh_batch() resets zero-draft state for a new batch at the same C; set_can_skip_draft(false)
    //     never returns next_draft_cap == 0.
    {
        DraftCost dc;
        dc.set_experts(384, 8);
        const Joint c2_med(2, {0.72, 0.50, 0.32, 0.18, 0.09});
        const Joint c16_low(16, {0.35, 0.12, 0.04, 0.01, 0.003});
        for (int rd = 0; rd < 40; ++rd) {
            const Rows sh = dc.shares(c2_med, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(2, R, 18.0 + 0.5 * (double) R);
            dc.observe_draft(2, 3.0);
        }
        // High-C burst with 18 ms drafter latency drives C=16 to zero-draft.
        for (int rd = 0; rd < 40; ++rd) {
            const Rows sh = dc.shares(c16_low, 6, 64);
            int R = 0;
            for (int r : sh) R += r;
            dc.observe(16, R, 30.0 + 1.8 * (double) R);
            dc.observe_draft(16, 18.0);
        }
        const Rows sh16 = dc.shares(c16_low, 6, 64);
        check(sh16 == Rows(16, 1) && dc.next_draft_cap(16, 0, 5) == 0,
              "DraftCost per-bucket draft_ms: C=16 enters zero-draft under 18 ms drafter overhead");
        // Returning to C=2 uses C=2's 3 ms draft_ms bucket, not C=16's 18 ms.
        const Rows sh2 = dc.shares(c2_med, 6, 64);
        int r2 = 0;
        for (int r : sh2) r2 += r;
        check(r2 > 2 && dc.draft_ms_for(2) < 4.0 && dc.draft_ms_for(16) > 15.0,
              "DraftCost per-bucket draft_ms: C=2 keeps drafting using its own 3 ms drafter bucket");
        // Fresh batch arriving at C=16 after idle resets zero-draft lock immediately.
        (void) dc.shares(c16_low, 6, 64);
        check(dc.next_draft_cap(16, 0, 5) == 0, "DraftCost fresh batch: C=16 is in zero-draft before idle");
        dc.note_fresh_batch();
        check(dc.next_draft_cap(16, -1, 5) > 0,
              "DraftCost fresh batch: note_fresh_batch() restores drafting for a new batch at same C=16");
        // Non-skippable drafter (e.g. MTP) never returns 0 from next_draft_cap.
        dc.set_can_skip_draft(false);
        (void) dc.shares(c16_low, 6, 64);
        check(dc.next_draft_cap(16, 0, 5) >= 1 && dc.next_draft_cap(16, -1, 5) >= 1,
              "DraftCost non-skippable drafter: set_can_skip_draft(false) never returns 0");
    }

    std::printf("%s\n", g_fail ? "FAILED" : "draft_cost_test: ok");
    return g_fail ? 1 : 0;
}
