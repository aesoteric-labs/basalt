// tests/program/draft_cost_test.cpp - CPU unit tests for DraftCost under partial-VRAM single-GPU regimes
// (heteroscedastic miss jitter, single- and multi-concurrency transitions, high-acceptance pos4/pos5 retention,
// outlier clamping, periodic refresh recovery, and low-acceptance pruning).
#include "program/serve/batch_plan.hpp"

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
        constexpr int kSeeds = 6;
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

    std::printf("%s\n", g_fail ? "FAILED" : "draft_cost_test: ok");
    return g_fail ? 1 : 0;
}
