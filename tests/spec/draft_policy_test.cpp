// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's? How many of a drafter's
// stated-chance drafts does a window take?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a size measured too dear long ago is measured again.
// Drafter windows (stated chances, DeepSeek's measured shape: about 3.6 ms more per row on 13 ms):
//   7. drafts that are always accepted fill the window, which grows past a size measured too dear at the start;
//   8. middling chances stop the window where another row costs more than it returns;
//   9. a head that overstates its chances is calibrated down, and the window shrinks with it;
//  10. rows that cost little take more drafts at the same chances;
//  11. never more rows than the drafts, nor beyond the cap.
// A drafter with stated chances against a lookup proposal (choose_window):
//  12. no proposal keeps the drafter's window; a long, reliable copy takes a wider window than confident drafts would;
//  13. a short copy that keeps failing loses to confident drafts; windows past 8 rows stay within the cap.
#include "basalt/spec/draft_policy.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

using basalt::spec::acceptance_prob;
using basalt::spec::compute_acceptance_probs;
using basalt::spec::DraftPolicy;
using basalt::spec::EntropyGovernor;
using basalt::spec::EntropyPolicy;
using basalt::spec::EntropyRegime;
using basalt::spec::EntropySignal;
using basalt::spec::greedy_acceptance_probs;
using basalt::spec::RequestSpecCalibration;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
double ds_cost(int t) { return 13.0 + 3.6 * (t - 1); }  // DeepSeek's round: verify + commit + draft
// rounds of a drafter whose drafts are each accepted with chance `q` (a fixed-seed draw), stating `stated`; returns the
// window the policy picks most often over the last half
int run(DraftPolicy& p, float stated, float q, int rounds, double (*c)(int)) {
    const float ch[5] = {stated, stated, stated, stated, stated};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int seen[DraftPolicy::kMaxT + 1] = {};
    for (int i = 0; i < rounds; ++i) {
        const int t = p.window(ch, 5);
        int a = 0;
        while (a < t - 1 && u(rng) < q) ++a;
        p.observe_window(ch, t, a, c(t));
        if (2 * i >= rounds) ++seen[t];
    }
    int best = 1;
    for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
        if (seen[t] > seen[best]) best = t;
    return best;
}
}  // namespace

int run_draft_policy_test() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
        for (int i = 0; i < 300; ++i) p.observe(false, 4, 3, 0, cost(4));
        check(p.choose(4, 5, 40).lookup, "a size measured long ago is probed again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
        for (int i = 0; i < 20; ++i) {   // a cold start: size 6 measured dear beside size 1
            p.observe_window(nullptr, 1, 0, ds_cost(1));
            p.observe_window(ch, 6, 5, 3.0 * ds_cost(6));
        }
        check(p.window(ch, 5) < 6, "drafter: a size measured dear is not taken at first");
        const int t = run(p, 0.999f, 1.0f, 800, ds_cost);
        check(t == 6, "drafter: accepted drafts fill the window once its cost is known");
        check(p.cost_ms(6) < 1.2 * ds_cost(6), "drafter: the dear size's cost is measured again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int t = run(p, 0.6f, 0.6f, 300, ds_cost);
        // E/cost at q 0.6: t1 1/13 = .0769, t2 1.6/16.6 = .0964, t3 1.96/20.2 = .0970, t4 2.18/23.8 = .0914
        check(t == 2 || t == 3, "drafter: middling chances stop at 2 or 3 rows");
        check(p.window(ch, 5) <= 3, "drafter: no deeper than the rows pay");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const int t0 = run(p, 0.95f, 0.95f, 200, ds_cost);
        DraftPolicy o(6);
        const int t1 = run(o, 0.95f, 0.45f, 300, ds_cost);   // stated 0.95, accepted 0.45
        check(o.chance_rate(0.95f) < 0.7, "drafter: an overstated chance is calibrated down");
        check(t1 < t0, "drafter: the window shrinks with the calibrated chance");
        (void) ch;
    }
    {
        DraftPolicy p(6), q(6);
        const int t_dear = run(p, 0.75f, 0.75f, 300, ds_cost);
        const int t_cheap = run(q, 0.75f, 0.75f, 300, [](int t) { return 13.0 + 0.8 * (t - 1); });
        check(t_cheap > t_dear, "drafter: cheap rows take more drafts at the same chances");
    }
    {
        DraftPolicy p(4);
        const float ch[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        check(p.window(ch, 2) <= 3, "drafter: never more rows than drafts + 1");
        check(p.window(ch, 5) <= 4, "drafter: never beyond the cap");
        check(p.window(ch, 0) == 1, "drafter: no drafts, one row");
    }
    {
        DraftPolicy p(DraftPolicy::kMaxT);
        const float ch[DraftPolicy::kMaxT - 1] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 200; ++i) {
            const int t = 1 + i % DraftPolicy::kMaxT;
            p.observe(true, t, t - 1, 40, 20.0 + 1.5 * (t - 1));   // copies behind long matches: all accepted, rows cheap
        }
        const DraftPolicy::Pick none = p.choose_window(ch, 7, 0, 0);
        check(!none.lookup && none.t == p.window(ch, 7), "drafter vs lookup: no proposal, the drafter's window");
        const DraftPolicy::Pick k = p.choose_window(ch, 7, 15, 40);
        check(k.lookup && k.t > 8, "drafter vs lookup: a long reliable copy takes a wide window");
        check(p.choose_window(ch, 7, 40, 40).t <= DraftPolicy::kMaxT, "drafter vs lookup: never beyond the cap");
        for (int i = 0; i < 200; ++i) p.observe(true, 6, 0, 4, 20.0 + 1.5 * 5);   // short matches: the first draft fails
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(!p.choose_window(sure, 7, 5, 4).lookup, "drafter vs lookup: a failing short copy loses to sure drafts");
    }
    {   // may_verify: a draft it rules out is in no window of any later chances, and stopping there keeps the window
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool sound = true, same = true;
        int stops = 0, asked = 0;
        for (int pass = 0; pass < 40; ++pass) {
            DraftPolicy p(6);
            const double row = 1.0 + 6.0 * u(rng);   // ms a row on top of a 15 ms round
            for (int i = 0; i < 30 + pass * 7; ++i) {
                float ch[5];
                for (float& c : ch) c = u(rng);
                const int t = p.window(ch, 5);
                int a = 0;
                while (a < t - 1 && u(rng) < ch[a]) ++a;
                p.observe_window(ch, t, a, 15.0 + row * (t - 1));
            }
            for (int k = 0; k < 200; ++k) {
                float ch[5];
                for (float& c : ch) c = u(rng) < 0.3f ? 0.99f + 0.01f * u(rng) : u(rng);
                const int n = 1 + k % 5;
                for (int j = 0; j < n; ++j) {
                    ++asked;
                    if (p.may_verify(ch, j, n)) continue;
                    ++stops;
                    const int cut = p.window(ch, j);   // the drafts made before the stop
                    for (int r = 0; r < 20; ++r) {
                        float full[5];
                        std::copy(ch, ch + 5, full);
                        for (int i = j + 1; i < n; ++i) full[i] = r == 0 ? 1.0f : u(rng);
                        const int t = p.window(full, n);
                        sound = sound && t <= j + 1;
                        same = same && t == cut;
                    }
                    break;
                }
            }
        }
        std::printf("  (may_verify stopped %d of %d asks)\n", stops, asked);
        check(sound, "may_verify: a draft ruled out is in no window of any later chances");
        check(same, "may_verify: the window of the drafts made is the full window");
        check(stops > asked / 10, "may_verify: drafts are ruled out");
        DraftPolicy p(6);
        for (int i = 0; i < 100; ++i) {   // prose-like: a first draft at 0.6, a second at 0.45
            const float ch[5] = {0.6f, 0.45f, 0.45f, 0.45f, 0.45f};
            const int t = p.window(ch, 2);
            p.observe_window(ch, t, i % 5 < 3 ? std::min(1, t - 1) : 0, 16.0 + 4.0 * (t - 1));
        }
        const float lo[2] = {0.6f, 0.2f};
        check(p.window(lo, 2) <= 2 && !p.may_verify(lo, 1, 2), "may_verify: a weak second draft is not made");
        const float none[1] = {0.0f};
        check(!p.may_verify(none, 0, 0) && !p.may_verify(none, 5, 5), "may_verify: no draft past the drafts or the cap");
    }
    {   // an untimed policy ignores round times: the same outcomes give the same picks whatever the clock said
        DraftPolicy fast(8, 0.03, false), slow(8, 0.03, false);
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> acc(0, 5);
        bool same = true;
        for (int i = 0; i < 300; ++i) {
            const int t = 2 + i % 6, a2 = std::min(acc(rng), t - 1), m = 3 + (i * 5) % 40;
            const bool lk = i % 3 == 0;
            fast.observe(lk, t, a2, m, 10.0 + 7.0 * t);
            slow.observe(lk, t, a2, m, 55.0 - 3.0 * t + (i % 11));
            const DraftPolicy::Pick x = fast.choose(t, 5 + i % 9, m), y = slow.choose(t, 5 + i % 9, m);
            same = same && x.lookup == y.lookup && x.t == y.t;
        }
        check(same, "untimed: the picks do not depend on the round times");
    }
    {   // resident vs spilled prior: on-card placement flattens unmeasured row cost; spilled matches the CPU-spilled shape
        DraftPolicy def(DraftPolicy::kMaxT), res(DraftPolicy::kMaxT, 0.03, true, 0.0);
        DraftPolicy spilled(DraftPolicy::kMaxT, 0.03, true, 0.45);
        bool exact = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) exact = exact && def.cost_ms(t) == spilled.cost_ms(t);
        check(exact, "spill prior: spilled off-card share matches the CPU-spilled shape");
        check(res.cost_ms(1) == def.cost_ms(1) && res.cost_ms(8) < spilled.cost_ms(8),
              "spill prior: on-card placement has a flatter unmeasured row cost than spilled");
        const float block[4] = {0.78f, 0.50f, 0.81f, 0.97f};
        check(res.window(block, 4) > spilled.window(block, 4),
              "spill prior: non-monotonic block drafts take a wider window when resident");
        const int learned = run(res, 0.6f, 0.6f, 300, ds_cost);
        check(learned <= 3, "spill prior: measured round times still govern once observed");
    }
    {
        // observe_cost calibrates window cost ratios without altering drafter confidence bins.
        DraftPolicy p(16, 0.03, true, 0.0), cold(16, 0.03, true, 0.0);
        const double q0 = p.chance_rate(0.05f);
        cold.observe_cost(1, 12.0);
        p.observe_cost(1, 12.0);
        for (int i = 0; i < 24; ++i) {
            p.observe_cost(1, 12.0);
            p.observe_cost(3, 12.4);
            p.observe_cost(8, 13.1);
        }
        check(p.cost_ms(8) / p.cost_ms(1) < cold.cost_ms(8) / cold.cost_ms(1) &&
                  p.cost_ms(8) < p.cost_ms(1) * 1.25,
              "observe_cost: learns flat resident cost curve across early windows");
        check(p.chance_rate(0.05f) == q0, "observe_cost: leaves drafter confidence bins untouched");
    }
    {
        // Position-calibrated chance_rate(pos, c): high pos0 acceptance must not over-credit weak pos3/pos4
        // when the drafter states the same confidence across positions, while unseen positions shrink to pooled.
        DraftPolicy p(6, 0.03, true, 0.55);
        const float same_ch[5] = {0.82f, 0.82f, 0.82f, 0.82f, 0.82f};
        check(p.chance_rate(5, 0.82f) == p.chance_rate(0.82f),
              "position chance_rate: unseen position falls back to pooled rate");
        // Conditional acceptance: pos0=0.80, pos1=0.65, pos2=0.60, pos3=0.55, pos4=0.20 (stated 0.82 at every pos).
        static constexpr float kCond[5] = {0.80f, 0.65f, 0.60f, 0.55f, 0.20f};
        std::mt19937 rng(1337);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (int i = 0; i < 1500; ++i) {
            int a = 0;
            while (a < 5 && u(rng) < kCond[a]) ++a;
            p.observe_chances(same_ch, 6, a);
        }
        const double r0 = p.chance_rate(0, 0.82f);
        const double r4 = p.chance_rate(4, 0.82f);
        const double pooled = p.chance_rate(0.82f);
        check(r0 > 0.72 && r4 < 0.35 && r0 - r4 > 0.40 && r4 < pooled - 0.25,
              "position chance_rate: separates weak tail position from strong pos0 at same stated confidence");
        check(p.chance_rate(5, 0.82f) == pooled,
              "position chance_rate: untouched higher position still falls back cleanly to pooled rate");

        // Steep position-decay curve (joint ~73.6 / 44.3 / 26.1 / 17.5 / 8.3%) prunes weak pos5 under spilled cost,
        // while high-acceptance positions keep the full 5-draft window.
        DraftPolicy steep(6, 0.03, true, 0.55), strong(6, 0.03, true, 0.55);
        const float mild_ch[5] = {0.75f, 0.72f, 0.72f, 0.72f, 0.72f};
        static constexpr float kSteepCond[5] = {0.736f, 0.602f, 0.589f, 0.670f, 0.474f};
        static constexpr float kStrongCond[5] = {0.95f, 0.92f, 0.90f, 0.88f, 0.86f};
        for (int i = 0; i < 800; ++i) {
            const int t = 1 + (i % 6);
            steep.observe_cost(t, ds_cost(t));
            strong.observe_cost(t, ds_cost(t));
            int a_st = 0;
            while (a_st < 5 && u(rng) < kSteepCond[a_st]) ++a_st;
            steep.observe_chances(mild_ch, 6, a_st);
            int a_hi = 0;
            while (a_hi < 5 && u(rng) < kStrongCond[a_hi]) ++a_hi;
            strong.observe_chances(mild_ch, 6, a_hi);
        }
        check(steep.window(mild_ch, 5) < 6,
              "position window: prunes unprofitable pos5 on steep position-decay acceptance curve");
        check(strong.window(mild_ch, 5) == 6,
              "position window: keeps full 5-draft window when all positions have high acceptance");
    }
    {   // EntropyGovernor: deterministic low-entropy stretch ramps cleanly to max_k
        const float calm_p[4] = {0.985f, 0.010f, 0.003f, 0.002f};
        const EntropySignal calm = EntropySignal::from_top_probs(calm_p, 4);
        check(calm.valid && calm.entropy_bits < 0.20f && calm.margin > 0.95f,
              "entropy gov: calm signal has low entropy and high margin");
        EntropyGovernor g1 = EntropyGovernor::init(1, 7, 2);
        EntropyGovernor g2 = EntropyGovernor::init(1, 7, 2);
        const uint32_t want[12] = {2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7};
        bool ramp_ok = true;
        for (int i = 0; i < 12; ++i) {
            const uint32_t k1 = g1.observe(calm);
            const uint32_t k2 = g2.observe(calm);
            ramp_ok = ramp_ok && k1 == want[i] && k1 == k2;
        }
        check(ramp_ok && g1.stretches == 5 && g1.fork_throttles == 0 && g1.fail_closed_events == 0 &&
                  g1.last_regime == EntropyRegime::Calm,
              "entropy gov: deterministic low-entropy stretch ramps cleanly to max_k");
    }
    {   // EntropyGovernor: bimodal fork and high entropy throttle immediately to min_k, then recover with hysteresis
        const float calm_p[4] = {0.99f, 0.005f, 0.003f, 0.002f};
        const float fork_p[4] = {0.49f, 0.48f, 0.02f, 0.01f};
        const float unif_p[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        const float flat_p[4] = {0.10f, 0.10f, 0.10f, 0.10f};
        const EntropySignal calm = EntropySignal::from_top_probs(calm_p, 4);
        const EntropySignal fork = EntropySignal::from_top_probs(fork_p, 4);
        const EntropySignal unif = EntropySignal::from_top_probs(unif_p, 4);
        const EntropySignal flat = EntropySignal::from_top_probs(flat_p, 4);
        check(fork.valid && fork.is_bimodal_fork(EntropyPolicy{}), "entropy gov: bimodal fork classified");
        check(unif.valid && unif.entropy_bits >= 1.99f && flat.valid && flat.entropy_bits >= 3.30f,
              "entropy gov: uniform and flat tail yield high entropy");
        bool fork_ok = true;
        for (uint32_t min_k : {1u, 0u}) {
            EntropyGovernor g = EntropyGovernor::init(min_k, 6, 2);
            for (int i = 0; i < 10; ++i) g.observe(calm);
            fork_ok = fork_ok && g.current_k == 6;
            fork_ok = fork_ok && g.observe(fork) == min_k && g.last_regime == EntropyRegime::BimodalFork &&
                      g.fork_throttles == 1 && g.is_throttled();
            fork_ok = fork_ok && g.observe(calm) == min_k && g.observe(calm) == min_k &&
                      g.observe(calm) == min_k + 1 && !g.is_throttled();
        }
        check(fork_ok, "entropy gov: bimodal fork throttles to min_k and recovers after recover_streak");

        EntropyGovernor g = EntropyGovernor::init(1, 6, 3);
        for (int i = 0; i < 8; ++i) g.observe(calm);
        check(g.current_k == 6 && g.observe(unif) == 1, "entropy gov: uniform distribution throttles to min_k");
        for (int i = 0; i < 10; ++i) g.observe(calm);
        check(g.current_k >= 4 && g.observe(flat) == 1 && g.last_regime == EntropyRegime::HighEntropy &&
                  g.entropy_throttles >= 1,
              "entropy gov: flat tail triggers HighEntropy throttle");
    }
    {   // EntropyGovernor: malformed / non-finite signals and invalid policies fail closed
        const float calm_p[4] = {0.99f, 0.005f, 0.003f, 0.002f};
        const EntropySignal calm = EntropySignal::from_top_probs(calm_p, 4);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        auto f32_to_bf16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            return (uint16_t) (u >> 16);
        };
        const float p_nan[2] = {nan, 0.5f};
        const float p_pinf[2] = {pinf, 0.1f};
        const float p_neg[2] = {-0.05f, 1.0f};
        const float p_zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float p_over[2] = {0.80f, 0.80f};
        const float l_nan[2] = {nan, 1.0f};
        const float l_pinf[2] = {pinf, 1.0f};
        const float l_ninf[2] = {ninf, ninf};
        const uint16_t bf_nan[2] = {0x7fc0u, f32_to_bf16(1.0f)};
        const uint16_t bf_pinf[2] = {0x7f80u, f32_to_bf16(1.0f)};
        const EntropySignal bads[] = {
            EntropySignal::from_top_probs(nullptr, 0),
            EntropySignal::from_top_probs(p_nan, 2),
            EntropySignal::from_top_probs(p_pinf, 2),
            EntropySignal::from_top_probs(p_neg, 2),
            EntropySignal::from_top_probs(p_zero, 4),
            EntropySignal::from_top_probs(p_over, 2),
            EntropySignal::from_logits(nullptr, 0),
            EntropySignal::from_logits(l_nan, 2),
            EntropySignal::from_logits(l_pinf, 2),
            EntropySignal::from_logits(l_ninf, 2),
            EntropySignal::from_bf16_logits(bf_nan, 2),
            EntropySignal::from_bf16_logits(bf_pinf, 2),
            EntropySignal::from_confidence(0.0f),
            EntropySignal::from_confidence(nan),
            EntropySignal{nan, 0.0f, 1.0f, 0.1f, true},
        };
        EntropyGovernor g = EntropyGovernor::init(1, 6, 3);
        bool bad_ok = true;
        for (const EntropySignal& bad : bads) {
            for (int i = 0; i < 8; ++i) g.observe(calm);
            bad_ok = bad_ok && g.current_k >= 3 && g.observe(bad) == 1 &&
                     g.last_regime == EntropyRegime::FailClosed && g.is_throttled();
        }
        check(bad_ok && g.fail_closed_events == sizeof(bads) / sizeof(bads[0]),
              "entropy gov: NaN/Inf/degenerate inputs fail closed to min_k");
        EntropyPolicy bad_pol;
        bad_pol.stretch_entropy_bits = nan;
        EntropyGovernor g_bad = EntropyGovernor::init(1, 6, 3, bad_pol);
        check(g_bad.observe(calm) == 1 && g_bad.last_regime == EntropyRegime::FailClosed,
              "entropy gov: invalid policy fails closed");
    }
    {   // EntropyGovernor: hysteresis bounds oscillation and f32/bf16 logit extraction matches
        const float calm_p[4] = {0.99f, 0.005f, 0.003f, 0.002f};
        const float neut_p[4] = {0.72f, 0.18f, 0.06f, 0.04f};
        const float fork_p[4] = {0.49f, 0.48f, 0.02f, 0.01f};
        const EntropySignal calm = EntropySignal::from_top_probs(calm_p, 4);
        const EntropySignal neut = EntropySignal::from_top_probs(neut_p, 4);
        const EntropySignal fork = EntropySignal::from_top_probs(fork_p, 4);

        EntropyGovernor g_alt = EntropyGovernor::init(1, 6, 3);
        int changes = 0;
        uint32_t prev = g_alt.current_k;
        for (int i = 0; i < 20; ++i) {
            const uint32_t k = g_alt.observe(i % 2 == 0 ? calm : neut);
            if (k != prev) ++changes;
            prev = k;
        }
        check(changes == 0, "entropy gov: choppy calm/neutral does not oscillate");

        EntropyGovernor g_chop = EntropyGovernor::init(1, 6, 3);
        bool chop_ok = g_chop.observe(fork) == 1;
        for (int i = 0; i < 20; ++i) chop_ok = chop_ok && g_chop.observe(i % 2 == 0 ? calm : fork) == 1;
        check(chop_ok, "entropy gov: choppy calm/fork stays throttled");

        EntropyGovernor g_cool = EntropyGovernor::init(1, 6, 2);
        for (int i = 0; i < 10; ++i) g_cool.observe(calm);
        bool cool_ok = g_cool.current_k == 6;
        for (int i = 0; i < 24; ++i) g_cool.observe(neut);
        check(cool_ok && g_cool.current_k == 2, "entropy gov: neutral span cools elevated K back to baseline");

        auto f32_to_bf16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            return (uint16_t) (u >> 16);
        };
        const float logits[5] = {10.0f, 0.0f, 0.0f, 0.0f, -std::numeric_limits<float>::infinity()};
        const uint16_t bf16[5] = {f32_to_bf16(10.0f), f32_to_bf16(0.0f), f32_to_bf16(0.0f), f32_to_bf16(0.0f),
                                  0xff80u};
        const EntropySignal sf = EntropySignal::from_logits(logits, 5);
        const EntropySignal sb = EntropySignal::from_bf16_logits(bf16, 5);
        check(sf.valid && sb.valid && std::fabs(sf.top1 - sb.top1) < 1e-4f &&
                  std::fabs(sf.entropy_bits - sb.entropy_bits) < 1e-3f,
              "entropy gov: f32 and bf16 logit signals agree");
    }
    {   // DraftPolicy + EntropyGovernor integration: fork throttles neural window while suffix lookup stays lossless
        DraftPolicy p(8, 0.03, true, 0.0);
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        for (int i = 0; i < 40; ++i) p.observe_cost(1 + (i % 8), 12.0 + 0.8 * (i % 8));
        check(p.window(sure, 7) == 8, "draft policy entropy: full window before fork");

        const float fork_p[4] = {0.50f, 0.47f, 0.02f, 0.01f};
        check(p.observe_entropy(EntropySignal::from_top_probs(fork_p, 4)) == 1 && p.governed_max_t() == 2,
              "draft policy entropy: fork throttles governed_max_t to 2 (K=1)");
        check(p.window(sure, 7) <= 2 && !p.may_verify(sure, 1, 7),
              "draft policy entropy: window and may_verify respect throttled ceiling");
        check(p.choose(6, 0, 0).t == 2, "draft policy entropy: MTP choose clamps to governed_max_t");
        // High-confidence verbatim suffix copy still overrides throttled neural drafter.
        for (int i = 0; i < 30; ++i) p.observe(true, 8, 7, 40, 12.0 + 0.8 * 7);
        const DraftPolicy::Pick lpk = p.choose_window(sure, 7, 7, 40);
        check(lpk.lookup && lpk.t == 8, "draft policy entropy: confident suffix lookup is not blocked by neural fork");

        // Sustained calm signals stretch back to full window cleanly.
        const float calm_p[4] = {0.99f, 0.005f, 0.003f, 0.002f};
        const EntropySignal calm = EntropySignal::from_top_probs(calm_p, 4);
        for (int i = 0; i < 20; ++i) p.observe_entropy(calm);
        check(p.governed_max_t() == 8 && p.window(sure, 7) == 8,
              "draft policy entropy: sustained calm stretches back to max_t");

        // Neutral recovery: after a fork drops current_k below baseline_k, sustained Neutral steps recover
        // current_k back up to baseline_k (without stretching above baseline_k or getting stuck at min_k=1).
        const float neut_p[4] = {0.72f, 0.18f, 0.06f, 0.04f};
        const EntropySignal neut = EntropySignal::from_top_probs(neut_p, 4);
        EntropyGovernor g_rec = EntropyGovernor::init(1, 6, 4);
        check(g_rec.observe(EntropySignal::from_top_probs(fork_p, 4)) == 1 && g_rec.is_throttled(),
              "entropy gov: neutral recovery starts from fork-throttled min_k=1");
        for (int i = 0; i < 20; ++i) g_rec.observe(neut);
        check(g_rec.current_k == 4 && !g_rec.is_throttled(),
              "entropy gov: sustained neutral steps recover current_k back to baseline_k");

        // Shared DraftPolicy isolation: observe_chances() must NEVER activate entropy_gov_ or lock sibling
        // concurrent slots to min_k=1 when one slot encounters low-confidence drafts.
        DraftPolicy shared(6, 0.03, true, 0.0);
        const float low_ch[5] = {0.45f, 0.40f, 0.35f, 0.30f, 0.25f};
        const float hi_ch[5] = {0.95f, 0.94f, 0.93f, 0.92f, 0.91f};
        for (int i = 0; i < 60; ++i) {
            shared.observe_cost(1 + (i % 6), 12.0 + 0.8 * (i % 6));
            shared.observe_chances(low_ch, 6, 0);
            shared.observe_chances(hi_ch, 6, 5);
        }
        check(!shared.entropy_governor().has_observed && shared.governed_max_t() == 6 &&
                  shared.window(hi_ch, 5) == 6 && shared.window(low_ch, 5) <= 2,
              "draft policy shared: observe_chances does not poison concurrent slots via entropy_gov_");
    }
    {   // Rao-Blackwellized acceptance_prob helpers and fail-closed edge cases
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        check(acceptance_prob(0.8f, 0.4f) == 1.0f && acceptance_prob(0.4f, 0.4f) == 1.0f,
              "rb alpha: p >= q > 0 clamps to 1.0");
        check(std::fabs(acceptance_prob(0.3f, 0.6f) - 0.5f) < 1e-6f,
              "rb alpha: 0 < p < q returns exact p / q");
        check(acceptance_prob(0.0f, 0.5f) == 0.0f && acceptance_prob(0.5f, 0.0f) == 0.0f &&
                  acceptance_prob(-0.1f, 0.5f) == 0.0f && acceptance_prob(nan, 0.5f) == 0.0f &&
                  acceptance_prob(0.5f, nan) == 0.0f && acceptance_prob(inf, 0.5f) == 0.0f &&
                  acceptance_prob(0.5f, inf) == 0.0f,
              "rb alpha: non-positive or non-finite p/q fail closed to 0.0");
        const float pt[4] = {0.9f, 0.3f, 0.0f, 0.5f};
        const float qd[4] = {0.5f, 0.6f, 0.4f, 0.0f};
        float out_a[4] = {};
        compute_acceptance_probs(pt, qd, 4, out_a);
        check(out_a[0] == 1.0f && std::fabs(out_a[1] - 0.5f) < 1e-6f && out_a[2] == 0.0f && out_a[3] == 0.0f,
              "rb alpha: compute_acceptance_probs vectorizes min(1, p/q)");
        float ga[5] = {};
        greedy_acceptance_probs(5, 2, ga);
        check(ga[0] == 1.0f && ga[1] == 1.0f && ga[2] == 0.0f && ga[3] == 0.0f && ga[4] == 0.0f,
              "rb alpha: greedy_acceptance_probs emits exact {1, 0} prefix");
    }
    {   // Non-circular greedy parity: compare DraftPolicy::observe_window and observe_window_rb (with
        // greedy {0, 1} alpha) against an independent reference implementation of the pre-RB binary equations.
        static constexpr float kRefEdges[] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
        auto ref_bin = [](float c) {
            int b = 0;
            while (b < 8 && c >= kRefEdges[b]) ++b;
            return b;
        };
        double ref_c_ok[9] = {}, ref_c_n[9] = {};
        double ref_cp_ok[8][9] = {}, ref_cp_n[8][9] = {};
        auto ref_rate = [&](int pos, float c) {
            const int b = ref_bin(c);
            const int p = std::clamp(pos, 0, 7);
            const double cl = std::clamp((double) c, 0.0, 1.0);
            const double pooled = (ref_c_ok[b] + 10.0 * cl) / (ref_c_n[b] + 10.0);
            return (ref_cp_ok[p][b] + 4.0 * pooled) / (ref_cp_n[p][b] + 4.0);
        };

        DraftPolicy legacy(6, 0.03, true, 0.45), rb(6, 0.03, true, 0.45);
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool exact = true;
        for (int step = 0; step < 200; ++step) {
            float ch[5];
            for (float& c : ch) c = 0.25f + 0.74f * u(rng);
            const int t_leg = legacy.window(ch, 5);
            const int t_rb = rb.window(ch, 5);
            exact = exact && t_leg == t_rb;
            int a = 0;
            while (a < t_leg - 1 && u(rng) < ch[a]) ++a;
            const double ms = ds_cost(t_leg);
            float ga[5] = {};
            greedy_acceptance_probs(t_leg - 1, a, ga);
            legacy.observe_window(ch, t_leg, a, ms);
            rb.observe_window_rb(ch, ga, t_rb, ms);
            const int tested = std::min(t_leg - 1, a + 1);
            for (int i = 0; i < tested; ++i) {
                const int b = ref_bin(ch[i]);
                const int p = std::clamp(i, 0, 7);
                const double hit = i < a ? 1.0 : 0.0;
                ref_c_ok[b] = 0.98 * ref_c_ok[b] + hit;
                ref_c_n[b] = 0.98 * ref_c_n[b] + 1.0;
                ref_cp_ok[p][b] = 0.98 * ref_cp_ok[p][b] + hit;
                ref_cp_n[p][b] = 0.98 * ref_cp_n[p][b] + 1.0;
            }
            for (int pos = 0; pos < 5; ++pos) {
                const double r_ref = ref_rate(pos, ch[pos]);
                exact = exact && legacy.chance_rate(pos, ch[pos]) == r_ref && rb.chance_rate(pos, ch[pos]) == r_ref;
                exact = exact && legacy.may_verify(ch, pos, 5) == rb.may_verify(ch, pos, 5);
            }
            exact = exact && legacy.cost_ms(t_leg) == rb.cost_ms(t_rb);
        }
        // Negative accepted count must be a no-op (matching legacy tested = min(t-1, accepted+1) == 0).
        const float probe_ch[5] = {0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
        const double before_neg = legacy.chance_rate(0, 0.75f);
        legacy.observe_chances(probe_ch, 6, -1);
        check(exact && legacy.chance_rate(0, 0.75f) == before_neg,
              "rb greedy parity: matches independent legacy binary reference bit-for-bit (incl. accepted < 0)");
    }
    {   // Variance reduction: Rao-Blackwellized min(1, p/q) updates converge strictly closer to true
        // acceptance probabilities than binary {0, 1} updates over 20 stochastic steps (global + per-request)
        static constexpr float kStated[5] = {0.92f, 0.92f, 0.92f, 0.92f, 0.92f};
        static constexpr float kTrueMean[5] = {0.72f, 0.65f, 0.58f, 0.52f, 0.48f};
        constexpr int kTrials = 120;
        constexpr int kSteps = 20;
        std::mt19937 rng(9001);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        double rb_mse[5] = {}, bin_mse[5] = {};
        double rb_req_mse[5] = {}, bin_req_mse[5] = {};
        for (int tr = 0; tr < kTrials; ++tr) {
            DraftPolicy p_rb(6, 0.03, true, 0.5), p_bin(6, 0.03, true, 0.5);
            RequestSpecCalibration c_rb, c_bin;
            for (int s = 0; s < kSteps; ++s) {
                float alpha[5];
                int accepted = 0;
                bool alive = true;
                for (int i = 0; i < 5; ++i) {
                    // Realistic stochastic proposal/target ratio centered at kTrueMean[i]
                    const float q = 0.55f + 0.35f * u(rng);
                    const float jitter = (u(rng) - 0.5f) * 0.24f;
                    const float target_alpha = std::clamp(kTrueMean[i] + jitter, 0.05f, 0.98f);
                    const float p = target_alpha * q;
                    alpha[i] = acceptance_prob(p, q);
                    if (alive) {
                        if (u(rng) < alpha[i]) ++accepted;
                        else alive = false;
                    }
                }
                p_rb.observe_chances_rb(kStated, alpha, 5, &c_rb);
                p_bin.observe_chances(kStated, 6, accepted, &c_bin);
            }
            for (int i = 0; i < 5; ++i) {
                const double e_rb = p_rb.chance_rate(i, kStated[i]) - (double) kTrueMean[i];
                const double e_bin = p_bin.chance_rate(i, kStated[i]) - (double) kTrueMean[i];
                rb_mse[i] += e_rb * e_rb;
                bin_mse[i] += e_bin * e_bin;
                const double er_rb = p_rb.chance_rate(i, kStated[i], &c_rb) - (double) kTrueMean[i];
                const double er_bin = p_bin.chance_rate(i, kStated[i], &c_bin) - (double) kTrueMean[i];
                rb_req_mse[i] += er_rb * er_rb;
                bin_req_mse[i] += er_bin * er_bin;
            }
        }
        bool all_better = true, req_all_better = true;
        double sum_rb = 0.0, sum_bin = 0.0, sum_req_rb = 0.0, sum_req_bin = 0.0;
        for (int i = 0; i < 5; ++i) {
            rb_mse[i] /= kTrials;
            bin_mse[i] /= kTrials;
            rb_req_mse[i] /= kTrials;
            bin_req_mse[i] /= kTrials;
            all_better = all_better && rb_mse[i] < bin_mse[i];
            req_all_better = req_all_better && rb_req_mse[i] < bin_req_mse[i];
            sum_rb += rb_mse[i];
            sum_bin += bin_mse[i];
            sum_req_rb += rb_req_mse[i];
            sum_req_bin += bin_req_mse[i];
        }
        std::printf("  (RB 20-step MSE: global %.5f vs bin %.5f; two-level %.5f vs bin %.5f)\n",
                    sum_rb / 5.0, sum_bin / 5.0, sum_req_rb / 5.0, sum_req_bin / 5.0);
        check(all_better && sum_rb < 0.40 * sum_bin,
              "rb variance: global RB updates beat binary MSE at every depth over 20 steps");
        check(req_all_better && sum_req_rb < 0.10 * sum_bin,
              "rb variance: two-level RB updates beat binary MSE at every depth over 20 steps");
    }
    {   // Two-level per-request isolation, shrinkage to global prior, and slot reset
        DraftPolicy shared(6, 0.03, true, 0.55);
        for (int i = 0; i < 40; ++i) shared.observe_cost(1 + (i % 6), ds_cost(1 + (i % 6)));
        const float ch[5] = {0.78f, 0.78f, 0.78f, 0.78f, 0.78f};
        const float mid_alpha[5] = {0.65f, 0.65f, 0.65f, 0.65f, 0.65f};
        for (int i = 0; i < 60; ++i) shared.observe_chances_rb(ch, mid_alpha, 5);

        RequestSpecCalibration* cal_a = shared.slot_calibration(0);   // high-acceptance code
        RequestSpecCalibration* cal_b = shared.slot_calibration(1);   // low-acceptance high-temp prose
        RequestSpecCalibration* cal_c = shared.slot_calibration(2);   // fresh slot
        check(cal_a != nullptr && cal_b != nullptr && cal_c != nullptr &&
                  shared.slot_calibration(-1) == nullptr &&
                  shared.slot_calibration(DraftPolicy::kMaxCalSlots) == nullptr,
              "slot cal: valid slots allocate cleanly and out-of-range ids return null");
        check(cal_c->empty() && shared.chance_rate(0, 0.78f, cal_c) == shared.chance_rate(0, 0.78f),
              "slot cal: fresh slot starts identically at the global prior");

        // Smooth shrinkage check: a single extreme step on a fresh slot must not jump wildly to 0 or 1.
        RequestSpecCalibration one_step;
        const float zero_a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const double g0_before = shared.chance_rate(0, 0.78f);
        shared.observe_chances_rb(ch, zero_a, 1, &one_step);
        const double after_one = shared.chance_rate(0, 0.78f, &one_step);
        check(after_one < g0_before && after_one > 0.70 * g0_before,
              "slot cal: pseudo-count shrinkage damps single-step noise smoothly");

        // Interleave Slot A (code, alpha=0.95) and Slot B (prose, alpha=0.30) on the same shared policy.
        const float code_a[5] = {0.95f, 0.94f, 0.93f, 0.92f, 0.90f};
        const float prose_a[5] = {0.30f, 0.28f, 0.25f, 0.22f, 0.20f};
        for (int s = 0; s < 35; ++s) {
            shared.observe_chances_rb(ch, code_a, 5, cal_a);
            shared.observe_chances_rb(ch, prose_a, 5, cal_b);
        }
        const double ra0 = shared.chance_rate(0, 0.78f, cal_a);
        const double rb0 = shared.chance_rate(0, 0.78f, cal_b);
        const double rc0 = shared.chance_rate(0, 0.78f, cal_c);
        const int wa = shared.window(ch, 5, cal_a);
        const int wb = shared.window(ch, 5, cal_b);
        check(ra0 > 0.86 && rb0 < 0.42 && rc0 > rb0 + 0.15 && rc0 < ra0 - 0.15 &&
                  rc0 == shared.chance_rate(0, 0.78f),
              "slot cal: Slot A (code) and Slot B (prose) diverge while fresh Slot C stays at global prior");
        check(wa == 6 && wb <= 2 && wa > wb,
              "slot cal: per-request calibration widens code window and narrows prose window");

        // Slot reset clears state cleanly so a reused slot starts back at the global prior.
        shared.reset_slot(0);
        check(cal_a->empty() && cal_a->factor(0) == 1.0 &&
                  shared.chance_rate(0, 0.78f, cal_a) == shared.chance_rate(0, 0.78f),
              "slot cal: reset_slot restores fresh global-prior state cleanly");
        shared.reset_slot(-1);
        shared.reset_slot(DraftPolicy::kMaxCalSlots + 5);
    }
    {   // Unobserved deeper draft positions inherit deepest observed shallower calibration factor (not 1.0)
        // and exponential ~128-token half-life adapts cleanly across mid-request regime shifts.
        DraftPolicy p(6, 0.03, true, 0.55);
        const float ch[5] = {0.82f, 0.82f, 0.82f, 0.82f, 0.82f};
        const float prior_a[5] = {0.80f, 0.80f, 0.80f, 0.80f, 0.80f};
        for (int i = 0; i < 80; ++i) p.observe_chances_rb(ch, prior_a, 5);

        RequestSpecCalibration low_cal;
        const float low_two[2] = {0.35f, 0.30f};
        for (int i = 0; i < 30; ++i) p.observe_chances_rb(ch, low_two, 2, &low_cal);
        check(low_cal.pos_weight(0) > 0.0 && low_cal.pos_weight(1) > 0.0 &&
                  low_cal.pos_weight(2) == 0.0 && low_cal.pos_weight(3) == 0.0 && low_cal.pos_weight(4) == 0.0,
              "depth inherit: deeper positions remain strictly unobserved when only depths 0..1 run");
        const double f1 = low_cal.factor(1);
        check(f1 < 0.65 && low_cal.factor(2) == f1 && low_cal.factor(3) == f1 && low_cal.factor(4) == f1 &&
                  p.chance_rate(2, 0.82f, &low_cal) < 0.52,
              "depth inherit: unobserved deeper positions inherit deepest observed shallower factor (not 1.0)");

        // Upward inheritance when shallow depths outperform global prior.
        DraftPolicy p_lo(6, 0.03, true, 0.55);
        const float weak_prior[5] = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f};
        for (int i = 0; i < 80; ++i) p_lo.observe_chances_rb(ch, weak_prior, 5);
        RequestSpecCalibration hi_cal;
        const float hi_two[2] = {0.95f, 0.94f};
        for (int i = 0; i < 30; ++i) p_lo.observe_chances_rb(ch, hi_two, 2, &hi_cal);
        check(hi_cal.factor(1) > 1.35 && hi_cal.factor(2) == hi_cal.factor(1) &&
                  p_lo.chance_rate(2, 0.82f, &hi_cal) > 0.72,
              "depth inherit: upward shallow calibration propagates cleanly to unobserved deeper depths");

        // Half-life decay: isolated against a frozen global prior (pred = 0.80) so decay is verified
        // independently of global DraftPolicy movement, plus T == 1 drought recovery (no permanent freeze).
        {
            RequestSpecCalibration iso;
            const double pr[2] = {0.80, 0.80};
            const double al[2] = {0.20, 0.20};
            const double wp[2] = {1.0, 0.20};
            iso.observe_weighted(pr, al, wp, 2, 1.0);
            const double w0_init = iso.pos_weight(0);
            const double f1_init = iso.factor(1);
            check(iso.pos_weight(2) == 0.0 && iso.factor(2) == f1_init && f1_init < 1.0,
                  "isolated depth inherit: frozen-prior unobserved depth inherits shallower factor");
            iso.decay_tokens(128.0);
            check(std::fabs(iso.pos_weight(0) - 0.5 * w0_init) < 1e-9,
                  "isolated half-life: pos_weight halves identically after 128 tokens");
        }
        {
            // T == 1 freeze/deadlock prevention: drive one slot down to T == 1 with repeated zero-alpha drafts
            // while healthy traffic keeps the global prior warm, then observe T == 1 rounds on that slot;
            // per-request calibration must decay back toward 1.0 and unfreeze drafting automatically.
            DraftPolicy p_rec(6, 0.03, true, 0.55);
            for (int i = 0; i < 40; ++i) p_rec.observe_cost(1 + (i % 6), ds_cost(1 + (i % 6)));
            const float good_a[5] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
            for (int i = 0; i < 80; ++i) p_rec.observe_chances_rb(ch, good_a, 5);
            RequestSpecCalibration rec_cal, healthy_cal;
            const float zero_a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 25; ++i) {
                p_rec.observe_window_rb(ch, zero_a, 2, ds_cost(2), &rec_cal);
                p_rec.observe_window_rb(ch, good_a, 6, ds_cost(6), &healthy_cal);
            }
            const int t_frozen = p_rec.window(ch, 5, &rec_cal);
            for (int i = 0; i < 400; ++i) {
                p_rec.observe_window_rb(nullptr, nullptr, 1, ds_cost(1), &rec_cal);
                if (i % 8 == 0) p_rec.observe_window_rb(ch, good_a, 6, ds_cost(6), &healthy_cal);
            }
            const int t_recovered = p_rec.window(ch, 5, &rec_cal);
            check(t_frozen == 1 && t_recovered > 1 && rec_cal.factor(0) > 0.60,
                  "no freeze: T == 1 rounds decay calibration smoothly back toward global prior");
        }
        RequestSpecCalibration shift_cal;
        const float hi5[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const float lo5[5] = {0.25f, 0.25f, 0.25f, 0.25f, 0.25f};
        for (int i = 0; i < 40; ++i) p_lo.observe_chances_rb(ch, hi5, 5, &shift_cal);
        const double before_shift = p_lo.chance_rate(0, 0.82f, &shift_cal);
        for (int i = 0; i < 160; ++i) p_lo.observe_chances_rb(ch, lo5, 5, &shift_cal);
        const double after_shift = p_lo.chance_rate(0, 0.82f, &shift_cal);
        check(before_shift > 0.85 && after_shift < 0.35,
              "half-life decay: mid-request regime switch adapts down cleanly via exponential decay");
    }
    {   // may_verify soundness with per-request RequestSpecCalibration
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        DraftPolicy p(6, 0.03, true, 0.45);
        for (int i = 0; i < 40; ++i) p.observe_cost(1 + (i % 6), ds_cost(1 + (i % 6)));
        RequestSpecCalibration cals[3];
        const float ch_cal[5] = {0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
        const float hi[5] = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
        const float lo[2] = {0.32f, 0.28f};
        for (int i = 0; i < 25; ++i) {
            p.observe_chances_rb(ch_cal, hi, 5, &cals[0]);
            p.observe_chances_rb(ch_cal, lo, 2, &cals[1]);
        }
        bool sound = true, same = true;
        for (int ci = 0; ci < 3; ++ci) {
            for (int k = 0; k < 150; ++k) {
                float ch[5];
                for (float& c : ch) c = u(rng) < 0.25f ? 0.98f + 0.02f * u(rng) : u(rng);
                const int n = 1 + (k % 5);
                for (int j = 0; j < n; ++j) {
                    if (p.may_verify(ch, j, n, &cals[ci])) continue;
                    const int cut = p.window(ch, j, &cals[ci]);
                    for (int r = 0; r < 10; ++r) {
                        float full[5];
                        std::copy(ch, ch + 5, full);
                        for (int i = j + 1; i < n; ++i) full[i] = r == 0 ? 1.0f : u(rng);
                        const int t = p.window(full, n, &cals[ci]);
                        sound = sound && t <= j + 1;
                        same = same && t == cut;
                    }
                    break;
                }
            }
        }
        check(sound && same, "may_verify: sound and exact under per-request RequestSpecCalibration");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
