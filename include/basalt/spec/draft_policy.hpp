// include/basalt/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window? And for a
// drafter that states each draft's chance, how many of its drafts?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times: a scale that follows every round times a base per window size that follows that size's rounds (sizes not
// measured lately are inferred from the ones that were, or scaled by a prior shape), so the policy adapts to the
// machine and the context length, and the costs of sizes not taken lately move with the ones taken. It only chooses which drafts to verify: the output is unchanged.
//
// A drafter that makes all its drafts in one pass and states each one's chance of acceptance (a block drafter with a
// confidence head) lets the window be chosen after the drafts are known, from the same costs:
//
//   drafter E(t) = 1 + q(c_0) + q(c_0) q(c_1) + ... (t - 1 terms), q = the acceptance rate of drafts whose stated chance
//           was about c (decayed counts per chance bin, the stated chance as the prior), at the measured cost of t
//
// and the window is the t with the most E(t) per millisecond. A row costs what it costs on this machine (more distinct
// experts on the CPU with every row where RAM holds many), so a window grows only where its drafts pay.
#pragma once

#include "basalt/spec/entropy_governor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>

namespace basalt::spec {

/// Exact Leviathan/Chen conditional acceptance probability alpha = clamp(p(tok) / q(tok), 0, 1) for stochastic
/// speculative verification (temp > 0). Matches `drawn_pick` in sampler_tail.cuh for all finite probabilities;
/// fails closed to 0.0f on any non-finite or non-positive input.
inline float acceptance_prob(float p_target, float q_draft) {
    if (!std::isfinite(p_target) || !std::isfinite(q_draft) || p_target <= 0.0f || q_draft <= 0.0f) return 0.0f;
    if (p_target >= q_draft) return 1.0f;
    return std::clamp(p_target / q_draft, 0.0f, 1.0f);
}

/// Computes exact conditional acceptance probabilities alpha_i = min(1, p_i / q_i) into `alpha_out[0..n)`.
inline void compute_acceptance_probs(const float* p_target, const float* q_draft, int n, float* alpha_out) {
    if (!alpha_out || n <= 0) return;
    for (int i = 0; i < n; ++i) {
        const float p = p_target ? p_target[i] : 0.0f;
        const float q = q_draft ? q_draft[i] : 0.0f;
        alpha_out[i] = acceptance_prob(p, q);
    }
}

/// Computes exact greedy {0.0f, 1.0f} acceptance indicators for `accepted` accepted drafts in a window of
/// `n_drafts` drafts: 1.0f for i < accepted, 0.0f for i >= accepted.
inline void greedy_acceptance_probs(int n_drafts, int accepted, float* alpha_out) {
    if (!alpha_out || n_drafts <= 0) return;
    const int a = std::clamp(accepted, 0, n_drafts);
    for (int i = 0; i < n_drafts; ++i) alpha_out[i] = i < a ? 1.0f : 0.0f;
}

/// Lightweight per-request speculative acceptance calibration state (level 2 of two-level calibration).
/// Tracks exponentially decayed (~128-token half-life) observed vs. global-prior predicted acceptance at each
/// draft depth, shrunk smoothly toward the global prior (1.0 at depth 0, and hierarchically toward the deepest
/// observed shallower depth at deeper positions) via pseudo-count weight `kPriorWeight`.
///
/// New or reset requests start immediately at factor 1.0 (the global DraftPolicy prior) and adapt rapidly to
/// their own regime (e.g. strict JSON/code vs. high-temp prose) without polluting sibling concurrent slots.
/// Unobserved deeper positions inherit the deepest observed shallower calibration factor rather than 1.0.
class RequestSpecCalibration {
public:
    static constexpr int kMaxPos = 8;
    static constexpr double kHalfLifeTokens = 128.0;
    static constexpr double kPriorWeight = 6.0;
    static constexpr double kMaxFactor = 8.0;

    void reset() {
        weight_.fill(0.0);
        obs_acc_.fill(0.0);
        pred_acc_.fill(0.0);
        observed_tokens_ = 0.0;
    }

    /// True before any verify step has been recorded since construction or last reset().
    bool empty() const { return observed_tokens_ <= 0.0; }
    /// Cumulative undecayed tokens observed since last reset() (use pos_weight(pos) for decayed effective weight).
    double observed_tokens() const { return observed_tokens_; }

    /// Decay all per-depth statistics by `tokens` generated tokens without adding draft evidence
    /// (prevents permanent T == 1 calibration freeze by letting weights decay smoothly back to global prior).
    void decay_tokens(double tokens) {
        const double dt = (std::isfinite(tokens) && tokens > 0.0) ? tokens : 1.0;
        const double decay = std::pow(0.5, dt / kHalfLifeTokens);
        for (int p = 0; p < kMaxPos; ++p) {
            weight_[(size_t) p] *= decay;
            obs_acc_[(size_t) p] *= decay;
            pred_acc_[(size_t) p] *= decay;
        }
        observed_tokens_ += dt;
    }

    double pos_weight(int pos) const {
        const int p = std::clamp(pos, 0, kMaxPos - 1);
        return weight_[(size_t) p];
    }

    /// Multiplicative calibration factor for draft position `pos` (0-based) relative to the global prior.
    /// Fresh requests return 1.0; unobserved deeper positions inherit the deepest observed shallower factor.
    double factor(int pos) const {
        const int limit = std::clamp(pos, 0, kMaxPos - 1);
        double f = 1.0;
        for (int p = 0; p <= limit; ++p) {
            const double w = weight_[(size_t) p];
            if (w > 1e-9) {
                const double mean_pred = std::max(pred_acc_[(size_t) p] / w, 1e-4);
                const double mean_obs = std::clamp(obs_acc_[(size_t) p] / w, 0.0, 1.0);
                const double raw_factor = std::clamp(mean_obs / mean_pred, 0.0, kMaxFactor);
                const double shrink = w / (w + kPriorWeight);
                f = f + shrink * (raw_factor - f);
            }
        }
        return f;
    }

    /// Calibrated acceptance rate at draft position `pos` given global prior rate `global_rate`.
    double calibrate(int pos, double global_rate) const {
        const double g = std::isfinite(global_rate) ? std::clamp(global_rate, 0.0, 1.0) : 0.0;
        return std::clamp(g * factor(pos), 0.0, 1.0);
    }

    /// Update from Rao-Blackwellized prefix-weighted observations at draft positions 0..n-1.
    /// `pred[i]` is the pre-update global prior rate, `alpha[i]` is conditional acceptance probability in [0, 1],
    /// `w_prefix[i]` is prefix survival weight prod_{k<i} alpha_k, and `step_tokens` (>= 1) is the expected
    /// tokens committed in this verify step (driving the 128-token exponential half-life decay).
    void observe_weighted(const double* pred, const double* alpha, const double* w_prefix, int n,
                          double step_tokens) {
        if (!pred || !alpha || !w_prefix || n <= 0) return;
        decay_tokens(step_tokens);
        for (int i = 0; i < n; ++i) {
            const double w = std::isfinite(w_prefix[i]) ? std::clamp(w_prefix[i], 0.0, 1.0) : 0.0;
            if (w <= 1e-9) continue;
            const int p = std::clamp(i, 0, kMaxPos - 1);
            const double a = std::isfinite(alpha[i]) ? std::clamp(alpha[i], 0.0, 1.0) : 0.0;
            const double pr = std::isfinite(pred[i]) ? std::clamp(pred[i], 0.0, 1.0) : 0.0;
            weight_[(size_t) p] += w;
            obs_acc_[(size_t) p] += w * a;
            pred_acc_[(size_t) p] += w * pr;
        }
    }

private:
    std::array<double, kMaxPos> weight_{};
    std::array<double, kMaxPos> obs_acc_{};
    std::array<double, kMaxPos> pred_acc_{};
    double observed_tokens_ = 0.0;
};

class DraftPolicy {
public:
    static constexpr int kMaxT = 32;
    static constexpr int kBuckets = 4;
    static constexpr int kMaxCalSlots = 256;

    /// `timed` false: round times are not read, every round costs the prior shape of its size, so the picks follow the
    /// drafts' outcomes alone (the same tokens give the same windows on every run). `off_card_share` in [0, 1] blends the
    /// unmeasured prior from resident GPU Tensor Core scaling (0) to CPU-spilled MoE scaling (1).
    explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true, double off_card_share = 1.0);

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    Pick choose(int t_mtp, int lookup_k, int match) const;
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    /// A drafter with stated chances: the window (1 + up to `n` drafts) with the most expected tokens per ms.
    int window(const float* chance, int n, const RequestSpecCalibration* req_cal = nullptr) const;
    /// Whether window(chance, n) can hold draft `j` (from 0) when only the chances of drafts 0..j are known: the later
    /// ones are taken at the best rate a stated chance can have. False means every window of those drafts leaves draft j
    /// out, so a drafter that makes its drafts in turn can stop before it.
    bool may_verify(const float* chance, int j, int n, const RequestSpecCalibration* req_cal = nullptr) const;
    /// The same drafter's window against a lookup proposal of `lookup_k` tokens behind a match of `match`: the lookup
    /// window when its expected tokens per ms beat the drafter's best by the margin.
    Pick choose_window(const float* chance, int n, int lookup_k, int match,
                       const RequestSpecCalibration* req_cal = nullptr) const;
    /// After such a window: the chances of its t - 1 drafts, the drafts accepted, and the round's time.
    void observe_window(const float* chance, int t, int accepted, double round_ms,
                        RequestSpecCalibration* req_cal = nullptr);
    /// Rao-Blackwellized variant of observe_window using continuous conditional acceptance probabilities
    /// `alpha[0..t-2]` (min(1, p/q) for temp > 0, or exact {0, 1} for greedy temp == 0).
    void observe_window_rb(const float* chance, const float* alpha, int t, double round_ms,
                           RequestSpecCalibration* req_cal = nullptr);
    /// A window whose time is not its own (a batch's): only what its drafts' chances turned out to be worth.
    void observe_chances(const float* chance, int t, int accepted, RequestSpecCalibration* req_cal = nullptr);
    /// Rao-Blackwellized acceptance update using continuous conditional acceptance probabilities `alpha[0..n_drafts)`
    /// and exact prefix survival weights w_i = prod_{k<i} alpha_k. Returns expected accepted drafts sum(w_i * alpha_i).
    double observe_chances_rb(const float* chance, const float* alpha, int n_drafts,
                              RequestSpecCalibration* req_cal = nullptr);
    /// Only the round's time for window size `t` (e.g. a grammar-modified window whose drafts were not all the drafter's).
    void observe_cost(int t, double round_ms);
    /// Update the embedded entropy draft governor from a target or drafter concentration signal; returns governed K.
    int observe_entropy(const EntropySignal& sig);
    /// Reset the embedded entropy draft governor to its unobserved state.
    void reset_entropy_governor();
    /// Current entropy-governed upper bound on neural draft window size (1 + governed K; equals max_t before observing).
    int governed_max_t() const;
    const EntropyGovernor& entropy_governor() const { return entropy_gov_; }
    EntropyGovernor& entropy_governor() { return entropy_gov_; }

    /// Per-slot calibration table for concurrent multi-slot batch schedulers sharing one global DraftPolicy
    /// (single-request decode loops instead own a stack-local RequestSpecCalibration directly).
    /// Returns nullptr for out-of-range slot IDs (< 0 or >= kMaxCalSlots).
    RequestSpecCalibration* slot_calibration(int slot_id);
    const RequestSpecCalibration* slot_calibration(int slot_id) const;
    void reset_slot(int slot_id);
    void reset_all_slots();

    double lookup_rate(int match) const;   // current q for a match length
    double chance_rate(float chance) const;   // current pooled q for a draft stated at `chance`
    /// Position-calibrated q for draft `pos` (0-based), optionally refined by per-request `req_cal`.
    double chance_rate(int pos, float chance, const RequestSpecCalibration* req_cal = nullptr) const;
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens

private:
    static constexpr int kChanceBins = 9;
    static constexpr int kChancePos = RequestSpecCalibration::kMaxPos;
    static int bucket(int match);
    static int chance_bin(float chance);
    double best_rate(int pos, const RequestSpecCalibration* req_cal = nullptr) const;
    bool unmeasured(int t) const;          // a size measured too few times, or too long ago, to trust its cost
    bool recent(int t) const;              // measured within the last rounds
    double base(int t) const;              // a size's cost relative to the scale, measured or inferred
    double base_from(int t, bool lately) const;   // t's base from the other (recent) sizes; < 0 without any
    double mtp_tokens(int t) const;
    void observe_drafter_outcome(int t, double expected_accepted, double round_ms);
    Pick lookup_over(int t, double rate, int lookup_k, int match) const;   // the lookup window, if it beats `rate` at t
    double drafter_tokens(const float* chance, int t, const RequestSpecCalibration* req_cal = nullptr) const;

    int max_t_;
    double margin_;
    bool timed_;
    std::array<double, kMaxT + 1> shape_{};
    double scale_ = 0.0;                                   // round ms = scale x base(size)
    std::array<double, kMaxT + 1> base_{}, base_n_{};      // by window size; rounds behind it
    std::array<long, kMaxT + 1> seen_{};                   // the round each size was last measured
    long round_ = 0;
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};    // tokens committed by MTP windows of that size
    std::array<double, kBuckets> ok_{}, bad_{};            // lookup drafts accepted / windows cut short, decayed
    std::array<double, kChanceBins> c_ok_{}, c_n_{};       // drafter drafts accepted / tested, by stated chance, decayed
    std::array<std::array<double, kChanceBins>, kChancePos> cp_ok_{}, cp_n_{};   // per-position counts, shrunk to pooled
    std::deque<RequestSpecCalibration> slot_cal_{};        // pointer-stable per-slot level-2 calibration states
    EntropyGovernor entropy_gov_{};                        // lossless entropy/fork draft-depth governor
};

}  // namespace basalt::spec
