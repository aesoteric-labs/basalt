// src/spec/draft_policy.cpp - see include/basalt/spec/draft_policy.hpp.
#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace basalt::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only below the smallest measured size or
// while a single size is measured (two measured sizes give the cost of a row; measured round times replace both).
// `kShape` sits on the CPU-spilled MoE curve; `kResidentRow` is the flatter Tensor Core slope when all weights stay on card.
constexpr double kShape[DraftPolicy::kMaxT + 1] = {0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
                                                    3.95, 4.3, 4.65, 5.0, 5.35, 5.7, 6.05, 6.4};
constexpr double kResidentRow = 0.14;
// A round's cost is scale x base(size): the scale follows every round fast (the context grows, the tiers move, a
// request's first windows run cold), each size's base follows its own rounds slowly, so the costs of sizes not taken
// lately move with the ones taken
constexpr double kScaleAlpha = 0.2;
constexpr double kCostAlpha = 0.1;    // EMA weight of a size's new base
// A size's first rounds start from the base the other sizes imply, worth this many rounds: one cold round (a
// request's first windows run with the tiers still settling) cannot rule a size out
constexpr double kBasePrior = 3.0;
// Rounds after which a size's base is from another time (a cold start's, a past fixture's): the sizes measured since
// stand in for it until it is measured again, so a size measured dear once is not ruled out for good
constexpr long kStale = 64;
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// Stated chances: the bins' upper edges. A confidence head is best near 1, where long windows are decided, so the bins
// are finest there. Each bin starts from the stated chance, worth kChancePriorN tested drafts.
constexpr float kChanceEdge[] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
constexpr double kChanceDecay = 0.98;
constexpr double kChancePriorN = 10.0;
constexpr double kPosPriorN = 4.0;      // shrinkage weight of a position bin toward the pooled bin rate
constexpr double kProbeChance = 0.85;   // the joint chance at which a drafter window one row past the best is probed

float bf16_to_f32(uint16_t word) {
    const uint32_t bits = (uint32_t) word << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint8_t sat_inc_u8(uint8_t x) { return x < 255 ? (uint8_t) (x + 1) : 255; }

}  // namespace

bool EntropyPolicy::is_valid() const {
    if (!std::isfinite(stretch_entropy_bits) || stretch_entropy_bits < 0.0f) return false;
    if (!std::isfinite(throttle_entropy_bits) || throttle_entropy_bits <= stretch_entropy_bits) return false;
    if (!std::isfinite(stretch_margin) || stretch_margin < 0.0f || stretch_margin > 1.0f) return false;
    if (!std::isfinite(fork_margin) || fork_margin < 0.0f || fork_margin > 1.0f) return false;
    if (!std::isfinite(fork_second_min) || fork_second_min <= 0.0f || fork_second_min > 0.5f) return false;
    if (!std::isfinite(ema_alpha) || ema_alpha <= 0.0f || ema_alpha > 1.0f) return false;
    return true;
}

bool EntropySignal::is_bimodal_fork(const EntropyPolicy& p) const {
    return valid && top2 >= p.fork_second_min && margin <= p.fork_margin;
}

EntropySignal EntropySignal::from_top_probs(const float* probs, size_t n) {
    if (!probs || n == 0) return invalid();
    double top[4] = {0.0, 0.0, 0.0, 0.0};
    size_t filled = 0;
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float raw = probs[i];
        if (!std::isfinite(raw) || raw < 0.0f || raw > 1.0001f) return invalid();
        const double p = std::min((double) raw, 1.0);
        total += p;
        if (filled < 4 || p > top[3]) {
            size_t at = std::min<size_t>(filled, 3);
            while (at > 0 && p > top[at - 1]) {
                top[at] = top[at - 1];
                --at;
            }
            top[at] = p;
            if (filled < 4) ++filled;
        }
    }
    if (!std::isfinite(total) || total <= 1e-6 || total > 1.001) return invalid();

    double sum_top = 0.0;
    double entropy = 0.0;
    for (size_t i = 0; i < filled; ++i) {
        const double p = top[i];
        sum_top += p;
        if (p > 0.0) entropy -= p * std::log2(p);
    }
    const double tail = std::max(0.0, 1.0 - sum_top);
    const double last = top[filled - 1];
    if (tail > 1e-9) {
        const double bound = last > 0.0 ? std::min(tail, last) : tail;
        if (bound > 0.0) entropy -= tail * std::log2(bound);
    }
    if (!std::isfinite(entropy) || entropy < 0.0) return invalid();

    const double t1 = top[0];
    const double t2 = n >= 2 ? top[1] : std::min(t1, tail);
    const double m = std::max(0.0, t1 - t2);
    return EntropySignal{(float) t1, (float) t2, (float) m, (float) entropy, true};
}

EntropySignal EntropySignal::from_logits(const float* logits, size_t n) {
    if (!logits || n == 0) return invalid();
    double top[4] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    size_t filled = 0;
    for (size_t i = 0; i < n; ++i) {
        const float raw = logits[i];
        if (std::isnan(raw) || (std::isinf(raw) && raw > 0.0f)) return invalid();
        if (std::isinf(raw) && raw < 0.0f) continue;
        const double x = (double) raw;
        if (filled < 4 || x > top[3]) {
            size_t at = std::min<size_t>(filled, 3);
            while (at > 0 && x > top[at - 1]) {
                top[at] = top[at - 1];
                --at;
            }
            top[at] = x;
            if (filled < 4) ++filled;
        }
    }
    if (filled == 0 || !std::isfinite(top[0])) return invalid();
    const double max_logit = top[0];
    double sum_exp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float raw = logits[i];
        if (std::isinf(raw) && raw < 0.0f) continue;
        sum_exp += std::exp((double) raw - max_logit);
    }
    if (!std::isfinite(sum_exp) || sum_exp <= 0.0) return invalid();
    float probs[4];
    for (size_t i = 0; i < filled; ++i) probs[i] = (float) (std::exp(top[i] - max_logit) / sum_exp);
    return from_top_probs(probs, filled);
}

EntropySignal EntropySignal::from_bf16_logits(const uint16_t* logits, size_t n) {
    if (!logits || n == 0) return invalid();
    double top[4] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    size_t filled = 0;
    for (size_t i = 0; i < n; ++i) {
        const float raw = bf16_to_f32(logits[i]);
        if (std::isnan(raw) || (std::isinf(raw) && raw > 0.0f)) return invalid();
        if (std::isinf(raw) && raw < 0.0f) continue;
        const double x = (double) raw;
        if (filled < 4 || x > top[3]) {
            size_t at = std::min<size_t>(filled, 3);
            while (at > 0 && x > top[at - 1]) {
                top[at] = top[at - 1];
                --at;
            }
            top[at] = x;
            if (filled < 4) ++filled;
        }
    }
    if (filled == 0 || !std::isfinite(top[0])) return invalid();
    const double max_logit = top[0];
    double sum_exp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float raw = bf16_to_f32(logits[i]);
        if (std::isinf(raw) && raw < 0.0f) continue;
        sum_exp += std::exp((double) raw - max_logit);
    }
    if (!std::isfinite(sum_exp) || sum_exp <= 0.0) return invalid();
    float probs[4];
    for (size_t i = 0; i < filled; ++i) probs[i] = (float) (std::exp(top[i] - max_logit) / sum_exp);
    return from_top_probs(probs, filled);
}

EntropySignal EntropySignal::from_confidence(float p) { return from_top_probs(&p, 1); }

EntropyGovernor EntropyGovernor::init(uint32_t min_k_in, uint32_t max_k_in, uint32_t baseline_k_in,
                                      EntropyPolicy pol) {
    EntropyGovernor g;
    g.policy = pol;
    g.min_k = std::min(min_k_in, max_k_in);
    g.max_k = std::max(min_k_in, max_k_in);
    g.baseline_k = std::clamp(baseline_k_in, g.min_k, g.max_k);
    g.current_k = g.baseline_k;
    return g;
}

void EntropyGovernor::reset() {
    current_k = baseline_k;
    ema_entropy = 0.0f;
    ema_initialized = false;
    calm_streak = 0;
    neutral_streak = 0;
    in_recovery = false;
    has_observed = false;
    last_regime = EntropyRegime::Neutral;
}

bool EntropyGovernor::is_throttled() const {
    return has_observed &&
           (in_recovery || last_regime == EntropyRegime::BimodalFork || last_regime == EntropyRegime::HighEntropy ||
            last_regime == EntropyRegime::FailClosed);
}

uint32_t EntropyGovernor::fail_closed() {
    current_k = min_k;
    calm_streak = 0;
    neutral_streak = 0;
    in_recovery = true;
    ema_initialized = false;
    ema_entropy = 0.0f;
    last_regime = EntropyRegime::FailClosed;
    ++fail_closed_events;
    return current_k;
}

uint32_t EntropyGovernor::observe(const EntropySignal& sig) {
    ++observations;
    has_observed = true;
    const bool bad_sig = !sig.valid || !std::isfinite(sig.entropy_bits) || !std::isfinite(sig.margin) ||
                         !std::isfinite(sig.top1) || !std::isfinite(sig.top2);
    const bool bad_state = !policy.is_valid() || (ema_initialized && !std::isfinite(ema_entropy));
    if (bad_sig || bad_state) return fail_closed();

    const float alpha = policy.ema_alpha;
    const float next_ema = ema_initialized ? alpha * sig.entropy_bits + (1.0f - alpha) * ema_entropy : sig.entropy_bits;
    if (!std::isfinite(next_ema) || next_ema < 0.0f) return fail_closed();
    ema_entropy = next_ema;
    ema_initialized = true;

    if (sig.is_bimodal_fork(policy)) {
        current_k = min_k;
        calm_streak = 0;
        neutral_streak = 0;
        in_recovery = true;
        last_regime = EntropyRegime::BimodalFork;
        ++fork_throttles;
        return current_k;
    }

    if (sig.entropy_bits >= policy.throttle_entropy_bits) {
        current_k = min_k;
        calm_streak = 0;
        neutral_streak = 0;
        in_recovery = true;
        last_regime = EntropyRegime::HighEntropy;
        ++entropy_throttles;
        return current_k;
    }

    if (sig.entropy_bits <= policy.stretch_entropy_bits && sig.margin >= policy.stretch_margin) {
        neutral_streak = 0;
        last_regime = EntropyRegime::Calm;
        calm_streak = sat_inc_u8(calm_streak);
        const uint8_t need = in_recovery ? std::max<uint8_t>(1, policy.recover_streak)
                                         : std::max<uint8_t>(1, policy.stretch_streak);
        if (calm_streak >= need && ema_entropy <= policy.stretch_entropy_bits) {
            calm_streak = 0;
            in_recovery = false;
            if (current_k < max_k) {
                ++current_k;
                ++stretches;
            }
        }
        return current_k;
    }

    calm_streak = 0;
    last_regime = EntropyRegime::Neutral;
    const float mid_entropy = 0.5f * (policy.stretch_entropy_bits + policy.throttle_entropy_bits);
    const uint8_t cooldown = std::max<uint8_t>(1, policy.neutral_cooldown);
    if (current_k > baseline_k && ema_entropy >= mid_entropy) {
        neutral_streak = sat_inc_u8(neutral_streak);
        if (neutral_streak >= cooldown) {
            neutral_streak = 0;
            --current_k;
        }
    } else if (current_k < baseline_k && ema_entropy < policy.throttle_entropy_bits) {
        neutral_streak = sat_inc_u8(neutral_streak);
        if (neutral_streak >= cooldown) {
            neutral_streak = 0;
            ++current_k;
            if (current_k >= baseline_k) in_recovery = false;
        }
    } else {
        neutral_streak = 0;
    }
    return current_k;
}

uint32_t EntropyGovernor::govern_depth(uint32_t max_allowed) const {
    const uint32_t chosen = has_observed ? current_k : baseline_k;
    return std::min(chosen, max_allowed);
}

DraftPolicy::DraftPolicy(int max_t, double margin, bool timed, double off_card_share)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), timed_(timed) {
    const uint32_t max_k = (uint32_t) std::max(1, max_t_ - 1);
    entropy_gov_ = EntropyGovernor::init(1, max_k, max_k, {});
    const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
    shape_[0] = 0.0;
    shape_[1] = 1.0;
    for (int t = 2; t <= kMaxT; ++t) {
        const double res = 1.0 + kResidentRow * (double) (t - 1);
        shape_[t] = (1.0 - w) * res + w * kShape[t];
    }
}

int DraftPolicy::observe_entropy(const EntropySignal& sig) {
    return (int) entropy_gov_.observe(sig);
}

void DraftPolicy::reset_entropy_governor() { entropy_gov_.reset(); }

int DraftPolicy::governed_max_t() const {
    if (max_t_ <= 1 || !entropy_gov_.has_observed) return max_t_;
    return 1 + (int) entropy_gov_.govern_depth((uint32_t) (max_t_ - 1));
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

// measured fewer than kProbes times since it was new, or not for a long while
bool DraftPolicy::unmeasured(int t) const { return base_n_[t] < kBasePrior + kProbes || !recent(t); }

int DraftPolicy::chance_bin(float chance) {
    int b = 0;
    while (b < kChanceBins - 1 && chance >= kChanceEdge[b]) ++b;
    return b;
}

double DraftPolicy::chance_rate(float chance) const {
    const int b = chance_bin(chance);
    const double c = std::clamp((double) chance, 0.0, 1.0);
    return (c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN);
}

double DraftPolicy::chance_rate(int pos, float chance, const RequestSpecCalibration* req_cal) const {
    const int b = chance_bin(chance);
    const int p = std::clamp(pos, 0, kChancePos - 1);
    const double pooled = chance_rate(chance);
    const double global_q = (cp_ok_[p][b] + kPosPriorN * pooled) / (cp_n_[p][b] + kPosPriorN);
    return req_cal ? req_cal->calibrate(pos, global_q) : global_q;
}

// each bin's rate at its top edge (a chance of 1 in the last bin) for draft position `pos`
double DraftPolicy::best_rate(int pos, const RequestSpecCalibration* req_cal) const {
    const int p = std::clamp(pos, 0, kChancePos - 1);
    double hi = 0.0;
    for (int b = 0; b < kChanceBins; ++b) {
        const double top = b < kChanceBins - 1 ? (double) kChanceEdge[b] : 1.0;
        const double pooled = (c_ok_[b] + kChancePriorN * top) / (c_n_[b] + kChancePriorN);
        hi = std::max(hi, (cp_ok_[p][b] + kPosPriorN * pooled) / (cp_n_[p][b] + kPosPriorN));
    }
    return req_cal ? req_cal->calibrate(pos, hi) : hi;
}

RequestSpecCalibration* DraftPolicy::slot_calibration(int slot_id) {
    if (slot_id < 0 || slot_id >= kMaxCalSlots) return nullptr;
    while (slot_cal_.size() <= (size_t) slot_id) slot_cal_.emplace_back();
    return &slot_cal_[(size_t) slot_id];
}

const RequestSpecCalibration* DraftPolicy::slot_calibration(int slot_id) const {
    if (slot_id < 0 || (size_t) slot_id >= slot_cal_.size()) return nullptr;
    return &slot_cal_[(size_t) slot_id];
}

void DraftPolicy::reset_slot(int slot_id) {
    if (slot_id >= 0 && (size_t) slot_id < slot_cal_.size()) slot_cal_[(size_t) slot_id].reset();
}

void DraftPolicy::reset_all_slots() {
    for (RequestSpecCalibration& c : slot_cal_) c.reset();
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

bool DraftPolicy::recent(int t) const { return base_n_[t] > 0 && round_ - seen_[t] <= kStale; }

double DraftPolicy::base(int t) const {
    if (recent(t)) return base_[t];
    // sizes measured lately (else any measured) stand in for t: interpolated, extrapolated by the cost of a row, or
    // scaled by the prior shape
    for (const bool lately : {true, false}) {
        const double b = base_from(t, lately);
        if (b > 0) return b;
    }
    return shape_[t];
}

double DraftPolicy::base_from(int t, bool lately) const {
    // the measured sizes next to t: between two, the line through them; above the largest, its line on from the two
    // largest (the cost of a row on this machine); below the smallest, or with one, the prior shape scales it
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= kMaxT; ++u) {
        if (u == t || base_n_[u] <= 0 || (lately && !recent(u))) continue;
        if (u < t) { below = lo; lo = u; }
        else if (hi == 0) hi = u;
    }
    if (lo > 0 && hi > 0) return base_[lo] + (base_[hi] - base_[lo]) * (double) (t - lo) / (double) (hi - lo);
    if (lo > 0 && below > 0)
        return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / (double) (lo - below)) * (double) (t - lo);
    if (lo > 0) return base_[lo] * shape_[t] / shape_[lo];
    if (hi > 0) return base_[hi] * shape_[t] / shape_[hi];
    return -1.0;
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    return (scale_ > 0 ? scale_ : 1.0) * base(t);       // before any round: the prior shape
}

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    const int t = std::clamp(t_mtp, 1, governed_max_t());
    if (lookup_k <= 0) {
        Pick p;
        p.t = t;
        return p;
    }
    return lookup_over(t, mtp_tokens(t) / cost_ms(t), lookup_k, match);
}

DraftPolicy::Pick DraftPolicy::choose_window(const float* chance, int n, int lookup_k, int match,
                                             const RequestSpecCalibration* req_cal) const {
    Pick p;
    p.t = window(chance, n, req_cal);
    if (lookup_k <= 0) return p;
    return lookup_over(p.t, drafter_tokens(chance, p.t, req_cal) / cost_ms(p.t), lookup_k, match);
}

double DraftPolicy::drafter_tokens(const float* chance, int t, const RequestSpecCalibration* req_cal) const {
    double e = 1.0, all = 1.0;
    for (int i = 0; i + 1 < t; ++i) {
        all *= chance_rate(i, chance[i], req_cal);
        e += all;
    }
    return e;
}

// `base`: the expected tokens per ms of the window of t the drafter would run
DraftPolicy::Pick DraftPolicy::lookup_over(int t, double base, int lookup_k, int match) const {
    Pick p;
    p.t = t;
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet (or not for long), it is tried (verification keeps the output; only the one
    // round's speed is at stake)
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (t_full > p.t && unmeasured(t_full) && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

int DraftPolicy::window(const float* chance, int n, const RequestSpecCalibration* req_cal) const {
    const int most = std::clamp(n + 1, 1, governed_max_t());
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= most; ++t) {
        all *= chance_rate(t - 2, chance[t - 2], req_cal);
        e += all;
        const double r = e / cost_ms(t);
        if (r > best) { best = r; best_t = t; }
    }
    // as for lookup windows: a size whose cost is only guessed (or old) is tried a few times when its drafts are
    // likely accepted, so a guessed or stale cost cannot keep the window from ever growing
    if (best_t < most && unmeasured(best_t + 1)) {
        double joint = 1.0;
        for (int i = 0; i < best_t; ++i) joint *= chance_rate(i, chance[i], req_cal);
        if (joint >= kProbeChance) ++best_t;
    }
    return best_t;
}

// window()'s choice with draft j's chance known and the later ones at best_rate(pos): the windows without draft j are
// priced exactly; one with it wins only above them (E grows with every chance), or by the probe one row past t = j + 1
bool DraftPolicy::may_verify(const float* chance, int j, int n, const RequestSpecCalibration* req_cal) const {
    const int most = std::clamp(n + 1, 1, governed_max_t());
    if (j < 0 || j + 2 > most) return false;
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= j + 1; ++t) {
        all *= chance_rate(t - 2, chance[t - 2], req_cal);
        e += all;
        const double r = e / cost_ms(t);
        if (r > best) { best = r; best_t = t; }
    }
    double joint = all * chance_rate(j, chance[j], req_cal);
    for (int t = j + 2; t <= most; ++t) {
        all *= t == j + 2 ? chance_rate(j, chance[j], req_cal) : best_rate(t - 2, req_cal);
        e += all;
        if (e / cost_ms(t) > best) return true;
    }
    return best_t == j + 1 && unmeasured(j + 2) && joint >= kProbeChance;
}

void DraftPolicy::observe_window(const float* chance, int t, int accepted, double round_ms,
                                 RequestSpecCalibration* req_cal) {
    if (chance && t > 1 && accepted >= 0) observe_chances(chance, t, accepted, req_cal);
    else if (req_cal != nullptr) req_cal->decay_tokens(1.0);
    observe(false, t, accepted, 0, round_ms);
}

void DraftPolicy::observe_window_rb(const float* chance, const float* alpha, int t, double round_ms,
                                    RequestSpecCalibration* req_cal) {
    double exp_acc = 0.0;
    if (chance && alpha && t > 1) exp_acc = observe_chances_rb(chance, alpha, t - 1, req_cal);
    else if (req_cal != nullptr) req_cal->decay_tokens(1.0);
    observe_drafter_outcome(t, exp_acc, round_ms);
}

void DraftPolicy::observe_chances(const float* chance, int t, int accepted, RequestSpecCalibration* req_cal) {
    if (!chance || t <= 1 || accepted < 0) return;
    const int n = std::min(t - 1, kMaxT - 1);
    float alpha[kMaxT];
    greedy_acceptance_probs(n, accepted, alpha);
    (void) observe_chances_rb(chance, alpha, n, req_cal);
}

double DraftPolicy::observe_chances_rb(const float* chance, const float* alpha, int n_drafts,
                                       RequestSpecCalibration* req_cal) {
    if (!chance || !alpha || n_drafts <= 0) return 0.0;
    const int n = std::min(n_drafts, kMaxT - 1);
    double pred[kMaxT];
    double a_clamped[kMaxT];
    double w_prefix[kMaxT];
    double prefix = 1.0;
    double expected_accepted = 0.0;
    int active = 0;
    for (int i = 0; i < n; ++i) {
        if (prefix <= 1e-9) break;
        const double a = std::isfinite(alpha[i]) ? std::clamp((double) alpha[i], 0.0, 1.0) : 0.0;
        if (req_cal != nullptr) pred[i] = chance_rate(i, chance[i]);
        a_clamped[i] = a;
        w_prefix[i] = prefix;
        expected_accepted += prefix * a;
        prefix *= a;
        active = i + 1;
    }
    if (req_cal != nullptr && active > 0) {
        req_cal->observe_weighted(pred, a_clamped, w_prefix, active, 1.0 + expected_accepted);
    }
    // Sequential per-position updates preserve exact greedy parity with legacy observe_chances;
    // per-position bins (cp_ok_/cp_n_) are disjoint across depths i < kChancePos.
    for (int i = 0; i < active; ++i) {
        const int b = chance_bin(chance[i]);
        const int p = std::clamp(i, 0, kChancePos - 1);
        const double w = w_prefix[i];
        const double hit = w * a_clamped[i];
        const double decay = w >= 1.0 ? kChanceDecay : std::pow(kChanceDecay, w);
        c_ok_[b] = decay * c_ok_[b] + hit;
        c_n_[b] = decay * c_n_[b] + w;
        cp_ok_[p][b] = decay * cp_ok_[p][b] + hit;
        cp_n_[p][b] = decay * cp_n_[p][b] + w;
    }
    return expected_accepted;
}

void DraftPolicy::observe_cost(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    ++round_;
    if (!timed_) round_ms = shape_[t];
    if (round_ms > 0) {
        if (scale_ <= 0) scale_ = round_ms / shape_[t];          // the first round sets the scale
        if (!recent(t)) {                                        // new, or measured too long ago: start over from
            base_[t] = base(t);                                  // what the other sizes imply
            base_n_[t] = kBasePrior;
        }
        scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
        const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
        base_[t] = (1.0 - w) * base_[t] + w * round_ms / scale_;
        base_n_[t] += 1.0;
        seen_[t] = round_;
    }
}

void DraftPolicy::observe_drafter_outcome(int t, double expected_accepted, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    observe_cost(t, round_ms);
    const double got = expected_accepted + 1.0;
    mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
    mtp_n_[t] += 1.0;
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    if (lookup) {
        observe_cost(t, round_ms);
        if (!match) return;   // a series/fields proposal has no suffix match to train
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else {
        observe_drafter_outcome(t, (double) accepted, round_ms);
    }
}

}  // namespace basalt::spec
