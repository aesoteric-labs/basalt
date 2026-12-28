// include/basalt/spec/entropy_governor.hpp - lossless speculative draft-depth governor driven by target/drafter
// confidence entropy and decision-fork concentration.
//
// Adapts the proposal depth K in [min_k, max_k] using Shannon entropy (bits) and top-1/top-2 probability margin:
//   - bimodal forks (strong runner-up with small margin) or high entropy throttle immediately to min_k;
//   - sustained calm, low-entropy spans stretch K upward one step at a time with hysteresis;
//   - neutral spans cool an elevated K gently back toward baseline_k;
//   - non-finite or malformed signals fail closed to min_k.
// Only draft depth changes: target verification remains mathematically exact (0-ULP lossless).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::spec {

enum class EntropyRegime : uint8_t {
    Neutral = 0,
    Calm,
    BimodalFork,
    HighEntropy,
    FailClosed,
};

/// Thresholds and hysteresis bounds for deterministic proposal-depth governance.
struct EntropyPolicy {
    float stretch_entropy_bits = 0.45f;
    float throttle_entropy_bits = 1.35f;
    float stretch_margin = 0.70f;
    float fork_margin = 0.15f;
    float fork_second_min = 0.25f;
    uint8_t stretch_streak = 2;
    uint8_t recover_streak = 3;
    uint8_t neutral_cooldown = 3;
    float ema_alpha = 0.50f;

    bool is_valid() const;
};

/// Concentration summary extracted from target probabilities, logits, or drafter confidence without extra forwards.
struct EntropySignal {
    float top1 = 0.0f;
    float top2 = 0.0f;
    float margin = 0.0f;
    float entropy_bits = 0.0f;
    bool valid = false;

    static EntropySignal invalid() { return {}; }
    bool is_bimodal_fork(const EntropyPolicy& p) const;

    /// Build from top-k or full probabilities in [0, 1]; degenerate or non-finite inputs fail closed.
    static EntropySignal from_top_probs(const float* probs, size_t n);
    /// Build from f32 logits (masked -inf allowed; NaN or +inf fails closed).
    static EntropySignal from_logits(const float* logits, size_t n);
    /// Build from bf16 logits (masked -inf allowed; NaN or +inf fails closed).
    static EntropySignal from_bf16_logits(const uint16_t* logits, size_t n);
    /// Build from a single drafter/model top-1 confidence probability in (0, 1].
    static EntropySignal from_confidence(float p);
};

/// Per-stream deterministic draft-depth state machine. Modulates draft depth K only.
struct EntropyGovernor {
    EntropyPolicy policy{};
    uint32_t min_k = 1;
    uint32_t max_k = 8;
    uint32_t baseline_k = 2;
    uint32_t current_k = 2;
    float ema_entropy = 0.0f;
    bool ema_initialized = false;
    uint8_t calm_streak = 0;
    uint8_t neutral_streak = 0;
    bool in_recovery = false;
    bool has_observed = false;
    EntropyRegime last_regime = EntropyRegime::Neutral;
    uint64_t observations = 0;
    uint64_t stretches = 0;
    uint64_t fork_throttles = 0;
    uint64_t entropy_throttles = 0;
    uint64_t fail_closed_events = 0;

    static EntropyGovernor init(uint32_t min_k, uint32_t max_k, uint32_t baseline_k, EntropyPolicy policy = {});

    void reset();
    bool is_throttled() const;
    uint32_t observe(const EntropySignal& sig);
    uint32_t govern_depth(uint32_t max_allowed) const;

private:
    uint32_t fail_closed();
};

}  // namespace basalt::spec
