// src/program/serve/batch_admit_plan.hpp - pure host planning for multi-prompt coalesced prefill admission (BGENM),
// single-flight in-flight prefix join, 2-feature prefill cost modeling, and even tail chunk splitting.
// Header-only and CUDA-free so host unit tests drive every packing, isolation, cost, and refusal invariant directly.
#pragma once

#include "prefix_anchor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::serve {

/// Minimum shared uncached prefix length to arm single-flight in-flight prefix join rather than coalescing directly.
inline constexpr int64_t kSingleFlightMinShared = 256;

/// One ready prompt segment eligible for coalesced prefill scheduling.
struct BatchAdmitItem {
    int member = 0;         ///< index in the BGENM request list
    int slot = 0;           ///< target batch slot
    int64_t tokens = 0;     ///< uncached tokens for the current prefill wave
    int64_t pos = 0;        ///< starting KV position for quadratic attention cost estimation
};

/// Result of parsing a `BGENM <M>[ more=1]` header line.
struct BgenmHeader {
    bool ok = false;
    int count = 0;
    bool more = false;
};

/// Parses `BGENM <M>[ more=1]`, validating `1 <= M <= max_slots`.
inline BgenmHeader parse_bgenm_header(std::string_view line, int max_slots) {
    BgenmHeader out;
    if (line.rfind("BGENM ", 0) != 0) return out;
    std::string rest(line.substr(6));
    for (size_t pos = 0; (pos = rest.find(" more=1", pos)) != std::string::npos;) {
        if (pos + 7 == rest.size() || rest[pos + 7] == ' ') {
            out.more = true;
            rest.erase(pos, 7);
            break;
        }
        pos += 7;
    }
    const char* p = rest.c_str();
    while (*p == ' ') ++p;
    if (*p == '\0') return out;
    char* end = nullptr;
    const long m = std::strtol(p, &end, 10);
    if (end == p) return out;
    while (*end == ' ') ++end;
    if (*end != '\0') return out;
    if (m < 1 || (max_slots > 0 && m > max_slots)) return out;
    out.ok = true;
    out.count = (int) m;
    return out;
}

/// Causal attention query-key pairs for `rows` tokens starting at `pos0`.
inline double prefill_attention_pairs(int64_t pos0, int64_t rows) {
    if (rows <= 0) return 0.0;
    const double p0 = (double) std::max<int64_t>(0, pos0);
    const double r = (double) rows;
    return r * p0 + 0.5 * r * (r + 1.0);
}

/// Next chunk width for splitting `rem` tokens into `ceil(rem / cap)` chunks without creating a tiny tail sweep:
/// keeps full `cap` chunks while `rem > 2 * cap`, then splits the final two-chunk tail evenly on an `align` grid.
inline int even_tail_slice(int64_t rem, int cap, int align = 128) {
    if (rem <= 0 || cap <= 0) return 0;
    if (rem <= (int64_t) cap) return (int) rem;
    if (rem > 2 * (int64_t) cap) return cap;
    const int64_t raw = (rem + 1) / 2;
    if (align <= 1 || cap < align) return (int) std::min<int64_t>(cap, raw);
    const int64_t lo_min = std::max<int64_t>(1, rem - cap);
    const int64_t up = ((raw + align - 1) / align) * align;
    const int64_t dn = (raw / align) * align;
    if (dn >= lo_min && dn > 0 && (up > cap || (raw - dn) <= (up - raw))) return (int) dn;
    if (up <= cap && up >= lo_min) return (int) up;
    return (int) std::min<int64_t>(cap, std::max(lo_min, raw));
}

/// Model-agnostic 2-feature (linear row + quadratic attention-pair) online prefill cost estimator for serving waves.
struct ServePrefillCost {
    static constexpr double kDecay = 0.85;
    static constexpr double kPriorSamples = 0.25;
    static constexpr double kWholeRest = 1.1;

    struct Line {
        double fixed_ms = 0.0;
        double row_ms = 0.0;
        double pair_ms = 0.0;

        double predict(double rows, double pairs) const {
            return std::max(0.0, fixed_ms + row_ms * rows + pair_ms * pairs);
        }
    };

    std::array<double, 9> s{};   // {w, R, P, t, RR, RP, PP, Rt, Pt}

    bool ready() const { return s[0] > 0.0; }

    Line line() const {
        Line out;
        if (s[0] <= 0.0) return out;
        const double w = s[0], r = s[1] / w, p = s[2] / w, t = s[3] / w;
        if (!(r > 0.0)) return out;
        const double prior = kPriorSamples * (128.0 * 128.0) / (r * r);
        const double c = w - prior;
        const double rr = s[4] - c * r * r;
        const double rp = s[5] - c * r * p;
        const double pp = s[6] - (c - prior) * p * p;
        const double rt = s[7] - c * r * t;
        const double pt = s[8] - c * p * t;
        const double det = rr * pp - rp * rp;
        if (det > 1e-12 && std::isfinite(det)) out.pair_ms = std::max(0.0, (pt * rr - rt * rp) / det);
        if (rr > 1e-12 && std::isfinite(rr)) out.row_ms = std::max(0.0, (rt - rp * out.pair_ms) / rr);
        else out.row_ms = std::max(0.0, t / r);
        out.fixed_ms = t - out.row_ms * r - out.pair_ms * p;
        if (!std::isfinite(out.fixed_ms) || !std::isfinite(out.row_ms) || !std::isfinite(out.pair_ms)) return {};
        return out;
    }

    void observe(int64_t rows, double pairs, double ms) {
        if (rows <= 0 || !std::isfinite(pairs) || pairs < 0.0 || !std::isfinite(ms) || ms <= 0.0) return;
        double t = ms;
        if (s[0] > 0.0) {
            const double pred = line().predict((double) rows, pairs);
            const double mean_t = s[3] / s[0];
            const double cap_t = std::max(pred, mean_t) * 4.0;
            if (cap_t > 0.0 && t > cap_t) t = cap_t;
        }
        for (double& v : s) v *= kDecay;
        const double r = (double) rows;
        const double add[9] = {1.0, r, pairs, t, r * r, r * pairs, pairs * pairs, r * t, pairs * t};
        for (size_t i = 0; i < 9; ++i) s[i] += add[i];
    }

    /// Computes a latency-budgeted slice cap at `pos0` clamped to `[min_cap, base_cap]` (or `fallback_cap` when cold),
    /// merging <=10% remainders whole and splitting two-chunk tails evenly.
    int slice_for(int64_t pos0, int64_t rem, int base_cap, int min_cap, double target_ms, int fallback_cap,
                  int align = 128) const {
        if (rem <= 0 || base_cap <= 0) return 0;
        const int floor_c = std::clamp(min_cap, 1, base_cap);
        if (rem <= (int64_t) floor_c) return (int) rem;
        int unit = std::clamp(fallback_cap > 0 ? fallback_cap : base_cap, floor_c, base_cap);
        if (ready() && std::isfinite(target_ms) && target_ms > 0.0) {
            const Line ln = line();
            const int step = std::max(1, align);
            int lo = (floor_c + step - 1) / step;
            int hi = base_cap / step;
            if (lo <= hi) {
                int best = lo;
                while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    const int cand = mid * step;
                    if (ln.predict((double) cand, prefill_attention_pairs(pos0, cand)) <= target_ms) {
                        best = mid;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
                unit = std::clamp(best * step, floor_c, base_cap);
            }
        }
        if (rem <= (int64_t) unit) return (int) rem;
        if (rem <= (int64_t) base_cap && (double) rem <= kWholeRest * (double) unit) return (int) rem;
        return even_tail_slice(rem, unit, align);
    }
};

/// Greedily packs ready segments into waves whose combined token count does not exceed `cap` (and, when `cost` is
/// ready with `target_ms > 0`, whose predicted 2-feature `(rows, attention_pairs)` latency stays within the wave's
/// latency budget once combined tokens exceed `min_wave_tokens`). Segments with `tokens > cap` (or when `cap <= 0`)
/// stay isolated in single-element waves so they fall straight through the single-prompt chunked path without blocking
/// smaller siblings from coalescing. Preserves relative order within each wave and guarantees every valid item
/// (`tokens > 0`) appears in exactly one wave.
inline std::vector<std::vector<int>> plan_prefill_waves(const std::vector<BatchAdmitItem>& items, int cap,
                                                        const ServePrefillCost* cost = nullptr,
                                                        double target_ms = 0.0, int min_wave_tokens = 0) {
    std::vector<std::vector<int>> waves;
    if (items.empty()) return waves;
    const bool use_cost = cost != nullptr && cost->ready() && std::isfinite(target_ms) && target_ms > 0.0;
    const ServePrefillCost::Line ln = use_cost ? cost->line() : ServePrefillCost::Line{};
    std::vector<uint8_t> placed(items.size(), 0);
    for (size_t i = 0; i < items.size(); ++i) {
        if (placed[i] || items[i].tokens <= 0) continue;
        if (cap <= 0 || items[i].tokens > cap) {
            placed[i] = 1;
            waves.push_back({items[i].member});
            continue;
        }
        std::vector<int> wave;
        int64_t sum_rows = 0;
        double sum_pairs = 0.0;
        double wave_budget = target_ms;
        for (size_t j = i; j < items.size(); ++j) {
            if (placed[j] || items[j].tokens <= 0 || items[j].tokens > cap) continue;
            const int64_t next_rows = sum_rows + items[j].tokens;
            if (next_rows > cap) continue;
            const double item_pairs = prefill_attention_pairs(items[j].pos, items[j].tokens);
            const bool below_min_wave = min_wave_tokens > 0 && next_rows <= (int64_t) min_wave_tokens;
            if (use_cost && !wave.empty() && !below_min_wave) {
                const double pred = ln.predict((double) next_rows, sum_pairs + item_pairs);
                if (pred > wave_budget) continue;
            }
            placed[j] = 1;
            wave.push_back(items[j].member);
            sum_rows = next_rows;
            sum_pairs += item_pairs;
            if (use_cost && wave.size() == 1)
                wave_budget = std::max(target_ms, ln.predict((double) sum_rows, sum_pairs));
        }
        if (!wave.empty()) waves.push_back(std::move(wave));
    }
    return waves;
}

/// True when a planned wave should execute through `ModelSession::prefill_batch()` instead of solo `prefill_chunk()`.
inline bool should_coalesce_wave(size_t wave_members, int64_t wave_tokens, int cap) {
    return wave_members >= 2 && cap > 0 && wave_tokens > 0 && wave_tokens <= cap;
}

/// One admitted member described for single-flight in-flight prefix join planning.
struct SingleFlightInput {
    int member = 0;             ///< index in the BGENM member list
    int slot = 0;               ///< target batch slot
    const int32_t* tokens = nullptr;
    int64_t n_tokens = 0;       ///< full prompt length (prefill covers [0, n_tokens - 1))
    int64_t at = 0;             ///< tokens already resumed/prefilled
    int64_t root_at = -1;       ///< planned root checkpoint boundary (-1 if none)
    int64_t turn_at = -1;       ///< planned turn checkpoint boundary (-1 if none)
    std::string_view scope;     ///< tenant cache isolation scope (exact match required)
    bool no_store = false;      ///< true => NEVER share or join
    bool cvec = false;          ///< control-vector state (exact match required)
    bool eligible = true;       ///< false when member is not ready / already cancelled
};

/// Single-flight dependency for one follower member (`leader < 0` when independent).
struct SingleFlightJoin {
    int leader = -1;            ///< index into the input array whose checkpoint this member will copy
    int64_t join_at = 0;        ///< prefix token count to copy once leader checkpoints at `join_at`
};

/// Acyclic single-flight join plan over concurrent `BGENM` members.
struct SingleFlightPlan {
    std::vector<SingleFlightJoin> joins;            ///< per-member join target
    std::vector<std::vector<int64_t>> leader_stops; ///< sorted unique checkpoint stops leaders must emit for followers
};

/// Plans single-flight in-flight prefix joins across concurrent `BGENM` members so followers copy the leader's
/// completed KV checkpoint instead of redundantly prefilling an identical system prompt or prefix in parallel.
/// Security & liveness invariants:
/// - NEVER shares or joins across differing `scope` values, differing `cvec`, or any `no_store` member.
/// - Disarms completely when `cache_enabled` or `slots_copy_ck` is false.
/// - Orders candidate leaders by strict total order `(at DESC, member ASC)` so dependencies form a guaranteed DAG.
inline SingleFlightPlan plan_single_flight(const std::vector<SingleFlightInput>& members, bool cache_enabled,
                                           bool slots_copy_ck, int64_t min_shared = kSingleFlightMinShared) {
    SingleFlightPlan plan;
    plan.joins.resize(members.size());
    plan.leader_stops.resize(members.size());
    if (!cache_enabled || !slots_copy_ck || members.size() < 2 || min_shared < 1) return plan;

    const auto rank_before = [&](size_t a, size_t b) {
        if (members[a].at != members[b].at) return members[a].at > members[b].at;
        return members[a].member < members[b].member;
    };

    for (size_t i = 0; i < members.size(); ++i) {
        const SingleFlightInput& fi = members[i];
        if (!fi.eligible || fi.no_store || !fi.tokens || fi.n_tokens <= 1 || fi.at >= fi.n_tokens - 1) continue;
        int best_leader = -1;
        int64_t best_join = 0;
        for (size_t j = 0; j < members.size(); ++j) {
            if (j == i || !rank_before(j, i)) continue;
            const SingleFlightInput& lj = members[j];
            if (!lj.eligible || lj.no_store || !lj.tokens || lj.n_tokens <= 1) continue;
            // Strict multi-tenant isolation: exact scope and control-vector equality required.
            if (lj.scope != fi.scope || lj.cvec != fi.cvec) continue;
            const int64_t lim = std::min(fi.n_tokens - 1, lj.n_tokens - 1);
            if (lim <= std::max(fi.at, lj.at)) continue;
            const int64_t common = shared_start(fi.tokens, lim, lj.tokens, lim);
            if (common <= lj.at || common <= fi.at || common - fi.at < min_shared) continue;

            // For whole-fill joins (`common == fi.n_tokens - 1`), join at `common` so the follower skips suffix prefill
            // completely — UNLESS the leader has a `turn_at` within the 128-token window-fold tail (in which case the
            // leader defers [turn_at..n-1) into BSlot::pend instead of taking a checkpoint at n-1, so both join at
            // `turn_at` and fold the tiny tail). For partial shared prefixes, snap to a nearby planned checkpoint when
            // within `min_shared` tokens to avoid taking an extra disposable checkpoint.
            int64_t join_at = common;
            constexpr int64_t kFoldTailMax = 128;
            if (common == fi.n_tokens - 1 && lj.turn_at > std::max(fi.at, lj.at) && lj.turn_at <= common &&
                lj.n_tokens - 1 - lj.turn_at <= kFoldTailMax && lj.turn_at - fi.at >= min_shared) {
                join_at = lj.turn_at;
            } else if (common < fi.n_tokens - 1) {
                int64_t best_planned = -1;
                for (const int64_t bnd : {lj.root_at, lj.turn_at}) {
                    if (bnd > std::max(fi.at, lj.at) && bnd <= common && bnd > best_planned) best_planned = bnd;
                }
                if (best_planned > 0 && best_planned - fi.at >= min_shared && common - best_planned < min_shared)
                    join_at = best_planned;
            }

            if (join_at > best_join || (join_at == best_join && best_leader >= 0 && rank_before(j, (size_t) best_leader))) {
                best_leader = (int) j;
                best_join = join_at;
            }
        }
        if (best_leader >= 0) {
            plan.joins[i] = {best_leader, best_join};
            auto& stops = plan.leader_stops[(size_t) best_leader];
            if (std::find(stops.begin(), stops.end(), best_join) == stops.end()) stops.push_back(best_join);
        }
    }
    for (auto& stops : plan.leader_stops) std::sort(stops.begin(), stops.end());
    return plan;
}

enum class AdmitRefusalKind {
    Wait,           ///< emit `BWAIT <slot>`: active or co-admitted work will free KV room when it finishes
    ContextKvRoom,  ///< emit `context_kv_room` error: nothing is running or admitted that could ever free room
};

/// Decides whether a KV-pool refusal for a member inside `BGENM` should answer `BWAIT <slot>` or a hard
/// `context_kv_room` error. If either an existing slot is running OR an earlier member in the same `BGENM` already
/// secured KV backing (and will run), the refused member waits instead of failing outright.
inline AdmitRefusalKind decide_admit_refusal(bool batch_running, int prior_admitted_in_batch) {
    return (batch_running || prior_admitted_in_batch > 0) ? AdmitRefusalKind::Wait : AdmitRefusalKind::ContextKvRoom;
}

}  // namespace basalt::program::serve
