// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (header-only, no GPU).
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <functional>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
inline int drafts_ahead(int T, int most) {
    if (most <= 1) return 0;
    return std::clamp(std::max(T, 2), 1, most - 1);
}

/// The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts
/// 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, then each further
/// row goes to the slot whose next draft is likeliest kept (the earlier slot on a tie), and rows no draft wants go round
/// the slots in turn (a lookup proposal may still take them). With more slots than rows each may take the cap.
inline std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<int> rows(n, 1);
    int left = cap - (int) n;
    for (; left > 0; --left) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (size_t) rows[i] - 1;   // the draft its next row would verify
            if (k < joint[i].size() && joint[i][k] > 0 && (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) best = i;
        }
        if (best == n) break;
        ++rows[best];
    }
    for (size_t i = 0; left > 0; i = (i + 1) % n, --left) ++rows[i];
    return rows;
}

/// Drafts with stated chances in a batch round: each slot verifies its leading drafts while the chance that all of them
/// are kept stays above kConfident x the busy share of the slots (with fewer slots busy a round's tokens fall while a row
/// costs about the same), at least kSpecMin and at most kSpecMax of them (as many as it has). kSpecMax = 5 matches the
/// 5-draft block of block-parallel drafters so batched rounds can verify the full drafted block without discarding the
/// fifth draft. After ingine-batch's batch_engine.cpp (Apache-2.0).
constexpr double kConfident = 0.5;
constexpr int kSpecMin = 2, kSpecMax = 5;

/// The rows of each slot's window by that rule (joint[i][k]: the chance slot i's drafts 0..k are all kept; `slots` the
/// batch slots there are), within `cap`: past it the least likely drafts beyond each slot's first kSpecMin come off first,
/// then a row at a time from the slot with most, the later slot on a tie, down to one each. With more slots than rows
/// each may take the cap.
inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap,
                                               int active_slots = 0) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    const size_t busy = active_slots > 0 ? std::max<size_t>(n, (size_t) active_slots) : n;
    const double theta = std::max(0.05, kConfident * (double) busy / (double) std::max<size_t>(busy, (size_t) slots));
    std::vector<int> rows(n, 1);
    int total = 0;
    for (size_t i = 0; i < n; ++i) {
        int k = 0;
        while (k < kSpecMax && k < (int) joint[i].size() && (joint[i][(size_t) k] > theta || k < kSpecMin)) ++k;
        rows[i] = 1 + k;
        total += rows[i];
    }
    while (total > cap) {   // the least likely draft past the first kSpecMin of its slot, the later slot on a tie
        size_t worst = n;
        for (size_t i = 0; i < n; ++i)
            if (rows[i] - 1 > kSpecMin && (worst == n || joint[i][(size_t) rows[i] - 2] <= joint[worst][(size_t) rows[worst] - 2])) worst = i;
        if (worst == n) break;
        --rows[worst];
        --total;
    }
    while (total > cap) {
        size_t most = 0;
        for (size_t i = 1; i < n; ++i)
            if (rows[i] >= rows[most]) most = i;
        --rows[most];
        --total;
    }
    return rows;
}

/// The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take
/// alone (`want`, at least 1 each). With no more slots than rows one pass serves them all: windows that fit together keep their rows, else the
/// rows are shared max-min fairly (the windows wanting least are served in full, the others split what is left evenly, a
/// remainder row going to the window wanting less, then the earlier slot), so no slot is held to one row while another
/// takes the pass. With more slots than rows each may take the cap.
inline std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap) {
    const size_t n = want.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return want[a] < want[b]; });
    std::vector<int> rows(n, 1);
    int left = cap;
    for (size_t k = 0; k < n; ++k) {
        const int rest = (int) (n - k);
        const int share = std::max(1, (left + rest - 1) / rest);
        rows[ord[k]] = std::max(1, std::min(want[ord[k]], share));
        left -= rows[ord[k]];
    }
    return rows;
}

/// The rows each slot's whole draft window may take in a round of `cap` rows over `slots` slots (full draft windows): an
/// even split, and when that leaves every slot a draft (two rows or more), one row more, the windows then fitted to the
/// round by batch_fair_shares. A split of one row a slot stays one row: a round where only some slots draft pays the
/// drafting slots' wider window for a few slots' drafts.
inline int full_window_rows(int cap, int slots) {
    const int n = std::max(1, slots), even = std::max(1, cap / n);
    return even >= 2 && cap % n != 0 ? even + 1 : even;
}

/// The row cap of one job of a split pipeline's continuation (`job_slots` of `total_slots` in flight). A full draft model
/// gives its job the whole batch: its windows are split over the job's own slots (pipeline_share_slots), not over the
/// round's. Other models share the batch's rows over the round's slots.
inline int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft) {
    if (full_draft) return batch_rows;
    return std::max(job_slots, (batch_rows * job_slots + total_slots - 1) / total_slots);
}

/// The slots that share a job's rows (full_window_rows, and the drafts a job's slots may take): its own slots for a full
/// draft model, else all the round's slots.
inline int pipeline_share_slots(int job_slots, int total_slots, bool full_draft) {
    return full_draft ? job_slots : total_slots;
}

/// The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot
/// order: each group starts at the first window not yet taken and takes every later one that still fits. Any window
/// larger than `cap` runs alone in its own group rather than being dropped.
inline std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                                     size_t max_segs = basalt::kernels::kWindowSegsMax) {
    std::vector<std::vector<size_t>> out;
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<bool> taken(rows.size(), false);
    for (size_t first = 0; first < rows.size(); ++first) {
        if (taken[first]) continue;
        std::vector<size_t> group;
        if (rows[first] > cap) {
            group.push_back(first);
            taken[first] = true;
            out.push_back(std::move(group));
            continue;
        }
        int n = 0;
        for (size_t i = first; i < rows.size() && group.size() < seg_cap; ++i)
            if (!taken[i] && n + rows[i] <= cap) {
                group.push_back(i);
                taken[i] = true;
                n += rows[i];
            }
        out.push_back(std::move(group));
    }
    return out;
}

/// How a round's windows are cut into groups, by what the rounds measured: a model's cost a row is not smooth in the group's
/// rows (a device-planned tail that holds a few rows, an attention tile, a kernel that runs a wide window in tiles), and the
/// engine does not know where it bends. For each class of a round's total rows (see klass) every number
/// of near-equal groups (1..4) keeps a running mean of the rows a millisecond of the round's windows took; a round takes the
/// number that has run fastest (a split only when it beats one group by kClear), a number never run is tried now and then, and every 24th round of the class tries the next number
/// so the means follow the state (the experts' placement, the slots' lengths) the measurements were made in. A retry that leaves
/// the number it tried clearly behind (kClear) waits twice as long before the class's next one, up to kBackoffMax times; a retry
/// that does not starts the wait over. A model whose wide window is cheapest a row keeps one group; a model whose narrow groups
/// are cheaper splits.
class GroupPolicy {
public:
    static constexpr int kClasses = 15, kArms = 4;
    GroupPolicy() {
        for (int k = 0; k < kClasses; ++k) due_[k] = wait_[k] = kRefreshEvery;
    }
    /// The row-count class of a round: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256 rows and more (a run's ramp,
    /// its slots joining, passes through the classes its steady rounds do not share).
    static int klass(int rows) {
        static constexpr int up[kClasses - 1] = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256};
        int k = 0;
        while (k < kClasses - 1 && rows > up[k]) ++k;
        return k;
    }
    /// The groups of `rows` (one per slot window) under `cap` rows and `max_segs` segments a group.
    std::vector<std::vector<size_t>> groups(const std::vector<int>& rows, int cap, size_t max_segs) {
        auto one = batch_groups(rows, cap, max_segs);
        ++round_;
        last_arms_ = 0;
        if (rows.size() < 2 || one.size() > 1) return one;   // a window of more rows than one group takes already splits
        int total = 0;
        for (const int r : rows) total += r;
        const int key = klass(total), kmax = (int) std::min<size_t>(rows.size(), kArms);
        int k = 1;
        const int64_t r = ++rounds_[key];
        last_retry_ = false;
        if (probe_left_ > 0 && probe_key_ == key) {   // a probe of a number whose mean was old: it holds for a few rounds
            k = probe_k_;
            last_retry_ = --probe_left_ == 0;
        } else if (n_[key][1] >= kMinSamples) {
            probe_left_ = 0;
            probe_stale_ = false;
            // one window unless a split measured clearly faster: every window repeats its fixed costs (the drafter's
            // screen, the plan, the commit, the launches), which a near tie leaves unmeasured
            double best = value_[key][1] * (1.0 + kClear);
            for (int a = 2; a <= kmax; ++a)
                if (n_[key][a] >= 2 && value_[key][a] > best) { best = value_[key][a]; k = a; }
            int unmeasured = 0;
            for (int a = 2; a <= kmax && unmeasured == 0; ++a)
                if (n_[key][a] < 2) unmeasured = a;
            if (unmeasured != 0 && round_ % 8 == 0) {
                k = unmeasured;
            } else if (r >= due_[key]) {   // the next number: its mean follows the state too
                last_best_ = k;
                // every other number in turn (the retry after the best's is not always the same one: a number the retries
                // skipped keeps a mean from a past state, a transient one included, and is never measured again)
                int a = probe_[key];
                do { a = a % kmax + 1; } while (a == k);
                probe_[key] = a;
                k = a;
                last_retry_ = true;
                // a number last measured long ago is measured again over a few rounds, which replace its old mean (one
                // round at a rate of kRate would take a dozen retries, each waiting longer, to move it)
                if (rounds_[key] - seen_[key][a] > 3 * kRefreshEvery && n_[key][a] > 0) {
                    probe_stale_ = true;
                    probe_key_ = key;
                    probe_k_ = a;
                    probe_left_ = kProbeRounds - 1;
                    probe_seen_ = 0;
                    last_retry_ = probe_left_ == 0;
                }
            }
        }
        auto g = k == 1 ? std::move(one) : batch_groups(rows, (total + k - 1) / k, max_segs);
        last_key_ = key;
        last_arms_ = (int) std::min<size_t>(g.size(), kArms);
        ++taken_[last_arms_];
        return g;
    }
    /// The round's windows (all its groups) took `ms` for `rows` rows in all.
    void observe_round(int rows, double ms) {
        if (last_arms_ == 0 || rows < 1 || ms <= 0.0) return;
        const double v = (double) rows / ms;
        double& val = value_[last_key_][last_arms_];
        int& n = n_[last_key_][last_arms_];
        if (probe_stale_) {
            val = ++probe_seen_ == 1 ? v : val + (v - val) / (double) probe_seen_;
            if (probe_left_ == 0) probe_stale_ = false;
        } else {
            val = n == 0 ? v : val + kRate * (v - val);
        }
        seen_[last_key_][last_arms_] = rounds_[last_key_];
        if (n < 1 << 20) ++n;
        if (last_retry_) {   // a number clearly behind the fastest waits longer for its next retry
            const double best = value_[last_key_][last_best_];
            wait_[last_key_] = best > 0.0 && val < best * (1.0 - kClear) ? std::min(2 * wait_[last_key_], kRefreshEvery * kBackoffMax)
                                                                         : kRefreshEvery;
            due_[last_key_] = rounds_[last_key_] + wait_[last_key_];
            last_retry_ = false;
        }
        last_arms_ = 0;
    }
    /// The rounds cut into 1..4 groups since the last call, and the rows a ms (x100) of each measured number of groups for the
    /// classes seen; empty before any round.
    std::string describe() {
        std::string out;
        char b[96];
        for (int a = 1; a <= kArms; ++a) {
            std::snprintf(b, sizeof b, "%s%d groups x%lld", a > 1 ? ", " : "", a, (long long) taken_[a]);
            out += b;
            taken_[a] = 0;
        }
        out += "; rows a ms by round class (4,8,12,16,24,32,48,64,96,128,160,192,224,256) and groups:";
        for (int k = 0; k < kClasses; ++k) {
            bool any = false;
            for (int a = 1; a <= kArms; ++a) any = any || n_[k][a] > 0;
            if (!any) continue;
            std::snprintf(b, sizeof b, " [%d:", k);
            out += b;
            for (int a = 1; a <= kArms; ++a) {
                std::snprintf(b, sizeof b, " %.2f", n_[k][a] > 0 ? value_[k][a] : 0.0);
                out += b;
            }
            out += "]";
        }
        return out;
    }
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    static constexpr int kMinSamples = 3, kProbeRounds = 2;
    static constexpr int64_t kRefreshEvery = 24, kBackoffMax = 16;
    double value_[kClasses][kArms + 1] = {};
    int n_[kClasses][kArms + 1] = {};
    int64_t round_ = 0;
    int64_t rounds_[kClasses] = {};   ///< the class's rounds, its next retry and the wait before the one after
    int64_t due_[kClasses], wait_[kClasses];
    int probe_[kClasses] = {};   ///< the class's last retried number
    int64_t seen_[kClasses][kArms + 1] = {};   ///< the class's round of each number's last measurement
    int probe_left_ = 0, probe_key_ = 0, probe_k_ = 1, probe_seen_ = 0;   ///< a probe of an old mean in progress
    bool probe_stale_ = false;
    int64_t taken_[kArms + 1] = {};
    int last_key_ = 0, last_arms_ = 0, last_best_ = 1;
    bool last_retry_ = false;
};

/// Two ways to run a round, chosen by what the rounds measured: for each class of running slots (as GroupPolicy's classes) the
/// rounds keep a running mean of the tokens a millisecond of the whole round gave each way (arm 0 and arm 1). An arm holds for
/// a run of kRun rounds, whose first is not counted (its windows verify the drafts the round before made, or made none); each
/// arm is measured kMinSamples times, arm 0 first, then the faster one runs and every kRefreshRuns-th run of the class tries the
/// other, so the means follow the state; as GroupPolicy's retries, one that leaves the other arm clearly behind doubles the
/// wait before the next, up to kBackoffMax times. A lone slot always takes arm 0.
class RoundArms {
public:
    static constexpr int kRun = 4, kMinSamples = 2, kRefreshRuns = 32, kBackoffMax = 8;
    RoundArms() {
        for (int k = 0; k < GroupPolicy::kClasses; ++k) due_[k] = wait_[k] = kRefreshRuns;
    }
    /// Whether this round of `slots` running slots takes arm 0.
    bool first(int slots) {
        if (slots < 2) {
            key_ = -1;
            retry_ = false;
            return true;
        }
        const int key = GroupPolicy::klass(slots);
        if (key != key_ || ++run_ >= kRun) {
            if (retry_ && key_ >= 0) {   // the retried arm's run ended: clearly behind, the next retry waits longer
                const double best = value_[key_][1 - arm_];
                wait_[key_] = best > 0.0 && value_[key_][arm_] < best * (1.0 - kClear) ? std::min<int64_t>(2 * wait_[key_], kRefreshRuns * kBackoffMax)
                                                                                       : kRefreshRuns;
                due_[key_] = runs_[key_] + wait_[key_];
                retry_ = false;
            }
            if (key != key_) key_ = key;
            run_ = 0;
            ++runs_[key];
            arm_ = pick(key);
        }
        return arm_ == 0;
    }
    /// The round gave `tokens` tokens in `ms`.
    void observe(int tokens, double ms) {
        if (key_ < 0 || run_ == 0 || tokens < 1 || ms <= 0.0) return;
        const double v = (double) tokens / ms;
        double& val = value_[key_][arm_];
        int& n = n_[key_][arm_];
        val = n == 0 ? v : val + kRate * (v - val);
        if (n < 1 << 20) ++n;
    }
    /// The tokens a ms (x1) of arm 0 and arm 1 for the classes measured; empty before any.
    std::string describe() const {
        std::string out;
        char b[64];
        for (int k = 0; k < GroupPolicy::kClasses; ++k) {
            if (n_[k][0] + n_[k][1] == 0) continue;
            std::snprintf(b, sizeof b, " [%d: %.3f %.3f]", k, value_[k][0], value_[k][1]);
            out += b;
        }
        return out;
    }
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    int pick(int key) {
        if (n_[key][0] < kMinSamples) return 0;
        if (n_[key][1] < kMinSamples) return 1;
        const int best = value_[key][1] > value_[key][0] ? 1 : 0;
        if (runs_[key] < due_[key]) return best;
        retry_ = true;
        return 1 - best;
    }
    double value_[GroupPolicy::kClasses][2] = {};
    int n_[GroupPolicy::kClasses][2] = {};
    int key_ = -1, arm_ = 0, run_ = 0;
    int64_t runs_[GroupPolicy::kClasses] = {};   ///< the class's runs, its next retry and the wait before the one after
    int64_t due_[GroupPolicy::kClasses], wait_[GroupPolicy::kClasses];
    bool retry_ = false;
};

/// Whether a round's slots draft (arm 0) or run one row a slot (arm 1): a draft row's cost against what it returns depends on
/// the model's window (a row of the same sequence, an expert tail that plans a wider window another way) and on its drafter
/// (one pass for every slot or one slot at a time).  A lone slot always drafts (the solo loop's rule).
class SpecPolicy : public RoundArms {
public:
    bool draft(int slots) { return first(slots); }
};

/// Minimum off-card routed-expert share that benefits from DraftCost's adaptive per-row miss-cost pruning.
/// High-hit / full-VRAM hosts stay untouched (no calibration probes); partial-VRAM single-GPU hosts enable it
/// automatically whenever the model opts into measured rounds or full draft windows.
constexpr double kDraftCostMinOffCardShare = 0.15;

/// Whether decode rounds (`active_slots >= 1`) should price per-slot draft rows with `DraftCost`.
/// Partial-VRAM single-GPU MoE hosts enable it for both solo and batched rounds; full-VRAM hosts stay untouched
/// unless `force_full_draft` is requested for batched full-draft models.
inline bool should_use_draft_cost(bool reproducible, int max_window, bool split_pipeline, bool full_draft,
                                  bool measured_rounds, int routed_experts, double off_card_share,
                                  bool force_full_draft = false, int active_slots = 2) {
    if (reproducible || max_window <= 1 || split_pipeline || active_slots < 1) return false;
    if (!measured_rounds && !full_draft) return false;
    if (routed_experts > 0 && off_card_share >= kDraftCostMinOffCardShare) return true;
    if (active_slots > 1 && full_draft) return force_full_draft;
    return false;
}

/// How many draft rows a decode round takes (for full_draft_windows or measured MoE models), from a calibrated cost of
/// a window of `n` active slots and `R = n + d` total rows: t(n, R) = a + b R + c U(n + rho d), where
/// U(x) = E (1 - (1 - k / E)^x) is the expected unique experts routed by `x` effective independent rows (E experts, k
/// a row) and `rho` in (0, 1] models same-slot temporal expert locality across the `d` draft rows. (a, b, c) are fitted
/// by exact active-set non-negative least squares using unbiased deterministic feature/prediction IRLS scaling with
/// scale-invariant ridge, profiled over candidate `rho` values. Concurrency buckets ({1}, {2..3}, {4..5}, {6..8},
/// {9..15}, {16+}) fit their own (a, b, c) once anchored so low-concurrency rounds never under-price high-concurrency
/// miss costs, falling back to the global multi-concurrency fit before a bucket calibrates. Until the fit holds across distinct widths,
/// rounds take full windows with paired structured probes at 0, 1/3, and 2/3 of available draft room; once calibrated,
/// bounded periodic width refreshes prevent narrow-band selection-bias drift.
/// Adapted from NInfer (Apache-2.0), src/models/common/speculative/cost_model.cpp and controller.cpp.
class DraftCost {
public:
    void set_experts(int n_expert, int k) {
        e_ = n_expert;
        k_ = k;
    }
    void set_can_skip_draft(bool on) { can_skip_draft_ = on; }
    void note_fresh_batch() { last_max_take_ = -1; }
    double uniq_eff(int n_slots, int rows, double rho) const {
        if (e_ <= 0 || k_ <= 0) return 0.0;
        const int ns = std::clamp(n_slots, 1, std::max(1, rows));
        const double eff = (double) ns + rho * (double) std::max(0, rows - ns);
        return (double) e_ * (1.0 - std::pow(1.0 - (double) k_ / (double) e_, eff));
    }
    double uniq(int rows) const { return uniq_eff(rows, rows, 1.0); }
    /// A window of `n_slots` active slots and `rows` total rows took `ms`.
    void observe(int n_slots, int rows, double ms) {
        if (rows < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
        const int ns = std::clamp(n_slots, 1, rows);
        const int bk = bucket_of(ns);
        if (rows < min_rows_) min_rows_ = rows;
        if (rows > max_rows_) max_rows_ = rows;
        if (rows < b_min_rows_[bk]) b_min_rows_[bk] = rows;
        if (rows > b_max_rows_[bk]) b_max_rows_[bk] = rows;
        if (b_obs_max_n_[bk] == 0) b_obs_min_n_[bk] = b_obs_max_n_[bk] = ns;
        else {
            b_obs_min_n_[bk] = std::min(b_obs_min_n_[bk], ns);
            b_obs_max_n_[bk] = std::max(b_obs_max_n_[bk], ns);
        }
        if (obs_max_n_ == 0) obs_min_n_ = obs_max_n_ = ns;
        else {
            obs_min_n_ = std::min(obs_min_n_, ns);
            obs_max_n_ = std::max(obs_max_n_, ns);
        }
        // Deterministic IRLS scaling: weight by the current model prediction (when fitted) or sqrt(rows) before
        // calibration instead of dividing by the noisy observation `ms`, eliminating 1/ms^2 downward bias at narrow
        // high-variance widths and damping isolated transient spikes. Require a signed streak outside the hysteresis
        // band before accelerating forgetting so normal miss-rate jitter does not trigger probe storms.
        double scale = std::sqrt((double) rows);
        double y_ms = ms;
        double keep = kKeep;
        if (ok_) {
            const double pred = predict(ns, rows);
            scale = std::max(1e-3, pred);
            int& ds = b_drift_streak_[bk];
            if (ms < kDriftLo * scale) ds = ds < 0 ? ds - 1 : -1;
            else if (ms > kDriftHi * scale) ds = ds > 0 ? ds + 1 : 1;
            else ds = 0;
            const bool refresh_faster = last_wide_refresh_ && ms < kDriftLo * scale;
            if (std::abs(ds) >= kDriftStreak || refresh_faster) {
                keep = 0.90;
                if (n_probe_left_ == 0) {
                    probe_n_ = ns;
                    n_probe_left_ = 4;
                }
            } else if (b_ok_[bk]) {
                y_ms = std::clamp(ms, 0.25 * scale, 2.5 * scale);
            }
        }
        last_wide_refresh_ = false;
        const double inv_s = 1.0 / scale;
        const double y = y_ms * inv_s;
        for (int c = 0; c < kNumRhos; ++c) {
            const double f[3] = {inv_s, (double) rows * inv_s, uniq_eff(ns, rows, kRhos[c]) * inv_s};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    m_[c][i][j] = keep * m_[c][i][j] + f[i] * f[j];
                    bm_[bk][c][i][j] = keep * bm_[bk][c][i][j] + f[i] * f[j];
                }
                v_[c][i] = keep * v_[c][i] + f[i] * y;
                bv_[bk][c][i] = keep * bv_[bk][c][i] + f[i] * y;
            }
            y2_[c] = keep * y2_[c] + y * y;
            by2_[bk][c] = keep * by2_[bk][c] + y * y;
        }
        w_ = keep * w_ + 1.0;
        bw_[bk] = keep * bw_[bk] + 1.0;
        ++n_;
        ++bn_[bk];
        fit(bk);
    }
    /// Independent-row convenience overload (`n_slots == rows`).
    void observe(int rows, double ms) { observe(rows, rows, ms); }
    /// Per-round skippable drafter overhead took `ms` at concurrency `n_slots`.
    void observe_draft(int n_slots, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        const auto ema = [](double& val, int64_t& cnt, double x) {
            if (cnt >= 4 && val > 0.0) x = std::min(x, std::max(val * 3.0, val + 25.0));
            val = cnt == 0 ? x : val + 0.1 * (x - val);
            ++cnt;
        };
        ema(draft_ms_, nd_, ms);
        if (n_slots > 0) ema(b_draft_ms_[bucket_of(n_slots)], b_nd_[bucket_of(n_slots)], ms);
    }
    void observe_draft(double ms) { observe_draft(0, ms); }
    double draft_ms_for(int n_slots) const {
        if (n_slots > 0 && b_nd_[bucket_of(n_slots)] > 0) return b_draft_ms_[bucket_of(n_slots)];
        return draft_ms_;
    }
    bool ready() const { return ok_; }
    double rho() const { return kRhos[best_rho_]; }
    double predict(int n_slots, int rows) const {
        const int ns = std::clamp(n_slots, 1, std::max(1, rows));
        const int bk = bucket_of(ns);
        const double* p = b_ok_[bk] ? bp_[bk] : p_;
        const double r = kRhos[b_ok_[bk] ? b_rho_[bk] : best_rho_];
        return std::max(1e-3, p[0] + p[1] * rows + p[2] * uniq_eff(ns, rows, r));
    }
    double predict(int rows) const { return predict(rows, rows); }
    /// Maximum drafts to ask the drafter to generate for the next round at concurrency `n_next`, given `slot_taken`
    /// drafts verified by this slot this round (or -1 if it had no drafts to offer) and `max_drafts = max_window - 1`.
    /// Keeps full `max_drafts` while calibrating, on concurrency drops/expansions, or ahead of probe/refresh rounds.
    /// Returns 0 on calibrated steady rounds where zero drafts outperformed speculative drafting for every slot.
    int next_draft_cap(int n_next, int slot_taken, int max_drafts) const {
        if (max_drafts <= 0) return 0;
        if (!ok_ || n_next <= 0 || last_was_probe_) return max_drafts;
        if (n_probe_left_ > 0 && n_next == probe_n_) return max_drafts;
        if ((rounds_ + 1) % kRefreshEvery == 0) return max_drafts;
        const int bk = bucket_of(n_next);
        if (!b_ok_[bk] && !b_probed_[bk]) return max_drafts;
        const int lo_n = probed_max_n_ > 0 ? std::min(obs_min_n_, probed_min_n_) : obs_min_n_;
        const int hi_n = probed_max_n_ > 0 ? std::max(obs_max_n_, probed_max_n_) : obs_max_n_;
        if (hi_n > 0 && (n_next > hi_n || n_next < lo_n)) return max_drafts;
        if (last_share_n_ > 0 && n_next < last_share_n_) return max_drafts;
        if (can_skip_draft_ && last_max_take_ == 0 && slot_taken <= 0) return 0;
        if (max_drafts == 1) return 1;
        const int base = slot_taken >= 0 ? slot_taken : std::max(1, last_max_take_);
        return std::clamp(base + 1, 1, max_drafts);
    }
    /// Every slot's rows (one at least, `most` at most) from each slot's chances that its drafts 1.. are all accepted
    /// (joint[i][j], falling in j): the drafts taken in order of their chance while the expected tokens a ms grow.
    /// rounds_: the calls so far, for the paired calibration probes before the fit holds.
    std::vector<int> shares(const std::vector<std::vector<double>>& joint, int most, int cap) {
        const int n = (int) joint.size();
        std::vector<int> out((size_t) n, 1);
        ++rounds_;
        std::vector<std::pair<double, int>> marg;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < (int) joint[(size_t) i].size() && j + 1 < most; ++j) marg.push_back({joint[(size_t) i][(size_t) j], i});
        std::stable_sort(marg.begin(), marg.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        const int room = std::max(0, std::min((int) marg.size(), cap - n));
        int take = room;
        bool was_probe = false;
        if (!ok_) {
            was_probe = true;
            if (rounds_ % 3 == 0 && room > 0) {
                const int slot = (int) ((probes_ / 2) % 3);
                ++probes_;
                take = (room * slot) / 3;
            }
        } else {
            bool new_n = false;
            if (n > 0 && room > 0) {
                const int bk = bucket_of(n);
                const int lo_n = probed_max_n_ > 0 ? std::min(obs_min_n_, probed_min_n_) : obs_min_n_;
                const int hi_n = probed_max_n_ > 0 ? std::max(obs_max_n_, probed_max_n_) : obs_max_n_;
                if ((hi_n > 0 && (n > hi_n || n < lo_n)) || (!b_ok_[bk] && !b_probed_[bk])) {
                    probed_min_n_ = probed_max_n_ == 0 ? std::min(lo_n, n) : std::min(probed_min_n_, n);
                    probed_max_n_ = probed_max_n_ == 0 ? std::max(hi_n, n) : std::max(probed_max_n_, n);
                    b_probed_[bk] = true;
                    probe_n_ = n;
                    n_probe_left_ = 4;
                    new_n = true;
                }
            }
            // Zero-draft decode skips draft_batch when supported, so m == 0 pays no drafter latency.
            const double dms = draft_ms_for(n);
            double tok = n, best = n / (predict(n, n) + (can_skip_draft_ ? 0.0 : dms));
            take = 0;
            for (int m = 1; m <= room; ++m) {
                tok += marg[(size_t) m - 1].first;
                const double v = tok / (predict(n, n + m) + dms);
                if (v > best) {
                    best = v;
                    take = m;
                }
            }
            if (!new_n && n_probe_left_ > 0 && n == probe_n_ && room > 0 && rounds_ % 2 == 0) {
                --n_probe_left_;
                if (marg[0].first >= 0.5) {
                    take = n_probe_left_ >= 2 ? room : room / 3;
                    was_probe = true;
                }
            } else if (!new_n && room > 0 && marg[0].first >= 0.5 && rounds_ % kRefreshEvery == 0) {
                // Bounded periodic anchor refresh keeps both wide and narrow widths represented in the decaying
                // Gram matrix so a transient miss spike cannot trap the controller in a narrow-band spiral.
                if (take < room) {
                    const bool probe_wide = (refresh_phase_ % 3 != 2);
                    take = probe_wide ? room : (room / 3);
                    last_wide_refresh_ = probe_wide;
                    was_probe = true;
                } else if (refresh_phase_ % 2 == 1) {
                    take = room / 3;
                    was_probe = true;
                }
                ++refresh_phase_;
            }
        }
        int max_take = 0;
        for (int m = 0; m < take; ++m) {
            const int r = ++out[(size_t) marg[(size_t) m].second];
            if (r - 1 > max_take) max_take = r - 1;
        }
        last_share_n_ = n;
        last_was_probe_ = was_probe;
        if (!was_probe && room > 0) last_max_take_ = max_take;
        return out;
    }
    std::string describe() const {
        const int bk = last_share_n_ > 0 ? bucket_of(last_share_n_) : -1;
        const bool use_b = bk >= 0 && b_ok_[bk];
        const double* p = use_b ? bp_[bk] : p_;
        const double r = kRhos[use_b ? b_rho_[bk] : best_rho_];
        char b[224];
        std::snprintf(b, sizeof b,
                      "t(n, R) = %.3f + %.4f R + %.4f U(n + %.2f d) ms, drafter %.3f ms (%s%s, %lld windows)",
                      p[0], p[1], p[2], r, draft_ms_for(last_share_n_), ok_ ? "fitted" : "calibrating",
                      use_b ? " bucket" : "", (long long) n_);
        return b;
    }
private:
    static constexpr int kBuckets = 6;            // {1}, {2..3}, {4..5}, {6..8}, {9..15}, {16+}
    static constexpr double kKeep = 0.997;        // an old window's weight fades by this a window (half-life ~230)
    static constexpr int64_t kRefreshEvery = 256; // periodic anchor probe cadence once calibrated
    static constexpr double kDriftLo = 0.65, kDriftHi = 1.50;
    static constexpr int kDriftStreak = 8;
    static constexpr int kNumRhos = 5;
    static constexpr double kRhos[kNumRhos] = {0.20, 0.35, 0.50, 0.70, 1.00};
    static int bucket_of(int n_slots) {
        return n_slots <= 1 ? 0 : n_slots <= 3 ? 1 : n_slots <= 5 ? 2 : n_slots <= 8 ? 3 : n_slots <= 15 ? 4 : 5;
    }
    // Exact active-set 3-variable NNLS on unit-RMS scaled columns with a scale-invariant relative ridge,
    // enumerating all 7 non-empty active subsets so correlated (R, U) columns converge cleanly.
    // Single-concurrency MoE fits keep a moderate ridge on linear slope `b` (2e-3) to prevent collinear jitter
    // from collapsing `c -> 0`, while multi-concurrency fits relax it to 1e-4 once `R` and `U` separate.
    bool solve_nnls(const double m[3][3], const double v[3], double y2, double w, bool multi_n, double out_p[3],
                    double& out_obj) const {
        if (w <= 0.0) return false;
        double norm[3], g[3][3], r[3];
        for (int i = 0; i < 3; ++i) norm[i] = m[i][i] > 0.0 ? std::sqrt(m[i][i] / w) : 0.0;
        for (int i = 0; i < 3; ++i) {
            r[i] = norm[i] > 0.0 ? v[i] / norm[i] : 0.0;
            for (int j = 0; j < 3; ++j)
                g[i][j] = norm[i] > 0.0 && norm[j] > 0.0 ? m[i][j] / (norm[i] * norm[j]) : 0.0;
        }
        const double reg[3] = {1e-6, (e_ > 0 && k_ > 0) ? (multi_n ? 1e-4 : 2e-3) : 1e-5, 1e-5};
        double best_obj = 1e300;
        bool found = false;
        double best_p[3] = {0.0, 0.0, 0.0};
        for (int mask = 1; mask < 8; ++mask) {
            int idx[3], ks = 0;
            bool valid = true;
            for (int i = 0; i < 3; ++i) {
                if ((mask >> i) & 1) {
                    if (norm[i] <= 0.0) { valid = false; break; }
                    idx[ks++] = i;
                }
            }
            if (!valid || ks == 0) continue;
            double a[3][3] = {}, b[3] = {};
            for (int row = 0; row < ks; ++row) {
                b[row] = r[idx[row]];
                for (int col = 0; col < ks; ++col) {
                    a[row][col] = g[idx[row]][idx[col]];
                    if (row == col) a[row][col] += w * reg[idx[row]];
                }
            }
            bool singular = false;
            for (int col = 0; col < ks; ++col) {
                int piv = col;
                for (int row = col + 1; row < ks; ++row)
                    if (std::fabs(a[row][col]) > std::fabs(a[piv][col])) piv = row;
                if (std::fabs(a[piv][col]) < 1e-15) { singular = true; break; }
                if (piv != col) {
                    for (int c = col; c < ks; ++c) std::swap(a[col][c], a[piv][c]);
                    std::swap(b[col], b[piv]);
                }
                for (int row = col + 1; row < ks; ++row) {
                    const double fac = a[row][col] / a[col][col];
                    for (int c = col; c < ks; ++c) a[row][c] -= fac * a[col][c];
                    b[row] -= fac * b[col];
                }
            }
            if (singular) continue;
            double sol[3] = {};
            bool nonneg = true;
            for (int row = ks - 1; row >= 0; --row) {
                double s = b[row];
                for (int c = row + 1; c < ks; ++c) s -= a[row][c] * sol[c];
                sol[row] = s / a[row][row];
                if (sol[row] < 0.0 || !std::isfinite(sol[row])) { nonneg = false; break; }
            }
            if (!nonneg) continue;
            double x[3] = {0.0, 0.0, 0.0};
            for (int row = 0; row < ks; ++row) x[idx[row]] = sol[row];
            double obj = y2;
            for (int i = 0; i < 3; ++i) {
                obj -= 2.0 * x[i] * r[i];
                obj += w * reg[i] * x[i] * x[i];
                for (int j = 0; j < 3; ++j) obj += x[i] * g[i][j] * x[j];
            }
            if (!found || obj < best_obj) {
                best_obj = obj;
                found = true;
                for (int i = 0; i < 3; ++i) best_p[i] = norm[i] > 0.0 ? x[i] / norm[i] : 0.0;
            }
        }
        if (!found || !(best_p[0] + best_p[1] + best_p[2] * uniq(1) > 0.0)) return false;
        for (int i = 0; i < 3; ++i) out_p[i] = best_p[i];
        out_obj = best_obj;
        return true;
    }
    bool fit_gram(const double m[kNumRhos][3][3], const double v[kNumRhos][3], const double y2[kNumRhos], double w,
                  bool multi_n, double out_p[3], int& out_rho) const {
        // When only a single concurrency n has been observed, n and d are collinear so rho is unidentifiable:
        // search from moderate same-slot locality (0.35, 0.50) outward and require a clear objective improvement
        // before abandoning locality for rho = 1.00. Once multiple concurrencies are observed, exact ties keep rho = 1.0.
        static constexpr int kMultiOrder[kNumRhos] = {4, 3, 2, 1, 0};
        static constexpr int kSingleOrder[kNumRhos] = {1, 2, 0, 3, 4};
        const int* order = multi_n ? kMultiOrder : kSingleOrder;
        double best_obj = 1e300;
        double best_p[3] = {};
        int best_c = -1;
        for (int idx = 0; idx < kNumRhos; ++idx) {
            const int c = order[idx];
            double p[3] = {}, obj = 0.0;
            if (!solve_nnls(m[c], v[c], y2[c], w, multi_n, p, obj)) continue;
            const double margin = multi_n ? 1e-12 : std::max(1e-12, 0.002 * std::max(best_obj, 1e-6 * w));
            if (best_c < 0 || obj < best_obj - margin) {
                best_obj = obj;
                best_c = c;
                for (int i = 0; i < 3; ++i) best_p[i] = p[i];
            }
        }
        if (best_c < 0) return false;
        for (int i = 0; i < 3; ++i) out_p[i] = best_p[i];
        out_rho = best_c;
        return true;
    }
    void fit(int bk) {
        if (n_ < kMinWindows || w_ <= 0.0 || min_rows_ >= max_rows_) return;
        if (max_rows_ - min_rows_ < 2 && max_rows_ > 3) return;
        if (!fit_gram(m_, v_, y2_, w_, obs_max_n_ > obs_min_n_, p_, best_rho_)) return;
        ok_ = true;
        if (bn_[bk] < kBucketMinWindows || bw_[bk] <= 0.0 || b_min_rows_[bk] >= b_max_rows_[bk]) return;
        if (b_max_rows_[bk] - b_min_rows_[bk] < 2 && b_max_rows_[bk] > 3) return;
        if (fit_gram(bm_[bk], bv_[bk], by2_[bk], bw_[bk], b_obs_max_n_[bk] > b_obs_min_n_[bk], bp_[bk], b_rho_[bk]))
            b_ok_[bk] = true;
    }
    static constexpr int64_t kMinWindows = 24;
    static constexpr int64_t kBucketMinWindows = 12;
    int e_ = 0, k_ = 0;
    double m_[kNumRhos][3][3] = {}, v_[kNumRhos][3] = {}, y2_[kNumRhos] = {}, p_[3] = {}, w_ = 0.0;
    double bm_[kBuckets][kNumRhos][3][3] = {}, bv_[kBuckets][kNumRhos][3] = {}, by2_[kBuckets][kNumRhos] = {};
    double bp_[kBuckets][3] = {}, bw_[kBuckets] = {}, b_draft_ms_[kBuckets] = {};
    double draft_ms_ = 0.0;
    int64_t n_ = 0, nd_ = 0, rounds_ = 0, probes_ = 0, refresh_phase_ = 0, bn_[kBuckets] = {}, b_nd_[kBuckets] = {};
    int min_rows_ = 1 << 30, max_rows_ = 0;
    int b_min_rows_[kBuckets] = {1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30}, b_max_rows_[kBuckets] = {};
    int obs_min_n_ = 0, obs_max_n_ = 0, probed_min_n_ = 0, probed_max_n_ = 0, probe_n_ = 0, n_probe_left_ = 0;
    int b_obs_min_n_[kBuckets] = {}, b_obs_max_n_[kBuckets] = {};
    int b_drift_streak_[kBuckets] = {};
    int best_rho_ = 1, b_rho_[kBuckets] = {1, 1, 1, 1, 1, 1};
    int last_share_n_ = 0, last_max_take_ = -1;
    bool b_ok_[kBuckets] = {}, b_probed_[kBuckets] = {};
    bool last_wide_refresh_ = false, last_was_probe_ = false, can_skip_draft_ = true, ok_ = false;
};

/// Whether a round runs every ready slot (arm 0) or one of them while the others wait (arm 1): on a model whose rows of
/// different sequences share little (each conversation routes its own experts) a lone slot's window with its full drafts
/// can give more tokens a ms than a batch of all, so a batched round is never slower than serving its slots in turn.
/// Splits `rows` (with >= `n_stages` windows) into `n_stages` row-balanced microbatches of at most `cap` rows and
/// `max_segs` segments each for N-card split pipelining, keeping slot order inside each microbatch. Falls back to
/// `batch_groups` when fewer than `n_stages` windows exist or the windows do not fit into `n_stages` non-empty groups.
inline std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap, int n_stages = 2,
                                                              size_t max_segs = basalt::kernels::kWindowSegsMax) {
    const int k = std::max(2, n_stages);
    if ((int) rows.size() < k) return batch_groups(rows, cap, max_segs);
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<size_t> ord(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return rows[a] > rows[b]; });
    std::vector<std::vector<size_t>> g((size_t) k);
    std::vector<int> sum((size_t) k, 0);
    for (const size_t idx : ord) {
        const int r = rows[idx];
        int best = -1;
        for (int b = 0; b < k; ++b) {
            if (g[(size_t) b].size() < seg_cap && sum[(size_t) b] + r <= cap &&
                (best < 0 || sum[(size_t) b] < sum[(size_t) best])) {
                best = b;
            }
        }
        if (best < 0) return batch_groups(rows, cap, max_segs);
        g[(size_t) best].push_back(idx);
        sum[(size_t) best] += r;
    }
    for (int b = 0; b < k; ++b) {
        if (g[(size_t) b].empty()) return batch_groups(rows, cap, max_segs);
        std::sort(g[(size_t) b].begin(), g[(size_t) b].end());
    }
    return g;
}

/// Online per-stage and round-trip duration estimator for N-stage SplitPipe microbatches indexed by slot count `m`.
/// Uses a smooth analytical prior `1.0 + 0.5 * (m - 1)` before observations arrive and refines each observed
/// slot count via EWMA from warm non-cold stage timings (including final-stage post-processing, drafting, and
/// async `draft_end` completion). Tracking both bottleneck stage time `ewma[m]` and total round-trip work
/// `rt_ewma[m]` avoids overestimating closed-ring latency when pipeline stages have asymmetric compute cost.
struct SplitPipeStageCost {
    static constexpr int kMaxSlots = 16;
    static constexpr double kAlpha = 0.25;
    static constexpr double kPriorSlope = 0.50;
    static constexpr int kProbeM2TargetObs = 2;
    static constexpr int kProbeM2MaxLaunches = 6;

    double ewma[kMaxSlots + 1] = {};
    int seen[kMaxSlots + 1] = {};
    double rt_ewma[kMaxSlots + 1] = {};
    int rt_seen[kMaxSlots + 1] = {};
    int probe_m2_launches = 0;

    static double prior_scale(int slots) {
        const int m = std::max(1, slots);
        return 1.0 + kPriorSlope * (double) (m - 1);
    }

    void reset() {
        for (int i = 0; i <= kMaxSlots; ++i) {
            ewma[i] = 0.0;
            seen[i] = 0;
            rt_ewma[i] = 0.0;
            rt_seen[i] = 0;
        }
        probe_m2_launches = 0;
    }

    bool want_m2_probe(int total_slots, int n_stages, int max_slots_per_group = 0) const {
        if (n_stages < 3 || total_slots <= n_stages) return false;
        if (max_slots_per_group > 0 && max_slots_per_group < 2) return false;
        return seen[2] < kProbeM2TargetObs && probe_m2_launches < kProbeM2MaxLaunches;
    }

    void note_m2_launch() {
        if (probe_m2_launches < kProbeM2MaxLaunches) ++probe_m2_launches;
    }

    void observe(int slots, double stage_ms, double rt_ms = 0.0) {
        if (slots < 1 || slots > kMaxSlots || !(stage_ms > 0.0) || !std::isfinite(stage_ms)) return;
        ewma[slots] = seen[slots] == 0 ? stage_ms : ewma[slots] + kAlpha * (stage_ms - ewma[slots]);
        if (seen[slots] < (1 << 20)) ++seen[slots];
        if (rt_ms > 0.0 && std::isfinite(rt_ms)) {
            const double clamped_rt = std::max(rt_ms, stage_ms);
            rt_ewma[slots] = rt_seen[slots] == 0 ? clamped_rt : rt_ewma[slots] + kAlpha * (clamped_rt - rt_ewma[slots]);
            if (rt_seen[slots] < (1 << 20)) ++rt_seen[slots];
        }
    }

    double estimate(int slots) const {
        const int m = std::max(1, slots);
        if (m <= kMaxSlots && seen[m] > 0) return ewma[m];
        // Scale from the closest observed slot count (preferring 1-slot anchor when available), else unit prior.
        int anchor = 0;
        if (seen[1] > 0) {
            anchor = 1;
        } else {
            for (int i = 2; i <= kMaxSlots; ++i) {
                if (seen[i] > 0 && (anchor == 0 || std::abs(i - m) < std::abs(anchor - m))) anchor = i;
            }
        }
        const double base = anchor > 0 ? (ewma[anchor] / prior_scale(anchor)) : 1.0;
        return base * prior_scale(m);
    }

    double rt_estimate(int slots, int n_stages) const {
        const int m = std::max(1, slots);
        const double st = estimate(m);
        if (m <= kMaxSlots && rt_seen[m] > 0) return std::max(rt_ewma[m], st);
        int anchor = 0;
        if (rt_seen[1] > 0) {
            anchor = 1;
        } else {
            for (int i = 2; i <= kMaxSlots; ++i) {
                if (rt_seen[i] > 0 && (anchor == 0 || std::abs(i - m) < std::abs(anchor - m))) anchor = i;
            }
        }
        if (anchor > 0) {
            const double scaled = (rt_ewma[anchor] / prior_scale(anchor)) * prior_scale(m);
            return std::max(scaled, st);
        }
        return (double) std::max(1, n_stages) * st;
    }
};

/// Closed-ring cycle time for partitioning `total_slots` slots into `k_groups` balanced microbatches circulating
/// asynchronously across `n_stages` pipeline stages: max(sum of bottleneck stage times, round-trip latency of largest group).
inline double split_pipe_ring_cycle_cost(int total_slots, int n_stages, int k_groups, const SplitPipeStageCost& cost) {
    if (total_slots <= 0 || n_stages <= 0 || k_groups <= 0) return 0.0;
    const int k = std::clamp(k_groups, 1, total_slots);
    const int lo = total_slots / k;
    const int rem = total_slots % k;
    const int hi = rem > 0 ? lo + 1 : lo;
    const double t_lo = cost.estimate(lo);
    const double t_hi = cost.estimate(hi);
    const double sum_t = (double) rem * t_hi + (double) (k - rem) * t_lo;
    const double rt_t = cost.rt_estimate(hi, n_stages);
    return std::max(sum_t, rt_t);
}

/// Optimal number of microbatches `K` in `[n_stages, total_slots]` for an N-stage (`N >= 3`) async ring-queue
/// SplitPipe. For `N == 2` returns `min(total_slots, 2)` to preserve 2-stage alternation. For `N >= 3` and
/// `total_slots > N`, minimizes the exact closed-ring cycle time, preferring smaller `max_group_size` on
/// near-ties (within 2%) for better graph-bucket reuse and lower per-stage latency. When `allow_probe` is true
/// and the prior/estimate picks all 1-slot groups before `m = 2` has been measured, probes `total_slots - 1`
/// (one 2-slot group alongside 1-slot groups) up to `kProbeM2TargetObs` warm observations.
inline int split_pipeline_ring_groups_count(int total_slots, int n_stages, const SplitPipeStageCost& cost = {},
                                            int max_slots_per_group = 0, bool allow_probe = false) {
    if (total_slots < 2 || n_stages < 2) return 1;
    if (n_stages == 2) return 2;
    if (total_slots <= n_stages) return total_slots;
    int k_min = n_stages;
    if (max_slots_per_group > 0) {
        const int cap_k = (total_slots + max_slots_per_group - 1) / max_slots_per_group;
        k_min = std::max(k_min, cap_k);
    }
    k_min = std::min(k_min, total_slots);
    int best_k = k_min;
    double best_cycle = split_pipe_ring_cycle_cost(total_slots, n_stages, best_k, cost);
    int best_max_sz = (total_slots + best_k - 1) / best_k;
    constexpr double kTieRel = 0.02;
    for (int k = k_min + 1; k <= total_slots; ++k) {
        const double cyc = split_pipe_ring_cycle_cost(total_slots, n_stages, k, cost);
        const int max_sz = (total_slots + k - 1) / k;
        if (cyc < best_cycle * (1.0 - kTieRel)) {
            best_k = k;
            best_cycle = cyc;
            best_max_sz = max_sz;
        } else if (cyc <= best_cycle * (1.0 + kTieRel) && max_sz < best_max_sz) {
            best_k = k;
            best_cycle = std::min(best_cycle, cyc);
            best_max_sz = max_sz;
        }
    }
    if (allow_probe && best_k == total_slots && cost.want_m2_probe(total_slots, n_stages, max_slots_per_group)) {
        return std::max(k_min, total_slots - 1);
    }
    return best_k;
}

/// Build per-slot cumulative survival vectors `joint[i][k]` for `DraftCost::shares` and `batch_confident_shares`
/// from a global policy and per-slot calibration states `slot_cal[i]` (entries may be null for global prior).
template <class Policy, class ReqCal>
inline std::vector<std::vector<double>> calibrated_batch_joint(
    const Policy& policy, const std::vector<const float*>& chances, const std::vector<int>& n_drafts,
    int max_drafts, const std::vector<const ReqCal*>& slot_cal) {
    const size_t n = std::min(chances.size(), n_drafts.size());
    std::vector<std::vector<double>> joint(n);
    if (max_drafts <= 0) return joint;
    for (size_t i = 0; i < n; ++i) {
        if (!chances[i] || n_drafts[i] <= 0) continue;
        const ReqCal* cal = i < slot_cal.size() ? slot_cal[i] : nullptr;
        const int lim = std::min(n_drafts[i], max_drafts);
        joint[i].reserve((size_t) lim);
        double all = 1.0;
        for (int k = 0; k < lim; ++k) joint[i].push_back(all *= policy.chance_rate(k, chances[i][k], cal));
    }
    return joint;
}

}  // namespace basalt::program::serve
