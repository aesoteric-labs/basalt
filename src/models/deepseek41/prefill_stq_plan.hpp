// src/models/deepseek41/prefill_stq_plan.hpp - 3-way dual-peer STQ/EXL3 prefill eligibility and load balancing
// (main stage GPU + external peer GPU + borrowed idle split partner GPU). Free of CUDA so host unit tests drive it.
#pragma once

#include "models/deepseek41/prefill_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

/// Whether split-mode STQ/EXL3 prefill may borrow an idle partner compute card via `StqPeerPrefill`, including when an
/// external peer card is also attached for 3-way dual-peer FFN execution.
inline bool split_stq_peer_eligible(bool split, int n_cards, bool has_stq, bool has_distinct_devices = true) {
    return split && n_cards >= 2 && has_stq && has_distinct_devices;
}

/// Target GPU bucket for each RAM-only expert in 3-way dual-peer STQ prefill.
enum class StqDualPeerDst : uint8_t { Main = 0, ExtPeer = 1, SplitPeer = 2 };

/// Measured link and compute rates for main stage GPU, external peer GPU, and borrowed split partner GPU.
struct DualPeerStqRates {
    double main_link = 0.0;
    double main_rows = 0.0;
    double ext_link = 0.0;
    double ext_rows = 0.0;
    double split_link = 0.0;
    double split_rows = 0.0;
};

/// Result of 3-way dual-peer STQ expert partitioning:
/// - `ext_items[0 .. pull_from_ext)` move from external peer to main; `[pull_from_ext ..)` stay on external peer.
/// - `ram_dst[i]` assigns `ram_items[i]` to Main, ExtPeer, or SplitPeer.
/// - `overflow_items[0 .. overflow_to_split)` offload from main VRAM to split partner; the rest stay on main.
struct DualPeerStqSplit {
    size_t pull_from_ext = 0;
    std::vector<StqDualPeerDst> ram_dst;
    size_t overflow_to_split = 0;
};

/// Prices the 3-way split of one STQ/EXL3 prefill layer across main, external peer (`ext_items` resident in peer VRAM,
/// sorted descending by `rows`, excluding `rows <= fused_rows` when `ext_f16_ok`), and borrowed split partner
/// (`ram_items` in pinned RAM + `overflow_items` in main VRAM, sorted descending by `rows` when `split_reduce` else
/// ascending). Minimizes the 3-way makespan `max(t_main, t_ext, t_split)` while keeping `ext_items` on external peer
/// unless it becomes the straggler, routing RAM and overflow experts to split partner, and respecting per-peer
/// FP16-activation eligibility (`ext_f16_ok`, `split_f16_ok`) so fused small experts (`rows <= fused_rows`) are never
/// handed to an FP16-only peer.
inline DualPeerStqSplit plan_dual_peer_stq_split(const DualPeerStqRates& r, int n_tokens, int n_embd, int fused_rows,
                                                 bool ext_f16_ok, bool split_f16_ok, bool ext_reduce, bool split_reduce,
                                                 double main_work, double main_bytes,
                                                 const std::vector<StqPeerItem>& ext_items,
                                                 const std::vector<StqPeerItem>& ram_items,
                                                 const std::vector<StqPeerItem>& overflow_items) {
    DualPeerStqSplit best;
    best.ram_dst.assign(ram_items.size(), StqDualPeerDst::Main);
    auto valid_pos = [](double v) { return std::isfinite(v) && v > 0.0; };
    if (!valid_pos(r.main_link) || !valid_pos(r.main_rows) || n_tokens <= 0 || n_embd <= 0 ||
        !std::isfinite(main_work) || main_work < 0.0 || !std::isfinite(main_bytes) || main_bytes < 0.0)
        return best;

    const bool ext_valid = valid_pos(r.ext_link) && valid_pos(r.ext_rows);
    const bool split_valid = valid_pos(r.split_link) && valid_pos(r.split_rows);
    if (!ext_valid && !split_valid) return best;

    auto exp_work = [&](int64_t ne) -> double {
        return ne > fused_rows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    const double out_row = 4.0 * (double) n_embd;
    const double inv_rm = 1.0 / r.main_rows;
    const double inv_re = ext_valid ? 1.0 / r.ext_rows : 0.0;
    const double inv_rs = split_valid ? 1.0 / r.split_rows : 0.0;
    const double p2p_e = ext_valid ? std::min(r.main_link, r.ext_link) : 1.0;
    const double p2p_s = split_valid ? std::min(r.main_link, r.split_link) : 1.0;

    const double inv_lm_unred = 1.0 / (0.70 * r.main_link);
    const double inv_lm_red = 1.0 / (0.80 * r.main_link);
    const double inv_le_rx = ext_valid ? 1.0 / (0.55 * r.ext_link) : 0.0;
    const double inv_le_red = ext_valid ? 1.0 / (0.80 * r.ext_link) : 0.0;
    const double inv_p2p_e_out = 1.0 / (0.35 * p2p_e);
    const double inv_p2p_e_red = 1.0 / (0.80 * p2p_e);
    const double inv_ls_rx = split_valid ? 1.0 / (0.55 * r.split_link) : 0.0;
    const double inv_ls_red = split_valid ? 1.0 / (0.80 * r.split_link) : 0.0;
    const double inv_p2p_s_out = 1.0 / (0.35 * p2p_s);
    const double inv_p2p_s_red = 1.0 / (0.80 * p2p_s);

    const double x_bytes_e = (double) n_tokens * (double) n_embd * (ext_f16_ok ? 2.0 : 4.0);
    const double x_bytes_s = (double) n_tokens * (double) n_embd * (split_f16_ok ? 2.0 : 4.0);
    const double tx_e_base = x_bytes_e / (0.70 * p2p_e);
    const double tx_e_red = x_bytes_e * inv_p2p_e_red;
    const double tout_e_red = (double) n_tokens * out_row * inv_p2p_e_red;
    const double tx_s_base = x_bytes_s / (0.70 * p2p_s);
    const double tx_s_red = x_bytes_s * inv_p2p_s_red;
    const double tout_s_red = (double) n_tokens * out_row * inv_p2p_s_red;

    auto eval_3way = [&](double mw, double mb, double ew, double eb, int64_t er, size_t ec,
                         double sw, double sb, int64_t sr, size_t sc, double& tm, double& te, double& ts) {
        const bool e_active = ext_valid && ec > 0;
        const bool s_active = split_valid && sc > 0;
        const bool e_red = e_active && ext_reduce && er > n_tokens;
        const bool s_red = s_active && split_reduce && sr > n_tokens;
        if (!e_active) {
            te = 0.0;
        } else if (e_red) {
            te = tx_e_red + std::max(ew * inv_re, eb * inv_le_red) + tout_e_red;
        } else {
            const double e_out = (double) er * out_row;
            te = std::max({tx_e_base + ew * inv_re, tx_e_base + e_out * inv_p2p_e_out, (x_bytes_e + eb) * inv_le_rx});
        }
        if (!s_active) {
            ts = 0.0;
        } else if (s_red) {
            ts = tx_s_red + std::max(sw * inv_rs, sb * inv_ls_red) + tout_s_red;
        } else {
            const double s_out = (double) sr * out_row;
            ts = std::max({tx_s_base + sw * inv_rs, tx_s_base + s_out * inv_p2p_s_out, (x_bytes_s + sb) * inv_ls_rx});
        }
        const double m_out_rx = (e_active && !e_red ? (double) er * out_row : 0.0) +
                                (s_active && !s_red ? (double) sr * out_row : 0.0);
        const double inv_lm = m_out_rx > 0.0 ? inv_lm_unred : inv_lm_red;
        tm = std::max(mw * inv_rm, (mb + m_out_rx) * inv_lm);
    };

    // Build per-peer preference orders over RAM-only experts, filtering out fused small experts for FP16-x peers.
    std::vector<size_t> split_ram_order, ext_ram_order;
    split_ram_order.reserve(ram_items.size());
    ext_ram_order.reserve(ram_items.size());
    for (size_t i = 0; i < ram_items.size(); ++i) {
        if (!split_f16_ok || ram_items[i].rows > fused_rows) split_ram_order.push_back(i);
        if (!ext_f16_ok || ram_items[i].rows > fused_rows) ext_ram_order.push_back(i);
    }
    auto sort_ram = [&](std::vector<size_t>& ord, bool desc) {
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            if (ram_items[a].rows != ram_items[b].rows)
                return desc ? (ram_items[a].rows > ram_items[b].rows) : (ram_items[a].rows < ram_items[b].rows);
            return a < b;
        });
    };
    sort_ram(split_ram_order, split_reduce);
    sort_ram(ext_ram_order, ext_reduce);

    // Baseline totals: all ext_items on ExtPeer; all ram_items and overflow_items on Main; SplitPeer empty.
    double mw_base = main_work, mb_base = main_bytes;
    for (const StqPeerItem& it : ram_items) {
        mw_base += exp_work(it.rows);
        mb_base += (double) it.bytes;
    }
    for (const StqPeerItem& it : overflow_items) mw_base += exp_work(it.rows);

    double ew_base = 0.0;
    int64_t er_base = 0;
    for (const StqPeerItem& it : ext_items) {
        ew_base += exp_work(it.rows);
        er_base += it.rows;
    }

    struct SplitPick {
        double ms = 0.0;
        double m2 = 0.0;
        double tm = 0.0, te = 0.0, ts = 0.0;
        size_t ram_taken = 0;
        size_t ov_taken = 0;
    };

    std::vector<size_t> avail_ram;
    avail_ram.reserve(split_ram_order.size());

    auto optimize_split = [&](double mw0, double mb0, double ew, double eb, int64_t er, size_t ec,
                              const std::vector<uint8_t>& ext_ram_mask) -> SplitPick {
        SplitPick sp;
        eval_3way(mw0, mb0, ew, eb, er, ec, 0.0, 0.0, 0, 0, sp.tm, sp.te, sp.ts);
        sp.m2 = std::max(sp.tm, sp.ts);
        sp.ms = std::max(sp.m2, sp.te);
        if (!split_valid) return sp;

        avail_ram.clear();
        for (size_t idx : split_ram_order)
            if (!ext_ram_mask[idx]) avail_ram.push_back(idx);

        const size_t n_ram = avail_ram.size();
        size_t n_ov = overflow_items.size();
        if (split_f16_ok) {
            n_ov = 0;
            while (n_ov < overflow_items.size() && overflow_items[n_ov].rows > fused_rows) ++n_ov;
        }
        double mw = mw0, mb = mb0, sw = 0.0, sb = 0.0;
        int64_t sr = 0;
        for (size_t k = 1; k <= n_ram + n_ov; ++k) {
            if (k <= n_ram) {
                const StqPeerItem& it = ram_items[avail_ram[k - 1]];
                const double w = exp_work(it.rows);
                mw -= w;
                mb -= (double) it.bytes;
                sw += w;
                sb += (double) it.bytes;
                sr += it.rows;
            } else {
                const StqPeerItem& it = overflow_items[k - 1 - n_ram];
                const double w = exp_work(it.rows);
                mw -= w;
                sw += w;
                sb += (double) it.bytes;
                sr += it.rows;
            }
            double tm = 0.0, te = 0.0, ts = 0.0;
            eval_3way(mw, mb, ew, eb, er, ec, sw, sb, sr, k, tm, te, ts);
            const double m2 = std::max(tm, ts);
            const double ms = std::max(m2, te);
            if (ms < sp.ms - 1e-12 || (std::abs(ms - sp.ms) <= 1e-12 && m2 < sp.m2 - 1e-12)) {
                sp.ms = ms;
                sp.m2 = m2;
                sp.tm = tm;
                sp.te = te;
                sp.ts = ts;
                sp.ram_taken = std::min(k, n_ram);
                sp.ov_taken = k > n_ram ? k - n_ram : 0;
            }
            if (ts >= tm && (!split_reduce || sr > n_tokens)) break;
        }
        return sp;
    };

    auto commit_pick = [&](size_t pull_ext, const std::vector<uint8_t>& ext_ram_mask, const SplitPick& pick) {
        best.pull_from_ext = pull_ext;
        best.overflow_to_split = pick.ov_taken;
        best.ram_dst.assign(ram_items.size(), StqDualPeerDst::Main);
        for (size_t i = 0; i < ram_items.size(); ++i)
            if (ext_ram_mask[i]) best.ram_dst[i] = StqDualPeerDst::ExtPeer;
        size_t taken = 0;
        for (size_t idx : split_ram_order) {
            if (taken >= pick.ram_taken) break;
            if (!ext_ram_mask[idx]) {
                best.ram_dst[idx] = StqDualPeerDst::SplitPeer;
                ++taken;
            }
        }
    };

    std::vector<uint8_t> ext_ram_mask(ram_items.size(), 0);
    const SplitPick p0 = optimize_split(mw_base, mb_base, ew_base, 0.0, er_base, ext_items.size(), ext_ram_mask);
    double best_ms = p0.ms;
    double best_m2 = p0.m2;
    commit_pick(0, ext_ram_mask, p0);

    if (ext_valid && p0.te > p0.m2 && !ext_items.empty()) {
        // Phase A: external peer is the straggler; pull its largest-row experts to main while rebalancing split.
        double mw = mw_base, mb = mb_base, ew = ew_base;
        int64_t er = er_base;
        double prev_m2 = p0.m2;
        for (size_t s = 1; s <= ext_items.size(); ++s) {
            const StqPeerItem& it = ext_items[s - 1];
            const double w = exp_work(it.rows);
            mw += w;
            mb += (double) it.bytes;
            ew -= w;
            er -= it.rows;
            const SplitPick sp = optimize_split(mw, mb, ew, 0.0, er, ext_items.size() - s, ext_ram_mask);
            if (sp.ms < best_ms - 1e-12 || (std::abs(sp.ms - best_ms) <= 1e-12 && sp.m2 < best_m2 - 1e-12)) {
                best_ms = sp.ms;
                best_m2 = sp.m2;
                commit_pick(s, ext_ram_mask, sp);
            }
            const bool m2_non_decreasing = (sp.m2 >= prev_m2 - 1e-12);
            prev_m2 = sp.m2;
            if (sp.te <= sp.m2 &&
                (ext_reduce || (m2_non_decreasing && (double) it.rows * out_row <= (double) it.bytes &&
                                s < ext_items.size())))
                break;
        }
    } else if (ext_valid && p0.te < p0.m2 && !ext_ram_order.empty()) {
        // Phase B: external peer finishes ahead of main/split; hand eligible RAM experts to it if that lowers makespan.
        double mw = mw_base, mb = mb_base, ew = ew_base, eb = 0.0;
        int64_t er = er_base;
        for (size_t e_take = 1; e_take <= ext_ram_order.size(); ++e_take) {
            const size_t idx = ext_ram_order[e_take - 1];
            const StqPeerItem& it = ram_items[idx];
            const double w = exp_work(it.rows);
            ext_ram_mask[idx] = 1;
            mw -= w;
            mb -= (double) it.bytes;
            ew += w;
            eb += (double) it.bytes;
            er += it.rows;
            const SplitPick sp = optimize_split(mw, mb, ew, eb, er, ext_items.size() + e_take, ext_ram_mask);
            if (sp.ms < best_ms - 1e-12) {
                best_ms = sp.ms;
                best_m2 = sp.m2;
                commit_pick(0, ext_ram_mask, sp);
            }
            if (sp.te >= sp.m2 && (!ext_reduce || er > n_tokens)) break;
        }
    }

    return best;
}

}  // namespace basalt::models::deepseek41::prefillp
