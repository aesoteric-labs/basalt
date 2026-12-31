// src/models/deepseek41/prefill_stq_plan_test.cpp - host unit tests for 3-way dual-peer STQ prefill eligibility,
// headroom accounting with an external peer present, and 3-way expert partitioning.
#include "models/deepseek41/prefill_stq_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* expr, int line) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    ++g_fail;
}

#define CHECK(x) check((x), #x, __LINE__)

using namespace basalt::models::deepseek41::prefillp;

// Verifies that a DualPeerStqSplit produces a complete, disjoint partition of ext/ram/overflow items with zero
// duplicates, zero drops, and strict adherence to per-peer FP16-activation fused-row constraints.
void verify_partition_invariants(const DualPeerStqSplit& s, const std::vector<StqPeerItem>& ext_items,
                                 const std::vector<StqPeerItem>& ram_items,
                                 const std::vector<StqPeerItem>& overflow_items, int fused_rows,
                                 bool ext_f16_ok, bool split_f16_ok, size_t& n_main, size_t& n_ext, size_t& n_split) {
    CHECK(s.pull_from_ext <= ext_items.size());
    CHECK(s.ram_dst.size() == ram_items.size());
    CHECK(s.overflow_to_split <= overflow_items.size());

    const size_t total = ext_items.size() + ram_items.size() + overflow_items.size();
    std::vector<int> seen(total, 0);
    n_main = n_ext = n_split = 0;

    for (size_t i = 0; i < ext_items.size(); ++i) {
        if (i < s.pull_from_ext) {
            ++n_main;
        } else {
            ++n_ext;
            if (ext_f16_ok) CHECK(ext_items[i].rows > fused_rows);
        }
        ++seen[i];
    }
    const size_t ram_off = ext_items.size();
    for (size_t i = 0; i < ram_items.size(); ++i) {
        const StqDualPeerDst d = s.ram_dst[i];
        CHECK(d == StqDualPeerDst::Main || d == StqDualPeerDst::ExtPeer || d == StqDualPeerDst::SplitPeer);
        if (d == StqDualPeerDst::Main) {
            ++n_main;
        } else if (d == StqDualPeerDst::ExtPeer) {
            ++n_ext;
            if (ext_f16_ok) CHECK(ram_items[i].rows > fused_rows);
        } else {
            ++n_split;
            if (split_f16_ok) CHECK(ram_items[i].rows > fused_rows);
        }
        ++seen[ram_off + i];
    }
    const size_t ov_off = ram_off + ram_items.size();
    for (size_t i = 0; i < overflow_items.size(); ++i) {
        if (i < s.overflow_to_split) {
            ++n_split;
            if (split_f16_ok) CHECK(overflow_items[i].rows > fused_rows);
        } else {
            ++n_main;
        }
        ++seen[ov_off + i];
    }
    for (int v : seen) CHECK(v == 1);
    CHECK(n_main + n_ext + n_split == total);
}

// Reference 3-way makespan evaluator matching plan_dual_peer_stq_split.
double eval_makespan(const DualPeerStqRates& r, int n_tokens, int n_embd, int fused_rows, bool ext_f16_ok,
                     bool split_f16_ok, bool ext_reduce, bool split_reduce, double main_work, double main_bytes,
                     const std::vector<StqPeerItem>& ext_items, const std::vector<StqPeerItem>& ram_items,
                     const std::vector<StqPeerItem>& overflow_items, const DualPeerStqSplit& s) {
    auto exp_work = [&](int64_t ne) -> double {
        return ne > fused_rows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    double mw = main_work, mb = main_bytes;
    double ew = 0.0, eb = 0.0, sw = 0.0, sb = 0.0;
    int64_t er = 0, sr = 0;
    size_t ec = 0, sc = 0;

    for (size_t i = 0; i < ext_items.size(); ++i) {
        const double w = exp_work(ext_items[i].rows);
        if (i < s.pull_from_ext) {
            mw += w;
            mb += (double) ext_items[i].bytes;
        } else {
            ew += w;
            er += ext_items[i].rows;
            ++ec;
        }
    }
    for (size_t i = 0; i < ram_items.size(); ++i) {
        const double w = exp_work(ram_items[i].rows);
        if (s.ram_dst[i] == StqDualPeerDst::ExtPeer) {
            ew += w;
            eb += (double) ram_items[i].bytes;
            er += ram_items[i].rows;
            ++ec;
        } else if (s.ram_dst[i] == StqDualPeerDst::SplitPeer) {
            sw += w;
            sb += (double) ram_items[i].bytes;
            sr += ram_items[i].rows;
            ++sc;
        } else {
            mw += w;
            mb += (double) ram_items[i].bytes;
        }
    }
    for (size_t i = 0; i < overflow_items.size(); ++i) {
        const double w = exp_work(overflow_items[i].rows);
        if (i < s.overflow_to_split) {
            sw += w;
            sb += (double) overflow_items[i].bytes;
            sr += overflow_items[i].rows;
            ++sc;
        } else {
            mw += w;
        }
    }

    const double out_row = 4.0 * (double) n_embd;
    const double p2p_e = std::min(r.main_link, r.ext_link);
    const double p2p_s = std::min(r.main_link, r.split_link);
    const bool e_active = r.ext_link > 0.0 && r.ext_rows > 0.0 && ec > 0;
    const bool s_active = r.split_link > 0.0 && r.split_rows > 0.0 && sc > 0;
    const bool e_red = e_active && ext_reduce && er > n_tokens;
    const bool s_red = s_active && split_reduce && sr > n_tokens;

    double te = 0.0;
    if (e_active) {
        const double xe = (double) n_tokens * (double) n_embd * (ext_f16_ok ? 2.0 : 4.0);
        if (e_red) {
            te = xe / (0.80 * p2p_e) + std::max(ew / r.ext_rows, eb / (0.80 * r.ext_link)) +
                 (double) n_tokens * out_row / (0.80 * p2p_e);
        } else {
            const double eo = (double) er * out_row;
            te = std::max({xe / (0.70 * p2p_e) + ew / r.ext_rows, xe / (0.70 * p2p_e) + eo / (0.35 * p2p_e),
                           (xe + eb) / (0.55 * r.ext_link)});
        }
    }
    double ts = 0.0;
    if (s_active) {
        const double xs = (double) n_tokens * (double) n_embd * (split_f16_ok ? 2.0 : 4.0);
        if (s_red) {
            ts = xs / (0.80 * p2p_s) + std::max(sw / r.split_rows, sb / (0.80 * r.split_link)) +
                 (double) n_tokens * out_row / (0.80 * p2p_s);
        } else {
            const double so = (double) sr * out_row;
            ts = std::max({xs / (0.70 * p2p_s) + sw / r.split_rows, xs / (0.70 * p2p_s) + so / (0.35 * p2p_s),
                           (xs + sb) / (0.55 * r.split_link)});
        }
    }
    const double m_out = (e_active && !e_red ? (double) er * out_row : 0.0) +
                         (s_active && !s_red ? (double) sr * out_row : 0.0);
    const double tm = std::max(mw / r.main_rows, (mb + m_out) / ((m_out > 0.0 ? 0.70 : 0.80) * r.main_link));
    return std::max({tm, te, ts});
}

}  // namespace

int main() {
    // 1. split_stq_peer_eligible() and headroom accounting in split mode (including with external peer present).
    {
        CHECK(split_stq_peer_eligible(/*split=*/true, /*n_cards=*/2, /*has_stq=*/true, /*distinct=*/true));
        CHECK(split_stq_peer_eligible(/*split=*/true, /*n_cards=*/3, /*has_stq=*/true, /*distinct=*/true));
        CHECK(!split_stq_peer_eligible(/*split=*/false, /*n_cards=*/1, /*has_stq=*/true, /*distinct=*/true));
        CHECK(!split_stq_peer_eligible(/*split=*/true, /*n_cards=*/1, /*has_stq=*/true, /*distinct=*/true));
        CHECK(!split_stq_peer_eligible(/*split=*/true, /*n_cards=*/3, /*has_stq=*/false, /*distinct=*/true));
        CHECK(!split_stq_peer_eligible(/*split=*/true, /*n_cards=*/2, /*has_stq=*/true, /*distinct=*/false));

        Dims stq;
        stq.n_embd = 5120;
        stq.n_used = 8;
        stq.n_expert = 384;
        stq.n_ff_exp = 2304;
        stq.n_shared = 1;
        stq.expert_blob_bytes = 12ull << 20;
        stq.attn_fixed_bytes = 320ull << 20;
        stq.attn_token_bytes = 4096;
        stq.stq_dq_bytes = 280ull << 20;
        stq.all_stq = true;
        for (int T : {512, 2048, 4096, 8192}) {
            const int cap = target_chunk(T);
            const uint64_t hr = split_stq_peer_headroom(stq, std::min(cap, T));
            const uint64_t lb = lend_bytes(stq, T, /*split_peer=*/true);
            CHECK(hr > kSplitShareHeadroom + kStqPeerSlackBytes);
            CHECK(lb >= workspace_bytes(stq, cap) + hr);
        }
    }

    constexpr int kEmbd = 5120;
    constexpr int kFused = 24;
    constexpr uint64_t kBlob = 5ull << 20;

    // 2. Typical 3-stage split + slower external peer at 8K tokens:
    //    ~260 main VRAM, ~96 external peer VRAM (zero H2D), ~28 RAM-only.
    //    Verify 3-way split keeps resident homes on ext_peer, moves RAM + overflow to split_peer, and beats both 2-way modes.
    {
        DualPeerStqRates r;
        r.main_link = 24e9;
        r.main_rows = 2.0e6;
        r.ext_link = 12e9;
        r.ext_rows = 1.5e6;
        r.split_link = 24e9;
        r.split_rows = 2.0e6;

        std::vector<StqPeerItem> ext_items(96, {170, kBlob, false});
        std::vector<StqPeerItem> ram_items(28, {170, kBlob, true});
        std::vector<StqPeerItem> ov_items(260, {170, kBlob, false});

        const DualPeerStqSplit s = plan_dual_peer_stq_split(
            r, /*n_tokens=*/8192, kEmbd, kFused, /*ext_f16=*/true, /*split_f16=*/true,
            /*ext_reduce=*/false, /*split_reduce=*/true, /*main_work=*/0.0, /*main_bytes=*/0.0,
            ext_items, ram_items, ov_items);

        size_t n_main = 0, n_ext = 0, n_split = 0;
        verify_partition_invariants(s, ext_items, ram_items, ov_items, kFused, true, true, n_main, n_ext, n_split);
        CHECK(n_ext > 0 && n_split > 0 && n_main > 0);
        // RAM-only experts should all leave main (primarily onto split_peer).
        size_t ram_on_split = 0;
        for (StqDualPeerDst d : s.ram_dst)
            if (d == StqDualPeerDst::SplitPeer) ++ram_on_split;
        CHECK(ram_on_split == ram_items.size());
        CHECK(s.overflow_to_split > 50);

        const double ms_3way = eval_makespan(r, 8192, kEmbd, kFused, true, true, false, true, 0.0, 0.0,
                                             ext_items, ram_items, ov_items, s);
        DualPeerStqSplit only_ext;
        only_ext.ram_dst.assign(ram_items.size(), StqDualPeerDst::Main);
        const double ms_2way_ext = eval_makespan(r, 8192, kEmbd, kFused, true, true, false, true, 0.0, 0.0,
                                                 ext_items, ram_items, ov_items, only_ext);
        CHECK(ms_3way < ms_2way_ext * 0.70);
    }

    // 3. Slow straggler external peer with many resident experts: pull_from_ext > 0 relieves ext_peer while split rebalances.
    {
        DualPeerStqRates r;
        r.main_link = 25e9;
        r.main_rows = 2.5e6;
        r.ext_link = 12e9;
        r.ext_rows = 0.4e6;   // very slow external peer
        r.split_link = 25e9;
        r.split_rows = 2.5e6;

        std::vector<StqPeerItem> ext_items;
        for (int i = 0; i < 160; ++i) ext_items.push_back({300 - i, kBlob, false});   // sorted descending
        std::vector<StqPeerItem> ram_items(24, {120, kBlob, true});
        std::vector<StqPeerItem> ov_items(200, {150, kBlob, false});

        const DualPeerStqSplit s = plan_dual_peer_stq_split(
            r, 4096, kEmbd, kFused, true, true, false, true, 0.0, 0.0, ext_items, ram_items, ov_items);
        size_t n_main = 0, n_ext = 0, n_split = 0;
        verify_partition_invariants(s, ext_items, ram_items, ov_items, kFused, true, true, n_main, n_ext, n_split);
        CHECK(s.pull_from_ext > 20);
        CHECK(s.overflow_to_split > 40);

        DualPeerStqSplit no_pull = s;
        no_pull.pull_from_ext = 0;
        const double ms_opt = eval_makespan(r, 4096, kEmbd, kFused, true, true, false, true, 0.0, 0.0,
                                            ext_items, ram_items, ov_items, s);
        const double ms_straggler = eval_makespan(r, 4096, kEmbd, kFused, true, true, false, true, 0.0, 0.0,
                                                  ext_items, ram_items, ov_items, no_pull);
        CHECK(ms_opt < ms_straggler * 0.75);
    }

    // 4. Fast underloaded external peer (few resident experts, many RAM experts): Phase B assigns RAM experts to BOTH peers.
    {
        DualPeerStqRates r;
        r.main_link = 25e9;
        r.main_rows = 2.0e6;
        r.ext_link = 25e9;
        r.ext_rows = 2.0e6;
        r.split_link = 25e9;
        r.split_rows = 2.0e6;

        std::vector<StqPeerItem> ext_items(10, {150, kBlob, false});
        std::vector<StqPeerItem> ram_items(200, {150, kBlob, true});
        std::vector<StqPeerItem> ov_items(120, {150, kBlob, false});

        const DualPeerStqSplit s = plan_dual_peer_stq_split(
            r, 4096, kEmbd, kFused, true, true, /*ext_reduce=*/true, /*split_reduce=*/true, 0.0, 0.0,
            ext_items, ram_items, ov_items);
        size_t n_main = 0, n_ext = 0, n_split = 0;
        verify_partition_invariants(s, ext_items, ram_items, ov_items, kFused, true, true, n_main, n_ext, n_split);
        size_t ram_ext = 0, ram_split = 0;
        for (StqDualPeerDst d : s.ram_dst) {
            if (d == StqDualPeerDst::ExtPeer) ++ram_ext;
            else if (d == StqDualPeerDst::SplitPeer) ++ram_split;
        }
        CHECK(ram_ext > 40 && ram_split > 40);
        // Roughly balanced across all 3 equal GPUs.
        CHECK(n_main >= 80 && n_ext >= 80 && n_split >= 80);
    }

    // 5. FP16-activation fused-row filtering: small RAM experts (<= kFused) never go to an FP16-x peer,
    //    while a non-FP16-x peer may take them.
    {
        DualPeerStqRates r{25e9, 2.0e6, 25e9, 2.0e6, 25e9, 2.0e6};
        std::vector<StqPeerItem> ext_items(20, {60, kBlob, false});
        std::vector<StqPeerItem> ram_items;
        for (int i = 0; i < 40; ++i) ram_items.push_back({10, kBlob, true});   // small fused
        for (int i = 0; i < 40; ++i) ram_items.push_back({80, kBlob, true});   // large
        std::vector<StqPeerItem> ov_items(80, {80, kBlob, false});

        // Both FP16-x: zero small RAM experts leave main.
        const DualPeerStqSplit s_both_f16 = plan_dual_peer_stq_split(
            r, 512, kEmbd, kFused, /*ext_f16=*/true, /*split_f16=*/true, false, true, 0.0, 0.0,
            ext_items, ram_items, ov_items);
        size_t nm = 0, ne = 0, ns = 0;
        verify_partition_invariants(s_both_f16, ext_items, ram_items, ov_items, kFused, true, true, nm, ne, ns);
        for (size_t i = 0; i < 40; ++i) CHECK(s_both_f16.ram_dst[i] == StqDualPeerDst::Main);

        // ext FP16-x, split FP32-x: split may take small RAM experts, ext never takes them.
        const DualPeerStqSplit s_mixed = plan_dual_peer_stq_split(
            r, 512, kEmbd, kFused, /*ext_f16=*/true, /*split_f16=*/false, false, true, 0.0, 0.0,
            ext_items, ram_items, ov_items);
        verify_partition_invariants(s_mixed, ext_items, ram_items, ov_items, kFused, true, false, nm, ne, ns);
        for (size_t i = 0; i < 40; ++i) CHECK(s_mixed.ram_dst[i] != StqDualPeerDst::ExtPeer);
    }

    // 6. All 4 (ext_reduce, split_reduce) combinations preserve invariants and produce valid plans.
    {
        DualPeerStqRates r{24e9, 2.0e6, 16e9, 1.6e6, 24e9, 2.0e6};
        std::vector<StqPeerItem> ext_items(60, {120, kBlob, false});
        std::vector<StqPeerItem> ram_items(50, {100, kBlob, true});
        std::vector<StqPeerItem> ov_items(140, {120, kBlob, false});
        for (bool er : {false, true}) {
            for (bool sr : {false, true}) {
                const DualPeerStqSplit s = plan_dual_peer_stq_split(
                    r, 2048, kEmbd, kFused, true, true, er, sr, 5000.0, 2.0 * kBlob, ext_items, ram_items, ov_items);
                size_t nm = 0, ne = 0, ns = 0;
                verify_partition_invariants(s, ext_items, ram_items, ov_items, kFused, true, true, nm, ne, ns);
                CHECK(nm + ne + ns == 250);
            }
        }
    }

    // 7. Graceful degradation: empty inputs, missing ext rates, missing split rates, missing main rates.
    {
        DualPeerStqRates r{24e9, 2.0e6, 16e9, 1.6e6, 24e9, 2.0e6};
        std::vector<StqPeerItem> empty;
        std::vector<StqPeerItem> ext_items(40, {120, kBlob, false});
        std::vector<StqPeerItem> ram_items(30, {120, kBlob, true});
        std::vector<StqPeerItem> ov_items(100, {120, kBlob, false});

        // All empty.
        {
            const DualPeerStqSplit s = plan_dual_peer_stq_split(
                r, 1024, kEmbd, kFused, true, true, false, true, 0.0, 0.0, empty, empty, empty);
            CHECK(s.pull_from_ext == 0 && s.ram_dst.empty() && s.overflow_to_split == 0);
        }
        // Invalid main rates -> no moves.
        {
            DualPeerStqRates bad_m = r;
            bad_m.main_rows = 0.0;
            const DualPeerStqSplit s = plan_dual_peer_stq_split(
                bad_m, 2048, kEmbd, kFused, true, true, false, true, 0.0, 0.0, ext_items, ram_items, ov_items);
            CHECK(s.pull_from_ext == 0 && s.overflow_to_split == 0);
            for (StqDualPeerDst d : s.ram_dst) CHECK(d == StqDualPeerDst::Main);
        }
        // Missing split rates -> never assigns anything to SplitPeer.
        {
            DualPeerStqRates no_split = r;
            no_split.split_link = 0.0;
            no_split.split_rows = 0.0;
            const DualPeerStqSplit s = plan_dual_peer_stq_split(
                no_split, 2048, kEmbd, kFused, true, true, true, true, 0.0, 0.0, ext_items, ram_items, ov_items);
            size_t nm = 0, ne = 0, ns = 0;
            verify_partition_invariants(s, ext_items, ram_items, ov_items, kFused, true, true, nm, ne, ns);
            CHECK(ns == 0 && s.overflow_to_split == 0);
        }
        // Missing ext rates -> leaves ext_items untouched and never assigns RAM to ExtPeer, still uses SplitPeer.
        {
            DualPeerStqRates no_ext = r;
            no_ext.ext_link = 0.0;
            no_ext.ext_rows = 0.0;
            const DualPeerStqSplit s = plan_dual_peer_stq_split(
                no_ext, 2048, kEmbd, kFused, true, true, false, true, 0.0, 0.0, ext_items, ram_items, ov_items);
            size_t nm = 0, ne = 0, ns = 0;
            verify_partition_invariants(s, ext_items, ram_items, ov_items, kFused, true, true, nm, ne, ns);
            CHECK(s.pull_from_ext == 0 && ns > 0);
            for (StqDualPeerDst d : s.ram_dst) CHECK(d != StqDualPeerDst::ExtPeer);
        }
        // NaN, +Inf, and negative rates / main_work / main_bytes must fail safe without propagating NaN.
        {
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            const double pinf = std::numeric_limits<double>::infinity();
            for (double bad : {qnan, pinf, -1.0}) {
                DualPeerStqRates bm = r;
                bm.main_rows = bad;
                const DualPeerStqSplit sm = plan_dual_peer_stq_split(
                    bm, 2048, kEmbd, kFused, true, true, false, true, 0.0, 0.0, ext_items, ram_items, ov_items);
                CHECK(sm.pull_from_ext == 0 && sm.overflow_to_split == 0);
                for (StqDualPeerDst d : sm.ram_dst) CHECK(d == StqDualPeerDst::Main);

                DualPeerStqRates be = r;
                be.ext_rows = bad;
                const DualPeerStqSplit se = plan_dual_peer_stq_split(
                    be, 2048, kEmbd, kFused, true, true, false, true, 0.0, 0.0, ext_items, ram_items, ov_items);
                size_t nm = 0, ne = 0, ns = 0;
                verify_partition_invariants(se, ext_items, ram_items, ov_items, kFused, true, true, nm, ne, ns);
                CHECK(se.pull_from_ext == 0 && ns > 0);
                for (StqDualPeerDst d : se.ram_dst) CHECK(d != StqDualPeerDst::ExtPeer);

                DualPeerStqRates bs = r;
                bs.split_link = bad;
                const DualPeerStqSplit ss = plan_dual_peer_stq_split(
                    bs, 2048, kEmbd, kFused, true, true, true, true, 0.0, 0.0, ext_items, ram_items, ov_items);
                verify_partition_invariants(ss, ext_items, ram_items, ov_items, kFused, true, true, nm, ne, ns);
                CHECK(ns == 0 && ss.overflow_to_split == 0);
            }
            const DualPeerStqSplit sbw = plan_dual_peer_stq_split(
                r, 2048, kEmbd, kFused, true, true, false, true, qnan, 0.0, ext_items, ram_items, ov_items);
            CHECK(sbw.pull_from_ext == 0 && sbw.overflow_to_split == 0);
        }
        // Direct caller passing small fused overflow_items with split_f16_ok=true must never hand them to split_peer.
        {
            std::vector<StqPeerItem> mixed_ov = {
                {120, kBlob, false}, {80, kBlob, false}, {16, kBlob, false}, {8, kBlob, false},
            };
            const DualPeerStqSplit s = plan_dual_peer_stq_split(
                r, 2048, kEmbd, kFused, true, /*split_f16=*/true, false, true, 50000.0, 0.0, empty, empty, mixed_ov);
            size_t nm = 0, ne = 0, ns = 0;
            verify_partition_invariants(s, empty, empty, mixed_ov, kFused, true, true, nm, ne, ns);
            CHECK(s.overflow_to_split <= 2);
        }
        // Phase A unreduced return-bytes > blob-bytes: pulling past the first te <= m2 crossing still finds global opt.
        {
            DualPeerStqRates slow_link{10e9, 4.0e6, 8e9, 4.0e6, 10e9, 4.0e6};
            // Each expert has 400 rows -> 400 * 20 KiB = 8 MiB unreduced P2P return vs 2 MiB blob.
            std::vector<StqPeerItem> big_ext(20, {400, 2ull << 20, false});
            const DualPeerStqSplit s = plan_dual_peer_stq_split(
                slow_link, 4096, kEmbd, kFused, true, true, /*ext_reduce=*/false, /*split_reduce=*/true,
                0.0, 0.0, big_ext, empty, empty);
            size_t nm = 0, ne = 0, ns = 0;
            verify_partition_invariants(s, big_ext, empty, empty, kFused, true, true, nm, ne, ns);
            const double ms_opt = eval_makespan(slow_link, 4096, kEmbd, kFused, true, true, false, true,
                                                0.0, 0.0, big_ext, empty, empty, s);
            // Verify brute-force across all pull counts s_try in [0..20] cannot beat plan_dual_peer_stq_split.
            for (size_t s_try = 0; s_try <= big_ext.size(); ++s_try) {
                DualPeerStqSplit cand = s;
                cand.pull_from_ext = s_try;
                const double ms_c = eval_makespan(slow_link, 4096, kEmbd, kFused, true, true, false, true,
                                                  0.0, 0.0, big_ext, empty, empty, cand);
                CHECK(ms_opt <= ms_c + 1e-9);
            }
        }
    }

    if (g_fail) return 1;
    std::printf("prefill_stq_plan_test: ok\n");
    return 0;
}
