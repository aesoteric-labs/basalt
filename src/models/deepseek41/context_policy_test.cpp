// src/models/deepseek41/context_policy_test.cpp - the context a DeepSeek run gets from --max-context, the model's
// maximum and the free memory (host only).
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark_policy.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::ctxp;
using basalt::models::deepseek41::CacheFormat;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

namespace {
Plan plan_context_f(int64_t requested, int64_t native, uint64_t free_bytes, const std::vector<int>& ratios) {
    return plan_context(requested, native, free_bytes, ratios, basalt::models::deepseek41::CacheFormat::Fp8);
}

// ops_kernels_internal.hpp's layer role: the kv source whose compressed rows a layer reads.
int kv_source_ref(int il) {
    if (il < 2) return -1;
    if (il < 8) return 2;
    if (il < 14) return 8;
    if (il < 20) return 14;
    return 20;
}

/// True when a cut at `cut` leaves every card only the caches its own layers read.
bool cut_reads_own_caches(int cut, int n_layers) {
    for (int l = cut; l < n_layers; ++l)
        if (const int src = kv_source_ref(l); src >= 0 && src < cut) return false;   // the upper card reads a lower cache
    return true;   // a lower layer's kv source is below it, so it never leaves its card
}
}  // namespace

int main() {
    const std::vector<int> ratios = {2, 2, 2, 1};   // the kv-source layers 2, 8, 14 and 20
    constexpr int64_t kNative = 1048576;
    constexpr uint64_t GiB = 1ull << 30;

    // cache sizes: a packed row of 288 + 80 B, 184 B per position at ratio 2, 368 at ratio 1; fp16 rows 1024 + 256 B
    const CacheFormat F8 = CacheFormat::Fp8, F16 = CacheFormat::Fp16;
    CHECK(latent_row_bytes(F8) == 288 && index_row_bytes(F8) == 80 && latent_row_bytes(F16) == 1024 && index_row_bytes(F16) == 256);
    CHECK(cache_bytes(1000000, ratios, F8) > 3ull * 184 * 1000000 + 368ull * 1000000 - 16384);
    CHECK(cache_bytes(1000000, ratios, F8) < 3ull * 184 * 1000000 + 368ull * 1000000 + 16384);
    CHECK(cache_bytes(1000000, ratios, F16) > 3ull * 640 * 1000000 + 1280ull * 1000000 - 16384);
    CHECK(cache_bytes(1000000, ratios, F16) < 3ull * 640 * 1000000 + 1280ull * 1000000 + 16384);
    CHECK(cache_bytes(0, {}, F8) == 0);
    CHECK(cell_format(F8) == 1 && cell_format(F16) == 0);
    CacheFormat f = F16;
    CHECK(cache_format("fp8", f) && f == F8 && cache_format("fp16", f) && f == F16 && !cache_format("int8", f) &&
          !cache_format("", f));
    // fp16 caches of a full context need 3.2 GiB: refused beside 6 GiB free, a warning beside 12 GiB
    CHECK(!plan_context(kNative, kNative, 6 * GiB, ratios, F16).error.empty());
    CHECK(!plan_context(kNative, kNative, 12 * GiB, ratios, F16).note.empty());
    CHECK(owns_cache(2, 2) && owns_cache(20, 1) && !owns_cache(3, 2) && !owns_cache(2, 0));

    // the layer split's cuts: the kv-source layers below the pack's last one; a pack ending at its last cache cannot split
    CHECK(split_cuts(40) == std::vector<int>({2, 8, 14, 20}));
    CHECK(split_cuts(21) == std::vector<int>({2, 8, 14, 20}));   // cut 20: the exact 50/50 split of a 40-layer pack
    CHECK(split_cuts(20) == std::vector<int>({2, 8, 14}));       // 20 would leave the second card no layer
    CHECK(split_cuts(3) == std::vector<int>({2}));
    CHECK(split_cuts(2).empty());
    for (int n : {21, 24, 40})
        for (int cut : split_cuts(n)) CHECK(cut_reads_own_caches(cut, n));
    // a cut between the cache layers is not one: layers 21.. would read layer 20's caches on the other card
    CHECK(!cut_reads_own_caches(21, 40) && !cut_reads_own_caches(7, 40) && !cut_reads_own_caches(15, 40));

    // the drafter's card: prefer card 0 so 2-stage concurrent SplitPipe activates when card 0 fits without starving
    constexpr uint64_t M = 1ull << 20;
    const auto drafter_card = [&](uint64_t r0, uint64_t r1, uint64_t b0, uint64_t b1, uint64_t e0, uint64_t e1,
                                  uint64_t dh, uint64_t d0, bool same) {
        const uint64_t room[2] = {r0 * M, r1 * M}, base[2] = {b0 * M, b1 * M}, experts[2] = {e0 * M, e1 * M};
        return choose_drafter_card(room, base, experts, dh * M, d0 * M, same);
    };
    // symmetric cards, heavier upper layers and the head: card 1's smaller slots make card 0 the better host
    CHECK(drafter_card(16, 16, 3, 4, 2, 4, 2, 3, false) == 0);
    // the smaller card runs the lower layers: moving the drafter there costs it half its slots -> head keeps it
    CHECK(drafter_card(10, 24, 2, 4, 2, 2, 2, 3, false) == 1);
    // the larger card runs the lower layers: the head card's expert tier gains by the move
    CHECK(drafter_card(24, 10, 2, 4, 2, 2, 2, 3, false) == 0);
    // --diag-gpu-same: one card backs both parts, the part that owns the head keeps the drafter
    CHECK(drafter_card(16, 16, 3, 4, 2, 4, 2, 3, true) == 1);
    // equal scores on distinct cards below expert_floor (5 < 8): head keeps it
    CHECK(drafter_card(16, 16, 4, 4, 2, 2, 2, 2, false) == 1);
    // equal scores on distinct cards at or above expert_floor (13 >= 8): card 0 wins ties so 2-stage SplitPipe activates
    CHECK(drafter_card(32, 32, 4, 4, 2, 2, 2, 2, false) == 0);
    // the head card cannot hold the drafter and its layers: card 0 takes it although its slots are smaller
    CHECK(drafter_card(16, 8, 4, 7, 2, 2, 2, 3, false) == 0);
    // no drafter to move
    CHECK(drafter_card(16, 16, 3, 4, 2, 4, 0, 3, false) == 1);
    // neither card can hold it: the head card keeps it and the run's own fit refuses
    CHECK(drafter_card(8, 8, 5, 5, 2, 2, 4, 4, false) == 1);
    // equal-VRAM 2x 48 GiB A6000 @ 1M ctx where card 0 pays ~522 MiB for output.weight copy (2 fewer slots out of 336):
    // card 0 still stays well above the expert floor and within the copy overhead -> prefers card 0 for SplitPipe
    CHECK(drafter_card(46000, 46000, 4500, 4850, 112, 112, 3461, 3983, false) == 0);
    // tight equal-VRAM cards where card 0 would fall below the expert floor (8 slots) -> head keeps drafter
    CHECK(drafter_card(9200, 9200, 4500, 4850, 112, 112, 3461, 3983, false) == 1);

    // mean_expert_slot_bytes with heterogeneous per-layer expert sizes (layout v8):
    // equal-VRAM cards prefer card 0 for SplitPipe; asymmetric smaller card 0 still leaves drafter on card 1
    {
        const auto run_avg = [&](uint64_t r0_mib, uint64_t r1_mib, uint64_t b0_mib, uint64_t b1_mib,
                                 const std::vector<uint64_t>& avg_bytes, bool same = false) {
            uint64_t slots[2] = {0, 0};
            mean_expert_slot_bytes(avg_bytes, 20, slots);
            const uint64_t room[2] = {r0_mib * M, r1_mib * M};
            const uint64_t base[2] = {b0_mib * M, b1_mib * M};
            return choose_drafter_card(room, base, slots, 3461ull * M, 3983ull * M, same);
        };
        std::vector<uint64_t> uniform(40, 8ull * M);
        std::vector<uint64_t> heavy_upper(40, 8ull * M);
        for (int l = 24; l < 40; ++l) heavy_upper[(size_t) l] = 12ull * M;
        CHECK(run_avg(15000, 15000, 3900, 4450, uniform) == 0);
        CHECK(run_avg(15000, 15000, 3900, 4450, heavy_upper) == 0);
        CHECK(run_avg(31000, 15000, 3900, 4450, heavy_upper) == 0);
        CHECK(run_avg(15000, 31000, 3900, 4450, heavy_upper) == 1);
        CHECK(run_avg(15000, 15000, 3900, 4450, heavy_upper, /*same=*/true) == 1);
    }

    // split_peer_budgets: proportional VRAM partitioning across shared peer card(s) in split+peer hybrid mode
    {
        const uint64_t res600 = 600 * M;
        const uint64_t oh = 128 * M;
        // N == 2 (no peer cards): empty budgets
        const uint64_t eq_w[2] = {20, 20};
        const SplitPeerBudgets b2 = split_peer_budgets({}, {}, oh, eq_w);
        CHECK(b2.cap[0].empty() && b2.cap[1].empty());

        // N == 3 (one 48 GiB peer, 50/50 split): usable = 48 GiB - 600 MiB - 2*128 MiB, split equally + reserve each
        const SplitPeerBudgets b3 = split_peer_budgets({48 * GiB}, {res600}, oh, eq_w);
        CHECK(b3.cap[0].size() == 1 && b3.cap[1].size() == 1);
        const uint64_t usable3 = 48 * GiB - res600 - 2 * oh;
        CHECK(b3.cap[0][0] == usable3 / 2 + res600);
        CHECK(b3.cap[1][0] == (usable3 - usable3 / 2) + res600);
        // Combined allocations (cap - res) + 2*oh + res == peer_free (never overcommits shared peer VRAM)
        CHECK((b3.cap[0][0] - res600) + (b3.cap[1][0] - res600) + 2 * oh + res600 == 48 * GiB);

        // N == 3 asymmetric cut (14:26 layer weight): tier 1 receives proportionally larger share
        const uint64_t asym_w[2] = {14, 26};
        const SplitPeerBudgets b3_asym = split_peer_budgets({48 * GiB}, {res600}, oh, asym_w);
        CHECK(b3_asym.cap[0][0] < b3_asym.cap[1][0]);
        CHECK((b3_asym.cap[0][0] - res600) + (b3_asym.cap[1][0] - res600) == usable3);

        // N == 4 (two peer cards with different VRAM and per-peer reserves)
        const uint64_t res1000 = 1000 * M;
        const SplitPeerBudgets b4 = split_peer_budgets({48 * GiB, 24 * GiB}, {res600, res1000}, oh, eq_w);
        CHECK(b4.cap[0].size() == 2 && b4.cap[1].size() == 2);
        CHECK((b4.cap[0][0] - res600) + (b4.cap[1][0] - res600) == 48 * GiB - res600 - 2 * oh);
        CHECK((b4.cap[0][1] - res1000) + (b4.cap[1][1] - res1000) == 24 * GiB - res1000 - 2 * oh);

        // Tight peer card (free <= reserve + 2*oh): both caps are 0
        const SplitPeerBudgets b_tight = split_peer_budgets({res600 + 2 * oh}, {res600}, oh, eq_w);
        CHECK(b_tight.cap[0][0] == 0 && b_tight.cap[1][0] == 0);
    }

    // the shared default and an explicit value are honoured from kMinContext up to the model's maximum
    Plan p = plan_context_f(basalt::program::kDefaultContext, kNative, 20 * GiB, ratios);
    CHECK(p.error.empty() && p.context == basalt::program::kDefaultContext && p.note.empty());
    p = plan_context_f(32768, kNative, 20 * GiB, ratios);
    CHECK(p.error.empty() && p.context == 32768 && p.note.empty());
    p = plan_context_f(kNative, kNative, 20 * GiB, ratios);
    CHECK(p.error.empty() && p.context == kNative);
    p = plan_context_f(kNative + 1, kNative, 20 * GiB, ratios);
    CHECK(!p.error.empty() && p.context == 0);
    p = plan_context_f(100, kNative, 20 * GiB, ratios);
    CHECK(!p.error.empty());
    // a pack that names no length is capped at the legacy maximum
    p = plan_context_f(kLegacyContext + 1, 0, 20 * GiB, ratios);
    CHECK(!p.error.empty());
    // more than half of the free memory is refused, a quarter or more warns
    p = plan_context_f(kNative, kNative, 3 * GiB / 2, ratios);
    CHECK(!p.error.empty());
    p = plan_context_f(kNative, kNative, 3 * GiB, ratios);
    CHECK(p.error.empty() && !p.note.empty());
    p = plan_context_f(kNative, kNative, 4 * GiB, ratios);
    CHECK(p.error.empty() && p.note.empty());

    // ---- 3-stage split (14|14|12) + L20 KV replication policy tests
    {
        for (int il = 0; il < 40; ++il) CHECK(kv_source(il) == kv_source_ref(il));
        CHECK(index_cuts(40) == std::vector<int>({2, 8, 14, 20, 24, 28, 32, 36}));
        CHECK(replicated_kv_source(0, 14) == -1);
        CHECK(replicated_kv_source(14, 28) == -1);
        CHECK(replicated_kv_source(28, 40) == 20);
        CHECK(replicated_kv_source(20, 40) == -1);
        CHECK(replicated_kv_source(24, 40) == 20);

        // split_compute_count: up to 4 homogeneous/near-equal GPUs -> 3-4 compute stages; interior sm_75 compute
        // stages allowed when allow_turing_stage=true (never head card); strongly asymmetric trailing cards -> peer store
        const SplitCardInfo a6000{48 * GiB, 768.0, 8, 6};
        const SplitCardInfo rtx8000{48 * GiB, 672.0, 7, 5};
        const SplitCardInfo rtx5090{32 * GiB, 1792.0, 12, 0};
        const SplitCardInfo rtx5060ti{16 * GiB, 448.0, 12, 0};
        const SplitCardInfo ada4090{24 * GiB, 1008.0, 8, 9};
        CHECK(split_compute_count({a6000}) == 1);
        CHECK(split_compute_count({a6000, a6000}) == 2);
        CHECK(split_compute_count({a6000, a6000, a6000}) == 3);
        CHECK(split_compute_count({a6000, a6000, a6000, a6000}) == 4);
        CHECK(split_compute_count({a6000, a6000, a6000, a6000, a6000}) == 4);   // 5th card becomes shared peer store
        CHECK(split_compute_count({a6000, rtx8000, a6000, a6000}, false, 0, true) == 4);
        CHECK(split_compute_count({a6000, a6000, rtx8000, a6000}, false, 0, true) == 4);
        CHECK(split_compute_count({a6000, rtx8000, a6000}, false, 0, true) == 3);
        CHECK(split_compute_count({a6000, a6000, a6000, rtx8000}, false, 0, true) == 3);   // trailing sm_75 stays peer store
        // Never promote an sm_75 card at index 1 into the head card of a 2-stage fallback:
        CHECK(split_compute_count({a6000, rtx8000, a6000, a6000}, false, 0, false) == 0);
        CHECK(split_compute_count({a6000, rtx8000, a6000, a6000}, /*diag_same=*/false, 20, true) == 0);
        CHECK(split_compute_count({a6000, rtx8000, a6000, a6000}, /*diag_same=*/true, 0, true) == 0);
        CHECK(split_compute_count({rtx5090, rtx8000, rtx5090}, false, 0, true) == 0);      // 672*2 < 1792 -> refuse, never head sm_75
        CHECK(split_compute_count({a6000, a6000, rtx8000, a6000}, /*diag_same=*/false, 20, true) == 2);  // card 1 is main-arch -> safe 2-stage
        CHECK(split_compute_count({a6000, a6000, a6000}, /*diag_same=*/true, 0) == 2);
        CHECK(split_compute_count({a6000, a6000, a6000}, /*diag_same=*/false, 20) == 2);
        CHECK(split_compute_count({rtx5090, rtx5090, rtx5060ti}) == 2);  // <50% BW -> 2+peer fallback
        CHECK(split_compute_count({rtx5090, rtx5090, ada4090}) == 2);    // mismatched CC -> 2+peer fallback
        const SplitCardInfo small_mem{16 * GiB, 768.0, 8, 6};
        CHECK(split_compute_count({a6000, a6000, small_mem}) == 2);      // <50% VRAM -> 2+peer fallback
        CHECK(split_compute_count({a6000, a6000, a6000, small_mem}) == 3);  // 4th <50% VRAM -> 3 compute + 1 peer
        const SplitCardInfo mid_mem{32 * GiB, 768.0, 8, 6};
        CHECK(split_compute_count({a6000, a6000, mid_mem}) == 3);        // >=50% VRAM -> 3 compute stages

        // snap_split_cuts: 3-stage 14|14|12 exact and snapped from nearby weighted estimates
        const auto always_fits = [](const std::vector<int>&) { return true; };
        std::vector<int> snapped;
        CHECK(snap_split_cuts(40, 3, {0, 14, 28}, always_fits, snapped) && snapped == std::vector<int>({0, 14, 28}));
        CHECK(snap_split_cuts(40, 3, {0, 13, 27}, always_fits, snapped) && snapped == std::vector<int>({0, 14, 28}));
        CHECK(snap_split_cuts(40, 3, {0, 15, 29}, always_fits, snapped) && snapped == std::vector<int>({0, 14, 28}));
        CHECK(snap_split_cuts(40, 3, {0, 15, 31}, always_fits, snapped) && snapped == std::vector<int>({0, 14, 32}));
        CHECK(snap_split_cuts(40, 3, {0, 9, 20}, always_fits, snapped) && snapped == std::vector<int>({0, 8, 20}));
        // When {0, 14, 28} fails fits(), snaps to nearest fitting boundary
        const auto reject_28 = [](const std::vector<int>& c) { return c[2] != 28; };
        CHECK(snap_split_cuts(40, 3, {0, 14, 28}, reject_28, snapped) && snapped == std::vector<int>({0, 14, 24}));
        // 2-stage snapping matches clean kSplitCuts only
        CHECK(snap_split_cuts(40, 2, {0, 19}, always_fits, snapped) && snapped == std::vector<int>({0, 20}));
        // 4-stage snapping produces strictly increasing cuts ending on kIndexCuts
        CHECK(snap_split_cuts(40, 4, {0, 8, 14, 28}, always_fits, snapped) && snapped == std::vector<int>({0, 8, 14, 28}));

        // Draft-aware multi-stage balance scoring (SplitStageBalance):
        // Accounts for head + DSpark drafter compute weight on drafter_card while strictly enforcing VRAM fits().
        {
            CHECK(std::fabs(dspark_stage_layer_weight(128, 128) - kDsparkStageLayerWeight) < 1e-6);
            CHECK(std::fabs(dspark_stage_layer_weight(128, 0) - kDsparkStageLayerWeight) < 1e-6);
            CHECK(std::fabs(dspark_stage_layer_weight(0, 128) -
                            (kDsparkStageLayerWeight + kDsparkPcieMissLayerPenalty)) < 1e-6);
            CHECK(dspark_stage_layer_weight(0, 128) > dspark_stage_layer_weight(8, 128));
            CHECK(dspark_stage_layer_weight(8, 128) > kDsparkStageLayerWeight + 5.5);
            CHECK(dspark_stage_layer_weight(8, 128) > dspark_stage_layer_weight(32, 128));
            CHECK(dspark_stage_layer_weight(32, 128) > dspark_stage_layer_weight(128, 128));

            SplitStageBalance bal3{};
            bal3.active = true;
            bal3.extra_layers[2] = kHeadStageLayerWeight + dspark_stage_layer_weight(128, 128);  // head + VRAM DSpark
            bal3.bw[0] = bal3.bw[1] = bal3.bw[2] = 768.0;

            // Even when byte-only `wanted` skews toward 26 or 31 (which raw L1 snapping turned into unbalanced
            // 14|10|16 or 14|18|8), VRAM-resident DSpark balance picks 14|14|12 (effective 14.0 | 14.0 | 16.0).
            CHECK(snap_split_cuts(40, 3, {0, 14, 26}, always_fits, snapped, true, &bal3) &&
                  snapped == std::vector<int>({0, 14, 28}));
            CHECK(snap_split_cuts(40, 3, {0, 15, 31}, always_fits, snapped, true, &bal3) &&
                  snapped == std::vector<int>({0, 14, 28}));
            double loads[kMaxSplitCards] = {};
            const double bn = split_cut_stage_loads(40, 3, snapped, bal3, loads);
            CHECK(std::fabs(loads[0] - 14.0) < 1e-6 && std::fabs(loads[1] - 14.0) < 1e-6 &&
                  std::fabs(loads[2] - 16.0) < 1e-6 && std::fabs(bn - 16.0) < 1e-6);

            // Strictly respects VRAM feasibility: when Stage 2 cannot fit 12 layers + drafter (reject_28),
            // falls back to {0, 14, 32} (14|18|8, bottleneck 18.0 < 14|10|16's 20.0).
            CHECK(snap_split_cuts(40, 3, {0, 14, 28}, reject_28, snapped, true, &bal3) &&
                  snapped == std::vector<int>({0, 14, 32}));
            // When Stage 1 also cannot hold 18 layers, falls back further to {0, 14, 24} (14|10|16).
            const auto reject_28_and_32 = [](const std::vector<int>& c) { return c[2] != 28 && c[2] != 32; };
            CHECK(snap_split_cuts(40, 3, {0, 14, 28}, reject_28_and_32, snapped, true, &bal3) &&
                  snapped == std::vector<int>({0, 14, 24}));

            // PCIe-spilled DSpark (8/128 LRU on tight VRAM or explicit --draft-experts 8):
            // effective extra load is 1.25 + 8.75 = 10.0 layers, shifting 3-GPU split to 14|18|8 (14|18|18 vs 14|14|22).
            SplitStageBalance bal3_pcie{};
            bal3_pcie.active = true;
            bal3_pcie.extra_layers[2] = kHeadStageLayerWeight + dspark_stage_layer_weight(8, 128);
            bal3_pcie.bw[0] = bal3_pcie.bw[1] = bal3_pcie.bw[2] = 768.0;
            CHECK(snap_split_cuts(40, 3, {0, 14, 28}, always_fits, snapped, true, &bal3_pcie) &&
                  snapped == std::vector<int>({0, 14, 32}));
            // Strictly respects VRAM feasibility: if Stage 1 cannot hold 18 layers (reject_32), falls back to
            // {0, 20, 36} (20|16|4+10, bottleneck 20.0 < 14|14|22's 22.0); if every stage is capped at <= 14 layers,
            // falls back cleanly to {0, 14, 28} (14|14|12).
            const auto reject_32 = [](const std::vector<int>& c) { return c[2] != 32; };
            CHECK(snap_split_cuts(40, 3, {0, 14, 28}, reject_32, snapped, true, &bal3_pcie) &&
                  snapped == std::vector<int>({0, 20, 36}));
            const auto max_14_layers = [](const std::vector<int>& c) {
                return c[1] <= 14 && (c[2] - c[1]) <= 14 && (40 - c[2]) <= 14;
            };
            CHECK(snap_split_cuts(40, 3, {0, 14, 28}, max_14_layers, snapped, true, &bal3_pcie) &&
                  snapped == std::vector<int>({0, 14, 28}));

            // Asymmetric bandwidth (faster Stage 1) shifts 4 layers off Stage 2 + DSpark onto Stage 1 (14|18|8).
            SplitStageBalance asym_bw = bal3;
            asym_bw.bw[0] = 768.0;
            asym_bw.bw[1] = 1000.0;
            asym_bw.bw[2] = 768.0;
            CHECK(snap_split_cuts(40, 3, {0, 14, 28}, always_fits, snapped, true, &asym_bw) &&
                  snapped == std::vector<int>({0, 14, 32}));

            // 2-stage split with head on Card 1 and VRAM DSpark on Card 0 stays at 20|20 ({0, 20}).
            SplitStageBalance bal2{};
            bal2.active = true;
            bal2.extra_layers[0] = dspark_stage_layer_weight(128, 128);
            bal2.extra_layers[1] = kHeadStageLayerWeight;
            CHECK(snap_split_cuts(40, 2, {0, 19}, always_fits, snapped, false, &bal2) &&
                  snapped == std::vector<int>({0, 20}));

            // 4-stage split with head + VRAM DSpark balances to 8|12|12|8 ({0, 8, 20, 32}, bottleneck 12.0);
            // PCIe-spilled 8/128 shifts further to 14|10|12|4 ({0, 14, 24, 36}, bottleneck 14.0 < 16.0).
            SplitStageBalance bal4{};
            bal4.active = true;
            bal4.extra_layers[3] = kHeadStageLayerWeight + dspark_stage_layer_weight(128, 128);
            CHECK(snap_split_cuts(40, 4, {0, 8, 14, 28}, always_fits, snapped, true, &bal4) &&
                  snapped == std::vector<int>({0, 8, 20, 32}));
            // Asymmetric 4-stage split with an interior sm_75 stage (672 vs 768 GB/s):
            // {0, 8, 20, 32} (8|12|12|8+4) keeps L20 on stage 2; stage 2 at 672 GB/s allows index cuts past 20 too.
            SplitStageBalance bal4_turing = bal4;
            bal4_turing.bw[0] = 768.0;
            bal4_turing.bw[1] = 672.0;
            bal4_turing.bw[2] = 768.0;
            bal4_turing.bw[3] = 768.0;
            CHECK(snap_split_cuts(40, 4, {0, 10, 20, 30}, always_fits, snapped, true, &bal4_turing) &&
                  snapped == std::vector<int>({0, 8, 20, 32}));
            // When Stage 2 is the slower card and Stage 1 is capped at <= 14 layers while Stage 2 is capped at <= 8,
            // 4-stage snapping can use kIndexCuts (> 20) for cut[2] (e.g. {0, 14, 24, 32}: 14|10|8|8).
            const auto cap_stage2_8 = [](const std::vector<int>& c) { return (c[3] - c[2]) <= 8; };
            CHECK(snap_split_cuts(40, 4, {0, 14, 24, 32}, cap_stage2_8, snapped, true, nullptr) &&
                  snapped == std::vector<int>({0, 14, 24, 32}));
            CHECK(replicated_kv_source(24, 32) == 20 && replicated_kv_source(32, 40) == 20);
            SplitStageBalance bal4_pcie{};
            bal4_pcie.active = true;
            bal4_pcie.extra_layers[3] = kHeadStageLayerWeight + dspark_stage_layer_weight(8, 128);
            CHECK(snap_split_cuts(40, 4, {0, 8, 14, 28}, always_fits, snapped, true, &bal4_pcie) &&
                  snapped == std::vector<int>({0, 14, 24, 36}));

            // choose_drafter_card_n respects card_eligible (never places drafter on an ineligible sm_75 stage even if
            // that stage has the most free VRAM).
            {
                const uint64_t r4[4] = {20 * GiB, 48 * GiB, 20 * GiB, 20 * GiB};
                const uint64_t b4[4] = {14 * GiB, 4 * GiB, 14 * GiB, 14 * GiB};
                const uint64_t es4[4] = {100 * M, 100 * M, 100 * M, 100 * M};
                const int sl4[4] = {10, 10, 10, 10};
                const bool elig4[4] = {true, false, true, true};
                CHECK(choose_drafter_card_n(4, r4, b4, es4, sl4, 4 * GiB, 4 * GiB, false, 8, UINT64_MAX, nullptr,
                                            nullptr) == 1);
                const int picked = choose_drafter_card_n(4, r4, b4, es4, sl4, 4 * GiB, 4 * GiB, false, 8, UINT64_MAX,
                                                         nullptr, elig4);
                CHECK(picked != 1 && (picked == 0 || picked == 2 || picked == 3));
            }

            // Closed-loop per-candidate stage-aware DSpark sizing vs naive pre-snap heuristic:
            // Note: planner `room - raw_dense - reserve` is a close estimate of runtime `free_vram` (within a few MiB
            // of slab/granule alignment); this test verifies that evaluating DSpark per candidate cut eliminates the
            // multi-GiB pre-snap vs post-snap jump and catches post-snap VRAM overflow inside `fits`.
            using basalt::models::deepseek41::DsparkPackSizes;
            using basalt::models::deepseek41::DsparkStageSizing;
            using basalt::models::deepseek41::dspark_vram_for_stage;
            DsparkPackSizes psz{};
            psz.dense_weight_slab_bytes = 420ull * M;
            psz.markov_total_bytes = 2ull * 129280ull * 256ull * 2ull;
            psz.expert_mat_bytes = 2304ull * 160ull * 17ull;
            psz.head_copy_bytes = 600ull * M;
            psz.scratch_slab_lru_bytes = 40ull * M;
            psz.scratch_slab_full_bytes = 38ull * M;
            const uint64_t kLayerDense = 160ull * M;
            const uint64_t kGlobalHead = 650ull * M;
            const uint64_t kReserve = 512ull * M;
            const uint64_t kLayerExp = 4600ull * M;

            // 1. Reproduce the naive pre-snap feedback bug on 3x40 GiB: pre-snap heuristic sizes DSpark for 12 head
            //    layers (~50/128 LRU, no VRAM Markov), snaps {0, 14, 28} -> {0, 14, 32} (8 head layers), where
            //    runtime then jumps to 128/128 + VRAM Markov (> 3 GiB unbudgeted surprise).
            {
                const uint64_t room_40 = 40 * GiB;
                const auto eval_40 = [&](int lo, int hi) -> DsparkStageSizing {
                    const uint64_t dense = (uint64_t) (hi - lo) * kLayerDense + kGlobalHead;
                    const uint64_t avail = room_40 > dense + kReserve ? room_40 - dense - kReserve : 0;
                    return dspark_vram_for_stage(psz, -1, avail, (uint64_t) (hi - lo) * kLayerExp, true);
                };
                const DsparkStageSizing naive_pre = eval_40(28, 40);  // pre-snap 12-layer heuristic
                CHECK(naive_pre.cache_cap < 128 && !naive_pre.markov_in_vram);
                SplitStageBalance naive_bal{};
                naive_bal.active = true;
                naive_bal.bw[0] = naive_bal.bw[1] = naive_bal.bw[2] = 768.0;
                naive_bal.extra_layers[2] = kHeadStageLayerWeight + dspark_stage_layer_weight(naive_pre.cache_cap, 128);
                std::vector<int> naive_cut;
                CHECK(snap_split_cuts(40, 3, {0, 14, 28}, always_fits, naive_cut, true, &naive_bal));
                CHECK(naive_cut == std::vector<int>({0, 14, 32}));
                const DsparkStageSizing naive_post_runtime = eval_40(naive_cut[2], 40);
                CHECK(naive_post_runtime.cache_cap == 128 && naive_post_runtime.markov_in_vram);
                CHECK(naive_post_runtime.total_bytes > naive_pre.total_bytes + 3 * GiB);

                // Under a tight KV floor (e.g. --kv-pool full leaving 5 GiB above base for dense+head+DSpark),
                // naive `fits` accepts {0, 14, 32} using `naive_pre.total_bytes`, while runtime expands past room_40!
                const uint64_t kv_floor_head = room_40 - (8 * kLayerDense + kGlobalHead + naive_pre.total_bytes + 1 * GiB);
                const auto naive_fits = [&](const std::vector<int>& first) {
                    const int h_lo = first[2];
                    return (uint64_t) (40 - h_lo) * kLayerDense + kGlobalHead + kv_floor_head + naive_pre.total_bytes <= room_40;
                };
                CHECK(naive_fits(naive_cut));
                CHECK((uint64_t) (40 - naive_cut[2]) * kLayerDense + kGlobalHead + kv_floor_head +
                          naive_post_runtime.total_bytes > room_40);

                // Per-candidate `card_extra_layers` + `fits_dyn` sees the 8-layer 128/128 expansion inside `fits_dyn`,
                // rejects {0, 14, 32}, and chooses {0, 14, 28} where post-snap DSpark actually fits!
                SplitStageBalance dyn_bal{};
                dyn_bal.active = true;
                dyn_bal.bw[0] = dyn_bal.bw[1] = dyn_bal.bw[2] = 768.0;
                dyn_bal.card_extra_layers = [&](int k, int lo, int hi) {
                    if (k != 2) return 0.0;
                    return kHeadStageLayerWeight + dspark_stage_layer_weight(eval_40(lo, hi).cache_cap, 128);
                };
                DsparkStageSizing budgeted_winner{};
                const auto dyn_fits = [&](const std::vector<int>& first) {
                    const int h_lo = first[2];
                    const DsparkStageSizing s = eval_40(h_lo, 40);
                    const bool ok = (uint64_t) (40 - h_lo) * kLayerDense + kGlobalHead + kv_floor_head + s.total_bytes <= room_40;
                    if (ok) budgeted_winner = s;
                    return ok;
                };
                std::vector<int> dyn_cut;
                CHECK(snap_split_cuts(40, 3, {0, 14, 28}, dyn_fits, dyn_cut, true, &dyn_bal));
                CHECK(dyn_cut == std::vector<int>({0, 14, 28}));
                const DsparkStageSizing dyn_post = eval_40(dyn_cut[2], 40);
                CHECK(budgeted_winner.cache_cap == dyn_post.cache_cap &&
                      budgeted_winner.total_bytes == dyn_post.total_bytes);
                CHECK((uint64_t) (40 - dyn_cut[2]) * kLayerDense + kGlobalHead + kv_floor_head + dyn_post.total_bytes <= room_40);
            }

            // 2. Verify converged cuts and post-snap budget consistency across 3x48, 3x40, 3x32, 3x24, and 4x24 GiB.
            const auto verify_closed_loop = [&](int nc, uint64_t room_gib, const std::vector<int>& want_init,
                                                const std::vector<int>& expect_cut, bool expect_full_vram) {
                const uint64_t room_b = room_gib * GiB;
                const auto eval_stage = [&](int k, int lo, int hi) -> DsparkStageSizing {
                    const uint64_t dense = (uint64_t) (hi - lo) * kLayerDense + (k == nc - 1 ? kGlobalHead : 0);
                    const uint64_t avail = room_b > dense + kReserve ? room_b - dense - kReserve : 0;
                    const uint64_t sexp = (uint64_t) (hi - lo) * kLayerExp;
                    return dspark_vram_for_stage(psz, -1, avail, sexp, k == nc - 1);
                };
                SplitStageBalance dyn{};
                dyn.active = true;
                for (int k = 0; k < nc; ++k) dyn.bw[k] = 768.0;
                dyn.card_extra_layers = [&](int k, int lo, int hi) {
                    if (k != nc - 1) return 0.0;
                    return kHeadStageLayerWeight + dspark_stage_layer_weight(eval_stage(k, lo, hi).cache_cap, 128);
                };
                DsparkStageSizing chosen_budget{};
                const auto fits_dyn = [&](const std::vector<int>& first) {
                    DsparkStageSizing head_s{};
                    for (int k = 0; k < nc; ++k) {
                        const int lo = first[(size_t) k];
                        const int hi = k + 1 < nc ? first[(size_t) k + 1] : 40;
                        uint64_t need = (uint64_t) (hi - lo) * kLayerDense + (k == nc - 1 ? kGlobalHead : 0) + GiB;
                        if (k == nc - 1) {
                            head_s = eval_stage(k, lo, hi);
                            need += head_s.total_bytes;
                        }
                        if (need > room_b) return false;
                    }
                    chosen_budget = head_s;
                    return true;
                };
                std::vector<int> cut_out;
                CHECK(snap_split_cuts(40, nc, want_init, fits_dyn, cut_out, true, &dyn));
                CHECK(cut_out == expect_cut);
                const int head_lo = cut_out[(size_t) (nc - 1)];
                const DsparkStageSizing post_snap = eval_stage(nc - 1, head_lo, 40);
                CHECK(chosen_budget.cache_cap == post_snap.cache_cap &&
                      chosen_budget.total_bytes == post_snap.total_bytes &&
                      chosen_budget.markov_in_vram == post_snap.markov_in_vram);
                if (expect_full_vram) CHECK(chosen_budget.cache_cap == 128 && chosen_budget.markov_in_vram);
                else CHECK(chosen_budget.cache_cap < 128 && !chosen_budget.markov_in_vram);
            };
            verify_closed_loop(3, 48, {0, 14, 28}, {0, 14, 28}, true);       // 3x48 GiB -> 14|14|12, 128/128 VRAM
            verify_closed_loop(3, 40, {0, 14, 28}, {0, 14, 32}, true);       // 3x40 GiB -> 14|18|8, 128/128 budgeted
            verify_closed_loop(3, 32, {0, 14, 28}, {0, 14, 32}, false);      // 3x32 GiB -> 14|18|8, partial LRU budgeted
            verify_closed_loop(3, 24, {0, 14, 28}, {0, 14, 32}, false);      // 3x24 GiB -> 14|18|8, 8/128 budgeted
            verify_closed_loop(4, 24, {0, 8, 14, 28}, {0, 14, 24, 36}, true); // 4x24 GiB -> 14|10|12|4, 128/128 budgeted

            // 2-GPU non-head drafter Card 0 vs Card 1 head: Card 0 has no global_bytes and sizes from its own room.
            const DsparkStageSizing c0_64 = dspark_vram_for_stage(psz, -1, 61 * GiB, 20 * kLayerExp, false);
            const DsparkStageSizing c1_64 = dspark_vram_for_stage(psz, -1, 60 * GiB, 20 * kLayerExp, true);
            CHECK(c0_64.cache_cap > 8 && c0_64.cache_cap < 128);
            CHECK(c0_64.total_bytes > c1_64.total_bytes);  // Card 0 budgets its own expanded cache + output.weight copy
        }

        // choose_drafter_card_n on 3-stage 14|14|12: prefers head card (card 2) when head has fewer layers (12 < 14)
        {
            const uint64_t room3[3] = {46000 * M, 46000 * M, 46000 * M};
            const uint64_t base3[3] = {3500 * M, 3800 * M, 3300 * M};
            std::vector<uint64_t> avg40(40, 10 * M);
            std::vector<uint64_t> slot3;
            mean_expert_slot_bytes_n(avg40, {0, 14, 28}, slot3);
            CHECK(slot3.size() == 3 && slot3[0] == 140 * M && slot3[1] == 140 * M && slot3[2] == 120 * M);
            const int layers3[3] = {14, 14, 12};
            CHECK(choose_drafter_card_n(3, room3, base3, slot3.data(), layers3, 3461 * M, 4132 * M, false) == 2);
            // Head card cannot fit drafter -> moves to card with largest bottleneck slots
            const uint64_t tight_head[3] = {46000 * M, 46000 * M, 5000 * M};
            CHECK(choose_drafter_card_n(3, tight_head, base3, slot3.data(), layers3, 3461 * M, 4132 * M, false) == 0);
            // Per-card drafter_on_card pricing: when head cannot fit and card 0's own DSpark footprint overflows
            // card 0 while card 1's smaller footprint fits, selector picks card 1 directly without fallback hacks.
            const uint64_t asym_room[3] = {10000 * M, 10000 * M, 5000 * M};
            const uint64_t dsp_per_card[3] = {7500 * M, 4500 * M, 3500 * M};
            CHECK(choose_drafter_card_n(3, asym_room, base3, slot3.data(), layers3, 3500 * M, 7500 * M, false, 8,
                                        UINT64_MAX, dsp_per_card) == 1);
            // When both non-head cards fit, per-card footprint affects bottleneck slots: card 1 with a smaller footprint
            // preserves higher bottleneck slots (26 on card 2 vs 17 on card 0) and wins cleanly.
            const uint64_t room_both[3] = {14000 * M, 14000 * M, 6500 * M};
            const uint64_t dsp_c1_smaller[3] = {8000 * M, 2000 * M, 3500 * M};
            CHECK(choose_drafter_card_n(3, room_both, base3, slot3.data(), layers3, 3500 * M, 8000 * M, false, 8,
                                        UINT64_MAX, dsp_c1_smaller) == 1);
        }

        // split_peer_budgets_n for 3 compute stages sharing 1 peer GPU (4-card split+peer): zero overcommit
        {
            const uint64_t res600 = 600 * M, oh = 128 * M;
            const uint64_t w3[3] = {14, 14, 12};
            const SplitPeerBudgets b3p = split_peer_budgets_n({48 * GiB}, {res600}, oh, 3, w3);
            const uint64_t usable = 48 * GiB - res600 - 3 * oh;
            CHECK(b3p.cap[0].size() == 1 && b3p.cap[1].size() == 1 && b3p.cap[2].size() == 1);
            CHECK((b3p.cap[0][0] - res600) + (b3p.cap[1][0] - res600) + (b3p.cap[2][0] - res600) == usable);
            CHECK(b3p.cap[0][0] == b3p.cap[1][0] && b3p.cap[2][0] < b3p.cap[0][0]);
        }

        // L20 replica memory-plan bytes: 368 B/row FP8 (~175 MiB @ 500K, ~351 MiB @ 1M), 1280 B/row FP16
        {
            const uint64_t rep500k_f8 = cache_bytes(500000, {1}, F8);
            const uint64_t rep1m_f8 = cache_bytes(1000000, {1}, F8);
            const uint64_t rep1m_f16 = cache_bytes(1000000, {1}, F16);
            CHECK(rep500k_f8 == 500001ull * 368ull);
            CHECK(rep1m_f8 == 1000001ull * 368ull);
            CHECK(rep1m_f16 == 1000001ull * 1280ull);
        }

        // RunningState::further byte accounting across 3 compute stages (S0 regions + S1 peer_regions + S2 further[0])
        {
            basalt::core::RunningState rs;
            rs.regions.push_back({nullptr, 14 * 4096});
            rs.peer_regions.push_back({nullptr, 14 * 4096});
            basalt::core::RunningState::LaterCard s2;
            s2.device = 2;
            s2.regions.push_back({nullptr, 12 * 4096});
            rs.further.push_back(s2);
            CHECK(rs.bytes() == 40 * 4096);
        }

        // Right-sized FP16-partial MQA workspace (mws_cap_rows), Fp8 decode indexer workspace, and multi-chunk fetch_scratch
        {
            CHECK(mws_cap_rows(1) == 5 && mws_cap_rows(8) == 5);
            CHECK(mws_cap_rows(16) == 8 && mws_cap_rows(32) == 16 && mws_cap_rows(48) == 16 && mws_cap_rows(64) == 16);
            // Safety invariant: mws_cap=5 holds all 8 solo rows at max n_splits=10 with FP16 partials (258 vs 514 floats)
            CHECK(mws_cap_rows(8) * 10 * 514 >= 8 * 10 * 258);

            // Fp8 decode indexer workspace stays <= 16 MiB at 1M context (vs 72 MiB Fp16 -> >55 MiB reclaimed)
            const uint64_t ws1m_f8 = workspace_bytes(kNative, F8);
            const uint64_t ws1m_f16 = workspace_bytes(kNative, F16);
            CHECK(ws1m_f8 <= 16 * M && ws1m_f8 >= 4 * M);
            CHECK(ws1m_f16 > ws1m_f8 + 55 * M);
            CHECK(workspace_bytes(4096, F8) <= workspace_bytes(4096, F16));

            // fetch_scratch_slots: 80 MiB baseline on multi-GPU/standard PCIe; 96 MiB on single-GPU < 64 GiB fast PCIe;
            // 180 MiB ([12, 14] slots) on single-GPU >= 64 GiB fast PCIe so 8..14 miss bursts stay in one bank.
            CHECK(fetch_scratch_slots(0, true, 63.0e9, 96 * GiB) == 0);
            CHECK(fetch_scratch_slots(20 * M, true, 63.0e9) == 7);
            CHECK(fetch_scratch_slots(20 * M, true, 31.5e9, 96 * GiB) == 6);  // slower PCIe stays at 80 MiB baseline
            CHECK(fetch_scratch_slots(20 * M, false, 63.0e9, 48 * GiB) == 6); // multi-GPU stays at 80 MiB baseline
            CHECK(fetch_scratch_slots(20 * M, false, 63.0e9, 96 * GiB) == 6); // multi-GPU 96 GiB stays at baseline
            CHECK(fetch_scratch_slots(13500000ull, true, 63.0e9, 48 * GiB) == 7);  // < 64 GiB stays compact
            CHECK(fetch_scratch_slots(12 * M, true, 63.0e9, 32 * GiB) == 8);       // < 64 GiB stays compact
            CHECK(fetch_scratch_slots(8 * M, true, 63.0e9) == 12);
            CHECK(fetch_scratch_slots(5 * M, true, 63.0e9) == 14);
            // High-VRAM (>= 64 GiB) single-GPU fast PCIe: [12, 14] slots/bank
            CHECK(fetch_scratch_slots(20 * M, true, 63.0e9, 96 * GiB) == 12);
            CHECK(fetch_scratch_slots(13500000ull, true, 63.0e9, 96 * GiB) == 13); // 167.4 MiB/bank (fits 13-15 misses)
            CHECK(fetch_scratch_slots(12 * M, true, 63.0e9, 96 * GiB) == 14);      // 168 MiB/bank
            CHECK(fetch_scratch_slots(10 * M, true, 63.0e9, 64 * GiB) == 14);      // 140 MiB/bank
            CHECK(fetch_scratch_slots(5 * M, true, 63.0e9, 96 * GiB) == 14);       // strictly above 12-slot baseline
            // Multi-GPU 48 GiB keeps baseline (0 extra reserve, 0 expert slots lost)
            CHECK(fetch_scratch_slots(13500000ull, false, 31.5e9, 48 * GiB) == 6);
            for (uint64_t b : {5 * M, 8 * M, 10 * M, 12 * M, uint64_t{13500000}, 16 * M, 20 * M}) {
                CHECK(fetch_scratch_slots(b, true, 63.0e9) > fetch_scratch_slots(b, true, 31.5e9));
                const int s96 = fetch_scratch_slots(b, true, 63.0e9, 96 * GiB);
                CHECK(s96 >= 12 && s96 <= 14);
                CHECK(s96 > fetch_scratch_slots(b, false, 63.0e9, 48 * GiB));
            }
        }
    }

    if (g_fail == 0) std::printf("context_policy_test: ok\n");
    return g_fail ? 1 : 0;
}
