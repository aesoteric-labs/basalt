// tests/core/spec_heat_peer_test.cpp - tests deferred speculative heat/profile updates, prompt heat seeding, and lk.peer disjoint guard.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/spec_heat_log.hpp"
#include "basalt/core/tier_policy.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_spec_heat_deferral() {
    using basalt::core::SpecHeatLog;
    SpecHeatLog log;
    require(!log.active(), "inactive by default");

    // 1. Single-token window does not activate speculative deferral.
    log.begin(100, 1);
    require(!log.active(), "T=1 stays inactive");

    // 2. Speculative window of 6 rows at pos=100; only row 0 accepted (next_pos=101).
    log.begin(100, 6);
    require(log.active() && log.pos0() == 100 && log.n_rows() == 6, "T=6 active");
    log.record(0, 10, 0);   // anchor row 0
    log.record(0, 11, 0);   // anchor row 0
    log.record(0, 20, 1);   // rejected draft row 1
    log.record(0, 30, 4);   // rejected draft row 4
    log.record(0, 10, 3);   // expert 10 also hit on row 3 -> keeps min_row=0!
    log.record(1, 5, 2);    // rejected draft row 2
    log.record(1, 6, 0);    // anchor row 0

    std::vector<std::pair<int, int>> committed;
    const int acc1 = log.commit(101, [&](int l, int e) { committed.emplace_back(l, e); });
    require(acc1 == 1 && !log.active(), "accepted 1 row and cleared");
    require(committed == (std::vector<std::pair<int, int>>{{0, 10}, {0, 11}, {1, 6}}),
            "only row 0 experts committed; rejected draft rows dropped cleanly");

    // 3. Partial acceptance (3 of 6 rows) with refine_by_count + set_exact_row.
    log.begin(200, 6);
    log.record(0, 1, 0);
    log.record(0, 2, 4);   // initial conservative bound row 4
    log.set_exact_row(0, 2, 2);   // exact CPU tok[] says row 2 -> accepted when accepted=3!
    log.record(0, 3, 5);
    log.refine_by_count(0, 3, /*row_count=*/4, /*min_possible_row=*/1);   // 6 - 4 = 2 -> must appear in [0, 3)!
    log.record(0, 4, 3);   // row 3 -> rejected when accepted=3
    committed.clear();
    const int acc2 = log.commit(203, [&](int l, int e) { committed.emplace_back(l, e); });
    require(acc2 == 3, "accepted 3 rows");
    require(committed == (std::vector<std::pair<int, int>>{{0, 1}, {0, 2}, {0, 3}}),
            "exact row and pigeonhole refinement commit accepted experts and drop row >= 3");

    // 4. Full acceptance (all 4 of 4 rows, next_pos clamped when > pos0 + n_rows).
    log.begin(300, 4);
    log.record(2, 7, 0);
    log.record(2, 8, 3);
    committed.clear();
    const int acc3 = log.commit(310, [&](int l, int e) { committed.emplace_back(l, e); });
    require(acc3 == 4 && committed == (std::vector<std::pair<int, int>>{{2, 7}, {2, 8}}),
            "full acceptance commits all rows and clamps next_pos");

    // 5. Rewind before pos0 (accepted = 0) and explicit discard() commit nothing.
    log.begin(400, 4);
    log.record(0, 9, 0);
    committed.clear();
    require(log.commit(399, [&](int l, int e) { committed.emplace_back(l, e); }) == 0 && committed.empty(),
            "rewind before pos0 commits zero rows");

    log.begin(500, 4);
    log.record(0, 9, 0);
    log.discard();
    require(!log.active() && log.commit(504, [&](int l, int e) { committed.emplace_back(l, e); }) == 0 &&
                committed.empty(),
            "discard drops pending speculative picks");
}

void test_peer_disjoint_guard() {
    basalt::core::ExpertTier::Lookup lk;
    const uint8_t d0 = 1, p0 = 2, h0 = 3;
    lk.k = 4;
    // Healthy disjoint state: primary, peer, host, dropped.
    lk.dev[0] = &d0;
    lk.peer[1] = &p0;
    lk.host[2] = &h0;
    lk.dropped[3] = true;
    require(lk.enforce_peer_disjoint() == 0, "healthy disjoint lookup reports 0 violations");

    // Inject violations:
    //  - slot 0 has both dev and peer -> dev wins, peer cleared
    //  - slot 1 has peer + fetch_queued + scratch -> fetch_queued & scratch cleared
    //  - slot 3 is dropped + stale dev/peer/host/fetched -> all cleared
    lk.peer[0] = &p0;
    lk.fetch_queued[1] = true;
    lk.scratch[1] = true;
    lk.dev[3] = &d0;
    lk.peer[3] = &p0;
    lk.host[3] = &h0;
    lk.fetched[3] = true;

    const int fixed = lk.enforce_peer_disjoint();
    require(fixed == 3, "guard detected and repaired all 3 disjointness violations");
    require(lk.dev[0] == &d0 && lk.peer[0] == nullptr, "primary dev kept, duplicate peer cleared");
    require(lk.peer[1] == &p0 && !lk.fetch_queued[1] && !lk.scratch[1], "peer kept, queued/scratch cleared");
    require(lk.dropped[3] && !lk.dev[3] && !lk.peer[3] && !lk.host[3] && !lk.fetched[3], "dropped entry scrubbed");
    require(lk.enforce_peer_disjoint() == 0, "idempotent after repair");
}

void test_prompt_heat_seeding() {
    // Verify seed_prefill_counts monotonicity and frozen guard.
    const float hrow[4] = {0.0f, 10.0f, 20.0f, 5.0f};
    uint16_t looks[4] = {12, 0, 2, 0};
    uint16_t uses[4] = {0, 0, 0, 0};
    basalt::core::policy::seed_prefill_counts(/*frozen=*/true, 4, hrow, looks, uses, 3);
    require(looks[0] == 12 && looks[1] == 0 && looks[2] == 2 && uses[2] == 0, "frozen is a no-op");

    basalt::core::policy::seed_prefill_counts(/*frozen=*/false, 4, hrow, looks, uses, 3);
    require(looks[0] == 12, "existing hotter count preserved monotonically");
    require(looks[2] == basalt::core::policy::kLookCap / 2, "peak prompt expert seeded to kLookCap/2");
    require(looks[1] > looks[3] && looks[3] >= 1, "prompt heat preserves relative ordering");
    require(uses[2] == 2 && uses[1] == 2 && uses[3] == 0, "top prompt-hot experts pre-warmed for admit_uses");
}

}  // namespace

int main() {
    try {
        test_spec_heat_deferral();
        test_peer_disjoint_guard();
        test_prompt_heat_seeding();
        std::puts("spec_heat_peer_test: PASS");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
