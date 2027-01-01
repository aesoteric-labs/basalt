// tests/program/batch_admit_test.cpp - host-only unit tests for multi-prompt coalesced prefill admission (BGENM).
#include "batch_admit_plan.hpp"
#include "prompt_window.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/prefill_slice.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_failures = 0;

void expect(bool cond, const char* what, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
        ++g_failures;
    }
}

#define CHECK(cond) expect((cond), #cond, __LINE__)

// Minimal host-only ModelSession stub exercising ModelSession::prefill_batch defaults and custom overrides.
class FakeSession final : public basalt::model::ModelSession {
public:
    int id = 0;
    basalt::model::Status next_status = basalt::model::Status::Ok;
    std::string next_msg;
    std::vector<std::pair<int64_t, int>> seen_chunks;

    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        seen_chunks.emplace_back(r.pos, r.n_tokens);
        if (next_status != basalt::model::Status::Ok) return {next_status, next_msg};
        if (r.progress) r.progress(r.n_tokens);
        return {};
    }
};

void test_parse_bgenm_header() {
    {
        const BgenmHeader h = parse_bgenm_header("BGENM 2", 4);
        CHECK(h.ok && h.count == 2 && !h.more);
    }
    {
        const BgenmHeader h = parse_bgenm_header("BGENM 3 more=1", 4);
        CHECK(h.ok && h.count == 3 && h.more);
    }
    {
        const BgenmHeader h = parse_bgenm_header("BGENM 4", 4);
        CHECK(h.ok && h.count == 4 && !h.more);
    }
    {
        const BgenmHeader h = parse_bgenm_header("BGENM 1", 4);
        CHECK(h.ok && h.count == 1 && !h.more);
    }
    // Reject out-of-range, malformed, or wrong-prefix headers.
    CHECK(!parse_bgenm_header("BGENM 0", 4).ok);
    CHECK(!parse_bgenm_header("BGENM -2", 4).ok);
    CHECK(!parse_bgenm_header("BGENM 5", 4).ok);
    CHECK(!parse_bgenm_header("BGENM ", 4).ok);
    CHECK(!parse_bgenm_header("BGENM abc", 4).ok);
    CHECK(!parse_bgenm_header("BGENM 2 extra", 4).ok);
    CHECK(!parse_bgenm_header("BGENM 2 more=10", 4).ok);
    CHECK(!parse_bgenm_header("BGEN 0 16 1,2,3", 4).ok);
}

void test_plan_prefill_waves_exact_and_packing() {
    // Exact fit of two 2048-token prompts into a 4096-token STQ window -> 1 coalesced wave.
    {
        const std::vector<BatchAdmitItem> items = {{0, 0, 2048}, {1, 1, 2048}};
        const auto waves = plan_prefill_waves(items, 4096);
        CHECK(waves.size() == 1);
        CHECK(waves[0].size() == 2 && waves[0][0] == 0 && waves[0][1] == 1);
        CHECK(should_coalesce_wave(waves[0].size(), 4096, 4096));
    }
    // Greedy bin packing: 1500 + 1800 + 700 = 4000 fits in wave 0; 2200 goes to wave 1.
    {
        const std::vector<BatchAdmitItem> items = {
            {0, 0, 1500},
            {1, 1, 1800},
            {2, 2, 2200},
            {3, 3, 700},
        };
        const auto waves = plan_prefill_waves(items, 4096);
        CHECK(waves.size() == 2);
        CHECK(waves[0] == (std::vector<int>{0, 1, 3}));
        CHECK(waves[1] == (std::vector<int>{2}));
        CHECK(should_coalesce_wave(waves[0].size(), 4000, 4096));
        CHECK(!should_coalesce_wave(waves[1].size(), 2200, 4096));
    }
    // Oversized prompt (> cap) stays isolated in its own wave while smaller siblings still coalesce.
    {
        const std::vector<BatchAdmitItem> items = {
            {0, 0, 5000},
            {1, 1, 1200},
            {2, 2, 1300},
        };
        const auto waves = plan_prefill_waves(items, 4096);
        CHECK(waves.size() == 2);
        CHECK(waves[0] == (std::vector<int>{0}));
        CHECK(waves[1] == (std::vector<int>{1, 2}));
        CHECK(!should_coalesce_wave(waves[0].size(), 5000, 4096));
        CHECK(should_coalesce_wave(waves[1].size(), 2500, 4096));
    }
    // Zero-token entries are skipped; cap == 0 keeps every entry solo.
    {
        const std::vector<BatchAdmitItem> items = {{0, 0, 0}, {1, 1, 512}, {2, 2, 512}};
        const auto waves = plan_prefill_waves(items, 0);
        CHECK(waves.size() == 2);
        CHECK(waves[0] == (std::vector<int>{1}));
        CHECK(waves[1] == (std::vector<int>{2}));
        CHECK(!should_coalesce_wave(2, 1024, 0));
    }
}

void test_decide_admit_refusal() {
    // Idle engine, first member refused -> cannot ever fit -> ContextKvRoom.
    CHECK(decide_admit_refusal(/*batch_running=*/false, /*prior_admitted_in_batch=*/0) ==
          AdmitRefusalKind::ContextKvRoom);
    // Idle engine, second member refused after first member secured KV -> BWAIT until first finishes.
    CHECK(decide_admit_refusal(/*batch_running=*/false, /*prior_admitted_in_batch=*/1) ==
          AdmitRefusalKind::Wait);
    // Existing decoding slot running -> BWAIT even for the first member.
    CHECK(decide_admit_refusal(/*batch_running=*/true, /*prior_admitted_in_batch=*/0) ==
          AdmitRefusalKind::Wait);
}

void test_default_session_prefill_batch() {
    FakeSession s0, s1;
    s0.id = 0;
    s1.id = 1;
    CHECK(s0.prefill_batch_rows() == 0);
    const int32_t tok0[4] = {1, 2, 3, 4};
    const int32_t tok1[3] = {5, 6, 7};
    basalt::model::ModelSession* sess[2] = {&s0, &s1};
    basalt::model::PrefillRequest reqs[2];
    reqs[0].tokens = tok0;
    reqs[0].n_tokens = 4;
    reqs[0].pos = 0;
    reqs[1].tokens = tok1;
    reqs[1].n_tokens = 3;
    reqs[1].pos = 10;

    // Default sequential fallback runs both segments cleanly with isolated positions.
    const basalt::model::Result ok = s0.prefill_batch(sess, reqs, 2);
    CHECK(ok.ok());
    CHECK(s0.seen_chunks.size() == 1 && s0.seen_chunks[0].first == 0 && s0.seen_chunks[0].second == 4);
    CHECK(s1.seen_chunks.size() == 1 && s1.seen_chunks[0].first == 10 && s1.seen_chunks[0].second == 3);

    // Refusal on segment 0 propagates Status::Refused without touching segment 1.
    s0.seen_chunks.clear();
    s1.seen_chunks.clear();
    s0.next_status = basalt::model::Status::Refused;
    s0.next_msg = "pool short";
    const basalt::model::Result ref = s0.prefill_batch(sess, reqs, 2);
    CHECK(ref.status == basalt::model::Status::Refused && ref.message == "pool short");
    CHECK(s0.seen_chunks.size() == 1 && s1.seen_chunks.empty());
}

void test_concurrency_aware_wave_planning() {
    using basalt::model::PrefillSlicePacer;
    const std::vector<BatchAdmitItem> medium = {{0, 0, 1800}, {1, 1, 1800}};
    const std::vector<BatchAdmitItem> small = {{0, 0, 450}, {1, 1, 450}, {2, 2, 200}, {3, 3, 200}};

    PrefillSlicePacer pacer;
    // Pure prefill (0 active decoders): full 4096 cap coalesces both 1800-token prompts in one wave.
    {
        const int cap0 = pacer.slice_cap(4096, 0);
        CHECK(cap0 == 4096);
        const auto waves = plan_prefill_waves(medium, cap0);
        CHECK(waves.size() == 1 && waves[0] == (std::vector<int>{0, 1}));
        CHECK(should_coalesce_wave(waves[0].size(), 3600, cap0));
    }
    // Cold concurrent (2 active decoders -> 1024): splits 1800+1800 into two waves, still coalesces 450+450.
    {
        const int cap2 = pacer.slice_cap(4096, 2);
        CHECK(cap2 == 1024);
        const auto wm = plan_prefill_waves(medium, cap2);
        CHECK(wm.size() == 2);
        const auto ws = plan_prefill_waves(small, cap2);
        CHECK(ws.size() == 2);
        CHECK(ws[0] == (std::vector<int>{0, 1}));
        CHECK(ws[1] == (std::vector<int>{2, 3}));
    }
    // Warm slower throughput (~886 tok/s) with 4 active decoders -> 512 floor (600ms budget): keeps 450-token
    // prompts isolated while still coalescing 200+200 = 400 in one wave.
    {
        PrefillSlicePacer slow;
        slow.observe(512, 578.0);   // ~886 tok/s
        const int cap4 = slow.slice_cap(4096, 4);
        CHECK(cap4 == 512);
        const auto ws = plan_prefill_waves(small, cap4);
        CHECK(ws.size() == 3);
        CHECK(ws[0] == (std::vector<int>{0}));
        CHECK(ws[1] == (std::vector<int>{1}));
        CHECK(ws[2] == (std::vector<int>{2, 3}));
        CHECK(should_coalesce_wave(ws[2].size(), 400, cap4));
    }
    // Warm faster throughput (~2600 tok/s) with 4 active decoders -> 1536 cap: coalesces 450+450+200+200 = 1300
    // in one wave while splitting 1800+1800 into two waves.
    {
        PrefillSlicePacer fast;
        fast.observe(2048, 788.0);   // ~2599 tok/s
        const int cap4 = fast.slice_cap(4096, 4);
        CHECK(cap4 == 1536);
        const auto wm = plan_prefill_waves(medium, cap4);
        CHECK(wm.size() == 2);
        const auto ws = plan_prefill_waves(small, cap4);
        CHECK(ws.size() == 1);
        CHECK(ws[0] == (std::vector<int>{0, 1, 2, 3}));
        CHECK(should_coalesce_wave(ws[0].size(), 1300, cap4));
    }
}

void test_single_flight_prefix_join_and_isolation() {
    auto make_prompt = [](int sys_len, int suffix_seed, int suffix_len) {
        std::vector<int32_t> ids;
        ids.reserve((size_t) (sys_len + suffix_len));
        for (int i = 0; i < sys_len; ++i) ids.push_back(100 + (i % 97));
        for (int i = 0; i < suffix_len; ++i) ids.push_back(10000 + suffix_seed * 1000 + i);
        return ids;
    };

    // 1) Four concurrent identical prompts in the same scope: fan into 1 leader (whole-fill join at n - 1).
    {
        const auto p = make_prompt(1024, 1, 257);   // 1281 tokens -> prefill [0..1280)
        std::vector<SingleFlightInput> in(4);
        for (int i = 0; i < 4; ++i) {
            in[(size_t) i] = {i, i, p.data(), (int64_t) p.size(), 0, 1024, 1280, "tenant_a", false, true, true};
        }
        const SingleFlightPlan plan = plan_single_flight(in, /*cache_enabled=*/true, /*slots_copy_ck=*/true);
        CHECK(plan.joins[0].leader == -1);
        for (int i = 1; i < 4; ++i) {
            CHECK(plan.joins[(size_t) i].leader == 0);
            CHECK(plan.joins[(size_t) i].join_at == 1280);
        }
        CHECK(plan.leader_stops[0] == (std::vector<int64_t>{1280}));
    }

    // 2) Shared system prompt (root_at=1024) + distinct user questions: followers join leader at 1024.
    {
        const auto p0 = make_prompt(1024, 1, 100);
        const auto p1 = make_prompt(1024, 2, 120);
        const auto p2 = make_prompt(1024, 3, 90);
        std::vector<SingleFlightInput> in = {
            {0, 0, p0.data(), (int64_t) p0.size(), 0, 1024, -1, "tenant_a", false, true, true},
            {1, 1, p1.data(), (int64_t) p1.size(), 0, 1024, -1, "tenant_a", false, true, true},
            {2, 2, p2.data(), (int64_t) p2.size(), 0, 1024, -1, "tenant_a", false, true, true},
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[0].leader == -1);
        CHECK(plan.joins[1].leader == 0 && plan.joins[1].join_at == 1024);
        CHECK(plan.joins[2].leader == 0 && plan.joins[2].join_at == 1024);
        CHECK(plan.leader_stops[0] == (std::vector<int64_t>{1024}));
    }

    // 3) STRICT MULTI-TENANT ISOLATION: differing scopes, empty vs scoped, no_store, and cvec mismatch NEVER join.
    {
        const auto p = make_prompt(2048, 1, 128);
        std::vector<SingleFlightInput> in = {
            {0, 0, p.data(), (int64_t) p.size(), 0, 2048, -1, "scope_aaa", false, true, true},
            {1, 1, p.data(), (int64_t) p.size(), 0, 2048, -1, "scope_bbb", false, true, true},   // different tenant
            {2, 2, p.data(), (int64_t) p.size(), 0, 2048, -1, "", false, true, true},            // unscoped != scoped
            {3, 3, p.data(), (int64_t) p.size(), 0, 2048, -1, "scope_aaa", true, true, true},    // no_store follower
            {4, 4, p.data(), (int64_t) p.size(), 0, 2048, -1, "scope_aaa", false, false, true},  // cvec mismatch
            {5, 5, p.data(), (int64_t) p.size(), 0, 2048, -1, "scope_aaa", false, true, true},   // same tenant -> joins 0
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[0].leader == -1);
        CHECK(plan.joins[1].leader == -1);
        CHECK(plan.joins[2].leader == -1);
        CHECK(plan.joins[3].leader == -1);
        CHECK(plan.joins[4].leader == -1);
        CHECK(plan.joins[5].leader == 0 && plan.joins[5].join_at == (int64_t) p.size() - 1);
    }

    // 4) A no_store leader is NEVER shared with a normal follower in the same scope.
    {
        const auto p = make_prompt(1024, 1, 128);
        std::vector<SingleFlightInput> in = {
            {0, 0, p.data(), (int64_t) p.size(), 0, 1024, -1, "scope_aaa", true, true, true},
            {1, 1, p.data(), (int64_t) p.size(), 0, 1024, -1, "scope_aaa", false, true, true},
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[0].leader == -1 && plan.joins[1].leader == -1);
    }

    // 5) Cold cache (cache_enabled=false) or !slots_copy_ck disarms single-flight completely.
    {
        const auto p = make_prompt(1024, 1, 128);
        std::vector<SingleFlightInput> in = {
            {0, 0, p.data(), (int64_t) p.size(), 0, 1024, -1, "", false, true, true},
            {1, 1, p.data(), (int64_t) p.size(), 0, 1024, -1, "", false, true, true},
        };
        CHECK(plan_single_flight(in, false, true).joins[1].leader == -1);
        CHECK(plan_single_flight(in, true, false).joins[1].leader == -1);
    }

    // 6) Multi-level shared prefix hierarchy forms a strict acyclic DAG (no cycles):
    //    A, B, C share 1024; B, C also share 2048 -> B joins A@1024, C joins B@2048.
    {
        auto pA = make_prompt(1024, 1, 200);
        auto pB = make_prompt(2048, 2, 200);
        auto pC = make_prompt(2048, 3, 200);
        // Ensure first 1024 tokens match across all three, and [1024..2048) match across B and C only.
        for (int i = 0; i < 1024; ++i) pB[(size_t) i] = pC[(size_t) i] = pA[(size_t) i];
        for (int i = 1024; i < 2048; ++i) pC[(size_t) i] = pB[(size_t) i];
        std::vector<SingleFlightInput> in = {
            {0, 0, pA.data(), (int64_t) pA.size(), 0, 1024, -1, "s", false, true, true},
            {1, 1, pB.data(), (int64_t) pB.size(), 0, 1024, -1, "s", false, true, true},
            {2, 2, pC.data(), (int64_t) pC.size(), 0, 1024, -1, "s", false, true, true},
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[0].leader == -1);
        CHECK(plan.joins[1].leader == 0 && plan.joins[1].join_at == 1024);
        CHECK(plan.joins[2].leader == 1 && plan.joins[2].join_at == 2048);
        CHECK(plan.leader_stops[0] == (std::vector<int64_t>{1024}));
        CHECK(plan.leader_stops[1] == (std::vector<int64_t>{2048}));
    }

    // 7) Short shared prefix (< kSingleFlightMinShared) does not arm single-flight (coalesces in one wave instead).
    {
        const auto p0 = make_prompt(128, 1, 200);
        const auto p1 = make_prompt(128, 2, 200);
        std::vector<SingleFlightInput> in = {
            {0, 0, p0.data(), (int64_t) p0.size(), 0, -1, -1, "", false, true, true},
            {1, 1, p1.data(), (int64_t) p1.size(), 0, -1, -1, "", false, true, true},
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[0].leader == -1 && plan.joins[1].leader == -1);
    }

    // 8) Leader already further along (at > follower.at) wins even if at a higher member index; cancelled leader ignored.
    {
        const auto p = make_prompt(2048, 1, 128);
        std::vector<SingleFlightInput> in = {
            {0, 0, p.data(), (int64_t) p.size(), 0, 1024, -1, "", false, true, true},
            {1, 1, p.data(), (int64_t) p.size(), 512, 1024, -1, "", false, true, true},
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[1].leader == -1);
        CHECK(plan.joins[0].leader == 1 && plan.joins[0].join_at == (int64_t) p.size() - 1);

        // Ineligible/cancelled leader never blocks follower.
        in[1].eligible = false;
        const SingleFlightPlan plan2 = plan_single_flight(in, true, true);
        CHECK(plan2.joins[0].leader == -1 && plan2.joins[1].leader == -1);
    }

    // 9) Partial shared prefix slightly past root_at (< min_shared past root_at) snaps to existing root_at checkpoint.
    {
        auto p0 = make_prompt(1024, 1, 200);
        auto p1 = make_prompt(1024, 2, 200);
        for (int i = 0; i < 1024 + 40; ++i) p1[(size_t) i] = p0[(size_t) i];   // diverge 40 tokens past root_at
        std::vector<SingleFlightInput> in = {
            {0, 0, p0.data(), (int64_t) p0.size(), 0, 1024, -1, "s", false, true, true},
            {1, 1, p1.data(), (int64_t) p1.size(), 0, 1024, -1, "s", false, true, true},
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[1].leader == 0 && plan.joins[1].join_at == 1024);
    }

    // 10) Identical prompts with a foldable <=128-token post-turn header join at turn_at (so leader & follower both fold).
    {
        const auto p = make_prompt(1024, 1, 26);   // n=1050, n-1=1049, turn_at=1024 -> 25-token foldable header
        std::vector<SingleFlightInput> in = {
            {0, 0, p.data(), (int64_t) p.size(), 0, 512, 1024, "s", false, true, true},
            {1, 1, p.data(), (int64_t) p.size(), 0, 512, 1024, "s", false, true, true},
        };
        const SingleFlightPlan plan = plan_single_flight(in, true, true);
        CHECK(plan.joins[1].leader == 0 && plan.joins[1].join_at == 1024);
        CHECK(plan.leader_stops[0] == (std::vector<int64_t>{1024}));
    }
}

void test_even_tail_slice_and_2feature_cost_waves() {
    // Even tail slicing avoids tiny trailing chunks while preserving exact multiples and full chunks > 2*cap.
    CHECK(even_tail_slice(4096, 4096) == 4096);
    CHECK(even_tail_slice(4352, 4096) == 2176);
    CHECK(even_tail_slice(8704, 4096) == 4096);
    CHECK(even_tail_slice(4608, 4096) == 2304);
    CHECK(even_tail_slice(4200, 4096) == 2048);

    // 2-feature cost model distinguishes deep-context quadratic attention from fresh pos=0 prompts.
    ServePrefillCost cost;
    const auto synth = [](int64_t pos0, int64_t rows) {
        return 120.0 + 0.18 * (double) rows + 6e-6 * prefill_attention_pairs(pos0, rows);
    };
    for (int i = 0; i < 4; ++i) {
        cost.observe(512, prefill_attention_pairs(0, 512), synth(0, 512));
        cost.observe(2048, prefill_attention_pairs(0, 2048), synth(0, 2048));
        cost.observe(1024, prefill_attention_pairs(65536, 1024), synth(65536, 1024));
        cost.observe(2048, prefill_attention_pairs(32768, 2048), synth(32768, 2048));
    }
    // Two fresh 1024-token prompts fit under a 650ms decode budget and coalesce into 1 wave.
    const std::vector<BatchAdmitItem> fresh = {{0, 0, 1024, 0}, {1, 1, 1024, 0}};
    const auto w_fresh = plan_prefill_waves(fresh, 4096, &cost, 650.0);
    CHECK(w_fresh.size() == 1 && w_fresh[0] == (std::vector<int>{0, 1}));

    // Two deep-context 1024-token continuations at pos=65536 exceed 650ms combined and split into 2 waves to protect decode.
    const std::vector<BatchAdmitItem> deep = {{0, 0, 1024, 65536}, {1, 1, 1024, 65536}};
    const auto w_deep = plan_prefill_waves(deep, 4096, &cost, 650.0);
    CHECK(w_deep.size() == 2 && w_deep[0] == (std::vector<int>{0}) && w_deep[1] == (std::vector<int>{1}));

    // slice_for shrinks deep-context slices vs fresh slices under the same latency target.
    const int s_fresh = cost.slice_for(0, 4096, 4096, 512, 650.0, 1024);
    const int s_deep = cost.slice_for(65536, 4096, 4096, 512, 650.0, 1024);
    CHECK(s_fresh > s_deep && s_deep >= 512);
}

void test_throughput_prefill_overrides_and_sliver_avoidance() {
    using basalt::model::PrefillSlicePacer;
    using basalt::model::concurrent_prefill_slice;
    using basalt::model::effective_concurrent_window;
    using basalt::program::serve::PromptGridSlice;
    using basalt::program::serve::plan_prompt_grid;
    constexpr int kInf = std::numeric_limits<int>::max();

    // 1) effective_concurrent_window / PrefillSlicePacer::effective_window:
    //    default 0/0 unchanged, Qwen4exp / DeepSeek41 MMQ / beside-capable stay at window_rows,
    //    and opted-in DeepSeek41 STQ bounded-lend (concurrent_max=8192) expands up to 8192.
    CHECK(effective_concurrent_window(4096, 8192, kInf, 0.0, 0) == 4096);
    CHECK(effective_concurrent_window(4096, 8192, kInf, 900.0, 0) == 4096);
    CHECK(effective_concurrent_window(4096, 8192, kInf, 300.0, 0) == 4096);
    CHECK(effective_concurrent_window(4096, 8192, kInf, 4000.0, 0) == 8192);
    CHECK(effective_concurrent_window(4096, 8192, kInf, 0.0, 8192) == 8192);
    CHECK(effective_concurrent_window(4096, 8192, kInf, 0.0, 16384) == 8192);   // never exceeds concurrent_max
    CHECK(effective_concurrent_window(4096, 8192, kInf, 0.0, 2048) == 4096);    // min_slice <= window_rows keeps window_rows
    CHECK(effective_concurrent_window(1024, 1024, kInf, 4000.0, 4096) == 1024); // MMQ / !bounded_lend stays at window_rows
    CHECK(effective_concurrent_window(8192, 8192, kInf, 4000.0, 16384) == 8192);// Qwen4exp stays at 8192 (never 65536)
    CHECK(effective_concurrent_window(4096, 0, kInf, 4000.0, 8192) == 4096);    // concurrent_max=0 stays at window_rows
    CHECK(effective_concurrent_window(4096, 8192, 64, 4000.0, 8192) == 4096);   // beside-capable model stays untouched
    CHECK(effective_concurrent_window(4096, 8192, 6000, 4000.0, 0) == 5999);    // never crosses beside_rows
    CHECK(effective_concurrent_window(0, 8192, kInf, 4000.0, 4096) == 0);

    // 1b) Default 0/0 invariance + centralized effective_window / INFO prefill_batch advertisement across model hooks.
    {
        struct HookSession final : public basalt::model::ModelSession {
            int win = 0, cmax = 0, beside = 1, pbatch = 0;
            bool canon = true;
            basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
            basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
            int prefill_window_rows() const override { return win; }
            int prefill_concurrent_max_rows() const override { return cmax; }
            int prefill_beside_rows() const override { return beside; }
            int prefill_batch_rows() const override { return pbatch; }
            bool prefill_canonical_grid() const override { return canon; }
        };
        auto advertised_pb = [](const PrefillSlicePacer& pacer, const basalt::model::ModelSession& s) {
            const int base = s.prefill_batch_rows();
            return base > 0 ? pacer.effective_window(base, s.prefill_concurrent_max_rows(), s.prefill_beside_rows()) : 0;
        };
        PrefillSlicePacer def_p, ov_p;
        def_p.configure(0.0, 0);
        ov_p.configure(4000.0, 4096);
        CHECK(!def_p.custom_pacing() && ov_p.custom_pacing());
        CHECK(def_p.target_ms(0) == 0.0 && def_p.target_ms(1) == 900.0 && def_p.target_ms(3) == 600.0);
        CHECK(def_p.min_cap(4096) == 512 && def_p.slice_cap(4096, 1) == 1024 && def_p.slice_cap(4096, 3) == 512);

        HookSession ds_stq;
        ds_stq.win = 4096; ds_stq.cmax = 8192; ds_stq.beside = kInf; ds_stq.pbatch = 4096; ds_stq.canon = false;
        CHECK(advertised_pb(def_p, ds_stq) == 4096);
        CHECK(advertised_pb(ov_p, ds_stq) == 8192);
        CHECK(def_p.effective_window(ds_stq.win, ds_stq.cmax, ds_stq.beside) == 4096);
        CHECK(ov_p.effective_window(ds_stq.win, ds_stq.cmax, ds_stq.beside) == 8192);

        HookSession ds_mmq;
        ds_mmq.win = 1024; ds_mmq.cmax = 1024; ds_mmq.beside = kInf; ds_mmq.pbatch = 1024; ds_mmq.canon = false;
        CHECK(advertised_pb(def_p, ds_mmq) == 1024 && advertised_pb(ov_p, ds_mmq) == 1024);

        HookSession qwen;
        qwen.win = 8192; qwen.cmax = 8192; qwen.beside = kInf; qwen.pbatch = 0; qwen.canon = true;
        CHECK(advertised_pb(ov_p, qwen) == 0);
        CHECK(ov_p.effective_window(qwen.win, qwen.cmax, qwen.beside) == 8192);
        CHECK(qwen.prefill_canonical_grid() && !ds_stq.prefill_canonical_grid());
    }

    // 2) PrefillSlicePacer & concurrent_prefill_slice with --prefill-gap-ms and --prefill-min-chunk overrides.
    {
        PrefillSlicePacer p;
        p.configure(4000.0, 4096);
        CHECK(p.target_ms(0) == 0.0);
        CHECK(p.target_ms(1) == 4000.0 && p.target_ms(4) == 4000.0);
        CHECK(p.min_cap(8192) == 4096 && p.min_cap(2048) == 2048 && p.min_cap(0) == 0);
        // Cold start: 1-2 decoders scale 1024*(4000/900)=4551 -> 4352; 3+ decoders hit 4096 floor.
        CHECK(p.slice_cap(8192, 0) == 8192);
        CHECK(p.slice_cap(8192, 1) == 4352);
        CHECK(p.slice_cap(8192, 3) == 4096);
        // Slow initial slice does not depress concurrent slices below the configured 4096 floor.
        p.observe(512, 1000.0);
        CHECK(p.slice_cap(8192, 4) == 4096);
        // Once wider chunks raise observed throughput, 2500 tok/s * 4.0 s -> full 8192-token concurrent chunks.
        for (int i = 0; i < 12; ++i) p.observe(8192, 3276.8);
        CHECK(p.slice_cap(8192, 1) == 8192 && p.slice_cap(8192, 4) == 8192);
    }
    // Gap override alone (no min_chunk) scales cold slices proportionally and respects non-finite/huge inputs.
    CHECK(concurrent_prefill_slice(8192, 1, 0.0, 4000.0, 0) == 4352);
    CHECK(concurrent_prefill_slice(8192, 3, 0.0, 4000.0, 0) == 3328);
    CHECK(concurrent_prefill_slice(4096, 1, 0.0, 4000.0, 0) == 4096);
    CHECK(concurrent_prefill_slice(4096, 1, 0.0, 300.0, 0) == 512);
    CHECK(concurrent_prefill_slice(8192, 3, 0.0, 1e12, 0) == 8192);
    CHECK(concurrent_prefill_slice(8192, 3, 0.0, std::numeric_limits<double>::quiet_NaN(), 0) == 512);

    // 3) ServePrefillCost::slice_for + plan_prefill_waves with a fixed-overhead synthetic cost model.
    ServePrefillCost offload_cost;
    const auto synth_ms = [](int64_t pos0, int64_t rows) {
        return 500.0 + 0.35 * (double) rows + 1e-6 * prefill_attention_pairs(pos0, rows);
    };
    for (int i = 0; i < 4; ++i) {
        offload_cost.observe(512, prefill_attention_pairs(0, 512), synth_ms(0, 512));
        offload_cost.observe(4096, prefill_attention_pairs(0, 4096), synth_ms(0, 4096));
        offload_cost.observe(8192, prefill_attention_pairs(0, 8192), synth_ms(0, 8192));
    }
    // Interactive default (600ms, min=512) clamps to 512; throughput override (4000ms, min=4096) produces 8192.
    CHECK(offload_cost.slice_for(0, 16384, 4096, 512, 600.0, 512) == 512);
    CHECK(offload_cost.slice_for(0, 16384, 8192, 4096, 4000.0, 8192) == 8192);
    CHECK(offload_cost.slice_for(0, 16384, 8192, 4096, 600.0, 4096) == 4096);

    // plan_prefill_waves with min_wave_tokens packs up to min_wave_tokens even under default tight target_ms,
    // without bypassing target_ms beyond min_wave_tokens.
    const std::vector<BatchAdmitItem> five_1k = {
        {0, 0, 1024, 0}, {1, 1, 1024, 0}, {2, 2, 1024, 0}, {3, 3, 1024, 0}, {4, 4, 1024, 0},
    };
    const auto w_default = plan_prefill_waves(five_1k, 8192, &offload_cost, 600.0, 0);
    CHECK(w_default.size() == 5);
    const auto w_min4k = plan_prefill_waves(five_1k, 8192, &offload_cost, 600.0, 4096);
    CHECK(w_min4k.size() == 2 && w_min4k[0] == (std::vector<int>{0, 1, 2, 3}) && w_min4k[1] == (std::vector<int>{4}));
    const auto w_gap4s = plan_prefill_waves(five_1k, 8192, &offload_cost, 4000.0, 4096);
    CHECK(w_gap4s.size() == 1 && w_gap4s[0] == (std::vector<int>{0, 1, 2, 3, 4}));

    // 4) plan_prompt_grid preserves canonical grid by default (allow_unaligned_full=false) and avoids leading
    //    grid-alignment slivers when allow_unaligned_full=true.
    {
        const PromptGridSlice canon = plan_prompt_grid(3900, 25000, true, true, 4096, 8192, kInf, false, 0, 4096, false);
        CHECK(canon.grid == 4096 && canon.end == 4096 && canon.between && !canon.beside);
        const PromptGridSlice s1 = plan_prompt_grid(3900, 25000, true, true, 4096, 8192, kInf, false, 0, 4096, true);
        CHECK(s1.grid == 4096 && s1.end == 7996 && s1.between && !s1.beside);
        const PromptGridSlice s2 = plan_prompt_grid(7800, 25000, true, true, 8192, 8192, kInf, false, 0, 8192, true);
        CHECK(s2.grid == 8192 && s2.end == 15992 && s2.between && !s2.beside);
        const PromptGridSlice s3 = plan_prompt_grid(0, 25000, true, true, 8192, 8192, kInf, false, 0, 8192, true);
        CHECK(s3.grid == 8192 && s3.end == 8192 && s3.between && !s3.beside);
    }
}

}  // namespace

int main() {
    test_parse_bgenm_header();
    test_plan_prefill_waves_exact_and_packing();
    test_decide_admit_refusal();
    test_default_session_prefill_batch();
    test_concurrency_aware_wave_planning();
    test_single_flight_prefix_join_and_isolation();
    test_even_tail_slice_and_2feature_cost_waves();
    test_throughput_prefill_overrides_and_sliver_avoidance();
    if (g_failures != 0) {
        std::fprintf(stderr, "batch_admit_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("batch_admit_test: ok\n");
    return 0;
}
