// tests/program/batch_admit_test.cpp - host-only unit tests for multi-prompt coalesced prefill admission (BGENM).
#include "batch_admit_plan.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/prefill_slice.hpp"

#include <cstdio>
#include <cstdlib>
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

}  // namespace

int main() {
    test_parse_bgenm_header();
    test_plan_prefill_waves_exact_and_packing();
    test_decide_admit_refusal();
    test_default_session_prefill_batch();
    test_concurrency_aware_wave_planning();
    if (g_failures != 0) {
        std::fprintf(stderr, "batch_admit_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("batch_admit_test: ok\n");
    return 0;
}
