// tests/core/green_ctx_test.cpp - CPU unit tests for disjoint 2-way CUDA Green Context SM partitioning,
// 8-SM alignment, min-SM guards, opt-in flag/env resolution, and graceful fallback without a GPU.
#include "basalt/core/green_ctx.hpp"

#include <cstdio>
#include <string>

namespace bc = basalt::core;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

void test_partition_alignment_and_disjointness() {
    // Representative SM counts across multi-SM GPUs (including non-multiples of 8 like 170 and 188).
    for (int total : {16, 24, 32, 48, 84, 128, 132, 170, 188, 256}) {
        const bc::GreenCtxSplitPlan p = bc::plan_green_ctx_split(total, 75, 8, 8, 8);
        CHECK(p.valid);
        CHECK(p.total_sms == total);
        CHECK(p.decode_sms >= 8);
        CHECK(p.bg_sms >= 8);
        CHECK((p.decode_sms % 8) == 0);
        CHECK((p.bg_sms % 8) == 0);
        CHECK(p.decode_sms + p.bg_sms + p.unused_sms == total);
        CHECK(p.decode_sms + p.bg_sms <= total);
        CHECK(p.unused_sms >= 0 && p.unused_sms < 8);
    }

    // Specific expected splits at 75% decode / 25% bg, 8-SM aligned:
    {
        // 128 SMs: 75% = 96 decode, 32 bg, 0 unused
        const bc::GreenCtxSplitPlan p = bc::plan_green_ctx_split(128, 75);
        CHECK(p.valid && p.decode_sms == 96 && p.bg_sms == 32 && p.unused_sms == 0);
    }
    {
        // 170 SMs: 75% = 127.5 -> 128 -> 128 decode, floor((170-128)/8)*8 = 40 bg, 2 unused
        const bc::GreenCtxSplitPlan p = bc::plan_green_ctx_split(170, 75);
        CHECK(p.valid && p.decode_sms == 128 && p.bg_sms == 40 && p.unused_sms == 2);
    }
    {
        // 188 SMs: 75% = 141 -> 136 decode, floor((188-136)/8)*8 = 48 bg, 4 unused
        const bc::GreenCtxSplitPlan p = bc::plan_green_ctx_split(188, 75);
        CHECK(p.valid && p.decode_sms == 136 && p.bg_sms == 48 && p.unused_sms == 4);
    }
    {
        // Minimum viable GPU: 16 SMs -> 8 decode + 8 bg
        const bc::GreenCtxSplitPlan p = bc::plan_green_ctx_split(16, 75);
        CHECK(p.valid && p.decode_sms == 8 && p.bg_sms == 8 && p.unused_sms == 0);
    }
    {
        // Extreme percentages clamp cleanly while preserving min_decode_sms and min_bg_sms.
        const bc::GreenCtxSplitPlan lo = bc::plan_green_ctx_split(64, 0, 8, 8, 8);
        CHECK(lo.valid && lo.decode_sms == 8 && lo.bg_sms == 56);
        const bc::GreenCtxSplitPlan hi = bc::plan_green_ctx_split(64, 100, 8, 8, 8);
        CHECK(hi.valid && hi.decode_sms == 56 && hi.bg_sms == 8);
    }
    {
        // Non-8-aligned minimum requests round up to alignment boundary.
        const bc::GreenCtxSplitPlan p = bc::plan_green_ctx_split(64, 10, 10, 12, 8);
        CHECK(p.valid && p.decode_sms == 16 && p.bg_sms == 48);
    }
}

void test_min_sm_guards_and_invalid_inputs() {
    CHECK(!bc::plan_green_ctx_split(0).valid);
    CHECK(!bc::plan_green_ctx_split(-16).valid);
    CHECK(!bc::plan_green_ctx_split(8).valid);
    CHECK(!bc::plan_green_ctx_split(15).valid);
    CHECK(!bc::plan_green_ctx_split(20, 75, 16, 8, 8).valid);   // usable=16 < 16+8
    CHECK(!bc::plan_green_ctx_split(64, 75, 0, 8, 8).valid);
    CHECK(!bc::plan_green_ctx_split(64, 75, 8, 0, 8).valid);
    CHECK(!bc::plan_green_ctx_split(64, 75, 8, 8, 0).valid);
    CHECK(!bc::plan_green_ctx_split(64, 75, 8, 8, -8).valid);
    // Large values must not trigger signed overflow.
    CHECK(!bc::plan_green_ctx_split(100, 75, 2147483640, 8, 8).valid);
    CHECK(bc::plan_green_ctx_split(2000000000, 75, 8, 8, 8).valid);
}

void test_env_and_flag_resolution() {
    CHECK(!bc::parse_green_ctx_env(nullptr).has_value());
    CHECK(!bc::parse_green_ctx_env("").has_value());
    CHECK(!bc::parse_green_ctx_env("   ").has_value());
    CHECK(!bc::parse_green_ctx_env("maybe").has_value());
    CHECK(bc::parse_green_ctx_env("1") == true);
    CHECK(bc::parse_green_ctx_env(" true ") == true);
    CHECK(bc::parse_green_ctx_env("ON") == true);
    CHECK(bc::parse_green_ctx_env("Yes") == true);
    CHECK(bc::parse_green_ctx_env("0") == false);
    CHECK(bc::parse_green_ctx_env("false") == false);
    CHECK(bc::parse_green_ctx_env("OFF") == false);
    CHECK(bc::parse_green_ctx_env("no") == false);

    // Default OFF unless CLI flag or env enables it; explicit env overrides CLI flag.
    CHECK(!bc::green_ctx_requested(false, nullptr));
    CHECK(bc::green_ctx_requested(true, nullptr));
    CHECK(bc::green_ctx_requested(false, "1"));
    CHECK(!bc::green_ctx_requested(true, "0"));
    CHECK(bc::green_ctx_requested(true, "invalid"));
    CHECK(!bc::green_ctx_requested(false, "invalid"));
}

void test_graceful_fallback_without_gpu() {
    bc::GreenCtxPair pair;
    CHECK(!pair.active());
    CHECK(pair.decode_stream() == nullptr);
    CHECK(pair.bg_stream() == nullptr);

    // Disabled config returns false cleanly without touching the driver.
    std::string note;
    bc::GreenCtxConfig disabled{};
    disabled.enabled = false;
    CHECK(!pair.init(0, disabled, note));
    CHECK(!pair.active());
    CHECK(note == "disabled");

    // Negative ordinal rejected before driver calls.
    bc::GreenCtxConfig enabled{};
    enabled.enabled = true;
    CHECK(!pair.init(-1, enabled, note));
    CHECK(!pair.active());
    CHECK(!note.empty());

    // With CUDA_VISIBLE_DEVICES=-1 in the test environment, enabled init falls back cleanly without throwing.
    CHECK(!pair.init(0, enabled, note));
    CHECK(!pair.active());
    CHECK(pair.decode_stream() == nullptr);
    CHECK(pair.bg_stream() == nullptr);
    CHECK(!note.empty());

    // Move construction / assignment on inactive pair stay well-defined.
    bc::GreenCtxPair moved(std::move(pair));
    CHECK(!moved.active());
    bc::GreenCtxPair assigned;
    assigned = std::move(moved);
    CHECK(!assigned.active());
}

}  // namespace

int main() {
    test_partition_alignment_and_disjointness();
    test_min_sm_guards_and_invalid_inputs();
    test_env_and_flag_resolution();
    test_graceful_fallback_without_gpu();
    if (g_fail != 0) {
        std::fprintf(stderr, "green_ctx_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("green_ctx_test: ok\n");
    return 0;
}
