// tests/core/pdl_guardrail_test.cpp - CPU unit tests for PdlState/PdlScope prev_blocks >= 2 guardrail.
#include "basalt/kernels/pdl.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
}  // namespace

int run_pdl_guardrail_test() {
    using namespace basalt::kernels;

    // Default state outside any PdlScope: PDL off.
    check(!pdl_state().on, "default pdl_state is off");
    check(!pdl_state().can_pdl(), "can_pdl is false outside PdlScope");
    check(!pdl_state().consume_launch(64), "consume_launch is false outside PdlScope");

    // PdlScope(true, first_plain=true): first launch is plain; subsequent PDL depends on prev_blocks >= 2.
    {
        PdlScope sc(true, /*first_plain=*/true);
        check(!pdl_state().can_pdl(), "first_plain suppresses can_pdl on first launch");
        check(!pdl_state().consume_launch(1), "first_plain launch goes plain (1 CTA)");
        check(pdl_state().prev_blocks == 1u, "prev_blocks tracks 1-CTA first launch");
        check(!pdl_state().can_pdl(), "1-CTA producer suppresses PDL for next kernel");
        check(!pdl_state().consume_launch(64), "consumer after 1-CTA producer is suppressed to plain");
        check(pdl_state().prev_blocks == 64u, "prev_blocks updates to 64 after suppressed launch");
        check(pdl_state().can_pdl(), "64-CTA producer enables PDL for next kernel");
        check(pdl_state().consume_launch(32), "consumer after 64-CTA producer launches with PDL");
        check(pdl_state().prev_blocks == 32u, "prev_blocks updates to 32 after PDL launch");

        // Another 1-CTA kernel (e.g. k_put_words / moe_plan_kernel) launches with PDL behind 32-CTA producer,
        // then suppresses PDL for the kernel immediately following it.
        check(pdl_state().consume_launch(1), "1-CTA kernel after 32-CTA producer may launch with PDL");
        check(pdl_state().prev_blocks == 1u, "prev_blocks drops to 1 after 1-CTA kernel");
        check(!pdl_state().can_pdl(), "kernel after 1-CTA producer cannot use PDL");
        check(!pdl_state().consume_launch(2), "2-CTA kernel after 1-CTA producer launches plain");
        check(pdl_state().can_pdl(), "2-CTA kernel satisfies prev_blocks >= 2 threshold");
        check(pdl_state().consume_launch(16), "kernel after 2-CTA producer launches with PDL");

        // Zero-block launch also suppresses subsequent PDL.
        check(pdl_state().consume_launch(0), "0-block launch consumes PDL after 16-CTA producer");
        check(!pdl_state().can_pdl(), "0-block launch suppresses next PDL");
        check(!pdl_state().consume_launch(8), "next launch after 0-block is plain");
        check(pdl_state().can_pdl(), "8-CTA launch restores PDL eligibility");

        // Nested PdlScope(false) (side stream) does not clobber outer stream's prev_blocks.
        {
            PdlScope side(false);
            check(!pdl_state().can_pdl(), "nested PdlScope(false) disables PDL");
            check(!pdl_state().consume_launch(1), "side-stream 1-CTA launch is plain");
            check(pdl_state().prev_blocks == 1u, "side-stream tracks its own prev_blocks");
        }
        check(pdl_state().on && pdl_state().prev_blocks == 8u, "exiting side-stream PdlScope restores prev_blocks");
        check(pdl_state().can_pdl(), "outer stream stays PDL-eligible after side-stream scope");

        // Nested PdlScope(true, first_plain=false) preserves a 1-CTA predecessor from the enclosing active scope.
        check(pdl_state().consume_launch(1), "outer 1-CTA producer runs");
        {
            PdlScope inner(true, /*first_plain=*/false);
            check(!pdl_state().can_pdl(), "nested PdlScope(true) preserves outer prev_blocks == 1 guardrail");
            check(!pdl_state().consume_launch(48), "first launch inside nested scope after 1-CTA is plain");
            check(pdl_state().can_pdl(), "second launch inside nested scope after 48-CTA is PDL-eligible");
        }

        // Manual plain = 1 (e.g. after stream join) suppresses one launch and records its block count.
        pdl_state().plain = 1;
        check(!pdl_state().can_pdl(), "manual plain=1 suppresses can_pdl");
        check(pdl_state().consume_plain(1), "consume_plain decrements plain and records 1 block");
        check(!pdl_state().can_pdl(), "consume_plain(1) keeps PDL suppressed via prev_blocks");
        check(!pdl_state().consume_plain(16), "consume_plain with plain=0 returns false and records 16 blocks");
        check(pdl_state().can_pdl(), "consume_plain(16) restores prev_blocks >= 2");
    }

    // Outer state restored after PdlScope exits.
    check(!pdl_state().on, "pdl_state restored to off after scope exit");

    // Top-level PdlScope(true, first_plain=false) asserts an eligible predecessor outside the scope.
    {
        PdlScope sc(true, /*first_plain=*/false);
        check(pdl_state().can_pdl(), "top-level PdlScope(true, false) allows first launch");
        check(pdl_state().consume_launch(1), "first launch consumes PDL and records 1 block");
        check(!pdl_state().can_pdl(), "subsequent launch after 1-CTA is suppressed");
    }

    std::printf("pdl_guardrail_test: %d checks passed\n", checks);
    return 0;
}
