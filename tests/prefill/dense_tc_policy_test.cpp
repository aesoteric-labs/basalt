// tests/prefill/dense_tc_policy_test.cpp - CPU tests for DS4.1 dense prefill Tensor Core sensitivity gating,
// silicon guardrails (sm_86 block-32 Q8_0xQ8_1 vs sm_120 transient-slab MXFP8), 128x4 UE8M0 scale swizzle layout,
// and zero-VRAM slab sizing inside existing prefill workspaces.
#include "basalt/prefill/dense_tc_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace basalt::prefill::dense_tc;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

void test_sensitivity_gating() {
    const ProjRole target_roles[] = {ProjRole::WqB, ProjRole::WoA, ProjRole::WoB, ProjRole::SharedGateUp,
                                     ProjRole::SharedDown};
    const ProjRole exact_roles[] = {ProjRole::Other, ProjRole::WqA};

    // Layer 0 NEVER allows MXFP8 for any role; layers >= 1 allow MXFP8 only for target roles.
    for (ProjRole r : target_roles) {
        CHECK(!role_allows_mxfp8(r, 0));
        CHECK(!role_allows_mxfp8(r, -1));
        CHECK(role_allows_mxfp8(r, 1));
        CHECK(role_allows_mxfp8(r, 39));
        CHECK(role_allows_q8_tc(r));
    }
    // Sensitive roles (wq_a, wkv, router, indexer, engram) are ALWAYS exact on every layer.
    for (ProjRole r : exact_roles) {
        for (int il : {0, 1, 10, 20, 39}) {
            CHECK(!role_allows_mxfp8(r, il));
        }
        CHECK(!role_allows_q8_tc(r));
    }
}

void test_backend_dispatch_silicon_guardrails() {
    constexpr int Q8 = kGgmlTypeQ8_0;
    constexpr int Q6K = 14;
    constexpr int Q4K = 12;

    struct Shape {
        ProjRole role;
        int rows, cols;
        bool is_target;
    };
    const Shape ds41[] = {
        {ProjRole::WqB, 32768, 1280, true},
        {ProjRole::WoA, 1024, 4096, true},
        {ProjRole::WoB, 5120, 8192, true},
        {ProjRole::SharedGateUp, 2304, 5120, true},
        {ProjRole::SharedDown, 5120, 2304, true},
        {ProjRole::WqA, 1280, 5120, false},
        {ProjRole::Other, 512, 5120, false},     // wkv
        {ProjRole::Other, 25600, 6144, false},   // engram_kv
    };

    for (const Shape& s : ds41) {
        // sm_86: NEVER MXFP8; target roles at T >= 64 use exact block-32 Q8_0xQ8_1 TC (all layers including L0).
        CHECK(select_backend(s.role, 0, Q8, s.rows, s.cols, 128, 86, false) ==
              (s.is_target ? DenseTcBackend::Q8Block32Mma : DenseTcBackend::None));
        CHECK(select_backend(s.role, 5, Q8, s.rows, s.cols, 128, 86, false) ==
              (s.is_target ? DenseTcBackend::Q8Block32Mma : DenseTcBackend::None));
        CHECK(select_backend(s.role, 5, Q8, s.rows, s.cols, 128, 86, false) != DenseTcBackend::Mxfp8CublasLt);

        // sm_120 / sm_121: L1+ target roles at T >= 64 (!reproducible) use MXFP8 cuBLASLt;
        // L0 and --reproducible fall back to exact Q8Block32Mma; sensitive roles stay None (MMQ).
        for (int cc : {120, 121}) {
            CHECK(select_backend(s.role, 1, Q8, s.rows, s.cols, 128, cc, false) ==
                  (s.is_target ? DenseTcBackend::Mxfp8CublasLt : DenseTcBackend::None));
            CHECK(select_backend(s.role, 0, Q8, s.rows, s.cols, 128, cc, false) ==
                  (s.is_target ? DenseTcBackend::Q8Block32Mma : DenseTcBackend::None));
            CHECK(select_backend(s.role, 5, Q8, s.rows, s.cols, 128, cc, true) ==
                  (s.is_target ? DenseTcBackend::Q8Block32Mma : DenseTcBackend::None));
        }

        // Small token threshold (T < 64) falls back transparently to MMQ.
        CHECK(select_backend(s.role, 5, Q8, s.rows, s.cols, 1, 120, false) == DenseTcBackend::None);
        CHECK(select_backend(s.role, 5, Q8, s.rows, s.cols, 63, 120, false) == DenseTcBackend::None);
        CHECK(select_backend(s.role, 5, Q8, s.rows, s.cols, 63, 86, false) == DenseTcBackend::None);

        // Unsupported weight types (Q6_K, Q4_K) fall back transparently to MMQ.
        CHECK(select_backend(s.role, 5, Q6K, s.rows, s.cols, 256, 120, false) == DenseTcBackend::None);
        CHECK(select_backend(s.role, 5, Q4K, s.rows, s.cols, 256, 86, false) == DenseTcBackend::None);
    }

    // Alignment guards: Q8Block32Mma needs rows%64==0 && cols%256==0; MXFP8 needs rows%128==0 && cols%128==0.
    CHECK(select_backend(ProjRole::WqB, 5, Q8, 128, 128, 128, 120, false) == DenseTcBackend::Mxfp8CublasLt);
    CHECK(select_backend(ProjRole::WqB, 5, Q8, 128, 128, 128, 86, false) == DenseTcBackend::None);
    CHECK(select_backend(ProjRole::WqB, 5, Q8, 64, 256, 128, 86, false) == DenseTcBackend::Q8Block32Mma);
    CHECK(select_backend(ProjRole::WqB, 5, Q8, 64, 256, 128, 120, false) == DenseTcBackend::Q8Block32Mma);
    CHECK(select_backend(ProjRole::WqB, 5, Q8, 32, 256, 128, 86, false) == DenseTcBackend::None);
}

void test_mxfp8_scale_swizzle_bijection() {
    // Verify 128x4 swizzle bijection across padded and exact dimensions.
    for (int rows : {64, 128, 192, 256, 300}) {
        for (int cols : {128, 256, 1280}) {
            const size_t total = mxfp8_scale_bytes(rows, cols);
            const int64_t r_pad = (rows + 127) & ~int64_t(127);
            const int64_t kb_pad = ((cols / 32) + 3) & ~int64_t(3);
            const int64_t k_tiles = kb_pad / 4;
            CHECK(total == (size_t) r_pad * (size_t) kb_pad);
            std::vector<uint8_t> seen(total, 0);
            for (int64_t r = 0; r < r_pad; ++r) {
                for (int64_t kb = 0; kb < kb_pad; ++kb) {
                    const size_t off = mxfp8_scale_offset_128x4(r, kb, k_tiles);
                    CHECK(off < total);
                    CHECK(seen[off] == 0);
                    seen[off] = 1;
                }
            }
            for (uint8_t s : seen) CHECK(s == 1);
        }
    }
    // Check explicit corner offsets inside a 128x4 tile (k_tiles = 2).
    CHECK(mxfp8_scale_offset_128x4(0, 0, 2) == 0);
    CHECK(mxfp8_scale_offset_128x4(0, 3, 2) == 3);
    CHECK(mxfp8_scale_offset_128x4(32, 0, 2) == 4);
    CHECK(mxfp8_scale_offset_128x4(96, 3, 2) == 15);
    CHECK(mxfp8_scale_offset_128x4(1, 0, 2) == 16);
    CHECK(mxfp8_scale_offset_128x4(31, 3, 2) == 499);
    CHECK(mxfp8_scale_offset_128x4(63, 3, 2) == 503);
    CHECK(mxfp8_scale_offset_128x4(127, 3, 2) == 511);
    CHECK(mxfp8_scale_offset_128x4(0, 4, 2) == 512);
    CHECK(mxfp8_scale_offset_128x4(128, 0, 2) == 1024);
}

void test_transient_slab_planning() {
    // Existing AttnBatch xq_ budgets: S=1024 -> ~37.7 MB, S=512 -> ~18.8 MB.
    const size_t attn_xq_1024 = (size_t) 1024 * 8 * 4096 * 36 / 32;
    const size_t attn_xq_512 = (size_t) 512 * 8 * 4096 * 36 / 32;

    // wq_b (32768x1280), wo_a (1024x4096), wo_b (5120x8192) all fit zero-VRAM in xq_ at both S=512 and S=1024.
    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{32768, 1280}, {1024, 4096}, {5120, 8192}}) {
        const Mxfp8SlabPlan p1024 = plan_mxfp8_slab(rows, cols, 1024, attn_xq_1024);
        CHECK(p1024.slab_rows >= 128 && (p1024.slab_rows % 128) == 0 && p1024.slab_rows <= rows);
        CHECK(p1024.total_bytes <= attn_xq_1024);

        const Mxfp8SlabPlan p512 = plan_mxfp8_slab(rows, cols, 512, attn_xq_512);
        CHECK(p512.slab_rows >= 128 && (p512.slab_rows % 128) == 0 && p512.slab_rows <= rows);
        CHECK(p512.total_bytes <= attn_xq_512);
    }

    // Existing PrefillFfn gu_ tail budgets for shared experts (23 MiB at cap=512, 46 MiB at cap=1024).
    const size_t gu_tail_512 = 23ull << 20;
    const size_t gu_tail_1024 = 46ull << 20;
    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{2304, 5120}, {5120, 2304}}) {
        const Mxfp8SlabPlan p512 = plan_mxfp8_slab(rows, cols, 512, gu_tail_512);
        CHECK(p512.slab_rows >= 128 && (p512.slab_rows % 128) == 0 && p512.total_bytes <= gu_tail_512);

        const Mxfp8SlabPlan p1024 = plan_mxfp8_slab(rows, cols, 1024, gu_tail_1024);
        CHECK(p1024.slab_rows >= 128 && (p1024.slab_rows % 128) == 0 && p1024.total_bytes <= gu_tail_1024);
    }

    // Graceful refusal when scratch is too small or dimensions unaligned.
    CHECK(plan_mxfp8_slab(5120, 8192, 1024, 1ull << 20).slab_rows == 0);
    CHECK(plan_mxfp8_slab(100, 5120, 128, 64ull << 20).slab_rows == 0);
}

}  // namespace

int main() {
    test_sensitivity_gating();
    test_backend_dispatch_silicon_guardrails();
    test_mxfp8_scale_swizzle_bijection();
    test_transient_slab_planning();
    std::printf(g_fail ? "FAILED (%d failures)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
