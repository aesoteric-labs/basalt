// src/models/deepseek41/prefill_pipe_test.cpp - host unit tests for split-stage prefill pipeline micro-chunking,
// prompt-skip / L20-replication stage geometry, and multi-threaded PipeLink handshake & abort invariants (no GPU).
#include "models/deepseek41/prefill_pipe.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

void verify_plan_invariants(int total, int cap, int nc, const basalt::models::deepseek41::prefillp::PipelinePlan& pl) {
    CHECK(pl.enabled);
    CHECK(pl.chunks.size() >= 2);
    int off = 0;
    int min_len = cap + 1, max_len = 0;
    for (const auto& c : pl.chunks) {
        CHECK(c.off == off);
        CHECK(c.len >= 1 && c.len <= cap);
        min_len = std::min(min_len, c.len);
        max_len = std::max(max_len, c.len);
        off += c.len;
    }
    CHECK(off == total);
    CHECK(pl.micro_cap == max_len);
    if (total >= 256 && cap >= 256) CHECK(pl.chunks.back().len >= basalt::models::deepseek41::prefillp::kPipeMinTail);
    if (total >= 128 * (int) pl.chunks.size() && cap >= 128) CHECK(max_len - min_len <= 128);
    (void) nc;
}

void test_microchunk_planner() {
    using namespace basalt::models::deepseek41::prefillp;

    // Single-card or degenerate inputs never pipeline.
    CHECK(!plan_pipeline_chunks(16384, 8192, 1).enabled);
    CHECK(!plan_pipeline_chunks(0, 8192, 3).enabled);
    CHECK(!plan_pipeline_chunks(1, 8192, 3).enabled);
    CHECK(!plan_pipeline_chunks(8192, 0, 3).enabled);
    CHECK(plan_pipeline_chunk_count(16384, 8192, 1) == 0);

    // Short prompts within one cap stay non-pipelined (so idle-partner split shares remain active).
    CHECK(!plan_pipeline_chunks(512, 8192, 3).enabled);
    CHECK(!plan_pipeline_chunks(2048, 8192, 3).enabled);
    CHECK(!plan_pipeline_chunks(4096, 8192, 3).enabled);
    CHECK(!plan_pipeline_chunks(6143, 8192, 3).enabled);
    CHECK(!plan_pipeline_chunks(2048, 8192, 2).enabled);
    CHECK(!plan_pipeline_chunks(4095, 8192, 2).enabled);

    // 3-stage split with cap=8192: key serving & benchmark prompt widths.
    {
        // Serve-mode 8K grid chunk -> 4 x 2048 (67% pipeline efficiency on 3 stages).
        const auto p8k = plan_pipeline_chunks(8192, 8192, 3);
        verify_plan_invariants(8192, 8192, 3, p8k);
        CHECK(p8k.chunks.size() == 4);
        CHECK(p8k.micro_cap == 2048);
        for (const auto& c : p8k.chunks) CHECK(c.len == 2048);

        // 6K prompt -> 3 x 2048.
        const auto p6k = plan_pipeline_chunks(6144, 8192, 3);
        verify_plan_invariants(6144, 8192, 3, p6k);
        CHECK(p6k.chunks.size() == 3 && p6k.micro_cap == 2048);

        // 16K prompt -> 4 x 4096 (67% pipeline efficiency, full 4K MoE amortization).
        const auto p16k = plan_pipeline_chunks(16384, 8192, 3);
        verify_plan_invariants(16384, 8192, 3, p16k);
        CHECK(p16k.chunks.size() == 4 && p16k.micro_cap == 4096);
        for (const auto& c : p16k.chunks) CHECK(c.len == 4096);

        // 24K prompt -> 6 x 4096 (75% efficiency).
        const auto p24k = plan_pipeline_chunks(24576, 8192, 3);
        verify_plan_invariants(24576, 8192, 3, p24k);
        CHECK(p24k.chunks.size() == 6 && p24k.micro_cap == 4096);

        // 32K prompt -> 6 balanced chunks (75% efficiency, <= 5504 tokens/chunk).
        const auto p32k = plan_pipeline_chunks(32768, 8192, 3);
        verify_plan_invariants(32768, 8192, 3, p32k);
        CHECK(p32k.chunks.size() == 6 && p32k.micro_cap <= 5504);

        // 64K prompt -> 8 x 8192 (80% efficiency, zero extra expert sweeps vs sequential).
        const auto p64k = plan_pipeline_chunks(65536, 8192, 3);
        verify_plan_invariants(65536, 8192, 3, p64k);
        CHECK(p64k.chunks.size() == 8 && p64k.micro_cap == 8192);
        for (const auto& c : p64k.chunks) CHECK(c.len == 8192);
    }

    // 3-stage split with cap=16384 (e.g. high-VRAM cards) still pipelines 8K and 16K cleanly.
    {
        const auto p8k = plan_pipeline_chunks(8192, 16384, 3);
        verify_plan_invariants(8192, 16384, 3, p8k);
        CHECK(p8k.chunks.size() == 4 && p8k.micro_cap == 2048);

        const auto p16k = plan_pipeline_chunks(16384, 16384, 3);
        verify_plan_invariants(16384, 16384, 3, p16k);
        CHECK(p16k.chunks.size() == 4 && p16k.micro_cap == 4096);
    }

    // 3-stage split with tight cap=4096 or cap=1024.
    {
        const auto p32k_4k = plan_pipeline_chunks(32768, 4096, 3);
        verify_plan_invariants(32768, 4096, 3, p32k_4k);
        CHECK(p32k_4k.chunks.size() == 8 && p32k_4k.micro_cap == 4096);

        const auto p4k_1k = plan_pipeline_chunks(4096, 1024, 3);
        verify_plan_invariants(4096, 1024, 3, p4k_1k);
        CHECK(p4k_1k.chunks.size() == 4 && p4k_1k.micro_cap == 1024);

        const auto p2k_1k = plan_pipeline_chunks(2048, 1024, 3);
        verify_plan_invariants(2048, 1024, 3, p2k_1k);
        CHECK(p2k_1k.chunks.size() == 2 && p2k_1k.micro_cap == 1024);
    }

    // Tight-VRAM cap=256 midpoint tie-breaker cases: tail must never drop below kPipeMinTail (128).
    {
        for (const auto& [tot, nc] : std::vector<std::pair<int, int>>{{383, 2}, {639, 3}, {895, 3}, {384, 2}, {385, 2}}) {
            const auto pl = plan_pipeline_chunks(tot, 256, nc);
            verify_plan_invariants(tot, 256, nc, pl);
            CHECK(pl.chunks.back().len >= kPipeMinTail);
        }
    }

    // 2-stage and 4-stage splits across odd/non-aligned token totals.
    for (int nc : {2, 3, 4}) {
        for (int cap : {256, 1024, 4096, 8192, 16384}) {
            for (int tot : {383, 500, 639, 895, 1500, 4097, 6145, 8193, 12345, 16385, 32769}) {
                const auto pl = plan_pipeline_chunks(tot, cap, nc);
                if (tot > cap || tot >= nc * std::min(kPipeMinMicro, cap)) {
                    verify_plan_invariants(tot, cap, nc, pl);
                } else {
                    CHECK(!pl.enabled);
                }
            }
        }
    }
}

void test_stage_chunk_geometry() {
    using namespace basalt::models::deepseek41::prefillp;
    // DeepSeek-V4.1 3-stage split: L0..13 | L14..27 | L28..39, skip_layer yl=20, n_layers=40.
    constexpr int kN = 40, kYl = 20;
    const int cuts[4] = {0, 14, 28, 40};

    // 1. No prompt-skip (cut_pos = 0): all 3 stages run full T=4096 rows; last layer skips FFN when dump_empty.
    {
        for (int c = 0; c < 3; ++c) {
            const auto sp = plan_stage_chunk(0, 4096, 0, kYl, kN, cuts[c], cuts[c + 1], true);
            CHECK(sp.cut == 0 && sp.n_run == 40 && sp.n_ffn == 39);
            CHECK(sp.run_stage && sp.il_lo == cuts[c] && sp.il_hi == cuts[c + 1]);
            CHECK(sp.in_r0 == 0 && sp.in_rows == (c == 0 ? 0 : 4096));
            CHECK(sp.out_r0 == 0 && sp.out_rows == (c == 2 ? 0 : 4096));
            CHECK(sp.rep_tf == 4096);
        }
    }

    // 2. Full prompt-skip (cut_pos = 20000, chunk [0, 4096)): Stage 0 runs L0..13, Stage 1 runs L14..20 (L20 compress
    // only, n_ffn=20), Stage 2 runs 0 layers (run_stage=false, out_rows=0, rep_tf=0, still receives L20 comp_kv/ik).
    {
        const auto s0 = plan_stage_chunk(0, 4096, 20000, kYl, kN, 0, 14, true);
        const auto s1 = plan_stage_chunk(0, 4096, 20000, kYl, kN, 14, 28, true);
        const auto s2 = plan_stage_chunk(0, 4096, 20000, kYl, kN, 28, 40, true);
        CHECK(s0.cut == 4096 && s0.n_run == 21 && s0.n_ffn == 20);
        CHECK(s0.run_stage && s0.il_lo == 0 && s0.il_hi == 14 && s0.out_r0 == 0 && s0.out_rows == 4096);
        CHECK(s1.run_stage && s1.il_lo == 14 && s1.il_hi == 21 && s1.in_r0 == 0 && s1.in_rows == 4096);
        CHECK(s1.out_rows == 0 && s1.rep_tf == 0);
        CHECK(!s2.run_stage && s2.il_lo == 28 && s2.il_hi == 21 && s2.in_rows == 0 && s2.rep_tf == 0);
    }

    // 3. Partial prompt-skip (cut_pos = 14000, chunk [12288, 16384), cut = 1712, Tf = 2384):
    // Stage 0 hands off all 4096 rows to Stage 1; Stage 1 runs L14..19 on 4096, L20 compress on 1712 + attn/FFN on
    // 2384, L21..27 on 2384, and hands off ONLY [1712..4096) (2384 rows) + rep_tf=2384 candidates to Stage 2.
    {
        const auto s0 = plan_stage_chunk(12288, 4096, 14000, kYl, kN, 0, 14, true);
        const auto s1 = plan_stage_chunk(12288, 4096, 14000, kYl, kN, 14, 28, true);
        const auto s2 = plan_stage_chunk(12288, 4096, 14000, kYl, kN, 28, 40, true);
        CHECK(s0.cut == 1712 && s0.n_run == 40 && s0.n_ffn == 39);
        CHECK(s0.out_r0 == 0 && s0.out_rows == 4096);
        CHECK(s1.in_r0 == 0 && s1.in_rows == 4096);
        CHECK(s1.out_r0 == 1712 && s1.out_rows == 2384 && s1.rep_tf == 2384);
        CHECK(s2.run_stage && s2.in_r0 == 1712 && s2.in_rows == 2384 && s2.rep_tf == 2384);
    }
}

void test_pipelink_concurrency_and_ordering() {
    using namespace basalt::models::deepseek41::prefillp;
    constexpr int kStages = 3;
    constexpr int kChunks = 16;

    struct Msg {
        int chunk = 0;
        int checksum = 0;
        int cand_checksum = 0;
    };

    PipeLink<Msg> links[kStages - 1];
    // Per-stage output buffer and per-stage L20 candidate buffer; verify zero concurrent write/read overlap!
    std::vector<int> stage_buf(kStages, -1);
    std::atomic<int> stage_readers[kStages]{};
    std::atomic<int> stage_writers[kStages]{};
    std::atomic<int> active_stages{0};
    std::atomic<int> peak_active{0};
    std::vector<int> seen_order[kStages];
    std::atomic<int> tap_active{0};
    std::vector<int> tap_stage_order;
    std::mutex tap_mu;

    auto run_stage = [&](int c) {
        for (int k = 0; k < kChunks; ++k) {
            int in_val = k * 100 + 7;
            if (c > 0) {
                Msg m{};
                CHECK(links[c - 1].recv(m));
                CHECK(m.chunk == k);
                // Verify producer is NOT writing stage_buf[c - 1] while we read it.
                stage_readers[c - 1].fetch_add(1, std::memory_order_acq_rel);
                CHECK(stage_writers[c - 1].load(std::memory_order_acquire) == 0);
                in_val = stage_buf[(size_t) (c - 1)];
                CHECK(in_val == m.checksum);
                if (c == 2) CHECK(m.cand_checksum == k * 1000 + 20);
                stage_readers[c - 1].fetch_sub(1, std::memory_order_acq_rel);
                links[c - 1].ack_consumed();
            }

            const int cur = active_stages.fetch_add(1, std::memory_order_acq_rel) + 1;
            int prev_peak = peak_active.load(std::memory_order_relaxed);
            while (cur > prev_peak && !peak_active.compare_exchange_weak(prev_peak, cur)) {}

            // Write our stage buffer and verify no downstream reader is touching it.
            stage_writers[c].fetch_add(1, std::memory_order_acq_rel);
            CHECK(stage_readers[c].load(std::memory_order_acquire) == 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            const int out_val = in_val + (c + 1) * 13;
            stage_buf[(size_t) c] = out_val;
            stage_writers[c].fetch_sub(1, std::memory_order_acq_rel);

            // Final micro-chunk drafter tap must run strictly sequentially: stage 0 -> stage 1 -> stage 2.
            if (k == kChunks - 1) {
                CHECK(tap_active.fetch_add(1, std::memory_order_acq_rel) == 0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                {
                    std::lock_guard<std::mutex> lk(tap_mu);
                    tap_stage_order.push_back(c);
                }
                CHECK(tap_active.fetch_sub(1, std::memory_order_acq_rel) == 1);
            }

            seen_order[c].push_back(k);
            active_stages.fetch_sub(1, std::memory_order_acq_rel);

            if (c + 1 < kStages) {
                Msg out{k, out_val, c == 1 ? (k * 1000 + 20) : 0};
                CHECK(links[c].send_and_wait_consumed(out));
            }
        }
        if (c + 1 < kStages) links[c].close();
    };

    std::vector<std::thread> th;
    for (int c = 0; c + 1 < kStages; ++c) th.emplace_back(run_stage, c);
    run_stage(kStages - 1);
    for (auto& t : th) t.join();

    // Every stage processed every chunk in strict ascending order, overlapped across all 3 stages, and tapped serially.
    for (int c = 0; c < kStages; ++c) {
        CHECK((int) seen_order[c].size() == kChunks);
        for (int k = 0; k < kChunks; ++k) CHECK(seen_order[c][(size_t) k] == k);
    }
    CHECK(peak_active.load() >= 2);
    CHECK(tap_stage_order == (std::vector<int>{0, 1, 2}));
}

void test_pipelink_abort_no_deadlock() {
    using namespace basalt::models::deepseek41::prefillp;
    // Inject abort from each stage (0, 1, 2) mid-pipeline and verify every thread wakes up and joins cleanly.
    for (int fail_stage = 0; fail_stage < 3; ++fail_stage) {
        PipeLink<int> links[2];
        std::atomic<bool> aborted{false};
        auto abort_all = [&]() {
            aborted.store(true, std::memory_order_release);
            links[0].abort();
            links[1].abort();
        };
        auto run = [&](int c) {
            for (int k = 0; k < 20; ++k) {
                if (aborted.load(std::memory_order_acquire)) break;
                if (c > 0) {
                    int m = 0;
                    if (!links[c - 1].recv(m)) break;
                    if (c == fail_stage && k == 3) {
                        abort_all();
                        break;
                    }
                    links[c - 1].ack_consumed();
                }
                if (c == fail_stage && k == 3) {
                    abort_all();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                if (c + 1 < 3 && !links[c].send_and_wait_consumed(k)) break;
            }
            if (c + 1 < 3) links[c].close();
        };
        std::thread t0(run, 0);
        std::thread t1(run, 1);
        run(2);
        t0.join();
        t1.join();
        CHECK(aborted.load());
    }
}

}  // namespace

int main() {
    test_microchunk_planner();
    test_stage_chunk_geometry();
    test_pipelink_concurrency_and_ordering();
    test_pipelink_abort_no_deadlock();
    if (g_fail != 0) {
        std::fprintf(stderr, "prefill_pipe_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_pipe_test: PASS\n");
    return 0;
}
