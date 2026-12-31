// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096);
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    // rewind at pos == 0 preserves admitted/planned prompt backing while still trimming
    // leftover KV from a longer earlier sequence when the incoming prompt is short
    CHECK(rewind_keep_positions(780008, 780008, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 780008);
    CHECK(rewind_keep_positions(641008, 641000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 641000);
    CHECK(rewind_keep_positions(780008, 256, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(rewind_keep_positions(32768, 700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 32768);
    CHECK(prompt_keep_positions(0, kHomeChunk, 779999, 771807) == 779999);
    CHECK(prompt_keep_positions(0, 641000, 0, 128) == 641128);
    CHECK(prompt_keep_positions(0, 100, 0, 0) == 100);
    CHECK(prompt_keep_positions(16384, kHomeChunk, 640000, 0) == 16384 + 640000);
    CHECK(prompt_keep_positions(-5, -10, -20, 128) == 128);
    CHECK(prompt_keep_positions(std::numeric_limits<int64_t>::max() - 10, 100, 0, 0) == std::numeric_limits<int64_t>::max());

    // Engram layer ordering: picture rows skip Engram completely (nothing staged or timed); text rows sort & filter by n_run
    {
        const std::vector<int> layers = {15, 1, -1, 25};
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/true).empty());
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/false) == (std::vector<size_t>{1, 0, 3}));
        CHECK(engram_layer_order(layers, 21, /*picture_rows=*/false) == (std::vector<size_t>{1, 0}));
        CHECK(engram_layer_order(layers, 10, /*picture_rows=*/false) == (std::vector<size_t>{1}));
        CHECK(engram_layer_order(layers, 1, /*picture_rows=*/false).empty());
        CHECK(engram_layer_order({}, 40, /*picture_rows=*/false).empty());
    }

    // Reopened chunk planning: cap at remaining tokens so short trailing chunks stay beside the warm VRAM tier
    {
        CHECK(plan_chunk_tokens(0, 10000, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 5904, 4096, true) == 5904);
        CHECK(plan_chunk_tokens(10000, 1808, 1808, false) == 1808);
        CHECK(plan_chunk_tokens(4500, 404, 404, false) == 404);
        CHECK(plan_chunk_tokens(4500, 34, 34, false) == 34);
        CHECK(plan_chunk_tokens(10000, 0, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(596, 4904, 4096, true) == 4904);
        CHECK(plan_chunk_tokens(596, 4096, 4096, false) == 4096);
        CHECK(plan_chunk_tokens(4500, 100, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 4096, true) == 4096);
        CHECK(plan_chunk_tokens(1000, 0, 4096, true) == 4096);
        // Concurrent between-windows chunks plan strictly for this chunk's n_tokens rather than remaining total_tokens
        CHECK(plan_chunk_tokens(0, 360000, kShortChunk, true, /*between=*/true) == kShortChunk);
        CHECK(plan_chunk_tokens(360000, 358976, kShortChunk, true, /*between=*/true) == kShortChunk);
        CHECK(plan_chunk_tokens(0, 360000, kGridChunk, true, /*between=*/true) == kGridChunk);
        CHECK(plan_chunk_tokens(360000, 512, 512, false, /*between=*/true) == 512);
        // Transitioning back to solo (between=false) restores full remaining-prompt planning
        CHECK(plan_chunk_tokens(kShortChunk, 350000, kHomeChunk, true, /*between=*/false) == 350000);
    }

    // Partial-lend sizing and between-chunk workspace retention policy
    {
        Dims stq = d;
        stq.stq_dq_bytes = 170ull << 20;
        stq.attn_fixed_bytes = 400ull << 20;
        stq.attn_token_bytes = 10272;
        const uint64_t lend_short = lend_bytes(stq, kShortChunk);
        const uint64_t lend_grid = lend_bytes(stq, kGridChunk);
        const uint64_t lend_full = lend_bytes(stq, 360000);
        CHECK(lend_short == chunk_bytes(stq, kShortChunk, kShortChunk) + kMargin + (256ull << 20));
        CHECK(lend_grid == chunk_bytes(stq, kGridChunk, kGridChunk) + kMargin + (256ull << 20));
        CHECK(lend_full == chunk_bytes(stq, kMaxChunk, 360000) + kMargin + (256ull << 20));
        // Concurrent kShortChunk lend saves > 4 GiB/card vs erroneously planning for total_tokens=360000
        CHECK(lend_short < lend_grid);
        CHECK(lend_full - lend_short > (4ull << 30));
        // Same holds for MMQ packs (where kMaxChunk also adds ahead_bytes)
        CHECK(lend_bytes(d, kShortChunk) < lend_bytes(d, kGridChunk));
        CHECK(lend_bytes(d, 360000) - lend_bytes(d, kShortChunk) > (4ull << 30));
        // Between-chunk workspace retention: keep when short_prompt or partial lend left live slots; close on lend_all
        CHECK(keep_between_workspace(/*short_prompt=*/true, /*any_tier_empty=*/false));
        CHECK(keep_between_workspace(/*short_prompt=*/true, /*any_tier_empty=*/true));
        CHECK(keep_between_workspace(/*short_prompt=*/false, /*any_tier_empty=*/false));
        CHECK(!keep_between_workspace(/*short_prompt=*/false, /*any_tier_empty=*/true));
    }

    // Mid-chunk stop state machine (run_chunks): distinguishes clean abort from error and never advances progress/history past last completed chunk
    {
        // 1) Mid-chunk stop on chunk 0: returns ok=true, stopped=true, zero progress, rolls back hist, calls abort & cancel_ahead
        std::vector<int32_t> hist = {1, 2, 3, 4};
        int last_progress = -1, aborts = 0, cancels = 0, chunks_started = 0;
        ChunkRunResult r1 = run_chunks(
            4096, 1024,
            [&](int off, int T) -> ChunkStatus {
                (void) off;
                ++chunks_started;
                const size_t before = hist.size();
                hist.insert(hist.end(), (size_t) T, 9);
                hist.resize(before);   // simulates HistRollback on mid-layer stop
                return ChunkStatus::Stopped;
            },
            [] { return false; },
            [&](int done) { last_progress = done; },
            [&] { ++aborts; },
            [&] { ++cancels; });
        CHECK(r1.ok && r1.stopped && chunks_started == 1 && last_progress == -1 && hist.size() == 4 && aborts == 1 &&
              cancels == 1);

        // 2) Mid-chunk stop on chunk 1 after chunk 0 committed: progress stays at 1024, hist keeps chunk 0 only
        last_progress = -1; aborts = 0; cancels = 0; chunks_started = 0;
        ChunkRunResult r2 = run_chunks(
            4096, 1024,
            [&](int off, int T) -> ChunkStatus {
                ++chunks_started;
                if (off == 0) {
                    hist.insert(hist.end(), (size_t) T, 7);
                    return ChunkStatus::Done;
                }
                const size_t before = hist.size();
                hist.insert(hist.end(), (size_t) T, 8);
                hist.resize(before);
                return ChunkStatus::Stopped;
            },
            [] { return false; },
            [&](int done) { last_progress = done; },
            [&] { ++aborts; },
            [&] { ++cancels; });
        CHECK(r2.ok && r2.stopped && chunks_started == 2 && last_progress == 1024 && hist.size() == 1028 &&
              aborts == 1 && cancels == 1);

        // 3) Already stopped before chunk 0: zero chunks run, cancel_ahead runs, on_abort not needed
        last_progress = -1; aborts = 0; cancels = 0; chunks_started = 0;
        ChunkRunResult r3 = run_chunks(
            2048, 1024,
            [&](int, int) -> ChunkStatus { ++chunks_started; return ChunkStatus::Done; },
            [] { return true; },
            [&](int done) { last_progress = done; },
            [&] { ++aborts; },
            [&] { ++cancels; });
        CHECK(r3.ok && r3.stopped && chunks_started == 0 && last_progress == -1 && aborts == 0 && cancels == 1);

        // 4) Stop trips right after chunk 0 finishes: commits chunk 0, skips chunk 1, no on_abort
        bool stop_now = false;
        last_progress = -1; aborts = 0; cancels = 0; chunks_started = 0;
        ChunkRunResult r4 = run_chunks(
            2048, 1024,
            [&](int, int) -> ChunkStatus { ++chunks_started; stop_now = true; return ChunkStatus::Done; },
            [&] { return stop_now; },
            [&](int done) { last_progress = done; },
            [&] { ++aborts; },
            [&] { ++cancels; });
        CHECK(r4.ok && r4.stopped && chunks_started == 1 && last_progress == 1024 && aborts == 0 && cancels == 1);

        // 5) Error in chunk: returns ok=false, stopped=false, drains abort & cancel_ahead, does not advance progress
        last_progress = -1; aborts = 0; cancels = 0; chunks_started = 0;
        ChunkRunResult r5 = run_chunks(
            2048, 1024,
            [&](int, int) -> ChunkStatus { ++chunks_started; return ChunkStatus::Error; },
            [] { return false; },
            [&](int done) { last_progress = done; },
            [&] { ++aborts; },
            [&] { ++cancels; });
        CHECK(!r5.ok && !r5.stopped && chunks_started == 1 && last_progress == -1 && aborts == 1 && cancels == 1);
    }

    // HeldPrompt registry: supports short_prompt and between_hold release, respects `except`, clears state before callback
    {
        HeldPrompt hp;
        int s1 = 1, s2 = 2;
        int released = 0;
        bool saw_cleared_in_cb = false;
        CHECK(!hp.release_if());
        hp.set(&s1, /*is_between_hold=*/true, [&] {
            ++released;
            saw_cleared_in_cb = (hp.owner == nullptr && !hp.between_hold);
        });
        CHECK(hp.owner == &s1 && hp.between_hold);
        CHECK(!hp.release_if(&s1) && released == 0 && hp.between_hold);
        hp.clear_if(&s2);
        CHECK(hp.owner == &s1 && hp.between_hold);
        CHECK(hp.release_if(&s2) && released == 1 && saw_cleared_in_cb && hp.owner == nullptr && !hp.between_hold);
        CHECK(!hp.release_if() && released == 1);
        hp.set(&s2, /*is_between_hold=*/false, [&] { ++released; });
        CHECK(!hp.between_hold);
        hp.clear_if(&s2);
        CHECK(hp.owner == nullptr && !hp.release_if() && released == 1);
    }

    // RunningGuard: mid-chunk stop poisons pos > 0 continuation and save until pos == 0, restore, or kv_trim(0)
    {
        RunningGuard rg;
        CHECK(rg.can_save() && rg.begin_pos(0) && rg.begin_pos(1024));
        rg.mark_invalid();
        CHECK(!rg.can_save());
        CHECK(!rg.begin_pos(1024) && !rg.begin_pos(1));
        rg.on_trim(512);   // partial trim keeps poisoned state
        CHECK(!rg.can_save() && !rg.begin_pos(512));
        rg.on_trim(0);     // full trim resets
        CHECK(rg.can_save() && rg.begin_pos(1024));
        rg.mark_invalid();
        rg.on_restore();   // checkpoint restore clears poisoned state
        CHECK(rg.can_save() && rg.begin_pos(4096));
        rg.mark_invalid();
        CHECK(rg.begin_pos(0) && rg.can_save() && rg.begin_pos(1024));   // pos == 0 resets
    }

    // Engram window hash: deterministic and sensitive to pos0, preceding history, and tokens
    {
        const std::vector<int32_t> h1 = {10, 20, 30, 40};
        const std::vector<int32_t> h2 = {10, 20, 31, 40};
        const int32_t tok1[3] = {5, 6, 7};
        const int32_t tok2[3] = {5, 6, 8};
        const uint64_t a = engram_window_hash(3, tok1, 3, 4, h1);
        CHECK(a == engram_window_hash(3, tok1, 3, 4, h1));
        CHECK(a != engram_window_hash(3, tok1, 3, 4, h2));
        CHECK(a != engram_window_hash(3, tok2, 3, 4, h1));
        CHECK(a != engram_window_hash(3, tok1, 3, 3, h1));
    }

    // STQ peer prefill load balancing: symmetric peer-heavy pulls largest-ne experts to main;
    // main-heavy hands smallest-ne RAM experts to peer; zero/invalid rates safely no-op.
    {
        const double link = 63.0e9, rows = 2.1e6;
        const uint64_t blob = 9500000ull;
        // 1) Peer holds 200 large experts, main has 0 VRAM / 80 RAM experts -> pulls largest-ne from peer
        std::vector<StqPeerItem> peer_heavy(200, {300, blob});
        for (size_t i = 0; i < 40; ++i) peer_heavy[i].rows = 800;
        std::vector<StqPeerItem> ram_light(80, {150, blob});
        const StqPeerSplit s1 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_heavy, ram_light);
        CHECK(s1.pull_from_peer > 0);
        CHECK(s1.give_from_ram == 0);
        // 2) Main holds 240 RAM experts, peer holds only 40 -> hands smallest-ne RAM experts to peer
        std::vector<StqPeerItem> peer_small(40, {180, blob});
        std::vector<StqPeerItem> ram_heavy(240, {220, blob});
        const StqPeerSplit s2 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s2.pull_from_peer == 0);
        CHECK(s2.give_from_ram > 0 && s2.give_from_ram < ram_heavy.size());
        // 3) Asymmetric weak peer (1/4 compute) receives fewer RAM experts than symmetric peer
        const StqPeerSplit s3 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, peer_small, ram_heavy);
        CHECK(s3.give_from_ram < s2.give_from_ram);
        // 4) Non-positive rates safely return 0 moves
        const StqPeerSplit s4 =
            plan_stq_peer_split(0.0, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s4.pull_from_peer == 0 && s4.give_from_ram == 0);
        // 5) Peer-side reduction: with VRAM-resident main + peer-heavy experts, pulls fewer than unreduced (P2P capped at [T])
        const StqPeerSplit s5_unred = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                          0.0, peer_heavy, {}, /*peer_reduce=*/false);
        const StqPeerSplit s5_red = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                        0.0, peer_heavy, {}, /*peer_reduce=*/true);
        CHECK(s5_red.pull_from_peer < s5_unred.pull_from_peer);
        // 6) Split-mode offload (empty peer_items, main-VRAM items with from_ram=false): offloads ~35-50% to idle partner
        std::vector<StqPeerItem> split_vram(384, {340, blob, /*from_ram=*/false});
        const StqPeerSplit s6 = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, {},
                                                    split_vram, /*peer_reduce=*/true);
        CHECK(s6.pull_from_peer == 0);
        CHECK(s6.give_from_ram > 100 && s6.give_from_ram < 250);
        // 7) Split-mode with weaker partner offloads fewer experts than symmetric partner
        const StqPeerSplit s7 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, {}, split_vram, /*peer_reduce=*/true);
        CHECK(s7.give_from_ram < s6.give_from_ram);
    }

    // STQ peer prefill reserve: covers at least the smallest chunk candidate's footprint + runtime slack + tier slack
    // across both uniform and mixed-rate v8 packs (issue #2622).
    {
        StqPeerDims sp;
        sp.n_embd = 5120;
        sp.n_ff = 1536;
        sp.max_tokens = kMaxChunk;
        sp.max_rows = (int64_t) kMaxChunk * 8;
        sp.max_blob_bytes = 10ull << 20;
        sp.fused_scratch_bytes = 2ull << 20;
        sp.fused_plan_bytes = 64;

        const uint64_t fp_min = stq_peer_footprint(sp, kStqPeerMinChunkRows);
        const uint64_t fp_max = stq_peer_footprint(sp, 2048);
        const uint64_t res = stq_peer_reserve_bytes(sp);
        CHECK(fp_min > (448ull << 20));   // the old flat 448 MiB constant was already smaller than footprint(512)
        CHECK(fp_max > fp_min);
        CHECK(res == fp_min + kStqPeerSlackBytes + kStqPeerTierSlackBytes);
        // After open_slots/allocator overhead up to kStqPeerTierSlackBytes, open()'s check still passes.
        CHECK(res - kStqPeerTierSlackBytes >= fp_min + kStqPeerSlackBytes);

        // Larger mixed-rate v8 blob grows the reserve by 2 * delta (double-buffered d_blob_[2]).
        StqPeerDims v8 = sp;
        v8.max_blob_bytes = 35ull << 20;
        CHECK(stq_peer_reserve_bytes(v8) - res == 2 * (v8.max_blob_bytes - sp.max_blob_bytes));

        // Optional peer-side reduction buffers grow footprint(with_acc=true) without changing the required reserve.
        const uint64_t fp_acc = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/true);
        const uint64_t acc_delta = (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 4 + 2 * (uint64_t) sp.max_rows * 4;
        CHECK(fp_acc == fp_min + acc_delta);
        CHECK(stq_peer_reserve_bytes(sp) == res);

        // FP16-only activation mode halves d_x_ and omits the FP32-only fused scratch/plan buffers.
        const uint64_t fp_f16 = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/false, /*fp16_x=*/true);
        const uint64_t f16_save =
            (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 2 + sp.fused_scratch_bytes + sp.fused_plan_bytes;
        CHECK(fp_min - fp_f16 == f16_save);

        // Tight peer VRAM geometry: 5120 x 2304, 16384-token chunk, 11 MiB max blob, with available peer VRAM slightly
        // below the FP32 512-row footprint + slack. Without fp16_x fallback open() declines; with allow_fp16_x=true it
        // opens at full 2048 chunk_rows without costing any peer decode slots.
        StqPeerDims ds = sp;
        ds.n_ff = 2304;
        ds.max_blob_bytes = 11ull << 20;
        const uint64_t avail_tight = 562ull << 20;
        const uint64_t ds_fp32_min = stq_peer_footprint(ds, kStqPeerMinChunkRows, false, false);
        CHECK(ds_fp32_min + kStqPeerSlackBytes > avail_tight);
        const StqPeerConfig no_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/false);
        CHECK(no_fb.chunk_rows == 0);
        const StqPeerConfig with_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(with_fb.chunk_rows == 2048);
        CHECK(!with_fb.with_acc);
        CHECK(with_fb.fp16_x);

        // When ample VRAM is free, FP32 d_x_ is still chosen (unchanged behavior).
        const StqPeerConfig ample = stq_peer_pick_config(ds, 1024ull << 20, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(ample.chunk_rows == 2048);
        CHECK(!ample.fp16_x);

        // With enable_reduce=true, keeps peer-side reduction via fp16_x when FP32+acc would spill over avail.
        const uint64_t fp_acc_f16 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/true);
        const uint64_t fp_acc_f32 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/false);
        CHECK(fp_acc_f16 < fp_acc_f32);
        const StqPeerConfig red_fb =
            stq_peer_pick_config(ds, fp_acc_f16 + kStqPeerSlackBytes, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(red_fb.chunk_rows == 512);
        CHECK(red_fb.with_acc);
        CHECK(red_fb.fp16_x);

        // Truly insufficient VRAM still declines cleanly.
        const StqPeerConfig oom = stq_peer_pick_config(ds, 128ull << 20, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(oom.chunk_rows == 0);

        // Invalid dimensions yield 0.
        StqPeerDims bad = sp;
        bad.max_tokens = 0;
        CHECK(stq_peer_footprint(bad, kStqPeerMinChunkRows) == 0);
        CHECK(stq_peer_reserve_bytes(bad) == 0);
        CHECK(stq_peer_pick_config(bad, 1024ull << 20, true, true).chunk_rows == 0);
    }

    // short_chunk and stq_peer_prefer_f16_x (split offload starvation guard)
    {
        Dims mmq = d;
        mmq.stq_dq_bytes = 0;
        Dims stq = d;
        stq.stq_dq_bytes = 167ull << 20;
        CHECK(short_chunk(mmq) == kShortChunk);
        CHECK(short_chunk(stq) == kStqShortChunk);
        CHECK(short_prompt_limit(mmq) == kShortPrompt);
        CHECK(short_prompt_limit(stq) == kStqShortChunk);

        const uint64_t x_f16_1024 = 1024ull * 5120ull * 2ull;   // 10 MiB
        // Split mode (peer_list empty, fused_peer_bytes == 0) with small RAM experts must NOT set peer_f16_ok
        // so small RAM experts (<= kStqPeerFusedRows) offload to the idle partner GPU.
        CHECK(!stq_peer_prefer_f16_x(/*fp16_x_only=*/false, 0, 100ull << 20, x_f16_1024));
        // Split mode with no small RAM experts (e.g. long chunk T=8192) still unlocks half-size FP16 x_copy.
        CHECK(stq_peer_prefer_f16_x(/*fp16_x_only=*/false, 0, 0, x_f16_1024));
        // Peer mode with tiny fused peer experts and no small RAM experts unlocks FP16 x_copy.
        CHECK(stq_peer_prefer_f16_x(/*fp16_x_only=*/false, 4ull << 20, 0, x_f16_1024));
        // Peer mode with large fused peer bytes keeps FP32 x_copy.
        CHECK(!stq_peer_prefer_f16_x(/*fp16_x_only=*/false, 8ull << 20, 0, x_f16_1024));
        // Tight peer VRAM (fp16_x_only=true) always requires FP16 x_copy.
        CHECK(stq_peer_prefer_f16_x(/*fp16_x_only=*/true, 0, 100ull << 20, x_f16_1024));

        // Verify plan_stq_peer_split offloads ~half of small RAM experts when peer_f16_ok == false.
        std::vector<StqPeerItem> small_ram(100, StqPeerItem{16, 14ull << 20, true});
        const StqPeerSplit split = plan_stq_peer_split(25e9, 25e9, 4e5, 4e5, 1024, 5120, kStqPeerFusedRows,
                                                       /*peer_f16_ok=*/false, 0.0, 0.0, {}, small_ram,
                                                       /*peer_reduce=*/true);
        CHECK(split.give_from_ram >= 40 && split.give_from_ram <= 60);

        // Pure STQ/EXL3 packs (all_stq == true) drop unused R-row MMQ xq1_/xq2_/gu_ sizing;
        // mixed packs (all_stq == false) keep full R-row MMQ staging bytes.
        Dims ds_mixed = stq;
        ds_mixed.n_used = 8;
        ds_mixed.n_ff_exp = 2048;
        ds_mixed.n_shared = 1;
        ds_mixed.all_stq = false;
        Dims ds_pure = ds_mixed;
        ds_pure.all_stq = true;
        CHECK(stq_gu_bytes(ds_pure) == kStqMinGuBytes);
        const uint64_t fb_mixed = fixed_bytes(ds_mixed, kShortPrompt);
        const uint64_t fb_pure = fixed_bytes(ds_pure, kShortPrompt);
        CHECK(fb_mixed > fb_pure);
        CHECK(fb_mixed - fb_pure == ((98ull + 192ull) << 20));   // 98 MiB xq1/xq2 + 192 MiB gu_ reclaimed
        // Wider shared experts scale stq_gu_bytes above the 64 MiB floor.
        Dims ds_wide = ds_pure;
        ds_wide.n_ff_exp = 2304;
        ds_wide.n_shared = 4;
        CHECK(stq_gu_bytes(ds_wide) == (uint64_t) kShortChunk * (uint64_t) (2304 * 4) * 8ull);
        CHECK(stq_gu_bytes(ds_wide) > kStqMinGuBytes);
        // Standard 2304-wide pure STQ pack reclaims 224 MiB of gu_ vs 288 MiB R-row sizing.
        Dims ds_2304 = ds_pure;
        ds_2304.n_ff_exp = 2304;
        ds_2304.n_shared = 1;
        CHECK(stq_gu_bytes(ds_2304) == kStqMinGuBytes);
        CHECK(stq_gu_bytes(ds_2304, kStqShortChunk) == kStqShortMinGuBytes);
        Dims ds_2304_mixed = ds_2304;
        ds_2304_mixed.all_stq = false;
        CHECK(fixed_bytes(ds_2304_mixed, kShortPrompt) - fixed_bytes(ds_2304, kShortPrompt) > (300ull << 20));
        // Compact attn_fixed_for_chunk: unchanged at >= 1024; scales sub-chunk buffers and indexer budget at <= 512.
        const uint64_t attn_full = 522095696ull;   // ~497.9 MiB Fp8 attn_batch_fixed_bytes(1024)
        CHECK(attn_fixed_for_chunk(0, 512) == 0);
        CHECK(attn_fixed_for_chunk(attn_full, 1024) == attn_full);
        CHECK(attn_fixed_for_chunk(attn_full, 2048) == attn_full);
        const uint64_t attn_512 = attn_fixed_for_chunk(attn_full, 512);
        const uint64_t attn_256 = attn_fixed_for_chunk(attn_full, 256);
        CHECK(attn_512 < attn_full - (280ull << 20));
        CHECK(attn_256 < attn_512);
        // Verify compact standing short_chunk (512) reclaims > 900 MiB vs prior 2048-token standing workspace.
        Dims ds_real = ds_2304;
        ds_real.n_expert = 384;
        ds_real.expert_blob_bytes = 14ull << 20;
        ds_real.attn_fixed_bytes = attn_full;
        ds_real.attn_token_bytes = 10268;
        ds_real.engram_row_bytes = 2048;
        ds_real.stq_dq_bytes = 2ull * (3ull * 5120ull * 2304ull * 2ull) + kStqCublasWorkspace;
        const uint64_t ws_2048 = workspace_bytes(ds_real, kShortPrompt);
        const uint64_t ws_512 = workspace_bytes(ds_real, short_chunk(ds_real));
        CHECK(ws_2048 - ws_512 > (940ull << 20));
        CHECK(ws_512 < (650ull << 20));
    }

    // Concurrent STQ chunk sizing, anti-halving floor, workspace reuse, and split StqPeerPrefill headroom
    {
        Dims mmq = d;
        mmq.stq_dq_bytes = 0;
        Dims stq = d;
        stq.n_used = 8;
        stq.n_expert = 384;
        stq.n_ff_exp = 2304;
        stq.n_shared = 1;
        stq.expert_blob_bytes = 15ull << 20;
        stq.attn_fixed_bytes = 524ull << 20;
        stq.attn_token_bytes = 10268;
        stq.stq_dq_bytes = 2ull * (3ull * 5120ull * 2304ull * 2ull) + (32ull << 20);
        stq.all_stq = true;

        // target_chunk picks the smallest power of two holding tokens in [kMinChunk, kMaxChunk]
        CHECK(target_chunk(1) == kMinChunk);
        CHECK(target_chunk(256) == 256);
        CHECK(target_chunk(257) == 512);
        CHECK(target_chunk(1024) == 1024);
        CHECK(target_chunk(1500) == 2048);
        CHECK(target_chunk(2048) == 2048);
        CHECK(target_chunk(2800) == 4096);
        CHECK(target_chunk(4096) == 4096);
        CHECK(target_chunk(8192) == 8192);
        CHECK(target_chunk(50000) == kMaxChunk);

        // Concurrent chunk size: 4096 for STQ with bounded lending when no decoders are active (while keeping
        // compact resting short_chunk=512); falls back to short_chunk without bounded lending, and MMQ stays at 1024.
        CHECK(short_chunk(stq) == kStqShortChunk);
        CHECK(concurrent_chunk(stq, /*can_bounded_lend=*/true) == kGridChunk);
        CHECK(concurrent_chunk(stq, /*can_bounded_lend=*/true, /*active_decoders=*/0) == kGridChunk);
        CHECK(concurrent_chunk(stq, /*can_bounded_lend=*/true, /*active_decoders=*/0, /*ema_tok_per_s=*/700.0) ==
              kGridChunk);
        CHECK(concurrent_chunk(stq, /*can_bounded_lend=*/false) == kStqShortChunk);
        CHECK(concurrent_chunk(mmq, /*can_bounded_lend=*/true) == kShortChunk);
        CHECK(concurrent_chunk(mmq, /*can_bounded_lend=*/false) == kShortChunk);

        // Concurrency-aware scaling: cold defaults before EMA warms (1-2 decoders -> 1024, 3+ -> 512),
        // adaptive EMA time-budget clamping in [512, base_cap] once warmed (900ms low / 600ms high).
        CHECK(concurrent_chunk(stq, true, 1) == 1024);
        CHECK(concurrent_chunk(stq, true, 2) == 1024);
        CHECK(concurrent_chunk(stq, true, 3) == 512);
        CHECK(concurrent_chunk(stq, true, 6) == 512);
        CHECK(concurrent_chunk(mmq, true, 1) == kShortChunk);
        CHECK(concurrent_chunk(mmq, true, 6) == 512);
        // Slower prefill rate (~900 tok/s): targets <= 900ms (1-2 dec -> 768) / <= 600ms (3+ dec -> 512), quantized to 256.
        CHECK(concurrent_chunk(stq, true, 1, 900.0) == 768);
        CHECK(concurrent_chunk(stq, true, 2, 900.0) == 768);
        CHECK(concurrent_chunk(stq, true, 3, 900.0) == 512);
        CHECK(concurrent_chunk(stq, true, 6, 900.0) == 512);
        // MoE weight-sweep floor guard: repeated 512-token slices at ~578ms (~886 tok/s) stay at 512 (never collapsing
        // to 256), short <512 tails do not depress the EMA, and faster throughput scales smoothly to 1024+.
        {
            basalt::model::PrefillSlicePacer pacer;
            for (int i = 0; i < 8; ++i) {
                pacer.observe(512, 578.0);
                CHECK(concurrent_chunk(stq, true, 3, pacer.ema_tok_per_s) == kStqShortChunk);
                CHECK(concurrent_chunk(stq, true, 6, pacer.ema_tok_per_s) == kStqShortChunk);
                CHECK(concurrent_chunk(stq, true, 1, pacer.ema_tok_per_s) == 768);
            }
            const double steady_ema = pacer.ema_tok_per_s;
            pacer.observe(256, 587.0);   // low-amortization short tail (< kMinEmaSampleTokens) must be ignored
            CHECK(pacer.ema_tok_per_s == steady_ema);
            // Mid-range throughput (~1200 tok/s) does not trap 1-2 decoders at 512; scales to 1024.
            CHECK(concurrent_chunk(stq, true, 1, 1200.0) == 1024);
            // Faster throughput scales smoothly to 1024+ for both low and high concurrency.
            for (int i = 0; i < 16; ++i) pacer.observe(1024, 512.0);   // 2000 tok/s
            CHECK(concurrent_chunk(stq, true, 1, pacer.ema_tok_per_s) >= 1536);
            CHECK(concurrent_chunk(stq, true, 3, pacer.ema_tok_per_s) >= 1024);
        }
        // Very slow rate clamps at kMinConcurrentSlice (512 == kStqShortChunk) rather than fragmenting smaller.
        CHECK(basalt::model::kMinConcurrentSlice == kStqShortChunk);
        CHECK(concurrent_chunk(stq, true, 1, 200.0) == basalt::model::kMinConcurrentSlice);
        CHECK(concurrent_chunk(stq, true, 6, 200.0) == basalt::model::kMinConcurrentSlice);
        // Faster prefill rate (~2500-2600 tok/s) takes larger slices within the latency budget.
        CHECK(concurrent_chunk(stq, true, 1, 2500.0) == 2048);
        CHECK(concurrent_chunk(stq, true, 3, 2500.0) == 1280);
        CHECK(concurrent_chunk(stq, true, 3, 2600.0) == 1536);
        // Very fast rate clamps cleanly at base_cap (kGridChunk = 4096).
        CHECK(concurrent_chunk(stq, true, 1, 8000.0) == kGridChunk);
        CHECK(concurrent_chunk(stq, true, 6, 15000.0) == kGridChunk);
        // Non-finite or non-positive EMA falls back to cold defaults.
        CHECK(concurrent_chunk(stq, true, 2, -100.0) == 1024);
        CHECK(concurrent_chunk(stq, true, 4, std::numeric_limits<double>::quiet_NaN()) == 512);

        // Short cached-prefix decode-window fallback threshold (no VRAM tier lend): <= 256 on STQ, <= 48 on MMQ.
        CHECK(kStqStepTailTokens == 256);
        CHECK(kStepTailTokens == 48);
        CHECK(step_tail_tokens(stq) == 256);
        CHECK(step_tail_tokens(mmq) == 48);
        CHECK(!use_step_tail_no_lend(stq, 0));
        CHECK(!use_step_tail_no_lend(stq, -1));
        CHECK(use_step_tail_no_lend(stq, 1));
        CHECK(use_step_tail_no_lend(stq, 128));
        CHECK(use_step_tail_no_lend(stq, 129));
        CHECK(use_step_tail_no_lend(stq, 200));
        CHECK(use_step_tail_no_lend(stq, 256));
        CHECK(!use_step_tail_no_lend(stq, 257));
        CHECK(!use_step_tail_no_lend(stq, 512));
        CHECK(!use_step_tail_no_lend(mmq, 0));
        CHECK(use_step_tail_no_lend(mmq, 1));
        CHECK(use_step_tail_no_lend(mmq, 48));
        CHECK(!use_step_tail_no_lend(mmq, 49));
        CHECK(!use_step_tail_no_lend(mmq, 128));

        // Anti-halving floor: prevents silent halving above short_prompt_limit (512) on STQ when bounded lend is on;
        // keeps MMQ capped at kShortChunk (1024) so 1025..2048-token MMQ prompts stay on the standing 1024 workspace.
        CHECK(min_prefill_chunk(stq, 400, true) == 512);
        CHECK(min_prefill_chunk(stq, 512, true) == 512);
        CHECK(min_prefill_chunk(stq, 800, true) == 1024);
        CHECK(min_prefill_chunk(stq, 1500, true) == 2048);
        CHECK(min_prefill_chunk(stq, 2048, true) == 2048);
        CHECK(min_prefill_chunk(stq, 2800, true) == 4096);
        CHECK(min_prefill_chunk(stq, 4096, true) == 4096);
        CHECK(min_prefill_chunk(stq, 8192, true) == kGridChunk);
        CHECK(min_prefill_chunk(stq, 30000, true) == kGridChunk);
        CHECK(min_prefill_chunk(stq, 4096, false) == kMinChunk);
        CHECK(min_prefill_chunk(mmq, 500, true) == 512);
        CHECK(min_prefill_chunk(mmq, 1500, true) == kShortChunk);
        CHECK(min_prefill_chunk(mmq, 2048, true) == kShortChunk);
        CHECK(min_prefill_chunk(mmq, 4096, true) == kShortChunk);
        CHECK(min_prefill_chunk(mmq, 4096, false) == kMinChunk);

        // Tight free VRAM (fits 1024 + 512 MiB floor, ~200 MiB short of 2048 + 512 MiB):
        // without min_prefill_chunk it silently halved to 1024; with min_prefill_chunk it refuses so partial lend runs.
        const uint64_t floor_512 = 512ull << 20;
        const uint64_t tight_free = workspace_bytes(stq, 2048) + floor_512 - (200ull << 20);
        CHECK(plan_chunk(stq, tight_free, floor_512, 2048).chunk == 1024);
        CHECK(plan_chunk(stq, tight_free, floor_512, 2048, kMaxChunk, min_prefill_chunk(stq, 2048, true)).chunk == 0);
        // Same for a 2800-token prompt against kMargin: refuses instead of silently halving to 256/512/1024.
        const uint64_t mid_free = workspace_bytes(stq, 1024) + kMargin + (64ull << 20);
        CHECK(plan_chunk(stq, mid_free, kMargin, 2800).chunk == 1024);
        CHECK(plan_chunk(stq, mid_free, kMargin, 2800, kMaxChunk, min_prefill_chunk(stq, 2800, true)).chunk == 0);

        // Workspace reuse:
        // - Solo workspaces (!short_prompt && !between_hold) always reuse so multi-chunk solo reads never thrash.
        CHECK(reuse_prompt_workspace(stq, 8192, 30000, /*short_prompt=*/false, /*between_hold=*/false, /*between=*/false));
        CHECK(reuse_prompt_workspace(stq, 4096, 30000, /*short_prompt=*/false, /*between_hold=*/false, /*between=*/false));
        // - between_hold stays open across consecutive between chunks (even on tight-VRAM fallback cap=1024) and
        //   trailing <= short_prompt_limit chunks (never leaking lent tier segments into short_prompt).
        CHECK(reuse_prompt_workspace(stq, 4096, 4096, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/true));
        CHECK(reuse_prompt_workspace(stq, 1024, 4096, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/true));
        CHECK(reuse_prompt_workspace(stq, 1024, 4096, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/true, /*planned_chunk=*/4096));
        CHECK(!reuse_prompt_workspace(stq, 1024, 4096, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/true, /*planned_chunk=*/1024));
        CHECK(!reuse_prompt_workspace(stq, 4096, 8192, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/true, /*planned_chunk=*/4096));
        // Tight-VRAM fallback planned at target_chunk(4352)=8192 does not thrash across 256-tok ramp steps up to 8192.
        CHECK(reuse_prompt_workspace(stq, 4096, 4608, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/true, /*planned_chunk=*/8192));
        CHECK(reuse_prompt_workspace(stq, 4096, 8192, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/true, /*planned_chunk=*/8192));
        // Multi-wave solo prefill_batch with planned_chunk grows cleanly from 4096 -> 8192 without clamping.
        CHECK(!reuse_prompt_workspace(stq, 4096, 7000, /*short_prompt=*/false, /*between_hold=*/false, /*between=*/false, /*planned_chunk=*/4096));
        CHECK(reuse_prompt_workspace(stq, 4096, 7000, /*short_prompt=*/false, /*between_hold=*/false, /*between=*/false, /*planned_chunk=*/8192));
        // concurrent_max_chunk: only STQ + bounded_lend expands to kHomeChunk (8192); MMQ and !bounded_lend stay capped.
        CHECK(concurrent_max_chunk(stq, true) == kHomeChunk);
        CHECK(concurrent_max_chunk(stq, false) == kStqShortChunk);
        CHECK(concurrent_max_chunk(mmq, true) == kShortChunk);
        CHECK(concurrent_max_chunk(mmq, false) == kShortChunk);
        // reuse_batch_workspace: default (grow=false) preserves exact baseline guard; grow=true grows undersized solo
        // workspaces (planned_chunk=0 or smaller), avoids tight-VRAM thrashing on repeated solo/between_hold batches
        // when planned_chunk already reached target_cap, and grows cold between_hold 1024->4096->8192.
        CHECK(!reuse_batch_workspace(stq, 1024, 4096, false, false, false, true, 0, false));
        CHECK(reuse_batch_workspace(stq, 4096, 8192, false, false, false, true, 0, false));
        CHECK(!reuse_batch_workspace(stq, 1024, 8192, false, false, false, true, 0, true));
        CHECK(!reuse_batch_workspace(stq, 1024, 8192, false, false, false, true, 1024, true));
        CHECK(reuse_batch_workspace(stq, 4096, 8192, false, false, false, true, 8192, true));
        CHECK(!reuse_batch_workspace(stq, 1024, 4096, false, true, true, true, 1024, true));
        CHECK(!reuse_batch_workspace(stq, 4096, 8192, false, true, true, true, 4096, true));
        CHECK(reuse_batch_workspace(stq, 4096, 4608, false, true, true, true, 8192, true));
        CHECK(reuse_batch_workspace(mmq, 1024, 4096, false, false, false, true, 0, true));
        CHECK(reuse_prompt_workspace(stq, 4096, 512, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/false));
        CHECK(reuse_prompt_workspace(stq, 1024, 400, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/false));
        // - between_hold drops only when transitioning back to solo (!between && plan_tokens > short_prompt_limit) for a wider chunk.
        CHECK(!reuse_prompt_workspace(stq, 1024, 1500, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/false));
        CHECK(!reuse_prompt_workspace(stq, 4096, 8192, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/false));
        CHECK(!reuse_prompt_workspace(stq, 4096, 30000, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/false));
        CHECK(reuse_prompt_workspace(stq, 4096, 3200, /*short_prompt=*/false, /*between_hold=*/true, /*between=*/false));
        // - short_prompt: STQ keeps standing 512 workspace for <= 512 and drops for > 512; MMQ stays at 1024 for <= 2048.
        CHECK(reuse_prompt_workspace(stq, 512, 400, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(reuse_prompt_workspace(stq, 512, 512, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(!reuse_prompt_workspace(stq, 256, 400, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(!reuse_prompt_workspace(stq, 512, 600, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(!reuse_prompt_workspace(stq, 512, 1500, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(reuse_prompt_workspace(mmq, 1024, 1500, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(reuse_prompt_workspace(mmq, 1024, 2048, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(!reuse_prompt_workspace(mmq, 512, 1500, /*short_prompt=*/true, /*between_hold=*/false, /*between=*/false));
        CHECK(!reuse_prompt_workspace(stq, 0, 512, /*short_prompt=*/false, /*between_hold=*/false, /*between=*/false));

        // Split StqPeerPrefill headroom + lend_bytes(split_peer=true): leaves every card with enough free VRAM after
        // workspace allocation to open StqPeerPrefill at full active+reduce + FP32 + 2048 chunk_rows AND keep shares
        // open across pause_between_chunks() across vram-reserve-mib = 0, 512, 2048 MiB.
        CHECK(split_stq_peer_headroom(mmq, 4096) == 0);
        CHECK(split_stq_peer_headroom(stq, 0) == 0);
        // Verify exact match with exl3_expert_scratch_bytes(kStqPeerFusedRows=24, 5120, 2304) using kExl3Had=128:
        // split(48, 5120) = 2*491520 + 7680 = 990720; gu = 442368; split(24, 2304) = 2*110592 + 1792 = 222976; out = 491520.
        {
            const uint64_t exact_fused_scr = 990720ull + 442368ull + 222976ull + 491520ull;
            StqPeerDims sp_ref;
            sp_ref.n_embd = stq.n_embd;
            sp_ref.n_ff = stq.n_ff_exp;
            sp_ref.max_tokens = 4096;
            sp_ref.max_rows = 4096ll * stq.n_used;
            sp_ref.max_blob_bytes = stq.expert_blob_bytes;
            sp_ref.fused_scratch_bytes = exact_fused_scr;
            sp_ref.fused_plan_bytes = 64;
            CHECK(split_stq_peer_headroom(stq, 4096) ==
                  kSplitShareHeadroom + stq_peer_footprint(sp_ref, 2048, /*with_acc=*/true, /*fp16_x=*/false) +
                      kStqPeerSlackBytes);
        }
        for (int T : {2048, 2800, 4096, 8192, 16384}) {
            const int cap = target_chunk(T);
            const uint64_t peer_hr = split_stq_peer_headroom(stq, std::min(cap, T));
            const uint64_t lb_single = lend_bytes(stq, T, /*split_peer=*/false);
            const uint64_t lb_split = lend_bytes(stq, T, /*split_peer=*/true);
            CHECK(peer_hr > kSplitShareHeadroom + kStqPeerSlackBytes);
            CHECK(lb_split >= lb_single);
            for (uint64_t floor_b : {0ull, 512ull << 20, 2048ull << 20}) {
                // ExpertTier::lend(lb_split) guarantees free_b >= lb_split + floor_b before make_prefill_fit
                const uint64_t free_after_lend = lb_split + floor_b;
                const uint64_t margin = std::max(kMargin, floor_b);
                CHECK(plan_chunk(stq, free_after_lend, margin, T, kMaxChunk, cap).chunk == cap);
                const uint64_t free_after_ws = free_after_lend - workspace_bytes(stq, cap);
                CHECK(free_after_ws >= margin);
                // Partner StqPeerPrefill::open() sees avail = free_after_ws - (floor_b + kSplitShareHeadroom)
                const uint64_t peer_reserve = floor_b + kSplitShareHeadroom;
                CHECK(free_after_ws > peer_reserve);
                const uint64_t avail = free_after_ws - peer_reserve;
                StqPeerDims sp;
                sp.n_embd = stq.n_embd;
                sp.n_ff = stq.n_ff_exp;
                sp.max_tokens = std::min(cap, T);
                sp.max_rows = (int64_t) sp.max_tokens * stq.n_used;
                sp.max_blob_bytes = stq.expert_blob_bytes;
                sp.fused_scratch_bytes = 3ull << 20;
                sp.fused_plan_bytes = 64;
                const StqPeerConfig cfg = stq_peer_pick_config(sp, avail, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
                CHECK(cfg.chunk_rows == 2048 && cfg.with_acc && !cfg.fp16_x);
                // After StqPeerPrefill allocates its footprint, pause_between_chunks() keeps shares open
                const uint64_t fp = stq_peer_footprint(sp, cfg.chunk_rows, cfg.with_acc, cfg.fp16_x);
                CHECK(free_after_ws - fp >= floor_b + kSplitShareHeadroom);
            }
        }
    }

    // One split card can still have a peer. A single STQ layer rules out the whole mixed pack.
    CHECK(adaptive_cpu_allowed(1, false, false, false, 0));
    CHECK(adaptive_cpu_allowed(1, false, false, false, 2));
    CHECK(!adaptive_cpu_allowed(1, true, false, false, 2));
    CHECK(!adaptive_cpu_allowed(1, false, true, false, 2));
    CHECK(!adaptive_cpu_allowed(2, false, false, false, 2));
    CHECK(!adaptive_cpu_allowed(1, false, false, true, 2));
    CHECK(!adaptive_cpu_allowed(1, false, false, false, 1));

    // CPU+GPU prefill pricing
    {
        CpuPrefillRates r;
        r.link0 = 56e9;
        r.rows0 = 2.5e6;
        r.batch_base_s = 60e-6;
        r.batch_row_s = 12e-6;
        r.quant_tok_s = 0.2e-6;
        r.max_t = 8;

        const double blob = 8.0e6;
        const double row_b = 5120.0 * 4.0;

        // 1. PCIe-bound routed chunk (T=1024, 159 RAM experts sorted ascending by row count): CPU takes a meaningful share.
        std::vector<CpuExpertRows> ram_short(159);
        for (int i = 0; i < 159; ++i) ram_short[(size_t) i] = {4 + i / 6, 4};
        const int take_short = cpu_prefill_take(r, ram_short, /*main_rows=*/4000, /*main_bytes=*/0.0, blob,
                                                row_b, row_b, /*max_cpu_rows=*/12288, false);
        CHECK(take_short >= 30 && take_short <= 100);

        // 2. Larger routed chunk (T=4096, more rows per expert): CPU takes fewer experts than T=1024.
        std::vector<CpuExpertRows> ram_4k(159);
        for (int i = 0; i < 159; ++i) ram_4k[(size_t) i] = {20 + i / 2, 20};
        const int take_4k = cpu_prefill_take(r, ram_4k, /*main_rows=*/15000, /*main_bytes=*/0.0, blob,
                                             row_b, row_b, /*max_cpu_rows=*/12288, false);
        CHECK(take_4k >= 10 && take_4k < take_short);

        // 3. Very slow CPU yields 0 (never stalls GPU).
        CpuPrefillRates slow = r;
        slow.batch_base_s = 50e-3;
        CHECK(cpu_prefill_take(slow, ram_short, 4000, 0.0, blob, row_b, row_b, 12288) == 0);

        // 4. Hard max_cpu_rows cap is strictly respected.
        const int take_cap = cpu_prefill_take(r, ram_short, 4000, 0.0, blob, row_b, row_b, /*max_cpu_rows=*/30);
        int64_t sum_cap = 0;
        for (int i = 0; i < take_cap; ++i) sum_cap += ram_short[(size_t) i].pairs;
        CHECK(sum_cap <= 30 && take_cap > 0);

        // 5. keep_one_gpu prevents taking all experts when every used expert is in RAM.
        std::vector<CpuExpertRows> all_ram(4, {1, 1});
        CHECK(cpu_prefill_take(r, all_ram, 0, 0.0, blob, row_b, row_b, 12288, /*keep_one_gpu=*/true) <= 3);
        std::vector<CpuExpertRows> single_ram(1, {1, 1});
        CHECK(cpu_prefill_take(r, single_ram, 0, 0.0, blob, row_b, row_b, 12288, /*keep_one_gpu=*/true) == 0);

        // 6. Serialized return H2D prevents offloading when GPU is compute-bound and return bytes exceed saved GPU compute.
        CpuPrefillRates fast_gpu = r;
        fast_gpu.rows0 = 1.0e7;
        std::vector<CpuExpertRows> ram_heavy(10, {500, 400});
        CHECK(cpu_prefill_take(fast_gpu, ram_heavy, /*main_rows=*/200000, /*main_bytes=*/0.0, blob,
                               row_b, row_b * 16.0, 12288) == 0);

        // With expensive input quantization the second expert fits only if it reuses the first token.
        CpuPrefillRates shared = r;
        shared.quant_tok_s = 85e-6;
        shared.batch_base_s = 10e-6;
        CHECK(cpu_prefill_take(shared, {{1, 1}, {1, 0}}, 1, 0, blob, row_b, row_b, 2) == 2);
        CHECK(cpu_prefill_take(shared, {{1, 1}, {1, 1}}, 1, 0, blob, row_b, row_b, 2) == 1);

        // 7. Compute-bound large chunk (PCIe bytes already hidden behind GPU compute): heavy experts return 0 even
        // with small_rows enabled, while cold small-row RAM experts offload up to half of t_gpu and stop before heavy ones.
        std::vector<CpuExpertRows> ram_8k(149, {120, 40});
        CHECK(cpu_prefill_take(r, ram_8k, /*main_rows=*/28400, /*main_bytes=*/0.0, /*blob=*/3.5e6,
                               row_b, row_b, 12288, false, /*small_rows=*/8) == 0);
        std::vector<CpuExpertRows> ram_8k_mixed;
        for (int i = 0; i < 20; ++i) ram_8k_mixed.push_back({3, 3});
        for (int i = 0; i < 80; ++i) ram_8k_mixed.push_back({120, 40});
        CHECK(cpu_prefill_take(r, ram_8k_mixed, /*main_rows=*/40000, /*main_bytes=*/0.0, blob,
                               row_b, row_b, 12288, false, /*small_rows=*/0) == 0);
        CHECK(cpu_prefill_take(r, ram_8k_mixed, /*main_rows=*/40000, /*main_bytes=*/0.0, blob,
                               row_b, row_b, 12288, false, /*small_rows=*/8) == 20);
        CHECK(cpu_prefill_take(slow, ram_8k_mixed, /*main_rows=*/40000, /*main_bytes=*/0.0, blob,
                               row_b, row_b, 12288, false, /*small_rows=*/8) == 0);

        // 8. Invalid rates return 0 cleanly.
        CpuPrefillRates bad{};
        CHECK(cpu_prefill_take(bad, ram_short, 4000, 0.0, blob, row_b, row_b, 12288) == 0);
    }

    // Shared short-prompt workspace reuse, AttnBatch cacheability boundaries, and HeldPrompt detach semantics.
    {
        // MMQ default (kShortChunk = 1024):
        CHECK(short_prefill_reusable(true, kShortChunk, 256));
        CHECK(short_prefill_reusable(true, kShortChunk, kShortChunk));
        // Prompts in (kShortChunk, kShortPrompt] chunk at kShortChunk and reuse the standing kShortChunk workspace.
        CHECK(short_prefill_reusable(true, kShortChunk, 1536));
        CHECK(short_prefill_reusable(true, kShortChunk, kShortPrompt));
        // A shrunk cached workspace reuses for smaller prompts and reallocates when a larger short chunk arrives.
        CHECK(short_prefill_reusable(true, 512, 256));
        CHECK(short_prefill_reusable(true, 512, 512));
        CHECK(!short_prefill_reusable(true, 512, 1024));
        CHECK(!short_prefill_reusable(true, 512, kShortPrompt));
        // STQ compact short chunk (kStqShortChunk = 512):
        CHECK(short_prefill_reusable(true, kStqShortChunk, 256, kStqShortChunk));
        CHECK(short_prefill_reusable(true, kStqShortChunk, kStqShortChunk, kStqShortChunk));
        CHECK(!short_prefill_reusable(true, 256, 384, kStqShortChunk));
        CHECK(!short_prefill_reusable(true, kStqShortChunk, 256, 0));
        // Long prompts and empty/zero states never reuse.
        CHECK(!short_prefill_reusable(false, kShortChunk, 512));
        CHECK(!short_prefill_reusable(true, 0, 256));
        CHECK(!short_prefill_reusable(true, kShortChunk, 0));

        CHECK(!attn_batch_cacheable(0));
        CHECK(!attn_batch_cacheable(-1));
        CHECK(attn_batch_cacheable(256));
        CHECK(attn_batch_cacheable(kShortChunk));
        CHECK(!attn_batch_cacheable(kShortChunk + 1));
        CHECK(!attn_batch_cacheable(kMaxChunk));
        // STQ cacheability caps at kStqShortChunk (512):
        CHECK(attn_batch_cacheable(kStqShortChunk, kStqShortChunk));
        CHECK(!attn_batch_cacheable(kStqShortChunk + 1, kStqShortChunk));
        CHECK(!attn_batch_cacheable(kShortChunk, kStqShortChunk));

        // HeldPrompt::detach_short_if detaches short-prompt holders without releasing, and releases between_hold fully.
        HeldPrompt hp;
        int s0 = 0, s1 = 1;
        int released = 0, detached = 0;
        hp.set(&s0, /*is_between_hold=*/false, [&] { ++released; }, [&] { ++detached; });
        CHECK(!hp.detach_short_if(&s0));
        CHECK(released == 0 && detached == 0 && hp.owner == &s0);
        CHECK(hp.detach_short_if(&s1));
        CHECK(released == 0 && detached == 1 && hp.owner == nullptr);

        hp.set(&s0, /*is_between_hold=*/true, [&] { ++released; }, [&] { ++detached; });
        CHECK(hp.detach_short_if(&s1));
        CHECK(released == 1 && detached == 1 && hp.owner == nullptr);

        hp.set(&s0, /*is_between_hold=*/false, [&] { ++released; }, [&] { ++detached; });
        CHECK(hp.release_if());
        CHECK(released == 2 && detached == 1 && hp.owner == nullptr);
    }

    // Even tail chunk splitting, 2-feature (linear + quadratic) prefill cost model, and decoder suffix pruning.
    {
        CHECK(even_tail_chunk(0, 4096) == 0 && even_tail_chunk(100, 0) == 0);
        CHECK(even_tail_chunk(4096, 4096) == 4096 && even_tail_chunk(512, 4096) == 512);
        CHECK(even_tail_chunk(4352, 4096) == 2176 && even_tail_chunk(2176, 4096) == 2176);
        CHECK(even_tail_chunk(4200, 4096) == 2048 && even_tail_chunk(2152, 4096) == 2152);
        CHECK(even_tail_chunk(8192, 4096) == 4096 && even_tail_chunk(8704, 4096) == 4096);
        CHECK(even_tail_chunk(4608, 4096) == 2304);
        std::vector<int> seen;
        auto run_collect = [&](int n, int cap) {
            seen.clear();
            return run_chunks(n, cap, [&](int, int T) { seen.push_back(T); return ChunkStatus::Done; },
                              nullptr, nullptr, [] {}, [] {});
        };
        CHECK(run_collect(4352, 4096).ok && seen == (std::vector<int>{2176, 2176}));
        CHECK(run_collect(8704, 4096).ok && seen == (std::vector<int>{4096, 2304, 2304}));

        CHECK(attention_pairs(0, 1024) == 524800.0 && attention_pairs(65536, 1024) > 67000000.0);
        PrefillCostModel cm;
        CHECK(!cm.ready());
        const auto synth_ms = [](int64_t pos0, int64_t rows) {
            return 150.0 + 0.20 * (double) rows + 5e-6 * attention_pairs(pos0, rows);
        };
        for (int i = 0; i < 4; ++i) {
            cm.observe(512, attention_pairs(0, 512), synth_ms(0, 512));
            cm.observe(2048, attention_pairs(0, 2048), synth_ms(0, 2048));
            cm.observe(1024, attention_pairs(65536, 1024), synth_ms(65536, 1024));
            cm.observe(2048, attention_pairs(32768, 2048), synth_ms(32768, 2048));
        }
        const PrefillCostLine ln = cm.line();
        CHECK(cm.ready() && ln.row_ms > 0.0 && ln.pair_ms > 0.0);
        CHECK(ln.predict(1024.0, attention_pairs(65536, 1024)) > ln.predict(1024.0, attention_pairs(0, 1024)) + 200.0);
        const int c_fresh = cm.plan_chunk(0, 4096, 4096, 512, 600.0);
        const int c_deep = cm.plan_chunk(65536, 4096, 4096, 512, 600.0);
        CHECK(c_fresh > c_deep && c_deep >= 512 && c_fresh <= 4096);
        CHECK(cm.plan_chunk(0, (int) (c_fresh * 1.05), 4096, 512, 600.0) == (int) (c_fresh * 1.05));
        cm.observe(0, 0.0, 10.0);
        cm.observe(512, -1.0, 10.0);
        cm.observe(512, 100.0, std::numeric_limits<double>::quiet_NaN());
        CHECK(std::isfinite(cm.line().predict(1024.0, attention_pairs(0, 1024))));

        CHECK(final_layer_kv_only_eligible(39, 40, true, false, false, false));
        CHECK(!final_layer_kv_only_eligible(38, 40, true, false, false, false));
        CHECK(!final_layer_kv_only_eligible(39, 40, false, false, false, false));
        CHECK(!final_layer_kv_only_eligible(39, 40, true, true, false, false));
        CHECK(!final_layer_kv_only_eligible(39, 40, true, false, true, false));
        CHECK(!final_layer_kv_only_eligible(39, 40, true, false, false, true));
        for (int il = 0; il < 20; ++il) {
            const DecoderLayerKeep k = batch_decoder_layer_keep(il, 40, 20, 128, 136, 4096, true, true);
            CHECK(k.attn_keep == 4096 && k.ffn_keep == 4096 && !k.skip_attn_hc_mix);
        }
        const DecoderLayerKeep k20 = batch_decoder_layer_keep(20, 40, 20, 128, 136, 4096, true, true);
        CHECK(k20.attn_keep == 4096 && k20.ffn_keep == 136 + 18 * 127 && !k20.skip_attn_hc_mix);
        for (int il = 20; il < 39; ++il) {
            const DecoderLayerKeep cur = batch_decoder_layer_keep(il, 40, 20, 128, 136, 4096, true, true);
            const DecoderLayerKeep nxt = batch_decoder_layer_keep(il + 1, 40, 20, 128, 136, 4096, true, true);
            CHECK(cur.ffn_keep == nxt.attn_keep && cur.attn_keep >= 136 && nxt.attn_keep >= 136);
        }
        // Final layer keeps full kWindowSlots (136) so the 8-token live-slot rewind slack [stop-8, stop-2] is intact.
        const DecoderLayerKeep k39 = batch_decoder_layer_keep(39, 40, 20, 128, 136, 4096, true, true);
        CHECK(k39.attn_keep == 136 && k39.ffn_keep == 0 && k39.skip_attn_hc_mix);
        const DecoderLayerKeep k39_s = batch_decoder_layer_keep(39, 40, 20, 128, 136, 136, true, true);
        CHECK(k39_s.attn_keep == 136 && k39_s.ffn_keep == 0 && k39_s.skip_attn_hc_mix);
        CHECK(batch_decoder_layer_keep(38, 40, -1, 128, 136, 4096, true, true).ffn_keep == 4096);
        CHECK(batch_decoder_layer_keep(39, 40, -1, 128, 136, 4096, true, true).attn_keep == 136);
        const DecoderLayerKeep k39_dump = batch_decoder_layer_keep(39, 40, 20, 128, 136, 4096, false, false);
        CHECK(k39_dump.attn_keep == 4096 && k39_dump.ffn_keep == 4096 && !k39_dump.skip_attn_hc_mix);
        // batch_pruned_whole_from blocks rewinds into pruned ring ranges while permitting [stop-8, stop] and pos==0.
        const int64_t bw = batch_pruned_whole_from(1024, 128, 136);
        CHECK(bw == 1016 && bw - (128 - 1) >= 1024 - 136);
        CHECK(may_resume(0, 1024, bw) && may_resume(1024, 1024, bw) && may_resume(1016, 1024, bw) &&
              may_resume(1022, 1024, bw) && may_save(1016, bw) && may_save(1024, bw));
        CHECK(!may_resume(1015, 1024, bw) && !may_resume(512, 1024, bw) && !may_save(1015, bw) && !may_save(512, bw));
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
