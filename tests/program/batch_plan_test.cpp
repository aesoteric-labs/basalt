// tests/program/batch_plan_test.cpp - a round's windows over a batch's rows: each slot's rows of the cap by its drafts'
// chances or max-min fair over its own window, and the first-fit groups that run as one batch (CPU).
#include "program/serve/batch_plan.hpp"
#include "program/serve/prompt_window.hpp"
#include "basalt/model/prefill_slice.hpp"
#include "basalt/model/prefill_yield.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
struct TestClock {
    using duration = std::chrono::milliseconds;
    using time_point = std::chrono::time_point<TestClock>;
    inline static time_point time{};
    static time_point now() { return time; }
};

void prompt_windows() {
    using basalt::program::serve::prompt_window_queue;
    struct Slot { bool active, stop; };
    std::vector<Slot> slots = {{true, false}, {false, false}};
    std::deque<std::string> commands = {"BSTOP 0", "BSTOP 1"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && !slots[1].stop &&
          commands == std::deque<std::string>{"BSTOP 1"}, "a stop for the slot being admitted stays queued");
    slots[0].stop = false;
    commands = {"BSTOP 1", "PFREE 2"};
    check(prompt_window_queue(commands, slots) && !slots[0].stop && commands.size() == 2,
          "an ended request's stop and PFREE stay queued without holding the running slot's windows");
    slots[0].stop = false;
    commands = {"BGEN 1 4 3,4", "BSTOP 0"};
    check(!prompt_window_queue(commands, slots) && commands.size() == 2 && !slots[0].stop,
          "a later stop cannot overtake an admission");
    commands.pop_front();
    check(prompt_window_queue(commands, slots) && commands.empty() && slots[0].stop,
          "an active slot's stop reaches the batch round before its next window");
    slots[0].stop = false;
    commands = {"TRACE", "BSTOP 0"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && commands == std::deque<std::string>{"TRACE"},
          "a stop queued behind a TRACE reaches the round and the TRACE stays in the queue");
    commands = {"TRACE", "GEN 1 4 hello"};
    check(!prompt_window_queue(commands, slots) && commands == std::deque<std::string>{"TRACE", "GEN 1 4 hello"},
          "the walk ends at the first line that is neither a leading stop nor a TRACE");
    commands.clear();   // an empty queue: only the missing active slot can refuse the window
    slots[0].active = false;
    check(!prompt_window_queue(commands, slots), "no active slot: no window ready");

    using basalt::program::serve::prompt_read_queue;
    slots = {{true, false}, {false, false}};
    commands = {"BSTOP 0", "BGEN 1 4 3,4", "BSTOP 0"};
    check(prompt_read_queue(commands, slots) && slots[0].stop &&
              commands == std::deque<std::string>{"BGEN 1 4 3,4", "BSTOP 0"},
          "during a read a queued admission does not hold the running slot's window, and the stop behind it waits");
    slots[0].active = false;
    check(!prompt_read_queue(commands, slots) && commands.size() == 2, "during a read with no slot running: no window");

    using basalt::program::serve::prompt_decode_windows;
    using namespace std::chrono_literals;
    int windows = 0;
    const auto next = [&] { ++windows; TestClock::time += 2ms; return true; };
    const auto ready = [] { return true; };
    auto start = TestClock::now();
    TestClock::time += 12ms;
    check(prompt_decode_windows(start, ready, next) && windows == 3, "a twelve-ms chunk gives three two-ms windows");
    start = TestClock::now();
    check(prompt_decode_windows(start, ready, next) && windows == 4, "a short chunk still gives a ready slot one window");
    check(prompt_decode_windows(start, [] { return false; }, next) && windows == 4, "no ready slot takes no window");
    start = TestClock::now();
    TestClock::time += 12ms;
    check(prompt_decode_windows(start, [&] { return windows < 5; }, next) && windows == 5,
          "a slot that stopped during the first window takes no more");
    check(!prompt_decode_windows(start, ready, [] { return false; }), "a failed batch window ends the read");
    // Decode budget stays bounded: 0.5x chunk time for 0-2 active decoders, capped at 1.0x for 3+ active decoders.
    {
        auto run_scaled = [&](int active) {
            int w = 0;
            const auto t0 = TestClock::now();
            TestClock::time += 12ms;
            const bool ok = prompt_decode_windows(t0, ready, [&] { ++w; TestClock::time += 2ms; return true; }, active);
            return ok ? w : -1;
        };
        check(run_scaled(0) == 3, "zero active decoders keeps 0.5x chunk budget (3 windows)");
        check(run_scaled(1) == 3, "one active decoder keeps 0.5x chunk budget (3 windows)");
        check(run_scaled(2) == 3, "two active decoders keep 0.5x chunk budget (3 windows)");
        check(run_scaled(3) == 6, "three active decoders cap at 1.0x chunk budget (6 windows)");
        check(run_scaled(4) == 6, "four active decoders stay capped at 1.0x chunk budget (6 windows)");
        check(run_scaled(6) == 6, "six active decoders stay capped at 1.0x chunk budget (6 windows)");
    }

    using basalt::program::serve::plan_prompt_grid;
    using basalt::program::serve::PromptGridSlice;
    constexpr int kInf = 1 << 30;
    {
        // Ungridded solo slot reads the whole span at once with no external lookahead.
        const PromptGridSlice s = plan_prompt_grid(0, 25000, false, false, 4096, 8192, kInf);
        check(s.grid == 0 && s.end == 25000 && !s.beside && !s.between && s.next_n == 0,
              "ungridded solo read spans the full text with no external lookahead");
    }
    {
        // Alone on a batch slot: uses alone_rows (8192) so a 7148-token prefix is not split, and provides next_n lookahead.
        const PromptGridSlice p0 = plan_prompt_grid(0, 7148, true, false, 4096, 8192, kInf);
        check(p0.grid == 8192 && p0.end == 7148 && !p0.between && p0.next_n == 0,
              "alone wider grid keeps a 7148-token checkpoint prefix in one chunk");
        const PromptGridSlice p1 = plan_prompt_grid(7148, 25000, true, false, 4096, 8192, kInf);
        check(p1.grid == 8192 && p1.end == 8192 && !p1.between && p1.next_n == 8192,
              "alone grid provides full 8192-token lookahead across the next grid boundary");
        const PromptGridSlice p2 = plan_prompt_grid(16384, 25000, true, false, 4096, 8192, kInf);
        check(p2.grid == 8192 && p2.end == 24576 && p2.next_n == 424,
              "alone grid clamps lookahead at text_end on the penultimate chunk");
        const PromptGridSlice p3 = plan_prompt_grid(24576, 25000, true, false, 4096, 8192, kInf);
        check(p3.grid == 8192 && p3.end == 25000 && p3.next_n == 0,
              "alone grid has zero lookahead on the final chunk");
    }
    {
        // Active decoding slot: drops back to window_rows (4096) with between=true and suppresses discarded lookahead.
        const PromptGridSlice b = plan_prompt_grid(8192, 25000, true, true, 4096, 8192, kInf);
        check(b.grid == 4096 && b.end == 12288 && b.between && !b.beside && b.next_n == 0,
              "active batch uses tighter window_rows with between=true and no wasted lookahead");
        const PromptGridSlice w = plan_prompt_grid(8192, 25000, true, true, 4096, 8192, kInf, true);
        check(w.grid == 0 && w.end == 25000 && !w.between && !w.beside && w.next_n == 0,
              "a read shorter than the model's between minimum reads whole beside running slots");
        const PromptGridSlice a = plan_prompt_grid(7148, 25000, true, false, 4096, 8192, kInf, true);
        check(a.grid == 8192 && a.end == 8192, "the between minimum leaves a read with no slot running on its alone grid");
    }
    {
        // A model with a least chunk: a shorter first or last one joins its neighbor, alone only.
        const PromptGridSlice j = plan_prompt_grid(65536, 131072 + 16383, true, false, 8192, 65536, kInf, false, 16384);
        check(j.grid == 65536 && j.end == 131072 + 16383 && j.next_n == 0, "a rest under the least chunk joins the one before it");
        const PromptGridSlice k = plan_prompt_grid(65536, 131072 + 16384, true, false, 8192, 65536, kInf, false, 16384);
        check(k.end == 131072 && k.next_n == 16384, "a rest of the least chunk is read on its own");
        const PromptGridSlice f = plan_prompt_grid(0, 131072 + 100, true, false, 8192, 65536, kInf, false, 16384);
        check(f.end == 65536 && f.next_n == 65536, "a read's earlier chunks stay on the grid");
        const PromptGridSlice h = plan_prompt_grid(65000, 200000, true, false, 8192, 65536, kInf, false, 16384);
        check(h.end == 131072, "a read that starts just before a grid line reads past it");
        const PromptGridSlice o = plan_prompt_grid(65000, 132000, true, false, 8192, 65536, kInf, false, 16384);
        check(o.end == 132000, "a short first and a short last chunk join the same one");
        const PromptGridSlice b = plan_prompt_grid(8192, 16384 + 100, true, true, 8192, 65536, kInf, false, 16384);
        check(b.end == 16384 && b.between, "the least chunk leaves a read beside running slots on its grid");
    }
    {
        // Peer between-chunks model (window_rows=4096, alone_rows=0): chunks only when another slot decodes and span >= 2*4096.
        const PromptGridSlice bp = plan_prompt_grid(0, 20000, true, true, 4096, 0, kInf, false);
        check(bp.grid == 4096 && bp.end == 4096 && bp.between && !bp.beside && bp.next_n == 0,
              "peer between-chunks slices active reads on 4096-token boundaries");
        const PromptGridSlice bs_short = plan_prompt_grid(0, 7000, true, true, 4096, 0, kInf, true);
        check(bs_short.grid == 0 && bs_short.end == 7000 && !bs_short.between && !bs_short.beside,
              "peer between-chunks keeps reads under 2*4096 in one part");
        const PromptGridSlice solo = plan_prompt_grid(0, 20000, true, false, 4096, 0, kInf, false);
        check(solo.grid == 0 && solo.end == 20000 && !solo.between && !solo.beside,
              "peer between-chunks with alone_rows=0 reads whole when no other slot decodes");
    }
    {
        // Models that read beside windows keep beside=true and window_rows without lookahead.
        const PromptGridSlice bs = plan_prompt_grid(0, 25000, true, true, 4096, 4096, 64);
        check(bs.grid == 4096 && bs.end == 4096 && bs.beside && !bs.between && bs.next_n == 0,
              "beside-capable model stays on window_rows with beside=true");
        // Beside-capable model ignores max_between_slice even when passed.
        const PromptGridSlice bs2 = plan_prompt_grid(0, 25000, true, true, 4096, 4096, 64, false, 0, 1024);
        check(bs2.grid == 4096 && bs2.end == 4096 && bs2.beside && !bs2.between,
              "beside-capable model ignores max_between_slice");
    }
    {
        // Blocking between-windows model honors max_between_slice and advances directly from `at` without slivers.
        const PromptGridSlice c0 = plan_prompt_grid(0, 25000, true, true, 4096, 8192, kInf, false, 0, 1536);
        check(c0.grid == 1536 && c0.end == 1536 && c0.between && !c0.beside && c0.next_n == 0,
              "max_between_slice caps blocking between-windows slice from pos 0");
        const PromptGridSlice c1 = plan_prompt_grid(3900, 25000, true, true, 4096, 8192, kInf, false, 0, 1536);
        check(c1.grid == 1536 && c1.end == 5436 && c1.between && !c1.beside,
              "max_between_slice avoids tiny grid-alignment slivers from arbitrary cached prefix offsets");
        const PromptGridSlice c2 = plan_prompt_grid(24000, 25000, true, true, 4096, 8192, kInf, false, 0, 1536);
        check(c2.grid == 1536 && c2.end == 25000 && c2.between,
              "max_between_slice clamps final slice cleanly at text_end");
        const PromptGridSlice solo = plan_prompt_grid(0, 25000, true, false, 4096, 8192, kInf, false, 0, 1024);
        check(solo.grid == 8192 && solo.end == 8192 && !solo.between && solo.next_n == 8192,
              "solo read ignores max_between_slice and keeps full alone_rows");
        const PromptGridSlice full = plan_prompt_grid(0, 25000, true, true, 4096, 8192, kInf, false, 0, 4096);
        check(full.grid == 4096 && full.end == 4096 && full.between,
              "max_between_slice equal to window_rows preserves canonical grid");
    }
    {
        // PrefillSlicePacer: ignores short tails, warms on first valid chunk, adapts smoothly across throughput shifts.
        basalt::model::PrefillSlicePacer pacer;
        check(pacer.slice_cap(4096, 0) == 4096, "pacer keeps full cap with 0 active decoders");
        check(pacer.slice_cap(4096, 1) == 1024 && pacer.slice_cap(4096, 2) == 1024,
              "pacer cold fallback uses 1024 for 1-2 active decoders");
        check(pacer.slice_cap(4096, 3) == 512 && pacer.slice_cap(4096, 6) == 512,
              "pacer cold fallback uses 512 for 3+ active decoders");
        pacer.observe(256, 587.0);    // too short (< 512 tokens) -> ignored
        pacer.observe(1024, 0.0);     // non-positive elapsed -> ignored
        check(pacer.ema_tok_per_s == 0.0, "pacer ignores short tails and zero-ms samples");
        pacer.observe(512, 512.0);    // 1000 tok/s (512-token concurrent slice updates EMA cleanly)
        check(pacer.slice_cap(4096, 0) == 4096, "warm pacer still keeps full 4096 with 0 active decoders");
        check(pacer.slice_cap(4096, 1) == 768 && pacer.slice_cap(4096, 3) == 512,
              "warm pacer at 1000 tok/s yields 768 (1-2 dec) and 512 (3+ dec)");
        // Respect base_cap smaller than kMinConcurrentSlice (never expands above base_cap).
        check(pacer.slice_cap(256, 3) == 256 && pacer.slice_cap(0, 3) == 0,
              "pacer never expands above base_cap or non-positive cap");
        // Adapt upward on faster throughput (~2600 tok/s).
        for (int i = 0; i < 12; ++i) pacer.observe(2048, 788.0);
        check(pacer.slice_cap(4096, 1) >= 2048 && pacer.slice_cap(4096, 3) >= 1536,
              "pacer scales slice up cleanly on faster throughput");
    }
    {
        // Sticky RAM halt: once ram_stop latches on Critical, transient RAM recovery stays halted until next request clears it.
        using basalt::program::serve::halt_sticky;
        std::atomic<bool> ram_stop{false};
        check(!halt_sticky(false, false, ram_stop, false) && !ram_stop.load(), "halt_sticky stays false when healthy");
        check(halt_sticky(false, false, ram_stop, true) && ram_stop.load(), "halt_sticky latches ram_stop on critical RAM");
        check(halt_sticky(false, false, ram_stop, false) && ram_stop.load(),
              "halt_sticky remains halted after transient RAM recovery");
        ram_stop.store(false);
        check(!halt_sticky(false, false, ram_stop, false), "clearing ram_stop for next request resumes normal state");
        check(halt_sticky(true, false, ram_stop, false) && !ram_stop.load(), "stop_req halts without setting ram_stop");
        check(halt_sticky(false, true, ram_stop, false) && !ram_stop.load(), "stdin_lost halts without setting ram_stop");
    }
    {
        using basalt::program::serve::ReadRefusalAction;
        using basalt::program::serve::plan_read_refusal;
        check(plan_read_refusal(true, 1, true) == ReadRefusalAction::EvictIdle,
              "read refusal evicts idle conversations before waiting in batch");
        check(plan_read_refusal(true, -1, false) == ReadRefusalAction::EvictIdle,
              "read refusal evicts idle conversations before refusing solo");
        check(plan_read_refusal(false, 1, true) == ReadRefusalAction::WaitBatch,
              "read refusal beside running slots with no idle conversations waits (BWAIT)");
        check(plan_read_refusal(false, 1, false) == ReadRefusalAction::RefuseContext,
              "read refusal in batch slot with nothing else running emits coded context_kv_room");
        check(plan_read_refusal(false, -1, false) == ReadRefusalAction::RefuseContext,
              "read refusal solo with no idle conversations emits coded context_kv_room");
        check(plan_read_refusal(false, -1, true) == ReadRefusalAction::RefuseContext,
              "read refusal without an admit slot never emits BWAIT");
    }
}

void prompt_yield() {
    using basalt::program::serve::prompt_yield_queue;
    std::deque<std::string> commands = {"PMATCH 9", "BSTOP 2", "BYIELD 3", "QUIT"};
    check(!prompt_yield_queue(commands, 1) && commands == std::deque<std::string>{"PMATCH 9", "BSTOP 2", "QUIT"},
          "a stale yield cannot park another slot and leaves control commands ordered");
    commands = {"PMATCH 9", "BYIELD 1", "BSTOP 2"};
    check(prompt_yield_queue(commands, 1) && commands == std::deque<std::string>{"PMATCH 9", "BSTOP 2"},
          "a read finds its own yield behind pending commands without consuming them");
    check(!prompt_yield_queue(commands, 1), "one yield request parks a read once");

    using basalt::program::serve::admission_can_yield;
    using basalt::program::serve::admission_gridded;
    check(admission_gridded(false, 0, 4, true, 1), "a lone batch admission in slot 0 reads on the canonical grid");
    check(admission_gridded(false, 2, 4, true, 1), "a lone batch admission in a secondary slot reads on the canonical grid");
    check(!admission_gridded(false, 0, 1, true, 1), "a one-slot server has no other slot to yield to and does not grid");
    check(!admission_gridded(false, 0, 0, false, 1), "a non-batched run with no slots does not grid");
    check(!admission_gridded(false, 0, 4, true, 0), "a lone admission with prompt cache off cannot yield and does not grid");
    check(admission_gridded(true, 0, 4, true, 0), "an admission beside running slots still grids with prompt cache off");
    check(!admission_gridded(false, -1, 4, true, 1), "a solo GEN/SGEN read is not gridded when no batch is active");
    check(!admission_gridded(true, 0, 4, false, 1), "an already active slot does not grid");
    check(admission_can_yield(0, 4, false, 1), "a batch admission in slot 0 can yield to BYIELD 0");
    check(admission_can_yield(3, 4, false, 1), "a batch admission in a secondary slot can yield");
    check(!admission_can_yield(0, 1, false, 1), "a one-slot server cannot yield to another slot");
    check(!admission_can_yield(-1, 4, false, 1), "a non-admission request cannot yield through yield_admission");
    check(!admission_can_yield(4, 4, false, 1), "an out-of-range slot cannot yield");
    check(!admission_can_yield(0, 4, true, 1), "a perplexity run never yields");
    check(!admission_can_yield(0, 4, false, 0), "a run with prompt cache off does not yield a partial read it cannot resume");

    using basalt::program::serve::prompt_first_windows;
    struct Slot { bool active; int produced; int max_new; bool stop = false; };
    std::vector<Slot> slots = {{false, 0, 20}, {true, 0, 64}, {true, 3, 64}};
    int windows = 0;
    const auto ready = [] { return true; };
    const auto next = [&] { if (++windows > 1) ++slots[1].produced; return true; };
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && windows == 17 && slots[1].produced == 16 && slots[2].produced == 3,
          "a deferred prompt gets a bounded turn without selecting an existing decoder");
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && windows == 17,
          "an already decoding slot needs no extra windows before a resumed read");
    slots[1].produced = 0;
    check(!prompt_first_windows(slots, [] { return false; }, ready, [] { return false; }),
          "a failed first window cannot resume the prompt");
    check(prompt_first_windows(slots, [] { return true; }, ready, next) && windows == 17,
          "a cancellation takes priority over a deferred first window");
    slots[1].max_new = 3;
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && slots[1].produced == 3 && windows == 20,
          "the first turn never asks a request to decode past its token limit");
    slots[1].produced = 1;
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && slots[1].produced == 3 && windows == 22,
          "an admission's first raw token does not exhaust its initial turn");
    slots[1].produced = 0;
    slots[1].max_new = 64;
    windows = 0;
    check(prompt_first_windows(slots, [] { return false; }, ready, [&] { ++windows; ++slots[2].produced; return true; }) && windows == 64,
          "a KV-stalled admitted slot cannot monopolize control while an older decoder advances");
    commands = {"BSTOP 1"};
    windows = 0;
    check(prompt_first_windows(slots, [] { return false; }, [&] { return basalt::program::serve::prompt_window_queue(commands, slots); },
                               [&] { ++windows; slots[1].active = !slots[1].stop; return true; }) && windows == 1 && commands.empty(),
          "a queued stop ends the admitted slot before the parked read resumes");
    slots[1].active = true;
    commands = {"PMATCH 9", "BSTOP 1"};
    windows = 0;
    check(prompt_first_windows(slots, [] { return false; }, [&] { return basalt::program::serve::prompt_window_queue(commands, slots); },
                               [&] { ++windows; return true; }) && windows == 0 && commands.size() == 2,
          "pending control commands retain their place before extra first windows");

    using basalt::model::prefill_chunk_rows;
    bool same = true;
    for (int n : {65, 4097, 8193, 108691}) {
        for (int cap : {4096, 8192}) {
            const int rows = prefill_chunk_rows(n, cap);
            std::vector<int> original, resumed;
            for (int at = 0; at < n; at += rows) original.push_back(std::min(at + rows, n));
            for (int pause = 1; pause < (int) original.size(); ++pause) {
                resumed.assign(original.begin(), original.begin() + pause);
                const int start = original[(size_t) pause - 1];
                const int next = prefill_chunk_rows(n - start, cap, rows);
                for (int at = start; at < n; at += next) resumed.push_back(std::min(at + next, n));
                same = same && original == resumed;
            }
        }
    }
    check(same, "resuming every chunk of uneven prompt parts preserves every original boundary without rereading rows");
    check(prefill_chunk_rows(22035, 4096, 7346) == 3673,
          "a wide read resuming in prompt windows partitions its remainder to fit them");
}

using Groups = std::vector<std::vector<size_t>>;

// every window in exactly one group, and no group over the cap
bool sound(const std::vector<int>& rows, const Groups& g, int cap) {
    std::vector<int> seen(rows.size(), 0);
    for (const auto& group : g) {
        int n = 0;
        for (const size_t i : group) {
            ++seen[i];
            n += rows[i];
        }
        if (group.empty() || n > cap) return false;
    }
    for (const int s : seen)
        if (s != 1) return false;
    return true;
}
}  // namespace

int run_batch_plan_test() {
    prompt_windows();
    prompt_yield();
    using basalt::program::serve::batch_groups;
    using basalt::program::serve::batch_fair_shares;
    using basalt::program::serve::batch_shares;
    using basalt::program::serve::drafts_ahead;
    using Joint = std::vector<std::vector<double>>;
    using Rows = std::vector<int>;

    check(drafts_ahead(1, 0) == 0 && drafts_ahead(1, 1) == 0 && drafts_ahead(4, 1) == 0,
          "drafts_ahead returns 0 when max_window <= 1 without clamp UB");
    check(drafts_ahead(1, 2) == 1 && drafts_ahead(1, 8) == 2 && drafts_ahead(5, 8) == 5 && drafts_ahead(10, 8) == 7,
          "drafts_ahead clamps to [max(T, 2), most - 1]");

    check(batch_shares({{0.9, 0.8, 0.7}}, 8) == Rows{8}, "one slot: its drafts' rows, then the rest of the cap");
    check(batch_shares({{0.9, 0.8, 0.7}, {0.3, 0.1}}, 8) == Rows{5, 3},
          "the likelier drafts take the rows first, then the leftover rows go round the slots");
    check(batch_shares({{0.9, 0.2}, {0.5, 0.4, 0.3}}, 5) == Rows{2, 3}, "each row to the slot whose next draft is likeliest kept");
    check(batch_shares({{}, {}}, 8) == Rows{4, 4}, "without drafts the rows go round in turn");
    check(batch_shares({{0.5}, {0.5}}, 3) == Rows{2, 1}, "a tie goes to the earlier slot");
    bool whole = true;
    for (int n = 1; n <= 16; ++n) {
        Joint j((size_t) n);
        for (int i = 0; i < n; ++i) j[(size_t) i] = {0.9 / (i + 1), 0.5 / (i + 1)};
        int sum = 0;
        for (const int r : batch_shares(j, 16)) sum += r;
        whole = whole && sum == 16;
    }
    check(whole, "with no more slots than rows the shares add up to the cap, so one pass serves all");
    check(batch_shares(Joint(20), 16) == Rows(20, 16), "more slots than rows: each may take the cap");

    using basalt::program::serve::batch_confident_shares;
    check(batch_confident_shares({{0.9, 0.85, 0.8, 0.7, 0.6, 0.55}, {0.4, 0.2, 0.1}}, 2, 16) == Rows{6, 3},
          "drafts while all of them stay above half, at least two, at most five");
    check(batch_confident_shares({{0.9, 0.8, 0.7, 0.6, 0.5}, {0.4, 0.2, 0.1}}, 2, 16) == Rows{5, 3},
          "a fifth draft at exactly half is not taken (strict threshold)");
    check(batch_confident_shares({{0.9, 0.8, 0.3}, {0.9, 0.8, 0.3}}, 8, 16) == Rows{4, 4},
          "a quarter of the slots busy: the bar falls to an eighth");
    check(batch_confident_shares({{0.9}, {}}, 2, 16) == Rows{2, 1}, "no more drafts than the slot has");
    check(batch_confident_shares({{0.9, 0.8, 0.7, 0.6}, {0.9, 0.8, 0.65, 0.55}}, 2, 8) == Rows{4, 4},
          "past the cap the least likely drafts beyond the first two come off first");
    check(batch_confident_shares({{0.9, 0.85, 0.8, 0.7, 0.6}, {0.9, 0.85, 0.8, 0.65, 0.55}}, 2, 10) == Rows{5, 5},
          "past the cap trims fifth drafts from least likely first down to cap");
    check(batch_confident_shares({{0.9, 0.85, 0.8, 0.7, 0.65}, {0.9, 0.85, 0.8, 0.6, 0.55}}, 2, 11) == Rows{6, 5},
          "under cap 11 the likelier slot keeps its fifth draft while the other trims to four");
    {
        // High concurrency (C=16, cap=64): confident slots can use up to 6 rows (kSpecMax + 1) while
        // low-confidence slots keep 3 rows (kSpecMin + 1), staying strictly within cap=64.
        Joint j16;
        for (int i = 0; i < 8; ++i) j16.push_back({0.95, 0.9, 0.85, 0.8, 0.75, 0.7});
        for (int i = 0; i < 8; ++i) j16.push_back({0.4, 0.2, 0.1, 0.05, 0.02});
        const Rows r16 = batch_confident_shares(j16, 16, 64);
        int sum16 = 0;
        bool ok16 = r16.size() == 16;
        for (size_t i = 0; i < 16; ++i) {
            sum16 += r16[i];
            ok16 = ok16 && r16[i] <= basalt::program::serve::kSpecMax + 1;
        }
        // 8 confident slots want 6 rows (48) + 8 unconfident want 3 rows (24) = 72 > 64 -> trimmed to 64
        check(ok16 && sum16 == 64 && r16[0] == 5 && r16[8] == 3,
              "C=16 cap=64: trims excess fifth drafts cleanly within cap and kSpecMax + 1");
        // 4 confident slots (24 rows) + 12 unconfident slots (36 rows) = 60 <= 64: confident slots keep all 5 drafts
        Joint j16_spare;
        for (int i = 0; i < 4; ++i) j16_spare.push_back({0.95, 0.9, 0.85, 0.8, 0.75, 0.7});
        for (int i = 0; i < 12; ++i) j16_spare.push_back({0.4, 0.2, 0.1, 0.05, 0.02});
        const Rows r16_spare = batch_confident_shares(j16_spare, 16, 64);
        check(r16_spare.size() == 16 && r16_spare[0] == 6 && r16_spare[3] == 6 && r16_spare[4] == 3,
              "C=16 cap=64: confident slots take 6 rows when unconfident slots leave headroom");
    }
    check(batch_confident_shares({{0.9, 0.8, 0.7}, {0.9, 0.8, 0.7}, {0.9, 0.8, 0.7}}, 3, 7) == Rows{3, 2, 2},
          "then a row at a time from the slot with most, the later slot first");
    check(batch_confident_shares(Joint(20), 20, 16) == Rows(20, 16), "more slots than rows: each may take the cap");

    check(batch_fair_shares({3}, 8) == Rows{3}, "one slot keeps its window");
    check(batch_fair_shares({3, 5}, 8) == Rows{3, 5}, "windows that fit together keep their rows");
    check(batch_fair_shares({3, 7}, 8) == Rows{3, 5}, "the window wanting less is served in full, the other takes the rest");
    check(batch_fair_shares({8, 8}, 8) == Rows{4, 4}, "equal wants split evenly");
    check(batch_fair_shares({8, 8, 8}, 8) == Rows{3, 3, 2}, "a remainder row goes to the earlier slot");
    using basalt::program::serve::full_window_rows;
    check(full_window_rows(8, 1) == 8 && full_window_rows(8, 2) == 4, "a slot or two split the rows evenly");
    check(full_window_rows(8, 3) == 3, "every slot drafts: the remainder rows go to slots (3, 3, 2 after fair shares)");
    check(full_window_rows(8, 4) == 2 && full_window_rows(12, 6) == 2, "an even split keeps its rows");
    check(full_window_rows(8, 5) == 1 && full_window_rows(8, 7) == 1 && full_window_rows(12, 7) == 1,
          "one row a slot stays one row: no round where only some slots draft");
    check(full_window_rows(12, 5) == 3 && batch_fair_shares({3, 3, 3, 3, 3}, 12) == Rows{3, 3, 2, 2, 2},
          "12 rows over 5 slots: 3, 3, 2, 2, 2");
    check(full_window_rows(0, 3) == 1 && full_window_rows(8, 0) == 8, "no rows or no slots: one row at least");
    using basalt::program::serve::pipeline_job_cap;
    using basalt::program::serve::pipeline_share_slots;
    check(pipeline_job_cap(8, 2, 4, true) == 8 && pipeline_job_cap(8, 1, 2, true) == 8,
          "a full draft job takes the whole batch's rows, whatever the round's slots");
    check(pipeline_job_cap(64, 2, 4, false) == 32 && pipeline_job_cap(64, 1, 3, false) == 22,
          "a job of other models takes its share of the rows over the round's slots");
    check(pipeline_share_slots(2, 4, true) == 2 && pipeline_share_slots(2, 4, false) == 4,
          "a full draft job shares its rows over its own slots, others over the round's");
    check(batch_fair_shares({1, 8, 2, 8}, 8) == Rows{1, 3, 2, 2}, "small windows in full, the rest split what is left");
    bool filled = true, fair = true;
    for (int n = 1; n <= 16; ++n) {
        Rows want((size_t) n);
        for (int i = 0; i < n; ++i) want[(size_t) i] = 1 + (i * 7) % 16;
        const Rows r = batch_fair_shares(want, 16);
        int sum = 0, wsum = 0, lo = 99, hi = 0;
        for (int i = 0; i < n; ++i) {
            sum += r[(size_t) i];
            wsum += want[(size_t) i];
            if (r[(size_t) i] < want[(size_t) i]) lo = std::min(lo, r[(size_t) i]);
            hi = std::max(hi, r[(size_t) i]);
            fair = fair && r[(size_t) i] >= 1 && r[(size_t) i] <= want[(size_t) i];
        }
        filled = filled && sum == std::min(16, wsum);
        fair = fair && (lo == 99 || hi <= lo + 1);   // a window held short is within a row of the largest share
    }
    check(filled, "with no more slots than rows the shares fill the pass or every window, so one pass serves all");
    check(fair, "every share is 1 to the window's rows, a held window within a row of the largest share");
    check(batch_fair_shares(Rows(20, 3), 16) == Rows(20, 16), "more slots than rows: each may take the cap");

    check(batch_groups({8, 8}, 16) == Groups{{0, 1}}, "two halves run as one batch");
    check(batch_groups({6, 5, 5}, 16) == Groups{{0, 1, 2}}, "three shares run as one batch");
    check(batch_groups({16, 16}, 16) == Groups{{0}, {1}}, "two full windows run one after the other");
    check(batch_groups({10, 8, 6}, 16) == Groups{{0, 2}, {1}}, "first fit: a later window fills the first group");
    check(batch_groups({1, 16, 1}, 16) == Groups{{0, 2}, {1}}, "first fit skips a window that does not fit");
    check(batch_groups({}, 16).empty(), "no windows, no groups");
    {
        // More than kWindowSegsMax windows with room in `cap` must split so no group exceeds kWindowSegsMax segments.
        const size_t kMax = (size_t) basalt::kernels::kWindowSegsMax;
        const Rows many(kMax + 4, 1);
        const int cap = (int) (kMax + 16);
        const Groups g = batch_groups(many, cap);
        const bool seg_ok = sound(many, g, cap) && g.size() == 2 && g[0].size() == kMax && g[1].size() == 4;
        check(seg_ok, "batch_groups caps segments per group at kWindowSegsMax");
        const Rows custom(20, 1);
        const Groups gc = batch_groups(custom, 32, 16);
        const bool custom_ok = sound(custom, gc, 32) && gc.size() == 2 && gc[0].size() == 16 && gc[1].size() == 4;
        check(custom_ok, "batch_groups honors an explicit max_segs cap");
    }
    {
        // Oversized windows (rows[i] > cap) run alone rather than being dropped or producing empty groups.
        const Rows big = {20, 4, 20, 4};
        const Groups g = batch_groups(big, 16);
        check(g == Groups({{0}, {1, 3}, {2}}), "oversized windows run alone and are never dropped");
    }

    bool all = true;
    for (int cap : {4, 9, 16})
        for (int a = 1; a <= cap; ++a)
            for (int b = 1; b <= cap; ++b)
                for (int c = 1; c <= cap; ++c) {
                    const std::vector<int> rows = {a, b, c};
                    all = all && sound(rows, batch_groups(rows, cap), cap);
                }
    check(all, "every window lands in exactly one group within the cap");

    {
        using basalt::program::serve::split_pipeline_groups;
        check(split_pipeline_groups({}, 8).empty(), "split_pipeline_groups: empty");
        check(split_pipeline_groups({4}, 8) == Groups{{0}}, "split_pipeline_groups: single window stays single");
        check(split_pipeline_groups({4, 4}, 8) == Groups{{0}, {1}}, "split_pipeline_groups: 2 windows split into 2 microbatches");
        check(split_pipeline_groups({4, 4, 4, 4}, 8) == Groups{{0, 2}, {1, 3}},
              "split_pipeline_groups: 4 equal windows balance 2+2 in slot order");
        check(split_pipeline_groups({4, 1, 4, 1}, 8) == Groups{{0, 1}, {2, 3}},
              "split_pipeline_groups: uneven windows balance row sums (5 vs 5)");
        const Groups g3 = split_pipeline_groups({3, 2, 2}, 8);
        check(sound({3, 2, 2}, g3, 8) && g3.size() == 2 && g3 == Groups({{0}, {1, 2}}),
              "split_pipeline_groups: 3 windows balance (3 vs 4)");
        // Overflow beyond 2 groups falls back cleanly to batch_groups without dropping any slot
        const Rows ov = {6, 6, 6};
        check(sound(ov, split_pipeline_groups(ov, 8), 8) && split_pipeline_groups(ov, 8).size() == 3,
              "split_pipeline_groups: overflow falls back to batch_groups");
        bool pipe_all = true;
        for (int cap : {4, 8, 16})
            for (int a = 1; a <= cap; ++a)
                for (int b = 1; b <= cap; ++b)
                    for (int c = 1; c <= cap; ++c) {
                        const Rows r = {a, b, c};
                        const Groups g = split_pipeline_groups(r, cap);
                        pipe_all = pipe_all && sound(r, g, cap);
                        for (const auto& grp : g)
                            pipe_all = pipe_all && std::is_sorted(grp.begin(), grp.end());
                    }
        check(pipe_all, "split_pipeline_groups: sound and slot-ordered across all 3-window cases");
        // 3-stage split pipelining: balances across 3 microbatches and falls back cleanly on <3 windows or overflow
        check(split_pipeline_groups({4, 4}, 8, 3) == Groups{{0, 1}},
              "split_pipeline_groups(n_stages=3): fewer than 3 windows falls back to batch_groups");
        check(split_pipeline_groups({4, 4, 4}, 8, 3) == Groups{{0}, {1}, {2}},
              "split_pipeline_groups(n_stages=3): 3 windows split into 3 microbatches");
        check(split_pipeline_groups({4, 4, 4, 4, 4, 4}, 8, 3) == Groups{{0, 3}, {1, 4}, {2, 5}},
              "split_pipeline_groups(n_stages=3): 6 equal windows balance 2+2+2 in slot order");
        check(split_pipeline_groups({5, 1, 5, 1, 5, 1}, 8, 3) == Groups{{0, 1}, {2, 3}, {4, 5}},
              "split_pipeline_groups(n_stages=3): uneven 6 windows balance row sums (6 vs 6 vs 6)");
        const Groups g4_3 = split_pipeline_groups({4, 3, 2, 2}, 8, 3);
        check(sound({4, 3, 2, 2}, g4_3, 8) && g4_3.size() == 3 && g4_3 == Groups({{0}, {1}, {2, 3}}),
              "split_pipeline_groups(n_stages=3): 4 windows balance (4 vs 3 vs 4)");
        const Rows ov3 = {6, 6, 6, 6};
        check(sound(ov3, split_pipeline_groups(ov3, 8, 3), 8) && split_pipeline_groups(ov3, 8, 3).size() == 4,
              "split_pipeline_groups(n_stages=3): overflow falls back to batch_groups");
        bool pipe3_all = true;
        for (int cap : {4, 8})
            for (int a = 1; a <= cap; ++a)
                for (int b = 1; b <= cap; ++b)
                    for (int c = 1; c <= cap; ++c)
                        for (int d = 1; d <= cap; ++d) {
                            const Rows r = {a, b, c, d};
                            const Groups g = split_pipeline_groups(r, cap, 3);
                            pipe3_all = pipe3_all && sound(r, g, cap);
                            for (const auto& grp : g)
                                pipe3_all = pipe3_all && std::is_sorted(grp.begin(), grp.end());
                        }
        check(pipe3_all, "split_pipeline_groups(n_stages=3): sound and slot-ordered across all 4-window cases");
        // Half-batch planning in a 2-stage pipeline keeps full-round confidence threshold via active_slots
        const std::vector<std::vector<double>> half = {{0.8, 0.7, 0.35, 0.2}, {0.8, 0.7, 0.35, 0.2}};
        check(batch_confident_shares(half, 4, 8, 4) == Rows({3, 3}),
              "batch_confident_shares: active_slots preserves full-round theta (0.50 vs 0.25)");

        // N-stage ring microbatch sizing: eliminates uneven (2,1,1) / (3,2,2) bubbles and adapts to stage-cost slope
        using basalt::program::serve::SplitPipeStageCost;
        using basalt::program::serve::split_pipe_ring_cycle_cost;
        using basalt::program::serve::split_pipeline_ring_groups_count;
        SplitPipeStageCost prior{};
        check(split_pipeline_ring_groups_count(1, 3, prior) == 1, "ring_groups_count: C=1 S=3 -> 1");
        check(split_pipeline_ring_groups_count(2, 3, prior) == 2, "ring_groups_count: C=2 S=3 -> 2 (1,1)");
        check(split_pipeline_ring_groups_count(3, 3, prior) == 3, "ring_groups_count: C=3 S=3 -> 3 (1,1,1)");
        check(split_pipeline_ring_groups_count(4, 3, prior) == 4, "ring_groups_count: C=4 S=3 -> 4 (1,1,1,1)");
        check(split_pipeline_ring_groups_count(6, 3, prior) == 3, "ring_groups_count: C=6 S=3 -> 3 (2,2,2)");
        check(split_pipeline_ring_groups_count(7, 3, prior) == 4, "ring_groups_count: C=7 S=3 -> 4 (2,2,2,1)");
        check(split_pipeline_ring_groups_count(8, 3, prior) == 4, "ring_groups_count: C=8 S=3 -> 4 (2,2,2,2)");
        check(split_pipeline_ring_groups_count(9, 3, prior) == 3, "ring_groups_count: C=9 S=3 -> 3 (3,3,3)");
        check(split_pipeline_ring_groups_count(5, 4, prior) == 5, "ring_groups_count: C=5 S=4 -> 5 (1,1,1,1,1)");
        check(split_pipeline_ring_groups_count(8, 4, prior) == 4, "ring_groups_count: C=8 S=4 -> 4 (2,2,2,2)");
        check(split_pipeline_ring_groups_count(9, 4, prior) == 5, "ring_groups_count: C=9 S=4 -> 5 (2,2,2,2,1)");
        check(split_pipeline_ring_groups_count(6, 3, prior, /*max_slots_per_group=*/1) == 6,
              "ring_groups_count: respects max_slots_per_group cap");

        // Sublinear 2-slot scaling (18 ms vs 26.5 ms): C=4 picks 4x1 (72 ms < 79.5 ms), C=5 picks (2,2,1) (79.5 ms < 90 ms)
        SplitPipeStageCost sublin{};
        sublin.observe(1, 18.0);
        sublin.observe(2, 26.5);
        sublin.observe(3, 34.0);
        check(split_pipe_ring_cycle_cost(4, 3, 4, sublin) < split_pipe_ring_cycle_cost(4, 3, 3, sublin),
              "ring_cycle_cost: C=4 uniform 4x1 beats lockstep (2,1,1)");
        check(split_pipeline_ring_groups_count(4, 3, sublin) == 4, "ring_groups_count(sublin): C=4 -> 4");
        check(split_pipeline_ring_groups_count(5, 3, sublin) == 3, "ring_groups_count(sublin): C=5 -> 3 (2,2,1)");
        check(split_pipeline_ring_groups_count(6, 3, sublin) == 3, "ring_groups_count(sublin): C=6 -> 3 (2,2,2)");
        check(split_pipeline_ring_groups_count(7, 3, sublin) == 4, "ring_groups_count(sublin): C=7 -> 4 (2,2,2,1)");

        // Steeper 2-slot scaling (18 ms vs 31.5 ms): C=5 automatically switches to 5x1 (90 ms < 94.5 ms)
        SplitPipeStageCost steep{};
        steep.observe(1, 18.0);
        steep.observe(2, 31.5);
        steep.observe(3, 44.0);
        check(split_pipeline_ring_groups_count(4, 3, steep) == 4, "ring_groups_count(steep): C=4 -> 4");
        check(split_pipeline_ring_groups_count(5, 3, steep) == 5, "ring_groups_count(steep): C=5 -> 5 (1,1,1,1,1)");
        check(split_pipeline_ring_groups_count(8, 3, steep) == 4, "ring_groups_count(steep): C=8 -> 4 (2,2,2,2)");

        // Bounded initial m=2 probe when allow_probe == true:
        // Without observations of m=2, C=4 S=3 probes K=3 ((2,1,1)) instead of staying stuck on kPriorSlope.
        SplitPipeStageCost probe_flat{};
        probe_flat.observe(1, 18.0);
        check(probe_flat.want_m2_probe(4, 3), "want_m2_probe: true when seen[2] == 0 and total_slots > n_stages");
        check(!probe_flat.want_m2_probe(3, 3), "want_m2_probe: false when total_slots <= n_stages");
        check(!probe_flat.want_m2_probe(4, 3, /*max_slots_per_group=*/1),
              "want_m2_probe: false when max_slots_per_group < 2");
        check(split_pipeline_ring_groups_count(4, 3, probe_flat, 0, /*allow_probe=*/true) == 3,
              "ring_groups_count(allow_probe): C=4 S=3 probes K=3 ((2,1,1)) before m=2 is measured");
        check(split_pipeline_ring_groups_count(5, 4, probe_flat, 0, /*allow_probe=*/true) == 4,
              "ring_groups_count(allow_probe): C=5 S=4 probes K=4 ((2,1,1,1)) before m=2 is measured");
        // After 2 warm observations of cheap m=2 (21 ms vs 18 ms), K=3 ((2,1,1): 63 ms < 72 ms) wins cleanly.
        probe_flat.observe(2, 21.0);
        probe_flat.observe(2, 21.0);
        check(!probe_flat.want_m2_probe(4, 3), "want_m2_probe: stops after kProbeM2TargetObs warm observations");
        check(split_pipeline_ring_groups_count(4, 3, probe_flat, 0, /*allow_probe=*/true) == 3,
              "ring_groups_count(probe_flat): C=4 S=3 keeps K=3 ((2,1,1)) when m=2 is weight-bound");
        check(split_pipeline_ring_groups_count(5, 3, probe_flat, 0, /*allow_probe=*/true) == 3,
              "ring_groups_count(probe_flat): C=5 S=3 picks K=3 ((2,2,1))");

        // After 2 warm observations of steep m=2 (31.5 ms vs 18 ms), probe ends and switches back to K=4 ((1,1,1,1)).
        SplitPipeStageCost probe_steep{};
        probe_steep.observe(1, 18.0);
        probe_steep.observe(2, 31.5);
        check(probe_steep.want_m2_probe(4, 3), "want_m2_probe: confirms with second warm observation");
        probe_steep.observe(2, 31.5);
        check(!probe_steep.want_m2_probe(4, 3), "want_m2_probe: finished after 2 warm observations");
        check(split_pipeline_ring_groups_count(4, 3, probe_steep, 0, /*allow_probe=*/true) == 4,
              "ring_groups_count(probe_steep): C=4 S=3 settles to K=4 ((1,1,1,1)) when m=2 is steep");

        // Hard launch cap prevents infinite probing even if every m=2 window were cold and never observed.
        SplitPipeStageCost probe_cold{};
        probe_cold.observe(1, 18.0);
        for (int i = 0; i < SplitPipeStageCost::kProbeM2MaxLaunches; ++i) probe_cold.note_m2_launch();
        check(!probe_cold.want_m2_probe(4, 3), "want_m2_probe: stops after kProbeM2MaxLaunches even with seen[2] == 0");
        check(split_pipeline_ring_groups_count(4, 3, probe_cold, 0, /*allow_probe=*/true) == 4,
              "ring_groups_count(probe_cold): falls back to analytical prior after max probe launches");
    }

    {   // GroupPolicy: the groups a round takes follow what the rounds measured
        const auto sim = [](basalt::program::serve::GroupPolicy& pol, const std::function<double(int)>& per_row, int slots, int rounds) {
            int64_t split_rounds = 0;
            double time = 0.0;
            const Rows rows(slots, 2);
            for (int i = 0; i < rounds; ++i) {
                const Groups g = pol.groups(rows, 64, 8);
                split_rounds += g.size() > 1;
                double ms = 0.0;
                int total = 0;
                for (const auto& grp : g) {
                    int r = 0;
                    for (const size_t k : grp) r += rows[k];
                    ms += per_row(r) * r;
                    total += r;
                }
                time += ms;
                pol.observe_round(total, ms);
            }
            return std::make_pair(split_rounds, time / rounds);
        };
        // a window that is cheaper a row when wider (a resident model): one group stays, a split is only tried now and then
        basalt::program::serve::GroupPolicy wide;
        const auto w = sim(wide, [](int r) { return 4.0 - 0.02 * r; }, 8, 960);
        check(w.first <= 960 / 8, "GroupPolicy: a model whose wide window is cheapest keeps one group (tries only)");
        // a window whose cost a row jumps past 12 rows: the round splits once the groups are measured
        basalt::program::serve::GroupPolicy bend;
        const auto b = sim(bend, [](int r) { return r <= 12 ? 2.7 : 4.3; }, 8, 960);
        check(b.first > 960 / 2 && b.second < 16 * 4.3 * 0.9, "GroupPolicy: a window that is dearer a row past a bend splits into groups below it");
        // the costs change with the state: the policy follows
        basalt::program::serve::GroupPolicy drift;
        sim(drift, [](int r) { return r <= 12 ? 2.7 : 4.3; }, 8, 480);
        const auto d = sim(drift, [](int r) { return r <= 12 ? 5.0 : 3.0; }, 8, 960);
        check(d.first < 960 / 2, "GroupPolicy: after the narrow groups turn dear it goes back to one group");
        // one group's mean is from a past state (a window it was dear in) while the split still pays: the retries reach it again
        basalt::program::serve::GroupPolicy stale;
        sim(stale, [](int r) { return r <= 12 ? 2.7 : 4.3; }, 8, 480);
        const auto sl = sim(stale, [](int r) { return r <= 12 ? 3.0 : 2.0; }, 8, 960);
        check(sl.first < 960 / 2, "GroupPolicy: a number the retries skipped over is measured again and one group comes back");
        // a retry that leaves the number it tried clearly behind waits longer before the next: few retries over a long run
        basalt::program::serve::GroupPolicy settled;
        const auto st = sim(settled, [](int r) { return 4.0 - 0.05 * r; }, 8, 2400);
        check(st.first <= 2400 / 24 / 4, "GroupPolicy: retries of a number clearly behind back off");
        // a run's ramp (its slots joining) measures one group dear in the classes it passes through, which its steady rounds do
        // not share: the steady class keeps its own means, and the run's steady rounds take one group
        basalt::program::serve::GroupPolicy ramp;
        const auto rate = [](int total, int groups) {
            if (total < 192) return groups == 1 ? 3.1 : groups == 2 ? 4.1 : 3.8;   // narrow rounds: one group dear
            return groups == 1 ? 5.0 : groups == 2 ? 4.1 : 3.8;
        };
        int64_t steady_split = 0;
        for (int run = 0; run < 3; ++run) {
            for (int i = 0; i < 700; ++i) {   // ramp of 100 rounds, then steady
                const int total = i < 100 ? 60 + i * 2 : 240;
                const Rows rows(30, std::max(2, total / 30));
                const Groups g = ramp.groups(rows, 512, 64);
                int rr = 0;
                for (const int x : rows) rr += x;
                ramp.observe_round(rr, (double) rr / rate(rr, (int) g.size()));
                if (run > 0 && i >= 300) steady_split += g.size() > 1;
            }
        }
        check(steady_split < 2 * 400 / 8, "GroupPolicy: a run's ramp does not keep its steady rounds in a split");
        // every window is in exactly one group within the cap
        basalt::program::serve::GroupPolicy any;
        bool all_sound = true;
        for (int i = 0; i < 200; ++i) {
            const Rows r = {3, 5, 2, 7, 1, 4};
            const Groups g = any.groups(r, 8, 8);
            all_sound = all_sound && sound(r, g, 8);
            any.observe_round(22, 3.0 * 22);
        }
        check(all_sound, "GroupPolicy: every window is in exactly one group within the cap");
    }

    {   // SpecPolicy: the slots draft while drafted rounds give more tokens a ms, and stop where one row a slot gives more
        const auto sim = [](basalt::program::serve::SpecPolicy& pol, double on, double off, int slots, int rounds) {
            int drafted = 0;
            for (int i = 0; i < rounds; ++i) {
                const bool d = pol.draft(slots);
                drafted += d;
                pol.observe(100, 100.0 / (d ? on : off));
            }
            return drafted;
        };
        basalt::program::serve::SpecPolicy pays;
        check(sim(pays, 0.40, 0.30, 4, 640) > 640 * 3 / 4, "SpecPolicy: drafts stay where they pay");
        basalt::program::serve::SpecPolicy costs;
        check(sim(costs, 0.28, 0.35, 8, 640) < 640 / 4, "SpecPolicy: one row a slot where drafts cost more than they return");
        basalt::program::serve::SpecPolicy lone;
        check(sim(lone, 0.1, 0.9, 1, 64) == 64, "SpecPolicy: a lone slot always drafts");
        basalt::program::serve::SpecPolicy drift;
        sim(drift, 0.28, 0.35, 8, 320);
        check(sim(drift, 0.45, 0.30, 8, 640) > 640 / 2, "SpecPolicy: the drafts come back once they pay again");
        basalt::program::serve::SpecPolicy settled;
        check(sim(settled, 0.28, 0.35, 8, 2560) < 2560 / 32 / 2, "SpecPolicy: retries of an arm clearly behind back off");
    }

    {   // DraftCost: MoE unique-expert cost model prunes low-confidence drafts down to 1 row/slot without a floor
        basalt::program::serve::DraftCost dc;
        dc.set_experts(384, 8);
        check(!dc.ready(), "DraftCost: starts uncalibrated");
        check(std::fabs(dc.uniq(1) - 8.0) < 1e-9 && dc.uniq(64) < 384.0 && dc.uniq(64) > dc.uniq(16),
              "DraftCost: uniq(R) models sublinear unique-expert saturation");
        // Invalid observations are ignored and do not poison or calibrate the model
        dc.observe(0, 10.0);
        dc.observe(4, 0.0);
        dc.observe(4, -5.0);
        dc.observe(4, std::numeric_limits<double>::quiet_NaN());
        dc.observe(4, std::numeric_limits<double>::infinity());
        check(!dc.ready(), "DraftCost: invalid observations do not calibrate");
        // Boundary inputs while uncalibrated: empty, cap < n, most == 1, and exploration rounds stay bounded
        check(dc.shares({}, 6, 64).empty(), "DraftCost: empty joint returns empty shares");
        const Joint asym = {{0.95, 0.90, 0.85, 0.80, 0.75}, {0.05, 0.02, 0.01, 0.005, 0.002}};
        check(dc.shares(asym, 6, 1) == Rows({1, 1}), "DraftCost: cap < n leaves 1 row per slot");
        check(dc.shares(asym, 1, 64) == Rows({1, 1}), "DraftCost: most == 1 leaves 1 row per slot");
        for (int r = 0; r < 4; ++r) {
            const Rows ex = dc.shares(asym, 6, 64);
            check(ex.size() == 2 && ex[0] >= 1 && ex[0] <= 6 && ex[1] >= 1 && ex[1] <= 6 && ex[0] + ex[1] <= 64,
                  "DraftCost: uncalibrated exploration stays within [1, most] and cap");
        }
        // Synthetic off-card MoE cost: 8 ms base + 0.15 ms/row + 0.45 ms/unique-expert, 4 ms drafter pass
        const auto true_ms = [&](int r) { return 8.0 + 0.15 * r + 0.45 * dc.uniq(r); };
        for (int i = 0; i < 40; ++i) {
            const int r = 2 + (i % 10) * 4;
            dc.observe(r, true_ms(r));
        }
        dc.observe_draft(4.0);
        check(dc.ready(), "DraftCost: calibrated after 40 windows across widths");
        check(std::fabs(dc.predict(12) - true_ms(12)) / true_ms(12) < 0.05, "DraftCost: NNLS predicts window cost within 5%");
        // One high-confidence slot beside one low-confidence slot: high slot takes full 6-row window, low slot pruned to 1
        const Rows sh = dc.shares(asym, 6, 64);
        check(sh == Rows({6, 1}), "DraftCost: asymmetric slots give high-confidence slot full window and prune junk slot to 1");
        // Zero room (cap == n) returns 1 row per slot
        check(dc.shares(asym, 6, 2) == Rows({1, 1}), "DraftCost: cap == n leaves 1 row per slot");
        // All-junk slots take 0 draft rows (no kSpecMin floor)
        const Joint junk = {{0.05, 0.02, 0.01}, {0.04, 0.01, 0.005}, {0.03, 0.01, 0.005}, {0.02, 0.01, 0.002}};
        check(dc.shares(junk, 6, 64) == Rows({1, 1, 1, 1}), "DraftCost: all low-confidence slots prune to 1 row each");
        // Dense model (0 experts): uniq(R) == 0, NNLS converges without NaN or div-by-zero
        basalt::program::serve::DraftCost dense;
        dense.set_experts(0, 0);
        for (int i = 0; i < 32; ++i) {
            const int r = 2 + (i % 8) * 3;
            dense.observe(r, 5.0 + 0.3 * r);
        }
        check(dense.ready() && std::isfinite(dense.predict(8)) && std::fabs(dense.predict(8) - 7.4) < 0.5,
              "DraftCost: dense (0, 0) model calibrates cleanly");

        // Single-width or 1-row-jitter observations at wide widths must NOT calibrate a degenerate zero-slope model.
        basalt::program::serve::DraftCost single_w;
        single_w.set_experts(384, 8);
        for (int i = 0; i < 40; ++i) single_w.observe(30, true_ms(30));
        check(!single_w.ready(), "DraftCost: single observed width never locks in a degenerate constant fit");
        single_w.observe(29, true_ms(29));
        check(!single_w.ready(), "DraftCost: 1-row jitter at wide width does not lock in prematurely");

        // Narrow room edge cases (room == 0, 1, 2) stay bounded and R in {2, 3} still calibrates.
        {
            basalt::program::serve::DraftCost narrow;
            narrow.set_experts(384, 8);
            const Joint r0 = {{}, {}};
            check(narrow.shares(r0, 6, 64) == Rows({1, 1}), "DraftCost: room == 0 returns 1 row per slot");
            const Joint r1 = {{0.8}, {}};
            const Joint r2 = {{0.8}, {0.7}};
            for (int i = 0; i < 6; ++i) {
                const Rows s1 = narrow.shares(r1, 2, 3);
                const Rows s2 = narrow.shares(r2, 2, 4);
                check(s1[0] + s1[1] >= 2 && s1[0] + s1[1] <= 3, "DraftCost: room == 1 probes stay in bounds");
                check(s2[0] + s2[1] >= 2 && s2[0] + s2[1] <= 4, "DraftCost: room == 2 probes stay in bounds");
            }
            for (int i = 0; i < 30; ++i) narrow.observe(i % 2 == 0 ? 2 : 3, i % 2 == 0 ? true_ms(2) : true_ms(3));
            check(narrow.ready(), "DraftCost: narrow R in {2, 3} still calibrates cleanly");
        }

        // Concurrency transition (C=2 -> C=5): model calibrated at C=2 extrapolates smoothly and adapts to C=5.
        {
            basalt::program::serve::DraftCost trans;
            trans.set_experts(384, 8);
            trans.observe_draft(5.0);
            const auto partial_ms = [&](int r) { return 20.0 + 0.2 * r + 0.50 * trans.uniq(r); };
            for (int i = 0; i < 32; ++i) {
                const int r = 2 + (i % 4) * 3;   // C=2 widths: 2, 5, 8, 11
                trans.observe(r, partial_ms(r));
            }
            check(trans.ready(), "DraftCost: calibrated at C=2");
            const Joint c5(5, {0.85, 0.65, 0.45, 0.28, 0.16});
            const Rows sh = trans.shares(c5, 6, 64);
            int sum_r = 0;
            for (int r : sh) sum_r += r;
            check(sum_r < 30 && sum_r >= 10, "DraftCost: C=2 calibration extrapolates to prune C=5 cleanly");
        }

        // Paired structured calibration probes warm bounded graph buckets and calibrate accurately even when every
        // first-seen row width is skipped as window_cold().
        basalt::program::serve::DraftCost cold_sim;
        cold_sim.set_experts(384, 8);
        cold_sim.observe_draft(5.0);
        const auto partial_ms = [&](int r) { return 20.0 + 0.2 * r + 0.50 * cold_sim.uniq(r); };
        const Joint c5_joint(5, {0.85, 0.65, 0.45, 0.28, 0.16});
        std::vector<int> warm_widths;
        int cal_round = 0;
        for (int rd = 1; rd <= 48; ++rd) {
            const Rows sh = cold_sim.shares(c5_joint, 6, 64);
            int total_r = 0;
            for (int r : sh) total_r += r;
            const bool cold = std::find(warm_widths.begin(), warm_widths.end(), total_r) == warm_widths.end();
            if (cold) warm_widths.push_back(total_r);
            else cold_sim.observe(total_r, partial_ms(total_r));
            if (cold_sim.ready() && cal_round == 0) cal_round = rd;
        }
        check(cal_round > 0 && cal_round <= 36, "DraftCost: paired probes calibrate quickly despite cold first captures");
        check(warm_widths.size() <= 6, "DraftCost: paired probes warm a small bounded set of graph buckets");
        check(std::fabs(cold_sim.predict(15) - partial_ms(15)) / partial_ms(15) < 0.05,
              "DraftCost: cold-skipped paired calibration predicts partial-VRAM cost within 5%");
        const Rows pruned_c5 = cold_sim.shares(c5_joint, 6, 64);
        int pruned_total = 0;
        for (int r : pruned_c5) pruned_total += r;
        check(pruned_total < 30 && pruned_total >= 10,
              "DraftCost: partial-VRAM C=5 prunes low-value tail rows instead of running all 30");

        // should_use_draft_cost gating: partial-VRAM single-GPU hosts on by default; high-hit/full-VRAM,
        // split-pipeline, reproducible, and non-drafting hosts stay untouched.
        using basalt::program::serve::should_use_draft_cost;
        check(should_use_draft_cost(false, 6, false, false, true, 384, 0.55),
              "should_use_draft_cost: partial-VRAM single-GPU measured MoE enabled by default");
        check(should_use_draft_cost(false, 6, false, true, false, 384, 0.55),
              "should_use_draft_cost: partial-VRAM single-GPU full-draft MoE enabled by default");
        check(!should_use_draft_cost(false, 6, false, false, true, 384, 0.0),
              "should_use_draft_cost: full-VRAM host stays untouched");
        check(!should_use_draft_cost(false, 6, false, false, true, 384, 0.10),
              "should_use_draft_cost: high-hit (>85% resident) host stays untouched");
        check(!should_use_draft_cost(false, 6, true, false, true, 384, 0.35),
              "should_use_draft_cost: split-pipeline host stays untouched");
        check(!should_use_draft_cost(true, 6, false, false, true, 384, 0.55),
              "should_use_draft_cost: --reproducible stays untouched");
        check(!should_use_draft_cost(false, 1, false, false, true, 384, 0.55),
              "should_use_draft_cost: non-drafting session stays untouched");
        check(!should_use_draft_cost(false, 6, false, false, false, 384, 0.55),
              "should_use_draft_cost: model opting out of measured/full-draft stays untouched");
        check(should_use_draft_cost(false, 6, false, true, false, 0, 0.0, /*force_full_draft=*/true),
              "should_use_draft_cost: explicit full-draft override still works");

        // Same-slot temporal expert locality + exact active-set NNLS:
        // High-acceptance (84-91% conditional) drafts at C=6 must NOT be over-pruned when same-slot drafts share
        // expert locality (rho < 1) across mixed concurrencies or a C=2 -> C=6 ramp.
        {
            const Joint high_acc_c6(6, {0.907, 0.907 * 0.882, 0.907 * 0.882 * 0.874,
                                        0.907 * 0.882 * 0.874 * 0.855, 0.907 * 0.882 * 0.874 * 0.855 * 0.843});
            const Joint high_acc_c2(2, high_acc_c6[0]);
            const auto corr_ms = [](int n_slots, int rows, double rho) {
                const double eff = (double) n_slots + rho * (double) (rows - n_slots);
                const double u = 384.0 * (1.0 - std::pow(1.0 - 8.0 / 384.0, eff));
                return 12.0 + 0.25 * (double) rows + 4.5 * u;
            };

            // 1. Mixed concurrencies C=2..6 with rho=0.35: recovers rho and keeps all 30/30 draft rows at C=6.
            basalt::program::serve::DraftCost mixed;
            mixed.set_experts(384, 8);
            mixed.observe_draft(4.0);
            for (int n = 2; n <= 6; ++n) {
                for (int frac = 0; frac <= 3; ++frac) {
                    const int d = (5 * n * frac) / 3;
                    for (int rep = 0; rep < 3; ++rep) mixed.observe(n, n + d, corr_ms(n, n + d, 0.35));
                }
            }
            check(mixed.ready(), "DraftCost: calibrated across mixed concurrencies");
            check(mixed.rho() <= 0.50, "DraftCost: selects correlated rho <= 0.50 for same-slot locality");
            check(std::fabs(mixed.predict(6, 36) - corr_ms(6, 36, 0.35)) / corr_ms(6, 36, 0.35) < 0.03,
                  "DraftCost: correlated prediction at C=6 R=36 within 3%");
            const Rows sh6 = mixed.shares(high_acc_c6, 6, 64);
            int sum6 = 0;
            for (int r : sh6) sum6 += r;
            check(sum6 == 36, "DraftCost: keeps full 36 rows (all pos 1..5 drafts) for 84-91% accepted C=6");

            // 2. C=2 -> C=6 online transition: avoids the 1D linear-slope over-pruning death spiral and converges
            //    to full 36 rows (all 30 drafts) at C=6.
            basalt::program::serve::DraftCost ramp;
            ramp.set_experts(384, 8);
            ramp.observe_draft(4.0);
            for (int rd = 0; rd < 60; ++rd) {
                const Rows sh = ramp.shares(high_acc_c2, 6, 64);
                int total = 0;
                for (int r : sh) total += r;
                ramp.observe(2, total, corr_ms(2, total, 0.35));
            }
            check(ramp.ready(), "DraftCost: calibrated at C=2 before C=6 ramp");
            int final_c6_rows = 0;
            for (int rd = 0; rd < 60; ++rd) {
                const Rows sh = ramp.shares(high_acc_c6, 6, 64);
                int total = 0;
                for (int r : sh) total += r;
                ramp.observe(6, total, corr_ms(6, total, 0.35));
                final_c6_rows = total;
            }
            check(final_c6_rows == 36, "DraftCost: C=2 -> C=6 transition keeps all 36 rows instead of over-pruning");
            check(ramp.rho() <= 0.50, "DraftCost: C=2 -> C=6 transition learns same-slot locality rho");

            // 3. Exact active-set NNLS recovers saturating U(R) without inflating linear slope b on collinear R in {2..12}.
            basalt::program::serve::DraftCost exact;
            exact.set_experts(384, 8);
            const auto indep_ms = [&](int r) { return 12.0 + 0.25 * (double) r + 4.5 * exact.uniq(r); };
            for (int rep = 0; rep < 8; ++rep) {
                for (int r : {2, 5, 8, 12}) exact.observe(r, indep_ms(r));
            }
            check(exact.ready(), "DraftCost: collinear R in {2,5,8,12} calibrates");
            check(std::fabs(exact.predict(36) - indep_ms(36)) / indep_ms(36) < 0.05,
                  "DraftCost: exact active-set NNLS extrapolates saturating U(36) within 5% from R<=12");
        }
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
