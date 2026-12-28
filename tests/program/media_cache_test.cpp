#include "program/serve/loop_guard.hpp"
#include "program/serve/media_cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {
struct Block {
    std::shared_ptr<const std::vector<float>> rows;
    int metadata = 0;
};
Block make(int n) { return {std::make_shared<const std::vector<float>>(4, (float) n), n}; }

int run_loop_and_logit_guard_cases() {
    using basalt::program::serve::DegenerateLoopGuard;
    using basalt::program::serve::LogitGuardResult;
    using basalt::program::serve::sanitize_logits;
    int failures = 0;
    const auto check = [&](bool ok, const char* text) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", text);
        if (!ok) ++failures;
    };

    // 1. Logit NaN/+Inf guard preserves finite values and -Inf masks while sanitizing NaN/+Inf.
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        const float pinf = std::numeric_limits<float>::infinity();
        const float nanv = std::nanf("");
        std::vector<float> lg = {1.5f, ninf, nanv, pinf, -2.0f};
        const LogitGuardResult r = sanitize_logits(lg.data(), lg.size());
        check(r.nonfinite == 2 && !r.all_nonfinite && lg[0] == 1.5f && std::isinf(lg[1]) && lg[1] < 0.f &&
                  std::isinf(lg[2]) && lg[2] < 0.f && std::isinf(lg[3]) && lg[3] < 0.f && lg[4] == -2.0f,
              "sanitize_logits clamps NaN/+Inf to -Inf and keeps finite/-Inf intact");

        std::vector<float> all_bad = {nanv, pinf, ninf};
        const LogitGuardResult rb = sanitize_logits(all_bad.data(), all_bad.size());
        check(rb.nonfinite == 2 && rb.all_nonfinite, "sanitize_logits flags all-nonfinite logit rows");
    }

    // 2. DegenerateLoopGuard: never fires on normal long non-repeating reasoning/code (10,000 tokens).
    {
        std::mt19937 rng(12345);
        std::vector<int32_t> toks(10000);
        for (int32_t& t : toks) t = (int32_t) (rng() % 50000);
        DegenerateLoopGuard g(/*think_close=*/99999);
        bool fired = false;
        for (size_t i = 0; i < toks.size(); i += 8) {
            const int w = (int) std::min<size_t>(8, toks.size() - i);
            if (g.check_window(toks.data() + i, w).cut >= 0) {
                fired = true;
                break;
            }
            g.commit(toks.data() + i, w);
        }
        check(!fired, "loop guard stays silent on 10,000 normal reasoning tokens");
    }

    // 3. Thinking short cycle: period 3 requires 64 warm-in + 3 base + 256 repeated tokens when starts_in_think=true.
    {
        std::vector<int32_t> toks;
        for (int i = 0; i < 64; ++i) toks.push_back(1000 + i);
        for (int i = 0; i < 3 + 260; ++i) toks.push_back(10 + (i % 3));
        auto fire_pos = [&](int step) -> int {
            DegenerateLoopGuard g(/*think_close=*/99999, nullptr, 0, /*starts_in_think=*/true);
            for (size_t i = 0; i < toks.size(); i += (size_t) step) {
                const int w = (int) std::min<size_t>((size_t) step, toks.size() - i);
                const auto m = g.check_window(toks.data() + i, w);
                if (m.cut >= 0) {
                    if (!m.in_think || m.period != 3) return -2;
                    return (int) i + m.cut + 1;
                }
                g.commit(toks.data() + i, w);
            }
            return -1;
        };
        const int want = 64 + 3 + 256;
        check(fire_pos(1) == want && fire_pos(6) == want && fire_pos(12) == want,
              "thinking short cycle fires at exact same token across window widths 1, 6, 12");

        // Default starts_in_think=false (e.g. reasoning_effort=none / closed think) uses 512 threshold, not 256.
        DegenerateLoopGuard closed_g(/*think_close=*/99999);
        bool false_pos = false;
        for (size_t i = 0; i < toks.size(); i += 8) {
            const int w = (int) std::min<size_t>(8, toks.size() - i);
            if (closed_g.check_window(toks.data() + i, w).cut >= 0) {
                false_pos = true;
                break;
            }
            closed_g.commit(toks.data() + i, w);
        }
        check(!closed_g.think_open() && !false_pos,
              "default starts_in_think=false keeps 512-token answer threshold even when think_close is set");
    }

    // 4. Answer short cycle requires higher threshold (512 repeated tokens) and transitions cleanly after </think>.
    {
        std::vector<int32_t> toks;
        for (int i = 0; i < 10; ++i) toks.push_back(2000 + i);
        toks.push_back(99999);   // </think>
        const size_t ans0 = toks.size();
        for (int i = 0; i < 64; ++i) toks.push_back(3000 + i);
        for (int i = 0; i < 4 + 520; ++i) toks.push_back(20 + (i % 4));
        DegenerateLoopGuard g(/*think_close=*/99999, nullptr, 0, /*starts_in_think=*/true);
        int hit = -1;
        bool in_think = true;
        uint32_t period = 0;
        for (size_t i = 0; i < toks.size(); i += 7) {
            const int w = (int) std::min<size_t>(7, toks.size() - i);
            const auto m = g.check_window(toks.data() + i, w);
            if (m.cut >= 0) {
                hit = (int) i + m.cut + 1;
                in_think = m.in_think;
                period = m.period;
                break;
            }
            g.commit(toks.data() + i, w);
        }
        check(hit == (int) (ans0 + 64 + 4 + 512) && !in_think && period == 4,
              "answer short cycle transitions past </think> and uses 512-token threshold");
    }

    // 5. Long verbatim passage cycle: period 100 fires after 1024 repeated tokens; window-size invariant.
    {
        std::mt19937 rng(777);
        std::vector<int32_t> toks;
        for (int i = 0; i < 500; ++i) toks.push_back((int32_t) (rng() % 40000));
        std::vector<int32_t> passage(100);
        for (int32_t& t : passage) t = (int32_t) (40000 + (rng() % 10000));
        while (toks.size() < 2500) toks.push_back(passage[(toks.size() - 500) % 100]);

        auto fire_pos = [&](int step) -> int {
            DegenerateLoopGuard g;
            for (size_t i = 0; i < toks.size(); i += (size_t) step) {
                const int w = (int) std::min<size_t>((size_t) step, toks.size() - i);
                const auto m = g.check_window(toks.data() + i, w);
                if (m.cut >= 0) return m.period == 100 ? (int) i + m.cut + 1 : -2;
                g.commit(toks.data() + i, w);
            }
            return -1;
        };
        const int want = 500 + 100 + 1024;
        check(fire_pos(1) == want && fire_pos(6) == want && fire_pos(16) == want,
              "long verbatim cycle (period=100) fires at exact same token across window widths");
    }

    // 6. Multi-token think_close_seq transitions from thinking to answer phase cleanly.
    {
        const int32_t close_seq[3] = {701, 702, 703};
        DegenerateLoopGuard g(-1, close_seq, 3, /*starts_in_think=*/true);
        const int32_t seq[5] = {10, 701, 702, 703, 20};
        g.commit(seq, 5);
        check(!g.think_open(), "multi-token think_close_seq exits thinking phase");
    }

    return failures;
}
}  // namespace

int run_media_cache_test() {
    using basalt::program::serve::MediaCache;
    using basalt::program::serve::embeddings_finite;
    int failures = 0;
    const auto check = [&](bool ok, const char* text) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", text);
        if (!ok) ++failures;
    };
    MediaCache<Block> cache(32);
    const auto a = cache.put(make(1));
    const auto b = cache.put(make(2));
    Block held, found;
    check(cache.get(a, held) && held.metadata == 1, "handle resolves immutable rows and metadata");
    const auto c = cache.put(make(3));
    check(!cache.get(b, found) && cache.get(a, found) && cache.get(c, found), "lookup refreshes LRU before eviction");
    cache.put(make(4));
    cache.put(make(5));
    check(!cache.get(a, found) && (*held.rows)[0] == 1, "eviction leaves in-flight request ownership intact");
    Block oversized{std::make_shared<const std::vector<float>>(9), 9};
    check(cache.put(oversized).empty(), "oversized records use legacy bytes");
    MediaCache<Block> restarted(32);
    const auto fresh = restarted.put(make(1));
    check(fresh != a && !restarted.get(a, found), "restart does not resolve an old process handle");
    check(!cache.get("unknown", found), "unknown handle misses");

    // NaN/Inf embedding rejection.
    {
        const float finite_vals[2] = {0.25f, -0.5f};
        const float nan_vals[2] = {0.25f, std::nanf("")};
        const float inf_vals[2] = {0.25f, std::numeric_limits<float>::infinity()};
        check(embeddings_finite(finite_vals, 2) && embeddings_finite(nullptr, 0) && !embeddings_finite(nullptr, 1) &&
                  !embeddings_finite(nan_vals, 2) && !embeddings_finite(inf_vals, 2),
              "embeddings_finite rejects NaN, Inf, and null non-empty spans");
        Block bad_block{std::make_shared<const std::vector<float>>(std::vector<float>{1.f, std::nanf("")}), 99};
        check(cache.put(bad_block, "tenant-a").empty(), "MediaCache refuses to cache non-finite embeddings");
    }

    // Tenant cache_scope isolation and zero-re-encode continuation reuse.
    {
        MediaCache<Block> scoped(4096);
        const uint8_t img_a[] = {0x89, 'P', 'N', 'G', 1, 2, 3, 4};
        const uint8_t img_b[] = {0x89, 'P', 'N', 'G', 1, 2, 3, 5};
        const std::string ha = scoped.put_encoded("tenant-a", img_a, sizeof img_a, make(11));
        const std::string hb = scoped.put_encoded("tenant-b", img_a, sizeof img_a, make(22));
        check(!ha.empty() && !hb.empty() && ha != hb, "distinct scopes store independent handles for identical bytes");

        // Exact-byte reuse within same scope returns the existing handle without re-encoding.
        std::string hit_id;
        Block hit_blk;
        check(scoped.get_encoded("tenant-a", img_a, sizeof img_a, hit_id, hit_blk) && hit_id == ha &&
                  hit_blk.metadata == 11,
              "same-scope exact bytes hit cached embedding (zero re-encode)");
        check(!scoped.get_encoded("tenant-a", img_b, sizeof img_b, hit_id, hit_blk),
              "1-byte image difference misses exact-byte cache");
        check(!scoped.get_encoded("tenant-c", img_a, sizeof img_a, hit_id, hit_blk),
              "cross-scope exact-byte lookup misses");

        // Handle lookup enforces tenant scope isolation (no cross-tenant or unscoped leak).
        check(scoped.get(ha, "tenant-a", found) && found.metadata == 11, "scoped handle resolves for owning tenant");
        check(!scoped.get(ha, "tenant-b", found), "scoped handle refuses cross-tenant lookup");
        check(!scoped.get(ha, found), "scoped handle refuses unscoped lookup");

        // erase_scope drops only the targeted tenant.
        scoped.erase_scope("tenant-a");
        check(!scoped.get(ha, "tenant-a", found) && scoped.get(hb, "tenant-b", found) && found.metadata == 22,
              "erase_scope drops only the targeted tenant");
    }

    failures += run_loop_and_logit_guard_cases();
    return failures;
}
