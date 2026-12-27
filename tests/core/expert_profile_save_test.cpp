// --expert-profile-save's profile - rank_learned_profile's order (resident first, then the counted routing, then
// the profile the engine started from) and write_expert_profile's file, byte for byte the profile format,
// read back by read_expert_profile.  CPU only: no device is touched.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/profile_learning.hpp"
#include "tier_profile.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    {
        const std::vector<int32_t> prior_order = {4, 3, 0, 2, 1, 5};
        const uint64_t bytes[] = {16, 16, 32, 32, 16, 32};
        const uint64_t counts[] = {2, 9, 6, 0, 2, 6};
        auto order = prior_order;
        basalt::core::rank_by_lookups(order, counts, [&](int e) { return bytes[e]; });
        check(order == std::vector<int32_t>{1, 2, 4, 5, 0, 3}, "equal-size experts by lookups, prior order on ties");
        for (size_t i = 0; i < order.size(); ++i)
            check(bytes[order[i]] == bytes[prior_order[i]], "prefix budgets preserved");
        const uint64_t cold[6] = {};
        basalt::core::rank_by_lookups(order, cold, [](int) { return 16; });
        check(order == std::vector<int32_t>{1, 2, 4, 5, 0, 3}, "cold restart preserves the saved ranking");
    }
    using Pair = std::pair<int32_t, int32_t>;
    const int64_t L = 3, E = 4;   // 12 pairs, index = layer * 4 + expert
    std::vector<uint8_t> resident(12, 0);
    resident[5] = 1;              // (1, 1)
    resident[2] = 1;              // (0, 2)
    std::vector<double> heat(12, 0.0);
    heat[2] = 1.0;
    heat[5] = 7.0;
    heat[11] = 9.0;               // (2, 3): the hottest, but not resident
    heat[0] = 3.0;
    const std::vector<Pair> prior = {{2, 0}, {1, 3}, {0, 1}};   // a profile that ranks three pairs
    const std::vector<Pair> r = basalt::core::rank_learned_profile(L, E, resident, heat, prior);
    check(r.size() == 12, "every pair is ranked");
    const std::vector<Pair> head = {{1, 1}, {0, 2}, {2, 3}, {0, 0}, {2, 0}, {1, 3}, {0, 1}, {0, 3}};
    for (size_t i = 0; i < head.size() && i < r.size(); ++i)
        check(r[i] == head[i], "resident by heat, then the rest by heat, then the prior, then the index");
    // no counts at all: the resident ones, then the prior's order
    const std::vector<Pair> r0 = basalt::core::rank_learned_profile(L, E, resident, {}, prior);
    check(r0.size() == 12 && r0[0] == Pair(0, 2) && r0[1] == Pair(1, 1) && r0[2] == Pair(2, 0) &&
          r0[3] == Pair(1, 3) && r0[4] == Pair(0, 1) && r0[5] == Pair(0, 0), "without heat: resident, then prior");

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "profile_save_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "learned.bin").string();
    std::string err;
    check(basalt::core::write_expert_profile(path, L, E, r, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    // the profile format's bytes for the same ranking
    std::vector<uint8_t> want;
    auto u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (v >> (8 * b))); };
    auto u16 = [&](uint32_t v) { want.push_back((uint8_t) v); want.push_back((uint8_t) (v >> 8)); };
    for (uint32_t v : {1u, 3u, 4u, 12u, 12u}) u32(v);
    for (const Pair& p : r) { u16((uint32_t) p.first); u16((uint32_t) p.second); }
    std::vector<int32_t> table(12, -1);
    for (size_t i = 0; i < r.size(); ++i) table[(size_t) (r[i].first * E + r[i].second)] = (int32_t) i;
    for (int32_t v : table) u32((uint32_t) v);
    std::vector<uint8_t> got(want.size() + 1);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        got.resize(std::fread(got.data(), 1, got.size(), f));
        std::fclose(f);
    }
    check(got == want, "the file is the profile format, byte for byte");
    std::vector<Pair> back;
    int64_t slots = 0;
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r && slots == 12,
          "read back by the loader");
    // a second save replaces the first (the rename over an existing file)
    check(basalt::core::write_expert_profile(path, L, E, r0, err), "written again");
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r0, "replaced");
    check(!basalt::core::write_expert_profile(path, L, E, {{3, 0}}, err), "a pair out of range is refused");
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r0,
          "a refused save keeps the file");

    // periodic interval check (short --expert-profile-save-every) and in-flight residency overlay
    {
        using Clock = std::chrono::steady_clock;
        namespace qs = basalt::models::qwen4exp::serve;
        const auto t0 = Clock::now();
        check(!qs::profile_save_due(false, 0.0001, t0, t0 + std::chrono::milliseconds(50)),
              "disabled profile save never triggers");
        check(!qs::profile_save_due(true, 0.0, t0, t0 + std::chrono::hours(1)),
              "zero interval stays exit-only");
        check(!qs::profile_save_due(true, 0.001, t0, t0 + std::chrono::milliseconds(10)),
              "save waits for short interval to elapse");
        check(qs::profile_save_due(true, 0.0001, t0, t0 + std::chrono::milliseconds(10)),
              "save fires once short interval elapses");

        struct FakeSwap { int32_t layer, in, out, lout; };
        // host_res has (0,2) and (1,1) resident
        std::vector<int32_t> host_res(12, basalt::core::kNotResident);
        host_res[2] = 0;
        host_res[5] = 1;

        // xq_stage == 1: (0,2) is being evicted for hot (2,3)
        const std::vector<FakeSwap> s1 = {{2, 3, 2, 0}};
        const auto res1 = qs::profile_residency(E, host_res, {}, 1, s1, {}, {}, 0);
        check(res1[2] == 0 && res1[5] == 1 && res1[11] == 1,
              "stage 1 clears evicted victim and marks incoming resident");

        // xq_stage == 2: victim already cleared from host_res; (2,3) succeeded, (0,0) copy failed; (1,3) returning via loan
        std::vector<int32_t> host_res2(12, basalt::core::kNotResident);
        host_res2[5] = 1;
        const std::vector<FakeSwap> s2 = {{2, 3, 2, 0}, {0, 0, 1, 0}};
        const std::vector<uint8_t> ok2 = {1, 0};
        const std::vector<std::pair<int32_t, int32_t>> loans = {{5, 1}, {7, 2}};
        const auto res2 = qs::profile_residency(E, host_res2, {{1, 3}}, 2, s2, ok2, loans, 1);
        check(res2[11] == 1 && res2[0] == 0 && res2[7] == 1 && res2[1] == 1 && res2[5] == 1,
              "stage 2 keeps successful xq arrival, skips failed copy, overlays pending and unpublished loans");
        const auto ranked2 = basalt::core::rank_learned_profile(L, E, res2, heat, prior);
        check(!ranked2.empty() && ranked2[0] == Pair(2, 3),
              "in-flight xq hot expert ranks ahead of colder resident experts");
    }

    // Read-only model mount + separate writable cache directory for --expert-profile-save
    {
        const std::filesystem::path ro_model_dir = dir / "ro_models";
        const std::filesystem::path cache_dir = dir / "cache";
        std::filesystem::create_directories(ro_model_dir);
        std::filesystem::create_directories(cache_dir);
        const std::filesystem::path model_file = ro_model_dir / "deepseek41.basalt";
        const std::filesystem::path shard_file = ro_model_dir / "deepseek41-00002-of-00002.basalt";
        {
            std::FILE* mf = std::fopen(model_file.string().c_str(), "wb");
            check(mf != nullptr, "created dummy model file");
            if (mf) {
                std::fwrite("model", 1, 5, mf);
                std::fclose(mf);
            }
            std::FILE* sf = std::fopen(shard_file.string().c_str(), "wb");
            check(sf != nullptr, "created dummy shard file");
            if (sf) {
                std::fwrite("shard", 1, 5, sf);
                std::fclose(sf);
            }
        }
        std::error_code perm_ec;
        const auto ro_perms = std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec |
                              std::filesystem::perms::group_read | std::filesystem::perms::group_exec |
                              std::filesystem::perms::others_read | std::filesystem::perms::others_exec;
        std::filesystem::permissions(ro_model_dir, ro_perms, std::filesystem::perm_options::replace, perm_ec);

        const std::vector<std::string> shards = {model_file.string(), shard_file.string()};
        const std::string cache_prof = (cache_dir / "deepseek41.prof").string();
        auto non_empty = [](const std::string& p) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(p, ec);
            return !ec && sz > 0;
        };

        // 1. Cold start: cache profile does not exist yet -> effective_profile stays empty, save targets cache_dir.
        std::string eff, out_save, rerr;
        double out_min = 0.0;
        check(basalt::core::resolve_expert_profile_save(true, model_file.string(), shards, cache_prof, 10.0,
                                                        eff, out_save, out_min, non_empty, rerr),
              "cold start resolves cache profile save cleanly");
        check(eff.empty() && out_save == cache_prof && out_min == 10.0,
              "cold start keeps effective profile empty and targets cache path");

        // 2. Save learned profile into writable cache dir while model dir is read-only.
        std::string werr;
        check(basalt::core::write_expert_profile(out_save, L, E, r, werr),
              "writes learned profile to cache dir without touching RO model dir");
        check(!std::filesystem::exists(out_save + ".tmp"), "cache dir leaves no .tmp file");
        size_t ro_entries = 0;
        for (const auto& entry : std::filesystem::directory_iterator(ro_model_dir)) {
            (void) entry;
            ++ro_entries;
        }
        check(ro_entries == 2, "read-only model dir remains untouched (no profile or .tmp written there)");

        // 3. Warm restart: picks up the saved profile from cache_dir automatically.
        eff.clear();
        out_save.clear();
        out_min = 0.0;
        check(basalt::core::resolve_expert_profile_save(true, model_file.string(), shards, cache_prof, 5.0,
                                                        eff, out_save, out_min, non_empty, rerr),
              "warm restart resolves saved cache profile");
        check(eff == cache_prof && out_save == cache_prof && out_min == 5.0,
              "warm restart loads saved profile from cache dir");

        // 4. Explicit --expert-profile takes precedence over the saved file at startup.
        eff = "/explicit/custom.prof";
        out_save.clear();
        check(basalt::core::resolve_expert_profile_save(true, model_file.string(), shards, cache_prof, 5.0,
                                                        eff, out_save, out_min, non_empty, rerr),
              "explicit --expert-profile resolves cleanly");
        check(eff == "/explicit/custom.prof" && out_save == cache_prof,
              "explicit --expert-profile wins at startup while saving still targets cache dir");

        // 5. Refuses to overwrite the model file or any shard.
        eff.clear();
        out_save.clear();
        check(!basalt::core::resolve_expert_profile_save(true, model_file.string(), shards, model_file.string(), 5.0,
                                                         eff, out_save, out_min, non_empty, rerr),
              "refuses to overwrite main model file");
        check(!basalt::core::resolve_expert_profile_save(true, model_file.string(), shards, shard_file.string(), 5.0,
                                                         eff, out_save, out_min, non_empty, rerr),
              "refuses to overwrite model shard");

        // 6. Non-serve mode ignores --expert-profile-save.
        eff.clear();
        out_save.clear();
        out_min = 0.0;
        check(basalt::core::resolve_expert_profile_save(false, model_file.string(), shards, cache_prof, 5.0,
                                                        eff, out_save, out_min, non_empty, rerr),
              "non-serve mode succeeds without enabling profile save");
        check(eff.empty() && out_save.empty() && out_min == 0.0,
              "non-serve mode does not activate profile loading or saving");

        // 7. Unwritable target path fails cleanly without leaving a temp file.
        const std::string bad_target = (dir / "missing_parent" / "learned.prof").string();
        std::string bad_err;
        check(!basalt::core::write_expert_profile(bad_target, L, E, r, bad_err) && !bad_err.empty(),
              "missing parent directory fails cleanly with error");
        check(!std::filesystem::exists(bad_target + ".tmp"), "failed save leaves no .tmp file");

        // If the OS enforces directory read-only permissions for the current user, verify write to RO model dir fails.
        const std::string ro_probe = (ro_model_dir / "probe.tmp").string();
        if (std::FILE* pf = std::fopen(ro_probe.c_str(), "wb")) {
            std::fclose(pf);
            std::filesystem::remove(ro_probe, perm_ec);
        } else {
            const std::string ro_target = (ro_model_dir / "learned.prof").string();
            std::string ro_err;
            check(!basalt::core::write_expert_profile(ro_target, L, E, r, ro_err) && !ro_err.empty(),
                  "writing profile into read-only model dir fails cleanly");
            check(!std::filesystem::exists(ro_target) && !std::filesystem::exists(ro_target + ".tmp"),
                  "failed write into read-only model dir leaves no artifacts");
        }

        // Restore writable permissions before cleanup.
        std::filesystem::permissions(ro_model_dir, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::add, perm_ec);
    }

    std::filesystem::remove_all(dir);
    if (fails == 0) std::puts("expert_profile_save_test: OK");
    return fails == 0 ? 0 : 1;
}
