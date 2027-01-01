// tests/kernels/cpu/pool_schedule_test.cpp - CPU unit tests for LPT job sorting, L3-group normalization/round-robin
// ordering, granularity-aligned group partitioning, and live grouped ExpertPool execution (run_split_multi_native and
// start/finish_split_multi_native).
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        g_fail = 1;
    }
}

void test_lpt_sorting() {
    using basalt::kernels::cpu::ExpertJobMulti;
    using basalt::kernels::cpu::sort_jobs_lpt;

    // Empty and single are safe no-ops.
    sort_jobs_lpt(nullptr, 0);
    ExpertJobMulti one{};
    one.nt = 3;
    sort_jobs_lpt(&one, 1);
    check(one.nt == 3, "sort_jobs_lpt: single element unchanged");

    // Ascending order (worst-case prefill input) with ties to verify stability.
    std::vector<ExpertJobMulti> jobs(7);
    const int nts[7] = {1, 2, 1, 8, 4, 8, 2};
    float outs[7] = {};
    for (int i = 0; i < 7; ++i) {
        jobs[(size_t) i].nt = nts[i];
        jobs[(size_t) i].blob = reinterpret_cast<const uint8_t*>((uintptr_t) (0x1000u + (uintptr_t) i * 64u));
        jobs[(size_t) i].out[0] = &outs[i];
    }
    sort_jobs_lpt(jobs.data(), (int) jobs.size());

    const int expect_nt[7] = {8, 8, 4, 2, 2, 1, 1};
    const int expect_idx[7] = {3, 5, 4, 1, 6, 0, 2};
    bool ok = true;
    for (int i = 0; i < 7; ++i) {
        const auto expected_blob = reinterpret_cast<const uint8_t*>((uintptr_t) (0x1000u + (uintptr_t) expect_idx[i] * 64u));
        if (jobs[(size_t) i].nt != expect_nt[i] || jobs[(size_t) i].blob != expected_blob ||
            jobs[(size_t) i].out[0] != &outs[expect_idx[i]]) {
            ok = false;
            break;
        }
    }
    check(ok, "sort_jobs_lpt: descending nt with stable tie-breaking and preserved pointers");

    // Already-sorted input stays identical.
    sort_jobs_lpt(jobs.data(), (int) jobs.size());
    bool still_ok = true;
    for (int i = 0; i < 7; ++i) {
        if (jobs[(size_t) i].nt != expect_nt[i] || jobs[(size_t) i].out[0] != &outs[expect_idx[i]]) still_ok = false;
    }
    check(still_ok, "sort_jobs_lpt: idempotent on already-sorted input");
}

void test_l3_groups_and_round_robin() {
    using basalt::kernels::cpu::normalize_l3_groups;
    using basalt::kernels::cpu::round_robin_group_assignment;

    // 4-CCD EPYC layout with 2-way SMT (physical cores 0..31, SMT siblings 32..63), host core 0 excluded.
    std::vector<std::vector<int>> raw_4ccd = {
        {0, 1, 2, 3, 4, 5, 6, 7, 32, 33, 34, 35, 36, 37, 38, 39},
        {8, 9, 10, 11, 12, 13, 14, 15, 40, 41, 42, 43, 44, 45, 46, 47},
        {16, 17, 18, 19, 20, 21, 22, 23, 48, 49, 50, 51, 52, 53, 54, 55},
        {24, 25, 26, 27, 28, 29, 30, 31, 56, 57, 58, 59, 60, 61, 62, 63},
    };
    std::vector<int> allowed_phys;
    for (int c = 1; c < 32; ++c) allowed_phys.push_back(c);

    const auto g4 = normalize_l3_groups(raw_4ccd, allowed_phys, 16);
    check(g4.size() == 4, "normalize_l3_groups: 4-CCD keeps 4 groups");
    check(g4[0] == std::vector<int>({1, 2, 3, 4, 5, 6, 7}), "CCD 0 drops host core 0 and SMT siblings");
    check(g4[1] == std::vector<int>({8, 9, 10, 11, 12, 13, 14, 15}), "CCD 1 keeps physical cores only");

    // Round-robin worker assignment interleaves across CCDs without oversubscribing smaller groups.
    const std::vector<int> rr_eq = round_robin_group_assignment({{0, 1}, {2, 3}, {4, 5}}, 6);
    check(rr_eq == std::vector<int>({0, 1, 2, 0, 1, 2}), "round_robin_group_assignment equal groups");
    const std::vector<int> rr_uneq = round_robin_group_assignment({{1}, {8, 9, 10, 11}}, 5);
    check(rr_uneq == std::vector<int>({0, 1, 1, 1, 1}),
          "round_robin_group_assignment avoids oversubscribing 1-core group");

    // Merging 8 CCDs down to max_groups=4 produces 4 balanced locality super-groups.
    std::vector<std::vector<int>> raw_8ccd;
    for (int ccd = 0; ccd < 8; ++ccd) raw_8ccd.push_back({ccd * 4, ccd * 4 + 1, ccd * 4 + 2, ccd * 4 + 3});
    const auto merged4 = normalize_l3_groups(raw_8ccd, {}, 4);
    check(merged4.size() == 4, "normalize_l3_groups: 8 CCDs merge into max_groups=4");
    check(merged4[0] == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}) &&
              merged4[3] == std::vector<int>({24, 25, 26, 27, 28, 29, 30, 31}),
          "merged super-groups preserve adjacent CCD locality");

    // Windows 64-CPU processor-group boundary preservation: merging across >64 CPUs never mixes cpu/64 groups.
    std::vector<std::vector<int>> raw_2pg = {
        {0, 1, 2, 3}, {32, 33, 34, 35}, {64, 65, 66, 67}, {96, 97, 98, 99},
    };
    const auto merged_pg = normalize_l3_groups(raw_2pg, {}, 2);
    bool pg_pure = merged_pg.size() == 2;
    for (const auto& g : merged_pg) {
        const int pg = g.empty() ? -1 : g.front() / 64;
        for (int c : g)
            if (c / 64 != pg) pg_pure = false;
    }
    check(pg_pure, "normalize_l3_groups never merges across 64-CPU processor group boundaries");

    // Deduplication and dropping empty groups after filtering.
    const auto dedup = normalize_l3_groups({{0, 1, 2}, {2, 3}, {4, 5}}, {1, 2, 3}, 16);
    check(dedup.size() == 2 && dedup[0] == std::vector<int>({1, 2}) && dedup[1] == std::vector<int>({3}),
          "normalize_l3_groups deduplicates CPUs and drops empty groups");

    // Empty / invalid inputs.
    check(normalize_l3_groups({}, {0, 1}, 4).empty(), "empty raw groups -> empty");
    check(normalize_l3_groups(raw_4ccd, allowed_phys, 0).empty(), "max_groups=0 -> empty");
}

void test_group_rows_gran() {
    using basalt::kernels::cpu::group_rows_gran;

    for (int gran : {1, 16, 32, 128}) {
        const int rows = gran == 1 ? 1920 : 5120;
        for (int G : {2, 3, 4, 8}) {
            int prev = 0;
            bool ok = true;
            for (int g = 0; g < G; ++g) {
                int lo = -1, hi = -1;
                group_rows_gran(g, G, rows, gran, lo, hi);
                if (lo != prev || hi < lo || (lo % gran) != 0 || (hi % gran) != 0) ok = false;
                prev = hi;
            }
            if (prev != rows) ok = false;
            check(ok, "group_rows_gran covers [0, rows) cleanly with exact granularity alignment");
        }
    }
}

void test_live_grouped_pool_and_lpt() {
    namespace cpu = basalt::kernels::cpu;
    constexpr int H = 256, FF = 512;
    cpu::NativeFmt fmt;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, H, FF, fmt, err)) {
        std::printf("FAIL: native_fmt(NVFP4): %s\n", err.c_str());
        g_fail = 1;
        return;
    }

    constexpr int n_experts = 6;
    const int nts[n_experts] = {1, 2, 1, 8, 3, 5};
    std::mt19937 rng(0x1337u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> tmp_row((size_t) (std::max)(H, FF));
    std::vector<std::vector<uint8_t>> blobs(n_experts, std::vector<uint8_t>(fmt.bytes, 0));
    for (int e = 0; e < n_experts; ++e) {
        uint8_t* p = blobs[(size_t) e].data();
        for (int r = 0; r < 2 * FF; ++r) {
            for (int c = 0; c < H; ++c) tmp_row[(size_t) c] = nd(rng);
            tr->from_float_ref(tmp_row.data(), p + (size_t) r * fmt.gu_row, H);
        }
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < FF; ++c) tmp_row[(size_t) c] = nd(rng);
            tr->from_float_ref(tmp_row.data(), p + fmt.down_off + (size_t) r * fmt.d_row, FF);
        }
        const float tail[4] = {0.01f, 0.01f, 0.01f, 0.0f};
        std::memcpy(p + fmt.bytes - cpu::kNvfp4Tail, tail, sizeof tail);
    }

    std::vector<std::vector<uint8_t>> acts(cpu::MAXT, std::vector<uint8_t>(fmt.act_bytes));
    std::vector<float> x(H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < H; ++i) x[(size_t) i] = nd(rng);
        cpu::native_quant_act(fmt, x.data(), acts[(size_t) t].data());
    }

    auto make_jobs = [&](std::vector<std::vector<float>>& out_bufs) {
        std::vector<cpu::ExpertJobMulti> jobs(n_experts);
        int total_rows = 0;
        for (int e = 0; e < n_experts; ++e) total_rows += nts[e];
        out_bufs.assign((size_t) total_rows, std::vector<float>(H, -999.0f));
        int cursor = 0;
        for (int e = 0; e < n_experts; ++e) {
            jobs[(size_t) e].blob = blobs[(size_t) e].data();
            jobs[(size_t) e].nt = nts[e];
            for (int r = 0; r < nts[e]; ++r) {
                jobs[(size_t) e].nact[r] = acts[(size_t) r].data();
                jobs[(size_t) e].out[r] = out_bufs[(size_t) cursor++].data();
            }
        }
        return jobs;
    };

    // Baseline: single-worker ungrouped pool without LPT sorting.
    std::vector<std::vector<float>> ref_out;
    auto ref_jobs = make_jobs(ref_out);
    cpu::ExpertPool ref_pool(1);
    ref_pool.run_split_multi_native(fmt, ref_jobs.data(), n_experts);

    // Test pool with split_by_groups (when >= 2 cores available) and LPT sorting on BOTH sync and async paths.
    const std::vector<int> cores = cpu::detect_cpu_topology(false).worker_cores;
    const int n_workers = (std::min)(4, (std::max)(2, (int) cores.size()));
    cpu::ExpertPool pool(n_workers);
    if (cores.size() >= 2) {
        std::vector<std::vector<int>> synth_groups;
        const int ng = cores.size() >= 4 ? 2 : (int) cores.size();
        synth_groups.resize((size_t) ng);
        for (size_t i = 0; i < cores.size(); ++i) synth_groups[i % (size_t) ng].push_back(cores[i]);
        const bool grouped = pool.split_by_groups(synth_groups);
        if (grouped) check(pool.groups() == ng, "live ExpertPool activates requested L3 groups");
    }

    // 1. Synchronous prefill path (run_split_multi_native) with LPT-sorted jobs.
    std::vector<std::vector<float>> sync_out;
    auto sync_jobs = make_jobs(sync_out);
    cpu::sort_jobs_lpt(sync_jobs.data(), n_experts);
    pool.run_split_multi_native(fmt, sync_jobs.data(), n_experts);
    bool sync_match = (sync_out.size() == ref_out.size());
    for (size_t i = 0; sync_match && i < ref_out.size(); ++i) {
        if (std::memcmp(sync_out[i].data(), ref_out[i].data(), H * sizeof(float)) != 0) sync_match = false;
    }
    check(sync_match, "grouped run_split_multi_native + LPT matches single-worker reference bitwise");

    // 2. Async decode path (start_split_multi_native / finish_split_multi_native) with LPT-sorted jobs.
    std::vector<std::vector<float>> async_out;
    auto async_jobs = make_jobs(async_out);
    cpu::sort_jobs_lpt(async_jobs.data(), n_experts);
    if (pool.start_split_multi_native(fmt, async_jobs.data(), n_experts)) (void) pool.finish_split_multi_native();
    bool async_match = (async_out.size() == ref_out.size());
    for (size_t i = 0; async_match && i < ref_out.size(); ++i) {
        if (std::memcmp(async_out[i].data(), ref_out[i].data(), H * sizeof(float)) != 0) async_match = false;
    }
    check(async_match, "grouped start/finish_split_multi_native + LPT matches single-worker reference bitwise");

    // 3. Work-stealing when active_workers < n_groups (1 active worker drains all L3 groups).
    if (pool.groups() >= 2) {
        pool.set_active_workers(1);
        std::vector<std::vector<float>> steal_out;
        auto steal_jobs = make_jobs(steal_out);
        cpu::sort_jobs_lpt(steal_jobs.data(), n_experts);
        pool.run_split_multi_native(fmt, steal_jobs.data(), n_experts);
        bool steal_match = (steal_out.size() == ref_out.size());
        for (size_t i = 0; steal_match && i < ref_out.size(); ++i) {
            if (std::memcmp(steal_out[i].data(), ref_out[i].data(), H * sizeof(float)) != 0) steal_match = false;
        }
        check(steal_match, "grouped pool with active_workers < n_groups matches reference bitwise");
        pool.set_active_workers(pool.workers());
    }
}

}  // namespace

int main() {
    test_lpt_sorting();
    test_l3_groups_and_round_robin();
    test_group_rows_gran();
    test_live_grouped_pool_and_lpt();
    std::printf("pool_schedule_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail;
}
