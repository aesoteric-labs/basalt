// tests/core/expert_tier_warm_test.cpp - batched H2D DMA helper, non-blocking H2D promotion landing + inflight dedup,
// file-spill synchronous landing safety, and prefill routing histogram cache warming on synthetic packs.
#include "basalt/core/dma_batch.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12, kQ6K = 14;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

void test_dma_batch() {
    constexpr size_t kNBlobs = 8;
    const size_t lens[kNBlobs] = {256, 4096, 17, 65536, 0, 12345, 1024, 32768};
    size_t total_b = 0;
    for (size_t i = 0; i < kNBlobs; ++i) total_b += (lens[i] + 255) & ~size_t(255);
    uint8_t* h_src = nullptr;
    uint8_t* d_dst = nullptr;
    cudaStream_t st = nullptr;
    CHECK(cudaHostAlloc((void**) &h_src, total_b, cudaHostAllocDefault) == cudaSuccess);
    CHECK(cudaMalloc((void**) &d_dst, total_b) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    if (h_src && d_dst && st) {
        Lcg r{2026};
        for (size_t i = 0; i < total_b; ++i) h_src[i] = (uint8_t) r.next();
        void* dsts[kNBlobs];
        const void* srcs[kNBlobs];
        size_t off = 0;
        for (size_t i = 0; i < kNBlobs; ++i) {
            dsts[i] = d_dst + off;
            srcs[i] = h_src + off;
            off += (lens[i] + 255) & ~size_t(255);
        }
        std::vector<uint8_t> back(total_b, 0);
        auto check_all = [&](cudaStream_t s, bool bg) {
            CHECK(cudaMemsetAsync(d_dst, 0, total_b, s) == cudaSuccess);
            CHECK(core::copy_blobs_h2d(dsts, srcs, lens, kNBlobs, s, bg) == cudaSuccess);
            CHECK(cudaStreamSynchronize(s) == cudaSuccess);
            CHECK(cudaMemcpy(back.data(), d_dst, total_b, cudaMemcpyDeviceToHost) == cudaSuccess);
            size_t o = 0;
            for (size_t i = 0; i < kNBlobs; ++i) {
                if (lens[i] > 0) CHECK(std::memcmp(back.data() + o, h_src + o, lens[i]) == 0);
                o += (lens[i] + 255) & ~size_t(255);
            }
        };

        // 0 and 1 blob
        CHECK(core::copy_blobs_h2d(dsts, srcs, lens, 0, st) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_dst, 0, total_b, st) == cudaSuccess);
        CHECK(core::copy_blobs_h2d(dsts, srcs, lens, 1, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(cudaMemcpy(back.data(), d_dst, total_b, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(back.data(), h_src, lens[0]) == 0);

        // Multi-blob batch on non-blocking stream (foreground & background)
        check_all(st, false);
        check_all(st, true);
        // Legacy null and cudaStreamLegacy fallback must succeed without poisoning batch mode
        check_all(nullptr, false);
        check_all(cudaStreamLegacy, true);
        // Batch mode continues to work afterwards
        check_all(st, true);
    }
    if (st) cudaStreamDestroy(st);
    if (d_dst) cudaFree(d_dst);
    if (h_src) cudaFreeHost(h_src);
    std::printf("expert_tier_warm_test: dma_batch ok\n");
}

void test_nonblocking_land_and_dedup(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob,
                                     float* h_rows) {
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test-nonblocking-land";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kSlots;
    spec.admit_uses = 1;
    core::ExpertTier tier(spec);
    core::LoadPlan plan;
    std::string err;
    core::ExpertTier::Reserve reserve;
    bool ok = tier.open(reserve, h_rows, plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    CHECK(ok);
    if (!ok) return;

    auto resident_count = [&](int l) {
        int c = 0;
        for (int e = 0; e < kExperts; ++e) c += tier.locate(l, e).dev != nullptr;
        return c;
    };
    CHECK(resident_count(0) == kSlots);

    cudaStream_t gate_st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&gate_st, cudaStreamNonBlocking) == cudaSuccess);
    struct Gate {
        std::atomic<bool> release{false};
    } gate;
    auto wait_cb = [](void* ud) {
        auto* g = static_cast<Gate*>(ud);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!g->release.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };

    const int32_t target_e = kSlots;   // first non-resident RAM expert
    tier.begin_token(1);
    core::ExpertTier::Lookup lk;
    CHECK(tier.lookup(0, &target_e, 1, lk, err));
    CHECK(lk.dev[0] == nullptr);
    tier.promote(0, lk);
    // Queued but not issued yet: pump(0, 0) must not synchronously drain H2D-only promotion.
    tier.pump(0, 0);
    CHECK(tier.locate(0, target_e).dev == nullptr);
    CHECK(resident_count(0) == kSlots - 1);

    // Issue behind gate_st so the H2D copy enters pending_ and stays NotReady.
    CHECK(cudaLaunchHostFunc(gate_st, wait_cb, &gate) == cudaSuccess);
    tier.mark_gap(gate_st);
    tier.pump(-1, core::ExpertTier::kAllPieces);

    // Repeated lookup + pump(0, 0) + promote while H2D copy is NotReady must NOT block and must NOT double-claim.
    tier.begin_token(1);
    tier.pump(0, 0);
    core::ExpertTier::Lookup lk2;
    CHECK(tier.lookup(0, &target_e, 1, lk2, err));
    CHECK(lk2.dev[0] == nullptr);
    tier.promote(0, lk2);
    CHECK(resident_count(0) == kSlots - 1);

    gate.release.store(true, std::memory_order_release);
    tier.settle();
    CHECK(cudaStreamSynchronize(gate_st) == cudaSuccess);
    cudaStreamDestroy(gate_st);

    CHECK(resident_count(0) == kSlots);
    const core::ExpertTier::Source landed = tier.locate(0, target_e);
    CHECK(landed.dev != nullptr);
    if (landed.dev) {
        std::vector<uint8_t> back(blob);
        CHECK(cudaMemcpy(back.data(), landed.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(back.data(), data.data() + (size_t) target_e * blob, blob) == 0);
    }
    std::printf("expert_tier_warm_test: non-blocking land + inflight dedup ok\n");
}

void test_file_spill_sync_land(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob,
                               float* h_rows) {
    // Under file-spill mode (`reads_.is_open()`), land() must stay synchronous before `read_misses()` so RAM eviction
    // never overwrites a pinned RAM slot while an H2D promotion is reading from it.
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test-file-spill-land";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.diag_tier_vram = kSlots;
    spec.diag_tier_ram = 12;   // 8 VRAM homes + 12 RAM + 28 file -> reads_.is_open()
    spec.admit_uses = 1;
    core::ExpertTier tier(spec);
    core::LoadPlan plan;
    std::string err;
    core::ExpertTier::Reserve reserve;
    bool ok = tier.open(reserve, h_rows, plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    CHECK(ok);
    if (!ok) return;
    CHECK(tier.spill().experts > 0);

    // Churn file and RAM experts rapidly without intermediate settle() calls; every resident blob must stay bit-exact.
    Lcg r{31415};
    for (int t = 0; t < 200; ++t) {
        tier.begin_token(1);
        for (int l = 0; l < kLayers; ++l) {
            const int32_t e = (int32_t) (r.next() % kExperts);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(l, &e, 1, lk, err));
            if (lk.reading[0]) CHECK(tier.await_reads(err));
            tier.promote(l, lk);
            tier.pump(-1, 2);
        }
    }
    tier.settle();
    std::vector<uint8_t> back(blob);
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (!src.dev) continue;
            CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
        }
    }
    std::printf("expert_tier_warm_test: file-spill sync land ok\n");
}

void test_hist_reclaim_and_async_warm(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob,
                                      float* h_rows) {
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test-hist-reclaim";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kSlots;
    spec.victim_half_life = 64;
    core::ExpertTier tier(spec);
    core::LoadPlan plan;
    std::string err;
    core::ExpertTier::Reserve reserve;
    bool ok = tier.open(reserve, h_rows, plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    CHECK(ok);
    if (!ok) return;

    // 1. reclaim(err, true, hist) fills empty lent slots with top-hist experts (ignoring NaN/Inf).
    std::vector<float> hist((size_t) kLayers * (size_t) kExperts, 0.0f);
    for (int l = 0; l < kLayers; ++l) {
        hist[(size_t) l * (size_t) kExperts + 0] = std::numeric_limits<float>::quiet_NaN();
        hist[(size_t) l * (size_t) kExperts + 1] = std::numeric_limits<float>::infinity();
        for (int i = 0; i < kSlots; ++i)
            hist[(size_t) l * (size_t) kExperts + (size_t) (kExperts - 1 - i)] = (float) (100 - i);
    }
    tier.lend_all();
    CHECK(tier.slots() == 0);
    CHECK(tier.reclaim(err, /*restore=*/true, hist.data()));
    CHECK(tier.slots() == (int64_t) kLayers * kSlots);

    std::vector<uint8_t> back(blob);
    for (int l = 0; l < kLayers; ++l) {
        for (int i = 0; i < kSlots; ++i) {
            const int e = kExperts - 1 - i;
            const core::ExpertTier::Source src = tier.locate(l, e);
            CHECK(src.dev != nullptr);
            if (src.dev) {
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
            }
        }
    }

    // 2. warm_from_hist(..., async_swaps=true) submits DMA directly on copy_stream_ so pump(l, 0) reaps it WITHOUT
    // needing pump(-1, kAllPieces) first.
    tier.forget_use();
    std::vector<float> hist2((size_t) kLayers * (size_t) kExperts, 0.0f);
    for (int l = 0; l < kLayers; ++l)
        for (int i = 0; i < 3; ++i)
            hist2[(size_t) l * (size_t) kExperts + (size_t) (20 + i)] = (float) (50 - i);
    tier.warm_from_hist(hist2.data(), (int64_t) hist2.size(), /*async_swaps=*/true);
    // Wait for DMA already submitted on copy_stream_ to finish, then reap ONLY via pump(l, 0) (no pump(-1, ...)!).
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    for (int l = 0; l < kLayers; ++l) tier.pump(l, 0);
    for (int l = 0; l < kLayers; ++l) {
        int n_res = 0;
        for (int e = 0; e < kExperts; ++e) n_res += tier.locate(l, e).dev != nullptr;
        CHECK(n_res == kSlots);
        for (int i = 0; i < 3; ++i) {
            const int e = 20 + i;
            const core::ExpertTier::Source src = tier.locate(l, e);
            CHECK(src.dev != nullptr);
            if (src.dev) {
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
            }
        }
    }
    std::printf("expert_tier_warm_test: reclaim(hist) + direct async warm ok\n");
}

void test_hist_frozen(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob, float* h_rows) {
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test-hist-frozen";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kSlots;
    spec.diag_tier_frozen = true;
    spec.victim_half_life = 64;
    core::ExpertTier tier(spec);
    core::LoadPlan plan;
    std::string err;
    core::ExpertTier::Reserve reserve;
    bool ok = tier.open(reserve, h_rows, plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    CHECK(ok);
    if (!ok) return;

    std::vector<float> hist((size_t) kLayers * (size_t) kExperts, 0.0f);
    for (int l = 0; l < kLayers; ++l)
        for (int i = 0; i < kSlots; ++i)
            hist[(size_t) l * (size_t) kExperts + (size_t) (kExperts - 1 - i)] = 999.0f;
    tier.warm_from_hist(hist.data(), (int64_t) hist.size(), /*async_swaps=*/false);
    tier.warm_from_hist(hist.data(), (int64_t) hist.size(), /*async_swaps=*/true);
    tier.settle();
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kSlots; ++e) CHECK(tier.locate(l, e).dev != nullptr);
        for (int e = kSlots; e < kExperts; ++e) CHECK(tier.locate(l, e).dev == nullptr);
    }
    std::printf("expert_tier_warm_test: diag_tier_frozen ok\n");
}

void test_hist_compact_homes_and_multiclass(float* h_rows) {
    constexpr int kV8L = 4, kHomes = 12;
    const kernels::NativeExpertLayout L_hi = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
    const kernels::NativeExpertLayout L_lo = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const std::string hv_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_warm_v8.bin";
    std::vector<uint8_t> hv_data;
    std::vector<core::ExpertTierSpec::Layer> hv_layers(kV8L);
    Lcg rng{7777};
    for (int l = 0; l < kV8L; ++l) {
        auto& ly = hv_layers[(size_t) l];
        ly.gu_type = kQ6K;
        ly.d_type = kQ6K;
        ly.offset = hv_data.size();
        ly.blob_bytes = L_hi.bytes;
        ly.expert_gu_type.resize(kExperts);
        ly.expert_up_type.resize(kExperts);
        ly.expert_d_type.resize(kExperts);
        ly.expert_offset.resize(kExperts);
        ly.expert_bytes.resize(kExperts);
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            const bool big = e < 16;
            const int ty = big ? kQ6K : kQ4K;
            const uint64_t sz = big ? L_hi.bytes : L_lo.bytes;
            ly.expert_gu_type[(size_t) e] = ty;
            ly.expert_up_type[(size_t) e] = ty;
            ly.expert_d_type[(size_t) e] = ty;
            ly.expert_offset[(size_t) e] = rel;
            ly.expert_bytes[(size_t) e] = sz;
            const size_t base = hv_data.size();
            hv_data.resize(base + (size_t) sz);
            for (size_t i = 0; i < (size_t) sz; ++i) hv_data[base + i] = (uint8_t) rng.next();
            rel += sz;
        }
    }
    {
        std::ofstream f(hv_path, std::ios::binary | std::ios::trunc);
        f.write((const char*) hv_data.data(), (std::streamsize) hv_data.size());
    }
    const int hv_fd = platform::open_fd_utf8(hv_path);
    CHECK(hv_fd >= 0);
    if (hv_fd < 0) return;

    // 1. Compact permanent homes: base_ home slots 0..kHomes-1 must NEVER be touched by warm_from_hist
    {
        core::ExpertTierSpec sh;
        sh.area = "basalt test";
        sh.name = "test-hist-compact-homes";
        sh.n_layers = kV8L;
        sh.n_expert = kExperts;
        sh.top_k = 4;
        sh.n_embd = kDim;
        sh.n_ff = kDim;
        sh.layers = hv_layers;
        sh.path = hv_path;
        sh.fd = hv_fd;
        sh.range = core::FileRange(hv_path, 0, hv_data.size());
        sh.keep_homes = true;
        sh.diag_tier_vram = kHomes;
        sh.diag_tier_ram = kExperts - kHomes;
        sh.victim_half_life = 64;
        core::ExpertTier th(sh);
        core::LoadPlan pl;
        std::string err;
        core::ExpertTier::Reserve res;
        bool okh = th.open(res, h_rows, pl, err);
        if (okh) {
            core::Loader ld;
            okh = ld.run(pl, err) && th.attach(err);
        }
        CHECK(okh);
        if (okh) {
            std::vector<float> hist((size_t) kV8L * (size_t) kExperts, 0.0f);
            for (int l = 0; l < kV8L; ++l)
                for (int e = kHomes; e < kExperts; ++e)
                    hist[(size_t) l * (size_t) kExperts + (size_t) e] = (float) (e + 1);
            th.forget_use();
            th.warm_from_hist(hist.data(), (int64_t) hist.size(), /*async_swaps=*/false);
            th.warm_from_hist(hist.data(), (int64_t) hist.size(), /*async_swaps=*/true);
            th.settle();
            std::vector<uint8_t> buf(L_hi.bytes);
            for (int l = 0; l < kV8L; ++l) {
                const auto& ly = hv_layers[(size_t) l];
                for (int e = 0; e < kHomes; ++e) {
                    const core::ExpertTier::Source src = th.locate(l, e);
                    CHECK(src.dev != nullptr);
                    if (src.dev) {
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = hv_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                    }
                }
                for (int e = kHomes; e < kExperts; ++e) CHECK(th.locate(l, e).dev == nullptr);
            }
        }
    }

    // 2. Multi-class v8 copies-only cache: warm_from_hist & reclaim(..., hist) respect slot capacities
    {
        core::ExpertTierSpec sm;
        sm.area = "basalt test";
        sm.name = "test-hist-v8-multiclass";
        sm.n_layers = kV8L;
        sm.n_expert = kExperts;
        sm.top_k = 4;
        sm.n_embd = kDim;
        sm.n_ff = kDim;
        sm.layers = hv_layers;
        sm.path = hv_path;
        sm.fd = hv_fd;
        sm.range = core::FileRange(hv_path, 0, hv_data.size());
        sm.diag_tier_ram = kExperts;
        sm.diag_tier_vram = 24;
        sm.victim_half_life = 64;
        core::ExpertTier tm(sm);
        core::LoadPlan pl;
        std::string err;
        core::ExpertTier::Reserve res;
        bool okm = tm.open(res, h_rows, pl, err);
        if (okm) {
            core::Loader ld;
            okm = ld.run(pl, err) && tm.attach(err);
        }
        CHECK(okm);
        if (okm) {
            std::vector<float> hist((size_t) kV8L * (size_t) kExperts, 0.0f);
            for (int l = 0; l < kV8L; ++l) {
                for (int e = 8; e < 16; ++e) hist[(size_t) l * (size_t) kExperts + (size_t) e] = 200.0f - (float) e;
                for (int e = 40; e < 48; ++e) hist[(size_t) l * (size_t) kExperts + (size_t) e] = 100.0f - (float) (e - 40);
            }
            tm.lend_all();
            CHECK(tm.reclaim(err, /*restore=*/true, hist.data()));
            tm.warm_from_hist(hist.data(), (int64_t) hist.size(), /*async_swaps=*/false);
            tm.settle();
            std::vector<uint8_t> buf(L_hi.bytes);
            for (int l = 0; l < kV8L; ++l) {
                const auto& ly = hv_layers[(size_t) l];
                int n_res = 0;
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tm.locate(l, e);
                    if (!src.dev) continue;
                    ++n_res;
                    const uint64_t sz = ly.expert_bytes[(size_t) e];
                    const uint8_t* want = hv_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                    CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(std::memcmp(buf.data(), want, sz) == 0);
                }
                CHECK(n_res == 24);
                for (int e = 40; e < 48; ++e) CHECK(tm.locate(l, e).dev != nullptr);
                for (int e = 8; e < 16; ++e) CHECK(tm.locate(l, e).dev != nullptr);
            }
        }
    }
    platform::close_fd(hv_fd);
    std::printf("expert_tier_warm_test: compact homes + v8 multiclass ok\n");
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_warm_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_warm_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{13};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    if (h_rows) {
        test_dma_batch();
        test_nonblocking_land_and_dedup(path, fd, data, blob, h_rows);
        test_file_spill_sync_land(path, fd, data, blob, h_rows);
        test_hist_reclaim_and_async_warm(path, fd, data, blob, h_rows);
        test_hist_frozen(path, fd, data, blob, h_rows);
        test_hist_compact_homes_and_multiclass(h_rows);
        cudaFreeHost(h_rows);
    }
    platform::close_fd(fd);
    std::printf("expert_tier_warm_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
