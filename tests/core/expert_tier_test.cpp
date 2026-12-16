// tests/core/expert_tier_test.cpp - the shared expert tier on a synthetic pack: its per-layer LRU slots follow a routing
// stream with an admission threshold exactly as a host model of the rule does, and every resident slot holds the pack's bytes.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/dma_batch.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// a skewed draw: the low ids are hot
int draw(Lcg& r) {
    const uint32_t a = r.next() % kExperts, b = r.next() % kExperts;
    return (int) std::min(a, b);
}

// the rule on the host: per layer an LRU of kSlots experts seeded 0..kSlots-1 (0 the oldest), a miss counted per expert,
// the k-th use admitting it in place of the least recently used, the counts halving at every 128-token boundary
struct Model {
    int k;
    uint64_t token = 0, tick = 0;
    std::vector<std::vector<std::pair<int, uint64_t>>> res;   // [layer] (expert, stamp)
    std::vector<uint16_t> uses;
    int64_t hits = 0, misses = 0;
    explicit Model(int k_) : k(k_), res(kLayers), uses((size_t) kLayers * kExperts, 0) {
        for (auto& l : res)
            for (int e = 0; e < kSlots; ++e) l.push_back({e, (uint64_t) e});
        tick = (uint64_t) kLayers * kSlots;   // the seeding's own ticks: only their order matters
    }
    void begin() {
        if (token / 128 != (token + 1) / 128)
            for (uint16_t& u : uses) u >>= 1;
        ++token;
    }
    void look(int layer, int e) {
        const uint64_t now = ++tick;
        for (auto& [ex, st] : res[(size_t) layer])
            if (ex == e) {
                st = now;
                ++hits;
                return;
            }
        ++misses;
        uint16_t& u = uses[(size_t) layer * kExperts + e];
        if (++u < (uint16_t) k) return;
        u = 0;
        auto victim = res[(size_t) layer].begin();
        for (auto it = res[(size_t) layer].begin(); it != res[(size_t) layer].end(); ++it)
            if (it->second < victim->second) victim = it;
        *victim = {e, now};
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{7};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    for (int k : {1, 2, 3}) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;   // every expert in RAM: the slots are copies the stream moves
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = k;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "k=%d: %s\n", k, err.c_str());
        CHECK(ok);
        if (!ok) return 1;
        CHECK(tier.slots() == (int64_t) kLayers * kSlots);

        // single-expert lookups: the tier's hits equal the rule's, token by token
        Model model(k);
        Lcg r{1234};
        const int kTokens = 3000;
        for (int t = 0; t < kTokens; ++t) {
            tier.begin_token(1);
            model.begin();
            for (int l = 0; l < kLayers; ++l) {
                const int32_t id = draw(r);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, &id, 1, lk, err));
                tier.promote(l, lk);
                tier.pump(-1, core::ExpertTier::kAllPieces);
                model.look(l, id);
            }
            tier.settle();
            if (tier.hits() != model.hits) {
                std::fprintf(stderr, "k=%d: token %d: tier %lld hits, rule %lld\n", k, t, (long long) tier.hits(), (long long) model.hits);
                CHECK(false);
                break;
            }
        }
        tier.settle();
        CHECK(tier.lookups() == (int64_t) kTokens * kLayers);
        std::printf("expert_tier_test: k=%d hit rate %.3f (%lld of %d)\n", k, (double) tier.hits() / (double) tier.lookups(),
                    (long long) tier.hits(), kTokens * kLayers);

        // every expert the tier says a slot holds is the pack's bytes
        int checked = 0;
        std::vector<uint8_t> back(blob);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                ++checked;
            }
        CHECK(checked == kLayers * kSlots);

        // windows of several experts at once keep the slots full and the bytes right
        for (int t = 0; t < 500; ++t) {
            tier.begin_token(4);
            for (int l = 0; l < kLayers; ++l) {
                int32_t ids[12];
                int n = 0;
                while (n < 12) {
                    const int e = draw(r);
                    bool dup = false;
                    for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                    if (!dup) ids[n++] = e;
                }
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, ids, 12, lk, err));
                tier.fetch(l, lk);
                tier.await_fetch(nullptr);
                tier.promote(l, lk);
                tier.mark_gap(nullptr);
                tier.pump(l, 3);
            }
        }
        tier.settle();
        checked = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                ++checked;
            }
        CHECK(checked == kLayers * kSlots);
        cudaFreeHost(h_rows);
    }
    // a bounded lend (ExpertTierSpec::lend_segment) with copies weighted by layer: half the arena goes, every layer keeps a
    // prefix of its slots in proportion to its share and its most recently used experts, every slot it says it holds has
    // the pack's bytes, and reclaim maps the slots again
    {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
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
        spec.diag_tier_vram = 24;
        spec.admit_uses = 1;
        spec.layer_weights = {1.5f, 1.f, 0.5f};
        spec.lend_segment = 2ull << 20;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "bounded lend: %s\n", err.c_str());
        CHECK(ok);
        CHECK(tier.partial_lend());
        auto held = [&](int l) {
            int n = 0;
            for (int e = 0; e < kExperts; ++e) n += tier.locate(l, e).dev != nullptr;
            return n;
        };
        auto bytes_right = [&] {
            std::vector<uint8_t> back(blob);
            bool good = true;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    if (!src.dev) continue;
                    good = good && cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess &&
                           std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0;
                }
            return good;
        };
        Lcg r{4321};
        int32_t last[kLayers][4] = {};
        auto run = [&](int tokens) {
            for (int t = 0; t < tokens; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    const int32_t id = (int32_t) (r.next() % kExperts);   // uniform: the slots churn
                    last[l][t % 4] = id;
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, &id, 1, lk, err));
                    tier.promote(l, lk);
                    tier.pump(-1, core::ExpertTier::kAllPieces);
                }
                tier.settle();
            }
        };
        if (ok) {
            run(400);
            const int64_t full = tier.slots();
            int before[kLayers];
            for (int l = 0; l < kLayers; ++l) before[l] = held(l);
            size_t free_b = 0, total_b = 0;
            core::gpu_mem_info(&free_b, &total_b);
            const uint64_t arena = (uint64_t) full * blob;
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            const int64_t kept = tier.slots();
            std::printf("expert_tier_test: bounded lend keeps %lld of %lld slots (by layer %d/%d, %d/%d, %d/%d)\n", (long long) kept,
                        (long long) full, held(0), before[0], held(1), before[1], held(2), before[2]);
            CHECK(kept < full && kept > 0);
            for (int l = 0; l < kLayers; ++l) {
                CHECK(held(l) > 0 && held(l) < before[l]);
                // a layer keeps about its share of what stays (the arena's tail holds every layer's last slots)
                const double share = (double) held(l) / before[l], all = (double) kept / full;
                CHECK(share > all - 0.2 && share < all + 0.2);
                // its last expert stays (the most recently used)
                CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            }
            CHECK(bytes_right());
            run(200);   // the kept slots keep working
            CHECK(bytes_right());
            CHECK(tier.slots() == kept);
            // A retry can borrow another segment while preserving the newest experts in the smaller arena.
            CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + spec.lend_segment));
            CHECK(tier.slots() > 0 && tier.slots() < kept);
            for (int l = 0; l < kLayers; ++l) CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            CHECK(bytes_right());
            CHECK(tier.reclaim(err));
            CHECK(tier.slots() == full);
            run(400);
            CHECK(bytes_right());
            for (int l = 0; l < kLayers; ++l) CHECK(held(l) == before[l]);
            // a lend that the arena cannot cover gives nothing up
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(!tier.lend((uint64_t) free_b - tier.free_floor() + 4 * arena));
            CHECK(tier.slots() == full);
            // a part lent, then all of it (a prompt that needs more): reclaim opens the whole arena, which lends in parts again
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            tier.lend_all();
            CHECK(tier.slots() == 0 && !tier.partial_lend());
            CHECK(tier.reclaim(err));
            CHECK(tier.slots() == full && tier.partial_lend());
            run(400);
            CHECK(bytes_right());
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            CHECK(tier.slots() > 0 && tier.slots() < full);
            CHECK(bytes_right());
            // a reclaim that restores: the slots come back holding the experts the lend took off, with the pack's bytes
            CHECK(tier.reclaim(err, /*restore=*/true));
            CHECK(tier.slots() == full);
            for (int l = 0; l < kLayers; ++l) CHECK(held(l) == before[l]);
            CHECK(bytes_right());
            // and after lend_all (a sleep, a picture's encoder): every expert the arena held is back in it
            run(100);
            std::vector<uint8_t> had((size_t) kLayers * kExperts);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) had[(size_t) l * kExperts + e] = tier.locate(l, e).dev != nullptr;
            tier.lend_all();
            CHECK(tier.slots() == 0);
            CHECK(tier.reclaim(err, /*restore=*/true));
            CHECK(tier.slots() == full);
            bool same = true;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) same = same && had[(size_t) l * kExperts + e] == (tier.locate(l, e).dev != nullptr);
            CHECK(same);
            CHECK(bytes_right());
            run(200);   // and the restored tier keeps working
            CHECK(bytes_right());
        }
        cudaFreeHost(h_rows);
    }
    // a second card holding homes of its own: a lookup of one of them is a second card hit, and its slots hold the pack's bytes
    if (n_dev >= 2) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 6;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = 2;
        spec.share_stride = blob;
        spec.share_max_tokens = 64;
        spec.gpus.mode = basalt::program::GpuMode::Peer;   // GPU 0 main, GPU 1 its peer
        spec.gpus.cards.resize(2);
        spec.gpus.cards[1].device = 1;
        // the card is left room for only some of the homes
        size_t free1 = 0, total1 = 0;
        cudaSetDevice(1);
        core::gpu_mem_info(&free1, &total1);
        cudaSetDevice(0);
        const uint64_t keep = (uint64_t) 20 << 20;   // what the card leaves for homes above its own buffers: a few of the 48
        spec.peer_reserve_mib = (int) ((free1 - keep) >> 20);
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "two cards: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            Lcg r{99};
            for (int t = 0; t < 400; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[6];
                    int n = 0;
                    while (n < 6) {
                        const int e = (int) (r.next() % kExperts);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, 6, lk, err));
                    tier.fetch(l, lk);
                    tier.await_fetch(nullptr);
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(l, 3);
                }
            }
            tier.settle();
            CHECK(tier.offloaded() > 0);
            int peer_seen = 0;
            std::vector<uint8_t> back(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    const uint8_t* where = src.dev ? src.dev : src.peer;
                    if (!where) continue;
                    CHECK(cudaMemcpy(back.data(), where, blob, cudaMemcpyDefault) == cudaSuccess);
                    CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                    peer_seen += src.peer != nullptr;
                }
            CHECK(peer_seen > 0);
            std::printf("expert_tier_test: two cards, %lld second-card or bus-fetched lookups, %d experts held by the second card\n",
                        (long long) tier.offloaded(), peer_seen);
        }
        cudaFreeHost(h_rows);
    }
    // v8 per-expert compact RAM packing beside GPU homes (homes_.main > 0, homes_.file == 0: e.g. 128 GiB workstation + 64 GiB VRAM)
    {
        constexpr int kQ6K = 14, kV8Layers = 8, kV8Homes = 12;
        const kernels::NativeExpertLayout L_hi = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
        const kernels::NativeExpertLayout L_lo = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
        CHECK(L_hi.bytes > L_lo.bytes);
        const std::string v8_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_v8_compact.bin";
        std::vector<uint8_t> v8_data;
        std::vector<core::ExpertTierSpec::Layer> v8_layers(kV8Layers);
        uint64_t expected_cold_bytes = 0;
        Lcg rng{12345};
        for (int l = 0; l < kV8Layers; ++l) {
            auto& ly = v8_layers[(size_t) l];
            ly.gu_type = kQ6K;
            ly.d_type = kQ6K;
            ly.offset = v8_data.size();
            ly.blob_bytes = L_hi.bytes;
            ly.expert_gu_type.resize(kExperts);
            ly.expert_up_type.resize(kExperts);
            ly.expert_d_type.resize(kExperts);
            ly.expert_offset.resize(kExperts);
            ly.expert_bytes.resize(kExperts);
            uint64_t rel = 0;
            for (int e = 0; e < kExperts; ++e) {
                const bool hot = e < 16;
                const int ty = hot ? kQ6K : kQ4K;
                const uint64_t sz = hot ? L_hi.bytes : L_lo.bytes;
                ly.expert_gu_type[(size_t) e] = ty;
                ly.expert_up_type[(size_t) e] = ty;
                ly.expert_d_type[(size_t) e] = ty;
                ly.expert_offset[(size_t) e] = rel;
                ly.expert_bytes[(size_t) e] = sz;
                if (e >= kV8Homes) expected_cold_bytes += sz;
                const size_t base = v8_data.size();
                v8_data.resize(base + (size_t) sz);
                for (size_t i = 0; i < (size_t) sz; ++i) v8_data[base + i] = (uint8_t) rng.next();
                rel += sz;
            }
        }
        {
            std::ofstream f(v8_path, std::ios::binary | std::ios::trunc);
            f.write((const char*) v8_data.data(), (std::streamsize) v8_data.size());
        }
        const int v8_fd = platform::open_fd_utf8(v8_path);
        CHECK(v8_fd >= 0);
        if (v8_fd >= 0) {
            core::ExpertTierSpec spec;
            spec.area = "basalt test";
            spec.name = "test-v8-compact";
            spec.n_layers = kV8Layers;
            spec.n_expert = kExperts;
            spec.top_k = 4;
            spec.n_embd = kDim;
            spec.n_ff = kDim;
            spec.layers = v8_layers;
            spec.path = v8_path;
            spec.fd = v8_fd;
            spec.range = core::FileRange(v8_path, 0, v8_data.size());
            spec.diag_tier_vram = kV8Homes;
            spec.keep_homes = true;   // force homes_.main = kV8Homes, homes_.ram = kExperts - kV8Homes, homes_.file = 0
            spec.resident_budget = expected_cold_bytes;   // exact compact budget (< (36+1)*L_hi.bytes*2)
            spec.fetch_scratch = 4;
            spec.admit_margin = 2;
            spec.victim_half_life = 64;
            core::ExpertTier tier(spec);
            float* h_rows = nullptr;
            CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
            core::LoadPlan plan;
            std::string err;
            core::ExpertTier::Reserve reserve;
            bool ok = tier.open(reserve, h_rows, plan, err);
            if (ok) {
                core::Loader loader;
                ok = loader.run(plan, err) && tier.attach(err);
            }
            if (!ok) std::fprintf(stderr, "v8 compact homes: %s\n", err.c_str());
            CHECK(ok);
            if (ok) {
                CHECK(tier.spill().experts == 0);
                CHECK(tier.ram_bytes() == expected_cold_bytes);
                CHECK(tier.ram_bytes() < (uint64_t) kV8Layers * (uint64_t) (kExperts - kV8Homes + 1) * L_hi.bytes);
                for (int t = 0; t < 50; ++t) {
                    tier.begin_token(1);
                    for (int l = 0; l < kV8Layers; ++l) {
                        int32_t ids[4] = {(t * 3 + 0) % kExperts, (t * 3 + 11) % kExperts,
                                          (t * 3 + 23) % kExperts, (t * 3 + 37) % kExperts};
                        core::ExpertTier::Lookup lk;
                        CHECK(tier.lookup(l, ids, 4, lk, err));
                        if (tier.fetch(l, lk) > 0) {
                            tier.await_fetch(nullptr);
                            tier.release_fetch(nullptr);
                        }
                        tier.promote(l, lk);
                        tier.mark_gap(nullptr);
                        tier.pump(l, 4);
                    }
                }
                tier.settle();
                std::vector<uint8_t> back(L_hi.bytes);
                for (int l = 0; l < kV8Layers; ++l) {
                    const auto& ly = v8_layers[(size_t) l];
                    for (int e = 0; e < kExperts; ++e) {
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = v8_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        const core::ExpertTier::Source src = tier.locate(l, e);
                        if (e < kV8Homes) {
                            CHECK(src.dev != nullptr);
                            if (src.dev) {
                                CHECK(cudaMemcpy(back.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                CHECK(std::memcmp(back.data(), want, sz) == 0);
                            }
                        } else {
                            CHECK(src.pinned != nullptr);
                            if (src.pinned) CHECK(std::memcmp(src.pinned, want, sz) == 0);
                        }
                    }
                }
                std::printf("expert_tier_test: v8 compact RAM beside GPU homes ok (ram_bytes=%llu == expected=%llu)\n",
                            (unsigned long long) tier.ram_bytes(), (unsigned long long) expected_cold_bytes);
            }
            // v8 copies-only 2-class VRAM cache (small + big slots), byte-aware fetch_impl, and capacity-safe lend/reclaim
            {
                core::ExpertTierSpec s2;
                s2.area = "basalt test";
                s2.name = "test-v8-tiered";
                s2.n_layers = kV8Layers;
                s2.n_expert = kExperts;
                s2.top_k = 4;
                s2.n_embd = kDim;
                s2.n_ff = kDim;
                s2.layers = v8_layers;
                s2.path = v8_path;
                s2.fd = v8_fd;
                s2.range = core::FileRange(v8_path, 0, v8_data.size());
                s2.diag_tier_ram = kExperts;   // all experts pinned in RAM -> copies-only (homes_.main == 0)
                s2.diag_tier_vram = 24;
                s2.fetch_scratch = 4;
                s2.admit_margin = 2;
                s2.victim_half_life = 64;
                s2.lend_segment = 2ull << 20;
                core::ExpertTier tier2(s2);
                core::LoadPlan plan2;
                core::ExpertTier::Reserve res2;
                bool ok2 = tier2.open(res2, h_rows, plan2, err);
                if (ok2) {
                    core::Loader loader2;
                    ok2 = loader2.run(plan2, err) && tier2.attach(err);
                }
                if (!ok2) std::fprintf(stderr, "v8 tiered copies: %s\n", err.c_str());
                CHECK(ok2);
                if (ok2) {
                    const uint64_t uniform_vram = (uint64_t) kV8Layers * 24ull * ((L_hi.bytes + 255) / 256 * 256);
                    const uint64_t actual_vram = tier2.slots_by_card()[0].bytes;
                    // Multi-class sizing saves VRAM compared to uniform max_blob slots (17 big + 7 small per layer)
                    CHECK(actual_vram < uniform_vram);
                    auto check_all_vram_bytes = [&]() {
                        std::vector<uint8_t> buf(L_hi.bytes);
                        for (int l = 0; l < kV8Layers; ++l) {
                            const auto& ly = v8_layers[(size_t) l];
                            for (int e = 0; e < kExperts; ++e) {
                                const core::ExpertTier::Source src = tier2.locate(l, e);
                                if (!src.dev) continue;
                                const uint64_t sz = ly.expert_bytes[(size_t) e];
                                const uint8_t* want = v8_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                CHECK(std::memcmp(buf.data(), want, sz) == 0);
                            }
                        }
                    };
                    check_all_vram_bytes();
                    // Verify byte-aware PCIe fetch prefers smaller cold scratch misses over bigger ones at equal nt:
                    // first evict/heat slots so cold misses do not earn permanent slots, then mix 2 big + 2 small misses.
                    for (int t = 0; t < 120; ++t) {
                        tier2.begin_token(1);
                        for (int l = 0; l < kV8Layers; ++l) {
                            int32_t ids[4] = {(t * 5 + 0) % kExperts, (t * 5 + 13) % kExperts,
                                              (t * 5 + 27) % kExperts, (t * 5 + 41) % kExperts};
                            core::ExpertTier::Lookup lk;
                            CHECK(tier2.lookup(l, ids, 4, lk, err));
                            if (tier2.fetch(l, lk) > 0) {
                                tier2.await_fetch(nullptr);
                                tier2.release_fetch(nullptr);
                            }
                            tier2.promote(l, lk);
                            tier2.mark_gap(nullptr);
                            tier2.pump(l, 4);
                        }
                    }
                    tier2.settle();
                    check_all_vram_bytes();
                    // Check byte-aware fetch ordering on layer 0: pick 2 resident-free big (<16) and 2 small (>=16) if available
                    {
                        std::vector<int32_t> big_miss, small_miss;
                        for (int e = 0; e < kExperts; ++e) {
                            if (tier2.locate(0, e).dev) continue;
                            if (e < 16 && big_miss.size() < 2) big_miss.push_back(e);
                            else if (e >= 16 && small_miss.size() < 2) small_miss.push_back(e);
                        }
                        if (big_miss.size() == 2 && small_miss.size() == 2) {
                            tier2.begin_token(1);
                            int32_t ids[4] = {big_miss[0], small_miss[0], big_miss[1], small_miss[1]};
                            core::ExpertTier::Lookup lk;
                            CHECK(tier2.lookup(0, ids, 4, lk, err));
                            const int n_f = tier2.fetch(0, lk);
                            if (n_f > 0 && n_f < 4) {
                                // Every fetched cold scratch miss should come from smaller blobs before bigger ones
                                // unless a big expert earned a permanent VRAM slot.
                                int small_fetched = (int) lk.fetched[1] + (int) lk.fetched[3];
                                CHECK(small_fetched > 0);
                            }
                            if (n_f > 0) {
                                tier2.await_fetch(nullptr);
                                tier2.release_fetch(nullptr);
                            }
                            tier2.settle();
                        }
                    }
                    // Verify capacity-safe lend() / keep_hottest() + reclaim(), and full lend_all() + tiered reclaim()
                    if (core::vmm::supported()) {
                        size_t fb = 0, tb = 0;
                        core::gpu_mem_info(&fb, &tb);
                        if (tier2.lend(fb + (actual_vram / 3))) {
                            check_all_vram_bytes();
                            CHECK(tier2.reclaim(err, /*restore_lent=*/true));
                            tier2.settle();
                            check_all_vram_bytes();
                        }
                    }
                    const int64_t slots_before = tier2.slots();
                    tier2.lend_all();
                    CHECK(tier2.slots() == 0);
                    CHECK(tier2.reclaim(err, /*restore_lent=*/true));
                    tier2.settle();
                    CHECK(tier2.slots() == slots_before);
                    check_all_vram_bytes();
                    std::printf("expert_tier_test: v8 2-class VRAM cache ok (vram=%llu < uniform=%llu)\n",
                                (unsigned long long) actual_vram, (unsigned long long) uniform_vram);
                }
            }
            // v8 3-class VRAM cache (Q8_0 > Q6_K > Q4_K) with layer_weights, multi-hop keep_hottest() augmenting
            // chains across partial lends, and byte-exact data integrity
            {
                constexpr int kQ8_0 = 8, k3Layers = 6;
                const kernels::NativeExpertLayout L_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
                const kernels::NativeExpertLayout L_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
                const kernels::NativeExpertLayout L_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
                CHECK(L_xl.bytes > L_md.bytes && L_md.bytes > L_sm.bytes);
                const uint64_t a_xl = (L_xl.bytes + 255) / 256 * 256;
                const uint64_t a_md = (L_md.bytes + 255) / 256 * 256;
                const uint64_t a_sm = (L_sm.bytes + 255) / 256 * 256;
                const std::string v3_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_v8_3class.bin";
                std::vector<uint8_t> v3_data;
                std::vector<core::ExpertTierSpec::Layer> v3_layers(k3Layers);
                Lcg rng3{67890};
                for (int l = 0; l < k3Layers; ++l) {
                    auto& ly = v3_layers[(size_t) l];
                    ly.gu_type = kQ8_0;
                    ly.d_type = kQ8_0;
                    ly.offset = v3_data.size();
                    ly.blob_bytes = L_xl.bytes;
                    ly.expert_gu_type.resize(kExperts);
                    ly.expert_up_type.resize(kExperts);
                    ly.expert_d_type.resize(kExperts);
                    ly.expert_offset.resize(kExperts);
                    ly.expert_bytes.resize(kExperts);
                    uint64_t rel = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        // 6 XL (e=0..5), 10 MD (e=6..15), 32 SM (e=16..47)
                        const int ty = e < 6 ? kQ8_0 : (e < 16 ? kQ6K : kQ4K);
                        const uint64_t sz = e < 6 ? L_xl.bytes : (e < 16 ? L_md.bytes : L_sm.bytes);
                        ly.expert_gu_type[(size_t) e] = ty;
                        ly.expert_up_type[(size_t) e] = ty;
                        ly.expert_d_type[(size_t) e] = ty;
                        ly.expert_offset[(size_t) e] = rel;
                        ly.expert_bytes[(size_t) e] = sz;
                        const size_t base = v3_data.size();
                        v3_data.resize(base + (size_t) sz);
                        for (size_t i = 0; i < (size_t) sz; ++i) v3_data[base + i] = (uint8_t) rng3.next();
                        rel += sz;
                    }
                }
                {
                    std::ofstream f(v3_path, std::ios::binary | std::ios::trunc);
                    f.write((const char*) v3_data.data(), (std::streamsize) v3_data.size());
                }
                const int v3_fd = platform::open_fd_utf8(v3_path);
                CHECK(v3_fd >= 0);
                if (v3_fd >= 0) {
                    core::ExpertTierSpec s3;
                    s3.area = "basalt test";
                    s3.name = "test-v8-3class";
                    s3.n_layers = k3Layers;
                    s3.n_expert = kExperts;
                    s3.top_k = 4;
                    s3.n_embd = kDim;
                    s3.n_ff = kDim;
                    s3.layers = v3_layers;
                    s3.path = v3_path;
                    s3.fd = v3_fd;
                    s3.range = core::FileRange(v3_path, 0, v3_data.size());
                    s3.diag_tier_ram = kExperts;
                    s3.diag_tier_vram = 24;
                    s3.layer_weights = {1.25f, 1.25f, 1.0f, 1.0f, 0.75f, 0.75f};
                    s3.victim_half_life = 64;
                    s3.lend_segment = 2ull << 20;
                    core::ExpertTier tier3(s3);
                    core::LoadPlan plan3;
                    core::ExpertTier::Reserve res3;
                    bool ok3 = tier3.open(res3, h_rows, plan3, err);
                    if (ok3) {
                        core::Loader loader3;
                        ok3 = loader3.run(plan3, err) && tier3.attach(err);
                    }
                    if (!ok3) std::fprintf(stderr, "v8 3-class: %s\n", err.c_str());
                    CHECK(ok3);
                    if (ok3) {
                        const uint64_t uniform_3 = (uint64_t) k3Layers * 24ull * a_xl;
                        // Best possible 2-class packing for N=24 (16 > SM + 3 slack = 19 XL + 5 SM, or 9 XL + 15 MD)
                        const uint64_t best_2class_per_layer = std::min(19ull * a_xl + 5ull * a_sm, 9ull * a_xl + 15ull * a_md);
                        const uint64_t two_class_3 = (uint64_t) k3Layers * best_2class_per_layer;
                        const uint64_t actual_3 = tier3.slots_by_card()[0].bytes;
                        CHECK(actual_3 < two_class_3 && two_class_3 < uniform_3);
                        auto check_3class_bytes = [&]() {
                            std::vector<uint8_t> buf(L_xl.bytes);
                            for (int l = 0; l < k3Layers; ++l) {
                                const auto& ly = v3_layers[(size_t) l];
                                for (int e = 0; e < kExperts; ++e) {
                                    const core::ExpertTier::Source src = tier3.locate(l, e);
                                    if (!src.dev) continue;
                                    const uint64_t sz = ly.expert_bytes[(size_t) e];
                                    const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                    CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                    CHECK(std::memcmp(buf.data(), want, sz) == 0);
                                }
                            }
                        };
                        check_3class_bytes();
                        // Churn all 3 size classes (putting small/mid experts into larger slots too) to stress
                        // multi-hop augmenting chains during partial lend() / keep_hottest().
                        Lcg r3{54321};
                        for (int t = 0; t < 200; ++t) {
                            tier3.begin_token(1);
                            for (int l = 0; l < k3Layers; ++l) {
                                int32_t ids[4];
                                int n = 0;
                                while (n < 4) {
                                    const int32_t e = (int32_t) (r3.next() % kExperts);
                                    bool dup = false;
                                    for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                                    if (!dup) ids[n++] = e;
                                }
                                core::ExpertTier::Lookup lk;
                                CHECK(tier3.lookup(l, ids, 4, lk, err));
                                if (tier3.fetch(l, lk) > 0) tier3.await_fetch(nullptr);
                                tier3.promote(l, lk);
                                tier3.mark_gap(nullptr);
                                tier3.pump(l, 4);
                            }
                        }
                        tier3.settle();
                        check_3class_bytes();
                        if (core::vmm::supported()) {
                            size_t fb = 0, tb = 0;
                            core::gpu_mem_info(&fb, &tb);
                            if (tier3.lend(fb + (actual_3 / 3))) {
                                check_3class_bytes();
                                // Second shrink on top of first shrink to exercise tighter prefix classes
                                core::gpu_mem_info(&fb, &tb);
                                if (tier3.lend(fb + s3.lend_segment)) check_3class_bytes();
                                CHECK(tier3.reclaim(err, /*restore_lent=*/true));
                                tier3.settle();
                                check_3class_bytes();
                            }
                        }
                        const int64_t slots_3 = tier3.slots();
                        tier3.lend_all();
                        CHECK(tier3.slots() == 0);
                        CHECK(tier3.reclaim(err, /*restore_lent=*/true));
                        tier3.settle();
                        CHECK(tier3.slots() == slots_3);
                        check_3class_bytes();
                        std::printf("expert_tier_test: v8 3-class VRAM cache ok (vram=%llu < 2class=%llu < uniform=%llu)\n",
                                    (unsigned long long) actual_3, (unsigned long long) two_class_3, (unsigned long long) uniform_3);
                    }
                    // v8 compact peer slots (homes_.file == 0) and spill fallback (homes_.file > 0) on 2+ GPUs
                    if (n_dev >= 2) {
                        size_t f1 = 0, t1 = 0;
                        cudaSetDevice(1);
                        const bool mem1_ok = core::gpu_mem_info(&f1, &t1) == cudaSuccess;
                        cudaSetDevice(0);
                        const int64_t f1_mib = (int64_t) (f1 >> 20);
                        // Leave ~24 MiB above reserve on GPU 1 (after open_plain's ~16 MiB scratch): enough for
                        // a handful of uniform slots (1.2 MiB/slot) and strictly more compact slots (0.65 MiB/slot).
                        if (mem1_ok && f1_mib > 64) {
                            const int tight_reserve = (int) (f1_mib - 24);
                            auto run_peer_case = [&](int diag_ram, bool expect_compact, int& out_homes) {
                                core::ExpertTierSpec sp = s3;
                                sp.name = expect_compact ? "test-v8-peer-compact" : "test-v8-peer-spill";
                                sp.diag_tier_ram = diag_ram;
                                sp.diag_tier_vram = 8;
                                sp.layer_weights.clear();
                                sp.lend_segment = 0;
                                sp.peer_reserve_mib = tight_reserve;
                                sp.gpus.mode = program::GpuMode::Peer;
                                sp.gpus.cards.resize(2);
                                sp.gpus.cards[0].device = 0;
                                sp.gpus.cards[1].device = 1;
                                core::ExpertTier tp(sp);
                                core::LoadPlan pl;
                                core::ExpertTier::Reserve rp;
                                std::string perr;
                                bool okp = tp.open(rp, h_rows, pl, perr);
                                if (okp) {
                                    core::Loader ld;
                                    okp = ld.run(pl, perr) && tp.attach(perr);
                                }
                                if (!okp) std::fprintf(stderr, "%s: %s\n", sp.name.c_str(), perr.c_str());
                                CHECK(okp);
                                if (!okp) return;
                                out_homes = tp.peer_homes();
                                CHECK(tp.peer_compact() == expect_compact);
                                CHECK(out_homes > 0 && out_homes <= kExperts);
                                // Verify every peer-homed expert's bytes on GPU 1 are bit-exact against v3_data.
                                std::vector<uint8_t> buf(L_xl.bytes);
                                int checked_peer = 0;
                                for (int l = 0; l < k3Layers; ++l) {
                                    const auto& ly = v3_layers[(size_t) l];
                                    for (int e = 0; e < kExperts; ++e) {
                                        const core::ExpertTier::Source src = tp.locate(l, e);
                                        if (!src.peer) continue;
                                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                                        const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                        cudaSetDevice(1);
                                        CHECK(cudaMemcpy(buf.data(), src.peer, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                        cudaSetDevice(0);
                                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                                        ++checked_peer;
                                    }
                                }
                                CHECK(checked_peer == k3Layers * out_homes);
                            };
                            int compact_h = 0, spill_h = 0;
                            run_peer_case(kExperts, /*expect_compact=*/true, compact_h);
                            run_peer_case(2, /*expect_compact=*/false, spill_h);
                            CHECK(compact_h > spill_h);
                            std::printf("expert_tier_test: v8 peer compact ok (compact=%d > spill_uniform=%d homes/layer)\n",
                                        compact_h, spill_h);
                        }
                    }
                    {
                        // Permanent VRAM homes (partial RAM + 100% VRAM) on a v8 per-expert pack: exact compact VRAM
                        // sizing; and for 100% VRAM homes (homes_.ram == 0), zero host RAM and zero fetch scratch.
                        auto run_home_case = [&](const char* cname, int n_vram, int n_ram, uint64_t exact_b, bool all_vram) {
                            core::ExpertTierSpec sh;
                            sh.area = "basalt test";
                            sh.name = cname;
                            sh.n_layers = k3Layers;
                            sh.n_expert = kExperts;
                            sh.top_k = 4;
                            sh.n_embd = kDim;
                            sh.n_ff = kDim;
                            sh.layers = v3_layers;
                            sh.path = v3_path;
                            sh.fd = v3_fd;
                            sh.range = core::FileRange(v3_path, 0, v3_data.size());
                            sh.keep_homes = true;
                            sh.fetch_scratch = all_vram ? 6 : 0;
                            sh.diag_tier_vram = n_vram;
                            sh.diag_tier_ram = n_ram;
                            core::ExpertTier th(sh);
                            core::LoadPlan pl;
                            core::ExpertTier::Reserve res;
                            bool ok_h = th.open(res, h_rows, pl, err);
                            if (ok_h) {
                                core::Loader ld;
                                ok_h = ld.run(pl, err) && th.attach(err);
                            }
                            if (!ok_h) std::fprintf(stderr, "%s: %s\n", cname, err.c_str());
                            CHECK(ok_h);
                            if (!ok_h) return;
                            const uint64_t uniform_h = (uint64_t) k3Layers * (uint64_t) n_vram * a_xl;
                            const uint64_t actual_h = th.slots_by_card()[0].bytes;
                            CHECK(th.slots() == (int64_t) k3Layers * n_vram);
                            CHECK(actual_h == exact_b && actual_h < uniform_h);
                            if (all_vram) {
                                CHECK(th.ram_bytes() == 0);
                                CHECK(th.fetch_scratch_bytes() == 0);
                            }
                            auto verify_homes = [&]() {
                                int n_dev = 0;
                                std::vector<uint8_t> buf(L_xl.bytes);
                                for (int l = 0; l < k3Layers; ++l) {
                                    const auto& ly = v3_layers[(size_t) l];
                                    for (int e = 0; e < kExperts; ++e) {
                                        const core::ExpertTier::Source src = th.locate(l, e);
                                        if (e < n_vram) {
                                            CHECK(src.dev != nullptr && (!all_vram || src.pinned == nullptr));
                                            if (!src.dev) continue;
                                            ++n_dev;
                                            const uint64_t sz = ly.expert_bytes[(size_t) e];
                                            const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                                        } else {
                                            CHECK(src.dev == nullptr && src.pinned != nullptr);
                                        }
                                    }
                                }
                                CHECK(n_dev == k3Layers * n_vram);
                            };
                            verify_homes();
                            Lcg rh{all_vram ? 13579u : 98765u};
                            for (int t = 0; t < 100; ++t) {
                                th.begin_token(1);
                                for (int l = 0; l < k3Layers; ++l) {
                                    int32_t ids[4];
                                    int n = 0;
                                    while (n < 4) {
                                        const int32_t e = (int32_t) (rh.next() % kExperts);
                                        bool dup = false;
                                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                                        if (!dup) ids[n++] = e;
                                    }
                                    core::ExpertTier::Lookup lk;
                                    CHECK(th.lookup(l, ids, 4, lk, err));
                                    if (all_vram) {
                                        for (int j = 0; j < 4; ++j) CHECK(lk.dev[j] != nullptr);
                                        CHECK(th.fetch(l, lk) == 0);
                                    } else {
                                        if (th.fetch(l, lk) > 0) th.await_fetch(nullptr);
                                        th.promote(l, lk);
                                        th.mark_gap(nullptr);
                                        th.pump(l, 4);
                                    }
                                }
                            }
                            if (!all_vram) { th.settle(); verify_homes(); }
                            std::printf("expert_tier_test: %s ok (vram=%llu == exact=%llu < uniform=%llu)\n",
                                        cname, (unsigned long long) actual_h, (unsigned long long) exact_b, (unsigned long long) uniform_h);
                        };
                        run_home_case("test-v8-compact-homes", 24, kExperts - 24,
                                      (uint64_t) k3Layers * (6ull * a_xl + 10ull * a_md + 8ull * a_sm), false);
                        run_home_case("test-v8-all-vram-homes", kExperts, 0,
                                      (uint64_t) k3Layers * (6ull * a_xl + 10ull * a_md + 32ull * a_sm), true);
                    }
                    platform::close_fd(v3_fd);
                }
            }
            cudaFreeHost(h_rows);
            platform::close_fd(v8_fd);
        }
    }
    // Batched H2D DMA helper (`copy_blobs_h2d`) + non-blocking H2D promotion landing, inflight dedup, and settle convergence.
    {
        // 1. copy_blobs_h2d: 0, 1, and 8 variable-sized blobs on a non-blocking stream, plus null-stream fallback.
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
            CHECK(core::copy_blobs_h2d(dsts, srcs, lens, 0, st) == cudaSuccess);
            CHECK(cudaMemsetAsync(d_dst, 0, total_b, st) == cudaSuccess);
            CHECK(core::copy_blobs_h2d(dsts, srcs, lens, 1, st) == cudaSuccess);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            std::vector<uint8_t> back(total_b, 0);
            CHECK(cudaMemcpy(back.data(), d_dst, total_b, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), h_src, lens[0]) == 0);

            // Multi-blob batch on non-blocking stream (exercises cudaMemcpyBatchAsync on CUDA 12.8+)
            CHECK(cudaMemsetAsync(d_dst, 0, total_b, st) == cudaSuccess);
            CHECK(core::copy_blobs_h2d(dsts, srcs, lens, kNBlobs, st, /*background=*/true) == cudaSuccess);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(cudaMemcpy(back.data(), d_dst, total_b, cudaMemcpyDeviceToHost) == cudaSuccess);
            off = 0;
            for (size_t i = 0; i < kNBlobs; ++i) {
                if (lens[i] > 0) CHECK(std::memcmp(back.data() + off, h_src + off, lens[i]) == 0);
                off += (lens[i] + 255) & ~size_t(255);
            }

            // Legacy null stream fallback must also succeed without breaking batch mode
            CHECK(cudaMemsetAsync(d_dst, 0, total_b, nullptr) == cudaSuccess);
            CHECK(core::copy_blobs_h2d(dsts, srcs, lens, kNBlobs, nullptr, /*background=*/false) == cudaSuccess);
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
            CHECK(cudaMemcpy(back.data(), d_dst, total_b, cudaMemcpyDeviceToHost) == cudaSuccess);
            off = 0;
            for (size_t i = 0; i < kNBlobs; ++i) {
                if (lens[i] > 0) CHECK(std::memcmp(back.data() + off, h_src + off, lens[i]) == 0);
                off += (lens[i] + 255) & ~size_t(255);
            }
        }
        if (st) cudaStreamDestroy(st);
        if (d_dst) cudaFree(d_dst);
        if (h_src) cudaFreeHost(h_src);

        // 2. Non-blocking H2D land() + inflight_ dedup + settle() convergence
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
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        CHECK(ok);
        if (ok) {
            auto resident_count = [&](int l) {
                int c = 0;
                for (int e = 0; e < kExperts; ++e) c += tier.locate(l, e).dev != nullptr;
                return c;
            };
            CHECK(resident_count(0) == kSlots);

            // Hold copy_stream_ behind a host-gated event on a separate stream so the H2D promotion stays pending.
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

            // Now issue behind gate_st so the H2D copy enters pending_ and stays NotReady.
            CHECK(cudaLaunchHostFunc(gate_st, wait_cb, &gate) == cudaSuccess);
            tier.mark_gap(gate_st);
            tier.pump(-1, core::ExpertTier::kAllPieces);

            // Repeated lookup + pump(0, 0) + promote while H2D copy is NotReady must NOT block and must NOT double-claim!
            tier.begin_token(1);
            tier.pump(0, 0);
            core::ExpertTier::Lookup lk2;
            CHECK(tier.lookup(0, &target_e, 1, lk2, err));
            CHECK(lk2.dev[0] == nullptr);
            tier.promote(0, lk2);
            // Still exactly kSlots - 1 other experts resident (a duplicate claim would have evicted a second slot -> kSlots - 2).
            CHECK(resident_count(0) == kSlots - 1);

            // Release gate and verify settle() converges cleanly with bit-exact bytes.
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
            std::printf("expert_tier_test: dma_batch + non-blocking land + inflight dedup ok\n");
        }
        cudaFreeHost(h_rows);
    }
    // Prefill routing histogram warming: reclaim(err, true, hist), warm_from_hist(async & sync), diag_tier_frozen,
    // compact permanent homes protection, and multi-class v8 slot capacity safety.
    {
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);

        // 1. reclaim(err, true, hist) fills empty lent slots with top-hist experts; warm_from_hist(async) warms cold slots.
        {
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
            if (ok) {
                // Initially seeded with experts 0..kSlots-1
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < kSlots; ++e) CHECK(tier.locate(l, e).dev != nullptr);

                // Histogram strongly favors the top kSlots high-id experts (kExperts - kSlots .. kExperts - 1)
                std::vector<float> hist((size_t) kLayers * (size_t) kExperts, 0.0f);
                for (int l = 0; l < kLayers; ++l)
                    for (int i = 0; i < kSlots; ++i)
                        hist[(size_t) l * (size_t) kExperts + (size_t) (kExperts - 1 - i)] = (float) (100 - i);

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

                // Now forget_use() (cold slots) and warm_from_hist(..., async_swaps=true) toward mid-range experts 20..20+kSlots-1
                tier.forget_use();
                std::vector<float> hist2((size_t) kLayers * (size_t) kExperts, 0.0f);
                for (int l = 0; l < kLayers; ++l)
                    for (int i = 0; i < 3; ++i)
                        hist2[(size_t) l * (size_t) kExperts + (size_t) (20 + i)] = (float) (50 - i);
                tier.warm_from_hist(hist2.data(), (int64_t) hist2.size(), /*async_swaps=*/true);
                tier.pump(-1, core::ExpertTier::kAllPieces);
                tier.settle();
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
            }
        }

        // 2. diag_tier_frozen: warm_from_hist is a strict no-op
        {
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
            if (ok) {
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
            }
        }

        // 3. Compact permanent homes (homes_.main > 0, spare_ < 0) + multi-class v8 slot capacity safety
        {
            constexpr int kQ6K = 14, kV8L = 4, kHomes = 12;
            const kernels::NativeExpertLayout L_hi = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
            const kernels::NativeExpertLayout L_lo = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
            const std::string hv_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_hist_v8.bin";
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
                    // 16 big (Q6_K: 0..15) + 32 small (Q4_K: 16..47)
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
            if (hv_fd >= 0) {
                // 3a. Compact permanent homes: base_ home slots 0..kHomes-1 must NEVER be touched by warm_from_hist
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
                // 3b. Multi-class v8 copies-only cache: warm_from_hist & reclaim(..., hist) respect slot capacities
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
                    sm.diag_tier_vram = 24;   // 2-class: big slots + small slots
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
                        // Put high hist on small experts 40..47 (must land in small/fitting slots) and big experts 8..15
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
                            // Hot small experts 40..47 must all be resident
                            for (int e = 40; e < 48; ++e) CHECK(tm.locate(l, e).dev != nullptr);
                            // Hot big experts 8..15 must all be resident
                            for (int e = 8; e < 16; ++e) CHECK(tm.locate(l, e).dev != nullptr);
                        }
                    }
                }
                platform::close_fd(hv_fd);
            }
        }
        cudaFreeHost(h_rows);
        std::printf("expert_tier_test: prefill hist warming + frozen + compact homes + v8 multiclass ok\n");
    }
    platform::close_fd(fd);
    std::printf("expert_tier_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
