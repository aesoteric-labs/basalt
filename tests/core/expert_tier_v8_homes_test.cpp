// tests/core/expert_tier_v8_homes_test.cpp - tiered multi-class VRAM slots for v8 main-card homes (homes_.main > 0):
// capacity-matched placement, VRAM savings vs uniform max_b, capacity-safe home swaps with file spill, and exact
// zero-slack sizing when all experts reside as main-card homes.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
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

constexpr int kLayers = 6, kExperts = 48, kDim = 256, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;

    const kernels::NativeExpertLayout l_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    const kernels::NativeExpertLayout l_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
    const kernels::NativeExpertLayout l_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    CHECK(l_xl.bytes > l_md.bytes && l_md.bytes > l_sm.bytes);
    const uint64_t a_xl = (l_xl.bytes + 255) / 256 * 256;
    const uint64_t a_md = (l_md.bytes + 255) / 256 * 256;
    const uint64_t a_sm = (l_sm.bytes + 255) / 256 * 256;

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_v8_homes.bin";
    std::vector<uint8_t> data;
    std::vector<core::ExpertTierSpec::Layer> layers(kLayers);
    Lcg rng{67890};
    for (int l = 0; l < kLayers; ++l) {
        auto& ly = layers[(size_t) l];
        ly.gu_type = kQ8_0;
        ly.d_type = kQ8_0;
        ly.offset = data.size();
        ly.blob_bytes = l_xl.bytes;
        ly.expert_gu_type.resize(kExperts);
        ly.expert_up_type.resize(kExperts);
        ly.expert_d_type.resize(kExperts);
        ly.expert_offset.resize(kExperts);
        ly.expert_bytes.resize(kExperts);
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            // 6 XL (e=0..5), 10 MD (e=6..15), 32 SM (e=16..47)
            const int ty = e < 6 ? kQ8_0 : (e < 16 ? kQ6K : kQ4K);
            const uint64_t sz = e < 6 ? l_xl.bytes : (e < 16 ? l_md.bytes : l_sm.bytes);
            ly.expert_gu_type[(size_t) e] = ty;
            ly.expert_up_type[(size_t) e] = ty;
            ly.expert_d_type[(size_t) e] = ty;
            ly.expert_offset[(size_t) e] = rel;
            ly.expert_bytes[(size_t) e] = sz;
            const size_t base = data.size();
            data.resize(base + (size_t) sz);
            for (size_t i = 0; i < (size_t) sz; ++i) data[base + i] = (uint8_t) rng.next();
            rel += sz;
        }
    }
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);

    // 1. v8 3-class main-card homes (homes_.main > 0): capacity-matched placement, VRAM savings vs uniform max_b,
    //    and capacity-safe home swaps when experts spill to the file (spare_ >= 0).
    {
        core::ExpertTierSpec s4;
        s4.area = "basalt test";
        s4.name = "test-v8-homes-tiered";
        s4.n_layers = kLayers;
        s4.n_expert = kExperts;
        s4.top_k = 4;
        s4.n_embd = kDim;
        s4.n_ff = kDim;
        s4.layers = layers;
        s4.path = path;
        s4.fd = fd;
        s4.range = core::FileRange(path, 0, data.size());
        s4.diag_tier_vram = 24;
        s4.diag_tier_ram = 12;
        s4.keep_homes = true;   // homes_.main = 24, homes_.ram = 12, homes_.file = 12
        s4.victim_half_life = 64;
        core::ExpertTier tier4(s4);
        core::LoadPlan plan4;
        core::ExpertTier::Reserve res4;
        std::string err;
        bool ok4 = tier4.open(res4, h_rows, plan4, err);
        if (ok4) {
            core::Loader loader4;
            ok4 = loader4.run(plan4, err) && tier4.attach(err);
        }
        if (!ok4) std::fprintf(stderr, "v8 tiered homes: %s\n", err.c_str());
        CHECK(ok4);
        if (ok4) {
            const uint64_t uniform_h = (uint64_t) kLayers * 24ull * a_xl;
            const uint64_t actual_h = tier4.slots_by_card()[0].bytes;
            CHECK(actual_h < uniform_h);
            auto check_homes_bytes = [&]() {
                std::vector<uint8_t> buf(l_xl.bytes);
                for (int l = 0; l < kLayers; ++l) {
                    const auto& ly = layers[(size_t) l];
                    for (int e = 0; e < kExperts; ++e) {
                        const core::ExpertTier::Source src = tier4.locate(l, e);
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        if (src.dev) {
                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                        } else if (src.pinned) {
                            CHECK(std::memcmp(src.pinned, want, sz) == 0);
                        }
                    }
                }
            };
            check_homes_bytes();
            Lcg r4{13579};
            for (int t = 0; t < 100; ++t) {
                tier4.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[4];
                    int n = 0;
                    while (n < 4) {
                        const int32_t e = (int32_t) (r4.next() % kExperts);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier4.lookup(l, ids, 4, lk, err));
                    CHECK(tier4.await_reads(err));
                    tier4.promote(l, lk);
                    tier4.mark_gap(nullptr);
                    tier4.pump(l, 4);
                }
            }
            tier4.settle();
            check_homes_bytes();
            std::printf("expert_tier_v8_homes_test: v8 3-class main homes ok (vram=%llu < uniform=%llu)\n",
                        (unsigned long long) actual_h, (unsigned long long) uniform_h);
        }
    }

    // 2. v8 3-class full-resident main homes (homes_.main == kExperts): exact zero-slack multi-class sizing.
    {
        core::ExpertTierSpec s5;
        s5.area = "basalt test";
        s5.name = "test-v8-homes-all";
        s5.n_layers = kLayers;
        s5.n_expert = kExperts;
        s5.top_k = 4;
        s5.n_embd = kDim;
        s5.n_ff = kDim;
        s5.layers = layers;
        s5.path = path;
        s5.fd = fd;
        s5.range = core::FileRange(path, 0, data.size());
        s5.diag_tier_vram = kExperts;
        s5.diag_tier_ram = 0;
        s5.keep_homes = true;   // homes_.main = kExperts, homes_.ram = 0, homes_.file = 0
        core::ExpertTier tier5(s5);
        core::LoadPlan plan5;
        core::ExpertTier::Reserve res5;
        std::string err;
        bool ok5 = tier5.open(res5, h_rows, plan5, err);
        if (ok5) {
            core::Loader loader5;
            ok5 = loader5.run(plan5, err) && tier5.attach(err);
        }
        if (!ok5) std::fprintf(stderr, "v8 tiered all-homes: %s\n", err.c_str());
        CHECK(ok5);
        if (ok5) {
            const uint64_t exact_all = (uint64_t) kLayers * (6ull * a_xl + 10ull * a_md + 32ull * a_sm);
            const uint64_t uniform_all = (uint64_t) kLayers * (uint64_t) kExperts * a_xl;
            const uint64_t actual_all = tier5.slots_by_card()[0].bytes;
            CHECK(actual_all == exact_all && actual_all < uniform_all);
            std::vector<uint8_t> buf(l_xl.bytes);
            for (int l = 0; l < kLayers; ++l) {
                const auto& ly = layers[(size_t) l];
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier5.locate(l, e);
                    CHECK(src.dev != nullptr);
                    if (src.dev) {
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                    }
                }
            }
            std::printf("expert_tier_v8_homes_test: v8 full-resident main homes ok (vram=%llu == exact=%llu < uniform=%llu)\n",
                        (unsigned long long) actual_all, (unsigned long long) exact_all,
                        (unsigned long long) uniform_all);
        }
    }

    // 3. v8 compact RAM + main-card homes (homes_.main > 0, homes_.ram > 0, homes_.file == 0):
    //    exercises XL/MD/SM experts in BOTH VRAM and RAM, verifying compact RAM + 1 max-blob swap spare per layer,
    //    dynamic base_ VRAM home swapping across all 3 size classes (including misses staged through fetch_scratch_),
    //    byte-for-byte integrity across all experts, and gentle decay_use().
    {
        const std::string mix_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_v8_homes_mix.bin";
        std::vector<uint8_t> mix_data;
        std::vector<core::ExpertTierSpec::Layer> mix_layers(kLayers);
        Lcg mrng{98765};
        for (int l = 0; l < kLayers; ++l) {
            auto& ly = mix_layers[(size_t) l];
            ly.gu_type = kQ8_0;
            ly.d_type = kQ8_0;
            ly.offset = mix_data.size();
            ly.blob_bytes = l_xl.bytes;
            ly.expert_gu_type.resize(kExperts);
            ly.expert_up_type.resize(kExperts);
            ly.expert_d_type.resize(kExperts);
            ly.expert_offset.resize(kExperts);
            ly.expert_bytes.resize(kExperts);
            uint64_t rel = 0;
            for (int e = 0; e < kExperts; ++e) {
                // Mix XL (e%6==0: 4 in VRAM, 4 in RAM), MD (e%6==1..2: 8 in VRAM, 8 in RAM), SM (rest: 12 in VRAM, 12 in RAM)
                const int m6 = e % 6;
                const int ty = m6 == 0 ? kQ8_0 : (m6 <= 2 ? kQ6K : kQ4K);
                const uint64_t sz = m6 == 0 ? l_xl.bytes : (m6 <= 2 ? l_md.bytes : l_sm.bytes);
                ly.expert_gu_type[(size_t) e] = ty;
                ly.expert_up_type[(size_t) e] = ty;
                ly.expert_d_type[(size_t) e] = ty;
                ly.expert_offset[(size_t) e] = rel;
                ly.expert_bytes[(size_t) e] = sz;
                const size_t base = mix_data.size();
                mix_data.resize(base + (size_t) sz);
                for (size_t i = 0; i < (size_t) sz; ++i) mix_data[base + i] = (uint8_t) mrng.next();
                rel += sz;
            }
        }
        {
            std::ofstream f(mix_path, std::ios::binary | std::ios::trunc);
            f.write((const char*) mix_data.data(), (std::streamsize) mix_data.size());
        }
        const int mix_fd = platform::open_fd_utf8(mix_path);
        CHECK(mix_fd >= 0);
        if (mix_fd >= 0) {
            core::ExpertTierSpec s6;
            s6.area = "basalt test";
            s6.name = "test-v8-compact-ram-homeswap";
            s6.n_layers = kLayers;
            s6.n_expert = kExperts;
            s6.top_k = 4;
            s6.n_embd = kDim;
            s6.n_ff = kDim;
            s6.layers = mix_layers;
            s6.path = mix_path;
            s6.fd = mix_fd;
            s6.range = core::FileRange(mix_path, 0, mix_data.size());
            s6.diag_tier_vram = 24;
            s6.diag_tier_ram = 24;
            s6.keep_homes = true;   // homes_.main = 24 (e=0..23), homes_.ram = 24 (e=24..47), homes_.file = 0
            s6.victim_half_life = 64;
            s6.admit_margin = 2;
            s6.fetch_scratch = 4;
            core::ExpertTier tier6(s6);
            core::LoadPlan plan6;
            core::ExpertTier::Reserve res6;
            std::string err;
            bool ok6 = tier6.open(res6, h_rows, plan6, err);
            if (ok6) {
                core::Loader loader6;
                ok6 = loader6.run(plan6, err) && tier6.attach(err);
            }
            if (!ok6) std::fprintf(stderr, "v8 compact ram homeswap: %s\n", err.c_str());
            CHECK(ok6);
            if (ok6) {
                CHECK(tier6.main_card_homes() == 24);
                const uint64_t uniform_ram = (uint64_t) kLayers * 25ull * l_xl.bytes;
                const uint64_t exact_compact_plus_spare =
                    (uint64_t) kLayers * (4ull * l_xl.bytes + 8ull * l_md.bytes + 12ull * l_sm.bytes + l_xl.bytes);
                CHECK(tier6.ram_bytes() == exact_compact_plus_spare);
                CHECK(tier6.ram_bytes() < uniform_ram);

                auto check_all_bytes = [&]() {
                    std::vector<uint8_t> buf(l_xl.bytes);
                    for (int l = 0; l < kLayers; ++l) {
                        const auto& ly = mix_layers[(size_t) l];
                        int n_dev = 0, n_ram = 0;
                        for (int e = 0; e < kExperts; ++e) {
                            const core::ExpertTier::Source src = tier6.locate(l, e);
                            const uint64_t sz = ly.expert_bytes[(size_t) e];
                            const uint8_t* want = mix_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                            CHECK((src.dev != nullptr) ^ (src.pinned != nullptr));
                            if (src.dev) {
                                ++n_dev;
                                CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                CHECK(std::memcmp(buf.data(), want, sz) == 0);
                            } else if (src.pinned) {
                                ++n_ram;
                                CHECK(std::memcmp(src.pinned, want, sz) == 0);
                            }
                        }
                        CHECK(n_dev == 24);
                        CHECK(n_ram == 24);
                    }
                };
                check_all_bytes();

                // Repeatedly route to RAM-homed experts across ALL 3 size classes (e=24 XL, e=25 MD, e=26 MD, e=27 SM)
                // alongside fetch() into scratch + promote() so base_ home swaps must fire for all 3 classes.
                for (int t = 0; t < 20; ++t) {
                    tier6.begin_token(1);
                    for (int l = 0; l < kLayers; ++l) {
                        const int32_t ids[4] = {24, 25, 26, 27};
                        core::ExpertTier::Lookup lk;
                        CHECK(tier6.lookup(l, ids, 4, lk, err));
                        (void) tier6.fetch(l, lk);
                        tier6.await_fetch(nullptr);
                        tier6.release_fetch(nullptr);
                        tier6.promote(l, lk);
                        tier6.mark_gap(nullptr);
                        tier6.pump(l, 8);
                    }
                    if (t == 6) tier6.decay_use();
                }
                tier6.settle();
                int swapped_in = 0;
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 24; e < 28; ++e)
                        if (tier6.locate(l, e).dev != nullptr) ++swapped_in;
                CHECK(swapped_in == kLayers * 4);
                check_all_bytes();

                // Stress random traffic across all 48 mixed-size experts for 80 tokens.
                Lcg r6{24680};
                for (int t = 0; t < 80; ++t) {
                    tier6.begin_token(1);
                    for (int l = 0; l < kLayers; ++l) {
                        int32_t ids[4];
                        int n = 0;
                        while (n < 4) {
                            const int32_t e = (int32_t) (r6.next() % kExperts);
                            bool dup = false;
                            for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                            if (!dup) ids[n++] = e;
                        }
                        core::ExpertTier::Lookup lk;
                        CHECK(tier6.lookup(l, ids, 4, lk, err));
                        (void) tier6.fetch(l, lk);
                        tier6.await_fetch(nullptr);
                        tier6.release_fetch(nullptr);
                        tier6.promote(l, lk);
                        tier6.mark_gap(nullptr);
                        tier6.pump(l, 8);
                    }
                }
                // Stress decode-like non-blocking land pattern: pump(l, 0) -> lookup -> fetch -> promote -> mark_gap -> pump(-1, 4)
                // across mixed-size experts so home swaps stay async across layers and only sync when ids touch in/out.
                for (int t = 0; t < 60; ++t) {
                    tier6.begin_token(4);
                    for (int l = 0; l < kLayers; ++l) {
                        tier6.pump(l, 0);
                        int32_t ids[6];
                        int n = 0;
                        while (n < 6) {
                            const int32_t e = (int32_t) (r6.next() % kExperts);
                            bool dup = false;
                            for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                            if (!dup) ids[n++] = e;
                        }
                        core::ExpertTier::Lookup lk;
                        CHECK(tier6.lookup(l, ids, 6, lk, err));
                        if (tier6.fetch(l, lk) > 0) {
                            tier6.await_fetch(nullptr);
                            tier6.release_fetch(nullptr);
                        }
                        tier6.promote(l, lk);
                        tier6.mark_gap(nullptr);
                        tier6.pump(-1, 6);
                    }
                    tier6.pump(-1, core::ExpertTier::kAllPieces);
                }
                tier6.settle();
                check_all_bytes();
                std::printf("expert_tier_v8_homes_test: v8 compact RAM home-swap ok (ram=%llu < uniform=%llu, swapped=%d/%d)\n",
                            (unsigned long long) tier6.ram_bytes(), (unsigned long long) uniform_ram,
                            swapped_in, kLayers * 4);
            }
            platform::close_fd(mix_fd);
        }
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_v8_homes_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
