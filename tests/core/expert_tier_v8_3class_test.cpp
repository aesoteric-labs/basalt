// tests/core/expert_tier_v8_3class_test.cpp - v8 3-class VRAM cache (Q8_0 > Q6_K > Q4_K) with layer_weights,
// multi-hop keep_hottest() augmenting chains across partial lends, v8 compact peer slots, and permanent VRAM homes.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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

constexpr int k3Layers = 6, kExperts = 48, kDim = 256, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;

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
    if (v3_fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    std::string err;

    // v8 3-class VRAM cache (Q8_0 > Q6_K > Q4_K) with layer_weights, multi-hop keep_hottest() augmenting
    // chains across partial lends, and byte-exact data integrity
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
    {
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
            std::printf("expert_tier_v8_3class_test: v8 3-class VRAM cache ok (vram=%llu < 2class=%llu < uniform=%llu)\n",
                        (unsigned long long) actual_3, (unsigned long long) two_class_3, (unsigned long long) uniform_3);
        }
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
            std::printf("expert_tier_v8_3class_test: v8 peer compact ok (compact=%d > spill_uniform=%d homes/layer)\n",
                        compact_h, spill_h);
        }
    }

    // Permanent VRAM homes (partial RAM + 100% VRAM) on a v8 per-expert pack: exact compact VRAM
    // sizing; and for 100% VRAM homes (homes_.ram == 0), zero host RAM and zero fetch scratch.
    {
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
            auto verify_initial_homes = [&]() {
                int n_dev_h = 0;
                std::vector<uint8_t> buf(L_xl.bytes);
                for (int l = 0; l < k3Layers; ++l) {
                    const auto& ly = v3_layers[(size_t) l];
                    for (int e = 0; e < kExperts; ++e) {
                        const core::ExpertTier::Source src = th.locate(l, e);
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        if (e < n_vram) {
                            CHECK(src.dev != nullptr && (!all_vram || src.pinned == nullptr));
                            if (!src.dev) continue;
                            ++n_dev_h;
                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                        } else {
                            CHECK(src.dev == nullptr && src.pinned != nullptr);
                            if (src.pinned) CHECK(std::memcmp(src.pinned, want, sz) == 0);
                        }
                    }
                }
                CHECK(n_dev_h == k3Layers * n_vram);
            };
            auto verify_post_swap_homes = [&]() {
                int n_dev_h = 0;
                std::vector<uint8_t> buf(L_xl.bytes);
                for (int l = 0; l < k3Layers; ++l) {
                    const auto& ly = v3_layers[(size_t) l];
                    int layer_vram = 0;
                    int layer_ram = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        const core::ExpertTier::Source src = th.locate(l, e);
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        if (src.dev != nullptr) {
                            ++layer_vram;
                            ++n_dev_h;
                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                        } else {
                            CHECK(src.pinned != nullptr);
                            if (src.pinned) {
                                ++layer_ram;
                                CHECK(std::memcmp(src.pinned, want, sz) == 0);
                            }
                        }
                    }
                    CHECK(layer_vram == n_vram);
                    CHECK(layer_ram == kExperts - n_vram);
                }
                CHECK(n_dev_h == k3Layers * n_vram);
                CHECK(th.slots() == (int64_t) k3Layers * n_vram);
                CHECK(th.slots_by_card()[0].bytes == exact_b);
            };
            verify_initial_homes();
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
            if (!all_vram) { th.settle(); verify_post_swap_homes(); }
            std::printf("expert_tier_v8_3class_test: %s ok (vram=%llu == exact=%llu < uniform=%llu)\n",
                        cname, (unsigned long long) actual_h, (unsigned long long) exact_b, (unsigned long long) uniform_h);
        };
        run_home_case("test-v8-compact-homes", 24, kExperts - 24,
                      (uint64_t) k3Layers * (6ull * a_xl + 10ull * a_md + 8ull * a_sm), false);
        run_home_case("test-v8-all-vram-homes", kExperts, 0,
                      (uint64_t) k3Layers * (6ull * a_xl + 10ull * a_md + 32ull * a_sm), true);
    }

    cudaFreeHost(h_rows);
    platform::close_fd(v3_fd);
    std::printf("expert_tier_v8_3class_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
