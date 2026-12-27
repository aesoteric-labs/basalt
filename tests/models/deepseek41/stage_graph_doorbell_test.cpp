// tests/models/deepseek41/stage_graph_doorbell_test.cpp - GPU parity and deadlock/abort safety test for DeepSeek-V4.1
// whole-stage CUDA graphs: multi-layer GPU doorbell (all-hit bypass + miss handoff on side stream + host abort +
// watchdog wait_abort bound), CardBatchGraphs StageSlot OOM/held-capture lifecycle, and device-indirect dspark_hc_mean_dev.
#include "basalt/core/dma_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "models/deepseek41/batch_graphs.hpp"
#include "models/deepseek41/dev_moe.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace ds = basalt::models::deepseek41;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    bool alloc(size_t b) {
        free();
        bytes = b;
        if (cudaMalloc(&p, b) != cudaSuccess) { p = nullptr; return false; }
        return cudaMemset(p, 0, b) == cudaSuccess;
    }
    void free() {
        if (p) { cudaFree(p); p = nullptr; }
        bytes = 0;
    }
    ~DevBuf() { free(); }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

struct MappedBuf {
    void *h = nullptr, *d = nullptr;
    size_t bytes = 0;
    bool alloc(size_t b) {
        free();
        bytes = b;
        if (cudaHostAlloc(&h, b, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) { h = nullptr; return false; }
        std::memset(h, 0, b);
        if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) { free(); return false; }
        return true;
    }
    void free() {
        if (h) { cudaFreeHost(h); h = nullptr; d = nullptr; }
        bytes = 0;
    }
    ~MappedBuf() { free(); }
    template <class T> T* host() const { return static_cast<T*>(h); }
    template <class T> T* dev() const { return static_cast<T*>(d); }
};

// 1. Device-indirect dspark_hc_mean_dev bitwise parity vs dspark_hc_mean across multi-segment layouts inside one graph.
void test_dspark_hc_mean_dev_parity(int dev, cudaStream_t st) {
    constexpr int kR = 12;
    constexpr int kN = 5120;
    constexpr int kSlots = 3;
    constexpr int kStride = kSlots * kN;
    DevBuf d_x, d_tap_ptrs, d_ref0, d_ref1, d_got0, d_got1;
    CHECK(d_x.alloc((size_t) kR * 4 * kN * sizeof(float)));
    CHECK(d_tap_ptrs.alloc((size_t) kR * sizeof(float*)));
    CHECK(d_ref0.alloc((size_t) 5 * kStride * sizeof(float)));
    CHECK(d_ref1.alloc((size_t) 7 * kStride * sizeof(float)));
    CHECK(d_got0.alloc((size_t) 5 * kStride * sizeof(float)));
    CHECK(d_got1.alloc((size_t) 7 * kStride * sizeof(float)));

    std::vector<float> hx((size_t) kR * 4 * kN);
    uint32_t s = 0x51a7u;
    for (float& v : hx) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        v = ((float) (s & 0xffffu) / 32768.0f - 1.0f) * 0.5f;
    }
    CHECK(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    ds::CardBatchGraphs bg(dev, 0, 1);
    const int key = ds::batch_graph_key(kR, false);
    ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
    ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, 1, false, false, true, st);
    CHECK(ss != nullptr);

    for (int slot = 0; slot < kSlots; ++slot) {
        ds::dspark_hc_mean(d_x.as<float>(), 5, kN, d_ref0.as<float>() + (size_t) slot * kN, kStride, st);
        ds::dspark_hc_mean(d_x.as<float>() + (size_t) 5 * 4 * kN, 7, kN, d_ref1.as<float>() + (size_t) slot * kN,
                           kStride, st);
    }
    float* ptrs[kR] = {};
    for (int t = 0; t < 5; ++t) ptrs[t] = d_got0.as<float>() + (size_t) t * kStride;
    for (int t = 0; t < 7; ++t) ptrs[5 + t] = d_got1.as<float>() + (size_t) t * kStride;
    ds::put_words(ptrs, d_tap_ptrs.p, (int) ((size_t) kR * sizeof(float*) / 4), st);

    std::string err;
    CHECK(bg.capture_and_launch_stage(*ss, key, st, true, err, [&]() {
              for (int slot = 0; slot < kSlots; ++slot)
                  ds::dspark_hc_mean_dev(d_x.as<float>(), d_tap_ptrs.as<float*>(), slot * kN, kR, kN, st);
              return true;
          }) == ds::CardBatchGraphs::StageLaunchStatus::Launched);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);

    auto eq = [&](const DevBuf& a, const DevBuf& b) {
        std::vector<uint8_t> ha(a.bytes), hb(b.bytes);
        CHECK(cudaMemcpy(ha.data(), a.p, a.bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(hb.data(), b.p, b.bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        return ha == hb;
    };
    CHECK(eq(d_ref0, d_got0));
    CHECK(eq(d_ref1, d_got1));
    bg.clear(st);
}

// 2. Multi-layer whole-stage CUDA graph with mixed all-hit and miss layers + side-stream doorbell + abort + watchdog.
void test_whole_stage_doorbell_and_abort(int dev, cudaStream_t st) {
    CHECK(basalt::kernels::wait_abort_try_init());
    basalt::kernels::wait_abort_clear();
    ds::preload_ds41_dev_moe_kernels();
    ds::preload_ds41_ops_miss_kernels();

    int least = 0, greatest = 0;
    CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess);
    cudaStream_t miss_st = nullptr;
    CHECK(cudaStreamCreateWithPriority(&miss_st, cudaStreamNonBlocking, greatest) == cudaSuccess);

    constexpr int kLayers = 6;
    constexpr int kR = 4;
    constexpr int kK = 6;
    constexpr int kEntries = kR * kK;
    constexpr int kN = 256;
    constexpr int kExperts = 32;

    DevBuf d_ids[kLayers], d_ptab[kLayers], d_w, d_ex_rows, d_sh, d_out[kLayers], d_plan, d_gen, d_miss_done;
    MappedBuf m_ids, m_status, m_ready, m_abort, m_miss_row;
    for (int l = 0; l < kLayers; ++l) {
        CHECK(d_ids[l].alloc(kEntries * sizeof(int32_t)));
        CHECK(d_ptab[l].alloc(kExperts * sizeof(uint64_t)));
        CHECK(d_out[l].alloc((size_t) kR * kN * sizeof(float)));
    }
    CHECK(d_w.alloc(kEntries * sizeof(float)));
    CHECK(d_ex_rows.alloc((size_t) kEntries * kN * sizeof(float)));
    CHECK(d_sh.alloc((size_t) kR * kN * sizeof(float)));
    CHECK(d_plan.alloc(sizeof(ds::Ds41DevMoePlan)));
    CHECK(d_gen.alloc(sizeof(uint32_t)));
    CHECK(d_miss_done.alloc((size_t) kLayers * ds::kDevDoorbellStride * sizeof(uint32_t)));

    CHECK(m_ids.alloc((size_t) kLayers * kEntries * sizeof(int32_t)));
    CHECK(m_status.alloc((size_t) kLayers * ds::kDevStatusStride * sizeof(uint64_t)));
    CHECK(m_ready.alloc((size_t) kLayers * ds::kDevDoorbellStride * sizeof(uint32_t)));
    CHECK(m_abort.alloc(64));
    CHECK(m_miss_row.alloc((size_t) kR * kN * sizeof(float)));

    std::vector<float> hw(kEntries, 0.25f), hex((size_t) kEntries * kN, 1.0f), hsh((size_t) kR * kN, 0.5f);
    CHECK(cudaMemcpy(d_w.p, hw.data(), d_w.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ex_rows.p, hex.data(), d_ex_rows.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_sh.p, hsh.data(), d_sh.bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    // Layers 0, 1, 3, 5 = all hits (GPU flies through with zero host round-trip);
    // Layers 2, 4 = miss layers (GPU pauses at miss_wait, host runs miss_st + signal_done).
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int32_t> lids(kEntries);
        for (int i = 0; i < kEntries; ++i) lids[(size_t) i] = i % kExperts;
        std::vector<uint64_t> ptab(kExperts, 0x10000ull);
        if (l == 2 || l == 4) ptab[0] = 0ull;   // force miss on expert 0
        CHECK(cudaMemcpy(d_ids[l].p, lids.data(), d_ids[l].bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_ptab[l].p, ptab.data(), d_ptab[l].bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    }

    // Capture ONE whole-stage graph covering all 6 layers.
    ds::CardBatchGraphs bg(dev, 0, kLayers);
    const int key = ds::batch_graph_key(kR, false);
    ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
    ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, kLayers, false, false, false, st);
    CHECK(ss != nullptr);

    auto stage_body = [&]() -> bool {
        for (int l = 0; l < kLayers; ++l) {
            ds::launch_ds41_dev_moe_plan(d_ids[l].as<int32_t>(), kEntries, kK, d_ptab[l].as<uint64_t>(), kExperts,
                                         d_plan.as<ds::Ds41DevMoePlan>(), m_ids.dev<int32_t>() + (size_t) l * kEntries,
                                         d_gen.as<uint32_t>(), m_status.dev<uint64_t>() + (size_t) l * ds::kDevStatusStride,
                                         st);
            ds::launch_ds41_wsum_dev_all_hits(d_ex_rows.as<float>(), d_w.as<float>(), d_ids[l].as<int32_t>(),
                                              d_plan.as<ds::Ds41DevMoePlan>(), d_sh.as<float>(), kR, kK, kN,
                                              d_out[l].as<float>(), st);
            const size_t doff = (size_t) l * ds::kDevDoorbellStride;
            ds::launch_ds41_dev_moe_miss_wait(d_plan.as<ds::Ds41DevMoePlan>(), d_gen.as<uint32_t>(), (uint32_t) l,
                                              m_ready.dev<uint32_t>() + doff, d_miss_done.as<uint32_t>() + doff,
                                              m_abort.dev<uint32_t>(), basalt::kernels::wait_abort_device_word(), st);
        }
        return true;
    };

    // Replay 3 consecutive generations through the SAME captured graph (no resets needed!).
    uint32_t gen = 0;
    for (int rep = 0; rep < 3; ++rep) {
        gen = ds::dev_moe_next_gen(gen);
        ds::put_words(&gen, d_gen.p, 1, st);
        std::string err;
        CHECK(bg.capture_and_launch_stage(*ss, key, st, true, err, stage_body) ==
              ds::CardBatchGraphs::StageLaunchStatus::Launched);
        (void) cudaStreamQuery(st);

        int miss_layers_served = 0;
        for (int l = 0; l < kLayers; ++l) {
            const volatile uint64_t* slot = m_status.host<uint64_t>() + (size_t) l * ds::kDevStatusStride;
            uint64_t word = 0;
            const auto t0 = std::chrono::steady_clock::now();
            bool status_ok = false;
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                word = *slot;
                if (ds::dev_moe_status_gen(word) == gen) {
                    status_ok = true;
                    break;
                }
            }
            if (!status_ok) {
                std::fprintf(stderr,
                             "DIAG timeout waiting m_status: rep=%d l=%d want_gen=%u got_word=0x%016llx "
                             "st_query=%d miss_query=%d abort=%u wait_abort=0x%016llx\n",
                             rep, l, gen, (unsigned long long) word, (int) cudaStreamQuery(st),
                             (int) cudaStreamQuery(miss_st),
                             (unsigned) *(const volatile uint32_t*) m_abort.host<uint32_t>(),
                             basalt::kernels::wait_abort_code());
                // Unblock GPU immediately via abort word so the test doesn't wait 25s for watchdog.
                *(volatile uint32_t*) m_abort.host<uint32_t>() = gen;
                CHECK(status_ok);
                break;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t misses = ds::dev_moe_status_misses(word);
            if (l == 2 || l == 4) {
                CHECK(misses > 0u);
                const size_t doff = (size_t) l * ds::kDevDoorbellStride;
                const volatile uint32_t* rdy = m_ready.host<uint32_t>() + doff;
                bool rdy_ok = false;
                while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                    if (*rdy == gen) {
                        rdy_ok = true;
                        break;
                    }
                }
                if (!rdy_ok) {
                    std::fprintf(stderr, "DIAG timeout waiting m_ready: rep=%d l=%d want_gen=%u got_rdy=%u\n", rep, l,
                                 gen, (unsigned) *rdy);
                    *(volatile uint32_t*) m_abort.host<uint32_t>() = gen;
                    CHECK(rdy_ok);
                    break;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                // Side-stream writes distinct sentinel output for miss layers and signals GPU-to-GPU done!
                std::vector<float> mval((size_t) kR * kN, (float) (100 + l * 10 + rep));
                std::memcpy(m_miss_row.host<float>(), mval.data(), mval.size() * sizeof(float));
                CHECK(cudaMemcpyAsync(d_out[l].p, m_miss_row.host<float>(), d_out[l].bytes, cudaMemcpyHostToDevice,
                                      miss_st) == cudaSuccess);
                ds::launch_ds41_dev_moe_signal_done(d_miss_done.as<uint32_t>() + doff, gen, miss_st);
                (void) cudaStreamQuery(miss_st);
                ++miss_layers_served;
            } else {
                CHECK(misses == 0u);
            }
        }
        CHECK(miss_layers_served == 2);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(miss_st) == cudaSuccess);
        CHECK(basalt::kernels::wait_abort_code() == 0);

        for (int l = 0; l < kLayers; ++l) {
            std::vector<float> got((size_t) kR * kN);
            CHECK(cudaMemcpy(got.data(), d_out[l].p, d_out[l].bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            const float expect = (l == 2 || l == 4) ? (float) (100 + l * 10 + rep) : (6.0f * 0.25f + 0.5f);
            CHECK(std::fabs(got[0] - expect) < 1e-5f);
            CHECK(std::fabs(got.back() - expect) < 1e-5f);
        }
    }
    CHECK(bg.capture_count == 1);
    CHECK(bg.live_graphs() == 1);

    // 3. Per-card abort test: pause at layer 2 miss_wait, raise h_miss_abort = gen -> exits cleanly with wait_abort_code() == 0!
    {
        gen = ds::dev_moe_next_gen(gen);
        ds::put_words(&gen, d_gen.p, 1, st);
        std::string err;
        CHECK(bg.capture_and_launch_stage(*ss, key, st, true, err, stage_body) ==
              ds::CardBatchGraphs::StageLaunchStatus::Launched);
        (void) cudaStreamQuery(st);
        const volatile uint32_t* rdy2 = m_ready.host<uint32_t>() + (size_t) 2 * ds::kDevDoorbellStride;
        const auto t0 = std::chrono::steady_clock::now();
        bool rdy2_ok = false;
        while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
            if (*rdy2 == gen) {
                rdy2_ok = true;
                break;
            }
        }
        CHECK(rdy2_ok);
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t*) m_abort.host<uint32_t>() = gen;
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(basalt::kernels::wait_abort_code() == 0);
    }

    // 4. Watchdog timeout test: short 10 ms bound triggers wait_abort_code() (kWaitHostRelease) without wedging GPU!
    {
        gen = ds::dev_moe_next_gen(gen);
        ds::put_words(&gen, d_gen.p, 1, st);
        ds::launch_ds41_dev_moe_plan(d_ids[2].as<int32_t>(), kEntries, kK, d_ptab[2].as<uint64_t>(), kExperts,
                                     d_plan.as<ds::Ds41DevMoePlan>(), m_ids.dev<int32_t>(), d_gen.as<uint32_t>(),
                                     m_status.dev<uint64_t>(), st);
        const size_t doff = (size_t) 2 * ds::kDevDoorbellStride;
        ds::launch_ds41_dev_moe_miss_wait(d_plan.as<ds::Ds41DevMoePlan>(), d_gen.as<uint32_t>(), 2u,
                                          m_ready.dev<uint32_t>() + doff, d_miss_done.as<uint32_t>() + doff,
                                          m_abort.dev<uint32_t>(), basalt::kernels::wait_abort_device_word(), st,
                                          /*bound_ns=*/10000000ull);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        const unsigned long long code = basalt::kernels::wait_abort_code();
        CHECK(code != 0);
        CHECK(((code >> 56) & 0x7fu) == basalt::kernels::kWaitHostRelease);
        basalt::kernels::wait_abort_clear();
    }

    // 5. StageSlot OOM fallback returns FallbackPerLayer WITHOUT executing body eagerly (zero pushbuffer deadlock risk).
    {
        ds::CardBatchGraphs bg_oom(dev, 0, kLayers);
        ds::CardBatchGraphs::Bucket& bk_oom = bg_oom.touch_bucket(key, st);
        ds::CardBatchGraphs::StageSlot* ss_oom = bg_oom.find_or_alloc_stage(bk_oom, 0, kLayers, false, false, false, st);
        CHECK(ss_oom != nullptr);
        int body_calls = 0;
        std::string err;
        const auto res = bg_oom.capture_and_launch_stage_impl(
            *ss_oom, key, st, /*allow_capture=*/true, err,
            [&]() {
                ++body_calls;
                return true;
            },
            [](cudaGraphExec_t*, cudaGraph_t) { return cudaErrorMemoryAllocation; }, []() { return false; });
        CHECK(res == ds::CardBatchGraphs::StageLaunchStatus::FallbackPerLayer);
        CHECK(ss_oom->oom_skip);
        CHECK(body_calls == 1);   // called once for capture only, NEVER re-run eagerly!
        CHECK(bg_oom.live_graphs() == 0);

        // Next call skips capture immediately without invoking body at all.
        const auto res2 = bg_oom.capture_and_launch_stage(*ss_oom, key, st, true, err, [&]() {
            ++body_calls;
            return true;
        });
        CHECK(res2 == ds::CardBatchGraphs::StageLaunchStatus::FallbackPerLayer);
        CHECK(body_calls == 1);
        bg_oom.clear(st);
    }

    bg.clear(st);
    CHECK(cudaStreamDestroy(miss_st) == cudaSuccess);
}

// 6. Concurrent graph capture/upload/destroy + fetch_stream_ batched DMA (copy_blobs_h2d) while miss_wait spins:
// verifies the SplitPipe hot path (zero cudaHostAlloc/cudaMalloc on worker threads) completes with zero stall.
void test_doorbell_concurrent_graph_and_batch_dma(int dev, cudaStream_t st) {
    int least = 0, greatest = 0;
    CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess);
    cudaStream_t miss_st = nullptr, fetch_st = nullptr, other_st = nullptr;
    CHECK(cudaStreamCreateWithPriority(&miss_st, cudaStreamNonBlocking, greatest) == cudaSuccess);
    CHECK(cudaStreamCreateWithPriority(&fetch_st, cudaStreamNonBlocking, greatest) == cudaSuccess);
    CHECK(cudaStreamCreateWithPriority(&other_st, cudaStreamNonBlocking, least) == cudaSuccess);
    cudaEvent_t fetch_ev = nullptr;
    CHECK(cudaEventCreateWithFlags(&fetch_ev, cudaEventDisableTiming) == cudaSuccess);

    constexpr int kR = 6;
    constexpr int kK = 8;
    constexpr int kEntries = kR * kK;
    constexpr int kN = 256;
    constexpr int kExperts = 32;
    DevBuf d_ids, d_ptab, d_w, d_ex_rows, d_sh, d_out, d_plan, d_gen, d_miss_done, d_other;
    MappedBuf m_ids, m_status, m_ready, m_abort, m_dma_src;
    DevBuf d_dma_dst[4];
    CHECK(d_ids.alloc(kEntries * sizeof(int32_t)));
    CHECK(d_ptab.alloc(kExperts * sizeof(uint64_t)));
    CHECK(d_w.alloc(kEntries * sizeof(float)));
    CHECK(d_ex_rows.alloc((size_t) kEntries * kN * sizeof(float)));
    CHECK(d_sh.alloc((size_t) kR * kN * sizeof(float)));
    CHECK(d_out.alloc((size_t) kR * kN * sizeof(float)));
    CHECK(d_plan.alloc(sizeof(ds::Ds41DevMoePlan)));
    CHECK(d_gen.alloc(sizeof(uint32_t)));
    CHECK(d_miss_done.alloc(ds::kDevDoorbellStride * sizeof(uint32_t)));
    CHECK(d_other.alloc(64));
    CHECK(m_ids.alloc(kEntries * sizeof(int32_t)));
    CHECK(m_status.alloc(ds::kDevStatusStride * sizeof(uint64_t)));
    CHECK(m_ready.alloc(ds::kDevDoorbellStride * sizeof(uint32_t)));
    CHECK(m_abort.alloc(64));
    CHECK(m_dma_src.alloc(4 * (size_t) (256 * 1024)));
    for (int i = 0; i < 4; ++i) CHECK(d_dma_dst[i].alloc(256 * 1024));

    std::vector<int32_t> hids(kEntries, 1);
    hids[0] = 31;   // force 1 miss
    std::vector<uint64_t> hptab(kExperts, 0x1000ull);
    hptab[31] = 0ull;
    CHECK(cudaMemcpy(d_ids.p, hids.data(), d_ids.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ptab.p, hptab.data(), d_ptab.bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    ds::CardBatchGraphs bg(dev, 0, 1);
    const int key = ds::batch_graph_key(kR, false);
    ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
    ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, 1, false, false, false, st);
    CHECK(ss != nullptr);

    auto body = [&]() {
        ds::launch_ds41_dev_moe_plan(d_ids.as<int32_t>(), kEntries, kK, d_ptab.as<uint64_t>(), kExperts,
                                     d_plan.as<ds::Ds41DevMoePlan>(), m_ids.dev<int32_t>(), d_gen.as<uint32_t>(),
                                     m_status.dev<uint64_t>(), st);
        ds::launch_ds41_wsum_dev_all_hits(d_ex_rows.as<float>(), d_w.as<float>(), d_ids.as<int32_t>(),
                                          d_plan.as<ds::Ds41DevMoePlan>(), d_sh.as<float>(), kR, kK, kN,
                                          d_out.as<float>(), st);
        ds::launch_ds41_dev_moe_miss_wait(d_plan.as<ds::Ds41DevMoePlan>(), d_gen.as<uint32_t>(), 0u,
                                          m_ready.dev<uint32_t>(), d_miss_done.as<uint32_t>(), m_abort.dev<uint32_t>(),
                                          basalt::kernels::wait_abort_device_word(), st, /*bound_ns=*/5000000000ull);
        return true;
    };

    const uint32_t gen = 1u;
    ds::put_words(&gen, d_gen.p, 1, st);
    std::string err;
    CHECK(bg.capture_and_launch_stage(*ss, key, st, true, err, body) ==
          ds::CardBatchGraphs::StageLaunchStatus::Launched);
    (void) cudaStreamQuery(st);

    const auto t0 = std::chrono::steady_clock::now();
    bool rdy_ok = false;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(4)) {
        if (*(const volatile uint32_t*) m_ready.host<uint32_t>() == gen) {
            rdy_ok = true;
            break;
        }
    }
    CHECK(rdy_ok);

    // Concurrently capture + instantiate + upload + destroy another graph while miss_wait is spinning.
    std::atomic<bool> th_started{false};
    std::atomic<bool> th_ok{true};
    std::thread bg_th([&]() {
        if (cudaSetDevice(dev) != cudaSuccess) {
            th_ok.store(false);
            th_started.store(true);
            return;
        }
        th_started.store(true);
        const uint32_t v = 7u;
        if (cudaStreamBeginCapture(other_st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            th_ok.store(false);
            return;
        }
        ds::put_words(&v, d_other.p, 1, other_st);
        cudaGraph_t g2 = nullptr;
        cudaGraphExec_t e2 = nullptr;
        if (cudaStreamEndCapture(other_st, &g2) != cudaSuccess ||
            cudaGraphInstantiateWithFlags(&e2, g2, 0) != cudaSuccess ||
            cudaGraphUpload(e2, other_st) != cudaSuccess) {
            th_ok.store(false);
        }
        if (e2) (void) cudaGraphExecDestroy(e2);
        if (g2) (void) cudaGraphDestroy(g2);
    });
    while (!th_started.load()) {}

    void* dsts[4] = {d_dma_dst[0].p, d_dma_dst[1].p, d_dma_dst[2].p, d_dma_dst[3].p};
    const void* srcs[4] = {
        static_cast<const uint8_t*>(m_dma_src.h) + 0 * (256 * 1024),
        static_cast<const uint8_t*>(m_dma_src.h) + 1 * (256 * 1024),
        static_cast<const uint8_t*>(m_dma_src.h) + 2 * (256 * 1024),
        static_cast<const uint8_t*>(m_dma_src.h) + 3 * (256 * 1024),
    };
    const size_t sizes[4] = {256 * 1024, 256 * 1024, 256 * 1024, 256 * 1024};
    CHECK(basalt::core::copy_blobs_h2d(dsts, srcs, sizes, 4, fetch_st, /*background=*/false) == cudaSuccess);
    CHECK(cudaEventRecord(fetch_ev, fetch_st) == cudaSuccess);
    (void) cudaStreamQuery(fetch_st);
    CHECK(cudaStreamWaitEvent(miss_st, fetch_ev, 0) == cudaSuccess);
    ds::launch_ds41_dev_moe_signal_done(d_miss_done.as<uint32_t>(), gen, miss_st);
    (void) cudaStreamQuery(miss_st);

    CHECK(cudaStreamSynchronize(miss_st) == cudaSuccess);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    bg_th.join();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(th_ok.load());
    CHECK(basalt::kernels::wait_abort_code() == 0);
    CHECK(ms < 1000.0);

    bg.clear(st);
    CHECK(cudaEventDestroy(fetch_ev) == cudaSuccess);
    CHECK(cudaStreamDestroy(other_st) == cudaSuccess);
    CHECK(cudaStreamDestroy(fetch_st) == cudaSuccess);
    CHECK(cudaStreamDestroy(miss_st) == cudaSuccess);
}

// 7. Multi-stream fork/join (mix_st + row_st copy_rows to mapped host) + 13-layer whole-stage doorbell + side-stream
//    wait_word/signal_done across 5 consecutive generations: reproduces the production Session::enqueue_batch_layer_full
//    topology (which deadlocked when row_st used cudaMemcpyAsync D2H instead of kernel copy_rows) and verifies exact
//    host visibility of h_x written on row_st behind row_ev before ds41_dev_moe_plan publishes m_status.
void test_doorbell_multistream_mapped_stage_rows(int dev, cudaStream_t st) {
    CHECK(basalt::kernels::wait_abort_try_init());
    basalt::kernels::wait_abort_clear();
    ds::preload_ds41_dev_moe_kernels();
    ds::preload_ds41_ops_miss_kernels();
    basalt::kernels::wait_word_preload();

    int least = 0, greatest = 0;
    CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess);
    cudaStream_t miss_st = nullptr, mix_st = nullptr, row_st = nullptr, br0 = nullptr, br1 = nullptr;
    CHECK(cudaStreamCreateWithPriority(&miss_st, cudaStreamNonBlocking, greatest) == cudaSuccess);
    CHECK(cudaStreamCreateWithPriority(&mix_st, cudaStreamNonBlocking, least) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&row_st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithPriority(&br0, cudaStreamNonBlocking, greatest) == cudaSuccess);
    CHECK(cudaStreamCreateWithPriority(&br1, cudaStreamNonBlocking, greatest) == cudaSuccess);
    cudaEvent_t ev[8] = {};
    for (cudaEvent_t& e : ev) CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess);

    constexpr int kLayers = 13;
    constexpr int kR = 6;
    constexpr int kK = 6;
    constexpr int kEntries = kR * kK;
    constexpr int kN = 5120;
    constexpr int kExperts = 32;

    DevBuf d_ids, d_ptab, d_plan, d_gen, d_miss_done, d_x[kLayers], d_mix_dst;
    MappedBuf m_ids, m_status, m_ready, m_abort, m_join, m_x;
    CHECK(d_ids.alloc(kEntries * sizeof(int32_t)));
    CHECK(d_ptab.alloc(kExperts * sizeof(uint64_t)));
    CHECK(d_plan.alloc(sizeof(ds::Ds41DevMoePlan)));
    CHECK(d_gen.alloc(sizeof(uint32_t)));
    CHECK(d_miss_done.alloc((size_t) kLayers * ds::kDevDoorbellStride * sizeof(uint32_t)));
    CHECK(d_mix_dst.alloc((size_t) kR * kN * sizeof(float)));
    for (int l = 0; l < kLayers; ++l) {
        CHECK(d_x[l].alloc((size_t) kR * kN * sizeof(float)));
        std::vector<float> hx((size_t) kR * kN, (float) (l + 1) * 0.25f);
        CHECK(cudaMemcpy(d_x[l].p, hx.data(), d_x[l].bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    }
    CHECK(m_ids.alloc((size_t) kLayers * kEntries * sizeof(int32_t)));
    CHECK(m_status.alloc((size_t) kLayers * ds::kDevStatusStride * sizeof(uint64_t)));
    CHECK(m_ready.alloc((size_t) kLayers * ds::kDevDoorbellStride * sizeof(uint32_t)));
    CHECK(m_abort.alloc(64));
    CHECK(m_join.alloc(64));
    CHECK(m_x.alloc((size_t) kR * kN * sizeof(float)));

    std::vector<int32_t> hids(kEntries, 1);
    hids[0] = 31;   // force 1 miss on every layer so all 13 layers exercise miss_wait + miss_st
    std::vector<uint64_t> hptab(kExperts, 0x1000ull);
    hptab[31] = 0ull;
    CHECK(cudaMemcpy(d_ids.p, hids.data(), d_ids.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ptab.p, hptab.data(), d_ptab.bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    ds::CardBatchGraphs bg(dev, 0, kLayers);
    const int key = ds::batch_graph_key(kR, false);
    ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
    ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, kLayers, false, false, false, st);
    CHECK(ss != nullptr);

    auto body = [&]() {
        for (int l = 0; l < kLayers; ++l) {
            // Attention branch forks (br0/br1 at greatest priority) matching KernelOps::attention_rows_full_graph.
            CHECK(cudaEventRecord(ev[4], st) == cudaSuccess);
            CHECK(cudaStreamWaitEvent(br0, ev[4], 0) == cudaSuccess);
            basalt::kernels::pdl_state().plain = 1;
            ds::copy_rows(d_x[l].as<float>(), d_mix_dst.as<float>(), kR * kN, br0);
            CHECK(cudaEventRecord(ev[5], st) == cudaSuccess);
            CHECK(cudaStreamWaitEvent(br1, ev[5], 0) == cudaSuccess);
            basalt::kernels::pdl_state().plain = 1;
            ds::copy_rows(d_x[l].as<float>(), d_mix_dst.as<float>(), kR * kN, br1);
            CHECK(cudaEventRecord(ev[6], br0) == cudaSuccess);
            CHECK(cudaEventRecord(ev[7], br1) == cudaSuccess);
            CHECK(cudaStreamWaitEvent(st, ev[6], 0) == cudaSuccess);
            CHECK(cudaStreamWaitEvent(st, ev[7], 0) == cudaSuccess);

            CHECK(cudaEventRecord(ev[0], st) == cudaSuccess);
            CHECK(cudaStreamWaitEvent(mix_st, ev[0], 0) == cudaSuccess);
            basalt::kernels::pdl_state().plain = 1;
            ds::copy_rows(d_x[l].as<float>(), d_mix_dst.as<float>(), kR * kN, mix_st);
            CHECK(cudaEventRecord(ev[1], mix_st) == cudaSuccess);

            CHECK(cudaEventRecord(ev[2], st) == cudaSuccess);
            CHECK(cudaStreamWaitEvent(row_st, ev[2], 0) == cudaSuccess);
            basalt::kernels::pdl_state().plain = 1;
            ds::copy_rows(d_x[l].as<float>(), m_x.dev<float>(), kR * kN, row_st);
            CHECK(cudaEventRecord(ev[3], row_st) == cudaSuccess);

            CHECK(cudaStreamWaitEvent(st, ev[3], 0) == cudaSuccess);
            basalt::kernels::pdl_state().plain = 1;
            ds::launch_ds41_dev_moe_plan(d_ids.as<int32_t>(), kEntries, kK, d_ptab.as<uint64_t>(), kExperts,
                                         d_plan.as<ds::Ds41DevMoePlan>(), m_ids.dev<int32_t>() + (size_t) l * kEntries,
                                         d_gen.as<uint32_t>(),
                                         m_status.dev<uint64_t>() + (size_t) l * ds::kDevStatusStride, st);
            CHECK(cudaStreamWaitEvent(st, ev[1], 0) == cudaSuccess);
            const size_t doff = (size_t) l * ds::kDevDoorbellStride;
            ds::launch_ds41_dev_moe_miss_wait(d_plan.as<ds::Ds41DevMoePlan>(), d_gen.as<uint32_t>(), (uint32_t) l,
                                              m_ready.dev<uint32_t>() + doff, d_miss_done.as<uint32_t>() + doff,
                                              m_abort.dev<uint32_t>(), basalt::kernels::wait_abort_device_word(), st,
                                              /*bound_ns=*/3000000000ull);
        }
        return true;
    };

    uint32_t gen = 0;
    uint32_t jseq = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 5; ++rep) {
        gen = ds::dev_moe_next_gen(gen);
        ds::put_words(&gen, d_gen.p, 1, st);
        std::string err;
        CHECK(bg.capture_and_launch_stage(*ss, key, st, true, err, body) ==
              ds::CardBatchGraphs::StageLaunchStatus::Launched);
        (void) cudaStreamQuery(st);

        for (int l = 0; l < kLayers; ++l) {
            const volatile uint64_t* slot = m_status.host<uint64_t>() + (size_t) l * ds::kDevStatusStride;
            const auto tl0 = std::chrono::steady_clock::now();
            bool status_ok = false;
            while (std::chrono::steady_clock::now() - tl0 < std::chrono::seconds(2)) {
                if (ds::dev_moe_status_gen(*slot) == gen) {
                    status_ok = true;
                    break;
                }
            }
            if (!status_ok) {
                *(volatile uint32_t*) m_abort.host<uint32_t>() = gen;
                CHECK(status_ok);
                break;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            // Verify host immediately sees mapped rows copied by copy_rows on row_st for this layer.
            const float expect = (float) (l + 1) * 0.25f;
            const float* hx = m_x.host<float>();
            CHECK(hx[0] == expect && hx[(size_t) kR * kN - 1] == expect);

            const size_t doff = (size_t) l * ds::kDevDoorbellStride;
            const volatile uint32_t* rdy = m_ready.host<uint32_t>() + doff;
            bool rdy_ok = false;
            while (std::chrono::steady_clock::now() - tl0 < std::chrono::seconds(2)) {
                if (*rdy == gen) {
                    rdy_ok = true;
                    break;
                }
            }
            if (!rdy_ok) {
                *(volatile uint32_t*) m_abort.host<uint32_t>() = gen;
                CHECK(rdy_ok);
                break;
            }
            ++jseq;
            basalt::kernels::wait_word(m_join.dev<uint32_t>(), jseq, miss_st);
            ds::launch_ds41_dev_moe_signal_done(d_miss_done.as<uint32_t>() + doff, gen, miss_st);
            (void) cudaStreamQuery(miss_st);
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile uint32_t*) m_join.host<uint32_t>() = jseq;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        CHECK(cudaStreamSynchronize(miss_st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(basalt::kernels::wait_abort_code() == 0);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(bg.capture_count == 1);
    CHECK(ms < 1000.0);

    bg.clear(st);
    for (cudaEvent_t e : ev) CHECK(cudaEventDestroy(e) == cudaSuccess);
    CHECK(cudaStreamDestroy(br1) == cudaSuccess);
    CHECK(cudaStreamDestroy(br0) == cudaSuccess);
    CHECK(cudaStreamDestroy(row_st) == cudaSuccess);
    CHECK(cudaStreamDestroy(mix_st) == cudaSuccess);
    CHECK(cudaStreamDestroy(miss_st) == cudaSuccess);
}

// 8. Stage graph capture structurally rejects forbidden CE D2H memcpy, memset, and conditional nodes.
void test_stage_graph_rejects_forbidden_nodes(int dev, cudaStream_t st) {
    DevBuf d_a, d_b;
    MappedBuf m_h;
    CHECK(d_a.alloc(4096));
    CHECK(d_b.alloc(4096));
    CHECK(m_h.alloc(4096));

    ds::CardBatchGraphs bg(dev, 0, 2);
    const int k1 = ds::batch_graph_key(2, false);
    const int k2 = ds::batch_graph_key(4, false);
    const int k3 = ds::batch_graph_key(6, false);
    const int k4 = ds::batch_graph_key(8, false);

    // D2H memcpy must be rejected cleanly with FallbackPerLayer.
    {
        ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(k1, st);
        ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, 1, false, false, false, st);
        CHECK(ss != nullptr);
        std::string err;
        const auto res = bg.capture_and_launch_stage(*ss, k1, st, true, err, [&]() {
            return cudaMemcpyAsync(m_h.h, d_a.p, 4096, cudaMemcpyDeviceToHost, st) == cudaSuccess;
        });
        CHECK(res == ds::CardBatchGraphs::StageLaunchStatus::FallbackPerLayer);
        CHECK(ss->oom_skip);
        CHECK(ss->exec == nullptr);
    }
    // Memset must be rejected cleanly with FallbackPerLayer.
    {
        ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(k2, st);
        ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, 1, false, false, false, st);
        CHECK(ss != nullptr);
        std::string err;
        const auto res = bg.capture_and_launch_stage(*ss, k2, st, true, err, [&]() {
            return cudaMemsetAsync(d_a.p, 0, 256, st) == cudaSuccess;
        });
        CHECK(res == ds::CardBatchGraphs::StageLaunchStatus::FallbackPerLayer);
        CHECK(ss->oom_skip);
        CHECK(ss->exec == nullptr);
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    // Conditional node must be rejected cleanly with FallbackPerLayer.
    {
        ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(k4, st);
        ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, 1, false, false, false, st);
        CHECK(ss != nullptr);
        std::string err;
        const auto res = bg.capture_and_launch_stage(*ss, k4, st, true, err, [&]() {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            cudaGraph_t cg = nullptr;
            const cudaGraphNode_t* deps = nullptr;
            size_t ndeps = 0;
#if CUDART_VERSION >= 13000
            if (cudaStreamGetCaptureInfo(st, &cs, nullptr, &cg, &deps, nullptr, &ndeps) != cudaSuccess) return false;
#else
            if (cudaStreamGetCaptureInfo_v3(st, &cs, nullptr, &cg, &deps, nullptr, &ndeps) != cudaSuccess) return false;
#endif
            cudaGraphConditionalHandle ch = 0;
            if (cudaGraphConditionalHandleCreate(&ch, cg, 0u, cudaGraphCondAssignDefault) != cudaSuccess) return false;
            cudaGraphNodeParams np{};
            np.type = cudaGraphNodeTypeConditional;
            np.conditional.handle = ch;
            np.conditional.type = cudaGraphCondTypeIf;
            np.conditional.size = 1;
            cudaGraphNode_t cnode = nullptr;
#if CUDART_VERSION >= 13000
            if (cudaGraphAddNode(&cnode, cg, deps, nullptr, ndeps, &np) != cudaSuccess) return false;
            return cudaStreamUpdateCaptureDependencies(st, &cnode, nullptr, 1, cudaStreamSetCaptureDependencies) ==
                   cudaSuccess;
#else
            if (cudaGraphAddNode_v2(&cnode, cg, deps, nullptr, ndeps, &np) != cudaSuccess) return false;
            return cudaStreamUpdateCaptureDependencies_v2(st, &cnode, nullptr, 1, cudaStreamSetCaptureDependencies) ==
                   cudaSuccess;
#endif
        });
        CHECK(res == ds::CardBatchGraphs::StageLaunchStatus::FallbackPerLayer);
        CHECK(ss->oom_skip);
        CHECK(ss->exec == nullptr);
    }
#endif
    // Pure kernel + D2D memcpy is accepted and launches cleanly.
    {
        ds::CardBatchGraphs::Bucket& bk = bg.touch_bucket(k3, st);
        ds::CardBatchGraphs::StageSlot* ss = bg.find_or_alloc_stage(bk, 0, 1, false, false, false, st);
        CHECK(ss != nullptr);
        std::string err;
        const auto res = bg.capture_and_launch_stage(*ss, k3, st, true, err, [&]() {
            ds::copy_rows(d_a.as<float>(), m_h.dev<float>(), 1024, st);
            return cudaMemcpyAsync(d_b.p, d_a.p, 4096, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
        });
        CHECK(res == ds::CardBatchGraphs::StageLaunchStatus::Launched);
        CHECK(ss->exec != nullptr);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    }
    bg.clear(st);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("ds41_stage_graph_doorbell_test: no CUDA device, skipping\n");
        return 77;
    }
    const int dev = 0;
    CHECK(cudaSetDevice(dev) == cudaSuccess);
    int least = 0, greatest = 0;
    CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess);
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, greatest < least ? greatest + 1 : greatest) ==
          cudaSuccess);

    test_dspark_hc_mean_dev_parity(dev, st);
    test_whole_stage_doorbell_and_abort(dev, st);
    test_doorbell_concurrent_graph_and_batch_dma(dev, st);
    test_doorbell_multistream_mapped_stage_rows(dev, st);
    test_stage_graph_rejects_forbidden_nodes(dev, st);

    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    if (g_fail != 0) {
        std::fprintf(stderr, "ds41_stage_graph_doorbell_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_stage_graph_doorbell_test: ok\n");
    return 0;
}
