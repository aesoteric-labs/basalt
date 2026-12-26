// src/models/deepseek41/batch_graphs_test.cpp - GPU parity, bounded LRU lifecycle, and launch-latency test for
// DeepSeek-V4.1 per-layer batch CUDA graphs and device-indirect batch attention (kv_window_batch_dev,
// sparse_mqa_batch_dev, CardBatchGraphs). Uses < 100 MiB VRAM so it runs safely beside live workloads.
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/batch_graphs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

uint32_t xorshift(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_f(uint32_t& s, float scale = 0.5f) {
    return ((float) (xorshift(s) & 0xffffu) / 32768.0f - 1.0f) * scale;
}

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

struct MetaTable {
    uint8_t row_seg[kMaxRows];
    uint8_t row_local[kMaxRows];
    int32_t wpos[kMaxRows];
    const int32_t* dpos_base[kMaxRows];
    const void* comp_kv[kMaxRows];
    void* ring[kMaxRows];
};

// 1. Exact bitwise parity of kv_window_batch_dev + sparse_mqa_batch_dev inside ONE captured CUDA graph replayed across
//    multiple completely different segment layouts, ring/comp/dpos pointers, and positions without recapturing.
void test_dev_indirect_parity(int dev, cudaStream_t st) {
    constexpr int kSegs = 4;
    constexpr int kMaxR = 16;
    constexpr int kCompCap = 640;
    constexpr int kPosStride = 4 * kMaxT;
    constexpr int kLayerIdx = 3;
    constexpr int kDposOff = kLayerIdx * kPosStride;

    uint32_t rng = 0x12345678u;
    DevBuf d_kvraw, d_kvn, d_freq, d_q, d_sinks, d_sel, d_out_ref, d_out_dev, d_mws, d_meta;
    DevBuf d_ring_ref[kSegs], d_ring_dev[kSegs], d_comp[kSegs], d_dpos[kSegs];

    const size_t ring_bytes = (size_t) kWindowSlots * win_row_bytes(CacheFormat::Fp16);
    const size_t comp_bytes = (size_t) kCompCap * comp_row_bytes(CacheFormat::Fp16);
    CHECK(d_kvraw.alloc((size_t) kMaxR * kLatent * sizeof(float)));
    CHECK(d_kvn.alloc((size_t) kLatent * sizeof(float)));
    CHECK(d_freq.alloc((size_t) kRopePairs * sizeof(float)));
    CHECK(d_q.alloc((size_t) kMaxR * kAttnHeads * kAttnHeadDim * sizeof(float)));
    CHECK(d_sinks.alloc((size_t) kAttnHeads * sizeof(float)));
    CHECK(d_sel.alloc((size_t) kMaxR * kTopK * sizeof(int32_t)));
    CHECK(d_out_ref.alloc((size_t) kMaxR * kAttnHeads * kAttnHeadDim * sizeof(float)));
    CHECK(d_out_dev.alloc((size_t) kMaxR * kAttnHeads * kAttnHeadDim * sizeof(float)));
    CHECK(d_mws.alloc((sparse_mqa_workspace_floats(kMaxR, kTopK) + 64) * sizeof(float)));
    CHECK(d_meta.alloc(sizeof(MetaTable)));
    for (int s = 0; s < kSegs; ++s) {
        CHECK(d_ring_ref[s].alloc(ring_bytes));
        CHECK(d_ring_dev[s].alloc(ring_bytes));
        CHECK(d_comp[s].alloc(comp_bytes));
        CHECK(d_dpos[s].alloc((size_t) (kLayerIdx + 1) * kPosStride * sizeof(int32_t)));
    }

    std::vector<float> h_kvraw((size_t) kMaxR * kLatent), h_kvn(kLatent), h_q((size_t) kMaxR * kAttnHeads * kAttnHeadDim),
        h_sinks(kAttnHeads);
    for (float& v : h_kvraw) v = rand_f(rng);
    for (float& v : h_kvn) v = 0.8f + rand_f(rng, 0.2f);
    for (float& v : h_q) v = rand_f(rng, 0.25f);
    for (float& v : h_sinks) v = rand_f(rng, 1.0f);
    float h_freq[kRopePairs];
    rope_freq_table(RopeParams{160000.0f, 1.0f / 16.0f, 1.0f, 32.0f, 1.0f, 65536}, h_freq);
    const RopeTable rope = rope_table_compressed();

    std::vector<int32_t> h_sel((size_t) kMaxR * kTopK);
    for (int r = 0; r < kMaxR; ++r)
        for (int j = 0; j < kTopK; ++j) h_sel[(size_t) r * kTopK + j] = (j * 7 + r * 3) % (kCompCap - 8);

    CHECK(cudaMemcpy(d_kvraw.p, h_kvraw.data(), d_kvraw.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_kvn.p, h_kvn.data(), d_kvn.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_freq.p, h_freq, sizeof(h_freq), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_sinks.p, h_sinks.data(), d_sinks.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_sel.p, h_sel.data(), d_sel.bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    // Seed identical random bytes into ring_ref[s], ring_dev[s], and comp[s].
    std::vector<uint8_t> init_ring(ring_bytes), init_comp(comp_bytes);
    for (int s = 0; s < kSegs; ++s) {
        for (uint8_t& b : init_ring) b = (uint8_t) (xorshift(rng) & 0x3fu);
        for (uint8_t& b : init_comp) b = (uint8_t) (xorshift(rng) & 0x3fu);
        CHECK(cudaMemcpy(d_ring_ref[s].p, init_ring.data(), ring_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_ring_dev[s].p, init_ring.data(), ring_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_comp[s].p, init_comp.data(), comp_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    }

    for (CacheFormat fmt : {CacheFormat::Fp8, CacheFormat::Fp16}) {
        for (int n_sel : {0, kTopK}) {
            CardBatchGraphs bg(dev, 0, 1);
            const int R = 10;
            const int key = batch_graph_key(R, false);
            CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);

            // Replay 3 DIFFERENT segment compositions & permutations through the EXACT SAME captured graph!
            struct Case {
                int n_segs;
                int seg_perm[kSegs];
                int nr[kSegs];
                int pos0[kSegs];
            };
            const Case cases[3] = {
                {4, {0, 1, 2, 3}, {3, 2, 4, 1}, {10, 150, 420, 95}},
                {3, {3, 1, 0, 0}, {5, 2, 3, 0}, {210, 50, 600, 0}},
                {1, {2, 0, 0, 0}, {10, 0, 0, 0}, {305, 0, 0, 0}},
            };

            for (int ci = 0; ci < 3; ++ci) {
                const Case& tc = cases[ci];
                // Reset rings identically before each case.
                for (int s = 0; s < kSegs; ++s)
                    CHECK(cudaMemcpy(d_ring_dev[s].p, d_ring_ref[s].p, ring_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess);

                MetaTable hm{};
                KvWindowBatch kwb{};
                MqaBatchArgs ref_a{};
                ref_a.n_rows = R;
                ref_a.n_segs = tc.n_segs;
                ref_a.pos_stride = kMaxT;
                ref_a.win_cap = kWindowSlots;
                ref_a.win_type = fmt == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
                ref_a.comp_type = fmt == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                ref_a.n_sel = n_sel;
                ref_a.q = d_q.as<float>();
                ref_a.sel = n_sel ? d_sel.as<int32_t>() : nullptr;
                ref_a.sinks = d_sinks.as<float>();
                ref_a.qpos = d_meta.as<MetaTable>()->wpos;
                ref_a.rope = rope;
                ref_a.out = d_out_ref.as<float>();

                int r_cur = 0;
                for (int i = 0; i < tc.n_segs; ++i) {
                    const int s = tc.seg_perm[i];
                    std::vector<int32_t> hdp((size_t) (kLayerIdx + 1) * kPosStride, 0);
                    int32_t* lp = hdp.data() + kDposOff;
                    for (int t = 0; t < tc.nr[i]; ++t) {
                        const int32_t p = tc.pos0[i] + t;
                        const int32_t ws = std::max<int32_t>(0, p - (kWindow - 1));
                        const int lt = t < kMaxT ? t : kMaxT - 1;
                        lp[lt] = p;
                        lp[kMaxT + lt] = ws;
                        lp[2 * kMaxT + lt] = p - ws + 1;
                        lp[3 * kMaxT + lt] = n_sel ? std::min(kCompCap, (p + 1) / 2) : 0;
                        hm.row_seg[r_cur + t] = (uint8_t) i;
                        hm.row_local[r_cur + t] = (uint8_t) lt;
                        hm.wpos[r_cur + t] = p;
                        kwb.row_seg[r_cur + t] = (uint8_t) i;
                        ref_a.row_seg[r_cur + t] = (uint8_t) i;
                        ref_a.row_local[r_cur + t] = (uint8_t) lt;
                    }
                    CHECK(cudaMemcpyAsync(d_dpos[s].p, hdp.data(), hdp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st) ==
                          cudaSuccess);
                    hm.dpos_base[i] = d_dpos[s].as<int32_t>();
                    hm.comp_kv[i] = d_comp[s].p;
                    hm.ring[i] = d_ring_dev[s].p;
                    kwb.ring[i] = d_ring_ref[s].as<uint8_t>();
                    ref_a.seg[i].win = d_ring_ref[s].p;
                    ref_a.seg[i].comp = n_sel ? d_comp[s].p : nullptr;
                    ref_a.seg[i].dpos = d_dpos[s].as<int32_t>() + kDposOff;
                    r_cur += tc.nr[i];
                }
                CHECK(cudaMemcpyAsync(d_meta.p, &hm, sizeof(hm), cudaMemcpyHostToDevice, st) == cudaSuccess);

                // Eager reference
                kv_window_batch(d_kvraw.as<float>(), d_kvn.as<float>(), d_meta.as<MetaTable>()->wpos, R, 1e-20f,
                                d_freq.as<float>(), kwb, fmt, st);
                sparse_mqa_batch(ref_a, kMaxR, d_mws.as<float>(), st);

                // Captured graph replay (captured on ci == 0, replayed with new metadata on ci == 1, 2)
                std::string err;
                const auto* dm = d_meta.as<MetaTable>();
                const bool ok =
                    bg.run_slot(bk.layers[0].part[0], bk.layers[0].oom_skip[0], key, st, /*allow_capture=*/true, err, [&]() {
                    kv_window_batch_dev(d_kvraw.as<float>(), d_kvn.as<float>(), dm->wpos, R, 1e-20f, d_freq.as<float>(),
                                        dm->ring, dm->row_seg, fmt, st);
                    MqaBatchDevArgs da{};
                    da.n_rows = R;
                    da.pos_stride = kMaxT;
                    da.dpos_layer_offset = kDposOff;
                    da.win_cap = kWindowSlots;
                    da.win_type = ref_a.win_type;
                    da.comp_type = ref_a.comp_type;
                    da.n_sel = n_sel;
                    da.q = d_q.as<float>();
                    da.sel = n_sel ? d_sel.as<int32_t>() : nullptr;
                    da.sinks = d_sinks.as<float>();
                    da.qpos = dm->wpos;
                    da.rope = rope;
                    da.out = d_out_dev.as<float>();
                    da.seg_win = dm->ring;
                    da.seg_comp = n_sel ? dm->comp_kv : nullptr;
                    da.seg_dpos = dm->dpos_base;
                    da.row_seg = dm->row_seg;
                    da.row_local = dm->row_local;
                    sparse_mqa_batch_dev(da, kMaxR, d_mws.as<float>(), st);
                    return true;
                });
                CHECK(ok);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess);

                std::vector<uint32_t> h_ref((size_t) R * kAttnHeads * kAttnHeadDim),
                    h_got((size_t) R * kAttnHeads * kAttnHeadDim);
                CHECK(cudaMemcpy(h_ref.data(), d_out_ref.p, h_ref.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(h_got.data(), d_out_dev.p, h_got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                const bool exact_out = std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * 4) == 0;
                CHECK(exact_out);

                for (int s = 0; s < kSegs; ++s) {
                    std::vector<uint8_t> rr(ring_bytes), rd(ring_bytes);
                    CHECK(cudaMemcpy(rr.data(), d_ring_ref[s].p, ring_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(cudaMemcpy(rd.data(), d_ring_dev[s].p, ring_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(std::memcmp(rr.data(), rd.data(), ring_bytes) == 0);
                }
            }
            // Only ONE capture happened across all 3 distinct segment layouts!
            CHECK(bg.capture_count == 1);
            CHECK(bg.live_graphs() == 1);
        }
    }
}

// 2. Multi-stream fork/join + LRU eviction + eager fallback + 40-layer launch-latency & VRAM benchmark (< 80 MiB VRAM).
void test_lru_multistream_and_bench(int dev, cudaStream_t st) {
    constexpr int kLayers = 40;
    constexpr int kN = 5120;
    constexpr int kMaxR = 32;

    cudaStream_t mix_st = nullptr, row_st = nullptr;
    cudaEvent_t ev[4] = {};
    CHECK(cudaStreamCreateWithFlags(&mix_st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&row_st, cudaStreamNonBlocking) == cudaSuccess);
    for (cudaEvent_t& e : ev) CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess);

    DevBuf d_x, d_x2, d_cur, d_norm, d_w, d_coef, d_out;
    CHECK(d_x.alloc((size_t) kMaxR * kHcMult * kN * sizeof(float)));
    CHECK(d_x2.alloc((size_t) kMaxR * kHcMult * kN * sizeof(float)));
    CHECK(d_cur.alloc((size_t) kMaxR * kN * sizeof(float)));
    CHECK(d_norm.alloc((size_t) kMaxR * kN * sizeof(float)));
    CHECK(d_w.alloc((size_t) kN * sizeof(float)));
    CHECK(d_coef.alloc((size_t) kMaxR * kHcCoef * sizeof(float)));
    CHECK(d_out.alloc((size_t) kMaxR * kN * sizeof(float)));

    uint32_t rng = 0x9e3779b9u;
    std::vector<float> hx((size_t) kMaxR * kHcMult * kN), hw(kN), hc((size_t) kMaxR * kHcCoef), ho((size_t) kMaxR * kN);
    for (float& v : hx) v = rand_f(rng, 0.25f);
    for (float& v : hw) v = 1.0f + rand_f(rng, 0.1f);
    for (float& v : hc) v = 0.25f;
    for (float& v : ho) v = rand_f(rng, 0.25f);
    CHECK(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_w.p, hw.data(), d_w.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_coef.p, hc.data(), d_coef.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_out.p, ho.data(), d_out.bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    // Multi-stream fork/join body matching a DeepSeek-V4.1 batch layer's stream topology (~17 ops/layer) with
    // disjoint read/write buffers across concurrent branches (mirroring x_ -> cur_/normed_ on st || x_ -> coef_a_ on mix_st).
    const auto layer_body = [&](int R) -> bool {
        if (cudaEventRecord(ev[0], st) != cudaSuccess) return false;
        hc_pre_rms_norm(d_x.as<float>(), d_coef.as<float>(), kHcCoef, d_w.as<float>(), R, kN, 1e-20f,
                        d_cur.as<float>(), d_norm.as<float>(), st);
        if (cudaStreamWaitEvent(mix_st, ev[0], 0) != cudaSuccess) return false;
        basalt::kernels::pdl_state().plain = 1;
        rms_norm_rows(d_x.as<float>(), d_w.as<float>(), R, kN, 1e-20f, d_out.as<float>(), mix_st);
        if (cudaEventRecord(ev[1], mix_st) != cudaSuccess) return false;
        for (int k = 0; k < 6; ++k)
            rms_norm_rows(d_norm.as<float>(), d_w.as<float>(), R, kN, 1e-20f, d_norm.as<float>(), st);
        if (cudaStreamWaitEvent(st, ev[1], 0) != cudaSuccess) return false;
        basalt::kernels::pdl_state().plain = 1;
        hc_post(d_out.as<float>(), d_x.as<float>(), d_coef.as<float>(), kHcCoef, R, kN, d_x2.as<float>(), st);
        if (cudaEventRecord(ev[2], st) != cudaSuccess) return false;
        if (cudaStreamWaitEvent(row_st, ev[2], 0) != cudaSuccess) return false;
        basalt::kernels::pdl_state().plain = 1;
        rms_norm_rows(d_x2.as<float>(), d_w.as<float>(), R, kN, 1e-20f, d_cur.as<float>(), row_st);
        if (cudaEventRecord(ev[3], row_st) != cudaSuccess) return false;
        for (int k = 0; k < 6; ++k)
            rms_norm_rows(d_norm.as<float>(), d_w.as<float>(), R, kN, 1e-20f, d_norm.as<float>(), st);
        if (cudaStreamWaitEvent(st, ev[3], 0) != cudaSuccess) return false;
        basalt::kernels::pdl_state().plain = 1;
        hc_post(d_cur.as<float>(), d_x2.as<float>(), d_coef.as<float>(), kHcCoef, R, kN, d_x.as<float>(), st);
        return true;
    };

    // (a) Parity between eager (allow_capture=false) and graphed (allow_capture=true)
    {
        CardBatchGraphs bg(dev, 0, 1);
        const int R = 16;
        const int key = batch_graph_key(R, false);
        CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
        std::string err;

        CHECK(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(bg.run_slot(bk.layers[0].part[0], bk.layers[0].oom_skip[0], key, st, /*allow_capture=*/false, err,
                          [&]() { return layer_body(R); }));
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(bg.live_graphs() == 0);
        std::vector<uint32_t> eager_x((size_t) R * kHcMult * kN);
        CHECK(cudaMemcpy(eager_x.data(), d_x.p, eager_x.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);

        CHECK(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(bg.run_slot(bk.layers[0].part[0], bk.layers[0].oom_skip[0], key, st, /*allow_capture=*/true, err,
                          [&]() { return layer_body(R); }));
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(bg.live_graphs() == 1);
        std::vector<uint32_t> graph_x((size_t) R * kHcMult * kN);
        CHECK(cudaMemcpy(graph_x.data(), d_x.p, graph_x.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(eager_x.data(), graph_x.data(), eager_x.size() * 4) == 0);

        bg.clear(st);
        CHECK(bg.live_graphs() == 0 && bg.cached_buckets() == 0);

        // (a2) OOM fallback invokes evict_external, marks oom_skip to stop re-capture thrash, and resets on clear()
        {
            CardBatchGraphs bg_oom(dev, 0, 1);
            CardBatchGraphs::Bucket& bk_oom = bg_oom.touch_bucket(key, st);
            int ext_evicts = 0;
            int inst_calls = 0;
            CHECK(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            const bool ok1 = bg_oom.run_slot_impl(
                bk_oom.layers[0].part[0], bk_oom.layers[0].oom_skip[0], key, st, /*allow_capture=*/true, err,
                [&]() { return layer_body(R); },
                [&](cudaGraphExec_t*, cudaGraph_t) {
                    ++inst_calls;
                    return cudaErrorMemoryAllocation;
                },
                [&]() {
                    ++ext_evicts;
                    return ext_evicts == 1;
                });
            CHECK(ok1);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(ext_evicts == 1);
            CHECK(inst_calls == 2);
            CHECK(bk_oom.layers[0].oom_skip[0]);
            CHECK(bg_oom.live_graphs() == 0);
            CHECK(bg_oom.capture_attempts == 1);
            std::vector<uint32_t> oom_x((size_t) R * kHcMult * kN);
            CHECK(cudaMemcpy(oom_x.data(), d_x.p, oom_x.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(eager_x.data(), oom_x.data(), eager_x.size() * 4) == 0);

            // Subsequent steps on the same OOM-skipped slot run eagerly with ZERO additional capture attempts.
            for (int rep = 0; rep < 4; ++rep) {
                CHECK(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
                CHECK(bg_oom.run_slot(bk_oom.layers[0].part[0], bk_oom.layers[0].oom_skip[0], key, st,
                                      /*allow_capture=*/true, err, [&]() { return layer_body(R); }));
                CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            }
            CHECK(bg_oom.capture_attempts == 1);
            CHECK(bg_oom.live_graphs() == 0);
            CHECK(cudaMemcpy(oom_x.data(), d_x.p, oom_x.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(eager_x.data(), oom_x.data(), eager_x.size() * 4) == 0);

            // clear() resets oom_skip so a future capture succeeds cleanly.
            bg_oom.clear(st);
            CardBatchGraphs::Bucket& bk_after = bg_oom.touch_bucket(key, st);
            CHECK(!bk_after.layers[0].oom_skip[0]);
            CHECK(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(bg_oom.run_slot(bk_after.layers[0].part[0], bk_after.layers[0].oom_skip[0], key, st,
                                  /*allow_capture=*/true, err, [&]() { return layer_body(R); }));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(bg_oom.live_graphs() == 1);
            CHECK(bg_oom.capture_count == 1);
            CHECK(bg_oom.capture_attempts == 2);
            bg_oom.clear(st);
        }

        // (a3) !allow_capture (batch_capture_held) miss via find_bucket does NOT evict warm LRU buckets
        {
            CardBatchGraphs bg_held(dev, 0, 1);
            for (int idx = 0; idx < kBatchMaxCachedBuckets; ++idx) {
                const int r_i = 1 + idx;
                const int k_i = batch_graph_key(r_i, false);
                CardBatchGraphs::Bucket& b_i = bg_held.touch_bucket(k_i, st);
                CHECK(bg_held.run_slot(b_i.layers[0].part[0], b_i.layers[0].oom_skip[0], k_i, st, true, err,
                                       [&]() { return layer_body(r_i); }));
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(bg_held.cached_buckets() == kBatchMaxCachedBuckets);
            CHECK(bg_held.live_graphs() == kBatchMaxCachedBuckets);
            CHECK(bg_held.eviction_count == 0);
            const int captures_before = bg_held.capture_attempts;

            // Cold key while capture is held: find_bucket misses without evicting any warm bucket.
            const int cold_key = batch_graph_key(kBatchMaxCachedBuckets + 2, false);
            CHECK(bg_held.find_bucket(cold_key) == nullptr);
            CHECK(bg_held.cached_buckets() == kBatchMaxCachedBuckets);
            CHECK(bg_held.live_graphs() == kBatchMaxCachedBuckets);
            CHECK(bg_held.eviction_count == 0);
            for (int idx = 0; idx < kBatchMaxCachedBuckets; ++idx) {
                CHECK(bg_held.find_bucket(batch_graph_key(1 + idx, false)) != nullptr);
            }

            // Warm key while capture is held: replays existing graph with 0 new captures and 0 evictions.
            const int warm_key = batch_graph_key(2, false);
            CardBatchGraphs::Bucket* warm_bk = bg_held.find_bucket(warm_key);
            CHECK(warm_bk != nullptr);
            CHECK(bg_held.run_slot(warm_bk->layers[0].part[0], warm_bk->layers[0].oom_skip[0], warm_key, st,
                                   /*allow_capture=*/false, err, [&]() { return layer_body(2); }));
            // Uncaptured slot inside warm bucket while capture is held: runs eagerly without capturing.
            CHECK(bg_held.run_slot(warm_bk->layers[0].part[1], warm_bk->layers[0].oom_skip[1], warm_key, st,
                                   /*allow_capture=*/false, err, [&]() { return layer_body(2); }));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(bg_held.capture_attempts == captures_before);
            CHECK(bg_held.live_graphs() == kBatchMaxCachedBuckets);
            CHECK(bg_held.eviction_count == 0);
            bg_held.clear(st);
        }
    }

    // (b) Bounded LRU eviction across distinct R values (> kBatchMaxCachedBuckets) + VRAM measurement
    {
        size_t free_before = 0, total_b = 0;
        CHECK(cudaMemGetInfo(&free_before, &total_b) == cudaSuccess);

        constexpr int kSweep = kBatchMaxCachedBuckets + 4;
        CardBatchGraphs bg(dev, 0, kLayers);
        std::string err;
        for (int idx = 0; idx < kSweep; ++idx) {
            const int R = 1 + idx;   // 1..kSweep (keeps R=16 warm in LRU and stays <= kMaxR)
            const int key = batch_graph_key(R, false);
            CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
            for (int il = 0; il < kLayers; ++il) {
                CHECK(bg.run_slot(bk.layers[(size_t) il].part[0], bk.layers[(size_t) il].oom_skip[0], key, st, true,
                                  err, [&]() { return layer_body(R); }));
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(bg.cached_buckets() <= kBatchMaxCachedBuckets);
            CHECK(bg.live_graphs() <= kBatchMaxCachedBuckets * kLayers);
        }
        CHECK(bg.cached_buckets() == kBatchMaxCachedBuckets);
        CHECK(bg.live_graphs() == kBatchMaxCachedBuckets * kLayers);
        CHECK(bg.eviction_count == kSweep - kBatchMaxCachedBuckets);

        size_t free_peak = 0;
        CHECK(cudaMemGetInfo(&free_peak, &total_b) == cudaSuccess);
        const double vram_peak_mib =
            free_before > free_peak ? (double) (free_before - free_peak) / (1024.0 * 1024.0) : 0.0;

        // (c) Launch-overhead & step-time benchmark at R = 16 (already warm in LRU)
        const int R = 16;
        const int key = batch_graph_key(R, false);
        CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
        constexpr int kWarm = 5, kIters = 30;

        for (int i = 0; i < kWarm; ++i) {
            for (int il = 0; il < kLayers; ++il) CHECK(layer_body(R));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        }
        double eager_host_us = 0.0, eager_wall_us = 0.0;
        for (int i = 0; i < kIters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int il = 0; il < kLayers; ++il) CHECK(layer_body(R));
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            const auto t2 = std::chrono::steady_clock::now();
            eager_host_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            eager_wall_us += std::chrono::duration<double, std::micro>(t2 - t0).count();
        }

        for (int i = 0; i < kWarm; ++i) {
            for (int il = 0; il < kLayers; ++il)
                CHECK(bg.run_slot(bk.layers[(size_t) il].part[0], bk.layers[(size_t) il].oom_skip[0], key, st, true,
                                  err, [&]() { return layer_body(R); }));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        }
        double graph_host_us = 0.0, graph_wall_us = 0.0;
        for (int i = 0; i < kIters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int il = 0; il < kLayers; ++il)
                CHECK(bg.run_slot(bk.layers[(size_t) il].part[0], bk.layers[(size_t) il].oom_skip[0], key, st, true,
                                  err, [&]() { return layer_body(R); }));
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            const auto t2 = std::chrono::steady_clock::now();
            graph_host_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            graph_wall_us += std::chrono::duration<double, std::micro>(t2 - t0).count();
        }

        bg.clear(st);
        CHECK(bg.live_graphs() == 0 && bg.cached_buckets() == 0);

        // (d) Whole-stage 1-graph-per-bucket VRAM & launch comparison vs 40 per-layer graphs across all 16 buckets
        size_t free_stage_before = 0;
        CHECK(cudaMemGetInfo(&free_stage_before, &total_b) == cudaSuccess);
        CardBatchGraphs bg_stage(dev, 0, kLayers);
        for (int idx = 0; idx < kSweep; ++idx) {
            const int r_i = 1 + idx;
            const int k_i = batch_graph_key(r_i, false);
            CardBatchGraphs::Bucket& b_i = bg_stage.touch_bucket(k_i, st);
            CardBatchGraphs::StageSlot* ss = bg_stage.find_or_alloc_stage(b_i, 0, kLayers, false, false, false, st);
            CHECK(ss != nullptr);
            CHECK(bg_stage.capture_and_launch_stage(*ss, k_i, st, true, err, [&]() {
                      for (int il = 0; il < kLayers; ++il)
                          if (!layer_body(r_i)) return false;
                      return true;
                  }) == CardBatchGraphs::StageLaunchStatus::Launched);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(bg_stage.live_graphs() <= kBatchMaxCachedBuckets);
        }
        CHECK(bg_stage.cached_buckets() == kBatchMaxCachedBuckets);
        CHECK(bg_stage.live_graphs() == kBatchMaxCachedBuckets);
        size_t free_stage_peak = 0;
        CHECK(cudaMemGetInfo(&free_stage_peak, &total_b) == cudaSuccess);
        const double vram_stage_mib = free_stage_before > free_stage_peak
                                          ? (double) (free_stage_before - free_stage_peak) / (1024.0 * 1024.0)
                                          : 0.0;
        CardBatchGraphs::Bucket& bk_s = bg_stage.touch_bucket(key, st);
        CardBatchGraphs::StageSlot* ss_bench = bg_stage.find_or_alloc_stage(bk_s, 0, kLayers, false, false, false, st);
        CHECK(ss_bench != nullptr && ss_bench->exec != nullptr);
        for (int i = 0; i < kWarm; ++i) {
            CHECK(bg_stage.capture_and_launch_stage(*ss_bench, key, st, true, err, []() { return false; }) ==
                  CardBatchGraphs::StageLaunchStatus::Launched);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        }
        double stage_host_us = 0.0, stage_wall_us = 0.0;
        for (int i = 0; i < kIters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(bg_stage.capture_and_launch_stage(*ss_bench, key, st, true, err, []() { return false; }) ==
                  CardBatchGraphs::StageLaunchStatus::Launched);
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            const auto t2 = std::chrono::steady_clock::now();
            stage_host_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            stage_wall_us += std::chrono::duration<double, std::micro>(t2 - t0).count();
        }
        bg_stage.clear(st);
        CHECK(bg_stage.live_graphs() == 0 && bg_stage.cached_buckets() == 0);

        std::printf(
            "ds41_batch_graphs_test: 40L x 17-op/L R=%d | host enqueue: eager %.0f us vs per-layer %.0f us vs "
            "whole-stage %.0f us | step wall: eager %.2f ms vs per-layer %.2f ms vs whole-stage %.2f ms | "
            "%d-bucket VRAM: per-layer %.1f MiB vs whole-stage %.1f MiB (saved %.1f MiB)\n",
            R, eager_host_us / kIters, graph_host_us / kIters, stage_host_us / kIters,
            (eager_wall_us / kIters) / 1000.0, (graph_wall_us / kIters) / 1000.0, (stage_wall_us / kIters) / 1000.0,
            kBatchMaxCachedBuckets, vram_peak_mib, vram_stage_mib, vram_peak_mib - vram_stage_mib);
    }

    for (cudaEvent_t e : ev) cudaEventDestroy(e);
    cudaStreamDestroy(row_st);
    cudaStreamDestroy(mix_st);
}

// 2. Exact bitwise parity of compress_batch_dev + indexer_rank_batch_dev (Full, Level1, Level2, and dfly_sel tap)
//    inside ONE captured CUDA graph replayed across different segment compositions (nr == 1 and nr > 1 with
//    compress_window_commit) and positions without recapturing.
void test_compress_and_indexer_dev_parity(int dev, cudaStream_t st) {
    constexpr int kSegs = 4;
    constexpr int kR = 10;
    constexpr int kEmbd = 256;   // smaller multiple of 8 for fast test (< 10 MiB VRAM)
    constexpr int kCompCap = 640;

    uint32_t rng = 0x98765432u;
    auto rand_bf16 = [&]() -> uint16_t {
        const float v = rand_f(rng, 0.25f);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        return static_cast<uint16_t>(u >> 16);
    };

    DevBuf d_x, d_qr, d_wkv, d_wgate, d_normw, d_wik, d_iknorm, d_wq, d_wproj, d_freq;
    DevBuf d_iq, d_iw, d_cws_batch, d_cws_solo, d_iws;
    DevBuf d_cand_ref, d_candn_ref, d_ids_ref, d_idn_ref;
    DevBuf d_cand_dev, d_candn_dev, d_ids_dev, d_idn_dev;
    DevBuf d_ckv_ref[kSegs], d_ckv_dev[kSegs], d_cik_ref[kSegs], d_cik_dev[kSegs];
    DevBuf d_stkv_ref[kSegs], d_stkv_dev[kSegs], d_stsc_ref[kSegs], d_stsc_dev[kSegs];
    DevBuf d_cws_ref[kSegs], d_cws_dev[kSegs], d_dfly_ref[kSegs], d_dfly_dev[kSegs];

    const size_t ckv_bytes = (size_t) kCompCap * comp_row_bytes(CacheFormat::Fp8);
    const size_t cik_bytes = (size_t) kCompCap * idx_row_bytes(CacheFormat::Fp8);
    const size_t iws_bytes = indexer_workspace_bytes(kCompCap);
    CHECK(d_x.alloc((size_t) kR * kEmbd * sizeof(float)));
    CHECK(d_qr.alloc((size_t) kR * kAttnQRank * sizeof(float)));
    CHECK(d_wkv.alloc((size_t) kLatent * kEmbd * sizeof(uint16_t)));
    CHECK(d_wgate.alloc((size_t) kLatent * kEmbd * sizeof(uint16_t)));
    CHECK(d_normw.alloc(kLatent * sizeof(float)));
    CHECK(d_wik.alloc((size_t) kIdxDim * kLatent * sizeof(uint16_t)));
    CHECK(d_iknorm.alloc(kIdxDim * sizeof(float)));
    CHECK(d_wq.alloc((size_t) kIdxHeads * kIdxDim * kAttnQRank * sizeof(uint16_t)));
    CHECK(d_wproj.alloc((size_t) kIdxHeads * kEmbd * sizeof(uint16_t)));
    CHECK(d_freq.alloc(kRopePairs * sizeof(float)));
    CHECK(d_iq.alloc((size_t) kR * kIdxHeads * kIdxDim * sizeof(float)));
    CHECK(d_iw.alloc((size_t) kR * kIdxHeads * sizeof(float)));
    CHECK(d_cws_batch.alloc(compress_batch_dev_workspace_bytes(kR)));
    CHECK(d_cws_solo.alloc(compress_workspace_bytes()));
    CHECK(d_iws.alloc(iws_bytes));
    CHECK(d_cand_ref.alloc((size_t) kR * kMaxCandBlocks * sizeof(int32_t)));
    CHECK(d_candn_ref.alloc((size_t) kR * sizeof(int32_t)));
    CHECK(d_ids_ref.alloc((size_t) kR * kTopK * sizeof(int32_t)));
    CHECK(d_idn_ref.alloc((size_t) kR * sizeof(int32_t)));
    CHECK(d_cand_dev.alloc((size_t) kR * kMaxCandBlocks * sizeof(int32_t)));
    CHECK(d_candn_dev.alloc((size_t) kR * sizeof(int32_t)));
    CHECK(d_ids_dev.alloc((size_t) kR * kTopK * sizeof(int32_t)));
    CHECK(d_idn_dev.alloc((size_t) kR * sizeof(int32_t)));
    for (int s = 0; s < kSegs; ++s) {
        CHECK(d_ckv_ref[s].alloc(ckv_bytes));
        CHECK(d_ckv_dev[s].alloc(ckv_bytes));
        CHECK(d_cik_ref[s].alloc(cik_bytes));
        CHECK(d_cik_dev[s].alloc(cik_bytes));
        CHECK(d_stkv_ref[s].alloc(2 * kLatent * sizeof(float)));
        CHECK(d_stkv_dev[s].alloc(2 * kLatent * sizeof(float)));
        CHECK(d_stsc_ref[s].alloc(2 * kLatent * sizeof(float)));
        CHECK(d_stsc_dev[s].alloc(2 * kLatent * sizeof(float)));
        CHECK(d_cws_ref[s].alloc(compress_workspace_bytes()));
        CHECK(d_cws_dev[s].alloc(compress_workspace_bytes()));
        CHECK(d_dfly_ref[s].alloc((size_t) kMaxT * kTopK * sizeof(int32_t)));
        CHECK(d_dfly_dev[s].alloc((size_t) kMaxT * kTopK * sizeof(int32_t)));
    }

    auto fill_f32 = [&](DevBuf& b, float scale = 0.5f) {
        std::vector<float> h(b.bytes / sizeof(float));
        for (float& v : h) v = rand_f(rng, scale);
        CHECK(cudaMemcpy(b.p, h.data(), b.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    };
    auto fill_bf16 = [&](DevBuf& b) {
        std::vector<uint16_t> h(b.bytes / sizeof(uint16_t));
        for (uint16_t& v : h) v = rand_bf16();
        CHECK(cudaMemcpy(b.p, h.data(), b.bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    };
    fill_f32(d_x);
    fill_f32(d_qr);
    fill_bf16(d_wkv);
    fill_bf16(d_wgate);
    fill_f32(d_normw, 1.0f);
    fill_bf16(d_wik);
    fill_f32(d_iknorm, 1.0f);
    fill_bf16(d_wq);
    fill_bf16(d_wproj);
    float h_freq[kRopePairs];
    rope_freq_table(RopeParams{160000.0f, 1.0f / 16.0f, 1.0f, 32.0f, 1.0f, 65536}, h_freq);
    CHECK(cudaMemcpy(d_freq.p, h_freq, sizeof(h_freq), cudaMemcpyHostToDevice) == cudaSuccess);

    struct DevIdxMeta {
        uint8_t row_seg[kMaxRows];
        uint8_t row_local[kMaxRows];
        uint8_t seg_nr[kMaxRows];
        uint8_t pad[kMaxRows];
        int32_t wpos[kMaxRows];
        float* st_kv[kMaxRows];
        float* st_sc[kMaxRows];
        void* comp_kv[kMaxRows];
        void* comp_ik[kMaxRows];
        void* cws_l[kMaxRows];
        int32_t* dfly_sel[kMaxRows];
    };
    DevBuf d_meta;
    CHECK(d_meta.alloc(sizeof(DevIdxMeta)));

    // Seed identical prior compressed cache & carried compressor state across ref and dev.
    std::vector<uint8_t> init_ckv(ckv_bytes), init_cik(cik_bytes);
    std::vector<float> init_st(2 * kLatent);
    for (int s = 0; s < kSegs; ++s) {
        for (uint8_t& b : init_ckv) b = (uint8_t) (xorshift(rng) & 0x3fu);
        for (uint8_t& b : init_cik) b = (uint8_t) (xorshift(rng) & 0x3fu);
        for (float& v : init_st) v = rand_f(rng, 0.5f);
        CHECK(cudaMemcpy(d_ckv_ref[s].p, init_ckv.data(), ckv_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_cik_ref[s].p, init_cik.data(), cik_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_stkv_ref[s].p, init_st.data(), 2 * kLatent * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_stsc_ref[s].p, init_st.data(), 2 * kLatent * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    }

    struct Case {
        int n_segs;
        int perm[kSegs];
        int nr[kSegs];
        int pos0[kSegs];
    };
    // Exercises nr == 1 (immediate state update), nr > 1 (deferred commit), odd/even start positions, and permutations.
    const Case cases[3] = {
        {4, {0, 1, 2, 3}, {1, 3, 5, 1}, {10, 41, 219, 15}},
        {3, {3, 1, 0, 0}, {4, 1, 5, 0}, {80, 121, 300, 0}},
        {2, {2, 0, 0, 0}, {2, 8, 0, 0}, {55, 199, 0, 0}},
    };

    const struct ModeCfg {
        int ratio;
        IndexMode mode;
    } cfgs[3] = {{2, IndexMode::Full}, {1, IndexMode::Level1}, {1, IndexMode::Level2}};

    for (const ModeCfg& cfg : cfgs) {
        CardBatchGraphs bg(dev, 0, 1);
        const int key = batch_graph_key(kR, false);
        CardBatchGraphs::Bucket& bk = bg.touch_bucket(key, st);
        const auto* dm = d_meta.as<DevIdxMeta>();

        for (int ci = 0; ci < 3; ++ci) {
            const Case& tc = cases[ci];
            for (int s = 0; s < kSegs; ++s) {
                CHECK(cudaMemcpy(d_ckv_dev[s].p, d_ckv_ref[s].p, ckv_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess);
                CHECK(cudaMemcpy(d_cik_dev[s].p, d_cik_ref[s].p, cik_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess);
                CHECK(cudaMemcpy(d_stkv_dev[s].p, d_stkv_ref[s].p, 2 * kLatent * 4, cudaMemcpyDeviceToDevice) == cudaSuccess);
                CHECK(cudaMemcpy(d_stsc_dev[s].p, d_stsc_ref[s].p, 2 * kLatent * 4, cudaMemcpyDeviceToDevice) == cudaSuccess);
                CHECK(cudaMemset(d_dfly_ref[s].p, 0xff, (size_t) kMaxT * kTopK * 4) == cudaSuccess);
                CHECK(cudaMemset(d_dfly_dev[s].p, 0xff, (size_t) kMaxT * kTopK * 4) == cudaSuccess);
            }
            DevIdxMeta hm{};
            IndexerBatchArgs iba{};
            iba.mode = cfg.mode;
            iba.ratio = cfg.ratio;
            iba.n_embd = kEmbd;
            iba.format = CacheFormat::Fp8;
            iba.w_q = d_wq.as<uint16_t>();
            iba.w_proj = d_wproj.as<uint16_t>();
            iba.rope_freq = d_freq.as<float>();
            iba.n_segs = tc.n_segs;
            iba.n_rows = kR;
            iba.cand_ids = d_cand_ref.as<int32_t>();
            iba.cand_n = d_candn_ref.as<int32_t>();
            iba.out_ids = d_ids_ref.as<int32_t>();
            iba.out_n = d_idn_ref.as<int32_t>();

            int r_cur = 0;
            for (int i = 0; i < tc.n_segs; ++i) {
                const int s = tc.perm[i];
                hm.seg_nr[i] = (uint8_t) tc.nr[i];
                hm.st_kv[i] = d_stkv_dev[s].as<float>();
                hm.st_sc[i] = d_stsc_dev[s].as<float>();
                hm.comp_kv[i] = d_ckv_dev[s].p;
                hm.comp_ik[i] = d_cik_dev[s].p;
                hm.cws_l[i] = d_cws_dev[s].p;
                hm.dfly_sel[i] = (i & 1) ? d_dfly_dev[s].as<int32_t>() : nullptr;
                iba.comp_ik[i] = d_cik_ref[s].as<uint8_t>();
                iba.seg_row0[i] = r_cur;
                iba.seg_nr[i] = tc.nr[i];
                iba.seg_n_comp[i] = std::min(kCompCap, (tc.pos0[i] + tc.nr[i] - 1) / cfg.ratio + 1);
                for (int t = 0; t < tc.nr[i]; ++t) {
                    hm.row_seg[r_cur + t] = (uint8_t) i;
                    hm.row_local[r_cur + t] = (uint8_t) t;
                    hm.wpos[r_cur + t] = tc.pos0[i] + t;
                }
                r_cur += tc.nr[i];
            }
            CHECK(cudaMemcpyAsync(d_meta.p, &hm, sizeof(hm), cudaMemcpyHostToDevice, st) == cudaSuccess);

            if (cfg.mode == IndexMode::Level2) {
                // Seed identical Level-1 candidate blocks into cand_ref and cand_dev.
                std::vector<int32_t> hc((size_t) kR * kMaxCandBlocks, -1), hcn(kR, 0);
                for (int r = 0; r < kR; ++r) {
                    const int n_blk = std::max(1, ((hm.wpos[r] + 1) / cfg.ratio + 7) / 8);
                    const int take = std::min(n_blk, 12);
                    hcn[r] = take;
                    for (int b = 0; b < take; ++b) hc[(size_t) r * kMaxCandBlocks + b] = b;
                }
                CHECK(cudaMemcpyAsync(d_cand_ref.p, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess);
                CHECK(cudaMemcpyAsync(d_candn_ref.p, hcn.data(), hcn.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess);
                CHECK(cudaMemcpyAsync(d_cand_dev.p, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess);
                CHECK(cudaMemcpyAsync(d_candn_dev.p, hcn.data(), hcn.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess);
            }

            // Eager reference
            if (cfg.mode != IndexMode::Level2) {
                for (int i = 0; i < tc.n_segs; ++i) {
                    const int s = tc.perm[i];
                    CompressArgs ca{};
                    ca.ratio = cfg.ratio;
                    ca.rms_eps = 1e-20f;
                    ca.n_embd = kEmbd;
                    ca.w_kv = d_wkv.as<uint16_t>();
                    ca.w_gate = cfg.ratio == 2 ? d_wgate.as<uint16_t>() : nullptr;
                    ca.norm_w = d_normw.as<float>();
                    ca.w_idx_k = d_wik.as<uint16_t>();
                    ca.idx_k_norm_w = d_iknorm.as<float>();
                    ca.rope_freq = d_freq.as<float>();
                    ca.state_kv = d_stkv_ref[s].as<float>();
                    ca.state_score = d_stsc_ref[s].as<float>();
                    ca.format = CacheFormat::Fp8;
                    ca.comp_kv = d_ckv_ref[s].as<uint8_t>();
                    ca.comp_ik = d_cik_ref[s].as<uint8_t>();
                    const float* xs = d_x.as<float>() + (size_t) iba.seg_row0[i] * kEmbd;
                    const int32_t* ps = dm->wpos + iba.seg_row0[i];
                    if (tc.nr[i] > 1) compress_window(ca, xs, ps, tc.nr[i], d_cws_ref[s].p, st);
                    else compress(ca, xs, ps, 1, d_cws_solo.p, st);
                }
            }
            indexer_weights_batch(iba, d_x.as<float>(), d_iw.as<float>(), st);
            indexer_rank_batch(iba, d_qr.as<float>(), dm->wpos, d_iq.as<float>(), d_iw.as<float>(), d_iws.p, iws_bytes, st);
            for (int i = 0; i < tc.n_segs; ++i) {
                if (i & 1) {
                    const int s = tc.perm[i];
                    CHECK(cudaMemcpyAsync(d_dfly_ref[s].p, d_ids_ref.as<int32_t>() + (size_t) iba.seg_row0[i] * kTopK,
                                          (size_t) tc.nr[i] * kTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, st) ==
                          cudaSuccess);
                }
            }

            // Captured graph replay (captured on ci == 0, replayed on ci == 1, 2)
            std::string err;
            const bool ok = bg.run_slot(bk.layers[0].part[0], bk.layers[0].oom_skip[0], key, st, true, err, [&]() {
                if (cfg.mode != IndexMode::Level2) {
                    CompressBatchDevArgs ca{};
                    ca.ratio = cfg.ratio;
                    ca.rms_eps = 1e-20f;
                    ca.n_embd = kEmbd;
                    ca.w_kv = d_wkv.as<uint16_t>();
                    ca.w_gate = cfg.ratio == 2 ? d_wgate.as<uint16_t>() : nullptr;
                    ca.norm_w = d_normw.as<float>();
                    ca.w_idx_k = d_wik.as<uint16_t>();
                    ca.idx_k_norm_w = d_iknorm.as<float>();
                    ca.rope_freq = d_freq.as<float>();
                    ca.format = CacheFormat::Fp8;
                    ca.row_seg = dm->row_seg;
                    ca.row_local = dm->row_local;
                    ca.seg_nr = dm->seg_nr;
                    ca.seg_state_kv = dm->st_kv;
                    ca.seg_state_score = dm->st_sc;
                    ca.seg_comp_kv = dm->comp_kv;
                    ca.seg_comp_ik = dm->comp_ik;
                    ca.seg_cws = dm->cws_l;
                    compress_batch_dev(ca, d_x.as<float>(), dm->wpos, kR, d_cws_batch.p, st);
                }
                gemv_bf16(d_wproj.as<uint16_t>(), d_x.as<float>(), kR, kEmbd, kIdxHeads, d_iw.as<float>(), st);
                IndexerBatchDevArgs ida{};
                ida.mode = cfg.mode;
                ida.ratio = cfg.ratio;
                ida.n_embd = kEmbd;
                ida.max_n_comp = kCompCap;
                ida.format = CacheFormat::Fp8;
                ida.w_q = d_wq.as<uint16_t>();
                ida.rope_freq = d_freq.as<float>();
                ida.n_rows = kR;
                ida.seg_comp_ik = reinterpret_cast<const void* const*>(dm->comp_ik);
                ida.row_seg = dm->row_seg;
                ida.row_local = dm->row_local;
                ida.seg_dfly_sel = dm->dfly_sel;
                ida.cand_ids = d_cand_dev.as<int32_t>();
                ida.cand_n = d_candn_dev.as<int32_t>();
                ida.out_ids = d_ids_dev.as<int32_t>();
                ida.out_n = d_idn_dev.as<int32_t>();
                indexer_rank_batch_dev(ida, d_qr.as<float>(), dm->wpos, d_iq.as<float>(), d_iw.as<float>(), d_iws.p,
                                       iws_bytes, st);
                return true;
            });
            CHECK(ok);
            // Verify compress_window_commit works identically on deferred segments (nr > 1).
            if (cfg.mode != IndexMode::Level2) {
                for (int i = 0; i < tc.n_segs; ++i) {
                    if (tc.nr[i] <= 1) continue;
                    const int s = tc.perm[i];
                    const int q = std::max(1, tc.nr[i] - 1);
                    CompressArgs ca{};
                    ca.ratio = cfg.ratio;
                    ca.state_kv = d_stkv_ref[s].as<float>();
                    ca.state_score = d_stsc_ref[s].as<float>();
                    compress_window_commit(ca, dm->wpos + iba.seg_row0[i], q, d_cws_ref[s].p, st);
                    ca.state_kv = d_stkv_dev[s].as<float>();
                    ca.state_score = d_stsc_dev[s].as<float>();
                    compress_window_commit(ca, dm->wpos + iba.seg_row0[i], q, d_cws_dev[s].p, st);
                }
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);

            auto eq_buf = [&](const DevBuf& a, const DevBuf& b) {
                std::vector<uint8_t> ha(a.bytes), hb(b.bytes);
                CHECK(cudaMemcpy(ha.data(), a.p, a.bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(hb.data(), b.p, b.bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                return ha == hb;
            };
            CHECK(eq_buf(d_ids_ref, d_ids_dev));
            CHECK(eq_buf(d_idn_ref, d_idn_dev));
            if (cfg.mode == IndexMode::Level1) {
                CHECK(eq_buf(d_cand_ref, d_cand_dev));
                CHECK(eq_buf(d_candn_ref, d_candn_dev));
            }
            for (int s = 0; s < kSegs; ++s) {
                CHECK(eq_buf(d_ckv_ref[s], d_ckv_dev[s]));
                CHECK(eq_buf(d_cik_ref[s], d_cik_dev[s]));
                CHECK(eq_buf(d_stkv_ref[s], d_stkv_dev[s]));
                CHECK(eq_buf(d_stsc_ref[s], d_stsc_dev[s]));
                CHECK(eq_buf(d_dfly_ref[s], d_dfly_dev[s]));
            }
        }
        CHECK(bg.capture_count == 1);
        bg.clear(st);
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("ds41_batch_graphs_test: no CUDA device, skipping\n");
        return 77;
    }
    const int dev = 0;
    CHECK(cudaSetDevice(dev) == cudaSuccess);
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess);

    test_dev_indirect_parity(dev, st);
    test_compress_and_indexer_dev_parity(dev, st);
    test_lru_multistream_and_bench(dev, st);

    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    if (g_fail) return 1;
    std::printf("ds41_batch_graphs_test: ok\n");
    return 0;
}
