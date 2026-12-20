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

        std::printf(
            "ds41_batch_graphs_test: 40L x 17-op/L R=%d | host enqueue: eager %.0f us vs graph %.0f us (%.2fx) | "
            "step wall: eager %.2f ms vs graph %.2f ms (%.2fx) | %d-bucket VRAM delta: %.1f MiB\n",
            R, eager_host_us / kIters, graph_host_us / kIters,
            (eager_host_us / kIters) / std::max(1.0, graph_host_us / kIters), (eager_wall_us / kIters) / 1000.0,
            (graph_wall_us / kIters) / 1000.0, (eager_wall_us / kIters) / std::max(1.0, graph_wall_us / kIters),
            kBatchMaxCachedBuckets, vram_peak_mib);
    }

    for (cudaEvent_t e : ev) cudaEventDestroy(e);
    cudaStreamDestroy(row_st);
    cudaStreamDestroy(mix_st);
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
    test_lru_multistream_and_bench(dev, st);

    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    if (g_fail) return 1;
    std::printf("ds41_batch_graphs_test: ok\n");
    return 0;
}
