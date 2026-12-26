// src/models/deepseek41/dfly.cpp - DeepSeek-V4.1 DFly2 speculative drafter runtime.
#include "models/deepseek41/dfly.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80p_vhead.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/dense_dispatch.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "models/deepseek41/dfly_kernels.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kQ8_0 = 8;
constexpr int kN = 5120;
constexpr int kFF = 2304;
constexpr int kUsed = 3;
constexpr int kCtxKeys = kTopK + kWindow;               // 640
constexpr int kFullKeys = kCtxKeys + kDflyBlock;        // 646
static_assert(kDflyDrafts <= kDsparkBlock);

struct LayerWeights {
    void *wq_a = nullptr, *wq_b = nullptr, *wkv = nullptr, *wo_a = nullptr, *wo_b = nullptr;
    void *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr;
    void *gate_exps = nullptr, *up_exps = nullptr, *down_exps = nullptr;
    float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *kv_norm = nullptr, *sinks = nullptr;
    void *hc_attn_fn = nullptr, *hc_ffn_fn = nullptr;
    float *hc_attn_scale = nullptr, *hc_attn_base = nullptr;
    float *hc_ffn_scale = nullptr, *hc_ffn_base = nullptr;
    float *router = nullptr, *router_bias = nullptr;
};

struct CorrectionWeights {
    float *hidden_norm = nullptr, *embed_norm = nullptr;
    void *gate_proj = nullptr, *up_proj = nullptr, *down_proj = nullptr;
    void *q_in = nullptr, *kv_in = nullptr, *wq_b = nullptr, *wo_a = nullptr, *wo_b = nullptr, *block_gate = nullptr;
    float *q_norm = nullptr, *kv_norm = nullptr, *attn_sink = nullptr;
    float *block_gate_bias = nullptr, *block_rel_bias = nullptr, *block_sink = nullptr;
};

struct ExpertJob {
    int layer = 0;
    int expert = 0;
    int role = 0;   // 0=w1(gate), 1=w3(up), 2=w2(down)
    int rows = 0;
    int cols = 0;
    DflyTensorLoc code_loc;
    DflyTensorLoc scale_loc;
    uint8_t* dst_dev = nullptr;
};

bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n) {
    if (platform::fseek64(f, (int64_t) off, SEEK_SET) != 0) return false;
    return std::fread(dst, 1, n, f) == n;
}

}  // namespace

struct DflyDrafter::Impl {
    const DsModel& main;
    DflyConfig cfg;
    int device = 0;
    uint64_t bytes_taken = 0;

    cudaStream_t st = nullptr, br_st = nullptr;
    cudaEvent_t ev_br[2] = {};
    std::vector<void*> allocs;

    // Weights
    std::vector<LayerWeights> layers;
    CorrectionWeights hc;
    void* eh_proj = nullptr;
    float *enorm = nullptr, *hnorm = nullptr, *fuse_gate = nullptr, *final_norm = nullptr;
    void* head_ptr = nullptr;
    int head_type = 0;

    // RoPE tables (compressed YaRN)
    RopeTable rope_comp;
    float* freq_comp = nullptr;
    float* mask_emb_dev = nullptr;

    // Scratch buffers
    float *anchor_emb = nullptr, *prev_emb = nullptr, *cat = nullptr, *fused = nullptr, *slot0 = nullptr;
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_o = nullptr, *ffn_sum = nullptr,
          *sh_out = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr, *rlogits = nullptr,
          *rw = nullptr, *kvraw = nullptr, *qr = nullptr, *qr2 = nullptr, *q = nullptr, *attn = nullptr,
          *attn_ctx = nullptr, *oa = nullptr, *mqa_ws = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr,
          *moe_d = nullptr, *hcout = nullptr, *z = nullptr;
    float *ctx_kv = nullptr, *corr_ctx_kv = nullptr, *block_kv_corr = nullptr;
    uint8_t *ctx_valid = nullptr, *corr_ctx_valid = nullptr;
    float *hc_g = nullptr, *hc_u = nullptr, *hc_h = nullptr, *hc_mlp_delta = nullptr, *hc_attn_delta = nullptr,
          *hc_gate_val = nullptr, *corrected = nullptr, *logits = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *sh_q1 = nullptr, *sh_q2 = nullptr, *moe_hq = nullptr,
         *top1_ws = nullptr, *sample_ws = nullptr;
    int32_t *ids = nullptr, *dpos = nullptr, *d_pick = nullptr, *d_q_ids = nullptr;
    float *d_conf = nullptr, *d_q_p = nullptr;
    DsparkDrawMeta* d_draw_meta = nullptr;

    // Pinned host staging
    float* h_emb = nullptr;
    int32_t* h_pick = nullptr;
    float* h_conf = nullptr;
    DsparkDrawMeta* h_draw_meta = nullptr;
    int32_t* h_q_ids = nullptr;
    float* h_q_p = nullptr;

    // Live block state between draft_begin and draft_end
    bool pending = false;
    bool block_drawn = false;
    int n_out = 0;
    int32_t block_anchor = -1;
    int64_t block_pos = -1;

    explicit Impl(const DsModel& m) : main(m) {}

    ~Impl() {
        core::OnDevice on(device);
        if (br_st) cudaStreamSynchronize(br_st);
        if (st) cudaStreamSynchronize(st);
        for (void* p : allocs) cudaFree(p);
        if (h_emb) cudaFreeHost(h_emb);
        if (h_pick) cudaFreeHost(h_pick);
        if (h_conf) cudaFreeHost(h_conf);
        if (h_draw_meta) cudaFreeHost(h_draw_meta);
        if (h_q_ids) cudaFreeHost(h_q_ids);
        if (h_q_p) cudaFreeHost(h_q_p);
        for (cudaEvent_t e : ev_br)
            if (e) cudaEventDestroy(e);
        if (br_st) cudaStreamDestroy(br_st);
        if (st) cudaStreamDestroy(st);
    }

    bool alloc(void** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(bytes, 16)) != cudaSuccess) return false;
        cudaMemset(v, 0, std::max<size_t>(bytes, 16));
        allocs.push_back(v);
        *p = v;
        return true;
    }

    template <class T>
    bool buf(T*& p, size_t count) {
        return alloc((void**) &p, count * sizeof(T));
    }

    static void after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
        cudaEventRecord(ev, from);
        cudaStreamWaitEvent(to, ev, 0);
    }

    bool init_and_plan(const std::string& dir, std::weak_ptr<Impl> self_weak, std::string& err) {
        size_t free0 = 0, free1 = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free0, &total_b);

        DflyCheckpoint ck;
        if (!parse_dfly_checkpoint(dir, ck, err)) return false;
        if (!dfly_validate_with_geometry(ck.cfg, main.geo(), err)) return false;
        const int head_card = main.head_card();
        for (int l = 0; l < ck.cfg.n_layers; ++l) {
            const int kv_l = ck.cfg.target_kv_layers[(size_t) l];
            const int idx_l = ck.cfg.target_index_layers[(size_t) l];
            if (main.card_of(kv_l) != head_card || main.card_of(idx_l) != head_card) {
                err = "dfly: target KV/index layers (" + std::to_string(kv_l) + "/" + std::to_string(idx_l) +
                      ") must reside on the head card (adjust --gpu-share or disable --dfly-model)";
                return false;
            }
        }
        cfg = ck.cfg;

        core::LoadPlan* reads = main.planning();
        if (!reads) {
            err = "dfly: drafter loads only while the model starts";
            return false;
        }
        std::vector<int> file_ids(ck.shards.size(), -1);
        for (size_t i = 0; i < ck.shards.size(); ++i) file_ids[i] = reads->file(ck.shards[i]);

        auto queue_q8 = [&](const std::string& name, void*& dst) -> bool {
            const DflyTensorLoc& loc = ck.tensors.at(name);
            const uint64_t out_bytes = core::conv_out_bytes(core::Conv::Bf16ToQ8_0, loc.bytes);
            if (!alloc(&dst, out_bytes)) {
                err = "dfly: out of device memory for " + name;
                return false;
            }
            core::LoadItem it;
            it.file = file_ids[(size_t) loc.shard];
            it.off = loc.offset;
            it.bytes = loc.bytes;
            it.dev = dst;
            it.device = device;
            it.conv = core::Conv::Bf16ToQ8_0;
            reads->add(it);
            return true;
        };
        std::vector<std::pair<void*, int64_t>> hc8_repack;
        auto queue_hc8 = [&](const std::string& name, void*& dst) -> bool {
            const DflyTensorLoc& loc = ck.tensors.at(name);
            const core::Conv conv = loc.dtype == "BF16" ? core::Conv::Bf16ToQ8_0 : core::Conv::F32ToQ8_0;
            const uint64_t out_bytes = core::conv_out_bytes(conv, loc.bytes);
            if (!alloc(&dst, out_bytes)) {
                err = "dfly: out of device memory for " + name;
                return false;
            }
            core::LoadItem it;
            it.file = file_ids[(size_t) loc.shard];
            it.off = loc.offset;
            it.bytes = loc.bytes;
            it.dev = dst;
            it.device = device;
            it.conv = conv;
            reads->add(it);
            hc8_repack.emplace_back(dst, (int64_t) (out_bytes / kHc8BlockBytes));
            return true;
        };
        auto queue_f32 = [&](const std::string& name, float*& dst) -> bool {
            const DflyTensorLoc& loc = ck.tensors.at(name);
            const core::Conv conv = loc.dtype == "BF16" ? core::Conv::Bf16ToF32 : core::Conv::Copy;
            const uint64_t out_bytes = core::conv_out_bytes(conv, loc.bytes);
            if (!alloc((void**) &dst, out_bytes)) {
                err = "dfly: out of device memory for " + name;
                return false;
            }
            core::LoadItem it;
            it.file = file_ids[(size_t) loc.shard];
            it.off = loc.offset;
            it.bytes = loc.bytes;
            it.dev = dst;
            it.device = device;
            it.conv = conv;
            reads->add(it);
            return true;
        };

        // Global + MTP fusion + hidden correction weights
        if (!queue_f32("model.final_norm.weight", final_norm) ||
            !queue_f32("model.mtp_fusion.enorm.weight", enorm) ||
            !queue_f32("model.mtp_fusion.hnorm.weight", hnorm) ||
            !queue_f32("model.mtp_fusion.gate", fuse_gate) ||
            !queue_q8("model.mtp_fusion.eh_proj.weight", eh_proj) ||
            !queue_f32("model.hidden_correction.hidden_norm.weight", hc.hidden_norm) ||
            !queue_f32("model.hidden_correction.embed_norm.weight", hc.embed_norm) ||
            !queue_q8("model.hidden_correction.gate_proj.weight", hc.gate_proj) ||
            !queue_q8("model.hidden_correction.up_proj.weight", hc.up_proj) ||
            !queue_q8("model.hidden_correction.down_proj.weight", hc.down_proj) ||
            !queue_q8("model.hidden_correction.attention.q_in.weight", hc.q_in) ||
            !queue_f32("model.hidden_correction.attention.q_norm.weight", hc.q_norm) ||
            !queue_q8("model.hidden_correction.attention.wq_b.weight", hc.wq_b) ||
            !queue_q8("model.hidden_correction.attention.kv_in.weight", hc.kv_in) ||
            !queue_f32("model.hidden_correction.attention.kv_norm.weight", hc.kv_norm) ||
            !queue_f32("model.hidden_correction.attention.attn_sink", hc.attn_sink) ||
            !queue_q8("model.hidden_correction.attention.wo_a.weight", hc.wo_a) ||
            !queue_q8("model.hidden_correction.attention.wo_b.weight", hc.wo_b) ||
            !queue_q8("model.hidden_correction.attention.block_gate.weight", hc.block_gate) ||
            !queue_f32("model.hidden_correction.attention.block_gate_bias", hc.block_gate_bias) ||
            !queue_f32("model.hidden_correction.attention.block_rel_bias", hc.block_rel_bias) ||
            !queue_f32("model.hidden_correction.attention.block_sink", hc.block_sink)) {
            return false;
        }

        // Per-layer dense weights + MXFP4 routed expert allocations
        layers.resize((size_t) cfg.n_layers);
        auto jobs = std::make_shared<std::vector<ExpertJob>>();
        auto shards = std::make_shared<std::vector<std::string>>(ck.shards);
        const size_t gu_one = (size_t) kFF * mxfp4_row_bytes(kN);
        const size_t dn_one = (size_t) kN * mxfp4_row_bytes(kFF);
        for (int l = 0; l < cfg.n_layers; ++l) {
            LayerWeights& lw = layers[(size_t) l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            if (!queue_f32(p + "attn_norm.weight", lw.attn_norm) ||
                !queue_f32(p + "ffn_norm.weight", lw.ffn_norm) ||
                !queue_hc8(p + "hc_attn_fn", lw.hc_attn_fn) ||
                !queue_f32(p + "hc_attn_scale", lw.hc_attn_scale) ||
                !queue_f32(p + "hc_attn_base", lw.hc_attn_base) ||
                !queue_hc8(p + "hc_ffn_fn", lw.hc_ffn_fn) ||
                !queue_f32(p + "hc_ffn_scale", lw.hc_ffn_scale) ||
                !queue_f32(p + "hc_ffn_base", lw.hc_ffn_base) ||
                !queue_q8(p + "attn.wq_a.weight", lw.wq_a) ||
                !queue_f32(p + "attn.q_norm.weight", lw.q_norm) ||
                !queue_q8(p + "attn.wq_b.weight", lw.wq_b) ||
                !queue_q8(p + "attn.wkv.weight", lw.wkv) ||
                !queue_f32(p + "attn.kv_norm.weight", lw.kv_norm) ||
                !queue_f32(p + "attn.attn_sink", lw.sinks) ||
                !queue_q8(p + "attn.wo_a.weight", lw.wo_a) ||
                !queue_q8(p + "attn.wo_b.weight", lw.wo_b) ||
                !queue_f32(p + "ffn.gate.weight", lw.router) ||
                !queue_f32(p + "ffn.gate.bias", lw.router_bias) ||
                !queue_q8(p + "ffn.shared_experts.w1.weight", lw.sh_gate) ||
                !queue_q8(p + "ffn.shared_experts.w3.weight", lw.sh_up) ||
                !queue_q8(p + "ffn.shared_experts.w2.weight", lw.sh_down)) {
                return false;
            }
            if (!alloc(&lw.gate_exps, (size_t) cfg.n_routed_experts * gu_one + kMxfp4Pad) ||
                !alloc(&lw.up_exps, (size_t) cfg.n_routed_experts * gu_one + kMxfp4Pad) ||
                !alloc(&lw.down_exps, (size_t) cfg.n_routed_experts * dn_one + kMxfp4Pad)) {
                err = "dfly: out of device memory for routed MXFP4 experts (layer " + std::to_string(l) + ")";
                return false;
            }
            for (int e = 0; e < cfg.n_routed_experts; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                jobs->push_back({l, e, 0, kFF, kN, ck.tensors.at(ep + "w1.weight"), ck.tensors.at(ep + "w1.scale"),
                                 (uint8_t*) lw.gate_exps + (size_t) e * gu_one});
                jobs->push_back({l, e, 1, kFF, kN, ck.tensors.at(ep + "w3.weight"), ck.tensors.at(ep + "w3.scale"),
                                 (uint8_t*) lw.up_exps + (size_t) e * gu_one});
                jobs->push_back({l, e, 2, kN, kFF, ck.tensors.at(ep + "w2.weight"), ck.tensors.at(ep + "w2.scale"),
                                 (uint8_t*) lw.down_exps + (size_t) e * dn_one});
            }
        }

        if (!hc8_repack.empty()) {
            const int dev_hc8 = device;
            reads->after_reads([dev_hc8, list = std::move(hc8_repack)](std::string& aerr) -> bool {
                core::OnDevice here(dev_hc8);
                return hc8_repack_q8_0_inplace(list.data(), list.size(), aerr);
            });
        }
        // Queue parallel host-side MXFP4 nibble repacking + H2D upload after LoadPlan's dense reads complete.
        const int dev = device;
        reads->after_reads([self_weak, jobs, shards, dev](std::string& aerr) -> bool {
            auto alive = self_weak.lock();
            if (!alive) return true;
            const unsigned hw = std::thread::hardware_concurrency();
            const unsigned n_threads = std::max(1u, std::min(8u, hw ? hw : 4u));
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> failed{false};
            std::mutex err_mu;
            std::mutex copy_mu;

            auto worker = [&]() {
                core::OnDevice on(dev);
                std::vector<std::FILE*> fps(shards->size(), nullptr);
                std::vector<uint8_t> codes_buf, scales_buf, out_buf;
                auto close_all = [&]() {
                    for (std::FILE* f : fps)
                        if (f) std::fclose(f);
                };
                for (size_t i = 0; i < shards->size(); ++i) {
                    fps[i] = platform::open_file_utf8((*shards)[i], "rb");
                    if (!fps[i]) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true)) aerr = "dfly: cannot open shard " + (*shards)[i];
                        close_all();
                        return;
                    }
                }
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= jobs->size()) break;
                    const ExpertJob& j = (*jobs)[idx];
                    codes_buf.resize((size_t) j.code_loc.bytes);
                    scales_buf.resize((size_t) j.scale_loc.bytes);
                    out_buf.resize((size_t) j.rows * mxfp4_row_bytes(j.cols));
                    if (!read_at(fps[(size_t) j.code_loc.shard], j.code_loc.offset, codes_buf.data(), codes_buf.size()) ||
                        !read_at(fps[(size_t) j.scale_loc.shard], j.scale_loc.offset, scales_buf.data(), scales_buf.size())) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true)) aerr = "dfly: failed reading MXFP4 expert weights";
                        break;
                    }
                    dfly_repack_mxfp4_rows(codes_buf.data(), scales_buf.data(), j.rows, j.cols, out_buf.data());
                    std::lock_guard<std::mutex> ck_lk(copy_mu);
                    const cudaError_t ce =
                        basalt::core::device_copy(j.dst_dev, out_buf.data(), out_buf.size(), cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true))
                            aerr = std::string("dfly: CUDA upload of MXFP4 experts: ") + cudaGetErrorString(ce);
                        break;
                    }
                }
                close_all();
            };

            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (unsigned t = 0; t < n_threads; ++t) pool.emplace_back(worker);
            for (std::thread& th : pool) th.join();
            return !failed.load();
        });

        // Target's shared LM head (must live on this device)
        const DevTensor* h = main.tensor("output.weight");
        if (!h) {
            err = "dfly: target model has no output.weight";
            return false;
        }
        if (device != main.card_device(main.head_card())) {
            err = "dfly: drafter must run on the target model's head card";
            return false;
        }
        head_ptr = h->ptr;
        head_type = h->type;

        // Compressed YaRN RoPE table matching target layers 20..39
        rope_comp = rope_table_compressed(cfg.rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow,
                                          cfg.rope_orig_ctx);
        RopeParams rp;
        rp.freq_base = cfg.rope_theta;
        rp.freq_scale = 1.0f / cfg.rope_factor;
        rp.ext_factor = 1.0f;
        rp.beta_fast = cfg.rope_beta_fast;
        rp.beta_slow = cfg.rope_beta_slow;
        rp.n_ctx_orig = cfg.rope_orig_ctx;
        float tab[kRopePairs];
        rope_freq_table(rp, tab);
        if (!buf(freq_comp, kRopePairs) ||
            basalt::core::device_copy(freq_comp, tab, sizeof(tab), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dfly: cannot upload compressed RoPE frequencies";
            return false;
        }

        // Mask token embedding (read from target pack's token_embd.weight)
        std::vector<float> mask_host((size_t) kN);
        if (!main.embedding_row(cfg.mask_token_id, mask_host.data(), err)) return false;
        if (!buf(mask_emb_dev, kN) ||
            basalt::core::device_copy(mask_emb_dev, mask_host.data(), (size_t) kN * sizeof(float),
                                      cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dfly: cannot upload mask token embedding";
            return false;
        }

        // Scratch allocations
        const int R = kDflyBlock;
        const size_t Rn = (size_t) R * kN;
        const size_t V = (size_t) cfg.vocab_size;
        const size_t HC = (size_t) cfg.hc_intermediate;
        bool ok = buf(anchor_emb, kN) && buf(prev_emb, kN) && buf(cat, 2 * kN) && buf(fused, kN) && buf(slot0, kN) &&
                  buf(x, 4 * Rn) && buf(x2, 4 * Rn) && buf(cur, Rn) && buf(normed, Rn) && buf(attn_o, Rn) &&
                  buf(ffn_sum, Rn) && buf(sh_out, Rn) && buf(coef_a, (size_t) R * kHcCoef) &&
                  buf(coef_f[0], (size_t) R * kHcCoef) && buf(coef_f[1], (size_t) R * kHcCoef) &&
                  buf(hc_ws, hc_mixes_workspace_floats(R)) &&
                  cudaMemset(hc_ws, 0, kernels::kHc8CounterBytes) == cudaSuccess &&
                  buf(rlogits, (size_t) R * cfg.n_routed_experts) &&
                  buf(rw, (size_t) R * kUsed) && buf(kvraw, (size_t) R * kLatent) &&
                  buf(qr, (size_t) R * kAttnQRank) && buf(qr2, kAttnQRank) &&
                  buf(q, (size_t) R * kAttnHeads * kAttnHeadDim) &&
                  buf(attn, (size_t) R * kAttnHeads * kAttnHeadDim) &&
                  buf(attn_ctx, (size_t) kAttnHeads * kAttnHeadDim) &&
                  buf(oa, attn_out_scratch_floats(R)) &&
                  buf(mqa_ws, dfly_mqa_workspace_floats(R, kFullKeys)) &&
                  buf(sh_g, (size_t) R * kFF) && buf(sh_u, (size_t) R * kFF) && buf(sh_h, (size_t) R * kFF) &&
                  buf(moe_d, (size_t) R * kUsed * kN) && buf(hcout, Rn) && buf(z, Rn) &&
                  buf(ctx_kv, (size_t) kFullKeys * kLatent) && buf(ctx_valid, (size_t) kFullKeys) &&
                  buf(block_kv_corr, (size_t) R * kLatent) &&
                  buf(hc_g, HC) && buf(hc_u, HC) && buf(hc_h, HC) &&
                  buf(hc_mlp_delta, kN) && buf(hc_attn_delta, kN) && buf(hc_gate_val, kAttnHeads) &&
                  buf(corrected, kN) && buf(logits, V) &&
                  buf(ids, (size_t) R * kUsed) && buf(dpos, (size_t) R) &&
                  buf(d_pick, (size_t) kDflyDrafts) && buf(d_conf, (size_t) kDflyDrafts) &&
                  buf(d_draw_meta, 1) && buf(d_q_ids, (size_t) kDflyDrafts * kDsparkQMax) &&
                  buf(d_q_p, (size_t) kDflyDrafts * kDsparkQMax);
        if (cfg.corr_source_layer != cfg.n_layers - 1) {
            ok = ok && buf(corr_ctx_kv, (size_t) kCtxKeys * kLatent) && buf(corr_ctx_valid, (size_t) kCtxKeys);
        } else {
            corr_ctx_kv = ctx_kv;
            corr_ctx_valid = ctx_valid;
        }
        const size_t xq_bytes = std::max<size_t>({kernels::native_q8_1_bytes(2 * kN, 1),
                                                   kernels::native_q8_1_bytes(kN, R),
                                                   attn_out_scratch_bytes(R), 1 << 16});
        const size_t sh_q2_bytes = std::max<size_t>(kernels::native_q8_1_bytes(kFF, R),
                                                    kernels::native_q8_1_bytes((int) HC, 1));
        ok = ok && alloc(&xq, xq_bytes) &&
             alloc(&xq2, std::max<size_t>(q_path_scratch_bytes(R), attn_out_scratch_bytes(1))) &&
             alloc(&sh_q1, kernels::native_q8_1_bytes(kN, R)) && alloc(&sh_q2, sh_q2_bytes) &&
             alloc(&moe_hq, kernels::native_q8_1_bytes(R * kUsed * kFF, 1)) &&
             alloc(&top1_ws, dfly_top1_conf_workspace_bytes()) &&
             alloc(&sample_ws, dspark_sample_workspace_bytes());
        if (!ok) {
            err = "dfly: out of device memory (scratch)";
            return false;
        }

        if (cudaHostAlloc((void**) &h_emb, (size_t) kN * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_pick, (size_t) kDflyDrafts * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_conf, (size_t) kDflyDrafts * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_draw_meta, sizeof(DsparkDrawMeta), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_ids, (size_t) kDflyDrafts * kDsparkQMax * sizeof(int32_t),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_p, (size_t) kDflyDrafts * kDsparkQMax * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "dfly: cannot allocate pinned host staging";
            return false;
        }

        if (cudaStreamCreate(&st) != cudaSuccess ||
            cudaStreamCreateWithFlags(&br_st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_br[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_br[1], cudaEventDisableTiming) != cudaSuccess) {
            err = "dfly: cannot create CUDA streams";
            return false;
        }

        basalt::core::gpu_mem_info(&free1, &total_b);
        bytes_taken = free0 > free1 ? (uint64_t) (free0 - free1) : 0;
        return true;
    }

    // Runs attentive hidden correction + LM head + argmax/sample for `slot` (1..kDflyDrafts) using `prev_emb_dev`.
    void run_correction_slot(int slot, const float* prev_emb_dev) {
        const float* z_slot = z + (size_t) slot * kN;
        const int HC = cfg.hc_intermediate;
        const int V = cfg.vocab_size;

        // combined = hidden_norm(z[slot]) :: embed_norm(prev_emb)
        dfly_norm_concat(z_slot, prev_emb_dev, hc.hidden_norm, hc.embed_norm, kN, cfg.rms_eps, cat, st);
        kernels::native_quantize_q8_1(cat, xq, 2 * kN, 1, st);

        // MLP delta (unclamped SiLU*up)
        kernels::native_mmvq(kQ8_0, hc.gate_proj, xq, hc_g, 2 * kN, HC, 1, st);
        kernels::native_mmvq(kQ8_0, hc.up_proj, xq, hc_u, 2 * kN, HC, 1, st);
        kernels::swiglu_scaled(hc_g, hc_u, nullptr, nullptr, hc_h, 1, HC, HC, st);
        kernels::native_quantize_q8_1(hc_h, sh_q2, HC, 1, st);
        kernels::native_mmvq(kQ8_0, hc.down_proj, sh_q2, hc_mlp_delta, HC, kN, 1, st);

        // Attentive correction: update block_kv_corr[slot], build query, attend target context + causal block
        kernels::native_mmvq(kQ8_0, hc.kv_in, xq, kvraw, 2 * kN, kLatent, 1, st);
        dspark_kv_rope(kvraw, hc.kv_norm, dpos + slot, 1, cfg.rms_eps, freq_comp,
                       block_kv_corr + (size_t) slot * kLatent, nullptr, 0, st);

        kernels::native_mmvq(kQ8_0, hc.q_in, xq, qr, 2 * kN, kAttnQRank, 1, st);
        rms_norm_rows(qr, hc.q_norm, 1, kAttnQRank, cfg.rms_eps, qr2, st);
        kernels::native_quantize_q8_1(qr2, xq2, kAttnQRank, 1, st);
        kernels::native_mmvq(kQ8_0, hc.wq_b, xq2, q, kAttnQRank, kAttnHeads * kAttnHeadDim, 1, st);
        rope_rows(q, kAttnHeads, kAttnHeadDim, kAttnHeads, dpos + slot, rope_comp, false, st);

        kernels::native_mmvq(kQ8_0, hc.block_gate, xq, hc_gate_val, 2 * kN, kAttnHeads, 1, st);

        // Context attention (source_layer target KV, NO block keys, NO inv RoPE yet)
        dfly_mqa_attend(q, corr_ctx_kv, corr_ctx_valid, kCtxKeys, 1, hc.attn_sink, dpos + slot, rope_comp,
                        /*apply_inv_rope=*/false, mqa_ws, attn_ctx, st);
        // Causal block attention over block_kv_corr[0..slot] + tanh gate into attn_ctx -> attn
        dfly_block_attention(q, block_kv_corr, attn_ctx, hc_gate_val, hc.block_gate_bias, hc.block_rel_bias,
                             hc.block_sink, slot, cfg.max_block_slots, attn, st);
        // Inverse RoPE + grouped wo_a / wo_b
        rope_rows(attn, kAttnHeads, kAttnHeadDim, kAttnHeads, dpos + slot, rope_comp, /*inverse=*/true, st);
        AttnOutWeights ow{hc.wo_a, kQ8_0, hc.wo_b, kQ8_0};
        attn_out(attn, ow, 1, xq2, oa, hc_attn_delta, st);

        // corrected = z[slot] + mlp_delta + attn_delta
        dfly_add_three(z_slot, hc_mlp_delta, hc_attn_delta, kN, corrected, st);

        // Shared target LM head (q80p_mmvq when output.weight is packed in-place, else native_mmvq)
        kernels::native_quantize_q8_1(corrected, sh_q1, kN, 1, st);
        if (main.head_is_q80p())
            kernels::q80p_mmvq(head_ptr, sh_q1, logits, kN, V, 1, st);
        else
            kernels::native_mmvq(head_type, head_ptr, sh_q1, logits, kN, V, 1, st);

        const int j = slot - 1;
        if (block_drawn) {
            dspark_sample_row(logits, V, d_draw_meta, j, d_pick + j, d_q_ids + (size_t) j * kDsparkQMax,
                              d_q_p + (size_t) j * kDsparkQMax, sample_ws, st);
            cudaMemcpyAsync(h_pick + j, d_pick + j, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_q_ids + (size_t) j * kDsparkQMax, d_q_ids + (size_t) j * kDsparkQMax,
                            kDsparkQMax * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_q_p + (size_t) j * kDsparkQMax, d_q_p + (size_t) j * kDsparkQMax,
                            kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
        } else {
            dfly_top1_conf(logits, V, d_pick + j, d_conf + j, top1_ws, st);
            cudaMemcpyAsync(h_pick + j, d_pick + j, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_conf + j, d_conf + j, sizeof(float), cudaMemcpyDeviceToHost, st);
        }
    }
};

DflyDrafter::DflyDrafter(std::shared_ptr<Impl> p) : p_(std::move(p)) {}
DflyDrafter::~DflyDrafter() = default;

std::unique_ptr<DflyDrafter> DflyDrafter::create(const DsModel& main, const std::string& dir, int device,
                                                 std::string& err) {
    core::OnDevice on(device);
    auto impl = std::make_shared<Impl>(main);
    impl->device = device;
    if (!impl->init_and_plan(dir, impl, err)) return nullptr;
    return std::unique_ptr<DflyDrafter>(new DflyDrafter(std::move(impl)));
}

const DflyConfig& DflyDrafter::config() const { return p_->cfg; }
int DflyDrafter::device() const { return p_->device; }
uint64_t DflyDrafter::device_bytes() const { return p_->bytes_taken; }

bool DflyDrafter::draft_begin(int32_t anchor, int64_t pos, int n_out, const float* target_hidden,
                              const DflyTargetLayerView* views, void* ready_event, std::string& err,
                              const DsparkDrawMeta* draw) {
    Impl& p = *p_;
    core::OnDevice on(p.device);
    if (p.pending) cudaStreamSynchronize(p.st);
    p.pending = false;

    const int n = std::clamp(n_out, 1, kDflyDrafts);
    if (!p.main.embedding_row(anchor, p.h_emb, err)) return false;

    try {
        if (ready_event) cudaStreamWaitEvent(p.st, (cudaEvent_t) ready_event, 0);
        cudaMemcpyAsync(p.anchor_emb, p.h_emb, (size_t) kN * sizeof(float), cudaMemcpyHostToDevice, p.st);

        p.block_drawn = draw != nullptr && draw->temperature > 0.0f;
        if (p.block_drawn) {
            *p.h_draw_meta = *draw;
            cudaMemcpyAsync(p.d_draw_meta, p.h_draw_meta, sizeof(DsparkDrawMeta), cudaMemcpyHostToDevice, p.st);
        }

        // 1. Slot-0 Gated Fusion: slot0 = anchor_emb + gate * eh_proj(enorm(anchor_emb) :: hnorm(target_hidden))
        dfly_norm_concat(p.anchor_emb, target_hidden, p.enorm, p.hnorm, kN, p.cfg.rms_eps, p.cat, p.st);
        kernels::native_quantize_q8_1(p.cat, p.xq, 2 * kN, 1, p.st);
        kernels::native_mmvq(kQ8_0, p.eh_proj, p.xq, p.fused, 2 * kN, kN, 1, p.st);
        dfly_gated_add(p.anchor_emb, p.fused, p.fuse_gate, kN, p.slot0, p.st);

        // Build 4-stream block input [slot0, mask x5] and positions [pos .. pos+5]
        dfly_build_block_inputs(p.slot0, p.mask_emb_dev, kN, kDflyBlock, pos, p.x, p.cur, p.dpos, p.st);

        // 2. Three DeepSeek-V4.1 MoE layers over all 6 block rows
        HcArgs hca;
        hca.n_embd = kN;
        hca.rms_eps = p.cfg.rms_eps;
        hca.hc_eps = p.cfg.hc_eps;
        hca.sinkhorn_iters = p.cfg.hc_sinkhorn_iters;

        RouterArgs ra;
        ra.n_expert = p.cfg.n_routed_experts;
        ra.n_embd = kN;
        ra.k = kUsed;
        ra.weight_scale = p.cfg.routed_scaling_factor;

        const int R = kDflyBlock;
        for (int l = 0; l < p.cfg.n_layers; ++l) {
            const LayerWeights& s = p.layers[(size_t) l];
            const DflyTargetLayerView& tv = views[l];

            // Overlap target context gather & mHC mixes on br_st with norm + Q-path on st
            if (l == 0) {
                Impl::after(p.st, p.br_st, p.ev_br[0]);
                rms_norm_rows(p.cur, s.attn_norm, R, kN, p.cfg.rms_eps, p.normed, p.st);
            } else {
                hc_post_pre_rms_norm(p.ffn_sum, p.x2, p.coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, R, kN,
                                     p.cfg.rms_eps, p.x, p.cur, p.normed, p.st);
                Impl::after(p.st, p.br_st, p.ev_br[0]);
            }
            dfly_gather_context(tv.comp, tv.win, tv.sel, pos, tv.win_cap, tv.fmt, R, p.ctx_kv, p.ctx_valid, p.br_st);
            hc_mixes_hc8(p.x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, R, hca, p.hc_ws, p.coef_a, p.br_st);
            kernels::native_quantize_q8_1(p.normed, p.xq, kN, R, p.st);
            ds41_dense_proj(kQ8_0, s.wkv, p.xq, p.kvraw, kN, kLatent, R, p.st);
            dspark_kv_rope(p.kvraw, s.kv_norm, p.dpos, R, p.cfg.rms_eps, p.freq_comp,
                           p.ctx_kv + (size_t) kCtxKeys * kLatent, nullptr, 0, p.st);
            QPathWeights qw{s.wq_a, kQ8_0, s.q_norm, s.wq_b, kQ8_0, p.cfg.rms_eps};
            q_path(p.xq, qw, R, p.dpos, p.rope_comp, p.xq2, p.qr, p.q, p.st);

            Impl::after(p.br_st, p.st, p.ev_br[1]);
            // Snapshot target context if attentive correction reads an earlier layer than the last
            if (l == p.cfg.corr_source_layer && p.corr_ctx_kv != p.ctx_kv) {
                cudaMemcpyAsync(p.corr_ctx_kv, p.ctx_kv, (size_t) kCtxKeys * kLatent * sizeof(float),
                                cudaMemcpyDeviceToDevice, p.st);
                cudaMemcpyAsync(p.corr_ctx_valid, p.ctx_valid, (size_t) kCtxKeys, cudaMemcpyDeviceToDevice, p.st);
            }

            dfly_mqa_attend(p.q, p.ctx_kv, p.ctx_valid, kFullKeys, R, s.sinks, p.dpos, p.rope_comp,
                            /*apply_inv_rope=*/true, p.mqa_ws, p.attn, p.st);
            AttnOutWeights ow{s.wo_a, kQ8_0, s.wo_b, kQ8_0};
            attn_out(p.attn, ow, R, p.xq, p.oa, p.attn_o, p.st);
            hc_post_pre_rms_norm(p.attn_o, p.x, p.coef_a, kHcCoef, s.ffn_norm, R, kN, p.cfg.rms_eps, p.x2, p.cur,
                                 p.normed, p.st);

            // FFN sublayer: mHC + router + 128 MXFP4 routed experts (top-3) + shared expert
            Impl::after(p.st, p.br_st, p.ev_br[0]);
            hc_mixes_hc8(p.x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, R, hca, p.hc_ws, p.coef_f[l & 1], p.br_st);
            router(p.normed, s.router, s.router_bias, R, ra, p.rlogits, p.ids, p.rw, p.st);
            kernels::native_quantize_q8_1(p.normed, p.sh_q1, kN, R, p.st);

            Impl::after(p.st, p.br_st, p.ev_br[0]);
            dspark_moe_gate_up(s.gate_exps, s.up_exps, kN, kFF, p.sh_q1, p.ids, R, kUsed, p.cfg.swiglu_limit, nullptr,
                               p.moe_hq, p.st);
            dspark_moe_down(s.down_exps, kFF, kN, p.moe_hq, p.ids, R, kUsed, nullptr, p.moe_d, p.st);

            ds41_dense_proj_pair(kQ8_0, s.sh_gate, p.sh_g, kFF, kQ8_0, s.sh_up, p.sh_u, kFF, p.sh_q1, kN, R, p.br_st);
            kernels::native_swiglu_clamped_quantize_q8_1(p.sh_g, p.sh_u, p.cfg.swiglu_limit, p.sh_q2, kFF, R, p.br_st);
            ds41_dense_proj(kQ8_0, s.sh_down, p.sh_q2, p.sh_out, kFF, kN, R, p.br_st);

            Impl::after(p.br_st, p.st, p.ev_br[1]);
            dspark_moe_combine(p.moe_d, p.rw, p.sh_out, R, kUsed, kN, p.ffn_sum, p.st);
        }

        // 3. Final expansion + collapse + norm -> z[0..5]
        hc_post_pre_rms_norm(p.ffn_sum, p.x2, p.coef_f[(p.cfg.n_layers - 1) & 1], kHcCoef, p.final_norm, R, kN,
                             p.cfg.rms_eps, nullptr, nullptr, p.z, p.st);

        // 4. Attentive correction slot 0: build block_kv_corr[0] from (z[0], raw anchor_emb)
        dfly_norm_concat(p.z, p.anchor_emb, p.hc.hidden_norm, p.hc.embed_norm, kN, p.cfg.rms_eps, p.cat, p.st);
        kernels::native_quantize_q8_1(p.cat, p.xq, 2 * kN, 1, p.st);
        kernels::native_mmvq(kQ8_0, p.hc.kv_in, p.xq, p.kvraw, 2 * kN, kLatent, 1, p.st);
        dspark_kv_rope(p.kvraw, p.hc.kv_norm, p.dpos, 1, p.cfg.rms_eps, p.freq_comp, p.block_kv_corr, nullptr, 0,
                       p.st);

        // 5. Enqueue slot 1 (first draft token, uses raw anchor_emb) asynchronously in draft_begin
        p.run_correction_slot(1, p.anchor_emb);
    } catch (const std::exception& e) {
        err = std::string("dfly: ") + e.what();
        return false;
    }

    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dfly: CUDA: ") + cudaGetErrorString(ce);
        return false;
    }
    p.n_out = n;
    p.block_anchor = anchor;
    p.block_pos = pos;
    p.pending = true;
    return true;
}

bool DflyDrafter::draft_end(DsparkDraft& out, std::string& err) {
    Impl& p = *p_;
    core::OnDevice on(p.device);
    out = DsparkDraft{};
    if (!p.pending) {
        out.n = 0;
        return true;
    }
    p.pending = false;

    auto sync_st = [&]() -> bool {
        const cudaError_t ce = cudaStreamSynchronize(p.st);
        if (ce != cudaSuccess) {
            err = std::string("dfly: CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };

    // Wait for slot 1 (draft 0) launched in draft_begin
    if (!sync_st()) return false;

    try {
        for (int slot = 2; slot <= p.n_out; ++slot) {
            const int32_t prev_tok = p.h_pick[slot - 2];
            if (!p.main.embedding_row(prev_tok, p.h_emb, err)) return false;
            cudaMemcpyAsync(p.prev_emb, p.h_emb, (size_t) kN * sizeof(float), cudaMemcpyHostToDevice, p.st);
            p.run_correction_slot(slot, p.prev_emb);
            if (!sync_st()) return false;
        }
    } catch (const std::exception& e) {
        err = std::string("dfly: ") + e.what();
        return false;
    }

    out.n = p.n_out;
    out.drawn = p.block_drawn;
    out.pos = p.block_pos;
    out.anchor = p.block_anchor;
    for (int j = 0; j < p.n_out; ++j) {
        out.token[j] = p.h_pick[j];
        if (p.block_drawn) {
            const int32_t* qids = p.h_q_ids + (size_t) j * kDsparkQMax;
            const float* qp = p.h_q_p + (size_t) j * kDsparkQMax;
            std::copy(qids, qids + kDsparkQMax, out.q_ids[j]);
            std::copy(qp, qp + kDsparkQMax, out.q_p[j]);
            float drawn_p = qp[0];
            for (int k = 0; k < kDsparkQMax && qids[k] >= 0; ++k) {
                if (qids[k] == out.token[j]) {
                    drawn_p = qp[k];
                    break;
                }
            }
            out.conf[j] = drawn_p;
        } else {
            out.conf[j] = p.h_conf[j];
        }
    }
    return true;
}

}  // namespace basalt::models::deepseek41
