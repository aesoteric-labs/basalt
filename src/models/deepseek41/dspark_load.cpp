// src/models/deepseek41/dspark_load.cpp - the DSpark drafter's GGUF check, contiguous slab packing, zero-copy
// mapped Markov & expert host pools, GPU LRU cache setup, VRAM accounting, and teardown.
#include "models/deepseek41/dspark_internal.hpp"

#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::deepseek41 {
namespace {

constexpr uint64_t kDsparkGraphOverheadBytes = 64ull << 20;

// What a DSpark GGUF must be for this build, whatever else the file holds.
std::string gguf_problem(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->s != "dflash") return "not a DSpark GGUF (architecture is not dflash)";
    const auto u = [&](const char* k) -> uint64_t {
        const MetaValue* v = g.get(k);
        return v ? v->u : 0;
    };
    if (u("dflash.block_count") != kStages || u("dflash.embedding_length") != kN || u("dflash.expert_count") != kExperts ||
        u("dflash.expert_used_count") != kUsed || u("dflash.block_size") != kDsparkBlock || !u("dflash.hyper_connection.single_pass"))
        return "the GGUF geometry is not the 3-stage, 128-expert, block-5 DSpark this build runs";
    if (!g.get("dflash.target_layers")) return "no dflash.target_layers";
    if (!g.get("tokenizer.ggml.mask_token_id")) return "no mask token id";
    for (const char* name : {"fc.weight", "blk.0.attn_kv.weight", "blk.0.attn_q_a.weight", "blk.0.attn_q_b.weight", "blk.0.attn_output_a.weight",
                             "blk.0.attn_output_b.weight", "blk.0.ffn_gate_shexp.weight"}) {
        const TensorInfo* t = g.find(name);
        if (!t) return std::string("no tensor ") + name;
        if (!kernels::native_mmvq_supported((int) t->type)) return std::string(name) + " has a type no decode kernel reads";
    }
    return {};
}

// The shared reader has no MXFP4 geometry: 32 elements in 17 bytes.
size_t dspark_tensor_bytes(const TensorInfo& t) {
    return t.type == kMxfp4 ? (size_t) (t.elements() / kMxfp4BlockElems) * kMxfp4BlockBytes : (size_t) tensor_payload_bytes(t);
}

struct ScratchOffsets {
    size_t ring[kStages] = {};
    size_t store = 0;
    size_t exp_ptrs[kStages] = {};
    size_t cur = 0, normed = 0, hcout = 0, feat = 0, mainx = 0, mainxn = 0, kvraw = 0, xq = 0;
    size_t w1p = 0, dconf = 0, am_ws = 0, am_ws_batch = 0, sample_ws = 0;
    size_t cand_ids = 0, cand_logits = 0, cand_col = 0, cand_count = 0;
    size_t d_draw_meta = 0, d_q_ids = 0, d_q_p = 0, dmeta = 0, dpos1 = 0, staged = 0, s_pos = 0;
    size_t dmeta_b = 0, dpos_b = 0, dsel_b = 0, dlive_b = 0, dtok_b = 0;
    size_t d_mqa_win = 0, d_mqa_comp = 0, d_mqa_dpos = 0, d_mqa_row_seg = 0, d_mqa_row_local = 0;
    // Overlay branch 1: body-only intermediates (dead before run_head / run_head_batch begins)
    size_t x = 0, x2 = 0, attn_o = 0, ffn_sum = 0, sh_out = 0;
    size_t coef_a = 0, coef_f[2] = {};
    size_t hc_ws = 0, rlogits = 0, rw = 0, ids = 0, blockkv = 0, qr = 0, q = 0, oa = 0, mws = 0;
    size_t sh_g = 0, sh_u = 0, sh_h = 0, moe_d = 0, xq2 = 0, sh_q1 = 0, sh_q2 = 0, moe_hq = 0, moe_group_ws = 0;
    // Overlay branch 2: head-only intermediates (logits + col; non-null for vhead score/rescore & overflow fallback)
    size_t logits = 0, col = 0;
    size_t total_bytes = 0;
};

ScratchOffsets plan_scratch_slab(int batch_cap, int mws_rows, size_t n_windows, size_t n_vocab, size_t n_target_layers,
                                 bool use_expert_lru) {
    ScratchOffsets o;
    DsparkSlabBuilder sb;
    const int cap_rows = batch_cap * kT;
    const size_t Tn = (size_t) cap_rows * kN;
    const size_t ff = (size_t) kN * n_target_layers;
    const size_t Rows = std::max<size_t>((size_t) cap_rows, kInjectRows);

    // Persistent, cross-phase, inject/staging, and control buffers.
    for (int l = 0; l < kStages; ++l) o.ring[l] = sb.reserve((size_t) kWindowSlots * kLatent * sizeof(uint16_t));
    if (n_windows > 1) o.store = sb.reserve(n_windows * kStages * (size_t) kWindowSlots * kLatent * sizeof(uint16_t));
    if (use_expert_lru) {
        for (int l = 0; l < kStages; ++l) o.exp_ptrs[l] = sb.reserve((size_t) 3 * kExperts * sizeof(void*));
    }
    o.cur = sb.reserve(Tn * sizeof(float));
    o.normed = sb.reserve(Tn * sizeof(float));
    o.hcout = sb.reserve(Tn * sizeof(float));
    o.feat = sb.reserve(kInjectRows * ff * sizeof(float));
    o.mainx = sb.reserve(kInjectRows * (size_t) kN * sizeof(float));
    o.mainxn = sb.reserve(kInjectRows * (size_t) kN * sizeof(float));
    o.kvraw = sb.reserve(Rows * kLatent * sizeof(float));
    o.hc_ws = sb.reserve(hc_mixes_workspace_floats(cap_rows) * sizeof(float));
    const size_t xq_bytes = std::max<size_t>({kernels::native_q8_1_bytes((int) ff, kInjectRows),
                                               kernels::native_q8_1_bytes(kN, std::max(cap_rows, 8)),
                                               attn_out_scratch_bytes(cap_rows), 1 << 16});
    o.xq = sb.reserve(xq_bytes);
    o.w1p = sb.reserve((size_t) cap_rows * kMarkovR * sizeof(float));
    o.dconf = sb.reserve((size_t) cap_rows * sizeof(float));
    o.am_ws = sb.reserve(argmax_workspace_bytes());
    o.am_ws_batch = sb.reserve(dspark_argmax_batch_workspace_bytes(batch_cap));
    o.sample_ws = sb.reserve((size_t) batch_cap * dspark_sample_workspace_bytes());
    o.cand_ids = sb.reserve((size_t) cap_rows * kDsparkCandCap * sizeof(int32_t));
    o.cand_logits = sb.reserve((size_t) cap_rows * kDsparkCandCap * sizeof(float));
    o.cand_col = sb.reserve((size_t) batch_cap * kDsparkCandCap * sizeof(float));
    o.cand_count = sb.reserve((size_t) cap_rows * sizeof(uint32_t));
    o.d_draw_meta = sb.reserve((size_t) batch_cap * sizeof(DsparkDrawMeta));
    o.d_q_ids = sb.reserve((size_t) cap_rows * kDsparkQMax * sizeof(int32_t));
    o.d_q_p = sb.reserve((size_t) cap_rows * kDsparkQMax * sizeof(float));
    o.dmeta = sb.reserve(kMetaInts * sizeof(int32_t));
    o.dpos1 = sb.reserve(kInjectRows * sizeof(int32_t));
    o.staged = sb.reserve((size_t) kStages * kInjectRows * kLatent * sizeof(uint16_t));
    o.s_pos = sb.reserve(kInjectRows * sizeof(int32_t));
    if (batch_cap > 1) {
        o.dmeta_b = sb.reserve((size_t) batch_cap * kMetaUpload * sizeof(int32_t));
        o.dpos_b = sb.reserve((size_t) cap_rows * sizeof(int32_t));
        o.dsel_b = sb.reserve((size_t) cap_rows * kT * sizeof(int32_t));
        o.dlive_b = sb.reserve((size_t) batch_cap * sizeof(int32_t));
        o.dtok_b = sb.reserve((size_t) batch_cap * (kT + 1) * sizeof(int32_t));
        o.d_mqa_win = sb.reserve((size_t) kStages * (size_t) batch_cap * sizeof(void*));
        o.d_mqa_comp = sb.reserve((size_t) batch_cap * sizeof(void*));
        o.d_mqa_dpos = sb.reserve((size_t) batch_cap * sizeof(int32_t*));
        o.d_mqa_row_seg = sb.reserve((size_t) cap_rows * sizeof(uint8_t));
        o.d_mqa_row_local = sb.reserve((size_t) cap_rows * sizeof(uint8_t));
    }

    // Mutually exclusive scratch overlay: body-only intermediates vs head-only full-vocab logits/col.
    sb.begin_overlay();
    o.x = sb.reserve(4 * Tn * sizeof(float));
    o.x2 = sb.reserve(4 * Tn * sizeof(float));
    o.attn_o = sb.reserve(Tn * sizeof(float));
    o.ffn_sum = sb.reserve(Tn * sizeof(float));
    o.sh_out = sb.reserve(Tn * sizeof(float));
    o.coef_a = sb.reserve((size_t) cap_rows * kHcCoef * sizeof(float));
    o.coef_f[0] = sb.reserve((size_t) cap_rows * kHcCoef * sizeof(float));
    o.coef_f[1] = sb.reserve((size_t) cap_rows * kHcCoef * sizeof(float));
    o.rlogits = sb.reserve((size_t) cap_rows * kExperts * sizeof(float));
    o.rw = sb.reserve((size_t) cap_rows * kUsed * sizeof(float));
    o.ids = sb.reserve((size_t) cap_rows * kUsed * sizeof(int32_t));
    o.blockkv = sb.reserve((size_t) cap_rows * kLatent * sizeof(uint16_t));
    o.qr = sb.reserve((size_t) cap_rows * kAttnQRank * sizeof(float));
    o.q = sb.reserve((size_t) cap_rows * kAttnHeads * kAttnHeadDim * sizeof(float));
    o.oa = sb.reserve(attn_out_scratch_floats(cap_rows) * sizeof(float));
    o.mws = sb.reserve((sparse_mqa_workspace_floats(mws_rows, kT) + 64) * sizeof(float));
    o.sh_g = sb.reserve((size_t) cap_rows * kFF * sizeof(float));
    o.sh_u = sb.reserve((size_t) cap_rows * kFF * sizeof(float));
    o.sh_h = sb.reserve((size_t) cap_rows * kFF * sizeof(float));
    o.moe_d = sb.reserve((size_t) cap_rows * kUsed * kN * sizeof(float));
    o.xq2 = sb.reserve(std::max<size_t>(q_path_scratch_bytes(cap_rows), 1 << 16));
    o.sh_q1 = sb.reserve(kernels::native_q8_1_bytes(kN, cap_rows));
    o.sh_q2 = sb.reserve(kernels::native_q8_1_bytes(kFF, cap_rows));
    o.moe_hq = sb.reserve(kernels::native_q8_1_bytes(cap_rows * kUsed * kFF, 1));
    o.moe_group_ws = sb.reserve(dspark_moe_group_workspace_bytes(cap_rows, kUsed, kExperts));

    sb.next_overlay_branch();
    o.logits = sb.reserve((size_t) cap_rows * n_vocab * sizeof(float));
    o.col = sb.reserve((size_t) batch_cap * n_vocab * sizeof(float));
    sb.end_overlay();

    o.total_bytes = sb.total_bytes();
    return o;
}

template <typename T>
T* slab_ptr(void* base, size_t off) {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + off);
}

void queue_host_chunks(core::LoadPlan& reads, int file, uint64_t file_off, uint64_t bytes, uint8_t* dst) {
    constexpr uint64_t kChunk = 64ull << 20;
    uint64_t done = 0;
    while (done < bytes) {
        const uint64_t take = std::min(kChunk, bytes - done);
        core::LoadItem it;
        it.file = file;
        it.off = file_off + done;
        it.bytes = take;
        it.host = dst + done;
        reads.add(it);
        done += take;
    }
}

}  // namespace

uint64_t dspark_feature_bytes(const Pack& pack) {
    if (pack.dspark.empty() || pack.dspark.bytes == 0) return 0;
    try {
        const GgufFile g(pack.dspark.path, pack.dspark.offset, pack.dspark.bytes);
        const MetaValue* t = g.get("dflash.target_layers");
        return t ? (uint64_t) kN * t->items.size() * kDsparkWindow * sizeof(float) : 0;
    } catch (...) {
        return 0;   // the drafter's own load says what is wrong with it
    }
}

bool dspark_pack_sizes(const Pack& pack, int sessions, DsparkPackSizes& out, std::string& err) {
    out = DsparkPackSizes{};
    if (pack.dspark.empty() || pack.dspark.bytes == 0) return true;
    try {
        const GgufFile g(pack.dspark.path, pack.dspark.offset, pack.dspark.bytes);
        const MetaValue* tl = g.get("dflash.target_layers");
        const size_t n_targets = tl ? tl->items.size() : 5;
        DsparkSlabBuilder dense_wb;
        uint64_t markov_bytes = 0, exp_mat_bytes = 0;
        for (const TensorInfo& t : g.tensors()) {
            uint64_t b = (uint64_t) dspark_tensor_bytes(t);
            if (is_hc_fn_f32(t.name, (int) t.type, b)) b = hc8_matrix_bytes(t.elements());
            if (t.name == "markov_w1.weight" || t.name == "markov_w2.weight") {
                markov_bytes += DsparkSlabBuilder::align_up(b);
                continue;
            }
            if (t.name.find("_exps.") != std::string::npos) {
                if (exp_mat_bytes == 0 && !t.shape.empty() && t.shape.back() > 0) exp_mat_bytes = b / t.shape.back();
                continue;
            }
            dense_wb.reserve((size_t) (b + (t.type == kMxfp4 ? (uint64_t) kMxfp4Pad : 0)));
        }
        dense_wb.reserve(kRopePairs * sizeof(float));
        dense_wb.reserve((size_t) 4 * (kT - 1) * kN * sizeof(float));
        const int n_win = std::max(sessions, 1);
        const int batch_cap = std::clamp(n_win, 1, kDsparkMaxBatchSlots);
        const int mws_rows = std::min(batch_cap * kT, 20);
        const TensorRef* ow = pack.find("output.weight");
        out.dense_weight_slab_bytes = dense_wb.offset;
        out.markov_total_bytes = markov_bytes;
        out.expert_mat_bytes = exp_mat_bytes;
        out.head_copy_bytes = ow ? ow->bytes : 0;
        out.scratch_slab_lru_bytes =
            plan_scratch_slab(batch_cap, mws_rows, (size_t) n_win, (size_t) pack.geo.n_vocab, n_targets, true)
                .total_bytes;
        out.scratch_slab_full_bytes =
            plan_scratch_slab(batch_cap, mws_rows, (size_t) n_win, (size_t) pack.geo.n_vocab, n_targets, false)
                .total_bytes;
        out.graph_overhead_bytes = kDsparkGraphOverheadBytes;
        out.mxfp4_pad_bytes = kMxfp4Pad;
        out.n_stages = kStages;
        out.n_experts = kExperts;
    } catch (const std::exception& e) {
        err = std::string("the drafter's section: ") + e.what();
        return false;
    }
    return true;
}

bool dspark_vram_bytes(const Pack& pack, int draft_experts, int sessions, uint64_t avail_vram,
                       uint64_t& weights_head, uint64_t& total_head,
                       uint64_t& weights_other, uint64_t& total_other, std::string& err,
                       uint64_t stage_full_expert_bytes, int* resolved_cache_cap_out) {
    weights_head = total_head = weights_other = total_other = 0;
    if (resolved_cache_cap_out) *resolved_cache_cap_out = 0;
    DsparkPackSizes sz;
    if (!dspark_pack_sizes(pack, sessions, sz, err) || sz.dense_weight_slab_bytes == 0) return err.empty();
    const DsparkStageSizing h = dspark_vram_for_stage(sz, draft_experts, avail_vram, stage_full_expert_bytes, true);
    const DsparkStageSizing o = dspark_vram_for_stage(sz, draft_experts, avail_vram, stage_full_expert_bytes, false);
    weights_head = h.weights_bytes;
    total_head = h.total_bytes;
    weights_other = o.weights_bytes;
    total_other = o.total_bytes;
    if (resolved_cache_cap_out) *resolved_cache_cap_out = h.cache_cap;
    return true;
}

DsparkDrafter::Impl::~Impl() {
    core::OnDevice g(device);
    if (promote_st) cudaStreamSynchronize(promote_st);
    if (stage_st) cudaStreamSynchronize(stage_st);
    if (br_st) cudaStreamSynchronize(br_st);
    if (st) cudaStreamSynchronize(st);
    for (cudaEvent_t e : promote_ev)
        if (e) cudaEventDestroy(e);
    if (promote_st) cudaStreamDestroy(promote_st);
    if (weight_slab) cudaFree(weight_slab);
    if (expert_cache_slab) cudaFree(expert_cache_slab);
    if (scratch_slab) cudaFree(scratch_slab);
    for (void* p : allocs) cudaFree(p);
    if (owned_vproxy) cudaFree(owned_vproxy);
    if (vhead_ws) cudaFree(vhead_ws);
    if (w1_host) cudaFreeHost(w1_host);
    if (w2_host) cudaFreeHost(w2_host);
    if (experts_host) cudaFreeHost(experts_host);
    for (const void** p : h_stage_ptrs)
        if (p) cudaFreeHost(p);
    if (h_routed_ids) cudaFreeHost(h_routed_ids);
    if (h_feat) cudaFreeHost(h_feat);
    if (h_pos) cudaFreeHost(h_pos);
    if (ev_staged) cudaEventDestroy(ev_staged);
    if (ev_free) cudaEventDestroy(ev_free);
    if (ev_inject) cudaEventDestroy(ev_inject);
    if (stage_st) cudaStreamDestroy(stage_st);
    if (h_emb) cudaFreeHost(h_emb);
    if (h_meta) cudaFreeHost(h_meta);
    if (h_out) cudaFreeHost(h_out);
    if (h_conf) cudaFreeHost(h_conf);
    if (h_draw_meta) cudaFreeHost(h_draw_meta);
    if (h_q_ids) cudaFreeHost(h_q_ids);
    if (h_q_p) cudaFreeHost(h_q_p);
    if (h_emb_b) cudaFreeHost(h_emb_b);
    if (h_meta_b) cudaFreeHost(h_meta_b);
    if (h_out_b) cudaFreeHost(h_out_b);
    if (h_conf_b) cudaFreeHost(h_conf_b);
    if (h_draw_b) cudaFreeHost(h_draw_b);
    if (h_q_ids_b) cudaFreeHost(h_q_ids_b);
    if (h_q_p_b) cudaFreeHost(h_q_p_b);
    if (h_mqa_win) cudaFreeHost(h_mqa_win);
    if (ev0) cudaEventDestroy(ev0);
    if (ev_body) cudaEventDestroy(ev_body);
    if (ev1) cudaEventDestroy(ev1);
    for (cudaEvent_t e : ev_br)
        if (e) cudaEventDestroy(e);
    if (g_body) cudaGraphExecDestroy(g_body);
    for (auto& row : g_head)
        for (cudaGraphExec_t e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : g_head_draw)
        for (cudaGraphExec_t e : row)
            if (e) cudaGraphExecDestroy(e);
    for (int s = 0; s <= kDsparkMaxBatchSlots; ++s) {
        if (g_body_b[s]) { cudaGraphExecDestroy(g_body_b[s]); g_body_b[s] = nullptr; }
        for (int pm = 0; pm < 2; ++pm) {
            for (cudaGraphExec_t& e : g_head_b[pm][s])
                if (e) { cudaGraphExecDestroy(e); e = nullptr; }
            for (cudaGraphExec_t& e : g_head_draw_b[pm][s])
                if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        }
    }
    batch_lru.clear();
    if (br_st) cudaStreamDestroy(br_st);
    if (st) cudaStreamDestroy(st);
}

bool DsparkDrafter::Impl::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs.push_back(v);
    *p = v;
    return true;
}

bool DsparkDrafter::Impl::upload(const void* src, size_t bytes, void** dst, size_t pad) {
    if (bytes == 0 || !alloc(dst, bytes + pad)) return false;
    return basalt::core::device_copy(*dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool DsparkDrafter::Impl::load(const core::FileRange& section, const std::string& ranking, int keep, std::string& err) {
    size_t free0 = 0, free1 = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free0, &total_b);
    const bool ok = read(section, ranking, keep, err);
    basalt::core::gpu_mem_info(&free1, &total_b);
    bytes_taken = free0 > free1 ? (uint64_t) (free0 - free1) : 0;
    return ok;
}

std::vector<std::vector<int>> DsparkDrafter::Impl::ranked_experts(const std::string& ranking, int cap, std::string& why) {
    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t slots = 0;
    uint64_t bytes = 0;
    why.clear();
    if (cap > 0 && cap < kExperts) {
        if (ranking.empty() || !platform::file_size(ranking, bytes) || bytes == 0) why = "no ranking at " + ranking;
        else core::read_expert_profile(core::FileRange{ranking, 0, bytes}, kStages, kExperts, ranked, slots, why);
    }
    return dspark_ranked_experts(ranked, kStages, kExperts, cap);
}

// The experts each stage keeps (static fallback when mapped host RAM is unavailable).
std::vector<std::vector<int>> DsparkDrafter::Impl::kept_experts(const std::string& ranking, int asked) {
    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t slots = 0;
    uint64_t bytes = 0;
    std::string why;
    if (asked > 0 && asked < kExperts) {
        if (ranking.empty() || !platform::file_size(ranking, bytes) || bytes == 0) why = "no ranking at " + ranking;
        else core::read_expert_profile(core::FileRange{ranking, 0, bytes}, kStages, kExperts, ranked, slots, why);
    }
    const int keep = why.empty() && asked > 0 && asked < kExperts ? asked : kExperts;
    kept_note = std::to_string(keep) + " of " + std::to_string(kExperts) + " experts per stage" +
                (why.empty() ? "" : " (" + why + ")");
    return dspark_kept_experts(ranked, kStages, kExperts, keep);
}

bool DsparkDrafter::Impl::read(const core::FileRange& section, const std::string& ranking, int keep_asked, std::string& err) {
    std::unique_ptr<GgufFile> g;
    try {
        g = std::make_unique<GgufFile>(section.path, section.offset, section.bytes);
    } catch (const std::exception& e) {
        err = std::string("dspark: ") + e.what();
        return false;
    }
    if (const std::string why = gguf_problem(*g); !why.empty()) {
        err = "dspark: " + why;
        return false;
    }
    core::LoadPlan* reads = main.planning();
    if (reads == nullptr) {
        err = "dspark: the drafter loads only while the model starts";
        return false;
    }
    const int file = reads->file(section.path);
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t data_base = section.offset + g->data_start();
    const auto queue_dev = [&](uint64_t at, size_t bytes, void* dst, core::Conv conv = core::Conv::Copy) {
        core::LoadItem it;
        it.file = file;
        it.off = data_base + at;
        it.bytes = bytes;
        it.dev = dst;
        it.device = dev;
        it.conv = conv;
        reads->add(it);
    };

    for (const MetaValue& v : g->get("dflash.target_layers")->items) target_layers.push_back((int) v.u);
    mask_id = (int32_t) g->get("tokenizer.ggml.mask_token_id")->u;

    auto find = [&](const std::string& n) -> const TensorInfo* {
        const TensorInfo* t = g->find(n);
        if (!t) err = "dspark: missing tensor " + n;
        return t;
    };

    // 1. Validate Markov tables and routed MXFP4 expert tensors, then resolve GPU cache and Markov residency.
    const TensorInfo *t1 = find("markov_w1.weight"), *t2 = find("markov_w2.weight");
    if (!t1 || !t2) return false;
    if (t1->type != 30 || t2->type != 30 || t1->shape.empty() || t2->shape.empty() || t1->shape[0] != kMarkovR ||
        t2->shape[0] != kMarkovR) {
        err = "dspark: the Markov tables are not bf16 rank-256";
        return false;
    }
    const size_t w1_bytes = dspark_tensor_bytes(*t1), w2_bytes = dspark_tensor_bytes(*t2);
    const TensorInfo* exp_ti[kStages][3] = {};
    for (int l = 0; l < kStages; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        exp_ti[l][0] = find(b + "ffn_gate_exps.weight");
        exp_ti[l][1] = find(b + "ffn_up_exps.weight");
        exp_ti[l][2] = find(b + "ffn_down_exps.weight");
        for (int m = 0; m < 3; ++m) {
            if (!exp_ti[l][m]) return false;
            if (exp_ti[l][m]->type != kMxfp4) {
                err = "dspark: the routed experts are not MXFP4";
                return false;
            }
            const size_t one = dspark_tensor_bytes(*exp_ti[l][m]) / kExperts;
            if (one == 0 || (exp_mat_bytes != 0 && one != exp_mat_bytes)) {
                err = "dspark: unexpected routed expert tensor geometry";
                return false;
            }
            exp_mat_bytes = one;
        }
    }
    exp_mat_stride = DsparkSlabBuilder::align_up(exp_mat_bytes + kMxfp4Pad);

    size_t free_vram = 0, total_vram = 0;
    basalt::core::gpu_mem_info(&free_vram, &total_vram);
    const uint64_t reserve_b = main.tiers().vram_reserve_mib > 0 ? ((uint64_t) main.tiers().vram_reserve_mib << 20) : 0;
    const uint64_t avail_vram = (uint64_t) free_vram > reserve_b ? ((uint64_t) free_vram - reserve_b) : 0;
    uint64_t stage_full_exp = 0;
    // Single-GPU runs (main.cards() <= 1), --diag-gpu-same (multiple split stages on one device), and dedicated
    // non-compute --drafter-device GPUs (no matching compute card; may also act as a shared peer expert store)
    // intentionally keep stage_full_exp == 0 so they stay on conservative dspark_auto_cache().
    if (main.cards() > 1) {
        int matched = 0;
        const Geometry& mg = main.geo();
        for (int c = 0; c < main.cards(); ++c) {
            if (main.card_device(c) != dev) continue;
            ++matched;
            const int lo = main.split_at(c), hi = main.split_end(c);
            for (int l = lo; l < hi && (size_t) l < main.pack().experts.size(); ++l)
                stage_full_exp += main.pack().experts[(size_t) l].total_bytes(mg.n_expert);
        }
        if (matched > 1) stage_full_exp = 0;
    }
    const uint64_t dspark_full_exp =
        (uint64_t) kStages * 3ull * DsparkSlabBuilder::align_up((uint64_t) kExperts * exp_mat_bytes + kMxfp4Pad);
    cache_cap = dspark_resolve_cache_cap(keep_asked, avail_vram, kExperts, stage_full_exp, dspark_full_exp);
    const bool keep_markov_vram = dspark_keep_markov_in_vram(cache_cap, kExperts, avail_vram, stage_full_exp,
                                                             dspark_full_exp, (uint64_t) w1_bytes + w2_bytes);
    if (!keep_markov_vram) {
        int can_map = 0;
        cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev);
        void *h1 = nullptr, *h2 = nullptr, *d1 = nullptr, *d2 = nullptr;
        if (can_map &&
            cudaHostAlloc(&h1, w1_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
            cudaHostAlloc(&h2, w2_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&d1, h1, 0) == cudaSuccess &&
            cudaHostGetDevicePointer(&d2, h2, 0) == cudaSuccess) {
            w1_host = static_cast<uint16_t*>(h1);
            w2_host = static_cast<uint16_t*>(h2);
            w1 = static_cast<uint16_t*>(d1);
            w2 = static_cast<uint16_t*>(d2);
            markov_mapped = true;
            queue_host_chunks(*reads, file, data_base + t1->offset, w1_bytes, reinterpret_cast<uint8_t*>(w1_host));
            queue_host_chunks(*reads, file, data_base + t2->offset, w2_bytes, reinterpret_cast<uint8_t*>(w2_host));
        } else {
            (void) cudaGetLastError();
            if (h1) cudaFreeHost(h1);
            if (h2) cudaFreeHost(h2);
            markov_mapped = false;
            basalt::log::warn("basalt deepseek41", "dspark: Markov tables could not be mapped; using device VRAM");
        }
    } else {
        markov_mapped = false;
    }

    // 3. Set up lossless dynamic GPU LRU cache + mapped host expert pool when cache_cap < kExperts.
    std::vector<std::vector<int>> static_keep_ids;
    if (cache_cap < kExperts) {
        int can_map = 0;
        cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev);
        const size_t full_mat_bytes = (size_t) kExperts * exp_mat_bytes;
        const size_t full_mat_aligned = DsparkSlabBuilder::align_up(full_mat_bytes + kMxfp4Pad);
        const size_t total_host_bytes = (size_t) kStages * 3 * full_mat_aligned;
        void *eh = nullptr, *ed = nullptr;
        if (can_map &&
            cudaHostAlloc(&eh, total_host_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&ed, eh, 0) == cudaSuccess) {
            experts_host = static_cast<uint8_t*>(eh);
            experts_host_dev = static_cast<const uint8_t*>(ed);
            use_expert_lru = true;
            for (int l = 0; l < kStages; ++l) {
                for (int m = 0; m < 3; ++m) {
                    const size_t off = ((size_t) l * 3 + (size_t) m) * full_mat_aligned;
                    host_stage_mat_off[l][m] = off;
                    std::memset(experts_host + off + full_mat_bytes, 0, full_mat_aligned - full_mat_bytes);
                    queue_host_chunks(*reads, file, data_base + exp_ti[l][m]->offset, full_mat_bytes,
                                      experts_host + off);
                }
            }
        } else {
            (void) cudaGetLastError();
            if (eh) cudaFreeHost(eh);
            use_expert_lru = false;
            const int fb = dspark_static_fallback_keep(cache_cap, kExperts);
            basalt::log::warn("basalt deepseek41",
                              "dspark: %.2f GiB expert host mapping declined; falling back to static %d/%d VRAM experts",
                              (double) total_host_bytes / (double) (1ull << 30), fb, kExperts);
            static_keep_ids = kept_experts(ranking, fb);
        }
    } else {
        use_expert_lru = false;
        static_keep_ids = kept_experts(ranking, kExperts);
    }

    // 4. Plan and allocate ONE contiguous dense weight slab (`weight_slab`).
    struct DenseSpec {
        const TensorInfo* ti = nullptr;
        size_t bytes = 0;
        size_t slab_off = 0;
        void** target_ptr = nullptr;
        int* target_type = nullptr;
        const std::vector<int>* gather_rows = nullptr;
        size_t row_bytes = 0;
        core::Conv conv = core::Conv::Copy;
    };
    std::vector<DenseSpec> dense_specs;
    dense_specs.reserve(96);
    DsparkSlabBuilder wb;

    auto plan_wt = [&](const std::string& n, W& w) -> bool {
        const TensorInfo* t = find(n);
        if (!t) return false;
        const size_t b = dspark_tensor_bytes(*t);
        const size_t pad = t->type == kMxfp4 ? (size_t) kMxfp4Pad : 0;
        w.type = (int) t->type;
        dense_specs.push_back({t, b, wb.reserve(b + pad), &w.p, &w.type, nullptr, 0});
        return true;
    };
    auto plan_ft = [&](const std::string& n, float*& p, size_t expect) -> bool {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (t->type != 0 || t->elements() != expect) {
            err = "dspark: " + n + " is not the expected fp32 tensor";
            return false;
        }
        const size_t b = dspark_tensor_bytes(*t);
        dense_specs.push_back({t, b, wb.reserve(b), reinterpret_cast<void**>(&p), nullptr, nullptr, 0});
        return true;
    };
    auto plan_hc8 = [&](const std::string& n, void*& p, size_t expect) -> bool {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (t->type != 0 || t->elements() != expect) {
            err = "dspark: " + n + " is not the expected fp32 tensor";
            return false;
        }
        dense_specs.push_back({t, dspark_tensor_bytes(*t), wb.reserve((size_t) hc8_matrix_bytes(expect)), &p, nullptr,
                               nullptr, 0, core::Conv::F32ToQ8_0});
        return true;
    };
    auto plan_rows = [&](const std::string& n, float*& p, size_t row_floats, const std::vector<int>* k) -> bool {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (t->type != 0 || t->elements() != row_floats * kExperts) {
            err = "dspark: " + n + " is not the expected fp32 tensor";
            return false;
        }
        const size_t rb = row_floats * sizeof(float);
        const size_t n_rows = k ? k->size() : (size_t) kExperts;
        if (n_rows == 0) return false;
        dense_specs.push_back({t, rb * n_rows, wb.reserve(rb * n_rows), reinterpret_cast<void**>(&p), nullptr, k, rb});
        return true;
    };

    for (int l = 0; l < kStages; ++l) {
        Stage& s = stage[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const std::vector<int>* kp = use_expert_lru ? nullptr : &static_keep_ids[(size_t) l];
        s.n_exp = use_expert_lru ? kExperts : (int) kp->size();
        s.gate_exps.type = kMxfp4;
        s.up_exps.type = kMxfp4;
        s.down_exps.type = kMxfp4;
        bool ok = plan_wt(b + "attn_q_a.weight", s.wq_a) && plan_wt(b + "attn_q_b.weight", s.wq_b) &&
                  plan_wt(b + "attn_kv.weight", s.wkv) && plan_wt(b + "attn_output_a.weight", s.wo_a) &&
                  plan_wt(b + "attn_output_b.weight", s.wo_b) && plan_wt(b + "ffn_gate_shexp.weight", s.sh_gate) &&
                  plan_wt(b + "ffn_up_shexp.weight", s.sh_up) && plan_wt(b + "ffn_down_shexp.weight", s.sh_down) &&
                  plan_ft(b + "attn_q_a_norm.weight", s.q_norm, 1280) &&
                  plan_ft(b + "attn_kv_a_norm.weight", s.kv_norm, 512) &&
                  plan_ft(b + "attn_sinks.weight", s.sinks, 64) &&
                  plan_ft(b + "attn_norm.weight", s.attn_norm, kN) &&
                  plan_ft(b + "ffn_norm.weight", s.ffn_norm, kN) &&
                  plan_hc8(b + "hc_attn_fn.weight", s.hc_attn_fn, 20480 * 24) &&
                  plan_ft(b + "hc_attn_scale.weight", s.hc_attn_scale, 3) &&
                  plan_ft(b + "hc_attn_base.weight", s.hc_attn_base, 24) &&
                  plan_hc8(b + "hc_ffn_fn.weight", s.hc_ffn_fn, 20480 * 24) &&
                  plan_ft(b + "hc_ffn_scale.weight", s.hc_ffn_scale, 3) &&
                  plan_ft(b + "hc_ffn_base.weight", s.hc_ffn_base, 24) &&
                  plan_rows(b + "ffn_gate_inp.weight", s.router, (size_t) kN, kp) &&
                  plan_rows(b + "exp_probs_b.bias", s.router_bias, 1, kp);
        if (!ok) {
            if (err.empty()) err = "dspark: cannot plan stage " + std::to_string(l);
            return false;
        }
    }
    if (!plan_wt("fc.weight", fc) || !plan_ft("enc.output_norm.weight", enc_norm, kN) ||
        !plan_ft("output_norm.weight", out_norm, kN) || !plan_ft("conf_proj.weight", conf_w, kN + kMarkovR)) {
        if (err.empty()) err = "dspark: cannot plan the heads";
        return false;
    }
    if (!markov_mapped) {
        dense_specs.push_back({t1, w1_bytes, wb.reserve(w1_bytes), reinterpret_cast<void**>(&w1), nullptr, nullptr, 0});
        dense_specs.push_back({t2, w2_bytes, wb.reserve(w2_bytes), reinterpret_cast<void**>(&w2), nullptr, nullptr, 0});
    }
    const DevTensor* h = main.tensor("output.weight");
    if (!h) {
        err = "dspark: the main model has no output matrix";
        return false;
    }
    const int head_dev = main.card_device(main.head_card());
    head.type = h->type;
    size_t head_copy_off = 0;
    if (device == head_dev) {
        head.p = h->ptr;
        head_on_main = true;
    } else {
        head_copy_off = wb.reserve(h->bytes);
    }
    const size_t freq_off = wb.reserve(kRopePairs * sizeof(float));
    const size_t mask_off = wb.reserve((size_t) 4 * (kT - 1) * kN * sizeof(float));

    const size_t weight_slab_bytes = wb.total_bytes();
    if (cudaMalloc(&weight_slab, weight_slab_bytes) != cudaSuccess ||
        cudaMemset(weight_slab, 0, weight_slab_bytes) != cudaSuccess) {
        err = "dspark: out of device memory (weight slab)";
        return false;
    }
    std::vector<std::pair<void*, int64_t>> hc8_repack;
    for (const DenseSpec& ds : dense_specs) {
        void* dst = slab_ptr<uint8_t>(weight_slab, ds.slab_off);
        *ds.target_ptr = dst;
        if (ds.gather_rows && (int) ds.gather_rows->size() < kExperts) {
            for (size_t i = 0; i < ds.gather_rows->size(); ++i) {
                queue_dev(ds.ti->offset + (uint64_t) (*ds.gather_rows)[i] * ds.row_bytes, ds.row_bytes,
                          static_cast<uint8_t*>(dst) + i * ds.row_bytes);
            }
        } else {
            queue_dev(ds.ti->offset, ds.bytes, dst, ds.conv);
            if (ds.conv == core::Conv::F32ToQ8_0) hc8_repack.emplace_back(dst, (int64_t) (ds.bytes / 128));
        }
    }
    if (!hc8_repack.empty()) {
        reads->after_reads([dev, list = std::move(hc8_repack)](std::string& aerr) -> bool {
            core::OnDevice here(dev);
            return hc8_repack_q8_0_inplace(list.data(), list.size(), aerr);
        });
    }
    if (!head_on_main) {
        head.p = slab_ptr<uint8_t>(weight_slab, head_copy_off);
        core::LoadItem it;
        it.from = static_cast<const uint8_t*>(h->ptr);
        it.from_device = head_dev;
        it.bytes = h->bytes;
        it.dev = head.p;
        it.device = dev;
        it.count = 0;
        reads->add(it);
    }
    freq = slab_ptr<float>(weight_slab, freq_off);
    x_mask = slab_ptr<float>(weight_slab, mask_off);

    // Upload RoPE frequencies and mask embedding rows into weight_slab.
    mask_emb.resize(kN);
    if (!main.embedding_row(mask_id, mask_emb.data(), err)) return false;
    float tab[kRopePairs];
    rope_freq_table(RopeParams{}, tab);
    if (basalt::core::device_copy(freq, tab, sizeof(tab), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dspark: cannot upload rope table";
        return false;
    }
    rope = rope_table_window();
    {
        std::vector<float> rows((size_t) 4 * (kT - 1) * kN);
        for (size_t r = 0; r < (size_t) 4 * (kT - 1); ++r)
            std::memcpy(rows.data() + r * kN, mask_emb.data(), (size_t) kN * sizeof(float));
        if (basalt::core::device_copy(x_mask, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            err = "dspark: cannot upload the mask rows";
            return false;
        }
    }

    // 5. Allocate ONE contiguous expert cache slab (`expert_cache_slab`).
    if (use_expert_lru) {
        if (cache_cap > 0) {
            const size_t ec_bytes =
                (size_t) kStages * (size_t) cache_cap * 3 * exp_mat_stride + DsparkSlabBuilder::kTailGuard;
            if (cudaMalloc(&expert_cache_slab, ec_bytes) != cudaSuccess ||
                cudaMemset(expert_cache_slab, 0, ec_bytes) != cudaSuccess) {
                err = "dspark: out of device memory (expert LRU cache slab)";
                return false;
            }
        }
        std::string rank_why;
        const std::vector<std::vector<int>> hot = ranked_experts(ranking, cache_cap, rank_why);
        for (int l = 0; l < kStages; ++l) {
            stage[l].lru.init(cache_cap, kExperts);
            stage[l].lru.seed(hot[(size_t) l]);
        }
        kept_note = std::to_string(cache_cap) + "/" + std::to_string(kExperts) +
                    " LRU VRAM + mapped host (lossless " + std::to_string(kExperts) + "/" + std::to_string(kExperts) +
                    (rank_why.empty() ? ")" : ", unranked seed)");
    } else {
        DsparkSlabBuilder eb;
        size_t e_off[kStages][3] = {};
        for (int l = 0; l < kStages; ++l) {
            const size_t mat_total = static_keep_ids[(size_t) l].size() * exp_mat_bytes + kMxfp4Pad;
            for (int m = 0; m < 3; ++m) e_off[l][m] = eb.reserve(mat_total);
        }
        const size_t ec_bytes = eb.total_bytes();
        if (cudaMalloc(&expert_cache_slab, ec_bytes) != cudaSuccess ||
            cudaMemset(expert_cache_slab, 0, ec_bytes) != cudaSuccess) {
            err = "dspark: out of device memory (routed experts slab)";
            return false;
        }
        for (int l = 0; l < kStages; ++l) {
            const std::vector<int>& kp = static_keep_ids[(size_t) l];
            void** targets[3] = {&stage[l].gate_exps.p, &stage[l].up_exps.p, &stage[l].down_exps.p};
            for (int m = 0; m < 3; ++m) {
                *targets[m] = slab_ptr<uint8_t>(expert_cache_slab, e_off[l][m]);
                if ((int) kp.size() == kExperts) {
                    queue_dev(exp_ti[l][m]->offset, (size_t) kExperts * exp_mat_bytes, *targets[m]);
                } else {
                    for (size_t i = 0; i < kp.size(); ++i) {
                        queue_dev(exp_ti[l][m]->offset + (uint64_t) kp[i] * exp_mat_bytes, exp_mat_bytes,
                                  static_cast<uint8_t*>(*targets[m]) + i * exp_mat_bytes);
                    }
                }
            }
        }
    }

    // 6. Plan and allocate ONE contiguous scratch slab (`scratch_slab`, with body/head scratch overlay).
    for (std::vector<int64_t>& rp : ring_pos) rp.assign((size_t) kWindowSlots, -1);
    const size_t V = (size_t) main.geo().n_vocab;
    const int cap_rows = batch_cap * kT;
    const size_t ff = (size_t) kN * target_layers.size();
    const ScratchOffsets so =
        plan_scratch_slab(batch_cap, mws_rows, ring_pos.size(), V, target_layers.size(), use_expert_lru);
    if (cudaMalloc(&scratch_slab, so.total_bytes) != cudaSuccess ||
        cudaMemset(scratch_slab, 0, so.total_bytes) != cudaSuccess) {
        err = "dspark: out of device memory (scratch slab)";
        return false;
    }
    for (int l = 0; l < kStages; ++l) stage[l].ring = slab_ptr<uint16_t>(scratch_slab, so.ring[l]);
    if (ring_pos.size() > 1) store = slab_ptr<uint16_t>(scratch_slab, so.store);
    if (use_expert_lru) {
        for (int l = 0; l < kStages; ++l) {
            const void** base = slab_ptr<const void*>(scratch_slab, so.exp_ptrs[l]);
            stage[l].d_gate_ptrs = base;
            stage[l].d_up_ptrs = base + kExperts;
            stage[l].d_down_ptrs = base + 2 * kExperts;
        }
    }
    cur = slab_ptr<float>(scratch_slab, so.cur);
    normed = slab_ptr<float>(scratch_slab, so.normed);
    hcout = slab_ptr<float>(scratch_slab, so.hcout);
    feat = slab_ptr<float>(scratch_slab, so.feat);
    mainx = slab_ptr<float>(scratch_slab, so.mainx);
    mainxn = slab_ptr<float>(scratch_slab, so.mainxn);
    kvraw = slab_ptr<float>(scratch_slab, so.kvraw);
    xq = slab_ptr<uint8_t>(scratch_slab, so.xq);
    w1p = slab_ptr<float>(scratch_slab, so.w1p);
    dconf = slab_ptr<float>(scratch_slab, so.dconf);
    am_ws = slab_ptr<uint8_t>(scratch_slab, so.am_ws);
    am_ws_batch = slab_ptr<uint8_t>(scratch_slab, so.am_ws_batch);
    sample_ws = slab_ptr<uint8_t>(scratch_slab, so.sample_ws);
    cand_ids = slab_ptr<int32_t>(scratch_slab, so.cand_ids);
    cand_logits = slab_ptr<float>(scratch_slab, so.cand_logits);
    cand_col = slab_ptr<float>(scratch_slab, so.cand_col);
    cand_count = slab_ptr<uint32_t>(scratch_slab, so.cand_count);
    d_draw_meta = slab_ptr<DsparkDrawMeta>(scratch_slab, so.d_draw_meta);
    d_q_ids = slab_ptr<int32_t>(scratch_slab, so.d_q_ids);
    d_q_p = slab_ptr<float>(scratch_slab, so.d_q_p);
    dmeta = slab_ptr<int32_t>(scratch_slab, so.dmeta);
    dpos1 = slab_ptr<int32_t>(scratch_slab, so.dpos1);
    staged = slab_ptr<uint16_t>(scratch_slab, so.staged);
    s_pos = slab_ptr<int32_t>(scratch_slab, so.s_pos);
    if (batch_cap > 1) {
        dmeta_b = slab_ptr<int32_t>(scratch_slab, so.dmeta_b);
        dpos_b = slab_ptr<int32_t>(scratch_slab, so.dpos_b);
        dsel_b = slab_ptr<int32_t>(scratch_slab, so.dsel_b);
        dlive_b = slab_ptr<int32_t>(scratch_slab, so.dlive_b);
        dtok_b = slab_ptr<int32_t>(scratch_slab, so.dtok_b);
        d_mqa_win = slab_ptr<const void*>(scratch_slab, so.d_mqa_win);
        d_mqa_comp = slab_ptr<const void*>(scratch_slab, so.d_mqa_comp);
        d_mqa_dpos = slab_ptr<const int32_t*>(scratch_slab, so.d_mqa_dpos);
        d_mqa_row_seg = slab_ptr<uint8_t>(scratch_slab, so.d_mqa_row_seg);
        d_mqa_row_local = slab_ptr<uint8_t>(scratch_slab, so.d_mqa_row_local);
    }
    x = slab_ptr<float>(scratch_slab, so.x);
    x2 = slab_ptr<float>(scratch_slab, so.x2);
    attn_o = slab_ptr<float>(scratch_slab, so.attn_o);
    ffn_sum = slab_ptr<float>(scratch_slab, so.ffn_sum);
    sh_out = slab_ptr<float>(scratch_slab, so.sh_out);
    coef_a = slab_ptr<float>(scratch_slab, so.coef_a);
    coef_f[0] = slab_ptr<float>(scratch_slab, so.coef_f[0]);
    coef_f[1] = slab_ptr<float>(scratch_slab, so.coef_f[1]);
    hc_ws = slab_ptr<float>(scratch_slab, so.hc_ws);
    rlogits = slab_ptr<float>(scratch_slab, so.rlogits);
    rw = slab_ptr<float>(scratch_slab, so.rw);
    ids = slab_ptr<int32_t>(scratch_slab, so.ids);
    blockkv = slab_ptr<uint16_t>(scratch_slab, so.blockkv);
    qr = slab_ptr<float>(scratch_slab, so.qr);
    q = slab_ptr<float>(scratch_slab, so.q);
    oa = slab_ptr<float>(scratch_slab, so.oa);
    mws = slab_ptr<float>(scratch_slab, so.mws);
    sh_g = slab_ptr<float>(scratch_slab, so.sh_g);
    sh_u = slab_ptr<float>(scratch_slab, so.sh_u);
    sh_h = slab_ptr<float>(scratch_slab, so.sh_h);
    moe_d = slab_ptr<float>(scratch_slab, so.moe_d);
    xq2 = slab_ptr<uint8_t>(scratch_slab, so.xq2);
    sh_q1 = slab_ptr<uint8_t>(scratch_slab, so.sh_q1);
    sh_q2 = slab_ptr<uint8_t>(scratch_slab, so.sh_q2);
    moe_hq = slab_ptr<uint8_t>(scratch_slab, so.moe_hq);
    moe_group_ws = slab_ptr<uint8_t>(scratch_slab, so.moe_group_ws);
    logits = slab_ptr<float>(scratch_slab, so.logits);
    col = slab_ptr<float>(scratch_slab, so.col);

    dpos = dmeta;
    dstart = dmeta + kT;
    dn = dmeta + 2 * kT;
    dlim = dmeta + 3 * kT;
    dsel = dmeta + 4 * kT;
    dlive = dmeta + 4 * kT + kT * kT;
    dtok = dlive + 1;

    // 7. Populate initial per-stage LRU pointer tables and queue pre-warm H2D copies from host expert pool.
    if (use_expert_lru) {
        if (cudaHostAlloc((void**) &h_routed_ids, (size_t) kStages * (size_t) cap_rows * kUsed * sizeof(int32_t),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h_routed_ids_dev, h_routed_ids, 0) != cudaSuccess) {
            err = "dspark: cannot allocate mapped routed-id feedback buffer";
            return false;
        }
        std::memset(h_routed_ids, 0xff, (size_t) kStages * (size_t) cap_rows * kUsed * sizeof(int32_t));
        for (int l = 0; l < kStages; ++l) {
            if (cudaHostAlloc((void**) &h_stage_ptrs[l], (size_t) 3 * kExperts * sizeof(void*),
                              cudaHostAllocPortable) != cudaSuccess) {
                err = "dspark: cannot allocate pinned expert pointer table";
                return false;
            }
            for (int e = 0; e < kExperts; ++e) {
                const int sl = stage[l].lru.slot(e);
                for (int m = 0; m < 3; ++m) {
                    if (sl >= 0) {
                        uint8_t* dst = vram_expert_mat(l, sl, m);
                        h_stage_ptrs[l][(size_t) m * kExperts + (size_t) e] = dst;
                        core::LoadItem it;
                        it.from = host_expert_mat(l, e, m);
                        it.from_device = -1;
                        it.bytes = exp_mat_bytes;
                        it.dev = dst;
                        it.device = dev;
                        it.count = 0;
                        reads->add(it);
                    } else {
                        h_stage_ptrs[l][(size_t) m * kExperts + (size_t) e] = host_dev_expert_mat(l, e, m);
                    }
                }
            }
            if (basalt::core::device_copy(stage[l].d_gate_ptrs, h_stage_ptrs[l], (size_t) 3 * kExperts * sizeof(void*),
                                          cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dspark: cannot upload initial expert pointer table";
                return false;
            }
        }
        if (cache_cap > 0) {
            if (cudaStreamCreateWithFlags(&promote_st, cudaStreamNonBlocking) != cudaSuccess) {
                err = "dspark: cannot create promotion stream";
                return false;
            }
            for (int l = 0; l < kStages; ++l) {
                if (cudaEventCreateWithFlags(&promote_ev[l], cudaEventDisableTiming) != cudaSuccess) {
                    err = "dspark: cannot create promotion event";
                    return false;
                }
            }
        }
    }

    // 8. Pinned host staging & streams.
    if (cudaHostAlloc((void**) &h_feat, (size_t) kInjectRows * ff * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_pos, kInjectRows * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_emb, (size_t) kN * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_meta, 64 * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &h_emb_dev, h_emb, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &h_meta_dev, h_meta, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out, 8 * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf, 8 * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_draw_meta, sizeof(DsparkDrawMeta), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_q_ids, (size_t) kT * kDsparkQMax * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_q_p, (size_t) kT * kDsparkQMax * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
        err = "dspark: cannot allocate pinned staging";
        return false;
    }
    if (batch_cap > 1) {
        if (cudaHostAlloc((void**) &h_emb_b, (size_t) batch_cap * kN * sizeof(float),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &h_meta_b, (size_t) batch_cap * kMetaUpload * sizeof(int32_t),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h_emb_b_dev, h_emb_b, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h_meta_b_dev, h_meta_b, 0) != cudaSuccess ||
            cudaHostAlloc((void**) &h_out_b, (size_t) batch_cap * (kT + 1) * sizeof(int32_t),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_conf_b, (size_t) cap_rows * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_draw_b, (size_t) batch_cap * sizeof(DsparkDrawMeta),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_ids_b, (size_t) cap_rows * kDsparkQMax * sizeof(int32_t),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_p_b, (size_t) cap_rows * kDsparkQMax * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_mqa_win, (size_t) kStages * (size_t) batch_cap * sizeof(void*),
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "dspark: cannot allocate batched pinned staging";
            return false;
        }
        std::vector<const void*> comp_ptrs((size_t) batch_cap);
        std::vector<const int32_t*> dpos_ptrs((size_t) batch_cap);
        std::vector<uint8_t> row_seg((size_t) cap_rows), row_local((size_t) cap_rows);
        for (int s = 0; s < batch_cap; ++s) {
            comp_ptrs[(size_t) s] = blockkv + (size_t) s * kT * kLatent;
            dpos_ptrs[(size_t) s] = dmeta_b + (size_t) s * kMetaUpload;
            for (int t = 0; t < kT; ++t) {
                row_seg[(size_t) (s * kT + t)] = (uint8_t) s;
                row_local[(size_t) (s * kT + t)] = (uint8_t) t;
            }
        }
        if (basalt::core::device_copy(d_mqa_comp, comp_ptrs.data(), comp_ptrs.size() * sizeof(void*),
                                      cudaMemcpyHostToDevice) != cudaSuccess ||
            basalt::core::device_copy(d_mqa_dpos, dpos_ptrs.data(), dpos_ptrs.size() * sizeof(int32_t*),
                                      cudaMemcpyHostToDevice) != cudaSuccess ||
            basalt::core::device_copy(d_mqa_row_seg, row_seg.data(), row_seg.size(), cudaMemcpyHostToDevice) !=
                cudaSuccess ||
            basalt::core::device_copy(d_mqa_row_local, row_local.data(), row_local.size(), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            err = "dspark: cannot upload static MQA batch tables";
            return false;
        }
    }
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaStreamCreate(&st) != cudaSuccess ||
        cudaStreamCreateWithFlags(&br_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev_body) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_br[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_br[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithPriority(&stage_st, cudaStreamNonBlocking, least) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_staged, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_free, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_inject, cudaEventDisableTiming) != cudaSuccess) {
        err = "dspark: cannot create a stream";
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
