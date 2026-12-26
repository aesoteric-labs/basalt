// src/models/deepseek41/dfly_meta.cpp - host-only DFly2 checkpoint parsing, validation, and MXFP4 repacking.
#include "models/deepseek41/dfly_meta.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"
#include "models/deepseek41/dspark_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

namespace basalt::models::deepseek41 {
namespace {

using core::Json;

bool read_file_all(const std::string& path, std::string& out, std::string& err) {
    uint64_t sz = 0;
    if (!platform::file_size(path, sz) || sz == 0 || sz > (64ull << 20)) {
        err = "dfly: cannot stat or read " + path;
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "dfly: cannot open " + path;
        return false;
    }
    out.resize((size_t) sz);
    const size_t got = std::fread(out.data(), 1, (size_t) sz, f);
    std::fclose(f);
    if (got != (size_t) sz) {
        err = "dfly: short read on " + path;
        return false;
    }
    return true;
}

bool parse_safetensors_header(const std::string& path, int shard_idx, std::map<std::string, DflyTensorLoc>& out,
                              std::string& err) {
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize) || fsize < 8) {
        err = "dfly: invalid safetensors file " + path;
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "dfly: cannot open " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    const bool ok_len = std::fread(&hdr_len, 1, 8, f) == 8;
    if (!ok_len || hdr_len == 0 || hdr_len > (64ull << 20) || 8 + hdr_len > fsize) {
        std::fclose(f);
        err = "dfly: corrupt safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    const bool ok_hdr = std::fread(hdr.data(), 1, (size_t) hdr_len, f) == (size_t) hdr_len;
    std::fclose(f);
    if (!ok_hdr) {
        err = "dfly: short safetensors header read in " + path;
        return false;
    }
    Json root;
    if (!core::parse_json(hdr.data(), hdr.size(), root, err) || !root.is_object()) {
        err = "dfly: malformed safetensors JSON in " + path + ": " + err;
        return false;
    }
    const uint64_t data_base = 8 + hdr_len;
    for (const auto& [name, val] : root.members) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) {
            err = "dfly: bad safetensors entry " + name + " in " + path;
            return false;
        }
        const Json* dt = val.get("dtype");
        const Json* sh = val.get("shape");
        const Json* off = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->items.size() != 2) {
            err = "dfly: incomplete safetensors metadata for " + name;
            return false;
        }
        const uint64_t lo = off->items[0].u64();
        const uint64_t hi = off->items[1].u64();
        if (lo > hi || data_base + hi > fsize) {
            err = "dfly: out-of-range data_offsets for " + name + " in " + path;
            return false;
        }
        DflyTensorLoc loc;
        loc.shard = shard_idx;
        loc.offset = data_base + lo;
        loc.bytes = hi - lo;
        loc.dtype = dt->s;
        for (const Json& dim : sh->items) loc.shape.push_back(dim.u64());
        out[name] = std::move(loc);
    }
    return true;
}

bool check_tensor(const std::map<std::string, DflyTensorLoc>& map, const std::string& name,
                  const std::vector<uint64_t>& shape, const char* dtype1, const char* dtype2, uint64_t elem_bytes,
                  std::string& err) {
    auto it = map.find(name);
    if (it == map.end()) {
        err = "dfly: missing tensor " + name;
        return false;
    }
    const DflyTensorLoc& t = it->second;
    const bool dt_ok = t.dtype == dtype1 || (dtype2 && t.dtype == dtype2);
    if (!dt_ok) {
        err = "dfly: tensor " + name + " has dtype " + t.dtype + ", expected " + dtype1;
        return false;
    }
    if (t.shape != shape) {
        err = "dfly: tensor " + name + " has unexpected shape";
        return false;
    }
    uint64_t elems = 1;
    for (uint64_t d : shape) elems *= d;
    if (t.bytes != elems * elem_bytes) {
        err = "dfly: tensor " + name + " byte size mismatch";
        return false;
    }
    return true;
}

int kv_source_of(int il) {
    if (il >= 20) return 20;
    if (il >= 14) return 14;
    if (il >= 8) return 8;
    return 2;
}

bool is_index_source(int il) {
    return il == 2 || il == 8 || il == 14 || il == 20 || il == 24 || il == 28 || il == 32 || il == 36;
}

}  // namespace

void dfly_repack_mxfp4_rows(const uint8_t* codes, const uint8_t* scales, int rows, int cols, uint8_t* out) {
    const int nb = cols / 32;
    const int code_stride = cols / 2;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* cr = codes + (size_t) r * (size_t) code_stride;
        const uint8_t* sr = scales + (size_t) r * (size_t) nb;
        uint8_t* dst = out + (size_t) r * (size_t) nb * kMxfp4BlockBytes;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* cb = cr + (size_t) b * 16;
            uint8_t* blk = dst + (size_t) b * kMxfp4BlockBytes;
            blk[0] = sr[b];
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = cb[j];       // elements 2j (low), 2j+1 (high)
                const uint8_t hi = cb[j + 8];   // elements 16+2j (low), 16+2j+1 (high)
                blk[1 + 2 * j] = (uint8_t) ((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                blk[1 + 2 * j + 1] = (uint8_t) (((lo >> 4) & 0x0Fu) | (hi & 0xF0u));
            }
        }
    }
}

uint64_t dfly_weight_bytes(const DflyConfig& c) {
    auto q8 = [](uint64_t rows, uint64_t cols) -> uint64_t { return rows * (cols / 32) * 34; };
    auto f32 = [](uint64_t elems) -> uint64_t { return elems * 4; };
    auto mx4 = [](uint64_t experts, uint64_t rows, uint64_t cols) -> uint64_t {
        return experts * rows * (cols / 32) * kMxfp4BlockBytes + kMxfp4Pad;
    };

    const uint64_t E = (uint64_t) c.n_embd;
    const uint64_t H = (uint64_t) c.n_heads;
    const uint64_t D = (uint64_t) c.head_dim;
    const uint64_t Q = (uint64_t) c.q_lora;
    const uint64_t G = (uint64_t) c.o_groups;
    const uint64_t O = (uint64_t) c.o_lora;
    const uint64_t FF = (uint64_t) c.moe_ff;
    const uint64_t NE = (uint64_t) c.n_routed_experts;
    const uint64_t HC = (uint64_t) c.hc_intermediate;

    uint64_t total = 0;
    // MTP fusion + final norm
    total += q8(E, 2 * E) + f32(4 * E);
    // Per draft layer
    uint64_t per_layer = 0;
    per_layer += q8(Q, E) + q8(H * D, Q) + q8(D, E) + q8(G * O, H * D / G) + q8(E, G * O);
    per_layer += q8(FF, E) + q8(FF, E) + q8(E, FF);   // shared expert
    per_layer += q8(24, 4 * E) + q8(24, 4 * E);
    per_layer += f32(2 * E + Q + D + H + 2 * (3 + 24) + NE * E + NE);
    per_layer += mx4(NE, FF, E) + mx4(NE, FF, E) + mx4(NE, E, FF);
    total += (uint64_t) c.n_layers * per_layer;
    // Hidden correction (MLP + attentive correction)
    total += q8(HC, 2 * E) + q8(HC, 2 * E) + q8(E, HC);
    total += q8(Q, 2 * E) + q8(H * D, Q) + q8(D, 2 * E) + q8(G * O, H * D / G) + q8(E, G * O) + q8(H, 2 * E);
    total += f32(2 * E + Q + D + 2 * H + 2 * H * (uint64_t) c.max_block_slots);
    return total;
}

bool parse_dfly_checkpoint(const std::string& dir, DflyCheckpoint& out, std::string& err) {
    out = DflyCheckpoint{};
    out.dir = dir;

    std::string cfg_raw;
    if (!read_file_all(dir + "/config.json", cfg_raw, err)) return false;
    Json root;
    if (!core::parse_json(cfg_raw.data(), cfg_raw.size(), root, err) || !root.is_object()) {
        err = "dfly: malformed config.json: " + err;
        return false;
    }

    const Json* arch = root.get("architectures");
    if (!arch || !arch->is_array() || arch->items.size() != 1 || !arch->items[0].is_string() ||
        arch->items[0].s != "DFlyDeepseekV41DraftModel") {
        err = "dfly: config.json architectures must be [\"DFlyDeepseekV41DraftModel\"]";
        return false;
    }
    const Json* dfly = root.get("dfly_config");
    if (!dfly || !dfly->is_object()) {
        err = "dfly: config.json missing dfly_config";
        return false;
    }
    const Json* text = root.get("text_config");
    if (!text || !text->is_object()) text = &root;

    auto get_i = [](const Json* obj, const char* k, int dflt) -> int {
        const Json* v = obj ? obj->get(k) : nullptr;
        return v && v->is_number() ? (int) v->i64() : dflt;
    };
    auto get_f = [](const Json* obj, const char* k, float dflt) -> float {
        const Json* v = obj ? obj->get(k) : nullptr;
        return v && v->is_number() ? (float) v->num() : dflt;
    };

    DflyConfig& c = out.cfg;
    c.block_size = get_i(dfly, "block_size", 0);
    if (c.block_size != kDflyBlock) {
        err = "dfly: block_size=" + std::to_string(c.block_size) + " (expected " + std::to_string(kDflyBlock) + ")";
        return false;
    }
    const Json* causal = dfly->get("causal_block");
    if (!causal || causal->type != Json::Type::Bool || causal->b) {
        err = "dfly: causal_block must be false";
        return false;
    }
    const Json* fusion = dfly->get("mtp_fusion");
    if (!fusion || !fusion->is_string() || fusion->s != "slot0") {
        err = "dfly: mtp_fusion must be \"slot0\"";
        return false;
    }
    const Json* dense_dt = dfly->get("dense_dtype");
    if (dense_dt && dense_dt->is_string() && dense_dt->s != "bfloat16") {
        err = "dfly: dense_dtype must be \"bfloat16\"";
        return false;
    }
    c.mask_token_id = get_i(dfly, "mask_token_id", -1);
    c.index_topk = get_i(dfly, "index_topk", get_i(text, "index_topk", 512));

    auto read_int_list = [](const Json* obj, const char* k, std::vector<int>& dst) -> bool {
        const Json* arr = obj ? obj->get(k) : nullptr;
        if (!arr || !arr->is_array() || arr->items.empty()) return false;
        dst.clear();
        for (const Json& x : arr->items) {
            if (!x.is_number()) return false;
            dst.push_back((int) x.i64());
        }
        return true;
    };
    if (!read_int_list(dfly, "target_kv_layers", c.target_kv_layers) ||
        !read_int_list(dfly, "target_index_layers", c.target_index_layers) ||
        c.target_kv_layers.size() != c.target_index_layers.size() ||
        c.target_kv_layers.size() > (size_t) kDflyMaxLayers) {
        err = "dfly: invalid target_kv_layers / target_index_layers";
        return false;
    }
    c.n_layers = (int) c.target_kv_layers.size();

    c.vocab_size = get_i(text, "vocab_size", 129280);
    c.n_embd = get_i(text, "hidden_size", 5120);
    c.n_heads = get_i(text, "num_attention_heads", 64);
    c.head_dim = get_i(text, "head_dim", 512);
    c.rope_dim = get_i(text, "qk_rope_head_dim", 64);
    c.q_lora = get_i(text, "q_lora_rank", 1280);
    c.o_lora = get_i(text, "o_lora_rank", 1024);
    c.o_groups = get_i(text, "o_groups", 8);
    c.sliding_window = get_i(text, "sliding_window", 128);
    c.hc_mult = get_i(text, "hc_mult", 4);
    c.hc_sinkhorn_iters = get_i(text, "hc_sinkhorn_iters", 20);
    c.hc_eps = get_f(text, "hc_eps", 1e-6f);
    c.rms_eps = get_f(text, "rms_norm_eps", 1e-20f);
    c.moe_ff = get_i(text, "moe_intermediate_size", 2304);
    c.routed_scaling_factor = get_f(text, "routed_scaling_factor", 1.5f);
    c.swiglu_limit = get_f(text, "swiglu_limit", 10.0f);
    // Released config retains backbone's 384/6 MoE fields; DFly2 uses 128 routed / top-3 unless overridden in dfly_config.
    c.n_routed_experts = get_i(dfly, "n_routed_experts", 128);
    c.n_used_experts = get_i(dfly, "num_experts_per_tok", 3);

    if (c.mask_token_id < 0 || c.mask_token_id >= c.vocab_size) {
        err = "dfly: mask_token_id out of vocab range";
        return false;
    }
    if (c.n_embd != 5120 || c.n_heads != 64 || c.head_dim != 512 || c.rope_dim != 64 || c.q_lora != 1280 ||
        c.o_lora != 1024 || c.o_groups != 8 || c.hc_mult != 4 || c.sliding_window != 128 || c.index_topk != 512 ||
        c.moe_ff != 2304 || c.n_routed_experts != 128 || c.n_used_experts != 3) {
        err = "dfly: unsupported DeepSeek-V4.1 DFly2 geometry";
        return false;
    }

    const Json* hc_cfg = dfly->get("hidden_correction");
    c.hc_intermediate = get_i(hc_cfg, "intermediate_size", 0);
    if (c.hc_intermediate <= 0 || c.hc_intermediate % 32 != 0) {
        err = "dfly: hidden_correction.intermediate_size must be positive and a multiple of 32";
        return false;
    }

    const Json* ac_cfg = dfly->get("attentive_correction");
    if (!ac_cfg || !ac_cfg->is_object()) {
        err = "dfly: missing dfly_config.attentive_correction";
        return false;
    }
    const Json* bk = ac_cfg->get("block_keys");
    const Json* bm = ac_cfg->get("block_mode");
    const Json* bkv = ac_cfg->get("block_kv_in");
    if (!bk || bk->type != Json::Type::Bool || !bk->b || !bm || !bm->is_string() || bm->s != "gated" || !bkv ||
        !bkv->is_string() || bkv->s != "hidden_embed") {
        err = "dfly: attentive_correction must use block_keys=true, block_mode=\"gated\", block_kv_in=\"hidden_embed\"";
        return false;
    }
    c.max_block_slots = get_i(ac_cfg, "max_block_slots", kDflyMaxBlockSlots);
    if (c.max_block_slots != kDflyMaxBlockSlots) {
        err = "dfly: attentive_correction.max_block_slots must be 16";
        return false;
    }
    int src_layer = get_i(ac_cfg, "source_layer", -1);
    if (src_layer < 0) src_layer += c.n_layers;
    if (src_layer < 0 || src_layer >= c.n_layers) {
        err = "dfly: attentive_correction.source_layer out of range";
        return false;
    }
    c.corr_source_layer = src_layer;

    const Json* rope_cfg = dfly->get("rope");
    if (rope_cfg && rope_cfg->is_object()) {
        c.rope_theta = get_f(rope_cfg, "theta", 160000.0f);
        c.rope_orig_ctx = get_i(rope_cfg, "original_seq_len", 65536);
        c.rope_factor = get_f(rope_cfg, "factor", 16.0f);
        c.rope_beta_fast = get_f(rope_cfg, "beta_fast", 32.0f);
        c.rope_beta_slow = get_f(rope_cfg, "beta_slow", 1.0f);
    }

    // Discover safetensors shards from model.safetensors.index.json or single model.safetensors
    std::vector<std::string> shard_names;
    const std::string idx_path = dir + "/model.safetensors.index.json";
    uint64_t idx_sz = 0;
    if (platform::file_size(idx_path, idx_sz) && idx_sz > 0) {
        std::string idx_raw;
        if (!read_file_all(idx_path, idx_raw, err)) return false;
        Json idx_json;
        if (!core::parse_json(idx_raw.data(), idx_raw.size(), idx_json, err) || !idx_json.is_object()) {
            err = "dfly: malformed model.safetensors.index.json: " + err;
            return false;
        }
        const Json* wm = idx_json.get("weight_map");
        if (!wm || !wm->is_object() || wm->members.empty()) {
            err = "dfly: model.safetensors.index.json has empty weight_map";
            return false;
        }
        std::set<std::string> uniq;
        for (const auto& [k, v] : wm->members) {
            if (!v.is_string() || v.s.empty()) {
                err = "dfly: invalid weight_map value for " + k;
                return false;
            }
            uniq.insert(v.s);
        }
        shard_names.assign(uniq.begin(), uniq.end());
    } else {
        uint64_t single_sz = 0;
        if (!platform::file_size(dir + "/model.safetensors", single_sz) || single_sz == 0) {
            err = "dfly: neither model.safetensors.index.json nor model.safetensors found in " + dir;
            return false;
        }
        shard_names.push_back("model.safetensors");
    }

    for (size_t i = 0; i < shard_names.size(); ++i) {
        const std::string sp = dir + "/" + shard_names[i];
        out.shards.push_back(sp);
        if (!parse_safetensors_header(sp, (int) i, out.tensors, err)) return false;
    }

    // Verify all required dense + MXFP4 expert tensors exist with exact dtypes and shapes
    const uint64_t E = (uint64_t) c.n_embd;
    const uint64_t H = (uint64_t) c.n_heads;
    const uint64_t D = (uint64_t) c.head_dim;
    const uint64_t Q = (uint64_t) c.q_lora;
    const uint64_t G = (uint64_t) c.o_groups;
    const uint64_t O = (uint64_t) c.o_lora;
    const uint64_t FF = (uint64_t) c.moe_ff;
    const uint64_t NE = (uint64_t) c.n_routed_experts;
    const uint64_t HC = (uint64_t) c.hc_intermediate;
    const uint64_t MS = (uint64_t) c.max_block_slots;

    auto bf16 = [&](const std::string& n, std::vector<uint64_t> s) {
        return check_tensor(out.tensors, n, s, "BF16", nullptr, 2, err);
    };
    auto f32 = [&](const std::string& n, std::vector<uint64_t> s) {
        return check_tensor(out.tensors, n, s, "F32", nullptr, 4, err);
    };
    auto i8 = [&](const std::string& n, std::vector<uint64_t> s) {
        return check_tensor(out.tensors, n, s, "I8", "U8", 1, err);
    };
    auto e8m0 = [&](const std::string& n, std::vector<uint64_t> s) {
        return check_tensor(out.tensors, n, s, "F8_E8M0", "U8", 1, err);
    };

    if (!bf16("model.final_norm.weight", {E}) || !bf16("model.mtp_fusion.enorm.weight", {E}) ||
        !bf16("model.mtp_fusion.hnorm.weight", {E}) || !bf16("model.mtp_fusion.gate", {E}) ||
        !bf16("model.mtp_fusion.eh_proj.weight", {E, 2 * E}) ||
        !bf16("model.hidden_correction.hidden_norm.weight", {E}) ||
        !bf16("model.hidden_correction.embed_norm.weight", {E}) ||
        !bf16("model.hidden_correction.gate_proj.weight", {HC, 2 * E}) ||
        !bf16("model.hidden_correction.up_proj.weight", {HC, 2 * E}) ||
        !bf16("model.hidden_correction.down_proj.weight", {E, HC}) ||
        !bf16("model.hidden_correction.attention.q_in.weight", {Q, 2 * E}) ||
        !bf16("model.hidden_correction.attention.q_norm.weight", {Q}) ||
        !bf16("model.hidden_correction.attention.wq_b.weight", {H * D, Q}) ||
        !bf16("model.hidden_correction.attention.kv_in.weight", {D, 2 * E}) ||
        !bf16("model.hidden_correction.attention.kv_norm.weight", {D}) ||
        !f32("model.hidden_correction.attention.attn_sink", {H}) ||
        !bf16("model.hidden_correction.attention.wo_a.weight", {G * O, H * D / G}) ||
        !bf16("model.hidden_correction.attention.wo_b.weight", {E, G * O}) ||
        !bf16("model.hidden_correction.attention.block_gate.weight", {H, 2 * E}) ||
        !f32("model.hidden_correction.attention.block_gate_bias", {H, MS}) ||
        !f32("model.hidden_correction.attention.block_rel_bias", {H, MS}) ||
        !f32("model.hidden_correction.attention.block_sink", {H})) {
        return false;
    }

    for (int l = 0; l < c.n_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        if (!bf16(p + "attn_norm.weight", {E}) || !bf16(p + "ffn_norm.weight", {E}) ||
            !f32(p + "hc_attn_fn", {24, 4 * E}) || !f32(p + "hc_attn_scale", {3}) || !f32(p + "hc_attn_base", {24}) ||
            !f32(p + "hc_ffn_fn", {24, 4 * E}) || !f32(p + "hc_ffn_scale", {3}) || !f32(p + "hc_ffn_base", {24}) ||
            !bf16(p + "attn.wq_a.weight", {Q, E}) || !bf16(p + "attn.q_norm.weight", {Q}) ||
            !bf16(p + "attn.wq_b.weight", {H * D, Q}) || !bf16(p + "attn.wkv.weight", {D, E}) ||
            !bf16(p + "attn.kv_norm.weight", {D}) || !f32(p + "attn.attn_sink", {H}) ||
            !bf16(p + "attn.wo_a.weight", {G * O, H * D / G}) || !bf16(p + "attn.wo_b.weight", {E, G * O}) ||
            !bf16(p + "ffn.gate.weight", {NE, E}) || !f32(p + "ffn.gate.bias", {NE}) ||
            !bf16(p + "ffn.shared_experts.w1.weight", {FF, E}) ||
            !bf16(p + "ffn.shared_experts.w3.weight", {FF, E}) ||
            !bf16(p + "ffn.shared_experts.w2.weight", {E, FF})) {
            return false;
        }
        for (int e = 0; e < c.n_routed_experts; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            if (!i8(ep + "w1.weight", {FF, E / 2}) || !e8m0(ep + "w1.scale", {FF, E / 32}) ||
                !i8(ep + "w3.weight", {FF, E / 2}) || !e8m0(ep + "w3.scale", {FF, E / 32}) ||
                !i8(ep + "w2.weight", {E, FF / 2}) || !e8m0(ep + "w2.scale", {E, FF / 32})) {
                return false;
            }
        }
    }
    return true;
}

bool dfly_validate_with_geometry(const DflyConfig& c, const Geometry& g, std::string& err) {
    if (c.n_embd != g.n_embd || c.vocab_size != g.n_vocab || c.n_heads != g.n_head || c.head_dim != g.head_dim ||
        c.rope_dim != g.rope_dim || c.q_lora != g.q_lora || c.o_lora != g.o_lora || c.o_groups != g.o_groups ||
        c.sliding_window != g.window || c.index_topk != g.idx_top_k) {
        err = "dfly: checkpoint geometry disagrees with target DeepSeek-V4.1 pack";
        return false;
    }
    if (std::fabs(c.rope_theta - g.comp_rope_base) > 1e-2f || std::fabs(c.rope_factor - g.yarn_factor) > 1e-3f ||
        c.rope_orig_ctx != g.yarn_orig_ctx || std::fabs(c.rope_beta_fast - g.yarn_beta_fast) > 1e-3f ||
        std::fabs(c.rope_beta_slow - g.yarn_beta_slow) > 1e-3f) {
        err = "dfly: RoPE parameters disagree with target compressed RoPE";
        return false;
    }
    for (int i = 0; i < c.n_layers; ++i) {
        const int kv = c.target_kv_layers[(size_t) i];
        const int ix = c.target_index_layers[(size_t) i];
        if (kv < 0 || kv >= g.n_layers || ix < 0 || ix >= g.n_layers) {
            err = "dfly: target KV/index layer out of range";
            return false;
        }
        if ((size_t) kv >= g.compress_ratio.size() || g.compress_ratio[(size_t) kv] != 1) {
            err = "dfly: target_kv_layers[" + std::to_string(i) + "] (" + std::to_string(kv) + ") is not a ratio-1 layer";
            return false;
        }
        if (!is_index_source(ix)) {
            err = "dfly: target_index_layers[" + std::to_string(i) + "] (" + std::to_string(ix) + ") is not a target index source";
            return false;
        }
        if (kv_source_of(kv) != kv_source_of(ix)) {
            err = "dfly: target KV layer " + std::to_string(kv) + " and index layer " + std::to_string(ix) +
                  " do not share a compressed cache";
            return false;
        }
    }
    return true;
}

bool dfly_dir_weight_bytes(const std::string& dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    DflyCheckpoint ck;
    if (!parse_dfly_checkpoint(dir, ck, err)) return false;
    bytes = dfly_weight_bytes(ck.cfg);
    return true;
}

}  // namespace basalt::models::deepseek41
