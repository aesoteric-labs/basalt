// DeepSeek-V4.1-Flash adapter: registers the architecture, validates and describes the file from its
// `deepseek41.*` metadata, and loads the pack into a DsModel.
#include "models/deepseek41/adapter.hpp"

#include "basalt/log.hpp"
#include "basalt/program/options.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dfly_meta.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/meta.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/proj_edit.hpp"
#include "models/deepseek41/weight_override.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr float kRoutePriorBare = 0.1f;   // --route-prior alone: on the biased score, which runs about 0.5 to 3

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "deepseek41"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    // the routing order of the experts, and the drafter's ranking of each stage's experts (one for every pack)
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key == "deepseek41-40x384") return {key + ".prof", dspark_ranking_file()};
        return {dspark_ranking_file()};
    }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<DsModel>(); }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        // the Engram table; its row geometry comes from the pack's meta.engram
        return {{model::SideTableSpec::Kind::Engram, "per_layer_token_embd.weight", 256, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "deepseek"}; }

    // <｜DSML｜ calls>, <｜DSML｜ invoke name="N">, <｜DSML｜ parameter name="P" string="true|false">
    program::grammar::ToolForm tool_form() const override {
        const std::string dsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
        program::grammar::ToolForm f;
        f.call_open = "<" + dsml + " calls>\n";
        f.call_close = "\n</" + dsml + " calls>";
        f.fn_open = "<" + dsml + " invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</" + dsml + " invoke>";
        f.param_open = "<" + dsml + " parameter name=\"";
        f.param_mid_text = "\" string=\"true\">";
        f.param_mid_value = "\" string=\"false\">";
        f.param_close = "</" + dsml + " parameter>\n";
        f.text_end = "</" + dsml + " parameter>";
        f.calls_share_block = true;
        f.trigger = "<" + dsml + " calls>";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"joyai-llm", pretok_joyai}; }

    /// Peer: the second cards hold experts, each a contiguous block of layers. Split: 2 compute cards (+ optional peer cards).
    int max_slots() const override { return kMaxRows; }   // one row each of a batch window
    // the compressed caches always back from each card's pool (--kv-pool full|N holds a floor of it)
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // a prompt reads on the serving thread with the windows between its chunks (Session::prefill_beside_rows)
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    // every cuBLAS handle in deepseek41 (STQ prefill, peer STQ prefill, vision) binds its own bounded workspace
    bool blas_own_workspaces() const override { return true; }
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 2 + kMaxSecondCards, 0, true, true, true, true}; }   // peer/split(+peer); peer_ada/peer_turing/split_turing: STQ, MMQ, and non-head split compute stages build for older cards
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { DsModel::plan_memory(ask, out); }


    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        if (row.id == model::Flag::draft_experts) {
            o.draft_experts = value.number < 0 ? -1 : (int) value.number;
            draft_experts_given_ = true;
            return true;
        }
        if (row.id == model::Flag::dfly_model || row.id == model::Flag::dfly2_model) {
            o.dfly_model = value.text;
            return true;
        }
        if (row.id == model::Flag::proj_edit) {
            o.proj_edit = value.text;
            return true;
        }
        if (row.id == model::Flag::weight_override) {
            o.weight_override = value.text;
            return true;
        }
        return false;
    }

    model::KvFormats kv_formats() const override { return {{"fp8"}, {"fp16"}}; }

    // A context the pack refuses is refused with the flags, before anything loads; the memory check needs the card.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        CacheFormat fmt = CacheFormat::Fp8;
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt deepseek41")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        (void) ctxp::cache_format(o.kv, fmt);   // the list took the name
        if (o.ple_io != "direct" && o.ple_io != "buffered" && o.ple_io != "ram") {
            basalt::log::error("basalt deepseek41", "--ple-io %s: direct (the default), buffered or ram", o.ple_io.c_str());
            return 2;
        }
        if (o.ple_row_cache < 0 || (uint64_t) o.ple_row_cache > UINT32_MAX) {
            basalt::log::error("basalt deepseek41", "--ple-row-cache %lld: expected 0..%u", (long long) o.ple_row_cache,
                               UINT32_MAX);
            return 2;
        }
        if (!draft_experts_given_) o.draft_experts = -1;
        if (o.draft_experts < -1 || o.draft_experts > 128) {
            basalt::log::error("basalt deepseek41", "--draft-experts %d: -1 (auto), 0 (all 128), or 1..128 (GPU LRU slots/stage)", o.draft_experts);
            return 2;
        }
        core::ModelFile file;
        std::string err;
        const bool opened = !o.model.empty() && file.open(o.model, err, true);
        const bool has_dfly = !o.dfly_model.empty();
        if (has_dfly) {
            DflyCheckpoint ck;
            std::string derr;
            if (!parse_dfly_checkpoint(o.dfly_model, ck, derr)) {
                basalt::log::error("basalt deepseek41", "--dfly-model %s: %s", o.dfly_model.c_str(), derr.c_str());
                return 2;
            }
        }
        const bool drafter = has_dfly || (opened && file.find("dspark/gguf") != nullptr);
        // the pack's drafter (or --dfly-model) offers a whole block unless --spec caps it;
        // a token file drafts in its place
        if (!o.spec_given) {
            const int blk = has_dfly ? kDflyBlock : (kDsparkBlock + 1);
            o.spec = drafter ? (o.suffix_draft > 0 ? kMaxT : blk) : (o.suffix_draft > 0 ? kMaxT : 0);
            if (opened && !drafter)
                basalt::log::info("basalt deepseek41", "no dspark/gguf section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
        }
        if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
            basalt::log::warn("basalt deepseek41", "--spec %d off: the pack has no dspark/gguf section and no --dfly-model", o.spec);
            o.spec = 0;
        }
        const bool meta = opened && file.load_meta(err);
        if (!o.weight_override.empty()) {
            WeightOverrideSet overrides;
            std::string werr;
            if (!open_weight_overrides(o.weight_override, overrides, werr)) {
                basalt::log::error("basalt deepseek41", "--weight-override %s: %s", o.weight_override.c_str(), werr.c_str());
                return 2;
            }
            if (meta) {
                if (const core::Json* tj = file.meta().get("tensors"); tj && tj->is_object()) {
                    std::map<std::string, OverrideTarget> targets;
                    for (const auto& [name, t] : tj->members) {
                        if (!t.is_object()) continue;
                        OverrideTarget ot;
                        const core::Json* tid = t.get("type_id");
                        ot.type = tid && tid->is_number() ? (int) tid->num() : 0;
                        const core::Json* bytes_j = t.get("bytes");
                        ot.bytes = bytes_j && bytes_j->type == core::Json::Type::Int && !bytes_j->neg ? bytes_j->u64() : 0;
                        if (const core::Json* sh = t.get("shape"); sh && sh->is_array() && sh->count == sh->items.size()) {
                            for (const core::Json& d : sh->items) ot.shape.push_back(d.u64());
                        }
                        targets.emplace(name, std::move(ot));
                    }
                    if (!validate_weight_overrides(overrides, targets, werr)) {
                        basalt::log::error("basalt deepseek41", "--weight-override %s: %s", o.weight_override.c_str(), werr.c_str());
                        return 2;
                    }
                }
            }
            o.lossy.push_back({"--weight-override",
                               "--weight-override " + o.weight_override + " replaces dense model weights at load time"});
        }
        const core::Json* kv = meta ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* geo = meta ? file.meta().get("geometry") : nullptr;
        const core::Json* used = geo ? geo->get("expert_used_count") : nullptr;
        if (!o.proj_edit.empty()) {
            const core::Json* nl = geo ? geo->get("block_count") : nullptr;
            const core::Json* ne = geo ? geo->get("embedding_length") : nullptr;
            const int exp_layers = nl ? (int) nl->num() : 0;
            const int exp_embd = ne ? (int) ne->num() : 0;
            ProjEditHost pe;
            std::string perr;
            if (!load_proj_edit(o.proj_edit, exp_layers, exp_embd, pe, perr)) {
                basalt::log::error("basalt deepseek41", "--proj-edit %s: %s", o.proj_edit.c_str(), perr.c_str());
                return 2;
            }
            o.lossy.push_back({"--proj-edit", "--proj-edit: runtime output-projection edit active (changes model output)"});
        }
        if (const std::optional<int> c = model::finish_route_flags(o, used ? (int) used->num() : 0, kRoutePriorBare, "basalt deepseek41"))
            return c;
        if (!meta) return std::nullopt;
        const core::Json* native = kv ? kv->get("deepseek41.context_length") : nullptr;
        const ctxp::Plan p = ctxp::plan_context(o.max_context, native ? (int64_t) native->u64() : 0, UINT64_MAX, {}, fmt);
        if (p.error.empty()) return std::nullopt;
        basalt::log::error("basalt deepseek41", "%s", p.error.c_str());
        return 2;
    }

    // The disk tier's records count positional cells; this model's caches keep compressed rows.
    model::TokenNames token_names() const override {
        return {{"<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}, "<\xef\xbd\x9cUser\xef\xbd\x9c>",
                "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>", "", "", ""};   // its User token opens no reply
    }

private:
    mutable bool draft_experts_given_ = false;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::deepseek41
