// src/models/deepseek41/model_split.cpp - N-stage gpu-mode split planning, cut snapping, L20 KV replica accounting,
// drafter placement, and GPU reporting for DeepSeek-V4.1.
#include "models/deepseek41/model.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dfly_meta.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

namespace {

// What a card holds for a forward's row buffers and state whatever its layers (the prompt path halves its chunk until
// the buffers fit, so this is the floor a run needs, not what it spends).
constexpr uint64_t kSplitPromptFloor = 1ull << 30;

/// Device bytes of layer `il`'s window ring and (if kv-source) compressed caches + compressor state at `positions`.
uint64_t layer_cache_bytes(const Geometry& g, int il, int64_t positions, CacheFormat f) {
    uint64_t bytes = (uint64_t) kWindowSlots * (uint64_t) win_row_bytes(f);
    const int ratio = g.compress_ratio[(size_t) il];
    if (ratio == 0) return bytes;
    if (ctxp::owns_cache(il, ratio)) {
        const uint64_t rows = ctxp::cache_rows(positions, ratio);
        bytes += rows * (ctxp::latent_row_bytes(f) + ctxp::index_row_bytes(f));
        bytes += 2ull * (uint64_t) ratio * kLatent * 4 + compress_workspace_bytes();
    }
    return bytes;
}

/// Read-only replicated compressed KV + index-key bytes for kv-source layer `rep_il` at `positions` (no compressor state).
uint64_t replicated_cache_bytes(const Geometry& g, int rep_il, int64_t positions, CacheFormat f) {
    if (rep_il < 0 || rep_il >= g.n_layers) return 0;
    const int ratio = g.compress_ratio[(size_t) rep_il];
    if (ratio <= 0) return 0;
    return ctxp::cache_rows(positions, ratio) * (ctxp::latent_row_bytes(f) + ctxp::index_row_bytes(f));
}

}  // namespace

model::GpuCards DsModel::split_compute_gpus(const model::GpuCards& gpus) {
    if (gpus.mode != program::GpuMode::Split || gpus.cards.size() <= 2) return gpus;
    std::vector<ctxp::SplitCardInfo> info;
    info.reserve(gpus.cards.size());
    for (const model::GpuCards::Card& c : gpus.cards) {
        ctxp::SplitCardInfo s;
        s.mem_bytes = c.free > 0 ? c.free : c.info.vram;
        s.mem_gbps = c.info.mem_gbps;
        s.cc_major = c.info.cc_major;
        s.cc_minor = c.info.cc_minor;
        info.push_back(s);
    }
    const int nc = ctxp::split_compute_count(info, gpus.diag_same, gpus.diag_cut);
    if ((size_t) nc >= gpus.cards.size()) return gpus;
    model::GpuCards out = gpus;
    out.cards.resize((size_t) nc);
    if (out.given.size() >= (size_t) nc) {
        out.given.resize((size_t) nc);
        double sum = 0.0;
        for (double v : out.given) sum += v;
        if (sum > 0.0)
            for (double& v : out.given) v /= sum;
    }
    return out;
}

uint64_t DsModel::split_peer_overhead_bytes() const {
    const Geometry& g = pack_.geo;
    const int64_t cap = std::max<int64_t>(core::PeerExperts::capacity(), (int64_t) batch_rows() * std::max(g.n_used, 1));
    uint64_t oh = core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff_exp, cap);
    bool has_stq = false;
    uint64_t share_stride = 0;
    auto is_stq = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    for (const ExpertLayer& e : pack_.experts) {
        share_stride = std::max<uint64_t>(share_stride, staged_stride(e));
        if (is_stq(e.gu_type) || is_stq(e.d_type)) has_stq = true;
        for (int t : e.expert_gu_type)
            if (is_stq(t)) { has_stq = true; break; }
        if (!has_stq)
            for (int t : e.expert_d_type)
                if (is_stq(t)) { has_stq = true; break; }
    }
    if (has_stq) {
        const uint64_t stq_scr = (uint64_t) kernels::exl3_expert_scratch_bytes(cap, g.n_embd, g.n_ff_exp);
        const uint64_t nat_scr = (uint64_t) kernels::native_expert_scratch_bytes(cap, g.n_ff_exp);
        if (stq_scr > nat_scr) oh += stq_scr - nat_scr;
    } else if (prefillp::kMaxChunk > 0 && share_stride > 0) {
        prefill::PeerShare::Dims d;
        d.n_embd = g.n_embd;
        d.n_ff = g.n_ff_exp;
        d.group_bytes = (size_t) share_stride * (size_t) d.launch_experts;
        d.act_bytes = prefill::mmq::q8_bytes(prefillp::kMaxChunk, g.n_embd);
        d.max_tokens = prefillp::kMaxChunk;
        d.max_rows = (int64_t) prefillp::kMaxChunk * g.n_used;
        d.n_expert = g.n_expert;
        oh += prefill::PeerShare::peer_bytes(d);
    }
    return oh + (64ull << 20);   // CUDA context / allocator rounding slack per split tier on the shared peer
}

model::SplitSpec DsModel::build_split_spec(const model::GpuCards& c, const model::LoadRequest& req, int64_t want_ctx,
                                           const std::vector<uint64_t>& room, model::SplitSpec* mandatory_out,
                                           uint64_t* dsp_head_out, uint64_t* dsp_other_out,
                                           uint64_t* dsp_w_head_out, uint64_t* dsp_w_other_out,
                                           int* dsp_cache_cap_out) const {
    const Geometry& g = pack_.geo;
    const size_t nc = c.cards.size();
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t, router_stored_bf16(name, t));
        bytes += layer_cache_bytes(g, l, want_ctx, cache_format_);
        s.layer.push_back(bytes);
    }
    const uint64_t ws_bytes = ctxp::workspace_bytes(want_ctx, cache_format_);
    s.fixed.assign(nc, kSplitPromptFloor + ws_bytes);
    uint64_t global_bytes = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight" && name != "per_layer_token_embd.weight")
            global_bytes += tensor_dev_bytes(name, t, router_stored_bf16(name, t));
    if (nc > 0) s.fixed[nc - 1] += global_bytes;

    uint64_t dsp_head = 0, dsp_other = 0, dsp_w_head = 0, dsp_w_other = 0;
    int dsp_cache_cap = 0;
    const bool dfly_pinned_head = req.draft && !req.dfly_model.empty();
    if (dfly_pinned_head) {
        uint64_t dfb = 0;
        std::string derr;
        if (dfly_dir_weight_bytes(req.dfly_model, dfb, derr)) {
            dsp_w_head = dsp_w_other = dfb;
            dsp_head = dsp_other = dfb + kDrafterScratch;
            if (nc > 0) s.fixed[nc - 1] += dsp_head;
        } else {
            basalt::log::warn("basalt deepseek41", "the DFly2 drafter's bytes cannot be counted: %s", derr.c_str());
        }
    } else if (req.draft && !pack_.dspark.empty()) {
        int forced_card = -1;
        if (req.drafter_device >= 0) {
            for (size_t k = 0; k < nc; ++k)
                if (c.cards[k].device == req.drafter_device) {
                    forced_card = (int) k;
                    break;
                }
        }
        uint64_t layer_dense_sum = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) >= 0)
                layer_dense_sum += tensor_dev_bytes(name, t, router_stored_bf16(name, t));
        const bool draft_on_compute = req.drafter_device < 0 || forced_card >= 0;
        const size_t draft_idx = forced_card >= 0 ? (size_t) forced_card : (nc > 0 ? nc - 1 : 0);
        bool same_dev_draft = c.diag_same;
        for (size_t k = 0; !same_dev_draft && draft_on_compute && k < nc; ++k)
            if (k != draft_idx && c.cards[k].device == c.cards[draft_idx].device) same_dev_draft = true;
        const uint64_t est_card_dense =
            (same_dev_draft ? layer_dense_sum : (nc > 0 ? layer_dense_sum / nc : 0)) +
            (nc > 0 && (same_dev_draft || draft_idx == nc - 1) ? global_bytes : 0);
        const uint64_t card_room = draft_idx < room.size() ? room[draft_idx] : 0;
        const uint64_t reserve_b = tiers_.vram_reserve_mib > 0 ? ((uint64_t) tiers_.vram_reserve_mib << 20) : 0;
        const uint64_t est_deduct = est_card_dense + reserve_b;
        const uint64_t avail_after_dense = card_room > est_deduct ? card_room - est_deduct : 0;
        uint64_t stage_full_exp = 0;
        if (draft_on_compute && nc > 0 && !pack_.experts.empty() && g.n_layers > 0) {
            const int head_layers =
                nc >= 3 ? std::max(1, (g.n_layers - 4) / (int) nc) : std::max(1, g.n_layers / (int) nc);
            const int lo = same_dev_draft ? 0 : (draft_idx == nc - 1 ? std::max(0, g.n_layers - head_layers) : 0);
            const int hi =
                same_dev_draft ? g.n_layers
                               : (draft_idx == nc - 1 ? g.n_layers : std::min(g.n_layers, g.n_layers / (int) nc));
            for (int l = lo; l < hi && (size_t) l < pack_.experts.size(); ++l)
                stage_full_exp += pack_.experts[(size_t) l].total_bytes(g.n_expert);
        }
        uint64_t wh = 0, th = 0, wo = 0, to = 0;
        std::string derr;
        if (dspark_vram_bytes(pack_, req.draft_experts, std::max(req.sessions, 1), avail_after_dense,
                              wh, th, wo, to, derr, stage_full_exp, &dsp_cache_cap)) {
            dsp_w_head = wh;
            dsp_w_other = wo;
            dsp_head = th;
            dsp_other = to;
            if (forced_card >= 0) {
                const bool is_head = (size_t) forced_card == nc - 1;
                s.fixed[(size_t) forced_card] += is_head ? dsp_head : dsp_other;
            } else if (req.drafter_device < 0 && nc > 0) {
                s.fixed[nc - 1] += dsp_head;
            }
        } else {
            basalt::log::warn("basalt deepseek41", "the drafter's bytes cannot be counted: %s", derr.c_str());
        }
    }
    s.room = room;
    if (dsp_head_out) *dsp_head_out = dsp_head;
    if (dsp_other_out) *dsp_other_out = dsp_other;
    if (dsp_w_head_out) *dsp_w_head_out = dsp_w_head;
    if (dsp_w_other_out) *dsp_w_other_out = dsp_w_other;
    if (dsp_cache_cap_out) *dsp_cache_cap_out = dsp_cache_cap;
    if (mandatory_out) *mandatory_out = s;

    // For 3+ compute stages on a 40-layer pack, include an estimated L20 replica cost on the head stage when
    // computing the initial weighted split cut so `model::split_cut` accounts for it cleanly.
    if (nc >= 3 && g.n_layers > 20 && g.compress_ratio[20] == 1)
        s.fixed[nc - 1] += replicated_cache_bytes(g, 20, want_ctx, cache_format_);

    // Weight each routed-expert layer by its share of leftover expert VRAM for automatic cuts so head + drafter
    // fixed bytes do not starve the head stage of layers.
    uint64_t base_total = 0;
    for (uint64_t fx : s.fixed) base_total += fx;
    int n_moe = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        base_total += s.layer[(size_t) l];
        if ((size_t) l < pack_.experts.size() && pack_.experts[(size_t) l].blob_bytes > 0) ++n_moe;
    }
    bool all_distinct = nc >= 2 && !c.diag_same;
    for (size_t a = 0; all_distinct && a < nc; ++a)
        for (size_t b = a + 1; b < nc; ++b)
            if (c.cards[a].device == c.cards[b].device) all_distinct = false;
    uint64_t room_total = 0;
    for (uint64_t r : room) room_total += r;
    if (c.diag_cut <= 0 && all_distinct && n_moe > 0 && room_total > base_total) {
        const uint64_t per_moe = (room_total - base_total) * 3 / 4 / (uint64_t) n_moe;
        for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
            const uint64_t full_e = pack_.experts[(size_t) l].total_bytes(g.n_expert);
            if (full_e > 0) s.layer[(size_t) l] += std::min(per_moe, full_e);
        }
    }
    return s;
}

DsModel::SplitPlanOutcome DsModel::plan_split_layout(const model::GpuCards& compute_gpus, const model::LoadRequest& req,
                                                     int64_t want_ctx, const std::vector<uint64_t>& room,
                                                     const std::vector<int>& devices,
                                                     const model::SplitCut* precomputed) const {
    SplitPlanOutcome out;
    const Geometry& g = pack_.geo;
    const int nc = (int) devices.size();
    if (nc < 2 || nc > kMaxSplitCards) {
        out.error = "gpu-mode split: unsupported compute card count " + std::to_string(nc);
        return out;
    }
    if (nc > 2 && req.draft && !req.dfly_model.empty()) {
        out.error = "--dfly-model is not supported with 3+ split compute cards (L20..27 window rings and indexer selections are not on the head card)";
        return out;
    }
    model::SplitSpec mandatory;
    int dsp_cache_cap = 0;
    model::SplitSpec cut_spec = build_split_spec(compute_gpus, req, want_ctx, room, &mandatory,
                                                 &out.dsp_head, &out.dsp_other,
                                                 &out.dsp_weights_head, &out.dsp_weights_other,
                                                 &dsp_cache_cap);
    model::SplitCut cut;
    if (precomputed) {
        cut = *precomputed;
    } else {
        if (compute_gpus.diag_same)
            cut_spec.room.assign((size_t) nc, std::numeric_limits<uint64_t>::max());
        cut = model::split_cut(compute_gpus, cut_spec);
        if (!cut.error.empty()) {
            out.error = cut.error;
            return out;
        }
    }
    const bool allow_l20_rep = nc >= 3 && g.n_layers > 20 && g.compress_ratio[20] == 1;
    const auto count_for = [&](const std::vector<int>& first, std::vector<uint64_t>& need) {
        need.assign((size_t) nc, 0);
        for (int k = 0; k < nc; ++k) {
            need[(size_t) k] = (size_t) k < mandatory.fixed.size() ? mandatory.fixed[(size_t) k] : 0;
            const int lo = first[(size_t) k];
            const int hi = k + 1 < nc ? first[(size_t) k + 1] : g.n_layers;
            for (int l = lo; l < hi; ++l) need[(size_t) k] += mandatory.layer[(size_t) l];
            const int rep = ctxp::replicated_kv_source(lo, hi);
            if (rep >= 0) need[(size_t) k] += replicated_cache_bytes(g, rep, want_ctx, cache_format_);
        }
    };
    bool same_dev = compute_gpus.diag_same;
    for (int a = 0; !same_dev && a < nc; ++a)
        for (int b = a + 1; b < nc; ++b)
            if (devices[(size_t) a] == devices[(size_t) b]) same_dev = true;
    const auto fits_for = [&](const std::vector<int>& first) {
        std::vector<uint64_t> need;
        count_for(first, need);
        if (same_dev) {
            uint64_t sum = 0;
            for (uint64_t v : need) sum += v;
            return room.empty() || sum <= room[0];
        }
        for (int k = 0; k < nc; ++k)
            if ((size_t) k < room.size() && need[(size_t) k] > room[(size_t) k]) return false;
        return true;
    };

    ctxp::SplitStageBalance stage_balance;
    if (nc >= 3 && !same_dev && compute_gpus.diag_cut <= 0 && compute_gpus.given.empty()) {
        stage_balance.active = true;
        stage_balance.extra_layers[nc - 1] += ctxp::kHeadStageLayerWeight;
        int expected_draft_card = nc - 1;
        if (req.drafter_device >= 0) {
            expected_draft_card = -1;
            for (int k = 0; k < nc; ++k)
                if (devices[(size_t) k] == req.drafter_device) {
                    expected_draft_card = k;
                    break;
                }
        }
        const bool has_draft = req.draft && (!pack_.dspark.empty() || !req.dfly_model.empty());
        if (has_draft && expected_draft_card >= 0) {
            const bool is_dspark = !pack_.dspark.empty() && req.dfly_model.empty();
            stage_balance.extra_layers[expected_draft_card] +=
                is_dspark ? ctxp::dspark_stage_layer_weight(dsp_cache_cap, kDsparkExperts)
                          : ctxp::kDsparkStageLayerWeight;
        }
        if ((int) compute_gpus.cards.size() >= nc) {
            for (int k = 0; k < nc; ++k) stage_balance.bw[k] = compute_gpus.cards[(size_t) k].info.mem_gbps;
        }
    }

    std::vector<int> snapped;
    const bool snapped_ok = ctxp::snap_split_cuts(
        g.n_layers, nc, cut.first, fits_for, snapped, allow_l20_rep,
        stage_balance.active ? &stage_balance : nullptr);
    if (snapped.empty()) {
        out.error = "gpu-mode split: " + std::to_string(g.n_layers) + " layers leave no valid cut for " +
                    std::to_string(nc) + " compute cards";
        return out;
    }
    std::vector<uint64_t> need;
    count_for(snapped, need);
    if (!snapped_ok) {
        for (int k = 0; k < nc; ++k)
            if ((size_t) k < room.size() && need[(size_t) k] > room[(size_t) k]) {
                out.error = "gpu-mode split: no cut between the cache layers fits all cards: before layer " +
                            std::to_string(snapped[1]) + ", card " + std::to_string(k) + " holds " +
                            model::gib(need[(size_t) k]) + " and has only " + model::gib(room[(size_t) k]);
                return out;
            }
    }

    // Choose the drafter card.
    const bool dfly_pinned_head = req.draft && !req.dfly_model.empty();
    int forced_card = -1;
    if (dfly_pinned_head) {
        forced_card = nc - 1;
    } else if (req.drafter_device >= 0) {
        for (int k = 0; k < nc; ++k)
            if (devices[(size_t) k] == req.drafter_device) {
                forced_card = k;
                break;
            }
        if (forced_card < 0) out.forced_other_dev = true;
    }
    std::vector<uint64_t> base_no_drafter = need;
    if (!out.forced_other_dev && out.dsp_head > 0) {
        const int counted_on = forced_card >= 0 ? forced_card : (nc - 1);
        const uint64_t sub = counted_on == nc - 1 ? out.dsp_head : out.dsp_other;
        if (base_no_drafter[(size_t) counted_on] > sub) base_no_drafter[(size_t) counted_on] -= sub;
    }
    std::vector<uint64_t> layer_avg_blob((size_t) g.n_layers, 0);
    for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        layer_avg_blob[(size_t) l] =
            el.has_per_expert() ? (el.total_bytes(g.n_expert) / (uint64_t) el.expert_bytes.size()) : el.blob_bytes;
    }
    std::vector<uint64_t> expert_slot_bytes;
    ctxp::mean_expert_slot_bytes_n(layer_avg_blob, snapped, expert_slot_bytes);
    std::vector<int> stage_layers((size_t) nc, 0);
    for (int k = 0; k < nc; ++k) stage_layers[(size_t) k] = (k + 1 < nc ? snapped[(size_t) k + 1] : g.n_layers) - snapped[(size_t) k];
    std::vector<uint64_t> room_v((size_t) nc, 0);
    for (int k = 0; k < nc && (size_t) k < room.size(); ++k) room_v[(size_t) k] = room[(size_t) k];

    if (forced_card >= 0)
        out.drafter_card = forced_card;
    else if (out.forced_other_dev)
        out.drafter_card = nc - 1;
    else
        out.drafter_card = ctxp::choose_drafter_card_n(nc, room_v.data(), base_no_drafter.data(),
                                                       expert_slot_bytes.data(), stage_layers.data(),
                                                       out.dsp_head, out.dsp_other, same_dev,
                                                       (uint64_t) std::max(g.n_used, 1), (uint64_t) g.n_expert);
    out.need = base_no_drafter;
    if (!out.forced_other_dev && out.dsp_head > 0)
        out.need[(size_t) out.drafter_card] += (out.drafter_card == nc - 1 ? out.dsp_head : out.dsp_other);
    out.first = snapped;
    out.rep_kv.assign((size_t) nc, -1);
    for (int k = 0; k < nc; ++k) {
        const int lo = snapped[(size_t) k];
        const int hi = k + 1 < nc ? snapped[(size_t) k + 1] : g.n_layers;
        out.rep_kv[(size_t) k] = ctxp::replicated_kv_source(lo, hi);
    }
    return out;
}

model::SplitSpec DsModel::split_spec(const model::GpuCards& c) const {
    const int64_t want = req_ && req_->max_context > 0 ? req_->max_context : ctxp_default();
    split_room_.clear();
    for (const model::GpuCards::Card& card : c.cards) {
        core::OnDevice here(card.device);
        size_t free_b = 0, total_b = 0;
        const uint64_t r = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
        split_room_.push_back(r);
    }
    model::LoadRequest empty_req;
    const model::LoadRequest& rq = req_ ? *req_ : empty_req;
    return build_split_spec(c, rq, want, split_room_, &split_spec_, &split_dsp_head_, &split_dsp_other_);
}

bool DsModel::scan_exact_bf16_routers(int fd, std::string& err) {
    router_bf16_.clear();
    if (fd < 0) return true;
    for (const auto& [name, t] : pack_.tensors) {
        if (t.type == 0 && is_router_weight(name)) {
            bool exact = false;
            if (!f32_range_is_bf16(fd, t.offset, t.bytes, exact, err)) {
                err = name + ": " + err;
                return false;
            }
            if (exact) router_bf16_.insert(name);
        }
    }
    return true;
}

std::vector<int> DsModel::card_cache_ratios(int card) const {
    const Geometry& g = pack_.geo;
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (card_has_kv(card, il)) ratios.push_back(g.compress_ratio[(size_t) il]);
    return ratios;
}

uint64_t DsModel::context_bytes() const {
    std::vector<int> ratios;
    for (int il = 0; il < pack_.geo.n_layers; ++il)
        if (ctxp::owns_cache(il, pack_.geo.compress_ratio[(size_t) il]))
            ratios.push_back(pack_.geo.compress_ratio[(size_t) il]);
    return ctxp::context_bytes(context(), ratios, cache_format_);
}

uint64_t DsModel::context_bytes(int card) const {
    return ctxp::context_bytes(context(), card_cache_ratios(card), cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed) const {
    std::vector<int> ratios;
    for (int il = 0; il < pack_.geo.n_layers; ++il)
        if (ctxp::owns_cache(il, pack_.geo.compress_ratio[(size_t) il]))
            ratios.push_back(pack_.geo.compress_ratio[(size_t) il]);
    return prefillp::keep_positions(backed, ratios, cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed, int card) const {
    return prefillp::keep_positions(backed, card_cache_ratios(card), cache_format_);
}

int64_t DsModel::rewind_keep_positions(int64_t backed, int64_t min_keep, int card) const {
    return prefillp::rewind_keep_positions(backed, min_keep, card_cache_ratios(card), cache_format_);
}

bool DsModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    const int nc = (int) devices.size();
    const int64_t want = req_ && req_->max_context > 0 ? req_->max_context : ctxp_default();
    model::LoadRequest empty_req;
    const model::LoadRequest& rq = req_ ? *req_ : empty_req;
    const model::GpuCards compute_gpus = split_compute_gpus(gpus_);
    const SplitPlanOutcome plan = plan_split_layout(compute_gpus, rq, want, split_room_, devices, &cut);
    if (!plan.error.empty()) {
        err = plan.error;
        return false;
    }
    if (plan.first != cut.first) {
        std::string from_s, to_s;
        for (size_t k = 1; k < cut.first.size(); ++k) from_s += (k > 1 ? "," : "") + std::to_string(cut.first[k]);
        for (size_t k = 1; k < plan.first.size(); ++k) to_s += (k > 1 ? "," : "") + std::to_string(plan.first[k]);
        basalt::log::info("basalt deepseek41",
                          "layer split: cut moved from layer %s to %s (cache/index boundaries)",
                          from_s.c_str(), to_s.c_str());
    }
    nc_ = nc;
    split_cuts_.fill(0);
    card_devs_.fill(-1);
    rep_kv_layer_.fill(-1);
    tier_lo_.fill(0);
    tier_n_.fill(0);
    for (int k = 0; k < nc; ++k) {
        const int lo = plan.first[(size_t) k];
        const int hi = k + 1 < nc ? plan.first[(size_t) k + 1] : g.n_layers;
        split_cuts_[(size_t) k] = lo;
        card_devs_[(size_t) k] = devices[(size_t) k];
        rep_kv_layer_[(size_t) k] = plan.rep_kv[(size_t) k];
        tier_lo_[(size_t) k] = lo;
        tier_n_[(size_t) k] = hi - lo;
    }
    split_cuts_[(size_t) nc] = g.n_layers;
    drafter_card_ = plan.drafter_card;
    split_dsp_head_ = plan.dsp_head;
    split_dsp_other_ = plan.dsp_other;
    split_need_ = plan.need;

    std::string desc;
    for (int k = 0; k < nc; ++k) {
        if (k > 0) desc += ", ";
        desc += std::to_string(tier_lo_[(size_t) k]) + ".." + std::to_string(tier_lo_[(size_t) k] + tier_n_[(size_t) k] - 1);
        if (k == nc - 1) desc += " with the head";
        desc += " on CUDA" + std::to_string(card_devs_[(size_t) k]);
        if (rep_kv_layer_[(size_t) k] >= 0)
            desc += " (L" + std::to_string(rep_kv_layer_[(size_t) k]) + " KV replica)";
    }
    if (gpus_.cards.size() > (size_t) nc) {
        for (size_t i = (size_t) nc; i < gpus_.cards.size(); ++i)
            desc += (i == (size_t) nc ? ", peer expert store on CUDA" : ", CUDA") +
                    std::to_string(gpus_.cards[i].device);
    }
    basalt::log::info("basalt deepseek41", "layer split (%d stages): layers %s", nc_, desc.c_str());
    if (split_dsp_head_ > 0)
        basalt::log::info("basalt deepseek41", "drafter card %d (%.2f GiB beside it)", drafter_card_,
                          (double) (drafter_card_ == head_card() ? split_dsp_head_ : split_dsp_other_) /
                              (1024.0 * 1024.0 * 1024.0));
    return true;
}

std::string DsModel::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    const bool is_head = (int) card == head_card();
    const bool is_draft = split_dsp_head_ > 0 && (int) card == drafter_card_;
    std::string tail;
    if (is_head && is_draft) tail = ", head and drafter";
    else if (is_head) tail = ", head";
    else if (is_draft) tail = ", drafter";
    if (rep_kv_layer_[card] >= 0) tail += ", L" + std::to_string(rep_kv_layer_[card]) + " KV replica";
    return "with their experts and caches (" + model::gib(split_need_[card]) + ")" + tail;
}

std::string DsModel::gpu_report(int card) const {
    if (card < 0) return {};
    if (nc_ > 1) {
        if (card >= nc_) {
            const size_t pidx = (size_t) (card - nc_);
            int64_t slots = 0;
            uint64_t bytes = 0;
            for (int c = 0; c < nc_; ++c) {
                const core::ExpertTier* t = shared_tier_[(size_t) c].tier.get();
                if (!t || pidx >= t->peers().size() || !t->peers()[pidx]) continue;
                slots += t->peers()[pidx]->cache().slots();
                bytes += (uint64_t) t->peers()[pidx]->cache().mapped_bytes();
            }
            if (slots == 0) return {};
            return "peer: " + std::to_string(slots) + " experts (" + model::gib(bytes) + ")";
        }
        const int lo = split_at(card);
        const int hi = split_end(card) - 1;
        const std::string part = split_part((size_t) card);
        return "layers " + std::to_string(lo) + "-" + std::to_string(hi) + (part.empty() ? "" : ", " + part);
    }
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

}  // namespace basalt::models::deepseek41
