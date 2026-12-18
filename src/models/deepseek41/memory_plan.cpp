// src/models/deepseek41/memory_plan.cpp - the dry run of a DeepSeek V4.1 start (memory_plan.hpp): plan()'s dense tensors from
// the pack's table, the context check against what they leave, the session's staging and the expert tier's placement
// (model::plan_tier) from the tier's own spec and reserve.
#include "models/deepseek41/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dfly_meta.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace basalt::models::deepseek41 {

namespace {

constexpr uint64_t kPlanSplitPromptFloor = 1ull << 30;

uint64_t plan_layer_cache_bytes(const Geometry& g, int il, int64_t positions, CacheFormat f) {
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

}  // namespace

void DsModel::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer &&
        req.gpus.mode != program::GpuMode::Split) {
        p.reason = "deepseek41: the dry run covers one card, gpu-mode peer and gpu-mode split";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) {
        r.ok = !req.paths.empty() && open_pack(req.paths.front(), r.pack, r.err);
        if (req.paths.empty()) r.err = "no model path";
    });
    if (!read.ok) {
        p.reason = "deepseek41: " + read.err;
        return;
    }
    DsModel m;
    m.pack_ = read.pack;
    std::string err;
    const Geometry& g = m.pack_.geo;
    CacheFormat fmt = CacheFormat::Fp8;
    if (!ask.kv.empty() && !ctxp::cache_format(ask.kv, fmt)) {
        p.reason = "deepseek41: --kv " + ask.kv + ": fp8 or fp16";
        return;
    }
    m.cache_format_ = fmt;
    m.tiers_ = req;
    m.path_ = req.paths.front();
    m.gpus_ = req.gpus;
    m.tier_lo_ = {0, 0};
    m.tier_n_ = {g.n_layers, g.n_layers};
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kDeepseek41Reserve.mib, 0);
    m.tiers_.vram_reserve_mib = reserve.mib;
    const int64_t want = ask.context > 0 ? ask.context : ctxp_default();
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length > 0 ? g.context_length : ctxp::kLegacyContext;
    p.experts_total = (int64_t) g.n_layers * g.n_expert;
    for (const ExpertLayer& e : m.pack_.experts) p.experts_total_bytes += e.total_bytes(g.n_expert);
    p.host.available = ask.host_available;
    if (m.pack_.engram.present) {
        if (req.ple_io == "ram") {
            p.host.ple = m.pack_.engram.rows * (uint64_t) m.pack_.engram.row_bytes;
        } else {
            const uint64_t rows = (uint64_t) (req.ple_row_cache / 8u) * 8ull;   // 8-way RowCache capacity
            p.host.ple = rows * ((uint64_t) m.pack_.engram.row_bytes + 8ull);   // lazy blocks + 8B index entry
        }
        p.host.ple_mode = req.ple_io.empty() ? "direct" : req.ple_io;
    }

    if (req.gpus.mode == program::GpuMode::Split) {
        if (ask.cards.size() < 2) {
            p.why = "deepseek41: gpu-mode split needs two or more cards";
            return;
        }
        if (req.gpus.diag_same && ask.cards.size() > 2) {
            p.why = "deepseek41: --diag-gpu-same takes two cards";
            return;
        }
        model::GpuCards split_gpus = DsModel::split_compute_gpus(req.gpus);
        for (size_t c = 0; c < 2 && c < split_gpus.cards.size(); ++c) split_gpus.cards[c].free = ask.cards[c].free;

        // Build the same mandatory + expert-weighted SplitSpec as DsModel::split_spec().
        model::SplitSpec mandatory;
        for (int l = 0; l < g.n_layers; ++l) {
            uint64_t bytes = 0;
            for (const auto& [name, t] : m.pack_.tensors)
                if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t);
            bytes += plan_layer_cache_bytes(g, l, want, fmt);
            mandatory.layer.push_back(bytes);
        }
        uint64_t head_side = 0, card0_side = 0;
        for (const auto& [name, t] : m.pack_.tensors)
            if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight" && name != "per_layer_token_embd.weight")
                head_side += tensor_dev_bytes(name, t);
        const uint64_t ws_bytes = ctxp::workspace_bytes(want);
        uint64_t dsp_head = 0, dsp_card0 = 0, dsp_weights_head = 0, dsp_weights_card0 = 0;
        const bool dfly_pinned_head = req.draft && !req.dfly_model.empty();
        if (dfly_pinned_head) {
            uint64_t dfb = 0;
            std::string derr;
            if (dfly_dir_weight_bytes(req.dfly_model, dfb, derr)) {
                dsp_weights_head = dsp_weights_card0 = dfb;
                dsp_head = dsp_card0 = dfb + kDrafterScratch;
                head_side += dsp_head;
            }
        } else if (req.draft && !m.pack_.dspark.empty()) {
            uint64_t dsp = 0;
            std::string derr;
            if (dspark_weight_bytes(m.pack_, req.draft_experts, req.profile_dir, dsp, derr)) {
                const TensorRef* ow = m.pack_.find("output.weight");
                dsp_weights_head = dsp;
                dsp_weights_card0 = dsp + (ow ? ow->bytes : 0);
                dsp_head = dsp_weights_head + kDrafterScratch;
                dsp_card0 = dsp_weights_card0 + kDrafterScratch;
                if (req.drafter_device >= 0 && req.drafter_device == ask.cards[0].device &&
                    req.drafter_device != ask.cards[1].device) {
                    card0_side += dsp_card0;
                } else if (req.drafter_device < 0 || req.drafter_device == ask.cards[1].device) {
                    head_side += dsp_head;
                }
            }
        }
        mandatory.fixed = {kPlanSplitPromptFloor + ws_bytes + card0_side, kPlanSplitPromptFloor + ws_bytes + head_side};
        const uint64_t room_arr[2] = {ask.cards[0].free, ask.cards[1].free};
        mandatory.room = req.gpus.diag_same
                             ? std::vector<uint64_t>{std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max()}
                             : std::vector<uint64_t>{room_arr[0], room_arr[1]};
        model::SplitSpec cut_spec = mandatory;
        uint64_t base_total = cut_spec.fixed[0] + cut_spec.fixed[1];
        int n_moe = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            base_total += cut_spec.layer[(size_t) l];
            if ((size_t) l < m.pack_.experts.size() && m.pack_.experts[(size_t) l].blob_bytes > 0) ++n_moe;
        }
        const uint64_t room_total = room_arr[0] + room_arr[1];
        if (!req.gpus.diag_same && req.gpus.diag_cut <= 0 && ask.cards[0].device != ask.cards[1].device && n_moe > 0 &&
            room_total > base_total) {
            const uint64_t per_moe = (room_total - base_total) * 3 / 4 / (uint64_t) n_moe;
            for (int l = 0; l < g.n_layers && (size_t) l < m.pack_.experts.size(); ++l) {
                const uint64_t full_e = m.pack_.experts[(size_t) l].total_bytes(g.n_expert);
                if (full_e > 0) cut_spec.layer[(size_t) l] += std::min(per_moe, full_e);
            }
        }
        const model::SplitCut cut = model::split_cut(split_gpus, cut_spec);
        if (!cut.error.empty()) {
            p.why = "deepseek41: " + cut.error;
            return;
        }
        const std::vector<int> valid_cuts = ctxp::split_cuts(g.n_layers);
        if (valid_cuts.empty()) {
            p.why = "deepseek41: gpu-mode split: " + std::to_string(g.n_layers) + " layers leave no cut between the cache layers";
            return;
        }
        const int wanted = cut.first[1];
        const auto count_at = [&](int at, uint64_t need[2]) {
            need[0] = mandatory.fixed[0];
            need[1] = mandatory.fixed[1];
            for (int l = 0; l < g.n_layers; ++l) need[l >= at] += mandatory.layer[(size_t) l];
        };
        const bool same_dev = req.gpus.diag_same || ask.cards[0].device == ask.cards[1].device;
        const auto fits_room = [&](const uint64_t need[2]) {
            if (same_dev) return need[0] + need[1] <= room_arr[0];
            return need[0] <= room_arr[0] && need[1] <= room_arr[1];
        };
        int cut_l = wanted;
        uint64_t need[2] = {0, 0};
        if (std::find(valid_cuts.begin(), valid_cuts.end(), wanted) == valid_cuts.end()) {
            std::vector<int> order = valid_cuts;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const int da = std::abs(a - wanted), db = std::abs(b - wanted);
                return da != db ? da < db : a < b;
            });
            bool found = false;
            for (int at : order) {
                count_at(at, need);
                if (fits_room(need)) {
                    cut_l = at;
                    found = true;
                    break;
                }
            }
            if (!found) {
                cut_l = order.front();
                count_at(cut_l, need);
                for (int c = 0; c < 2; ++c)
                    if (need[c] > room_arr[c]) {
                        p.why = "deepseek41: gpu-mode split: no cut between the cache layers fits both cards: before layer " +
                                std::to_string(cut_l) + ", card " + std::to_string(c) + " holds " + model::gib(need[c]) +
                                " and has only " + model::gib(room_arr[c]);
                        return;
                    }
            }
        }
        count_at(cut_l, need);
        const bool forced_card0 = !dfly_pinned_head && req.drafter_device >= 0 &&
                                  req.drafter_device == ask.cards[0].device && req.drafter_device != ask.cards[1].device;
        const bool forced_card1 = dfly_pinned_head || (req.drafter_device >= 0 && req.drafter_device == ask.cards[1].device);
        const bool forced_other = !dfly_pinned_head && req.drafter_device >= 0 && !forced_card0 && !forced_card1;
        const uint64_t base_no_drafter[2] = {
            forced_card0 && need[0] > dsp_card0 ? need[0] - dsp_card0 : need[0],
            (!forced_card0 && !forced_other && need[1] > dsp_head) ? need[1] - dsp_head : need[1],
        };
        std::vector<uint64_t> layer_avg_blob((size_t) g.n_layers, 0);
        for (int l = 0; l < g.n_layers && (size_t) l < m.pack_.experts.size(); ++l) {
            const ExpertLayer& el = m.pack_.experts[(size_t) l];
            layer_avg_blob[(size_t) l] =
                el.has_per_expert() ? (el.total_bytes(g.n_expert) / (uint64_t) el.expert_bytes.size()) : el.blob_bytes;
        }
        uint64_t expert_slot_bytes[2] = {0, 0};
        ctxp::mean_expert_slot_bytes(layer_avg_blob, cut_l, expert_slot_bytes);
        int drafter_card = 1;
        if (forced_card0) drafter_card = 0;
        else if (forced_card1 || forced_other) drafter_card = 1;
        else drafter_card = ctxp::choose_drafter_card(room_arr, base_no_drafter, expert_slot_bytes, dsp_head, dsp_card0,
                                                      same_dev, (uint64_t) std::max(g.n_used, 1), (uint64_t) g.n_expert);

        m.device_ = ask.cards[0].device;
        m.second_ = ask.cards[1].device;
        m.cut_ = cut_l;
        m.drafter_card_ = drafter_card;
        m.tier_lo_ = {0, cut_l};
        m.tier_n_ = {cut_l, g.n_layers - cut_l};
        m.ctx_ = want;
        const size_t np = ask.cards.size() > 2 ? ask.cards.size() - 2 : 0;
        m.split_peer_free_.clear();
        for (size_t j = 0; j < np; ++j) {
            uint64_t pf = ask.cards[2 + j].free;
            if (forced_other && req.drafter_device == ask.cards[2 + j].device && dsp_weights_card0 > 0)
                pf = pf > dsp_weights_card0 ? pf - dsp_weights_card0 : 0;
            m.split_peer_free_.push_back(pf);
        }

        model::CardMemory cm[2];
        for (int c = 0; c < 2; ++c) {
            cm[c].device = ask.cards[(size_t) c].device;
            cm[c].visible = ask.cards[(size_t) c].visible;
            cm[c].role = c == 0 ? "main" : "split";
            cm[c].free = ask.cards[(size_t) c].free;
            cm[c].total = ask.cards[(size_t) c].total;
            cm[c].reserve = (uint64_t) reserve.mib << 20;
        }
        for (const auto& [name, t] : m.pack_.tensors) {
            const uint64_t b = core::cuda_malloc_bytes(tensor_dev_bytes(name, t));
            if (b == 0) continue;
            const int tl = model::pack_json::tensor_layer(name);
            cm[tl >= 0 ? m.card_of(tl) : m.head_card()].weights += b;
        }
        for (int c = 0; c < 2; ++c) {
            std::vector<int> ratios;
            for (int il = 0; il < g.n_layers; ++il)
                if (m.card_of(il) == c && ctxp::owns_cache(il, g.compress_ratio[(size_t) il]))
                    ratios.push_back(g.compress_ratio[(size_t) il]);
            const uint64_t weights_w = same_dev ? cm[0].weights + cm[1].weights : cm[c].weights;
            const uint64_t free_w = cm[c].free > weights_w ? cm[c].free - weights_w : 0;
            const ctxp::Plan cp = ctxp::plan_context(want, g.context_length, free_w, ratios, fmt);
            if (p.why.empty()) {
                if (weights_w > cm[c].free)
                    p.why = "deepseek41: card " + std::to_string(c) + ": out of device memory for " +
                            std::to_string(weights_w >> 20) + " MiB of weights, " + std::to_string(cm[c].free >> 20) + " MiB are free";
                else if (!cp.error.empty())
                    p.why = "deepseek41: card " + std::to_string(c) + ": " + cp.error;
            }
            cm[c].kv = ctxp::context_bytes(0, ratios, fmt);
            cm[c].kv_full = ctxp::context_bytes(want, ratios, fmt);
            cm[c].kv_per_token = (ctxp::context_bytes(want + 1024, ratios, fmt) - cm[c].kv_full) / 1024;
            cm[c].workspace = m.session_bytes();
        }
        if (!forced_other && dsp_weights_head > 0) {
            cm[drafter_card].weights += (drafter_card == 0 ? dsp_weights_card0 : dsp_weights_head);
        }

        // KV floor across both split cards
        model::TierAsk ta[2];
        if (p.why.empty()) {
            std::vector<model::KvFloorAt> fk;
            const uint64_t prompt_keep =
                prefillp::chunk_bytes(m.prompt_dims(), prefillp::kGridChunk, prefillp::kGridChunk) + prefillp::kMargin;
            for (int c = 0; c < 2; ++c) {
                const uint64_t weights_now = same_dev ? cm[0].weights + cm[1].weights : cm[c].weights;
                const uint64_t free_now = cm[c].free > weights_now ? cm[c].free - weights_now : 0;
                const uint64_t keep = cm[c].reserve + prompt_keep;
                const uint64_t slots = (uint64_t) (std::max(req.sessions, 1) - 1) * m.slot_buffer_bytes(c);
                fk.push_back({m.kv_floor_shape(c), free_now > cm[c].kv ? free_now - cm[c].kv : 0,
                              free_now > keep ? free_now - keep : 0, slots, cm[c].kv});
            }
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, fk, laid);
            for (int c = 0; c < 2; ++c) model::lay_kv_floor(cm[c], laid[(size_t) c], &ta[c]);
        }

        const uint64_t per_tier_oh = np > 0 ? m.split_peer_overhead_bytes() : 0;
        std::vector<model::CardMemory> peer_cm(np);
        for (size_t j = 0; j < np; ++j) {
            peer_cm[j].device = ask.cards[2 + j].device;
            peer_cm[j].visible = ask.cards[2 + j].visible;
            peer_cm[j].role = "peer";
            peer_cm[j].free = ask.cards[2 + j].free;
            peer_cm[j].total = ask.cards[2 + j].total;
            peer_cm[j].runtime = 2 * per_tier_oh;
            if (forced_other && req.drafter_device == peer_cm[j].device && dsp_weights_card0 > 0)
                peer_cm[j].weights += dsp_weights_card0;
        }

        platform::HostMemory hm;
        const uint64_t host_avail_0 = platform::host_available_memory(hm) ? hm.pinnable : ask.host_available;
        const uint64_t host_total_all = std::min(platform::total_physical_memory(), hm.cgroup_limit);
        const uint64_t ram_res = platform::ram_reserve();
        uint64_t host_planned = 0;
        const auto cap_peer_slots = [](const model::TierAsk& t, int peer_homes) {
            const model::TierFit base_f = model::plan_tier(t);
            const uint64_t ram_places_raw = base_f.one_each_ram > 0
                                                ? core::ram_tier_room(t.host_available, t.ram_reserve, true) / base_f.one_each_ram
                                                : 0;
            int ram_slots_c =
                (int) std::min<uint64_t>(ram_places_raw > 0 ? ram_places_raw - 1 : 0, (uint64_t) t.n_expert);
            if (t.resident_budget > 0 && base_f.one_each_ram > 0)
                ram_slots_c = std::min(
                    ram_slots_c, (int) std::min<uint64_t>(t.resident_budget / base_f.one_each_ram, (uint64_t) t.n_expert));
            const uint64_t whole =
                core::ram_tier_room(t.host_total > t.host_buffers ? t.host_total - t.host_buffers : 0, t.ram_reserve, true);
            const uint64_t cap_pl = base_f.one_each_ram > 0 ? whole / base_f.one_each_ram : 0;
            const int ram_cap_c =
                t.resident_budget > 0 ? -1 : (int) std::min<uint64_t>(cap_pl > 0 ? cap_pl - 1 : 0, 1u << 20);
            const int copies_c = (int) std::min<int64_t>(
                core::policy::slots_beside(t.free + core::policy::kv_floor_credit(t.kv_floor, t.kv_floor_one_conv, t.caches,
                                                                                  t.copies, t.modules),
                                           t.copies + t.vram_floor, base_f.one_each, t.n_expert),
                t.cap >= 0 ? t.cap : (int64_t) t.n_expert);
            return core::policy::cap_peer_to_overflow(t.n_expert, base_f.room, copies_c, peer_homes, ram_slots_c, ram_cap_c);
        };

        for (int c = 0; c < 2; ++c) {
            const core::ExpertTierSpec spec = m.tier_spec(c, /*for_plan=*/true);
            const core::ExpertTier::Reserve r = m.tier_reserve(c);
            const int nl = m.tier_n_[(size_t) c];
            model::TierAsk& t = ta[c];
            for (const core::ExpertTierSpec::Layer& l : spec.layers) t.blob.push_back(l.blob_bytes);
            t.n_expert = g.n_expert;
            t.top_k = g.n_used;
            t.copies = r.copies;
            t.homes = r.homes;
            t.beside_homes = r.beside_homes;
            t.modules = r.modules;
            t.caches = r.caches;
            t.vram_floor = cm[c].reserve;
            t.cap = req.expert_cache > 0 ? req.expert_cache / g.n_layers : -1;
            const uint64_t host_used = p.host.ple + host_planned;
            t.host_available = host_avail_0 > host_used ? host_avail_0 - host_used : 0;
            t.host_buffers = p.host.ple;
            // Scale host_total proportionally to this half's layer share so plan_tier's ram_cap matches ExpertTier::open().
            const uint64_t whole_room = core::ram_tier_room(host_total_all > p.host.ple ? host_total_all - p.host.ple : 0, ram_res, true);
            const uint64_t slice_room = core::policy::split_ram_share(whole_room, nl, g.n_layers);
            t.host_total = ram_res + slice_room + (slice_room + 35) / 36 + t.host_buffers;
            t.ram_reserve = ram_res;
            t.resident_budget = req.resident_budget;
            uint64_t before = cm[c].weights + cm[c].kv + cm[c].workspace + cm[c].runtime + cm[c].vision;
            if (same_dev) {
                before += (c == 0)
                              ? (cm[1].weights + cm[1].kv + cm[1].workspace + cm[1].runtime + cm[1].vision)
                              : cm[0].used();
            }
            t.free = cm[c].free > before ? cm[c].free - before : 0;

            if (np > 0 && p.why.empty()) {
                model::PeerSpec ps;
                ps.deal = model::PeerDeal::Blocks;
                for (uint64_t b : t.blob) ps.unit.push_back((b + 255) / 256 * 256);
                ps.block_most = t.n_expert;
                uint64_t min_room = UINT64_MAX;
                std::vector<uint64_t> rooms(1 + np, 0);
                for (size_t j = 0; j < np; ++j) {
                    const uint64_t cap = j < spec.peer_max_bytes.size() ? spec.peer_max_bytes[j] : 0;
                    rooms[1 + j] = cap;
                    min_room = std::min(min_room, cap);
                }
                const uint64_t prefill_keep =
                    (spec.peer_prefill_reserve_bytes > 0 && min_room < UINT64_MAX)
                        ? std::min<uint64_t>(spec.peer_prefill_reserve_bytes, min_room / 10)
                        : 0;
                ps.reserve = ((uint64_t) std::max(spec.peer_reserve_mib, 0) << 20) + prefill_keep;
                for (size_t j = 0; j < np; ++j) {
                    const uint64_t rj = ((uint64_t) std::max(spec.peer_reserve_for(j), 0) << 20) + prefill_keep;
                    ps.reserves.push_back(rj);
                    peer_cm[j].reserve = (uint64_t) std::max(spec.peer_reserve_for(j), 0) << 20;
                }
                ps.main_holds_all = model::plan_tier(t).room >= t.n_expert;
                std::string perr;
                const model::PeerPlacement d = model::deal_peers(spec.gpus, ps, rooms, perr);
                if (!perr.empty()) {
                    p.why = perr;
                } else {
                    t.peer_slots = cap_peer_slots(t, d.homes);
                    for (size_t j = 0; j < np && 1 + j < d.first.size(); ++j) {
                        for (int l = d.first[1 + j]; l < d.end[1 + j]; ++l) {
                            peer_cm[j].experts += t.peer_slots;
                            peer_cm[j].expert_bytes += (uint64_t) t.peer_slots * ps.unit[(size_t) l];
                        }
                        peer_cm[j].experts_full = peer_cm[j].experts;
                    }
                }
            }

            model::TierFit f = model::plan_tier(t);
            if (p.why.empty() && f.main == 0 && f.base < t.top_k)
                p.why = "deepseek41: card " + std::to_string(c) + ": not enough device memory for the expert tier";
            if (!p.why.empty()) f = {};
            cm[c].experts = f.start * nl;
            cm[c].expert_bytes = (uint64_t) f.start * f.one_each;
            const uint64_t grown = cm[c].kv_full > cm[c].kv ? cm[c].kv_full - cm[c].kv : 0;
            const uint64_t grow = grown > t.caches ? grown - t.caches : 0;
            const int64_t give = f.one_each ? (int64_t) ((grow + f.one_each - 1) / f.one_each) : 0;
            cm[c].experts_full = std::max<int64_t>(std::max<int64_t>(f.start - give, f.main), 0) * nl;
            const int64_t held = std::min<int64_t>(f.start + f.peer, t.n_expert);
            p.host.experts += std::max<int64_t>(0, (int64_t) t.n_expert - held) * nl;
            const uint64_t ram_b = (uint64_t) f.ram * f.one_each_ram;
            p.host.expert_bytes += ram_b;
            host_planned += ram_b;
        }
        if (!p.why.empty()) {
            for (int c = 0; c < 2; ++c) cm[c].experts = cm[c].experts_full = cm[c].expert_bytes = 0;
            for (model::CardMemory& pm : peer_cm) pm.experts = pm.experts_full = pm.expert_bytes = 0;
            p.host.experts = 0;
            p.host.expert_bytes = 0;
        }
        p.cards.push_back(cm[0]);
        p.cards.push_back(cm[1]);
        for (size_t j = 0; j < np; ++j) p.cards.push_back(peer_cm[j]);
        return;
    }

    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) reserve.mib << 20;
    // load(): every dense tensor to the card, one allocation each; the token embedding and the Engram table stay in the file
    for (const auto& [name, t] : m.pack_.tensors) c.weights += core::cuda_malloc_bytes(tensor_dev_bytes(name, t));
    const uint64_t free_w = c.free > c.weights ? c.free - c.weights : 0;
    // resolve_context(): the caches of a full context against what the weights leave
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    const ctxp::Plan cp = ctxp::plan_context(want, g.context_length, free_w, ratios, fmt);
    if (c.weights > c.free) {
        p.why = "deepseek41: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (!cp.error.empty()) {
        p.why = "deepseek41: " + cp.error;
    }
    m.ctx_ = want;
    c.kv = ctxp::context_bytes(0, ratios, fmt);
    c.kv_full = ctxp::context_bytes(want, ratios, fmt);
    c.kv_per_token = (ctxp::context_bytes(want + 1024, ratios, fmt) - c.kv_full) / 1024;
    // the session's own buffers before the tier opens: its expert staging and the drafter's weights beside it (its
    // scratch comes later, within the tier's reserve)
    c.workspace = m.session_bytes();
    if (req.draft && !m.pack_.dspark.empty()) {
        uint64_t dsp = 0;
        if (dspark_weight_bytes(m.pack_, req.draft_experts, req.profile_dir, dsp, err)) c.weights += dsp;
    }
    // ExpertTier::open on what is left, with the tier's spec and reserve
    const core::ExpertTierSpec spec = m.tier_spec(0, /*for_plan=*/true);
    const core::ExpertTier::Reserve r = m.tier_reserve(0);
    model::TierAsk t;
    // the KV floor (--kv-pool full|N), held before the tier out of the pool's budget (what the weights and the first session
    // leave above the reserve and a long chunk's prompt workspaces) and what the tier's least placement leaves
    if (p.why.empty()) {
        const uint64_t free_now = c.free > c.weights ? c.free - c.weights : 0;
        const uint64_t keep = c.reserve + prefillp::chunk_bytes(m.prompt_dims(), prefillp::kGridChunk, prefillp::kGridChunk) + prefillp::kMargin;
        std::vector<model::KvFloorLaid> laid;
        const uint64_t slots = (uint64_t) (std::max(req.sessions, 1) - 1) * m.slot_buffer_bytes(0);   // out of the budget, as the start takes them
        p.why = model::plan_kv_floor(req.kv_floor, {{m.kv_floor_shape(0), free_now > c.kv ? free_now - c.kv : 0, free_now > keep ? free_now - keep : 0,
                                                     slots, c.kv}},
                                     laid);
        model::lay_kv_floor(c, laid[0], &t);
    }
    for (const core::ExpertTierSpec::Layer& l : spec.layers) t.blob.push_back(l.blob_bytes);
    t.n_expert = g.n_expert;
    t.top_k = g.n_used;
    t.copies = r.copies;
    t.homes = r.homes;
    t.beside_homes = r.beside_homes;
    t.modules = r.modules;
    t.caches = r.caches;
    t.vram_floor = c.reserve;
    t.cap = req.expert_cache > 0 ? req.expert_cache / g.n_layers : -1;
    platform::HostMemory hm;
    const uint64_t host_avail_raw = platform::host_available_memory(hm) ? hm.pinnable : ask.host_available;
    t.host_available = host_avail_raw > p.host.ple ? host_avail_raw - p.host.ple : 0;
    t.host_total = std::min(platform::total_physical_memory(), hm.cgroup_limit);
    t.host_buffers = p.host.ple;
    t.ram_reserve = platform::ram_reserve();
    t.resident_budget = req.resident_budget;
    if (req.gpus.mode == program::GpuMode::Peer && ask.cards.size() > 1) {
        const uint64_t before = c.weights + c.kv + c.workspace + c.runtime + c.vision;
        t.free = c.free > before ? c.free - before : 0;
        const size_t np = ask.cards.size() - 1;
        const int64_t peer_cap = std::max<int64_t>(core::PeerExperts::capacity(), (int64_t) m.batch_rows() * std::max(g.n_used, 1));
        const uint64_t keep = core::PeerExperts::device_overhead_bytes(spec.n_embd, spec.n_ff, peer_cap);
        std::vector<model::CardMemory> peer_cm(np);
        std::vector<uint64_t> rooms(ask.cards.size(), 0);
        for (size_t j = 0; j < np; ++j) {
            peer_cm[j].device = ask.cards[1 + j].device;
            peer_cm[j].visible = ask.cards[1 + j].visible;
            peer_cm[j].role = "peer";
            peer_cm[j].free = ask.cards[1 + j].free;
            peer_cm[j].total = ask.cards[1 + j].total;
            peer_cm[j].reserve = (uint64_t) std::max(spec.peer_reserve_for(j), 0) << 20;
            peer_cm[j].runtime = keep;
            rooms[1 + j] = ask.cards[1 + j].free > keep ? ask.cards[1 + j].free - keep : 0;
        }
        if (p.why.empty()) {
            model::PeerSpec ps;
            ps.deal = model::PeerDeal::Blocks;
            for (uint64_t b : t.blob) ps.unit.push_back((b + 255) / 256 * 256);
            ps.block_most = t.n_expert;
            uint64_t min_room = UINT64_MAX;
            for (size_t j = 0; j < np; ++j) min_room = std::min(min_room, rooms[1 + j]);
            const uint64_t prefill_keep =
                (spec.peer_prefill_reserve_bytes > 0 && min_room < UINT64_MAX)
                    ? std::min<uint64_t>(spec.peer_prefill_reserve_bytes, min_room / 10)
                    : 0;
            ps.reserve = ((uint64_t) std::max(spec.peer_reserve_mib, 0) << 20) + prefill_keep;
            for (size_t j = 0; j < np; ++j) ps.reserves.push_back(peer_cm[j].reserve + prefill_keep);
            ps.main_holds_all = model::plan_tier(t).room >= t.n_expert;
            std::string perr;
            const model::PeerPlacement d = model::deal_peers(req.gpus, ps, rooms, perr);
            if (!perr.empty()) {
                p.why = perr;
            } else {
                const model::TierFit base_f = model::plan_tier(t);
                const uint64_t ram_places_raw = base_f.one_each_ram > 0
                                                    ? core::ram_tier_room(t.host_available, t.ram_reserve, true) / base_f.one_each_ram
                                                    : 0;
                int ram_slots_c =
                    (int) std::min<uint64_t>(ram_places_raw > 0 ? ram_places_raw - 1 : 0, (uint64_t) t.n_expert);
                if (t.resident_budget > 0 && base_f.one_each_ram > 0)
                    ram_slots_c = std::min(
                        ram_slots_c, (int) std::min<uint64_t>(t.resident_budget / base_f.one_each_ram, (uint64_t) t.n_expert));
                const uint64_t whole =
                    core::ram_tier_room(t.host_total > t.host_buffers ? t.host_total - t.host_buffers : 0, t.ram_reserve, true);
                const uint64_t cap_pl = base_f.one_each_ram > 0 ? whole / base_f.one_each_ram : 0;
                const int ram_cap_c =
                    t.resident_budget > 0 ? -1 : (int) std::min<uint64_t>(cap_pl > 0 ? cap_pl - 1 : 0, 1u << 20);
                const int copies_c = (int) std::min<int64_t>(
                    core::policy::slots_beside(t.free + core::policy::kv_floor_credit(t.kv_floor, t.kv_floor_one_conv,
                                                                                      t.caches, t.copies, t.modules),
                                               t.copies + t.vram_floor, base_f.one_each, t.n_expert),
                    t.cap >= 0 ? t.cap : (int64_t) t.n_expert);
                t.peer_slots =
                    core::policy::cap_peer_to_overflow(t.n_expert, base_f.room, copies_c, d.homes, ram_slots_c, ram_cap_c);
                for (size_t j = 0; j < np && 1 + j < d.first.size(); ++j) {
                    for (int l = d.first[1 + j]; l < d.end[1 + j]; ++l) {
                        peer_cm[j].experts += t.peer_slots;
                        peer_cm[j].expert_bytes += (uint64_t) t.peer_slots * ps.unit[(size_t) l];
                    }
                    peer_cm[j].experts_full = peer_cm[j].experts;
                }
            }
        }
        model::TierFit f = model::plan_tier(t);
        if (p.why.empty() && f.main == 0 && f.base < t.top_k)
            p.why = "deepseek41: not enough device memory for the expert tier";
        if (!p.why.empty()) {
            f = {};
            for (model::CardMemory& pm : peer_cm) pm.experts = pm.experts_full = pm.expert_bytes = 0;
        }
        c.experts = f.start * g.n_layers;
        c.expert_bytes = (uint64_t) f.start * f.one_each;
        const uint64_t grown = c.kv_full > c.kv ? c.kv_full - c.kv : 0;
        const uint64_t grow = grown > t.caches ? grown - t.caches : 0;
        const int64_t give = f.one_each ? (int64_t) ((grow + f.one_each - 1) / f.one_each) : 0;
        c.experts_full = std::max<int64_t>(std::max<int64_t>(f.start - give, f.main), 0) * g.n_layers;
        p.cards.push_back(c);
        for (size_t j = 0; j < np; ++j) p.cards.push_back(peer_cm[j]);
        const int64_t held = std::min<int64_t>(f.start + f.peer, t.n_expert);
        p.host.experts += std::max<int64_t>(0, (int64_t) t.n_expert - held) * g.n_layers;
        p.host.expert_bytes += (uint64_t) f.ram * f.one_each_ram;
        return;
    }
    model::plan_tier_card(c, t, g.n_layers, "deepseek41: not enough device memory for the expert tier", p, nullptr);
}

}  // namespace basalt::models::deepseek41
