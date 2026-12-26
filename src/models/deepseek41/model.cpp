// src/models/deepseek41/model.cpp - loads a DeepSeek-V4.1 pack onto the GPU.
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "models/deepseek41/model.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/kernels/q80_vhead.hpp"
#include "basalt/kernels/q80p_vhead.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/batch_graphs.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dfly_meta.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/session.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "models/deepseek41/vhead_policy.hpp"
#include "models/deepseek41/weight_override.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::deepseek41 {

namespace {

// CPU uses that earn a VRAM slot before evicting warm residents (core::ExpertTierSpec::admit_uses)
constexpr int kAdmitUses = 2;
// copies a decode window may claim per row (a window's rows route to mostly different experts)
constexpr int kClaimsPerRow = 128;
// tokens after which the lookup counts that choose the main card's victims halve: the experts that recur over hundreds of
// tokens keep their slots through runs of experts that come once (core::ExpertTierSpec::victim_half_life; a prompt clears
// the counts, session_prompt.cpp)
constexpr int kVictimHalfLife = 256;
// how many more lookups an admitted miss needs over its victim before promoting (core::ExpertTierSpec::admit_margin)
constexpr int kAdmitMargin = 2;
// The 40 MoE layers' decode routing demand: damped 0.5 + 0.5 * ratio and mean-normalized to 1.000. Early layers (0-2),
// the midpoint layers (19, 23), and the final layers (37-39) receive more main-card copies than quiet valleys (6-10, 24-29).
constexpr float kLayerSlotWeights[40] = {
    1.259f, 1.213f, 1.133f, 1.030f, 1.083f, 1.019f, 0.905f, 0.902f,
    0.927f, 0.878f, 0.889f, 0.946f, 0.992f, 1.065f, 0.921f, 1.098f,
    0.911f, 0.966f, 0.964f, 1.248f, 0.962f, 0.986f, 0.958f, 1.186f,
    0.885f, 0.868f, 0.892f, 1.036f, 0.874f, 0.899f, 0.962f, 0.949f,
    0.956f, 0.980f, 1.012f, 0.989f, 1.017f, 1.070f, 1.076f, 1.096f,
};

// The drafter's MXFP4 tensor type (its block geometry: dspark_kernels.hpp).
constexpr int kMxfp4 = 39;

struct VheadHeadInfo {
    const DevTensor* head = nullptr;
    size_t proxy_bytes = 0;
    size_t ws_bytes = 0;
    bool inplace_q80p = false;
    bool ok() const { return head && ws_bytes > 0 && (inplace_q80p || proxy_bytes > 0); }
};

VheadHeadInfo inspect_vhead_head(const DsModel& m) {
    const DevTensor* head = m.tensor("output.weight");
    const int n_embd = (int) m.geo().n_embd;
    const int64_t n_vocab = m.geo().n_vocab;
    if (!head || !head->ptr || !vhead_type_supported(head->type)) return {};
    if (vhead_uses_inplace_q80p(head->type, n_embd, (int) n_vocab) &&
        kernels::q80p_vhead_cert_supported(n_embd, (int) n_vocab, 1)) {
        return {head, 0, kernels::q80p_vhead_cert_scratch_bytes(), true};
    }
    const bool ok_shape = head->type == 14 ? kernels::q6k_vhead_supported(n_embd, n_vocab, 1)
                                           : kernels::q80_vhead_supported(n_embd, n_vocab, 1);
    if (!ok_shape) return {};
    return {head,
            head->type == 14 ? kernels::q6k_vproxy_bytes(n_embd, n_vocab)
                             : kernels::q80_vproxy_bytes(n_embd, n_vocab),
            head->type == 14 ? kernels::q6k_vhead_scratch_bytes()
                             : kernels::q80_vhead_scratch_bytes(),
            false};
}

bool alloc_vhead_buffers(int dev, size_t pb, size_t wsb, void*& proxy, void*& ws) {
    core::OnDevice here(dev);
    const bool proxy_ok = (pb == 0) || (cudaMalloc(&proxy, pb) == cudaSuccess);
    if (proxy_ok && cudaMalloc(&ws, wsb) == cudaSuccess && cudaMemset(ws, 0, wsb) == cudaSuccess)
        return true;
    if (ws) { cudaFree(ws); ws = nullptr; }
    if (proxy) { cudaFree(proxy); proxy = nullptr; }
    cudaGetLastError();
    return false;
}

}  // namespace

uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t) {
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") return 0;
    if (is_hc_fn_f32(name, t.type, t.bytes)) return kernels::hc8_matrix_bytes(t.bytes / 4);
    return t.bytes;
}

bool dspark_weight_bytes(const Pack& pack, int draft_experts, const std::string& profile_dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    if (pack.dspark.empty() || pack.dspark.bytes == 0) return true;   // the pack carries none
    const std::string ranking = dspark_ranking_path(profile_dir);
    uint64_t rbytes = 0;
    const int keep = draft_experts > 0 && !ranking.empty() && platform::file_size(ranking, rbytes) && rbytes > 0 ? draft_experts : 0;
    try {
        GgufFile g(pack.dspark.path, pack.dspark.offset, pack.dspark.bytes);
        for (const TensorInfo& t : g.tensors()) {
            const uint64_t raw = tensor_payload_bytes(t);
            uint64_t b = t.type == kMxfp4 ? t.elements() / (uint64_t) kMxfp4BlockElems * (uint64_t) kMxfp4BlockBytes
                                          : is_hc_fn_f32(t.name, (int) t.type, raw) ? kernels::hc8_matrix_bytes(t.elements()) : raw;
            if (keep > 0 && t.name.find("_exps.") != std::string::npos && !t.shape.empty() && t.shape.back() > (uint64_t) keep)
                b = b / t.shape.back() * (uint64_t) keep;
            bytes += b + (t.type == kMxfp4 ? (uint64_t) kMxfp4Pad : 0);
        }
    } catch (const std::exception& e) {
        err = std::string("the drafter's section: ") + e.what();
        return false;
    }
    return true;
}

void DsModel::free_dense_slabs() {
    for (size_t c = 0; c < dense_slab_.size(); ++c) {
        if (!dense_slab_[c]) continue;
        core::OnDevice here(dense_slab_dev_[c]);
        cudaFree(dense_slab_[c]);
        dense_slab_[c] = nullptr;
        dense_slab_dev_[c] = -1;
    }
}
bool DsModel::release_batch_graphs(int card) const {
    if (card < 0 || card >= nc_ || !batch_graphs_[(size_t) card]) return false;
    auto* bg = static_cast<CardBatchGraphs*>(batch_graphs_[(size_t) card].get());
    const bool had_live = bg->live_graphs() > 0;
    bg->clear();
    return had_live;
}

void DsModel::release_batch_graphs() const {
    for (int c = 0; c < nc_; ++c) (void) release_batch_graphs(c);
}

DsModel::~DsModel() {
    release_batch_graphs();
    // Drain and close both split tiers (and their PeerExperts streams) BEFORE freeing pinned host rows or
    // ops_scratch_ (which owns ex_rows_ for P2P scatter).
    for (int c = (int) shared_tier_.size() - 1; c >= 0; --c) {
        shared_tier_[(size_t) c].tier.reset();
        if (shared_tier_[(size_t) c].h_x) {
            cudaFreeHost(shared_tier_[(size_t) c].h_x);
            shared_tier_[(size_t) c].h_x = nullptr;
        }
        if (shared_tier_[(size_t) c].h_rows) {
            cudaFreeHost(shared_tier_[(size_t) c].h_rows);
            shared_tier_[(size_t) c].h_rows = nullptr;
        }
    }
    if (vhead_proxy_ || vhead_ws_) {
        core::OnDevice here(card_device(head_card()));
        if (vhead_proxy_) cudaFree(vhead_proxy_);
        if (vhead_ws_) cudaFree(vhead_ws_);
    }
    for (size_t c = 0; c < proj_edit_.d_bases.size(); ++c) {
        if (!proj_edit_.d_bases[c]) continue;
        core::OnDevice here(proj_edit_.devices[c]);
        cudaFree(proj_edit_.d_bases[c]);
        proj_edit_.d_bases[c] = nullptr;
    }
    free_dense_slabs();
    if (embd_fd_ >= 0) platform::close_fd(embd_fd_);
    if (experts_fd_ >= 0) platform::close_fd(experts_fd_);
}

bool DsModel::load(core::LoadPlan& plan, const std::string& ple_io, uint64_t ple_row_cache,
                   const std::string& weight_override, std::string& err) {
    WeightOverrideSet overrides;
    const bool has_overrides = !weight_override.empty();
    if (has_overrides) {
        if (!open_weight_overrides(weight_override, overrides, err)) return false;
        std::map<std::string, OverrideTarget> targets;
        for (const auto& [name, t] : pack_.tensors) targets.emplace(name, OverrideTarget{t.type, t.shape, t.bytes});
        if (!validate_weight_overrides(overrides, targets, err)) return false;
    }

    // dense tensors to the device; the token embedding and the Engram table stay in the file.
    // Pack all dense weights per active card into one 256B-aligned slab (+256B tail guard for vectorized reads).
    const auto align256 = [](uint64_t n) -> uint64_t { return (n + 255ull) & ~uint64_t(255u); };
    std::array<uint64_t, kMaxSplitCards> card_bytes{};
    for (const auto& [name, t] : pack_.tensors) {
        const uint64_t bytes = tensor_dev_bytes(name, t);
        if (bytes == 0) continue;
        const int tl = model::pack_json::tensor_layer(name);
        card_bytes[(size_t) (tl >= 0 ? card_of(tl) : head_card())] += align256(bytes);
    }
    for (int c = 0; c < cards(); ++c) {
        if (card_bytes[(size_t) c] == 0) continue;
        const int dev = card_device(c);
        core::OnDevice here(dev);
        void* slab = nullptr;
        if (cudaMalloc(&slab, card_bytes[(size_t) c] + 256) != cudaSuccess) {
            free_dense_slabs();
            err = "out of device memory loading dense weights on card " + std::to_string(c);
            return false;
        }
        dense_slab_[(size_t) c] = slab;
        dense_slab_dev_[(size_t) c] = dev;
    }

    uint64_t total = 0;
    size_t n_overridden = 0;
    std::array<uint64_t, kMaxSplitCards> card_off{};
    std::map<int, std::vector<std::pair<void*, int64_t>>> hc8_repack;
    const int dense_file = plan.file_fd(embd_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        const uint64_t bytes = tensor_dev_bytes(name, t);
        if (bytes == 0) continue;
        const int tl = model::pack_json::tensor_layer(name);
        const int card = tl >= 0 ? card_of(tl) : head_card();
        const bool use_hc8 = is_hc_fn_f32(name, t.type, t.bytes);
        DevTensor d{static_cast<uint8_t*>(dense_slab_[(size_t) card]) + card_off[(size_t) card], t.type, bytes,
                    card_device(card), use_hc8, t.shape};
        card_off[(size_t) card] += align256(bytes);
        const DevTensor& dt = dev_.emplace(name, std::move(d)).first->second;
        total += dt.bytes;

        auto ov_it = has_overrides ? overrides.overrides.find(name) : overrides.overrides.end();
        if (has_overrides && ov_it != overrides.overrides.end()) {
            std::vector<uint8_t> host_buf, hc8_buf;
            if (!materialize_weight_override(overrides, ov_it->second, {t.type, t.shape, t.bytes}, host_buf, err)) {
                dev_.clear(); free_dense_slabs(); return false;
            }
            if (use_hc8) {
                hc8_buf.resize((size_t) dt.bytes);
                core::quantize_f32_hc8(reinterpret_cast<const float*>(host_buf.data()), t.bytes / 4, hc8_buf.data());
            }
            core::OnDevice here(dt.device);
            if (cudaMemcpy(dt.ptr, use_hc8 ? hc8_buf.data() : host_buf.data(), dt.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                dev_.clear(); free_dense_slabs();
                err = "device copy failed for overridden tensor " + name;
                return false;
            }
            ++n_overridden;
        } else {
            core::LoadItem it;
            it.file = dense_file; it.off = t.offset; it.bytes = t.bytes;
            it.dev = dt.ptr; it.device = dt.device;
            it.conv = use_hc8 ? core::Conv::F32ToQ8_0 : core::Conv::Copy;
            plan.add(it);
            if (use_hc8) hc8_repack[dt.device].emplace_back(dt.ptr, (int64_t) (t.bytes / 128));
        }
    }
    if (!hc8_repack.empty()) {
        plan.after_reads([jobs = std::move(hc8_repack)](std::string& aerr) -> bool {
            for (const auto& [dev, list] : jobs) {
                core::OnDevice here(dev);
                if (!kernels::hc8_repack_q8_0_inplace(list.data(), list.size(), aerr)) return false;
            }
            return true;
        });
    }
    if (has_overrides && n_overridden != overrides.overrides.size()) {
        dev_.clear();
        free_dense_slabs();
        err = "weight-override: expected to replace " + std::to_string(overrides.overrides.size()) +
              " dense tensors, replaced " + std::to_string(n_overridden);
        return false;
    }
    if (n_overridden > 0) {
        basalt::log::info("basalt deepseek41", "weight-override: replaced %zu dense tensors from %s",
                          n_overridden, weight_override.c_str());
    }
    basalt::log::info("basalt deepseek41", "%zu dense tensors, %.2f GiB on the GPU", dev_.size(),
                 (double) total / (1024.0 * 1024.0 * 1024.0));

    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        const bool ple_ram = ple_io == "ram";
        const bool ple_direct = ple_io != "buffered";
        // under --ple-io ram its RAM is taken and held here, before the context and the tier are sized, and its bytes
        // are a part of the start's one pass
        if (ple_ram) {
            if (!engram_ram_.open(e.path, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, plan, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return false;
        } else {
            if (!engram_->open(e.path, e.file_offset, e.rows, 256, ple_row_cache, err, e.row_bytes, ple_direct))
                return false;
            basalt::log::info("basalt deepseek41", "Engram table: %s I/O, row cache %llu rows (%.1f MiB max)",
                              engram_->bypasses_cache() ? "direct" : "buffered",
                              (unsigned long long) engram_->cache_capacity(),
                              (double) engram_->cache_capacity() * (double) e.row_bytes / 1048576.0);
        }
    }
    return true;
}

int64_t DsModel::ctxp_default() { return ctxp::kLegacyContext; }

static std::vector<int> cache_ratios(const Geometry& g) {
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    return ratios;
}

std::vector<int> DsModel::card_cache_ratios(int card) const {
    const Geometry& g = pack_.geo;
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (card_has_kv(card, il)) ratios.push_back(g.compress_ratio[(size_t) il]);
    return ratios;
}

uint64_t DsModel::context_bytes() const { return ctxp::context_bytes(context(), cache_ratios(pack_.geo), cache_format_); }

uint64_t DsModel::context_bytes(int card) const {
    return ctxp::context_bytes(context(), card_cache_ratios(card), cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed) const {
    return prefillp::keep_positions(backed, cache_ratios(pack_.geo), cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed, int card) const {
    return prefillp::keep_positions(backed, card_cache_ratios(card), cache_format_);
}

int64_t DsModel::rewind_keep_positions(int64_t backed, int64_t min_keep, int card) const {
    return prefillp::rewind_keep_positions(backed, min_keep, card_cache_ratios(card), cache_format_);
}

core::ExpertTierSpec DsModel::tier_spec(int card, bool for_plan) const {
    const Geometry& g = pack_.geo;
    const int lo = tier_lo_[(size_t) card], n = tier_n_[(size_t) card];
    core::ExpertTierSpec s;
    s.area = "basalt deepseek41";
    s.name = "deepseek41";
    s.n_layers = n;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = lo; l < lo + n; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer tl;
        tl.gu_type = e.gu_type;
        tl.d_type = e.d_type;
        tl.offset = e.offset;
        tl.blob_bytes = e.blob_bytes;
        tl.clamp = g.clamp_exp[(size_t) l];
        if (e.has_per_expert()) {
            tl.expert_gu_type = e.expert_gu_type;
            tl.expert_up_type = e.expert_gu_type;
            tl.expert_d_type = e.expert_d_type;
            tl.expert_offset = e.expert_off;
            tl.expert_bytes = e.expert_bytes;
        }
        s.layers.push_back(std::move(tl));
        s.share_stride = std::max<uint64_t>(s.share_stride, staged_stride(e));
    }
    s.path = pack_.experts_range.path;
    s.fd = experts_fd();
    s.range = pack_.experts_range;
    s.peer_reserve_mib = tiers_.peer_reserve_mib;
    s.peer_reserves_mib = tiers_.peer_reserves_mib;
    if (cards() == 1) {
        s.gpus = gpus_;
    } else if (gpus_.cards.size() > (size_t) cards()) {
        // N-card split + peer hybrid: this split card is its tier's main device, and cards[nc..N-1] are shared peer
        // expert stores whose free VRAM is partitioned proportionally across all compute tiers.
        const int nc = cards();
        s.gpus.mode = program::GpuMode::Peer;
        model::GpuCards::Card main_c = gpus_.cards[(size_t) card];
        main_c.device = card_device(card);
        s.gpus.cards.push_back(main_c);
        for (size_t i = (size_t) nc; i < gpus_.cards.size(); ++i) s.gpus.cards.push_back(gpus_.cards[i]);
        if (gpus_.given.size() == gpus_.cards.size()) {
            s.gpus.given.push_back(gpus_.given[(size_t) card]);
            for (size_t i = (size_t) nc; i < gpus_.given.size(); ++i) s.gpus.given.push_back(gpus_.given[i]);
        }
        uint64_t tier_weight[kMaxSplitCards] = {};
        for (int c = 0; c < nc; ++c) {
            for (int l = tier_lo_[(size_t) c]; l < tier_lo_[(size_t) c] + tier_n_[(size_t) c]; ++l)
                if ((size_t) l < pack_.experts.size()) tier_weight[c] += pack_.experts[(size_t) l].total_bytes(g.n_expert);
            if (tier_weight[c] == 0) tier_weight[c] = (uint64_t) std::max(tier_n_[(size_t) c], 1);
        }
        const size_t np = gpus_.cards.size() - (size_t) nc;
        std::vector<uint64_t> peer_res(np, 0);
        for (size_t p = 0; p < np; ++p) peer_res[p] = (uint64_t) std::max(s.peer_reserve_for(p), 0) << 20;
        if (split_peer_free_.size() == np) {
            const ctxp::SplitPeerBudgets budgets =
                ctxp::split_peer_budgets_n(split_peer_free_, peer_res, split_peer_overhead_bytes(), nc, tier_weight);
            s.peer_max_bytes = budgets.cap[(size_t) card];
        }
    } else {   // pure N-card split without peer cards: runs its own tier alone on its own device
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
    }
    s.diag_tier_ram = diag_tier_ram_;
    s.diag_tier_vram = diag_tier_vram_;
    s.diag_tier_frozen = tiers_.diag_tier_frozen;
    s.route_tail_skip = tiers_.route.tail_skip;
    s.route_prior = tiers_.route.prior;
    s.vram_reserve_mib = tiers_.vram_reserve_mib;
    s.kv_floor_bytes = kv_pool_[(size_t) card].reservoir.floor_bytes();   // held before the tier opens (plan)
    s.kv_floor_one_conv = kv_pool_[(size_t) card].floor_one_conv;
    s.expert_cache = (cards() > 1 && tiers_.expert_cache > 0 && g.n_layers > 0)
                         ? std::max(1, (int) ((int64_t) tiers_.expert_cache * n / g.n_layers))
                         : tiers_.expert_cache;
    s.resident_budget = tiers_.resident_budget;
    if (cards() == 1 || for_plan) {
        s.pool_workers = tiers_.pool_workers;
    } else {   // one CPU worker budget for the split: the machine's full count in ONE pool both tiers join
        const kernels::cpu::PoolAffinity aff =
            tiers_.pool_affinity_given ? tiers_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)   // the tier specs come in card order; the first one's pool is the shared one
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(tiers_.pool_workers, tiers_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    }
    s.pool_affinity = tiers_.pool_affinity;
    s.pool_affinity_given = tiers_.pool_affinity_given;
    // the profile ranks the 40 layers; a split card's tier holds a slice of them and takes its slice of the ranking
    s.expert_profile = tiers_.expert_profile;
    if (cards() > 1) {
        s.profile_layers = g.n_layers;
        s.profile_layer_lo = lo;
    }
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.lend_segment = 128ull << 20;
    if (g.n_layers == 40 && s.n_expert == 384 && lo >= 0 && n > 0 && lo + n <= 40)
        s.layer_weights.assign(kLayerSlotWeights + lo, kLayerSlotWeights + lo + n);
    // Non-evicting flat byte-packed PCIe fetch scratch (2 double-buffered banks): 80 MiB/bank by default, scaling up to
    // 256-320 MiB/bank on single-GPU high-bandwidth PCIe hosts (reserved from ext_ headroom in plan_ext() so reserve_
    // and modules_ stay intact) so wide-window miss bursts stream over PCIe.
    uint64_t max_layer_blob = 0;
    for (const auto& tl : s.layers) max_layer_blob = std::max(max_layer_blob, tl.blob_bytes);
    if (max_layer_blob > 0) {
        const bool single_gpu = cards() == 1 && s.gpus.cards.size() <= 1;
        double link_bytes = 0.0;
        if (single_gpu) {
            const int dev = card_device(card);
            if (!core::device_is_integrated(dev)) {
                const core::DeviceRates rates = core::device_rates(dev);
                link_bytes = rates.link_bytes;
                if (!for_plan && link_bytes < core::policy::kFastPcieLinkBytes &&
                    (link_bytes <= 0.0 || rates.max_pcie_gen >= 5)) {
                    const double measured_gbps = core::device_h2d_gbps(dev);
                    if (measured_gbps > 0.0) link_bytes = std::max(link_bytes, measured_gbps * 1e9);
                }
            }
        }
        s.fetch_scratch = ctxp::fetch_scratch_slots(max_layer_blob, single_gpu, link_bytes);
    }
    s.ring_pieces = prefillp::kRingPieces;
    s.share_max_tokens = prefillp::kMaxChunk;
    // EXL3/STQ packs skip MMQ PeerShare and instead run parallel STQ peer prefill when a peer card has headroom.
    bool has_stq_layer = false;
    uint64_t max_stq_blob = 0;
    auto is_stq_type = [](int t) {
        return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
    };
    for (const auto& tl : s.layers) {
        bool layer_stq = is_stq_type(tl.gu_type) || is_stq_type(tl.d_type);
        if (!layer_stq) {
            for (int t : tl.expert_gu_type)
                if (is_stq_type(t)) { layer_stq = true; break; }
        }
        if (!layer_stq) {
            for (int t : tl.expert_d_type)
                if (is_stq_type(t)) { layer_stq = true; break; }
        }
        if (!layer_stq) continue;
        has_stq_layer = true;
        max_stq_blob = std::max(max_stq_blob, tl.blob_bytes);
        for (uint64_t b : tl.expert_bytes) max_stq_blob = std::max(max_stq_blob, b);
    }
    if (has_stq_layer && s.share_max_tokens > 0) {
        StqPeerPrefill::Dims sp;
        sp.n_embd = g.n_embd;
        sp.n_ff = g.n_ff_exp;
        sp.max_tokens = s.share_max_tokens;
        sp.max_rows = (int64_t) s.share_max_tokens * g.n_used;
        sp.max_blob_bytes = max_stq_blob;
        s.peer_prefill_reserve_bytes = StqPeerPrefill::min_reserve_bytes(sp);
    }
    // the image encoder's cuBLAS handle takes host memory when created, so it opens before the RAM tier reads the free
    // memory, with the prompt path's buffers: the first card's tier opens them once - PromptHost::open is not
    // idempotent, a second call would overwrite its pointers and leak the first allocation - and the second card's
    // tier sizes its homes beside what the first pinned. Both cards hold back Engram RAM (locked only in attach(),
    // after both tiers size) and both can open the shared prompt ring if either keeps experts in the file; warm_token_table
    // runs only once every card's tier reports 0 file-backed experts.
    if (card == 0) {
        s.host.open = [this](std::string& err) {
            if (tiers_.vision && !vision_blas().open(err)) return false;
            return prompt_host_.open(*this, 0, sessions(), tiers_.vision, err);
        };
        s.host.bytes = [this] {
            const uint64_t ple_eager = engram_ ? engram_->ram_bytes() + engram_->cache_capacity() * 8ull : 0;
            return prompt_host_.bytes() + ple_eager;
        };
    }
    if (engram_ && engram_->ram_bytes() == 0) {
        // RowCache::blocks allocate lazily on miss; reserve their max host footprint before sizing RAM experts.
        s.host.lazy_bytes = engram_->cache_capacity() * (uint64_t) pack_.engram.row_bytes;
    }
    s.host.set_ring = [this](int pieces, std::string& err) {
        if (pieces <= prompt_host_.ring_pieces) return true;
        return prompt_host_.set_ring(pieces, err);
    };
    s.host.ram_only = [this, card] {
        split_ram_only_mask_ |= (1u << card);
        const uint32_t all = (1u << cards()) - 1u;
        if ((split_ram_only_mask_ & all) == all) warm_token_table();
    };
    return s;
}

prefillp::Dims DsModel::prompt_dims() const {
    const Geometry& g = pack_.geo;
    prefillp::Dims d;
    d.n_embd = g.n_embd;
    d.n_used = g.n_used;
    d.n_expert = g.n_expert;
    d.n_ff_exp = g.n_ff_exp;
    d.n_shared = std::max(g.n_shared, 1);
    d.engram_cols = (int64_t) pack_.engram.hash.n_cols() * 256;
    d.engram_row_bytes = (uint64_t) pack_.engram.hash.n_cols() * pack_.engram.row_bytes;
    bool has_stq = false;
    bool all_stq = !pack_.experts.empty();
    auto is_stq_or_exl3 = [](int t) {
        return basalt::kernels::cpu::exl3_supported(t) || basalt::kernels::cpu::stq_pair_supported(t);
    };
    for (const ExpertLayer& e : pack_.experts) {
        d.expert_blob_bytes = std::max<uint64_t>(d.expert_blob_bytes, e.blob_bytes);
        bool layer_stq = is_stq_or_exl3(e.gu_type) || is_stq_or_exl3(e.d_type);
        if (!layer_stq)
            for (int t : e.expert_gu_type)
                if (is_stq_or_exl3(t)) { layer_stq = true; break; }
        if (!layer_stq)
            for (int t : e.expert_d_type)
                if (is_stq_or_exl3(t)) { layer_stq = true; break; }
        has_stq = has_stq || layer_stq;
        all_stq = all_stq && layer_stq;
    }
    d.all_stq = all_stq;
    if (has_stq) {
        // double-buffered FP16 gate/up [2*n_ff, n_embd] + down [n_embd, n_ff] + bounded cuBLAS workspace
        d.stq_dq_bytes = 2ull * (3ull * (uint64_t) g.n_embd * (uint64_t) g.n_ff_exp * 2ull) +
                         prefillp::kStqCublasWorkspace;
    }
    d.attn_fixed_bytes = attn_batch_fixed_bytes(cache_format_);
    d.attn_token_bytes = attn_batch_token_bytes();
    return d;
}

bool DsModel::resolve_context(int64_t requested, std::string& err) {
    const Geometry& g = pack_.geo;
    std::string note;
    // the context: refused when its caches would take more than half of what the weights leave; with a split, per card, and
    // the run takes what all cards agree on (--diag-gpu-same puts all parts on one card, which sizes as a single card does)
    if (cards() > 1 && !gpus_.diag_same) {
        int64_t least = 0;
        for (int c = 0; c < cards(); ++c) {
            const std::vector<int> ratios = card_cache_ratios(c);
            core::OnDevice here(card_device(c));
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                err = "deepseek41: cannot query the free device memory: " + why;
                return false;
            }
            const ctxp::Plan p = ctxp::plan_context(requested, g.context_length, free_b, ratios, cache_format_);
            if (!p.error.empty()) {
                err = "deepseek41: card " + std::to_string(c) + ": " + p.error;
                return false;
            }
            if (!p.note.empty()) basalt::log::info("basalt deepseek41", "card %d: %s", c, p.note.c_str());
            least = least == 0 ? p.context : std::min(least, p.context);
        }
        ctx_ = least;
    } else {
        const std::vector<int> ratios = cache_ratios(g);
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = "deepseek41: cannot query the free device memory: " + why;
            return false;
        }
        const ctxp::Plan p = ctxp::plan_context(requested, g.context_length, free_b, ratios, cache_format_);
        if (!p.error.empty()) {
            err = "deepseek41: " + p.error;
            return false;
        }
        ctx_ = p.context;
        note = p.note;
    }
    if (ctx_ < ctxp::kMinContext) {
        err = "deepseek41: the context the cards agree on is below " + std::to_string(ctxp::kMinContext) + " tokens";
        return false;
    }
    const uint64_t full = context_bytes();
    const uint64_t backed = ctxp::context_bytes(0, cache_ratios(g), cache_format_);
    context_room_ = full > backed ? full - backed : 0;
    core::LoadProgress::kv(core::LoadProgress::cuda(0), backed, ctx_);
    basalt::log::info("basalt deepseek41", "context %lld tokens (caches of a full context: %.2f GiB, --kv %s)%s%s%s", (long long) ctx_,
                 (double) full / (1024.0 * 1024.0 * 1024.0), cache_format_ == CacheFormat::Fp8 ? "fp8" : "fp16",
                 cards() > 1 ? " (per card where they stand)" : "",
                 note.empty() ? "" : "; ", note.c_str());
    return true;
}

const DevTensor* DsModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool DsModel::embedding_row(int32_t token, float* out, std::string& err) const {
    const TensorRef* t = pack_.find("token_embd.weight");
    if (!t || (t->type != 14 && t->type != 13 && t->type != 8 && t->type != 30) || t->shape.size() != 2) {
        err = "token_embd.weight is missing or not Q5_K, Q6_K, Q8_0 or BF16";
        return false;
    }
    const uint64_t n_embd = t->shape[0];
    if (token < 0 || (uint64_t) token >= t->shape[1]) {
        err = "token id out of range";
        return false;
    }
    const bool q8 = t->type == 8, bf16 = t->type == 30;
    const uint64_t q5_block = 176;
    const uint64_t row_bytes = bf16 ? n_embd * 2 : q8 ? n_embd / 32 * 34 : n_embd / 256 * (t->type == 13 ? q5_block : 210);
    std::vector<uint8_t> row(row_bytes);
    if (!platform::pread_all(embd_fd_, row.data(), row_bytes, t->offset + (uint64_t) token * row_bytes)) {
        err = "cannot read the embedding row";
        return false;
    }
    if (bf16) {
        for (uint64_t i = 0; i < n_embd; ++i) {
            const uint32_t bits = (uint32_t) (row[2 * i] | (uint32_t) row[2 * i + 1] << 8) << 16;
            std::memcpy(out + i, &bits, 4);
        }
    } else if (q8) {
        for (uint64_t b = 0; b < n_embd / 32; ++b) dequantize_q8_0(row.data() + b * 34, out + b * 32);
    } else if (t->type == 13) {
        for (uint64_t b = 0; b < n_embd / 256; ++b) dequantize_q5_K(row.data() + b * q5_block, out + b * 256);
    } else {
        for (uint64_t b = 0; b < n_embd / 256; ++b) dequantize_q6_K(row.data() + b * 210, out + b * 256);
    }
    return true;
}

void DsModel::warm_token_table() const {
    if (const TensorRef* t = pack_.find("token_embd.weight")) platform::advise_willneed(embd_fd_, t->offset, t->bytes);
}

bool DsModel::open_mmproj(vision::Mmproj& mp, std::string& err) const {
    if (pack_.vision.empty() || pack_.vision.bytes == 0) {
        err = "this pack carries no vision projector (convert with --mmproj)";
        return false;
    }
    return mp.open(pack_.vision, err, "deepseek41v");
}

model::Result DsModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                            std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "deepseek41: no model path"};
    if (!req.ple_io.empty() && req.ple_io != "direct" && req.ple_io != "buffered" && req.ple_io != "ram")
        return {model::Status::Error, "deepseek41: --ple-io " + req.ple_io + ": direct, buffered or ram"};
    if (req.ple_row_cache < 0 || (uint64_t) req.ple_row_cache > UINT32_MAX)
        return {model::Status::Error, "deepseek41: --ple-row-cache out of range"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, "deepseek41: " + err};
    path_ = req.paths.front();
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = "deepseek41";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    // the grouped kernels take every layer's routed pair (and every per-expert pair in a v8 pack): refuse unsupported at load
    auto check_pair = [&](int l, int gu_t, int d_t, uint64_t want_bytes, int expert_idx) -> bool {
        const bool exl3 = basalt::kernels::cpu::exl3_supported(gu_t) || basalt::kernels::cpu::stq_pair_supported(gu_t);
        if (!(exl3 ? basalt::kernels::exl3_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp)
                   : basalt::kernels::native_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp))) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": no grouped expert kernels for gate/up " +
                  std::string(basalt::ggml_type_name((uint32_t) gu_t)) + " (" + std::to_string(gu_t) +
                  "), down " + std::string(basalt::ggml_type_name((uint32_t) d_t)) + " (" + std::to_string(d_t) + ")";
            return false;
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(gu_t, d_t, g.n_embd, g.n_ff_exp);
        if (want_bytes > 0 && L.bytes != want_bytes) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": expert blob size " + std::to_string(want_bytes) + " does not match layout " + std::to_string(L.bytes);
            return false;
        }
        return true;
    };
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        if (e.has_per_expert()) {
            for (int ex = 0; ex < g.n_expert; ++ex)
                if (!check_pair(l, e.gu_type_of(ex), e.d_type_of(ex), e.blob_size(ex), ex))
                    return {model::Status::Error, "deepseek41: " + err};
        } else {
            if (!check_pair(l, e.gu_type, e.d_type, e.blob_bytes, -1))
                return {model::Status::Error, "deepseek41: " + err};
        }
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    // each section is read from the part that holds it: the tensors of `gguf` from one, the experts from another
    embd_fd_ = platform::open_fd_utf8(pack_.gguf_path);
    experts_fd_ = platform::open_fd_utf8(pack_.experts_range.path);
    if (embd_fd_ < 0 || experts_fd_ < 0) return {model::Status::Error, "deepseek41: cannot open " + (embd_fd_ < 0 ? pack_.gguf_path : pack_.experts_range.path)};
    CacheFormat fmt = CacheFormat::Fp8;
    if (!req.kv.empty() && !ctxp::cache_format(req.kv, fmt)) return {model::Status::Error, "deepseek41: --kv " + req.kv + ": fp8 or fp16"};
    set_cache_format(fmt);
    set_diag_dump(req.diag_dump);
    set_diag_tier(req.diag_tier_ram, req.diag_tier_vram);
    set_tiers(req);
    vision_plan_word_.clear();
    if (tiers_.vision && !pack_.vision.empty() && pack_.vision.bytes > 0) {
        vision::Hparams vhp;
        std::string verr;
        if (vision::Mmproj::read_hparams(pack_.vision, vhp, verr, "deepseek41v") &&
            vhp.patch == kVisionPatch && vhp.merge == 3) {
            vision_plan_word_ = "vision_plan=deepseek41:" + std::to_string(kVisionPatch) + ":" +
                                std::to_string(vhp.merge) + ":" + std::to_string(vhp.min_pixels) + ":" +
                                std::to_string(kVisionMaxTokens);
        }
    }
    {
        const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kDeepseek41Reserve.mib, 0);
        program::log_vram_reserve("basalt deepseek41", reserve);
        tiers_.vram_reserve_mib = reserve.mib;
    }
    gpus_ = req.gpus;
    nc_ = 1;
    split_cuts_.fill(0);
    split_cuts_[1] = g.n_layers;
    card_devs_.fill(-1);
    card_devs_[0] = device_;
    rep_kv_layer_.fill(-1);
    drafter_card_ = 0;
    split_dsp_head_ = split_dsp_other_ = 0;
    split_need_.clear();
    split_room_.clear();
    split_peer_free_.clear();
    split_spec_ = {};
    tier_lo_.fill(0);
    tier_n_.fill(g.n_layers);
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.diag_same && req.gpus.cards.size() > 2)
        return {model::Status::Error, "deepseek41: --diag-gpu-same takes two cards"};
    // gpu-mode split: the layer split cuts across the compute cards (2 or 3 stages) before any tensor is placed,
    // while any extra cards[nc..N-1] serve as shared peer expert stores for all compute tiers.
    const model::GpuCards compute_gpus = split_compute_gpus(req.gpus);
    if (req.gpus.mode == program::GpuMode::Split && !req.peer_reserves_mib.empty()) {
        const size_t n_peers = req.gpus.cards.size() > compute_gpus.cards.size()
                                   ? req.gpus.cards.size() - compute_gpus.cards.size()
                                   : 0;
        if (n_peers == 0 || req.peer_reserves_mib.size() != n_peers) {
            return {model::Status::Error,
                    "deepseek41: --peer-reserve-mib: expected " + std::to_string(n_peers) +
                        (n_peers == 1 ? " peer" : " peers") + " for " + std::to_string(compute_gpus.cards.size()) +
                        "-stage split, got " + std::to_string(req.peer_reserves_mib.size())};
        }
    }
    req_ = &req;
    const bool split_ok = split_open(compute_gpus, err);
    req_ = nullptr;   // the request is the caller's: only the hooks above read it, through this pointer
    if (!split_ok) return {model::Status::Error, "deepseek41: " + err};
    if (!load(reads, req.ple_io, (uint64_t) req.ple_row_cache, req.weight_override, err))
        return {model::Status::Error, "deepseek41: " + err};
    if (!req.proj_edit.empty() && !load_proj_edit_device(req.proj_edit, err))
        return {model::Status::Error, "deepseek41: " + err};
    if (!resolve_context(req.max_context, err)) return {model::Status::Error, err};
    // the first session (the drafter takes its memory with it), then the KV pool and the expert tier, sized from what it
    // leaves, opened by the first session; what those share queues its reads in the start's plan. The slots beside it are
    // made once the tier is placed: the start's placement is the one-slot placement, and their own buffers come out of
    // the pool's budget
    planning_ = &reads;
    model::Result r;
    {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, err);
        if (!s) r = {model::Status::Error, err};
        else sessions.push_back(std::move(s));
    }
    const auto card_free = [&](int c, uint64_t& free_b) {
        core::OnDevice here(card_device(c));
        uint64_t total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) return true;
        r = {model::Status::Error, "deepseek41: cannot query the free device memory: " + why};
        return false;
    };
    // Pre-allocate the optional 2-bit verify-head proxy on the head card before kv_pool_.set_budget() and
    // ExpertTier::open() when the head card has ample expert VRAM headroom (>= 50x proxy size, <= 2% of expert VRAM),
    // so kv_pool_, homes, copies, and fetch scratch see exact remaining VRAM with zero drift.
    if (r.ok()) {
        const VheadHeadInfo vh = inspect_vhead_head(*this);
        uint64_t free_b = 0;
        if (vh.ok() && card_free(head_card(), free_b)) {
            const uint64_t q8b = session_vhead_bytes((int) pack_.geo.n_embd);
            const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
            const uint64_t dspark_wsb = (!shared_drafter_.expired() && drafter_card() == head_card()) ? vh.ws_bytes : 0;
            VheadPreallocBudget pb;
            pb.has_vhead_head = true;
            pb.explicit_tier_cap = tiers_.expert_cache > 0 || diag_tier_vram_ >= 0;
            pb.free_bytes = free_b;
            const core::ExpertTier::Reserve htr = tier_reserve(head_card());
            pb.free_floor = (uint64_t) tiers_.vram_reserve_mib << 20;
            pb.homes_reserve = core::policy::effective_margin_room(htr.homes, htr.homes_margin, pb.free_floor);
            pb.need_bytes = (uint64_t) vh.proxy_bytes + (uint64_t) vh.ws_bytes + dspark_wsb + n_sess * q8b;
            if (vhead_prealloc_fits(pb))
                alloc_vhead_buffers(vh.head->device, vh.proxy_bytes, vh.ws_bytes, vhead_proxy_, vhead_ws_);
        }
    }
    // the KV pool: what the weights and the session leave each card above the reserve and one long chunk's prompt
    // workspaces, which holds a whole-context conversation (resolve_context); the tier, sized next, gives its copies
    // way to the caches as they grow
    for (int c = 0; r.ok() && c < cards(); ++c) {
        uint64_t free_b = 0;
        if (!card_free(c, free_b)) break;
        const uint64_t keep = ((uint64_t) tiers_.vram_reserve_mib << 20) +
                              prefillp::chunk_bytes(prompt_dims(), prefillp::kGridChunk, prefillp::kGridChunk) + prefillp::kMargin;
        kv_pool_[(size_t) c].pool.set_budget(free_b > keep ? free_b - keep : 0);
    }
    // --kv-pool full|N: each card's floor is held now, before the expert tier takes what the card has left
    // (a floor that does not fit is refused once the slots are made, with the count of tokens every card fits)
    for (int c = 0; r.ok() && c < cards() && req.kv_floor != 0; ++c) {
        core::OnDevice here(card_device(c));
        std::string e;
        if (!core::hold_kv_floor(kv_pool_[(size_t) c], req.kv_floor, kv_floor_shape(c), kv_pool_[(size_t) c].pool.budget(), e, true))
            r = {model::Status::Error, e};
    }
    const auto check_floors = [&] {
        std::vector<core::KvFloorCheck> floors;
        for (int c = 0; c < cards(); ++c) floors.push_back({&kv_pool_[(size_t) c], 0});
        if (std::string e; !core::check_kv_floors(floors, e)) r = {model::Status::Error, e};
    };
    // one slot: no slot's buffers come out of the budgets later, so the floors are checked before the tier opens
    if (r.ok() && req.sessions <= 1) check_floors();
    // Snapshot each shared peer GPU's free VRAM after make_session_impl() (so any --drafter-device targeting a peer
    // GPU is already accounted for) and before any split tier opens on it in prepare(), so tier_spec(0..nc-1)
    // compute consistent, non-overlapping per-peer byte caps.
    if (r.ok() && cards() > 1 && gpus_.cards.size() > (size_t) cards()) {
        for (size_t i = (size_t) cards(); i < gpus_.cards.size(); ++i) {
            core::OnDevice here(gpus_.cards[i].device);
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                r = {model::Status::Error, "deepseek41: cannot query peer GPU " +
                                               std::to_string(gpus_.cards[i].device) + " free memory: " + why};
                break;
            }
            split_peer_free_.push_back(free_b);
        }
    }
    if (r.ok()) r = sessions.front()->prepare();
    for (int i = 1; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, err);
        if (!s) r = {model::Status::Error, err};
        else sessions.push_back(std::move(s));
    }
    for (int c = 0; r.ok() && c < cards() && sessions.size() > 1; ++c) {   // the slots' buffers out of the pool's budget
        core::KvPool& p = kv_pool_[(size_t) c].pool;
        const uint64_t took = (uint64_t) (sessions.size() - 1) * slot_buffer_bytes(c);
        p.set_budget(p.budget() > took ? p.budget() - took : 0);
    }
    if (r.ok() && sessions.size() > 1) check_floors();
    batch_.set_slots((int) sessions.size());
    planning_ = nullptr;
    if (!r.ok() && (vhead_proxy_ || vhead_ws_)) {
        core::OnDevice here(card_device(head_card()));
        if (vhead_ws_) { cudaFree(vhead_ws_); vhead_ws_ = nullptr; }
        if (vhead_proxy_) { cudaFree(vhead_proxy_); vhead_proxy_ = nullptr; }
    }
    return r;
}

model::Result DsModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        core::OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, err};
    }
    // Pack the pre-allocated 2-bit Q6_K/Q8_0 verify-head proxy (when plan() reserved it on a head card with >= 50x
    // expert VRAM headroom), or fall back to post-tier zero-slot-loss allocation when all experts fit or the tier is
    // explicitly capped. Tight cards stay at 0 bytes and 0 displaced slots.
    const VheadHeadInfo vh = inspect_vhead_head(*this);
    const bool explicit_cap = tiers_.expert_cache > 0 || diag_tier_vram_ >= 0;
    const auto can_fit_vhead = [&](int card, uint64_t need_bytes) -> bool {
        if (!vh.ok() || card < 0 || card >= cards()) return false;
        core::OnDevice here(card_device(card));
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const core::ExpertTier* t = shared_tier_[(size_t) card].tier.get();
        const int64_t total_exp = (int64_t) tier_n_[(size_t) card] * (int64_t) pack_.geo.n_expert;
        const core::ExpertTier::Reserve tr = tier_reserve(card);
        const core::SharedKvPool& kvp = kv_pool_[(size_t) card];
        const uint64_t kv_credit = core::policy::kv_floor_credit(
            kvp.reservoir.floor_bytes(), kvp.floor_one_conv, tr.caches, tr.copies, tr.modules);
        VheadProxyBudget b;
        b.has_vhead_head = true;
        b.explicit_tier_cap = explicit_cap;
        b.all_experts_on_gpu = (t == nullptr) || (t->gpu_slots() >= total_exp);
        b.free_bytes = free_b;
        b.free_floor = t ? t->free_floor() : ((uint64_t) tiers_.vram_reserve_mib << 20);
        // Preserve remaining KV growth room and kernel-module room beside free_floor.
        b.headroom_bytes = tr.copies > kv_credit ? tr.copies - kv_credit : 0;
        b.proxy_bytes = need_bytes;
        return vhead_proxy_fits(b);
    };
    if (vh.ok()) {
        const size_t q8b = session_vhead_bytes((int) pack_.geo.n_embd);
        const uint64_t dspark_wsb = (!shared_drafter_.expired() && drafter_card() == head_card()) ? vh.ws_bytes : 0;
        const uint64_t need = (uint64_t) vh.proxy_bytes + (uint64_t) vh.ws_bytes + dspark_wsb +
                              (uint64_t) sessions.size() * (uint64_t) q8b;
        const bool have_bufs =
            (vhead_ws_ && (vh.inplace_q80p || vhead_proxy_)) ||
            (can_fit_vhead(head_card(), need) &&
             alloc_vhead_buffers(vh.head->device, vh.proxy_bytes, vh.ws_bytes, vhead_proxy_, vhead_ws_));
        if (have_bufs) {
            core::OnDevice here(vh.head->device);
            if (vh.inplace_q80p) {
                kernels::q80p_pack(vh.head->ptr, (int) pack_.geo.n_embd, pack_.geo.n_vocab, nullptr);
                kernels::q80p_vhead_cert_prepare((int) pack_.geo.n_embd);
            } else if (vh.head->type == 14) {
                kernels::q6k_vproxy_pack(vh.head->ptr, (int) pack_.geo.n_embd, pack_.geo.n_vocab, vhead_proxy_, nullptr);
            } else {
                kernels::q80_vproxy_pack(vh.head->ptr, (int) pack_.geo.n_embd, pack_.geo.n_vocab, vhead_proxy_, nullptr);
            }
            if (cudaDeviceSynchronize() == cudaSuccess) {
                head_is_q80p_ = vh.inplace_q80p;
                if (vh.inplace_q80p)
                    basalt::log::info("basalt deepseek41", "q80p_vhead in-place: 0 MiB proxy on GPU %d", vh.head->device);
                else
                    basalt::log::info("basalt deepseek41", "%s proxy: %.0f MiB on GPU %d",
                                      vh.head->type == 14 ? "q6k_vhead" : "q80_vhead",
                                      (double) vh.proxy_bytes / (1024.0 * 1024.0), vh.head->device);
                for (auto& s : sessions)
                    if (s) attach_session_vhead(*s);
            } else {
                if (vhead_ws_) { cudaFree(vhead_ws_); vhead_ws_ = nullptr; }
                if (vhead_proxy_) { cudaFree(vhead_proxy_); vhead_proxy_ = nullptr; }
                cudaGetLastError();
            }
        }
    }
    if (std::shared_ptr<DsparkDrafter> d = shared_drafter_.lock()) {
        const bool allow_owned =
            vh.ok() && drafter_card() != head_card() &&
            (vh.inplace_q80p || can_fit_vhead(drafter_card(), (uint64_t) vh.proxy_bytes + (uint64_t) vh.ws_bytes));
        d->attach_vhead_proxy(allow_owned);
    }
    return {};
}

model::PeerHooks* DsModel::peer() const { return nc_ > 1 ? nullptr : shared_tier_[0].tier.get(); }

}  // namespace basalt::models::deepseek41
