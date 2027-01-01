// src/models/deepseek41/prefill_split.hpp - split-mode prefill PeerShare/StqPeerPrefill helpers and cross-card L20 KV
// + candidate replication for N-stage DeepSeek-V4.1 splits.
#pragma once

#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::deepseek41 {

/// Temporary split-mode prompt PeerShare / StqPeerPrefill helpers borrowing an idle partner compute card while each
/// stage's FFN runs sequentially during prefill.
struct PrefillSplitShares {
    static constexpr int kMinSplitShareTokens = prefillp::kMinSplitShareTokens;
    static constexpr uint64_t kSplitShareHeadroom = prefillp::kSplitShareHeadroom;

    std::array<std::unique_ptr<prefill::PeerShare>, kMaxSplitCards> mmq;
    std::array<std::unique_ptr<StqPeerPrefill>, kMaxSplitCards> stq;

    bool any_open(int nc) const {
        for (int c = 0; c < nc; ++c)
            if (mmq[(size_t) c] || stq[(size_t) c]) return true;
        return false;
    }

    bool stq_need_reopen(int nc, int want_t) const {
        for (int c = 0; c < nc; ++c)
            if (stq[(size_t) c] && stq[(size_t) c]->max_tokens() < want_t) return true;
        return false;
    }

    static bool is_ext_peer_dev(int target_dev, LayerOps* op_c) {
        if (!op_c) return false;
        std::string te;
        const core::ExpertTier* t = op_c->expert_tier(te);
        if (!t) return false;
        for (const auto& peer : t->peers())
            if (peer && peer->device() == target_dev) return true;
        return false;
    }

    bool stq_partner_open(int p, int nc, const int dev[kMaxSplitCards],
                          const bool peer_mat[kMaxSplitCards][kMaxSplitCards],
                          LayerOps* const op[kMaxSplitCards] = nullptr) const {
        for (int c = 0; c < nc; ++c)
            if (stq[(size_t) c] && pick_partner(c, nc, dev, peer_mat, op ? op[c] : nullptr) == p) return true;
        return false;
    }

    bool stq_all_ready(int nc, int want_t, const int dev[kMaxSplitCards],
                       const bool peer_mat[kMaxSplitCards][kMaxSplitCards], LayerOps* const op[kMaxSplitCards]) const {
        for (int c = 0; c < nc; ++c) {
            if (pick_partner(c, nc, dev, peer_mat, op ? op[c] : nullptr) < 0) continue;
            if (!stq[(size_t) c] || stq[(size_t) c]->max_tokens() < want_t) return false;
        }
        return true;
    }

    void close(int nc, const std::array<PrefillFfn*, kMaxSplitCards>& ffns) {
        for (int c = 0; c < nc; ++c) {
            if (ffns[(size_t) c]) {
                ffns[(size_t) c]->set_split_share(nullptr, {});
                ffns[(size_t) c]->set_split_stq(nullptr, {});
            }
            mmq[(size_t) c].reset();
            stq[(size_t) c].reset();
        }
    }

    /// Picks the best idle partner card `p != c` (preferring a P2P neighbor, else the next card with a distinct
    /// compute device that is not already an external peer device of card `c`).
    static int pick_partner(int c, int nc, const int dev[kMaxSplitCards],
                            const bool peer_mat[kMaxSplitCards][kMaxSplitCards], LayerOps* op_c = nullptr) {
        for (int step = 1; step < nc; ++step) {
            const int p = (c + step) % nc;
            if (dev[p] != dev[c] && peer_mat[c][p] && !is_ext_peer_dev(dev[p], op_c)) return p;
        }
        for (int step = 1; step < nc; ++step) {
            const int p = (c + step) % nc;
            if (dev[p] != dev[c] && !is_ext_peer_dev(dev[p], op_c)) return p;
        }
        return -1;
    }

    void open(DsModel& m, int nc, int cap, int total_tokens, const int dev[kMaxSplitCards],
              const bool peer_mat[kMaxSplitCards][kMaxSplitCards], LayerOps* const op[kMaxSplitCards],
              const std::array<PrefillFfn*, kMaxSplitCards>& ffns) {
        if (nc < 2 || total_tokens < kMinSplitShareTokens) return;
        if (any_open(nc)) {
            const int want_t = std::min(cap, total_tokens);
            bool need_reopen = false;
            for (int c = 0; c < nc; ++c)
                if (stq[(size_t) c] && stq[(size_t) c]->max_tokens() < want_t) need_reopen = true;
            if (!need_reopen) return;
            close(nc, ffns);
        }
        const size_t slot = m.prompt_host().slot;
        if (slot == 0) return;
        const Geometry& g = m.geo();
        bool all_exl3 = !m.pack().experts.empty();
        bool any_exl3 = false;
        uint64_t max_stq_blob[kMaxSplitCards] = {};
        for (size_t il = 0; il < m.pack().experts.size(); ++il) {
            const ExpertLayer& e = m.pack().experts[il];
            bool exl3 = kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type);
            if (!exl3)
                for (int t : e.expert_gu_type)
                    if (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t)) { exl3 = true; break; }
            if (exl3) {
                any_exl3 = true;
                const int c = m.card_of((int) il);
                for (int i = 0; i < g.n_expert; ++i)
                    max_stq_blob[(size_t) c] = std::max<uint64_t>(max_stq_blob[(size_t) c], e.blob_size(i));
            } else {
                all_exl3 = false;
            }
        }
        const double macs = 3.0 * (double) g.n_embd * (double) g.n_ff_exp;
        core::DeviceRates dr[kMaxSplitCards]{};
        uint64_t floor_c[kMaxSplitCards] = {};
        int partner[kMaxSplitCards] = {};
        prefill::ShareRates rates[kMaxSplitCards]{};
        for (int c = 0; c < nc; ++c) {
            dr[c] = core::device_rates(dev[c]);
            std::string te;
            if (const core::ExpertTier* t = op[c] ? op[c]->expert_tier(te) : nullptr) floor_c[c] = t->free_floor();
            partner[c] = pick_partner(c, nc, dev, peer_mat, op[c]);
        }
        for (int c = 0; c < nc; ++c) {
            const int p = partner[c];
            if (p < 0) continue;
            rates[c].link0 = dr[c].link_bytes;
            rates[c].link1 = dr[p].link_bytes;
            rates[c].rows0 = dr[c].sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].rows1 = dr[p].sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].sm_hz0 = dr[c].sm_hz;
        }
        if (any_exl3) {
            const int max_t = std::min(cap, total_tokens);
            int active_cnt = 0;
            for (int c = 0; c < nc; ++c) {
                const int p = partner[c];
                if (p < 0 || max_stq_blob[c] == 0) continue;
                StqPeerPrefill::Dims d;
                d.main_device = dev[c];
                d.peer_device = dev[p];
                d.n_embd = g.n_embd;
                d.n_ff = g.n_ff_exp;
                d.max_tokens = max_t;
                d.max_rows = (int64_t) max_t * g.n_used;
                d.max_blob_bytes = (size_t) max_stq_blob[c];
                d.peer_reserve_bytes = floor_c[p] + kSplitShareHeadroom;
                d.enable_reduce = true;
                d.allow_fp16_x = true;
                d.reproducible = m.tiers().reproducible;
                auto sp = std::make_unique<StqPeerPrefill>();
                std::string ignore;
                if (!sp->open(d, ignore)) continue;
                stq[(size_t) c] = std::move(sp);
                if (ffns[(size_t) c]) ffns[(size_t) c]->set_split_stq(stq[(size_t) c].get(), rates[c]);
                ++active_cnt;
            }
            if (active_cnt > 0) {
                std::string desc;
                for (int c = 0; c < nc; ++c) {
                    if (c > 0) desc += ", ";
                    desc += "card " + std::to_string(c) + "->" + std::to_string(partner[c]) + " " +
                            (stq[(size_t) c] ? (stq[(size_t) c]->has_reduce() ? "active+reduce" : "active") : "off");
                }
                basalt::log::info("basalt deepseek41", "split prompt StqPeerPrefill: %s (up to %d tokens)",
                                  desc.c_str(), max_t);
            }
        }
        if (all_exl3) return;
        const int64_t pairs = (int64_t) std::min(cap, total_tokens) * (int64_t) g.n_used;
        uint64_t ahead_need[kMaxSplitCards] = {};
        for (int c = 0; c < nc; ++c)
            if (pairs >= prefillp::kAheadPairs) ahead_need[c] = prefillp::ahead_bytes(m.prompt_dims());
        const auto make_dims = [&](int lrows, int bufs) {
            prefill::PeerShare::Dims d;
            d.n_embd = g.n_embd;
            d.n_ff = g.n_ff_exp;
            d.launch_experts = 6;
            d.launch_rows = lrows;
            d.stage_bufs = std::min(bufs, 2);
            d.bufs = bufs;
            d.group_bytes = slot * (size_t) d.launch_experts;
            d.act_bytes = basalt::prefill::mmq::q8_bytes(cap, g.n_embd);
            d.max_tokens = cap;
            d.max_rows = (int64_t) cap * g.n_used;
            d.n_expert = g.n_expert;
            return d;
        };
        const auto try_open = [&](int c, int lrows, int bufs) -> bool {
            const int p = partner[c];
            if (p < 0) return false;
            const prefill::PeerShare::Dims d = make_dims(lrows, bufs);
            const uint64_t need_peer =
                prefill::PeerShare::peer_bytes(d) + ahead_need[p] + floor_c[p] + kSplitShareHeadroom;
            const uint64_t need_main = basalt::prefill::mmq::q8_bytes(2048, g.n_embd) + ahead_need[c] +
                                       floor_c[c] + kSplitShareHeadroom;
            uint64_t free_p = 0, free_m = 0, tot = 0;
            std::string why;
            if (!core::device_memory(dev[p], free_p, tot, why) || free_p < need_peer) return false;
            if (!core::device_memory(dev[c], free_m, tot, why) || free_m < need_main) return false;
            auto sh = std::make_unique<prefill::PeerShare>();
            std::string ignore;
            if (!sh->open(dev[c], dev[p], d, ignore)) return false;
            mmq[(size_t) c] = std::move(sh);
            if (ffns[(size_t) c]) ffns[(size_t) c]->set_split_share(mmq[(size_t) c].get(), rates[c]);
            return true;
        };
        int mmq_active = 0;
        for (int c = 0; c < nc; ++c) {
            if (partner[c] < 0) continue;
            std::string te;
            if (const core::ExpertTier* t = op[c] ? op[c]->expert_tier(te) : nullptr; t && t->peer_share()) continue;
            if (try_open(c, 2048, 3) || try_open(c, 1024, 2)) ++mmq_active;
        }
        if (mmq_active > 0) {
            std::string desc;
            for (int c = 0; c < nc; ++c) {
                if (c > 0) desc += ", ";
                desc += "card " + std::to_string(c) + "->" + std::to_string(partner[c]) + " " +
                        (mmq[(size_t) c] ? "active" : "off");
            }
            basalt::log::info("basalt deepseek41", "split prompt PeerShare: %s (up to %d tokens)", desc.c_str(), cap);
        }
    }
};

/// Non-P2P pinned host staging for replicating ratio-1 L20 KV + Level1 candidates during prefill.
struct PrefillRepHost {
    uint8_t* h_kv = nullptr;
    uint8_t* h_ik = nullptr;
    int32_t* h_cand = nullptr;
    int32_t* h_cand_n = nullptr;
    void free_all() {
        if (h_kv) { cudaFreeHost(h_kv); h_kv = nullptr; }
        if (h_ik) { cudaFreeHost(h_ik); h_ik = nullptr; }
        if (h_cand) { cudaFreeHost(h_cand); h_cand = nullptr; }
        if (h_cand_n) { cudaFreeHost(h_cand_n); h_cand_n = nullptr; }
    }
    ~PrefillRepHost() { free_all(); }
    bool ensure(size_t cap, uint64_t lat_b, uint64_t idx_b) {
        if (h_kv) return true;
        if (cudaMallocHost((void**) &h_kv, cap * lat_b) != cudaSuccess ||
            cudaMallocHost((void**) &h_ik, cap * idx_b) != cudaSuccess ||
            cudaMallocHost((void**) &h_cand, cap * kMaxCandBlocks * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost((void**) &h_cand_n, cap * sizeof(int32_t)) != cudaSuccess) {
            free_all();
            return false;
        }
        return true;
    }
};

}  // namespace basalt::models::deepseek41
