// src/core/tier_reports.cpp - a session's reports over its expert tiers.
#include "basalt/core/tier_reports.hpp"

#include "basalt/core/expert_map.hpp"
#include "basalt/program/expert_spill.hpp"

namespace basalt::core {

model::ModelSession::ExpertCounts tier_counts(Tiers tiers) {
    model::ModelSession::ExpertCounts n;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.files += t->file_lookups();
    }
    return n;
}

std::vector<model::ModelSession::CardExperts> tier_cards(Tiers tiers) {
    std::vector<model::ModelSession::CardExperts> out;
    auto merge = [&](const ExpertTier::CardSlots& s) {
        for (auto& existing : out) {
            if (existing.device == s.device) {
                existing.slots += s.slots;
                existing.bytes += s.bytes;
                return;
            }
        }
        out.push_back({s.device, s.slots, s.bytes});
    };
    // Emit all primary compute cards first, then merge peer cards after them so split+peer reports canonical
    // [main, split, peer...] order instead of interleaving peers between compute cards.
    std::vector<std::vector<ExpertTier::CardSlots>> all;
    all.reserve(tiers.size());
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        all.push_back(t->slots_by_card());
        if (!all.back().empty()) merge(all.back()[0]);
    }
    for (const auto& cards : all)
        for (size_t i = 1; i < cards.size(); ++i) merge(cards[i]);
    return out;
}

bool tier_map(Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    for (ExpertTier* t : tiers) {
        if (!t) continue;
        std::vector<uint8_t> c_home;
        std::vector<uint32_t> c_look;
        t->expert_pairs(c_home, c_look);
        pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
        lookups.insert(lookups.end(), c_look.begin(), c_look.end());
        any = true;
    }
    total = (int64_t) pair_home.size();
    expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
    return any;
}

std::string tier_info_words(Tiers tiers, const std::string& kv) {
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        slots += (int64_t) t->gpu_slots();
        primary += (int64_t) t->slots();
        ram_mib += t->ram_bytes() >> 20;
        spill.experts += t->spill().experts;
        spill.total += t->spill().total;
        spill.bytes += t->spill().bytes;
        any = true;
    }
    if (!any) return {};
    return "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
           " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill);
}

}  // namespace basalt::core
