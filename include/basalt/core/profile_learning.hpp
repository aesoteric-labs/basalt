// include/basalt/core/profile_learning.hpp - learning an expert order between requests.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::core {

inline bool profile_save_due(bool enabled, double interval_min,
                             std::chrono::steady_clock::time_point saved_at,
                             std::chrono::steady_clock::time_point now) {
    if (!enabled || interval_min <= 0.0) return false;
    return now - saved_at >= std::chrono::duration<double, std::ratio<60>>(interval_min);
}

// Reorder a layer's startup ranking without changing the bytes of any prefix. In a mixed-rate pack
// a large expert moving ahead of a smaller one could otherwise change the number of slots that fit.
template <class Bytes>
void rank_by_lookups(std::vector<int32_t>& order, const uint64_t* counts, Bytes bytes) {
    std::map<uint64_t, std::vector<size_t>> by_size;
    for (size_t i = 0; i < order.size(); ++i) by_size[bytes(order[i])].push_back(i);
    for (const auto& entry : by_size) {
        const auto& positions = entry.second;
        std::vector<int32_t> experts;
        for (size_t i : positions) experts.push_back(order[i]);
        std::stable_sort(experts.begin(), experts.end(), [counts](int32_t a, int32_t b) { return counts[a] > counts[b]; });
        for (size_t i = 0; i < positions.size(); ++i) order[positions[i]] = experts[i];
    }
}

// Resolve --expert-profile-save against --model, shards, and an optional explicit --expert-profile.
// Only active under --serve; refuses to point at the model file (or its .tmp) so read-only model dirs
// and packs are never overwritten. An explicit --expert-profile takes precedence over the saved file.
template <class NonEmptyFile>
bool resolve_expert_profile_save(bool serve, const std::string& model_path,
                                 const std::vector<std::string>& model_shards,
                                 const std::string& save_path, double save_min,
                                 std::string& effective_profile, std::string& out_save,
                                 double& out_save_min, NonEmptyFile non_empty_file, std::string& err) {
    if (!serve || save_path.empty()) return true;
    const std::string tmp = save_path + ".tmp";
    auto collides = [&](const std::string& p) { return !p.empty() && (save_path == p || tmp == p); };
    if (collides(model_path) || std::any_of(model_shards.begin(), model_shards.end(), collides)) {
        err = "--expert-profile-save must not overwrite the model";
        return false;
    }
    out_save = save_path;
    out_save_min = save_min;
    if (effective_profile.empty() && non_empty_file(save_path)) effective_profile = save_path;
    return true;
}

}  // namespace basalt::core
