// src/program/serve/batch_admit_plan.hpp - pure host planning for multi-prompt coalesced prefill admission (BGENM).
// Header-only and CUDA-free so host unit tests drive every packing, refusal, and header-parsing invariant directly.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::serve {

/// One ready prompt segment eligible for coalesced prefill scheduling.
struct BatchAdmitItem {
    int member = 0;         ///< index in the BGENM request list
    int slot = 0;           ///< target batch slot
    int64_t tokens = 0;     ///< uncached tokens for the current prefill wave
};

/// Result of parsing a `BGENM <M>[ more=1]` header line.
struct BgenmHeader {
    bool ok = false;
    int count = 0;
    bool more = false;
};

/// Parses `BGENM <M>[ more=1]`, validating `1 <= M <= max_slots`.
inline BgenmHeader parse_bgenm_header(std::string_view line, int max_slots) {
    BgenmHeader out;
    if (line.rfind("BGENM ", 0) != 0) return out;
    std::string rest(line.substr(6));
    for (size_t pos = 0; (pos = rest.find(" more=1", pos)) != std::string::npos;) {
        if (pos + 7 == rest.size() || rest[pos + 7] == ' ') {
            out.more = true;
            rest.erase(pos, 7);
            break;
        }
        pos += 7;
    }
    const char* p = rest.c_str();
    while (*p == ' ') ++p;
    if (*p == '\0') return out;
    char* end = nullptr;
    const long m = std::strtol(p, &end, 10);
    if (end == p) return out;
    while (*end == ' ') ++end;
    if (*end != '\0') return out;
    if (m < 1 || (max_slots > 0 && m > max_slots)) return out;
    out.ok = true;
    out.count = (int) m;
    return out;
}

/// Greedily packs ready segments into waves whose combined token count does not exceed `cap`.
/// Segments with `tokens > cap` (or when `cap <= 0`) stay isolated in single-element waves so they fall straight
/// through the single-prompt chunked path without blocking smaller siblings from coalescing.
/// Preserves relative order within each wave and guarantees every valid item (`tokens > 0`) appears in exactly one wave.
inline std::vector<std::vector<int>> plan_prefill_waves(const std::vector<BatchAdmitItem>& items, int cap) {
    std::vector<std::vector<int>> waves;
    if (items.empty()) return waves;
    std::vector<uint8_t> placed(items.size(), 0);
    for (size_t i = 0; i < items.size(); ++i) {
        if (placed[i] || items[i].tokens <= 0) continue;
        if (cap <= 0 || items[i].tokens > cap) {
            placed[i] = 1;
            waves.push_back({items[i].member});
            continue;
        }
        std::vector<int> wave;
        int64_t sum = 0;
        for (size_t j = i; j < items.size(); ++j) {
            if (placed[j] || items[j].tokens <= 0 || items[j].tokens > cap) continue;
            if (sum + items[j].tokens <= cap) {
                placed[j] = 1;
                wave.push_back(items[j].member);
                sum += items[j].tokens;
            }
        }
        if (!wave.empty()) waves.push_back(std::move(wave));
    }
    return waves;
}

/// True when a planned wave should execute through `ModelSession::prefill_batch()` instead of solo `prefill_chunk()`.
inline bool should_coalesce_wave(size_t wave_members, int64_t wave_tokens, int cap) {
    return wave_members >= 2 && cap > 0 && wave_tokens > 0 && wave_tokens <= cap;
}

enum class AdmitRefusalKind {
    Wait,           ///< emit `BWAIT <slot>`: active or co-admitted work will free KV room when it finishes
    ContextKvRoom,  ///< emit `context_kv_room` error: nothing is running or admitted that could ever free room
};

/// Decides whether a KV-pool refusal for a member inside `BGENM` should answer `BWAIT <slot>` or a hard
/// `context_kv_room` error. If either an existing slot is running OR an earlier member in the same `BGENM` already
/// secured KV backing (and will run), the refused member waits instead of failing outright.
inline AdmitRefusalKind decide_admit_refusal(bool batch_running, int prior_admitted_in_batch) {
    return (batch_running || prior_admitted_in_batch > 0) ? AdmitRefusalKind::Wait : AdmitRefusalKind::ContextKvRoom;
}

}  // namespace basalt::program::serve
