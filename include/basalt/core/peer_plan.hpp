// include/basalt/core/peer_plan.hpp - pure-CPU peer decode row compaction, Q8_1 compact wire quantization, and
// on-peer weighted top-K reduction planning (shared by PeerExperts and CPU unit tests).
#pragma once

#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core {

/// Compact plan for a peer GPU decode share covering resident (kind == 2) and fetched (kind == 3) entries.
/// - `active_tok[0..n_active)` lists only the distinct tokens that route to at least one peer expert, so inputs
///   cross PCIe only for `M_active <= n_tok` tokens.
/// - Expert groups reference compacted token indices `0..n_active-1`.
/// - When `weights != nullptr`, `reduce_*` defines a per-active-token CSR reduction over all peer entries (both
///   resident and fetched) in ascending router-slot order so the peer GPU returns `M_active` weighted rows instead of
///   `res_rows + fetch_rows` individual expert rows.
struct PeerActivePlan {
    int n_active = 0;
    int res_groups = 0;
    int res_rows = 0;
    int fetch_groups = 0;
    int fetch_rows = 0;
    bool reduce = false;

    std::vector<int32_t> active_tok;       ///< [n_active] compact token m -> original token t
    std::vector<int32_t> tok_to_compact;   ///< [n_tok] original token t -> compact token m (-1 if inactive)

    std::vector<int32_t> res_experts;      ///< [res_groups] distinct resident expert ids
    std::vector<int32_t> res_start;        ///< [res_groups + 1] CSR bounds into res_dst/res_tok/res_out_row
    std::vector<int32_t> res_dst;          ///< [res_rows] destination row in peer d_out_
    std::vector<int32_t> res_tok;          ///< [res_rows] compacted token index in [0, n_active)
    std::vector<int32_t> res_out_row;      ///< [res_rows] original entry index (for scatter mode)

    std::vector<int32_t> fetch_experts;    ///< [fetch_groups] distinct fetched expert ids
    std::vector<int32_t> fetch_start;      ///< [fetch_groups + 1] CSR bounds into fetch_dst/fetch_tok/fetch_out_row
    std::vector<int32_t> fetch_dst;        ///< [fetch_rows] destination row in peer d_out_ (offset by res_rows if reduce)
    std::vector<int32_t> fetch_tok;        ///< [fetch_rows] compacted token index in [0, n_active)
    std::vector<int32_t> fetch_out_row;    ///< [fetch_rows] original entry index (for scatter mode)

    std::vector<int32_t> reduce_start;     ///< [n_active + 1] CSR bounds into reduce_src/reduce_w
    std::vector<int32_t> reduce_src;       ///< [res_rows + fetch_rows] row index in peer d_out_
    std::vector<float> reduce_w;           ///< [res_rows + fetch_rows] router weight per peer entry
    std::vector<int32_t> reduce_dst;       ///< [n_active] destination row in output buffer
};

/// Builds a compacted active-token and optional weighted top-K reduction plan for one layer's peer share.
/// `kind` (may be null for an empty share) marks resident peer entries with 2 and fetched peer entries with 3.
/// When `weights` is non-null, builds per-token weighted reduction CSR in ascending `k` order; `reduce_dst_override`
/// (optional, length `n_tok`) overrides the output row index written for each active token `t` (default: `t`).
inline bool build_peer_active_plan(const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                                   const float* weights, const int32_t* reduce_dst_override, PeerActivePlan& out,
                                   std::string& err, int64_t max_entries = 1024) {
    out = PeerActivePlan{};
    if (n_tok < 0 || k < 0) {
        err = "peer plan: negative window dimensions";
        return false;
    }
    const int64_t n = n_tok * k;
    if (n > max_entries) {
        err = "peer plan: window too large";
        return false;
    }
    out.tok_to_compact.assign((size_t) n_tok, -1);
    out.res_start.push_back(0);
    out.fetch_start.push_back(0);
    out.reduce_start.push_back(0);
    if (!kind || n == 0) return true;

    // 1. Compact active tokens: only tokens with at least one kind == 2 or kind == 3 entry.
    for (int64_t t = 0; t < n_tok; ++t) {
        bool hit = false;
        for (int64_t j = 0; j < k; ++j) {
            const int32_t kd = kind[t * k + j];
            if (kd == 2 || kd == 3) {
                hit = true;
                break;
            }
        }
        if (hit) {
            out.tok_to_compact[(size_t) t] = out.n_active++;
            out.active_tok.push_back((int32_t) t);
        }
    }
    if (out.n_active == 0) return true;

    // Track each original entry's assigned row index in peer d_out_ (for building ascending-k reduction CSR).
    std::vector<int32_t> entry_to_dout((size_t) n, -1);

    // 2. Group resident entries (kind == 2) by distinct expert id in routing order.
    out.res_start.clear();
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] != 2) continue;
        bool seen = false;
        for (int64_t j = 0; j < i; ++j)
            if (kind[j] == 2 && ids[j] == ids[i]) { seen = true; break; }
        if (seen) continue;
        out.res_start.push_back(out.res_rows);
        out.res_experts.push_back(ids[i]);
        for (int64_t j = i; j < n; ++j) {
            if (kind[j] != 2 || ids[j] != ids[i]) continue;
            const int32_t row = out.res_rows++;
            out.res_dst.push_back(row);
            out.res_tok.push_back(out.tok_to_compact[(size_t) (j / k)]);
            out.res_out_row.push_back((int32_t) j);
            entry_to_dout[(size_t) j] = row;
        }
        ++out.res_groups;
    }
    out.res_start.push_back(out.res_rows);

    // 3. Group fetched entries (kind == 3) by distinct expert id in routing order.
    //    In reduction mode, place fetched rows right after resident rows in d_out_ so a single weighted reduction
    //    kernel sums both resident and fetched peer contributions per token in one PCIe write.
    const int32_t fetch_dst_base = weights != nullptr ? out.res_rows : 0;
    out.fetch_start.clear();
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] != 3) continue;
        bool seen = false;
        for (int64_t j = 0; j < i; ++j)
            if (kind[j] == 3 && ids[j] == ids[i]) { seen = true; break; }
        if (seen) continue;
        out.fetch_start.push_back(out.fetch_rows);
        out.fetch_experts.push_back(ids[i]);
        for (int64_t j = i; j < n; ++j) {
            if (kind[j] != 3 || ids[j] != ids[i]) continue;
            const int32_t local_row = out.fetch_rows++;
            const int32_t dst_row = fetch_dst_base + local_row;
            out.fetch_dst.push_back(dst_row);
            out.fetch_tok.push_back(out.tok_to_compact[(size_t) (j / k)]);
            out.fetch_out_row.push_back((int32_t) j);
            entry_to_dout[(size_t) j] = dst_row;
        }
        ++out.fetch_groups;
    }
    out.fetch_start.push_back(out.fetch_rows);

    // 4. Optional on-peer weighted top-K reduction CSR per active token (ascending k order for exact FP32 sum).
    if (weights != nullptr) {
        out.reduce = true;
        out.reduce_start.clear();
        out.reduce_start.reserve((size_t) out.n_active + 1);
        out.reduce_dst.reserve((size_t) out.n_active);
        const int total_rows = out.res_rows + out.fetch_rows;
        out.reduce_src.reserve((size_t) total_rows);
        out.reduce_w.reserve((size_t) total_rows);
        for (int m = 0; m < out.n_active; ++m) {
            const int32_t t = out.active_tok[(size_t) m];
            out.reduce_start.push_back((int32_t) out.reduce_src.size());
            out.reduce_dst.push_back(reduce_dst_override ? reduce_dst_override[t] : t);
            for (int64_t j = 0; j < k; ++j) {
                const int64_t entry = (int64_t) t * k + j;
                const int32_t dr = entry_to_dout[(size_t) entry];
                if (dr < 0) continue;
                out.reduce_src.push_back(dr);
                out.reduce_w.push_back(weights[entry]);
            }
        }
        out.reduce_start.push_back((int32_t) out.reduce_src.size());
    }
    return true;
}

/// CPU Q8_1 row quantizer matching GPU `q8_1_store` (36 bytes per 32 floats: { f16 d, f16 s, int8 qs[32] })
/// using the same 5-step butterfly tree sum and finite half clamp (kHalfMax = 65504.0f).
inline void quantize_q8_1_row_cpu(const float* x, uint8_t* out, int64_t n_cols) {
    constexpr float kHalfMax = 65504.0f;
    const auto finite_half = [](float v) -> float {
        return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
    };
    const int64_t nb = n_cols / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* src = x + b * 32;
        float amax = 0.0f;
        float s[32];
        for (int j = 0; j < 32; ++j) {
            const float v = src[j];
            amax = std::fmax(amax, std::fabs(v));
            s[j] = v;
        }
        // Butterfly warp reduction order (offset 16, 8, 4, 2, 1) matching __shfl_xor_sync in q8_1_store.
        for (int o = 16; o > 0; o >>= 1) {
            float nxt[32];
            for (int j = 0; j < 32; ++j) nxt[j] = s[j] + s[j ^ o];
            std::memcpy(s, nxt, sizeof(s));
        }
        const float d = finite_half(amax / 127.0f);
        const uint16_t d16 = basalt::kernels::f16_from_f32(d);
        const uint16_t s16 = basalt::kernels::f16_from_f32(finite_half(s[0]));
        uint8_t* blk = out + (size_t) b * 36;
        std::memcpy(blk + 0, &d16, 2);
        std::memcpy(blk + 2, &s16, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(blk + 4);
        if (amax == 0.0f) {
            std::memset(qs, 0, 32);
        } else {
            for (int j = 0; j < 32; ++j) {
                const float q = std::roundf(src[j] / d);
                qs[j] = (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
            }
        }
    }
}

/// CPU reference for on-peer weighted top-K reduction: exact FP32 accumulation in CSR order.
inline void peer_reduce_reference_cpu(const PeerActivePlan& plan, const float* d_out, int64_t width, float* dst) {
    if (!plan.reduce) return;
    for (int m = 0; m < plan.n_active; ++m) {
        const int lo = plan.reduce_start[(size_t) m];
        const int hi = plan.reduce_start[(size_t) m + 1];
        float* row_dst = dst + (size_t) plan.reduce_dst[(size_t) m] * (size_t) width;
        for (int64_t c = 0; c < width; ++c) {
            float acc = 0.0f;
            for (int j = lo; j < hi; ++j) {
                acc = std::fmaf(plan.reduce_w[(size_t) j],
                                d_out[(size_t) plan.reduce_src[(size_t) j] * (size_t) width + (size_t) c], acc);
            }
            row_dst[c] = acc;
        }
    }
}

}  // namespace basalt::core
