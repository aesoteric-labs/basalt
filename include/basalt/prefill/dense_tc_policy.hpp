// include/basalt/prefill/dense_tc_policy.hpp - sensitivity gating, architecture selection, and transient-slab
// sizing for dense prefill Tensor Core GEMMs. Header-only and CUDA-free so CPU tests can verify every rule.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::dense_tc {

enum class ProjRole : uint8_t {
    Other = 0,       ///< router, indexer, engram, wkv, etc.: always exact
    WqA,             ///< attn_q_a: always exact
    WqB,             ///< attn_q_b: TC-eligible
    WoA,             ///< attn_output_a (block-diagonal grouped): TC-eligible
    WoB,             ///< attn_output_b: TC-eligible
    SharedGateUp,    ///< ffn_gate_shexp / ffn_up_shexp: TC-eligible
    SharedDown,      ///< ffn_down_shexp: TC-eligible
};

enum class DenseTcBackend : uint8_t {
    None = 0,        ///< fall back transparently to prefill::mmq
    Q8Block32Mma,    ///< block-32 Q8_0 x Q8_1 mma.m16n8k32.s8 (0-ULP exact to block-32 Q8_0 x Q8_1, 36 KiB SMEM)
    Mxfp8CublasLt,   ///< transient-slab zero-VRAM Q8_0 -> MXFP8 (VEC32_UE8M0) cuBLASLt GEMM (sm_120/121)
};

inline constexpr int kGgmlTypeQ8_0 = 8;
inline constexpr int kMinTokensMxfp8 = 64;
inline constexpr int kMinTokensQ8Mma = 64;
inline constexpr int kMxfp8MaxSlabRows = 2048;
inline constexpr size_t kMxfp8MinLtWorkspace = 2ull << 20;
inline constexpr size_t kMxfp8PrefLtWorkspace = 4ull << 20;

/// True when `role` at `layer` may use transient MXFP8 quantization without hurting long-context quality:
/// layer 0 and sensitive projections (wq_a, wkv, router, indexer, engram) remain exact.
inline bool role_allows_mxfp8(ProjRole role, int layer) noexcept {
    if (layer <= 0) return false;
    switch (role) {
        case ProjRole::WqB:
        case ProjRole::WoA:
        case ProjRole::WoB:
        case ProjRole::SharedGateUp:
        case ProjRole::SharedDown:
            return true;
        default:
            return false;
    }
}

/// True when `role` may use the exact block-32 Q8_0 x Q8_1 Tensor Core kernel (0-ULP exact to block-32 Q8_0 x Q8_1,
/// never per-row W8A8). Safe on all layers including layer 0.
inline bool role_allows_q8_tc(ProjRole role) noexcept {
    switch (role) {
        case ProjRole::WqB:
        case ProjRole::WoA:
        case ProjRole::WoB:
        case ProjRole::SharedGateUp:
        case ProjRole::SharedDown:
            return true;
        default:
            return false;
    }
}

/// Selects the dense prefill Tensor Core backend for a single projection.
inline DenseTcBackend select_backend(ProjRole role, int layer, int weight_type, int rows, int cols, int n_tokens,
                                     int cc, bool reproducible) noexcept {
    if (weight_type != kGgmlTypeQ8_0 || rows <= 0 || cols <= 0 || n_tokens <= 0) return DenseTcBackend::None;
    // sm_120/sm_121: sensitivity-gated transient-slab Q8_0 -> MXFP8 cuBLASLt when not --reproducible.
    if (cc >= 120 && !reproducible && role_allows_mxfp8(role, layer) && n_tokens >= kMinTokensMxfp8 &&
        (rows % 128) == 0 && (cols % 128) == 0) {
        return DenseTcBackend::Mxfp8CublasLt;
    }
    // sm_80+ (including sm_86 and exact L0/--reproducible fallback on sm_120+): block-32 Q8_0 x Q8_1 TC.
    if (cc >= 80 && role_allows_q8_tc(role) && n_tokens >= kMinTokensQ8Mma && (rows % 64) == 0 && (cols % 256) == 0) {
        return DenseTcBackend::Q8Block32Mma;
    }
    return DenseTcBackend::None;
}

inline size_t align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

/// Byte size of the cuBLASLt VEC32_UE8M0 128x4 swizzled scale tensor for `rows` x `cols` (cols % 32 == 0).
inline size_t mxfp8_scale_bytes(int64_t rows, int64_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0;
    const int64_t r_pad = (rows + 127) & ~int64_t(127);
    const int64_t kb_pad = ((cols / 32) + 3) & ~int64_t(3);
    return (size_t) r_pad * (size_t) kb_pad;
}

/// Byte offset of logical scale element (row, kb) inside a cuBLASLt VEC32_UE8M0 128x4 swizzled scale tensor,
/// where `k_tiles = ceil((cols / 32) / 4)`.
inline size_t mxfp8_scale_offset_128x4(int64_t row, int64_t kb, int64_t k_tiles) noexcept {
    const int64_t r_tile = row >> 7;
    const int64_t r_in = row & 127;
    const int64_t sub_m = r_in >> 5;
    const int64_t r32 = r_in & 31;
    const int64_t k_tile = kb >> 2;
    const int64_t k4 = kb & 3;
    return (size_t) ((r_tile * k_tiles + k_tile) * 512 + r32 * 16 + sub_m * 4 + k4);
}

struct Mxfp8SlabPlan {
    int slab_rows = 0;           ///< rows transcoded per slab (multiple of 128; 0 if scratch is too small)
    size_t act_codes_bytes = 0;
    size_t act_scales_bytes = 0;
    size_t w_codes_bytes = 0;
    size_t w_scales_bytes = 0;
    size_t lt_ws_bytes = 0;
    size_t total_bytes = 0;
};

/// Plans transient MXFP8 slab buffers inside an existing `scratch_bytes` device workspace (zero extra VRAM).
inline Mxfp8SlabPlan plan_mxfp8_slab(int rows, int cols, int n_tokens, size_t scratch_bytes) noexcept {
    Mxfp8SlabPlan p;
    if (rows <= 0 || cols <= 0 || n_tokens <= 0 || (rows % 128) != 0 || (cols % 128) != 0) return p;
    const size_t act_c = align256((size_t) n_tokens * (size_t) cols);
    const size_t act_s = align256(mxfp8_scale_bytes(n_tokens, cols));
    const size_t act_total = act_c + act_s;
    if (scratch_bytes <= act_total + kMxfp8MinLtWorkspace) return p;

    const size_t rem_pref = scratch_bytes > act_total + kMxfp8PrefLtWorkspace
                                ? scratch_bytes - act_total - kMxfp8PrefLtWorkspace
                                : 0;
    const size_t per_128 = align256((size_t) 128 * (size_t) cols) + align256(mxfp8_scale_bytes(128, cols));
    if (per_128 == 0) return p;

    size_t lt_ws = kMxfp8PrefLtWorkspace;
    size_t w_budget = rem_pref;
    if (w_budget < per_128) {
        lt_ws = kMxfp8MinLtWorkspace;
        w_budget = scratch_bytes - act_total - lt_ws;
    }
    if (w_budget < per_128) return p;

    // Pick the largest multiple-of-128 slab <= min(rows, kMxfp8MaxSlabRows) that fits cleanly.
    const int cap = rows < kMxfp8MaxSlabRows ? rows : kMxfp8MaxSlabRows;
    int slab = (int) ((w_budget / per_128) * 128u);
    if (slab > cap) slab = cap;
    slab &= ~127;
    while (slab >= 128) {
        const size_t wc = align256((size_t) slab * (size_t) cols);
        const size_t ws = align256(mxfp8_scale_bytes(slab, cols));
        if (act_total + wc + ws + lt_ws <= scratch_bytes) {
            p.slab_rows = slab;
            p.act_codes_bytes = act_c;
            p.act_scales_bytes = act_s;
            p.w_codes_bytes = wc;
            p.w_scales_bytes = ws;
            p.lt_ws_bytes = lt_ws;
            p.total_bytes = act_total + wc + ws + lt_ws;
            return p;
        }
        slab -= 128;
    }
    return p;
}

}  // namespace basalt::prefill::dense_tc
