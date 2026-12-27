// include/basalt/kernels/dense_tc.hpp - dense projections of a decode/verify window on int8 tensor cores.
//
// y[c][r] = sum over the row's 32-value blocks of the format's float term on the block's exact integer dot with
// column c's q8_1 codes (mma.sync, 16 rows x 8 columns per tile).  Terms per block:
//   Q4_K / Q5_K   d8 * (d * sc * dot - dmin * m * sum)      (sum: the block's q8_1 code sum)
//   Q6_K          d * d8 * (sc0 * dot0 + sc1 * dot1)        (the two 16-value halves)
//   IQ4_XS        d * d8 * (ls - 32) * dot
//   IQ3_S         d * d8 * (1 + 2 * sc) * dot
//   Q3_K          d * d8 * ((sc0 - 32) * dot0 + (sc1 - 32) * dot1)   (the two 16-value halves)
//   Q2_0          d * d8 * dot                              (d per 64 values)
//   Q8_0          d * d8 * dot                              (the block's int32 dot is exact)
// The terms are the native kernels' math with fewer roundings, not their bits.  Every column is summed in one order
// fixed by the shape (n_in, n_out) alone, so a column's value does not depend on how many columns ride along or where
// it sits.
//
// Weights are the GGUF row-major blocks; x_q8_1 holds ncols columns of n_in / 32 q8_1 blocks.  n_in must be a
// multiple of 512 for dense_tc (and a multiple of 256 for dense_sk_q8), x_q8_1 4-byte aligned (16-byte aligned for
// dense_sk_q8).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

bool dense_tc_supported(int ggml_type, int n_in) noexcept;
/// The same for this call's shape and weights (non-null, 4-byte aligned weights, n_out >= 1).
bool dense_tc_supported(int ggml_type, int n_in, int n_out, const void* weights) noexcept;

void dense_tc(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* stream);

/// The kernel dense_tc takes for a shape, which fixes the order a row's sum is added in (a fused kernel that reproduces
/// one of them has these bits only where dense_tc takes that one): one, a block per 16-row tile; tile, whole tiles two
/// at a time in shared memory; split2 / split1, 512-value chunks over two warp groups or one; none, dense_tc does not
/// take the shape.
enum class DenseTcLayout { none, one, tile, split2, split1 };
DenseTcLayout dense_tc_layout(int ggml_type, int n_in, int n_out, const void* weights) noexcept;

/// Two projections of one input in one launch (whole 16-row tiles, the first matrix's then the second's; types as
/// above): each output is bitwise the same for every ncols and column.
bool dense_tc_pair_supported(int type0, int type1, int n_in) noexcept;
void dense_tc_pair(int type0, const void* w0, float* y0, int n_out0, int type1, const void* w1, float* y1, int n_out1,
                   const void* x_q8_1, int n_in, int ncols, void* stream);

/// The pair's options (bits): 2 each warp's x fragments in registers across its tiles (n_in <= 3072; the same sums),
/// 4 two warp-sum buffers where one block per SM, 16 early dependent launch on the preceding read.
int dense_tc_pair_mask();

/// One pass over int8-row weights for a window of any width (dense_sk.cu; past eight tokens on tensor cores): a warp a row,
/// y[t * n_out + r] the row's dot with token t's q8_1 row times the row's scale, the same bits for a token in any window.
/// w1 null: one matrix.  Not bit-stable against dense_tc.
bool dense_sk_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept;
void dense_sk(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in, int ncols,
              void* stream);

/// Tile configuration selected by `dense_sk_q8` for a single or paired Q8_0 projection.
enum class DenseSkQ8Config {
    M64N64,  ///< BM=64, BN=64, WM=4, WN=2, ST=2
    M64N32,  ///< BM=64, BN=32, WM=4, WN=1, ST=3
    M32N32,  ///< BM=32, BN=32, WM=2, WN=2, ST=2
    M32N16,  ///< BM=32, BN=16, WM=2, WN=2, ST=3
    M16N32,  ///< BM=16, BN=32, WM=1, WN=2, ST=3
};

/// Selects the `dense_sk_q8` tile shape from matrix row counts `(n0, n1)`, column count `ncols`, and device
/// `sm_count`. On high-SM devices (`sm_count >= 120`), splits `rows >= 4096` projections whose `BM=64` grid would
/// under-fill SMs (`ctas_64 < sm_count`) down to `BM=32` to double SM occupancy (using `BN=16` when `ncols <= 16`).
inline constexpr DenseSkQ8Config dense_sk_q8_pick_config(int n0, int n1, int ncols, int sm_count) noexcept {
    const int rows = n0 + n1;
    if (rows >= 4096) {
        if (ncols > 32) return DenseSkQ8Config::M64N64;
        const int ctas_64 = ((n0 + 63) / 64) + (n1 > 0 ? (n1 + 63) / 64 : 0);
        if (sm_count >= 120 && ctas_64 < sm_count) {
            return ncols <= 16 ? DenseSkQ8Config::M32N16 : DenseSkQ8Config::M32N32;
        }
        return DenseSkQ8Config::M64N32;
    }
    return ncols <= 32 ? DenseSkQ8Config::M16N32 : DenseSkQ8Config::M32N32;
}

/// Grid CTA count spawned by `dense_sk_q8` for `(n0, n1, ncols)` under `cfg`.
inline constexpr int dense_sk_q8_cta_count(int n0, int n1, int ncols, DenseSkQ8Config cfg) noexcept {
    const int bm = (cfg == DenseSkQ8Config::M64N64 || cfg == DenseSkQ8Config::M64N32) ? 64
                   : (cfg == DenseSkQ8Config::M16N32 ? 16 : 32);
    const int bn = cfg == DenseSkQ8Config::M64N64 ? 64 : (cfg == DenseSkQ8Config::M32N16 ? 16 : 32);
    const int gx = ((n0 + bm - 1) / bm) + (n1 > 0 ? (n1 + bm - 1) / bm : 0);
    const int gy = (ncols + bn - 1) / bn;
    return gx * gy;
}

/// Pure dispatch predicate for `dense_tc`: true when a wide Q8_0 call (`ncols > 8`) delegates to single-pass
/// `dense_sk_q8` instead of looping over 8-column `dense_tc_tile` passes.
inline constexpr bool dense_tc_uses_sk_q8(int ggml_type, int ncols, bool sk_q8_ok) noexcept {
    return ggml_type == 8 && ncols > 8 && sk_q8_ok;
}

/// Q8_0 projections on int8 tensor cores (dense_sk_q8.cu; any ncols >= 1, n_in a multiple of 256): matches dense_tc's
/// layout tree bit for bit whenever n_in is a multiple of 512.  w1 null: one matrix.
bool dense_sk_q8_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1,
                           const void* x) noexcept;
void dense_sk_q8(DenseTcLayout layout, const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1,
                 const void* x_q8_1, int n_in, int ncols, void* stream);

/// The 16-byte aligned `bytes` at w into L2 (bulk prefetches on sm_90+), as a kernel on the stream that lets the next
/// kernel in at once and ends after the kernel before it.
void dense_tc_l2_prefetch(const void* w, std::size_t bytes, void* stream);

/// Bitmask of projections enabled for dense_tc in the verify path.
int dense_tc_mask();
/// The weight types dense_tc takes: Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, Q3_K, Q2_0, Q8_0.
bool dense_tc_type_on(int ggml_type) noexcept;

}  // namespace basalt::kernels
