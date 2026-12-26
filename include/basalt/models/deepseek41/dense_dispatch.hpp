// include/basalt/models/deepseek41/dense_dispatch.hpp - Q8_0 Tensor Core dense dispatch policy and helpers shared by
// DeepSeek-V4.1 attention, shared expert, Engram, and drafter paths.
//
// Keeps every Q8_0 column bitwise invariant across window widths (T = 1..64) on sm_80+ GPUs by matching dense_tc's
// layout tree in dense_sk_q8 for wide windows and using dense_sk_q8(split1) for n_in % 512 != 0 (n_in % 256 == 0).
#pragma once

#include "basalt/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

constexpr int kDs41Q80Type = 8;
constexpr int kDs41Mxfp8Type = 46;
constexpr int kDs41DenseTcMaxCols = 8;

enum class Ds41DenseOp {
    NativeMmvq,
    DenseTc,
    DenseSkQ8Split1,
};

enum class Ds41DensePairOp {
    Separate,
    Mxfp8Pair,
    DenseTcPair,
    DenseSkQ8Pair,
};

/// Pure dispatch decision for a single dense projection (CPU-testable without CUDA).
inline Ds41DenseOp ds41_dense_plan(int type, int n_in, int n_out, int ncols, bool has_sk_q8, bool has_tc) noexcept {
    if (type != kDs41Q80Type || n_in <= 0 || n_out < 1 || ncols < 1 || !has_sk_q8) return Ds41DenseOp::NativeMmvq;
    if (has_tc && (n_in % 512) == 0) return Ds41DenseOp::DenseTc;
    if ((n_in % 256) == 0) return Ds41DenseOp::DenseSkQ8Split1;
    return Ds41DenseOp::NativeMmvq;
}

/// Pure dispatch decision for two dense projections sharing one Q8_1 input (CPU-testable without CUDA).
inline Ds41DensePairOp ds41_dense_pair_plan(int type0, int type1, int n_in, int n_out0, int n_out1, int ncols,
                                            bool has_tc_pair, bool has_sk_q8, bool same_tc_layout) noexcept {
    if (n_in <= 0 || n_out0 < 1 || n_out1 < 1 || ncols < 1) return Ds41DensePairOp::Separate;
    if (type0 == kDs41Mxfp8Type && type1 == kDs41Mxfp8Type && n_out0 == n_out1) return Ds41DensePairOp::Mxfp8Pair;
    if (type0 != kDs41Q80Type || type1 != kDs41Q80Type || !has_sk_q8) return Ds41DensePairOp::Separate;
    if (ncols <= kDs41DenseTcMaxCols) return has_tc_pair ? Ds41DensePairOp::DenseTcPair : Ds41DensePairOp::Separate;
    if ((n_in % 512) == 0) return same_tc_layout ? Ds41DensePairOp::DenseSkQ8Pair : Ds41DensePairOp::Separate;
    if ((n_in % 256) == 0) return Ds41DensePairOp::DenseSkQ8Pair;
    return Ds41DensePairOp::Separate;
}

/// Single dense projection: routes Q8_0 matrices onto int8 Tensor Cores (dense_tc for n_in % 512 == 0, which
/// auto-promotes wide windows to dense_sk_q8 with the same layout tree; dense_sk_q8(split1) for n_in % 256 == 0),
/// falling back to native_mmvq for other quantization formats or devices without int8 tensor cores.
inline void ds41_dense_proj(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                            void* stream) {
    const bool sk_ok = type == kDs41Q80Type &&
                       kernels::dense_sk_q8_supported(n_in, ncols, n_out, 0, w, nullptr, x_q8_1);
    const bool tc_ok = sk_ok && kernels::dense_tc_supported(type, n_in, n_out, w);
    switch (ds41_dense_plan(type, n_in, n_out, ncols, sk_ok, tc_ok)) {
        case Ds41DenseOp::DenseTc:
            kernels::dense_tc(type, w, x_q8_1, y, n_in, n_out, ncols, stream);
            return;
        case Ds41DenseOp::DenseSkQ8Split1:
            kernels::dense_sk_q8(kernels::DenseTcLayout::split1, w, y, n_out, nullptr, nullptr, 0, x_q8_1, n_in, ncols,
                                 stream);
            return;
        case Ds41DenseOp::NativeMmvq:
            kernels::native_mmvq(type, w, x_q8_1, y, n_in, n_out, ncols, stream);
            return;
    }
}

/// True when `ds41_dense_proj_pair` fuses `(w0, w1)` into a single kernel launch for this shape and window width.
inline bool ds41_dense_proj_pair_fuses(int type0, int type1, int n_in, int n_out0, int n_out1, int ncols,
                                       const void* w0, const void* w1, const void* x_q8_1) noexcept {
    if (type0 == kDs41Mxfp8Type && type1 == kDs41Mxfp8Type && n_out0 == n_out1) return true;
    if (type0 != kDs41Q80Type || type1 != kDs41Q80Type) return false;
    const bool sk_ok = kernels::dense_sk_q8_supported(n_in, ncols, n_out0, n_out1, w0, w1, x_q8_1);
    if (!sk_ok) return false;
    const bool tc_pair = kernels::dense_tc_pair_supported(type0, type1, n_in);
    bool same_lay = false;
    if (ncols > kDs41DenseTcMaxCols && (n_in % 512) == 0 && kernels::dense_tc_supported(type0, n_in, n_out0, w0) &&
        kernels::dense_tc_supported(type1, n_in, n_out1, w1)) {
        const kernels::DenseTcLayout l0 = kernels::dense_tc_layout(type0, n_in, n_out0, w0);
        const kernels::DenseTcLayout l1 = kernels::dense_tc_layout(type1, n_in, n_out1, w1);
        same_lay = l0 != kernels::DenseTcLayout::none && l0 == l1;
    }
    return ds41_dense_pair_plan(type0, type1, n_in, n_out0, n_out1, ncols, tc_pair, sk_ok, same_lay) !=
           Ds41DensePairOp::Separate;
}

/// Paired dense projections sharing `x_q8_1`: fuses MXFP8 pairs via native_mxfp8_mmvq_pair, Q8_0 narrow pairs via
/// dense_tc_pair when shared memory fits, and Q8_0 wide pairs (ncols > 8) via dense_sk_q8 when both matrices share
/// the same layout tree; otherwise dispatches two `ds41_dense_proj` calls.
inline void ds41_dense_proj_pair(int type0, const void* w0, float* y0, int n_out0, int type1, const void* w1, float* y1,
                                 int n_out1, const void* x_q8_1, int n_in, int ncols, void* stream) {
    const bool sk_ok = type0 == kDs41Q80Type && type1 == kDs41Q80Type &&
                       kernels::dense_sk_q8_supported(n_in, ncols, n_out0, n_out1, w0, w1, x_q8_1);
    const bool tc_pair = sk_ok && kernels::dense_tc_pair_supported(type0, type1, n_in);
    kernels::DenseTcLayout lay = kernels::DenseTcLayout::split1;
    bool same_lay = false;
    if (sk_ok && ncols > kDs41DenseTcMaxCols && (n_in % 512) == 0 &&
        kernels::dense_tc_supported(type0, n_in, n_out0, w0) && kernels::dense_tc_supported(type1, n_in, n_out1, w1)) {
        const kernels::DenseTcLayout l0 = kernels::dense_tc_layout(type0, n_in, n_out0, w0);
        const kernels::DenseTcLayout l1 = kernels::dense_tc_layout(type1, n_in, n_out1, w1);
        if (l0 != kernels::DenseTcLayout::none && l0 == l1) {
            lay = l0;
            same_lay = true;
        }
    }
    switch (ds41_dense_pair_plan(type0, type1, n_in, n_out0, n_out1, ncols, tc_pair, sk_ok, same_lay)) {
        case Ds41DensePairOp::Mxfp8Pair:
            kernels::native_mxfp8_mmvq_pair(w0, w1, x_q8_1, y0, y1, n_in, n_out0, ncols, stream);
            return;
        case Ds41DensePairOp::DenseTcPair:
            kernels::dense_tc_pair(type0, w0, y0, n_out0, type1, w1, y1, n_out1, x_q8_1, n_in, ncols, stream);
            return;
        case Ds41DensePairOp::DenseSkQ8Pair:
            kernels::dense_sk_q8(lay, w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, stream);
            return;
        case Ds41DensePairOp::Separate:
            ds41_dense_proj(type0, w0, x_q8_1, y0, n_in, n_out0, ncols, stream);
            ds41_dense_proj(type1, w1, x_q8_1, y1, n_in, n_out1, ncols, stream);
            return;
    }
}

/// Bulk-prefetches a Q8_0 dense matrix into L2 on sm_90+ (no-op below sm_90 or on non-Q8_0 weights).
inline void ds41_l2_prefetch_q8(int type, const void* w, size_t bytes, void* stream) {
    if (type == kDs41Q80Type && w && bytes >= 16) kernels::dense_tc_l2_prefetch(w, bytes, stream);
}

}  // namespace basalt::models::deepseek41
