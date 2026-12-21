// include/basalt/kernels/vhead_cands.hpp - optional compact candidate output for two-stage verify heads.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Optional compact candidate buffer populated during the exact-rescore pass of `q80_vhead` / `q6k_vhead`.
/// When passed with `cap > 0` and non-null pointers, each rescored `(col, row)` pair is appended to
/// `ids[col * cap + k]` and `logits[col * cap + k]` while `count[col]` records the total rescored row count for
/// column `col` (values > `cap` signal overflow, in which case `y` still holds full-vocab logits for fallback).
struct VheadCandOut {
    int32_t* ids = nullptr;     ///< [ncols * cap] rescored vocab row indices (unordered)
    float* logits = nullptr;    ///< [ncols * cap] exact rescored logits matching `ids`
    uint32_t* count = nullptr;  ///< [ncols] total rescored rows per column (zeroed by the vhead call)
    int cap = 0;                ///< maximum candidates stored per column
};

}  // namespace basalt::kernels
