// include/basalt/kernels/q80_vhead.hpp - the two-stage Q8_0 verify head (2-bit int8 tensor-core proxy scoring + exact
// Q8_0 rescoring of rows near each column's top) for 1..64 columns at 10 or 20 super-blocks of 256 values per row
// (n_in = 256 * BPR), bitwise equal on rescored rows to native_mmvq (type 8, exact layout).
#pragma once

#include "basalt/kernels/vhead_cands.hpp"
#include "basalt/kernels/vhead_cert.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Widest column count q80_vhead accepts in a single call.
inline constexpr int kQ80VheadMaxCols = 64;

/// The verify head's 2-bit copy of all n rows of a Q8_0 head (10 or 20 256-value super-blocks per row, n a multiple
/// of 16), fitted as head_proxy.cuh fits them and laid out for int8 tensor-core scoring.
size_t q80_vproxy_bytes(int n_in, int64_t n);
void q80_vproxy_pack(const void* q80_rows, int n_in, int64_t n, void* proxy, void* stream);

/// The two-stage verify head for 1..kQ80VheadMaxCols columns: y[j * n_out + r] is row r's approximate logit from the
/// copy, except for the rows within a margin of column j's 64th largest approximate logit, which are rescored exactly
/// (the bits of native_mmvq type 8 exact layout), however many there are, so a column's logits do not depend on the
/// other columns. The sampler's top-k list and the argmax come from the exact rows; the other rows keep their
/// approximate logits, so log-probabilities stay finite. `scratch`: q80_vhead_scratch_bytes(), zeroed once before
/// first use (each call leaves it zeroed).
size_t q80_vhead_scratch_bytes();
bool q80_vhead_supported(int n_in, int n_out, int ncols);
/// `col_from` (device-readable, may be null: 0): the columns below it have their picks discarded, so they are left
/// approximate (no rescoring); at `ncols` or more nothing is scored and `y` is left as it was.
/// `cands` (optional, may be null): when non-null with `cap > 0`, also exports rescored `(row, exact_logit)` pairs.
void q80_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* scratch, void* stream, const int* col_from = nullptr, const VheadCandOut* cands = nullptr);

/// Device pointer to the per-column `VheadColCert[kQ80VheadMaxCols]` summary written inside `scratch` by `q80_vhead`.
const VheadColCert* q80_vhead_certs(const void* scratch);

}  // namespace basalt::kernels
