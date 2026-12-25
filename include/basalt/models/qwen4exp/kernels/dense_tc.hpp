// include/basalt/models/qwen4exp/kernels/dense_tc.hpp - shared dense_tc declarations plus the W8A8 activation plane
// helpers used by qwen4exp's int8 output head.
#pragma once

#include "basalt/kernels/dense_tc.hpp"

#include <cstddef>

namespace basalt::kernels {

/// The window's activation rows (n_in floats each) quantized once to a per-token int8 plane kept for `key` (the q8_1
/// buffer the W8A8 head names: i8p_head.hpp reads that plane).
void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream);
/// The bytes of a row-scaled int8 plane of n_out rows of n_in.
std::size_t w8a8_plane_bytes(long long n_out, int n_in);
/// The plane w8a8_quantize last rounded for `key` (codes [ncols][n_in], then the column scales); it must hold ncols
/// columns of n_in.  The check reads the last host-side call, a graph capture's for a captured quantize: a reader
/// outside that graph rounds the plane again first.
const void* w8a8_act(const void* key, int n_in, int ncols);

}  // namespace basalt::kernels
