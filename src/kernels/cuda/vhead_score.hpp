// src/kernels/cuda/vhead_score.hpp - shared geometry, scratch layout, and 2-bit proxy scoring dispatch for
// q6k_vhead.cu and q80_vhead.cu. Host/device declarations only (no __global__ kernels).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace basalt::kernels::vhead_detail {

inline constexpr int kMaxCols = 64;
inline constexpr int QK = 256;
inline constexpr int Q8K = 32;
inline constexpr int WARP = 32;
inline constexpr int VHIST = 1024;          // bins per column of the disjoint-chunk maximum histogram
inline constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
inline constexpr int VRESCORE = 512;        // threads of a rescoring block
inline constexpr int VLIST = 8 * VRESCORE;  // its list: two scan steps of 4 rows per thread
inline constexpr float VDELTA = 4.0f;       // rescored: within this of the column's 64th best (approximate) logit
inline constexpr int VKEEP = 64;            // the sampler's widest list
inline constexpr int VTARGET = 2048;        // target disjoint tile-group maxima in the histogram (independent of SM count)

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[kMaxCols][VHIST];
    float thr[kMaxCols];
    unsigned done_score;
};

__host__ __device__ constexpr int v_xblk(int bpr) { return bpr * (QK / Q8K); }
__host__ __device__ constexpr int v_quads(int bpr) { return bpr * 2; }
__host__ __device__ constexpr int v_warps(int bpr) { return v_quads(bpr) / 5; }   // 5 quads (20 groups) per warp
__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
__host__ __device__ inline size_t vlevels_bytes(int bpr, int64_t n) { return vtiles(n) * (size_t) v_quads(bpr) * 32 * 16; }
__host__ __device__ inline size_t vproxy_bytes_bpr(int bpr, int64_t n) {
    return vlevels_bytes(bpr, n) + vtiles(n) * (size_t) v_quads(bpr) * 8 * 16;
}

constexpr int vhead_bpr(int n_in) {
    if (n_in <= 0 || (n_in % QK) != 0) return 0;
    const int bpr = n_in / QK;
    return (bpr == 10 || bpr == 20) ? bpr : 0;
}

inline bool vhead_shape_supported(int n_in, int n_out, int ncols) {
    return vhead_bpr(n_in) != 0 && n_out > 0 && n_out % 16 == 0 && n_out <= (1 << 18) && ncols >= 1 &&
           ncols <= kMaxCols;
}

int cur_device(const char* who);
std::mutex& vhead_mutex();

/// Primes shared-memory opt-in attributes and persistent grid size for `bpr` on the current device (safe to call
/// outside CUDA graph capture at pack time).
void vhead_score_prepare(int bpr);

/// Runs the 2-bit proxy scoring pass (`1..64` columns) into `y` and populates `vs->thr[0..ncols)` on stream `s`.
void vhead_score_run(int bpr, const void* proxy, const void* x_q8_1, float* y, int n_out, int ncols, VScratch* vs,
                     const int* col_from, cudaStream_t s);

}  // namespace basalt::kernels::vhead_detail
