// src/models/deepseek41/dspark_kernels.cu - device kernels of the DSpark drafter (see dspark_kernels.hpp).
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/dspark_sample_dev.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

using namespace dspark_dev;

constexpr int kLatentW = 512;
constexpr int kRopeW = 64;

__device__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

__global__ void k_kv_rope(const float* raw, const float* __restrict__ norm_w,
                          const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                          float* __restrict__ kv_out, __half* __restrict__ ring, int ring_slots) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ float sh[kLatentW];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const float v = raw[(size_t) t * kLatentW + c];
    const float ss = block_sum(v * v, red);
    const float y = v * (1.0f / sqrtf(ss / kLatentW + eps)) * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatentW - kRopeW) {
        const int p = (c - (kLatentW - kRopeW)) >> 1;
        const float x0 = sh[kLatentW - kRopeW + 2 * p], x1 = sh[kLatentW - kRopeW + 2 * p + 1];
        float s, co;
        sincosf((float) pos[t] * freq[p], &s, &co);
        o = (c & 1) ? x0 * s + x1 * co : x0 * co - x1 * s;
    }
    if (kv_out) kv_out[(size_t) t * kLatentW + c] = o;
    if (ring) {
        const size_t dst_row = ring_slots > 0 ? (size_t) (pos[t] % ring_slots) : (size_t) t;
        ring[dst_row * kLatentW + c] = __float2half(o);
    }
}

__global__ void k_hc_mean(const float* x, int n, float* __restrict__ out, int out_stride) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t r = blockIdx.y;
    if (i >= n) return;
    const float* row = x + r * 4 * n;
    out[r * out_stride + i] = (row[i] + row[n + i] + row[2 * n + i] + row[3 * n + i]) * 0.25f;
}

__device__ __forceinline__ void hc_mean_dev_stage(int i, size_t r, const float* x, float* const* row_dst,
                                                  int slot_off, int n) {
    if (i >= n) return;
    float* dst = row_dst[r];
    if (!dst) return;
    const float* row = x + r * 4 * n;
    dst[(size_t) slot_off + i] = (row[i] + row[n + i] + row[2 * n + i] + row[3 * n + i]) * 0.25f;
}

__global__ void k_hc_mean_dev(const float* x, float* const* row_dst, int slot_off, int n) {
    hc_mean_dev_stage((int) (blockIdx.x * blockDim.x + threadIdx.x), (size_t) blockIdx.y, x, row_dst, slot_off, n);
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__global__ void k_markov_gather(const uint16_t* __restrict__ w1, const int32_t* __restrict__ tok,
                                float* __restrict__ out) {
    out[threadIdx.x] = bf16f(w1[(size_t) tok[0] * kMarkovRank + threadIdx.x]);
}

__global__ void k_markov_gather_batch(const uint16_t* __restrict__ w1, const int32_t* __restrict__ dtok_batch,
                                      int tok_stride, int step_i, float* __restrict__ out) {
    const int s = blockIdx.x;
    const int32_t tok = dtok_batch[(size_t) s * tok_stride + step_i];
    out[(size_t) s * kMarkovRank + threadIdx.x] = bf16f(w1[(size_t) tok * kMarkovRank + threadIdx.x]);
}

// One warp per vocab row; a lane takes 8 consecutive ranks (one 16-byte load).
__global__ void k_markov_bias(const uint16_t* __restrict__ w2, const float* __restrict__ w1p,
                              const float* __restrict__ logits, int n_vocab, float* __restrict__ col) {
    __shared__ float p[kMarkovRank];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) p[i] = w1p[i];
    __syncthreads();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= n_vocab) return;
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) warp * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += __uint_as_float(words[j] << 16) * p[lane * 8 + 2 * j];
        s += __uint_as_float(words[j] & 0xffff0000u) * p[lane * 8 + 2 * j + 1];
    }
    s = warp_sum(s);
    if (lane == 0) col[warp] = logits[warp] + s;
}

// One warp per vocab row; shares a single load of `w2[warp]` across `n_slots <= kDsparkMaxBatchSlots` slots.
__global__ void k_markov_bias_batch(const uint16_t* __restrict__ w2, const float* __restrict__ w1p_batch,
                                    const float* __restrict__ logits, int n_vocab, int n_slots, int slot_logit_rows,
                                    int step_i, float* __restrict__ col_batch) {
    __shared__ float p[kDsparkMaxBatchSlots][kMarkovRank];
    const int total = n_slots * kMarkovRank;
    for (int i = threadIdx.x; i < total; i += blockDim.x) p[i / kMarkovRank][i % kMarkovRank] = w1p_batch[i];
    __syncthreads();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= n_vocab) return;
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) warp * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[2 * j] = __uint_as_float(words[j] << 16);
        wv[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
    }
    const float* log_p = logits + ((size_t) step_i * n_vocab + warp);
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;
    float* col_p = col_batch + warp;
#pragma unroll 1
    for (int s = 0; s < n_slots; ++s) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += wv[2 * j] * p[s][lane * 8 + 2 * j];
            acc += wv[2 * j + 1] * p[s][lane * 8 + 2 * j + 1];
        }
        acc = warp_sum(acc);
        if (lane == 0) *col_p = *log_p + acc;
        log_p += log_stride;
        col_p += (size_t) n_vocab;
    }
}

__global__ void k_conf(const float* __restrict__ w, const float* __restrict__ h, const float* __restrict__ w1p,
                       int n_hidden, float* __restrict__ out) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n_hidden; i += blockDim.x) s += w[i] * h[i];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) s += w[n_hidden + i] * w1p[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0) *out = 1.f / (1.f + expf(-s));
}

__global__ void k_conf_batch(const float* __restrict__ w, const float* __restrict__ hcout, int h_rows_per_slot,
                             int step_i, const float* __restrict__ w1p_batch, int n_hidden, int conf_stride,
                             float* __restrict__ dconf_batch) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    const float* h = hcout + ((size_t) s * h_rows_per_slot + step_i) * n_hidden;
    const float* w1p = w1p_batch + (size_t) s * kMarkovRank;
    float sum = 0.f;
    for (int i = threadIdx.x; i < n_hidden; i += blockDim.x) sum += w[i] * h[i];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) sum += w[n_hidden + i] * w1p[i];
    sum = block_sum(sum, red);
    if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-sum));
}

__global__ void k_argmax_batch(const float* __restrict__ col_batch, int n_vocab, int32_t* __restrict__ dtok_batch,
                               int tok_stride, int dst_offset, BatchArgmaxWs* __restrict__ ws_all) {
    const int s = (int) blockIdx.y;
    dspark_argmax_slot_dev(col_batch + (size_t) s * n_vocab, n_vocab,
                           dtok_batch + (size_t) s * tok_stride + dst_offset, ws_all + s);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void dspark_kv_rope(const float* raw, const float* norm_w, const int32_t* pos, int n_tokens, float eps,
                    const float* rope_freq, float* kv_out, uint16_t* ring, int ring_slots, void* stream) {
    kernels::launch_pdl(k_kv_rope, dim3(n_tokens), dim3(kLatentW), 0, (cudaStream_t) stream, raw, norm_w, pos, eps,
                        rope_freq, kv_out, reinterpret_cast<__half*>(ring), ring_slots);
    check("dspark_kv_rope");
}

namespace {
// Block (column group, row): x's row as four streams, cur's row as stream 0; the first block copies the metadata.
__global__ void k_block_inputs(const int32_t* __restrict__ meta, int n_meta, const float4* __restrict__ emb,
                               const float4* __restrict__ mask, int n4, int32_t* __restrict__ dmeta, float4* __restrict__ x,
                               float4* __restrict__ cur) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0 && blockIdx.x == 0)
        for (int j = threadIdx.x; j < n_meta; j += blockDim.x) dmeta[j] = meta[j];
    if (i >= n4) return;
    const float4* src = r == 0 ? emb : mask + (size_t) (r - 1) * 4 * n4;
    float4* xr = x + (size_t) r * 4 * n4;
    const float4 v0 = src[i];
    xr[i] = v0;
    for (int s = 1; s < 4; ++s) xr[(size_t) s * n4 + i] = r == 0 ? v0 : src[(size_t) s * n4 + i];
    cur[(size_t) r * n4 + i] = v0;
}

__global__ void k_block_inputs_batch(const int32_t* __restrict__ meta, int meta_stride, const float4* __restrict__ emb,
                                     const float4* __restrict__ mask, int n4, int rows_per_slot,
                                     int32_t* __restrict__ dmeta, int32_t* __restrict__ dpos_flat,
                                     int32_t* __restrict__ dsel_flat, int32_t* __restrict__ dlive_slot,
                                     int32_t* __restrict__ dtok_batch, float4* __restrict__ x, float4* __restrict__ cur) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int s = r / rows_per_slot;
    const int t = r % rows_per_slot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0 && blockIdx.x == 0) {
        const int32_t* sm = meta + (size_t) s * meta_stride;
        int32_t* dm = dmeta + (size_t) s * meta_stride;
        for (int j = threadIdx.x; j < meta_stride; j += blockDim.x) dm[j] = sm[j];
        if ((int) threadIdx.x < rows_per_slot) dpos_flat[(size_t) s * rows_per_slot + threadIdx.x] = sm[threadIdx.x];
        const int sel_count = rows_per_slot * rows_per_slot;
        for (int j = threadIdx.x; j < sel_count; j += blockDim.x)
            dsel_flat[(size_t) s * sel_count + j] = sm[4 * rows_per_slot + j];
        if (threadIdx.x == 0) {
            dlive_slot[s] = sm[4 * rows_per_slot + sel_count];
            dtok_batch[(size_t) s * (rows_per_slot + 1)] = sm[4 * rows_per_slot + sel_count + 1];
        }
    }
    if (i >= n4) return;
    const float4* src = t == 0 ? emb + (size_t) s * n4 : mask + (size_t) (t - 1) * 4 * n4;
    float4* xr = x + (size_t) r * 4 * n4;
    const float4 v0 = src[i];
    xr[i] = v0;
    for (int st_i = 1; st_i < 4; ++st_i) xr[(size_t) st_i * n4 + i] = t == 0 ? v0 : src[(size_t) st_i * n4 + i];
    cur[(size_t) r * n4 + i] = v0;
}

__global__ void k_compact_rows(const float4* src, int src_rows_per_slot, int dst_rows_per_slot, int n4,
                               float4* __restrict__ dst) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int s = r / dst_rows_per_slot;
    const int t = r % dst_rows_per_slot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    dst[(size_t) r * n4 + i] = src[((size_t) s * src_rows_per_slot + t) * n4 + i];
}

__global__ void k_fill_positions(int32_t* pos, int64_t pos0, int n) {
    if ((int) threadIdx.x < n) pos[threadIdx.x] = (int32_t) (pos0 + threadIdx.x);
}

// Block (row, stage): one row of 512 fp16 values, 8 a thread.
__global__ void k_commit_rows(const uint4* __restrict__ staged, int stage_slots, uint4* ring0, uint4* ring1, uint4* ring2,
                              int ring_slots, int64_t pos0) {
    const int64_t p = pos0 + blockIdx.x;
    const int l = blockIdx.y;
    uint4* ring = l == 0 ? ring0 : l == 1 ? ring1 : ring2;
    constexpr int kWords = kLatentW * 2 / 16;
    const uint4* src = staged + ((size_t) l * stage_slots + (size_t) (p % stage_slots)) * kWords;
    ring[(size_t) (p % ring_slots) * kWords + threadIdx.x] = src[threadIdx.x];
}
}  // namespace

void dspark_block_inputs(const int32_t* meta, int n_meta, const float* emb, const float* mask, int n, int rows,
                         int32_t* dmeta, float* x, float* cur, void* stream) {
    const int n4 = n / 4;
    kernels::launch_pdl(k_block_inputs, dim3((unsigned) ((n4 + 255) / 256), (unsigned) rows), dim3(256), 0,
                        (cudaStream_t) stream, meta, n_meta, reinterpret_cast<const float4*>(emb),
                        reinterpret_cast<const float4*>(mask), n4, dmeta, reinterpret_cast<float4*>(x),
                        reinterpret_cast<float4*>(cur));
    check("dspark_block_inputs");
}

void dspark_block_inputs_batch(const int32_t* meta, int meta_stride, int n_slots, const float* emb, const float* mask,
                               int n, int rows_per_slot, int32_t* dmeta, int32_t* dpos_flat, int32_t* dsel_flat,
                               int32_t* dlive_slot, int32_t* dtok_batch, float* x, float* cur, void* stream) {
    const int n4 = n / 4;
    const int total_rows = n_slots * rows_per_slot;
    kernels::launch_pdl(k_block_inputs_batch, dim3((unsigned) ((n4 + 255) / 256), (unsigned) total_rows), dim3(256), 0,
                        (cudaStream_t) stream, meta, meta_stride, reinterpret_cast<const float4*>(emb),
                        reinterpret_cast<const float4*>(mask), n4, rows_per_slot, dmeta, dpos_flat, dsel_flat,
                        dlive_slot, dtok_batch, reinterpret_cast<float4*>(x), reinterpret_cast<float4*>(cur));
    check("dspark_block_inputs_batch");
}

void dspark_compact_rows(const float* src, int n_slots, int src_rows_per_slot, int dst_rows_per_slot, int n,
                         float* dst, void* stream) {
    const int n4 = n / 4;
    const int total_rows = n_slots * dst_rows_per_slot;
    kernels::launch_pdl(k_compact_rows, dim3((unsigned) ((n4 + 255) / 256), (unsigned) total_rows), dim3(256), 0,
                        (cudaStream_t) stream, reinterpret_cast<const float4*>(src), src_rows_per_slot,
                        dst_rows_per_slot, n4, reinterpret_cast<float4*>(dst));
    check("dspark_compact_rows");
}

void dspark_fill_positions(int32_t* pos, int64_t pos0, int n, void* stream) {
    if (n <= 0) return;
    k_fill_positions<<<1, 1024, 0, (cudaStream_t) stream>>>(pos, pos0, n);
    check("dspark_fill_positions");
}

void dspark_commit_rows(const uint16_t* staged, int stage_slots, uint16_t* ring0, uint16_t* ring1, uint16_t* ring2,
                        int ring_slots, int64_t pos0, int n, void* stream) {
    if (n <= 0) return;
    k_commit_rows<<<dim3((unsigned) n, 3), kLatentW * 2 / 16, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(staged), stage_slots, reinterpret_cast<uint4*>(ring0), reinterpret_cast<uint4*>(ring1),
        reinterpret_cast<uint4*>(ring2), ring_slots, pos0);
    check("dspark_commit_rows");
}

void dspark_hc_mean(const float* x, int n_rows, int n, float* out, int out_stride, void* stream) {
    kernels::launch_pdl(k_hc_mean, dim3((n + 255) / 256, n_rows), dim3(256), 0, (cudaStream_t) stream, x, n, out,
                        out_stride);
    check("dspark_hc_mean");
}

void dspark_hc_mean_dev(const float* x, float* const* row_dst, int slot_off, int n_rows, int n, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    k_hc_mean_dev<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        x, row_dst, slot_off, n);
    check("dspark_hc_mean_dev");
}

void dspark_markov_gather(const uint16_t* w1, const int32_t* tok, float* out, void* stream) {
    k_markov_gather<<<1, kMarkovRank, 0, (cudaStream_t) stream>>>(w1, tok, out);
    check("dspark_markov_gather");
}

void dspark_markov_gather_batch(const uint16_t* w1, const int32_t* dtok_batch, int tok_stride, int step_i, int n_slots,
                                float* out, void* stream) {
    if (n_slots <= 0) return;
    k_markov_gather_batch<<<(unsigned) n_slots, kMarkovRank, 0, (cudaStream_t) stream>>>(w1, dtok_batch, tok_stride,
                                                                                         step_i, out);
    check("dspark_markov_gather_batch");
}

void dspark_markov_bias(const uint16_t* w2, const float* w1p, const float* logits, int n_vocab, float* col,
                        void* stream) {
    k_markov_bias<<<(n_vocab * 32 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(w2, w1p, logits, n_vocab, col);
    check("dspark_markov_bias");
}

void dspark_markov_bias_batch(const uint16_t* w2, const float* w1p_batch, const float* logits, int n_vocab, int n_slots,
                              int slot_logit_rows, int step_i, float* col_batch, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        throw std::invalid_argument("dspark_markov_bias_batch: n_slots");
    k_markov_bias_batch<<<(n_vocab * 32 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        w2, w1p_batch, logits, n_vocab, n_slots, slot_logit_rows, step_i, col_batch);
    check("dspark_markov_bias_batch");
}

void dspark_conf(const float* w, const float* h, const float* w1p, int n_hidden, float* out, void* stream) {
    k_conf<<<1, 256, 0, (cudaStream_t) stream>>>(w, h, w1p, n_hidden, out);
    check("dspark_conf");
}

void dspark_conf_batch(const float* w, const float* hcout, int h_rows_per_slot, int step_i, const float* w1p_batch,
                       int n_hidden, int n_slots, int conf_stride, float* dconf_batch, void* stream) {
    if (n_slots <= 0) return;
    k_conf_batch<<<(unsigned) n_slots, 256, 0, (cudaStream_t) stream>>>(w, hcout, h_rows_per_slot, step_i, w1p_batch,
                                                                        n_hidden, conf_stride, dconf_batch);
    check("dspark_conf_batch");
}

size_t dspark_argmax_batch_workspace_bytes(int max_slots) {
    return (size_t) (max_slots > 0 ? max_slots : 1) * sizeof(BatchArgmaxWs);
}

void dspark_argmax_batch(const float* col_batch, int n_vocab, int n_slots, int32_t* dtok_batch, int tok_stride,
                         int dst_offset, void* workspace, void* stream) {
    if (n_slots <= 0 || n_vocab <= 0) throw std::invalid_argument("dspark_argmax_batch: shape");
    int blocks = (n_vocab + 255) / 256;
    if (blocks > kBatchArgmaxBlocks) blocks = kBatchArgmaxBlocks;
    k_argmax_batch<<<dim3((unsigned) blocks, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        col_batch, n_vocab, dtok_batch, tok_stride, dst_offset, static_cast<BatchArgmaxWs*>(workspace));
    check("dspark_argmax_batch");
}

namespace {

// Stage 1: top-k of each 4,096-logit block in exact selection order (larger logit, smaller id).
__global__ void __launch_bounds__(kSampleWarps * 32)
k_dspark_sample_part(const float* __restrict__ logits, int n_vocab, const DsparkDrawMeta* __restrict__ meta,
                     int2* __restrict__ cand) {
    dspark_sample_part_dev(logits, n_vocab, meta, cand, (int) blockIdx.x);
}

__global__ void __launch_bounds__(kSampleWarps * 32)
k_dspark_sample_part_batch(const float* __restrict__ col_batch, int n_vocab,
                           const DsparkDrawMeta* __restrict__ meta_batch, int2* __restrict__ cand_all) {
    const int s = (int) blockIdx.y;
    dspark_sample_part_dev(col_batch + (size_t) s * n_vocab, n_vocab, meta_batch + s,
                           cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, (int) blockIdx.x);
}

// Stage 2: one warp merges the block lists, applies top_p -> min_p -> temperature -> FP64 softmax,
// exports normalized (q_ids_out, q_p_out), and draws *pick_out via Philox(seed, pos + 1 + step_i, kPhiloxDraft).
__global__ void __launch_bounds__(32)
k_dspark_sample_merge(const int2* __restrict__ cand, int n_blocks, int n_vocab, const DsparkDrawMeta* __restrict__ meta,
                      int step_i, int32_t* __restrict__ pick_out, int32_t* __restrict__ q_ids_out,
                      float* __restrict__ q_p_out) {
    dspark_sample_merge_dev(cand, n_blocks, n_vocab, meta, step_i, pick_out, q_ids_out, q_p_out);
}

__global__ void __launch_bounds__(32)
k_dspark_sample_merge_batch(const int2* __restrict__ cand_all, int n_blocks, int n_vocab,
                            const DsparkDrawMeta* __restrict__ meta_batch, int step_i, int32_t* __restrict__ dtok_batch,
                            int tok_stride, int q_rows_per_slot, int32_t* __restrict__ q_ids_batch,
                            float* __restrict__ q_p_batch) {
    const int s = (int) blockIdx.x;
    const size_t q_off = ((size_t) s * q_rows_per_slot + step_i) * kDsparkQMax;
    dspark_sample_merge_dev(cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, n_blocks, n_vocab, meta_batch + s,
                            step_i, dtok_batch + (size_t) s * tok_stride + step_i + 1, q_ids_batch + q_off,
                            q_p_batch + q_off);
}

}  // namespace

size_t dspark_sample_workspace_bytes() {
    return (size_t) kSampleMaxBlocks * (size_t) kDsparkQMax * sizeof(int2);
}

void dspark_sample_row(const float* logits, int n_vocab, const DsparkDrawMeta* meta, int step_i, int32_t* pick_out,
                       int32_t* q_ids_out, float* q_p_out, void* workspace, void* stream) {
    if (n_vocab <= 0) throw std::invalid_argument("dspark_sample_row: empty vocab");
    const int n_blocks = (n_vocab + kSampleBlockSpan - 1) / kSampleBlockSpan;
    if (n_blocks > kSampleMaxBlocks) throw std::invalid_argument("dspark_sample_row: vocab exceeds 262144");
    auto* cand = static_cast<int2*>(workspace);
    k_dspark_sample_part<<<(unsigned) n_blocks, kSampleWarps * 32, 0, (cudaStream_t) stream>>>(logits, n_vocab, meta,
                                                                                               cand);
    k_dspark_sample_merge<<<1, 32, 0, (cudaStream_t) stream>>>(cand, n_blocks, n_vocab, meta, step_i, pick_out,
                                                               q_ids_out, q_p_out);
    check("dspark_sample_row");
}

void dspark_sample_batch(const float* col_batch, int n_vocab, const DsparkDrawMeta* meta_batch, int step_i, int n_slots,
                         int32_t* dtok_batch, int tok_stride, int q_rows_per_slot, int32_t* q_ids_batch,
                         float* q_p_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots <= 0) throw std::invalid_argument("dspark_sample_batch: shape");
    const int n_blocks = (n_vocab + kSampleBlockSpan - 1) / kSampleBlockSpan;
    if (n_blocks > kSampleMaxBlocks) throw std::invalid_argument("dspark_sample_batch: vocab exceeds 262144");
    auto* cand = static_cast<int2*>(workspace);
    k_dspark_sample_part_batch<<<dim3((unsigned) n_blocks, (unsigned) n_slots), kSampleWarps * 32, 0,
                                 (cudaStream_t) stream>>>(col_batch, n_vocab, meta_batch, cand);
    k_dspark_sample_merge_batch<<<(unsigned) n_slots, 32, 0, (cudaStream_t) stream>>>(
        cand, n_blocks, n_vocab, meta_batch, step_i, dtok_batch, tok_stride, q_rows_per_slot, q_ids_batch, q_p_batch);
    check("dspark_sample_batch");
}

}  // namespace basalt::models::deepseek41
