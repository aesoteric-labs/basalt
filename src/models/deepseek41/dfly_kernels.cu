// src/models/deepseek41/dfly_kernels.cu - device kernels for DeepSeek-V4.1 DFly2 speculative decoding.
#include "models/deepseek41/dfly_kernels.hpp"
#include "kernels/cache_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kDflyAttnChunk = 64;
constexpr float kDflyScale = 0.044194173824159216f;   // 1 / sqrt(512)
constexpr int kTop1Blocks = 64;

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float s = 0.f;
    if (warp == 0) {
        s = lane < 8 ? smem[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_sum_128(float v, float* smem) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const float s = (smem[0] + smem[1]) + (smem[2] + smem[3]);
    __syncthreads();
    return s;
}

__device__ __forceinline__ void rotate_pair_inv(float& x0, float& x1, float pos, float step, float mscale) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s = -s * mscale;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// 2 blocks x 256 threads: block 0 normalizes `a` into out[0..dim), block 1 normalizes `b` into out[dim..2*dim).
__global__ void __launch_bounds__(256) k_norm_concat(const float* __restrict__ a, const float* __restrict__ b,
                                                     const float* __restrict__ wa, const float* __restrict__ wb,
                                                     int dim, float eps, float* __restrict__ out) {
    __shared__ float smem[8];
    const int side = blockIdx.x;
    const float* src = side == 0 ? a : b;
    const float* w = side == 0 ? wa : wb;
    float* dst = out + (size_t) side * (size_t) dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, smem) / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += 256) dst[i] = src[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) k_gated_add(const float* __restrict__ base, const float* __restrict__ proj,
                                                   const float* __restrict__ gate, int dim, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[i] = base[i] + gate[i] * proj[i];
}

__global__ void __launch_bounds__(256) k_build_block_inputs(const float* __restrict__ slot0,
                                                            const float* __restrict__ mask_emb, int dim,
                                                            int block_size, int64_t anchor_pos,
                                                            float* __restrict__ x4, float* __restrict__ cur,
                                                            int32_t* __restrict__ dpos) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0 && i < block_size) dpos[i] = (int32_t) (anchor_pos + i);
    if (i >= dim) return;
    const float v = r == 0 ? slot0[i] : mask_emb[i];
    cur[(size_t) r * (size_t) dim + i] = v;
    float* xr = x4 + (size_t) r * 4 * (size_t) dim;
    xr[i] = v;
    xr[(size_t) dim + i] = v;
    xr[2 * (size_t) dim + i] = v;
    xr[3 * (size_t) dim + i] = v;
}

// Grid: 640 blocks (0..511 compressed top-k, 512..639 local SWA window), 64 threads per block (8 dims/thread).
__global__ void __launch_bounds__(64) k_gather_context(const uint8_t* __restrict__ comp_kv,
                                                       const uint8_t* __restrict__ win_ring,
                                                       const int32_t* __restrict__ sel_ids, int64_t anchor_pos,
                                                       int win_cap, int fp8_fmt, int block_size,
                                                       float* __restrict__ ctx_kv, uint8_t* __restrict__ ctx_valid) {
    const int col = blockIdx.x;
    const int t = threadIdx.x;   // 0..63, handles dims [8*t .. 8*t + 7]
    const bool is_win = col >= kTopK;

    int64_t pos = -1;
    if (is_win) {
        pos = anchor_pos - kWindow + (col - kTopK);
    } else if (sel_ids) {
        pos = (int64_t) sel_ids[col];
    }
    const bool valid = pos >= 0 && pos < anchor_pos;

    float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (valid) {
        if (!is_win && comp_kv) {
            if (fp8_fmt) {
                const uint8_t* row = comp_kv + (size_t) pos * kCompRowBytes;
                const uint32_t codes = reinterpret_cast<const uint32_t*>(row)[t];
                const uint32_t sc = row[kLatent / 2 + (t >> 1)];
                rows::fp4_values<8>(codes, sc, vals);
            } else {
                const uint8_t* row = comp_kv + (size_t) pos * (kLatent * 2);
                const uint4 raw = reinterpret_cast<const uint4*>(row)[t];
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(h2[j]);
                    vals[2 * j] = f.x;
                    vals[2 * j + 1] = f.y;
                }
            }
        } else if (is_win && win_ring) {
            int slot = (int) (pos % win_cap);
            if (slot < 0) slot += win_cap;
            if (fp8_fmt) {
                const uint8_t* row = win_ring + (size_t) slot * kWinRowBytes;
                const uint32_t c0 = reinterpret_cast<const uint32_t*>(row)[2 * t];
                const uint32_t c1 = reinterpret_cast<const uint32_t*>(row)[2 * t + 1];
                const uint32_t sc = row[kLatent + (t >> 2)];
                rows::fp8_values<4>(c0, sc, vals);
                rows::fp8_values<4>(c1, sc, vals + 4);
            } else {
                const uint8_t* row = win_ring + (size_t) slot * (kLatent * 2);
                const uint4 raw = reinterpret_cast<const uint4*>(row)[t];
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(h2[j]);
                    vals[2 * j] = f.x;
                    vals[2 * j + 1] = f.y;
                }
            }
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(ctx_kv + (size_t) col * kLatent);
    dst4[2 * t] = make_float4(vals[0], vals[1], vals[2], vals[3]);
    dst4[2 * t + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    if (t == 0) ctx_valid[col] = valid ? 1 : 0;
    if (col == 0 && t < block_size) ctx_valid[kTopK + kWindow + t] = 1;
}

// Split-K partial attention: Grid (n_chunks, 64 heads, n_queries), Block 128 threads (float4 -> 512 dims).
__global__ void __launch_bounds__(128) k_mqa_partial(const float* __restrict__ q, const float* __restrict__ ctx_kv,
                                                     const uint8_t* __restrict__ ctx_valid, int n_keys, int n_chunks,
                                                     float* __restrict__ o_part, float* __restrict__ ml) {
    __shared__ float smem[4];
    const int chunk = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;

    const int k0 = chunk * kDflyAttnChunk;
    const int kend = k0 + kDflyAttnChunk < n_keys ? k0 + kDflyAttnChunk : n_keys;

    const float4 qv = reinterpret_cast<const float4*>(q + ((size_t) t * kAttnHeads + h) * kAttnHeadDim)[tid];
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float m = -INFINITY;
    float l = 0.f;

    for (int k = k0; k < kend; ++k) {
        if (!ctx_valid[k]) continue;
        const float4 kv = reinterpret_cast<const float4*>(ctx_kv + (size_t) k * kAttnHeadDim)[tid];
        const float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        const float score = block_sum_128(dot, smem) * kDflyScale;
        const float nm = fmaxf(m, score);
        const float alpha = m == -INFINITY ? 0.f : expf(m - nm);
        const float p = expf(score - nm);
        l = l * alpha + p;
        m = nm;
        acc.x = acc.x * alpha + p * kv.x;
        acc.y = acc.y * alpha + p * kv.y;
        acc.z = acc.z * alpha + p * kv.z;
        acc.w = acc.w * alpha + p * kv.w;
    }

    const size_t head = (size_t) t * kAttnHeads + h;
    reinterpret_cast<float4*>(o_part + (head * n_chunks + chunk) * kAttnHeadDim)[tid] = acc;
    if (tid == 0) {
        float* mp = ml + (head * n_chunks + chunk) * 2;
        mp[0] = m;
        mp[1] = l;
    }
}

// Merge chunks + attention sink + optional inverse RoPE. Grid (64 heads, n_queries), Block 256 threads (2 dims/thread).
__global__ void __launch_bounds__(256) k_mqa_merge(const float* __restrict__ o_part, const float* __restrict__ ml,
                                                   int n_chunks, const float* __restrict__ sinks,
                                                   const int32_t* __restrict__ pos, RopeTable rope, int apply_inv_rope,
                                                   float* __restrict__ out) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * kAttnHeads + h;
    const float* mlp = ml + head * n_chunks * 2;
    const float* op = o_part + head * n_chunks * kAttnHeadDim;

    float gmax = -INFINITY;
    bool any = false;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = mlp[2 * c];
        if (mc > -INFINITY) {
            any = true;
            gmax = fmaxf(gmax, mc);
        }
    }

    float acc0 = 0.f, acc1 = 0.f;
    if (any) {
        const float sv = sinks[h];
        gmax = fmaxf(gmax, sv);
        float denom = expf(sv - gmax);
        for (int c = 0; c < n_chunks; ++c) {
            const float mc = mlp[2 * c];
            if (mc > -INFINITY) {
                const float w = expf(mc - gmax);
                denom += w * mlp[2 * c + 1];
                const float2 o = reinterpret_cast<const float2*>(op + (size_t) c * kAttnHeadDim)[tid];
                acc0 += w * o.x;
                acc1 += w * o.y;
            }
        }
        const float inv = 1.0f / fmaxf(denom, 1e-20f);
        acc0 *= inv;
        acc1 *= inv;
        const int d = 2 * tid;
        if (apply_inv_rope && d >= kAttnNopeDim) {
            rotate_pair_inv(acc0, acc1, (float) pos[t], rope.step[(d - kAttnNopeDim) / 2], rope.mscale);
        }
    }
    reinterpret_cast<float2*>(out + head * kAttnHeadDim)[tid] = make_float2(acc0, acc1);
}

// Gated causal block attention for attentive correction: Grid (64 heads), Block 128 threads (float4 -> 512 dims).
__global__ void __launch_bounds__(128) k_block_attention(const float* __restrict__ q,
                                                         const float* __restrict__ block_kv,
                                                         const float* __restrict__ ctx_read,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ gate_bias,
                                                         const float* __restrict__ rel_bias,
                                                         const float* __restrict__ block_sink, int slot,
                                                         int bias_stride, float* __restrict__ out) {
    __shared__ float smem[4];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;

    const float4 qv = reinterpret_cast<const float4*>(q + (size_t) h * kAttnHeadDim)[tid];
    float scores[16];
    float mx = block_sink[h];
    for (int k = 0; k <= slot; ++k) {
        const float4 kv = reinterpret_cast<const float4*>(block_kv + (size_t) k * kAttnHeadDim)[tid];
        const float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        const float s = block_sum_128(dot, smem) * kDflyScale + rel_bias[(size_t) h * bias_stride + (slot - k)];
        scores[k] = s;
        mx = fmaxf(mx, s);
    }

    float denom = expf(block_sink[h] - mx);
    float p[16];
    for (int k = 0; k <= slot; ++k) {
        p[k] = expf(scores[k] - mx);
        denom += p[k];
    }
    const float inv = 1.0f / fmaxf(denom, 1e-20f);

    float4 read = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k <= slot; ++k) {
        const float w = p[k] * inv;
        const float4 kv = reinterpret_cast<const float4*>(block_kv + (size_t) k * kAttnHeadDim)[tid];
        read.x += w * kv.x;
        read.y += w * kv.y;
        read.z += w * kv.z;
        read.w += w * kv.w;
    }

    const float g = tanhf(gate[h] + gate_bias[(size_t) h * bias_stride + slot]);
    const float4 ctx = reinterpret_cast<const float4*>(ctx_read + (size_t) h * kAttnHeadDim)[tid];
    reinterpret_cast<float4*>(out + (size_t) h * kAttnHeadDim)[tid] =
        make_float4(ctx.x + g * read.x, ctx.y + g * read.y, ctx.z + g * read.z, ctx.w + g * read.w);
}

__global__ void __launch_bounds__(256) k_add_three(const float* __restrict__ a, const float* __restrict__ b,
                                                   const float* __restrict__ c, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i] + c[i];
}

struct Top1Part {
    float max_val;
    float sum_exp;
    int32_t idx;
    int32_t pad;
};

__global__ void __launch_bounds__(256) k_top1_part(const float* __restrict__ logits, int n_vocab,
                                                   Top1Part* __restrict__ parts) {
    __shared__ float smax[8];
    __shared__ int32_t sidx[8];
    __shared__ float ssum[8];

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = kTop1Blocks * 256;

    float best_v = -INFINITY;
    int32_t best_i = n_vocab;
    for (int i = bid * 256 + tid; i < n_vocab; i += stride) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce max + lowest-index tie break
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) {
        smax[warp] = best_v;
        sidx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float mv = lane < 8 ? smax[lane] : -INFINITY;
        int32_t mi = lane < 8 ? sidx[lane] : n_vocab;
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, m);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (lane == 0) {
            smax[0] = mv;
            sidx[0] = mi;
        }
    }
    __syncthreads();

    const float bmax = smax[0];
    float se = 0.f;
    if (bmax > -INFINITY) {
        for (int i = bid * 256 + tid; i < n_vocab; i += stride) se += expf(logits[i] - bmax);
    }
    se = warp_sum(se);
    if (lane == 0) ssum[warp] = se;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += ssum[w];
        parts[bid] = {bmax, tot, sidx[0], 0};
    }
}

__global__ void __launch_bounds__(64) k_top1_merge(const Top1Part* __restrict__ parts, int32_t* __restrict__ pick_out,
                                                   float* __restrict__ conf_out) {
    __shared__ Top1Part sh[kTop1Blocks];
    const int tid = threadIdx.x;
    sh[tid] = parts[tid];
    __syncthreads();
    if (tid == 0) {
        float gmax = -INFINITY;
        int32_t best_i = 0;
        for (int i = 0; i < kTop1Blocks; ++i) {
            if (sh[i].max_val > gmax || (sh[i].max_val == gmax && sh[i].idx < best_i)) {
                gmax = sh[i].max_val;
                best_i = sh[i].idx;
            }
        }
        float total = 0.f;
        if (gmax > -INFINITY) {
            for (int i = 0; i < kTop1Blocks; ++i) {
                if (sh[i].max_val > -INFINITY) total += sh[i].sum_exp * expf(sh[i].max_val - gmax);
            }
        }
        *pick_out = best_i;
        *conf_out = total > 0.f ? (1.0f / total) : 0.f;
    }
}

}  // namespace

void dfly_norm_concat(const float* a, const float* b, const float* wa, const float* wb, int dim, float eps,
                      float* out, void* stream) {
    k_norm_concat<<<2, 256, 0, (cudaStream_t) stream>>>(a, b, wa, wb, dim, eps, out);
    check_launch("dfly_norm_concat");
}

void dfly_gated_add(const float* base, const float* proj, const float* gate, int dim, float* out, void* stream) {
    k_gated_add<<<(dim + 255) / 256, 256, 0, (cudaStream_t) stream>>>(base, proj, gate, dim, out);
    check_launch("dfly_gated_add");
}

void dfly_build_block_inputs(const float* slot0, const float* mask_emb, int dim, int block_size, int64_t anchor_pos,
                             float* x4, float* cur, int32_t* dpos, void* stream) {
    const dim3 grid((dim + 255) / 256, (unsigned) block_size);
    k_build_block_inputs<<<grid, 256, 0, (cudaStream_t) stream>>>(slot0, mask_emb, dim, block_size, anchor_pos, x4,
                                                                  cur, dpos);
    check_launch("dfly_build_block_inputs");
}

void dfly_gather_context(const void* comp_kv, const void* win_ring, const int32_t* sel_ids, int64_t anchor_pos,
                         int win_cap, CacheFormat fmt, int block_size, float* ctx_kv, uint8_t* ctx_valid,
                         void* stream) {
    k_gather_context<<<kTopK + kWindow, 64, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(comp_kv), static_cast<const uint8_t*>(win_ring), sel_ids, anchor_pos, win_cap,
        fmt == CacheFormat::Fp8 ? 1 : 0, block_size, ctx_kv, ctx_valid);
    check_launch("dfly_gather_context");
}

size_t dfly_mqa_workspace_floats(int max_queries, int max_keys) {
    const size_t n_chunks = (size_t) ((max_keys + kDflyAttnChunk - 1) / kDflyAttnChunk);
    return (size_t) max_queries * kAttnHeads * n_chunks * (kAttnHeadDim + 2);
}

void dfly_mqa_attend(const float* q, const float* ctx_kv, const uint8_t* ctx_valid, int n_keys, int n_queries,
                     const float* sinks, const int32_t* pos, const RopeTable& rope, bool apply_inv_rope,
                     float* workspace, float* out, void* stream) {
    if (n_queries < 1 || n_keys < 1) throw std::invalid_argument("dfly_mqa_attend: bad n_queries or n_keys");
    const int n_chunks = (n_keys + kDflyAttnChunk - 1) / kDflyAttnChunk;
    float* o_part = workspace;
    float* ml = workspace + (size_t) n_queries * kAttnHeads * (size_t) n_chunks * kAttnHeadDim;
    cudaStream_t s = (cudaStream_t) stream;
    k_mqa_partial<<<dim3((unsigned) n_chunks, kAttnHeads, (unsigned) n_queries), 128, 0, s>>>(
        q, ctx_kv, ctx_valid, n_keys, n_chunks, o_part, ml);
    check_launch("dfly_mqa_partial");
    k_mqa_merge<<<dim3(kAttnHeads, (unsigned) n_queries), 256, 0, s>>>(o_part, ml, n_chunks, sinks, pos, rope,
                                                                       apply_inv_rope ? 1 : 0, out);
    check_launch("dfly_mqa_merge");
}

void dfly_block_attention(const float* q, const float* block_kv, const float* ctx_read, const float* gate,
                          const float* gate_bias, const float* rel_bias, const float* block_sink, int slot,
                          int bias_stride, float* out, void* stream) {
    if (slot < 0 || slot >= 16) throw std::invalid_argument("dfly_block_attention: bad slot");
    k_block_attention<<<kAttnHeads, 128, 0, (cudaStream_t) stream>>>(q, block_kv, ctx_read, gate, gate_bias, rel_bias,
                                                                     block_sink, slot, bias_stride, out);
    check_launch("dfly_block_attention");
}

void dfly_add_three(const float* a, const float* b, const float* c, int n, float* out, void* stream) {
    k_add_three<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(a, b, c, n, out);
    check_launch("dfly_add_three");
}

size_t dfly_top1_conf_workspace_bytes() { return (size_t) kTop1Blocks * sizeof(Top1Part); }

void dfly_top1_conf(const float* logits, int n_vocab, int32_t* pick_out, float* conf_out, void* workspace,
                    void* stream) {
    Top1Part* parts = static_cast<Top1Part*>(workspace);
    cudaStream_t s = (cudaStream_t) stream;
    k_top1_part<<<kTop1Blocks, 256, 0, s>>>(logits, n_vocab, parts);
    check_launch("dfly_top1_part");
    k_top1_merge<<<1, kTop1Blocks, 0, s>>>(parts, pick_out, conf_out);
    check_launch("dfly_top1_merge");
}

}  // namespace basalt::models::deepseek41
