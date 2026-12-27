// DeepSeek-V4.1 attention, index side: window ring, KV compressor, two-level sparse indexer.
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_index.hpp"
#include "cache_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <stdexcept>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

namespace basalt::models::deepseek41 {

// ---- host: rotary table ---------------------------------------------------------------------------------------

void rope_freq_table(const RopeParams& p, float* out) {
    const int n_dims = kRopeDim;
    const float theta_scale = powf(p.freq_base, -2.0f / n_dims);
    float low = 0.f, high = (float) (n_dims - 1);
    if (p.ext_factor != 0.f) {
        const auto corr = [&](float n_rot) {
            return n_dims * logf(p.n_ctx_orig / (n_rot * 2 * 3.14159265358979323846f)) / (2 * logf(p.freq_base));
        };
        low = std::max(0.f, floorf(corr(p.beta_fast)));
        high = std::min((float) (n_dims - 1), ceilf(corr(p.beta_slow)));
    }
    for (int i = 0; i < kRopePairs; ++i) {
        const float extrap = powf(theta_scale, (float) i);
        float mix = 0.f;
        if (p.ext_factor != 0.f) {
            const float y = ((float) i - low) / std::max(0.001f, high - low);
            mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * p.ext_factor;
        }
        out[i] = extrap * (p.freq_scale * (1 - mix) + mix);
    }
}
}  // namespace basalt::models::deepseek41

#include "attn_index_common.cuh"
#include "attn_index_window.cuh"
#include "attn_index_score.cuh"
#include "attn_index_topk.cuh"
#include "attn_index_select.cuh"
#include "attn_index_l2.cuh"
#include "attn_index_batch.cuh"
#include "attn_index_dev.cuh"

namespace basalt::models::deepseek41 {

// ---- launchers ------------------------------------------------------------------------------------------------

void gemv_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxRows || in % 8) throw std::invalid_argument("gemv_bf16: bad shape");
    auto launch = [&]<int kTok>() {
        const int n_chunks = (n_tokens + kTok - 1) / kTok;
        kernels::launch_pdl(gemv_bf16_kernel<kTok>, dim3((out * n_chunks + kGemvWarps - 1) / kGemvWarps),
                            dim3(32 * kGemvWarps), 0, as_stream(stream), w, x, n_tokens, in, out, y);
    };
    if (n_tokens == 1) launch.template operator()<1>();
    else if (n_tokens == 2) launch.template operator()<2>();
    else if (n_tokens <= 4) launch.template operator()<4>();
    else launch.template operator()<8>();
    check_launch("gemv_bf16");
}

void kv_window(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps,
               const float* rope_freq, float* kv_out, uint8_t* ring, CacheFormat fmt, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT) throw std::invalid_argument("kv_window: bad token count");
    kernels::launch_pdl(kv_window_kernel, dim3(n_tokens), dim3(kLatent), 0, as_stream(stream), kv_raw, norm_w, pos,
                        rms_eps, rope_freq, kv_out, ring, fmt == CacheFormat::Fp8);
    check_launch("kv_window");
}

void kv_window_batch(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_rows, float rms_eps,
                     const float* rope_freq, const KvWindowBatch& batch, CacheFormat fmt, void* stream) {
    if (n_rows < 1 || n_rows > kMaxRows) throw std::invalid_argument("kv_window_batch: bad row count");
    for (int r = 0; r < n_rows; ++r) {
        if (batch.row_seg[r] >= kMaxRows || batch.ring[batch.row_seg[r]] == nullptr)
            throw std::invalid_argument("kv_window_batch: bad segment ring");
    }
    kernels::launch_pdl(kv_window_batch_kernel, dim3(n_rows), dim3(kLatent), 0, as_stream(stream), kv_raw, norm_w, pos,
                        rms_eps, rope_freq, batch, fmt == CacheFormat::Fp8);
    check_launch("kv_window_batch");
}

void kv_window_batch_dev(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_rows, float rms_eps,
                         const float* rope_freq, void* const* layer_rings, const uint8_t* row_seg, CacheFormat fmt,
                         void* stream) {
    if (n_rows < 1 || n_rows > kMaxRows) throw std::invalid_argument("kv_window_batch_dev: bad row count");
    if (!layer_rings || !row_seg) throw std::invalid_argument("kv_window_batch_dev: null device table");
    kernels::launch_pdl(kv_window_batch_dev_kernel, dim3(n_rows), dim3(kLatent), 0, as_stream(stream), kv_raw, norm_w,
                        pos, rms_eps, rope_freq, layer_rings, row_seg, fmt == CacheFormat::Fp8);
    check_launch("kv_window_batch_dev");
}

namespace {
// The index keys of the groups the call closed.
void index_keys(const CompressArgs& a, const float* pre, const int32_t* row_of, const int32_t* pos, int n_tokens,
                cudaStream_t s) {
#if BASALT_CUDA_CC >= 90
    const unsigned key_blocks = kKeyBlocks;
#else
    const unsigned key_blocks = 1;
#endif
    kernels::launch_pdl(index_key_kernel, dim3(key_blocks, n_tokens), dim3(32 * kKeyRows), 0, s, pre, row_of, pos,
                        a.ratio, a.rms_eps, a.w_idx_k, a.idx_k_norm_w, a.rope_freq, a.comp_ik,
                        a.format == CacheFormat::Fp8);
    check_launch("index_key");
}
}  // namespace

size_t compress_workspace_bytes() { return (size_t) kMaxT * (3 * kLatent * sizeof(float) + sizeof(int32_t)) + 256; }

void compress(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    float* pre = csc + kMaxT * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + kMaxT * kLatent);
    gemv_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemv_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    kernels::launch_pdl(compress_kernel, dim3(1), dim3(kLatent), 0, s, ckv, a.ratio > 1 ? csc : nullptr, pos, n_tokens,
                        a.ratio, a.rms_eps, a.norm_w, a.rope_freq, a.state_kv, a.state_score, a.comp_kv, pre, row_of,
                        a.format == CacheFormat::Fp8);
    check_launch("compress");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}


void compress_window(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress_window: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    float* pre = csc + kMaxT * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + kMaxT * kLatent);
    gemv_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemv_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    kernels::launch_pdl(compress_batch_kernel, dim3(n_tokens), dim3(kLatent), 0, s, ckv, a.ratio > 1 ? csc : nullptr,
                        pos, a.ratio, a.rms_eps, a.norm_w, a.rope_freq, a.state_kv, a.state_score, a.comp_kv, pre,
                        row_of, a.format == CacheFormat::Fp8);
    check_launch("compress_window");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}

void compress_window_commit(const CompressArgs& a, const int32_t* pos, int n_accepted, void* workspace, void* stream) {
    if (n_accepted < 1) return;
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    kernels::launch_pdl(compress_state_kernel, dim3(1), dim3(kLatent), 0, as_stream(stream), ckv,
                        a.ratio > 1 ? csc : nullptr, pos, n_accepted, a.ratio, a.state_kv, a.state_score);
    check_launch("compress_window_commit");
}

size_t compress_batch_dev_workspace_bytes(int max_rows) {
    const int r = std::max(1, max_rows);
    return (size_t) r * (3 * kLatent * sizeof(float) + sizeof(int32_t)) + 256;
}

void compress_batch_dev(const CompressBatchDevArgs& a, const float* x, const int32_t* qpos, int n_rows,
                        void* workspace, void* stream) {
    if (n_rows < 1 || n_rows > kMaxRows || (a.ratio != 1 && a.ratio != 2) || !a.row_seg || !a.row_local || !a.seg_nr ||
        !a.seg_state_kv || !a.seg_state_score || !a.seg_comp_kv || !workspace) {
        throw std::invalid_argument("compress_batch_dev: bad args");
    }
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + (size_t) n_rows * kLatent;
    float* pre = csc + (size_t) n_rows * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + (size_t) n_rows * kLatent);
    gemv_bf16(a.w_kv, x, n_rows, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemv_bf16(a.w_gate, x, n_rows, a.n_embd, kLatent, csc, stream);
    kernels::launch_pdl(compress_batch_dev_kernel, dim3(n_rows), dim3(kLatent), 0, s, ckv,
                        a.ratio > 1 ? csc : nullptr, qpos, a.ratio, a.rms_eps, a.norm_w, a.rope_freq, a.row_seg,
                        a.row_local, a.seg_nr, a.seg_state_kv, a.seg_state_score, a.seg_comp_kv, a.seg_cws, pre,
                        row_of, a.format == CacheFormat::Fp8);
    check_launch("compress_batch_dev");
    if (a.w_idx_k && a.seg_comp_ik) {
#if BASALT_CUDA_CC >= 90
        const unsigned key_blocks = kKeyBlocks;
#else
        const unsigned key_blocks = 1;
#endif
        kernels::launch_pdl(index_key_batch_dev_kernel, dim3(key_blocks, n_rows), dim3(32 * kKeyRows), 0, s, pre,
                            row_of, qpos, a.ratio, a.rms_eps, a.w_idx_k, a.idx_k_norm_w, a.rope_freq, a.row_seg,
                            a.seg_comp_ik, a.format == CacheFormat::Fp8);
        check_launch("index_key_batch_dev");
    }
}


namespace {
struct IdxWs {
    float* iq;
    float* iw;
    float* scores;
    float* bscore;
    uint8_t* blk_ok;
    SelState* sel;
};
size_t sel_bytes(int) { return sizeof(SelState); }
// one token's state region in a window's run of them
size_t sel_stride(int max_rows) { return (sel_bytes(max_rows) + 255) / 256 * 256; }
IdxWs carve(void* base, int max_comp) {
    IdxWs w;
    float* p = static_cast<float*>(base);
    w.iq = p;      p += (size_t) kMaxT * kIdxHeads * kIdxDim;
    w.iw = p;      p += (size_t) kMaxT * kIdxHeads;
    w.scores = p;  p += (size_t) kMaxT * max_comp;
    w.bscore = p;  p += (size_t) kMaxT * max_comp;
    w.sel = reinterpret_cast<SelState*>(
        (reinterpret_cast<uintptr_t>(p) + 255u) & ~static_cast<uintptr_t>(255u));
    w.blk_ok = reinterpret_cast<uint8_t*>(w.sel) + (size_t) kMaxT * sel_stride(max_comp);
    return w;
}

// The top-k of each of `n_tok` tokens over many blocks: token t's scores at t * n, its position pos[t], its list at
// out + t * out_ld, its state t * sel_stride(n) bytes after `st`. `n` rows are the buffers' capacity, the positions say
// how many each token sees.
void select_top(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* pos, int ratio,
                int block_size, SelState* st, int n_tok, cudaStream_t s) {
    if (n <= kSelOneBlock) {
        kernels::launch_pdl(topk_kernel, dim3(n_tok), dim3(kTopkThreads), 0, s, scores, n, K, out, out_ld, out_n, pos,
                            ratio, block_size);
        return;
    }
    const size_t stride = sel_stride(n);
    const int n4 = (n + 3) >> 2;
    const int grid_h = std::max(1, std::min((n4 + kSelHistThreads - 1) / kSelHistThreads, kSelBlocks));
    const int grid_c = std::max(1, std::min((n4 + kSelThreads - 1) / kSelThreads, kSelBlocks));
    kernels::launch_pdl(select_begin_kernel, dim3(1, n_tok), dim3(kTopkThreads), 0, s, scores, n, K, out, out_ld, out_n,
                        pos, ratio, block_size, st, stride);
    kernels::launch_pdl(select_hist12_kernel, dim3(grid_h, n_tok), dim3(kSelHistThreads), 0, s, scores, n, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_collect1_kernel, dim3(grid_c, n_tok), dim3(kSelThreads), 0, s, scores, n, K, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_collect2_kernel, dim3(grid_c, n_tok), dim3(kSelThreads), 0, s, scores, n, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_final_kernel, dim3(1, n_tok), dim3(kTopkThreads), 0, s, scores, n, out, out_ld, out_n,
                        pos, ratio, block_size, st, stride);
}
}  // namespace

size_t indexer_workspace_bytes(int max_comp) {
    return (size_t) kMaxT * (kIdxHeads * kIdxDim + kIdxHeads) * sizeof(float) +
           (size_t) kMaxT * max_comp * (2 * sizeof(float) + 1) + (size_t) kMaxT * sel_stride(max_comp) + 256;
}

size_t indexer_decode_workspace_bytes(int max_comp, CacheFormat fmt, bool level2_only, int max_rows) {
    max_comp = std::max(1, max_comp);
    if (fmt == CacheFormat::Fp16) return indexer_workspace_bytes(max_comp);
    const int cap_rows = std::clamp(max_rows, 1, kMaxRows);
    const int block_size = 8;
    const int n_blk = (max_comp + block_size - 1) / block_size;
    const int l2_ld = std::min(n_blk, kMaxCandBlocks) * block_size;
    const int l2_rows = std::min(cap_rows, 16);
    const int l2_u_cap = std::max(1, std::min(n_blk, l2_rows * kMaxCandBlocks));
    const size_t l2_bytes = align256_sz((size_t) l2_rows * (size_t) l2_ld * sizeof(float)) +
                            l2_union_seg_bytes(l2_u_cap) + 256u;
    if (level2_only) return l2_bytes;
    const size_t one_row = align256_sz((size_t) max_comp * sizeof(float)) +
                           align256_sz((size_t) n_blk * sizeof(float)) + sel_stride(max_comp);
    constexpr size_t kFp8Budget = 16ull << 20;
    const size_t avail = kFp8Budget > 256u ? (kFp8Budget - 256u) : 0u;
    const int fit = std::clamp((int) (avail / std::max<size_t>(one_row, 1u)), 1, std::min(cap_rows, kMaxT));
    const size_t full_bytes = align256_sz((size_t) fit * (size_t) max_comp * sizeof(float)) +
                              align256_sz((size_t) fit * (size_t) n_blk * sizeof(float)) +
                              (size_t) fit * sel_stride(max_comp) + 256u;
    return std::max(full_bytes, l2_bytes);
}

void top_rows(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* pos, int ratio,
              int block_size, void* workspace, void* stream) {
    cudaStream_t s = as_stream(stream);
    if (workspace) select_top(scores, n, K, out, out_ld, out_n, pos, ratio, block_size, static_cast<SelState*>(workspace), 1, s);
    else kernels::launch_pdl(topk_kernel, dim3(1), dim3(kTopkThreads), 0, s, scores, n, K, out, out_ld, out_n, pos,
                             ratio, block_size);
}

size_t top_rows_workspace_bytes(int max_rows) { return sel_bytes(max_rows); }

void indexer_weights(const IndexerArgs& a, const float* x, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || a.n_comp < 1) throw std::invalid_argument("indexer_weights: bad args");
    gemv_bf16(a.w_proj, x, n_tokens, a.n_embd, kIdxHeads, carve(workspace, a.n_comp).iw, stream);
}

void indexer_select(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens,
                    void* workspace, void* stream) {
    indexer_weights(a, x, n_tokens, workspace, stream);
    indexer_rank(a, qr, pos, n_tokens, workspace, stream);
}

void indexer_rank(const IndexerArgs& a, const float* qr, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || a.n_comp < 1) throw std::invalid_argument("indexer_rank: bad args");
    cudaStream_t s = as_stream(stream);
    const IdxWs w = carve(workspace, a.n_comp);
    gemv_bf16(a.w_q, qr, n_tokens, 1280, kIdxHeads * kIdxDim, w.iq, stream);
    kernels::launch_pdl(idx_rope_round_kernel, dim3(n_tokens, kIdxHeads), dim3(kIdxDim), 0, s, w.iq, pos, a.rope_freq,
                        a.format == CacheFormat::Fp8);
    const int n_blk = (a.n_comp + a.block_size - 1) / a.block_size;
    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    if (a.format == CacheFormat::Fp8 && a.mode == IndexMode::Level2) {
        // Level-2 Fp8 does not use w.sel (kMaxT * SelState, 256-byte aligned); reuse it for the shared union buffer.
        static_assert(l2_union_seg_bytes(kMaxT * kMaxCandBlocks) <= (size_t) kMaxT * align256_sz(sizeof(SelState)),
                      "w.sel region must hold worst-case Level-2 union workspace");
        run_level2_tc(a, w.iq, w.iw, pos, n_tokens, w_scale, w.scores, w.sel, s);
        return;
    }
    if (a.format == CacheFormat::Fp8) {
        const int n_tiles = (a.n_comp + kTcRows - 1) / kTcRows;
        const int sms = device_sms();
        if (n_tokens == 1) {
            const dim3 g(std::max(1, std::min(n_tiles, 6 * sms)), 1);
            kernels::launch_pdl(idx_score_l2_tc_kernel, g, dim3(kL2Threads), kL2Smem, s, w.iq, w.iw, pos, a.comp_ik,
                                a.n_comp, a.ratio, a.block_size, (const int32_t*) nullptr, (const int32_t*) nullptr,
                                w_scale, w.scores);
        } else if (n_tokens == 2) {
            const dim3 g(std::max(1, std::min(n_tiles, 6 * sms)), 1);
            launch_idx_score_tc<2>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        } else if (n_tokens <= 4) {
            const dim3 g(std::max(1, std::min(n_tiles, 4 * sms)), 1);
            launch_idx_score_tc<4>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        } else if (n_tokens == 5) {
            const dim3 g(std::max(1, std::min(n_tiles, 3 * sms)), 1);
            launch_idx_score_tc<5>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        } else {
            const dim3 g(std::max(1, std::min(n_tiles, 2 * sms)), 1);
            launch_idx_score_tc<8>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        }
    } else {
        if (a.mode == IndexMode::Level2)
            kernels::launch_pdl(mark_blocks_kernel, dim3(n_tokens), dim3(256), 0, s, a.cand_ids, a.cand_n, n_blk, pos,
                                a.n_comp, a.ratio, a.block_size, w.blk_ok);
        dim3 grid(std::min((a.n_comp + 127) / 128, kScoreBlocks), n_tokens);
        kernels::launch_pdl(idx_score_kernel, grid, dim3(128), 0, s, w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio,
                            a.block_size, a.mode == IndexMode::Level2 ? w.blk_ok : (const uint8_t*) nullptr, n_blk,
                            w_scale, w.scores);
    }
    check_launch("idx_score");
    if (a.mode == IndexMode::Level1) {
        const int max_bx = std::max(1, 2 * device_sms());
        dim3 g(std::min((n_blk + 127) / 128, max_bx), n_tokens);
        kernels::launch_pdl(block_max_kernel, g, dim3(128), 0, s, w.scores, pos, a.n_comp, a.ratio, a.block_size,
                            w.bscore);
        select_top(w.bscore, n_blk, std::min(a.cand_blocks, kMaxCandBlocks), a.cand_ids, kMaxCandBlocks, a.cand_n, pos, a.ratio,
                   a.block_size, w.sel, n_tokens, s);
        check_launch("cand_blocks");
    }
    select_top(w.scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, 0, w.sel, n_tokens, s);
    check_launch("idx_topk");
}

namespace {
void select_top_seg_batch(const float* s_base, int max_n, int K, int32_t* out, int out_ld, int32_t* out_n,
                          const int32_t* pos, int ratio, int block_size, SelState* st, int n_rows,
                          const SelBatchDesc& desc, cudaStream_t s) {
    if (max_n <= kSelOneBlock) {
        kernels::launch_pdl(topk_seg_batch_kernel, dim3(n_rows), dim3(kTopkThreads), 0, s, s_base, K, out, out_ld,
                            out_n, pos, ratio, block_size, desc);
        return;
    }
    const size_t stride = sel_stride(max_n);
    const int n4 = (max_n + 3) >> 2;
    const int grid_h = std::max(1, std::min((n4 + kSelHistThreads - 1) / kSelHistThreads, kSelBlocks));
    const int grid_c = std::max(1, std::min((n4 + kSelThreads - 1) / kSelThreads, kSelBlocks));
    kernels::launch_pdl(select_begin_batch_kernel, dim3(1, n_rows), dim3(kTopkThreads), 0, s, s_base, K, out, out_ld,
                        out_n, pos, ratio, block_size, st, stride, desc);
    kernels::launch_pdl(select_hist12_batch_kernel, dim3(grid_h, n_rows), dim3(kSelHistThreads), 0, s, s_base, pos,
                        ratio, block_size, st, stride, desc);
    kernels::launch_pdl(select_collect1_batch_kernel, dim3(grid_c, n_rows), dim3(kSelThreads), 0, s, s_base, K, pos,
                        ratio, block_size, st, stride, desc);
    kernels::launch_pdl(select_collect2_batch_kernel, dim3(grid_c, n_rows), dim3(kSelThreads), 0, s, s_base, pos,
                        ratio, block_size, st, stride, desc);
    kernels::launch_pdl(select_final_batch_kernel, dim3(1, n_rows), dim3(kTopkThreads), 0, s, s_base, out, out_ld,
                        out_n, pos, ratio, block_size, st, stride, desc);
}
}  // namespace

void indexer_weights_batch(const IndexerBatchArgs& a, const float* x, float* iw_buf, void* stream) {
    if (a.n_segs < 1 || a.n_segs > kMaxRows || a.n_rows < 1 || a.n_rows > kMaxRows)
        throw std::invalid_argument("indexer_weights_batch: bad args");
    gemv_bf16(a.w_proj, x, a.n_rows, a.n_embd, kIdxHeads, iw_buf, stream);
}

void indexer_rank_batch(const IndexerBatchArgs& a, const float* qr, const int32_t* qpos, float* iq_buf,
                        const float* iw_buf, void* workspace, size_t workspace_bytes, void* stream) {
    if (a.n_segs < 1 || a.n_segs > kMaxRows || a.n_rows < 1 || a.n_rows > kMaxRows)
        throw std::invalid_argument("indexer_rank_batch: bad args");
    int row_cursor = 0;
    for (int i = 0; i < a.n_segs; ++i) {
        if (a.seg_nr[i] < 1 || a.seg_nr[i] > kMaxT || a.seg_n_comp[i] < 1 || a.seg_row0[i] != row_cursor)
            throw std::invalid_argument("indexer_rank_batch: bad segment layout");
        row_cursor += a.seg_nr[i];
    }
    if (row_cursor != a.n_rows) throw std::invalid_argument("indexer_rank_batch: seg_nr sum != n_rows");
    cudaStream_t s = as_stream(stream);
    gemv_bf16(a.w_q, qr, a.n_rows, 1280, kIdxHeads * kIdxDim, iq_buf, stream);
    kernels::launch_pdl(idx_rope_round_kernel, dim3(a.n_rows, kIdxHeads), dim3(kIdxDim), 0, s, iq_buf, qpos,
                        a.rope_freq, a.format == CacheFormat::Fp8);
    check_launch("idx_rope_round_batch");

    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    const int sms = device_sms();
    uint8_t* ws_raw = static_cast<uint8_t*>(workspace);
    const uintptr_t ws_base_addr = reinterpret_cast<uintptr_t>(ws_raw);
    const size_t align_pad = (256u - (ws_base_addr & 255u)) & 255u;
    uint8_t* ws_aligned = ws_raw + align_pad;
    const size_t ws_cap = workspace_bytes > align_pad ? (workspace_bytes - align_pad) : 0u;

    if (a.format == CacheFormat::Fp16) {
        for (int i = 0; i < a.n_segs; ++i) {
            const int r0 = a.seg_row0[i];
            const int nr = a.seg_nr[i];
            const int n_comp = a.seg_n_comp[i];
            const int n_blk = (n_comp + a.block_size - 1) / a.block_size;
            const IdxWs w = carve(workspace, n_comp);
            const float* iq_s = iq_buf + (size_t) r0 * kIdxHeads * kIdxDim;
            const float* iw_s = iw_buf + (size_t) r0 * kIdxHeads;
            const int32_t* pos_s = qpos + r0;
            if (a.mode == IndexMode::Level2)
                kernels::launch_pdl(mark_blocks_kernel, dim3(nr), dim3(256), 0, s,
                                    a.cand_ids + (size_t) r0 * kMaxCandBlocks, a.cand_n + r0, n_blk, pos_s, n_comp,
                                    a.ratio, a.block_size, w.blk_ok);
            dim3 grid(std::min((n_comp + 127) / 128, kScoreBlocks), nr);
            kernels::launch_pdl(idx_score_kernel, grid, dim3(128), 0, s, iq_s, iw_s, pos_s, a.comp_ik[i], n_comp,
                                a.ratio, a.block_size, a.mode == IndexMode::Level2 ? w.blk_ok : (const uint8_t*) nullptr,
                                n_blk, w_scale, w.scores);
            check_launch("idx_score_fp16_batch");
            if (a.mode == IndexMode::Level1) {
                const int max_bx = std::max(1, 2 * sms);
                dim3 g(std::min((n_blk + 127) / 128, max_bx), nr);
                kernels::launch_pdl(block_max_kernel, g, dim3(128), 0, s, w.scores, pos_s, n_comp, a.ratio,
                                    a.block_size, w.bscore);
                select_top(w.bscore, n_blk, std::min(a.cand_blocks, kMaxCandBlocks),
                           a.cand_ids + (size_t) r0 * kMaxCandBlocks, kMaxCandBlocks, a.cand_n + r0, pos_s, a.ratio,
                           a.block_size, w.sel, nr, s);
            }
            select_top(w.scores, n_comp, kTopK, a.out_ids + (size_t) r0 * kTopK, kTopK, a.out_n + r0, pos_s, a.ratio,
                       0, w.sel, nr, s);
        }
        check_launch("idx_topk_fp16_batch");
        return;
    }

    if (a.mode == IndexMode::Level2) {
        const int cand_cap = std::min(a.cand_blocks, kMaxCandBlocks);
        int s0 = 0, sub_off = 0;
        while (s0 < a.n_segs) {
            L2BatchDesc desc{};
            size_t score_floats = 0;
            size_t union_bytes = 0;
            int g_segs = 0;
            int g_rows = 0;
            int max_nr = 0;
            int max_u_rows = 0;
            while (s0 < a.n_segs && g_segs < kMaxRows) {
                const int n_comp = a.seg_n_comp[s0];
                const int rem = a.seg_nr[s0] - sub_off;
                const int n_blk = (n_comp + a.block_size - 1) / a.block_size;
                const int s_ld = std::min(n_blk, cand_cap) * a.block_size;
                const auto need_for = [&](int take) {
                    const int uc = std::max(1, std::min(n_blk, take * cand_cap));
                    return align256_sz((score_floats + (size_t) take * (size_t) s_ld) * sizeof(float)) +
                           union_bytes + l2_union_seg_bytes(uc);
                };
                int take = rem;
                if (need_for(take) > ws_cap) {
                    if (g_segs > 0) break;
                    while (take > 1 && need_for(take) > ws_cap) --take;
                    if (need_for(take) > ws_cap)
                        throw std::invalid_argument("indexer_rank_batch: workspace too small for Level2");
                }
                const int u_cap = std::max(1, std::min(n_blk, take * cand_cap));
                const size_t add_sf = (size_t) take * (size_t) s_ld;
                const size_t add_ub = l2_union_seg_bytes(u_cap);
                desc.comp_ik[g_segs] = a.comp_ik[s0];
                desc.row0[g_segs] = a.seg_row0[s0] + sub_off;
                desc.nr[g_segs] = take;
                desc.n_comp[g_segs] = n_comp;
                desc.score_ld[g_segs] = s_ld;
                desc.union_cap[g_segs] = u_cap;
                desc.score_off[g_segs] = score_floats;
                desc.union_off[g_segs] = union_bytes;
                for (int t = 0; t < take; ++t) {
                    desc.row_seg[g_rows + t] = static_cast<uint8_t>(g_segs);
                    desc.row_local[g_rows + t] = static_cast<uint8_t>(t);
                }
                score_floats += add_sf;
                union_bytes += add_ub;
                g_rows += take;
                max_nr = std::max(max_nr, take);
                max_u_rows = std::max(max_u_rows, u_cap * a.block_size);
                ++g_segs;
                if (take == rem) { ++s0; sub_off = 0; }
                else { sub_off += take; break; }
            }
            float* scores_base = reinterpret_cast<float*>(ws_aligned);
            uint8_t* union_base = ws_aligned + align256_sz(score_floats * sizeof(float));
            const int n_tiles = (max_u_rows + kTcRows - 1) / kTcRows;
            if (max_nr == 1) {
                const int gx = std::max(1, std::min(n_tiles, std::max(kL2Blocks, (6 * sms) / g_segs)));
                kernels::launch_pdl(idx_score_l2_batch1_tc_kernel, dim3(gx, g_segs), dim3(kL2Threads), kL2Smem, s,
                                    iq_buf, iw_buf, qpos, a.ratio, a.block_size, a.cand_ids, a.cand_n, w_scale,
                                    scores_base, desc);
                check_launch("idx_score_l2_batch1_tc");
                kernels::launch_pdl(topk_l2_shared_batch_kernel, dim3(g_rows), dim3(kTopkThreads), 0, s, scores_base,
                                    kTopK, a.out_ids, kTopK, a.out_n, qpos, a.ratio, a.block_size, a.cand_ids, a.cand_n,
                                    desc);
                check_launch("idx_topk_l2_batch1");
            } else {
                kernels::launch_pdl(l2_union_cands_batch_kernel, dim3(g_segs), dim3(kL2UnionThreads), 0, s, a.cand_ids,
                                    a.cand_n, a.block_size, union_base, desc);
                check_launch("l2_union_cands_batch");
                if (max_nr == 2) {
                    const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (6 * sms) / g_segs))), g_segs);
                    launch_idx_score_l2_shared_batch_tc<2>(g, s, iq_buf, iw_buf, qpos, a.ratio, a.block_size, w_scale,
                                                           union_base, scores_base, desc);
                } else if (max_nr <= 4) {
                    const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (4 * sms) / g_segs))), g_segs);
                    launch_idx_score_l2_shared_batch_tc<4>(g, s, iq_buf, iw_buf, qpos, a.ratio, a.block_size, w_scale,
                                                           union_base, scores_base, desc);
                } else if (max_nr == 5) {
                    const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (3 * sms) / g_segs))), g_segs);
                    launch_idx_score_l2_shared_batch_tc<5>(g, s, iq_buf, iw_buf, qpos, a.ratio, a.block_size, w_scale,
                                                           union_base, scores_base, desc);
                } else {
                    const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (2 * sms) / g_segs))), g_segs);
                    launch_idx_score_l2_shared_batch_tc<8>(g, s, iq_buf, iw_buf, qpos, a.ratio, a.block_size, w_scale,
                                                           union_base, scores_base, desc);
                }
                check_launch("idx_score_l2_shared_batch_tc");
                kernels::launch_pdl(topk_l2_shared_batch_kernel, dim3(g_rows), dim3(kTopkThreads), 0, s, scores_base,
                                    kTopK, a.out_ids, kTopK, a.out_n, qpos, a.ratio, a.block_size, a.cand_ids, a.cand_n,
                                    desc);
                check_launch("idx_topk_l2_shared_batch");
            }
        }
        return;
    }

    // Fp8 Full / Level1: pack as many segments (or sub-segments when ws_cap < one segment) as fit in `ws_cap`.
    const size_t sel_per_row = sel_stride(0);
    int s0 = 0, sub_off = 0;
    while (s0 < a.n_segs) {
        SegScoreDesc desc{};
        SelBatchDesc sel_scores{}, sel_blocks{};
        size_t score_floats = 0;
        size_t bscore_floats = 0;
        int g_segs = 0;
        int g_rows = 0;
        int max_nr = 0;
        int max_n_comp = 0;
        int max_n_blk = 0;
        const int r_start = a.seg_row0[s0] + sub_off;
        while (s0 < a.n_segs && g_segs < kMaxRows) {
            const int n_comp = a.seg_n_comp[s0];
            const int rem = a.seg_nr[s0] - sub_off;
            const int n_blk = (n_comp + a.block_size - 1) / a.block_size;
            const auto need_for = [&](int take) {
                const size_t add_sf = (size_t) take * (size_t) n_comp;
                const size_t add_bf = a.mode == IndexMode::Level1 ? (size_t) take * (size_t) n_blk : 0u;
                return align256_sz((score_floats + add_sf) * sizeof(float)) +
                       align256_sz((bscore_floats + add_bf) * sizeof(float)) +
                       (size_t) (g_rows + take) * sel_per_row;
            };
            int take = rem;
            if (need_for(take) > ws_cap) {
                if (g_segs > 0) break;
                while (take > 1 && need_for(take) > ws_cap) --take;
                if (need_for(take) > ws_cap) throw std::invalid_argument("indexer_rank_batch: workspace too small");
            }
            const size_t add_sf = (size_t) take * (size_t) n_comp;
            const size_t add_bf = a.mode == IndexMode::Level1 ? (size_t) take * (size_t) n_blk : 0u;
            desc.comp_ik[g_segs] = a.comp_ik[s0];
            desc.row0[g_segs] = a.seg_row0[s0] + sub_off;
            desc.nr[g_segs] = take;
            desc.n_comp[g_segs] = n_comp;
            desc.n_blk[g_segs] = n_blk;
            desc.score_off[g_segs] = score_floats;
            desc.bscore_off[g_segs] = bscore_floats;
            for (int t = 0; t < take; ++t) {
                desc.row_seg[g_rows + t] = static_cast<uint8_t>(g_segs);
                desc.row_local[g_rows + t] = static_cast<uint8_t>(t);
                sel_scores.score_off[g_rows + t] = score_floats + (size_t) t * (size_t) n_comp;
                sel_scores.n[g_rows + t] = n_comp;
                sel_blocks.score_off[g_rows + t] = bscore_floats + (size_t) t * (size_t) n_blk;
                sel_blocks.n[g_rows + t] = n_blk;
            }
            score_floats += add_sf;
            bscore_floats += add_bf;
            g_rows += take;
            max_nr = std::max(max_nr, take);
            max_n_comp = std::max(max_n_comp, n_comp);
            max_n_blk = std::max(max_n_blk, n_blk);
            ++g_segs;
            if (take == rem) { ++s0; sub_off = 0; }
            else { sub_off += take; break; }
        }
        float* scores_base = reinterpret_cast<float*>(ws_aligned);
        const size_t scores_bytes = align256_sz(score_floats * sizeof(float));
        float* bscore_base = reinterpret_cast<float*>(ws_aligned + scores_bytes);
        const size_t bscore_bytes = align256_sz(bscore_floats * sizeof(float));
        SelState* sel_base = reinterpret_cast<SelState*>(ws_aligned + scores_bytes + bscore_bytes);

        const int n_tiles = (max_n_comp + kTcRows - 1) / kTcRows;
        if (max_nr == 1) {
            L2BatchDesc d1{};
            for (int g = 0; g < g_segs; ++g) {
                d1.comp_ik[g] = desc.comp_ik[g];
                d1.row0[g] = desc.row0[g];
                d1.nr[g] = 1;
                d1.n_comp[g] = desc.n_comp[g];
                d1.score_ld[g] = desc.n_comp[g];
                d1.score_off[g] = desc.score_off[g];
            }
            const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (6 * sms) / g_segs))), g_segs);
            kernels::launch_pdl(idx_score_l2_batch1_tc_kernel, g, dim3(kL2Threads), kL2Smem, s, iq_buf, iw_buf, qpos,
                                a.ratio, a.block_size, (const int32_t*) nullptr, (const int32_t*) nullptr, w_scale,
                                scores_base, d1);
        } else if (max_nr == 2) {
            const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (6 * sms) / g_segs))), g_segs);
            launch_idx_score_seg_batch_tc<2>(g, s, iq_buf, iw_buf, qpos, a.ratio, w_scale, scores_base, desc);
        } else if (max_nr <= 4) {
            const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (4 * sms) / g_segs))), g_segs);
            launch_idx_score_seg_batch_tc<4>(g, s, iq_buf, iw_buf, qpos, a.ratio, w_scale, scores_base, desc);
        } else if (max_nr == 5) {
            const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (3 * sms) / g_segs))), g_segs);
            launch_idx_score_seg_batch_tc<5>(g, s, iq_buf, iw_buf, qpos, a.ratio, w_scale, scores_base, desc);
        } else {
            const dim3 g(std::max(1, std::min(n_tiles, std::max(1, (2 * sms) / g_segs))), g_segs);
            launch_idx_score_seg_batch_tc<8>(g, s, iq_buf, iw_buf, qpos, a.ratio, w_scale, scores_base, desc);
        }
        check_launch("idx_score_seg_batch");

        if (a.mode == IndexMode::Level1) {
            const int max_bx = std::max(1, (2 * sms + g_rows - 1) / g_rows);
            dim3 g(std::max(1, std::min((max_n_blk + 127) / 128, max_bx)), g_rows);
            kernels::launch_pdl(block_max_seg_batch_kernel, g, dim3(128), 0, s, scores_base, qpos, a.ratio,
                                a.block_size, bscore_base, desc);
            select_top_seg_batch(bscore_base, max_n_blk, std::min(a.cand_blocks, kMaxCandBlocks),
                                 a.cand_ids + (size_t) r_start * kMaxCandBlocks, kMaxCandBlocks, a.cand_n + r_start,
                                 qpos + r_start, a.ratio, a.block_size, sel_base, g_rows, sel_blocks, s);
            check_launch("cand_blocks_seg_batch");
        }
        select_top_seg_batch(scores_base, max_n_comp, kTopK, a.out_ids + (size_t) r_start * kTopK, kTopK,
                             a.out_n + r_start, qpos + r_start, a.ratio, 0, sel_base, g_rows, sel_scores, s);
        check_launch("idx_topk_seg_batch");
    }
}

namespace {
void select_top_per_row(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n,
                        const int32_t* pos, int ratio, int block_size, SelState* st, int n_tok, cudaStream_t s) {
    if (n <= kSelOneBlock) {
        kernels::launch_pdl(topk_per_row_kernel, dim3(n_tok), dim3(kTopkThreads), 0, s, scores, n, K, out, out_ld,
                            out_n, pos, ratio, block_size);
        return;
    }
    const size_t stride = sel_stride(n);
    const int n4 = (n + 3) >> 2;
    const int grid_h = std::max(1, std::min((n4 + kSelHistThreads - 1) / kSelHistThreads, kSelBlocks));
    const int grid_c = std::max(1, std::min((n4 + kSelThreads - 1) / kSelThreads, kSelBlocks));
    kernels::launch_pdl(select_begin_kernel, dim3(1, n_tok), dim3(kTopkThreads), 0, s, scores, n, K, out, out_ld, out_n,
                        pos, ratio, block_size, st, stride);
    kernels::launch_pdl(select_hist12_kernel, dim3(grid_h, n_tok), dim3(kSelHistThreads), 0, s, scores, n, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_collect1_kernel, dim3(grid_c, n_tok), dim3(kSelThreads), 0, s, scores, n, K, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_collect2_kernel, dim3(grid_c, n_tok), dim3(kSelThreads), 0, s, scores, n, pos, ratio,
                        block_size, st, stride);
    kernels::launch_pdl(select_final_kernel, dim3(1, n_tok), dim3(kTopkThreads), 0, s, scores, n, out, out_ld, out_n,
                        pos, ratio, block_size, st, stride);
}
}  // namespace

void indexer_rank_batch_dev(const IndexerBatchDevArgs& a, const float* qr, const int32_t* qpos, float* iq_buf,
                            const float* iw_buf, void* workspace, size_t workspace_bytes, void* stream) {
    if (a.n_rows < 1 || a.n_rows > kMaxRows || a.max_n_comp < 1 || a.format != CacheFormat::Fp8 || !a.seg_comp_ik ||
        !a.row_seg || !a.w_q || !a.rope_freq || !a.out_ids || !a.out_n || !workspace) {
        throw std::invalid_argument("indexer_rank_batch_dev: bad args");
    }
    if ((a.mode == IndexMode::Level1 || a.mode == IndexMode::Level2) && (!a.cand_ids || !a.cand_n)) {
        throw std::invalid_argument("indexer_rank_batch_dev: missing candidate buffers");
    }
    cudaStream_t s = as_stream(stream);
    gemv_bf16(a.w_q, qr, a.n_rows, 1280, kIdxHeads * kIdxDim, iq_buf, stream);
    kernels::launch_pdl(idx_rope_round_kernel, dim3(a.n_rows, kIdxHeads), dim3(kIdxDim), 0, s, iq_buf, qpos,
                        a.rope_freq, true);
    check_launch("idx_rope_round_batch_dev");

    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    const int sms = device_sms();
    uint8_t* ws_raw = static_cast<uint8_t*>(workspace);
    const uintptr_t ws_base_addr = reinterpret_cast<uintptr_t>(ws_raw);
    const size_t align_pad = (256u - (ws_base_addr & 255u)) & 255u;
    uint8_t* ws_aligned = ws_raw + align_pad;
    const size_t ws_cap = workspace_bytes > align_pad ? (workspace_bytes - align_pad) : 0u;

    if (a.mode == IndexMode::Level2) {
        const int cand_cap = std::min(a.cand_blocks, kMaxCandBlocks);
        const int score_ld = std::min(a.max_n_comp, cand_cap * a.block_size);
        const size_t per_row = (size_t) score_ld * sizeof(float);
        const int tile_rows = per_row > 0 ? std::min(a.n_rows, (int) (ws_cap / per_row)) : 0;
        if (tile_rows < 1) throw std::invalid_argument("indexer_rank_batch_dev: workspace too small for Level2");
        float* scores_base = reinterpret_cast<float*>(ws_aligned);
        for (int r0 = 0; r0 < a.n_rows; r0 += tile_rows) {
            const int nr = std::min(tile_rows, a.n_rows - r0);
            const int n_tiles = (score_ld + kTcRows - 1) / kTcRows;
            const int gx = std::max(1, std::min(n_tiles, std::max(kL2Blocks, (6 * sms) / nr)));
            kernels::launch_pdl(idx_score_l2_tc_dev_kernel, dim3(gx, nr), dim3(kL2Threads), kL2Smem, s, iq_buf, iw_buf,
                                qpos, a.seg_comp_ik, a.row_seg, r0, a.max_n_comp, score_ld, a.ratio, a.block_size,
                                a.cand_ids, a.cand_n, w_scale, scores_base);
            check_launch("idx_score_l2_tc_dev");
            kernels::launch_pdl(topk_l2_dev_kernel, dim3(nr), dim3(kTopkThreads), 0, s, scores_base, a.max_n_comp,
                                score_ld, kTopK, a.out_ids, kTopK, a.out_n, qpos, r0, a.ratio, a.block_size, a.cand_ids,
                                a.cand_n);
            check_launch("topk_l2_dev");
        }
    } else {
        const int n_blk_max = (a.max_n_comp + a.block_size - 1) / a.block_size;
        const size_t sel_per_row = sel_stride(a.max_n_comp);
        auto bytes_for = [&](int nr) {
            const size_t sb = align256_sz((size_t) nr * (size_t) a.max_n_comp * sizeof(float));
            const size_t bb =
                a.mode == IndexMode::Level1 ? align256_sz((size_t) nr * (size_t) n_blk_max * sizeof(float)) : 0u;
            return sb + bb + (size_t) nr * sel_per_row;
        };
        int tile_rows = 0;
        for (int nr = 1; nr <= a.n_rows; ++nr) {
            if (bytes_for(nr) <= ws_cap) tile_rows = nr;
            else break;
        }
        if (tile_rows < 1) throw std::invalid_argument("indexer_rank_batch_dev: workspace too small");
        for (int r0 = 0; r0 < a.n_rows; r0 += tile_rows) {
            const int nr = std::min(tile_rows, a.n_rows - r0);
            float* scores_base = reinterpret_cast<float*>(ws_aligned);
            const size_t scores_bytes = align256_sz((size_t) nr * (size_t) a.max_n_comp * sizeof(float));
            float* bscore_base = reinterpret_cast<float*>(ws_aligned + scores_bytes);
            const size_t bscore_bytes =
                a.mode == IndexMode::Level1 ? align256_sz((size_t) nr * (size_t) n_blk_max * sizeof(float)) : 0u;
            SelState* sel_base = reinterpret_cast<SelState*>(ws_aligned + scores_bytes + bscore_bytes);

            const int n_tiles = (a.max_n_comp + kTcRows - 1) / kTcRows;
            const int gx = std::max(1, std::min(n_tiles, std::max(1, (6 * sms) / nr)));
            kernels::launch_pdl(idx_score_l2_tc_dev_kernel, dim3(gx, nr), dim3(kL2Threads), kL2Smem, s, iq_buf, iw_buf,
                                qpos, a.seg_comp_ik, a.row_seg, r0, a.max_n_comp, a.max_n_comp, a.ratio, a.block_size,
                                (const int32_t*) nullptr, (const int32_t*) nullptr, w_scale, scores_base);
            check_launch("idx_score_full_dev");
            if (a.mode == IndexMode::Level1) {
                const int max_bx = std::max(1, (2 * sms + nr - 1) / nr);
                dim3 gb(std::max(1, std::min((n_blk_max + 127) / 128, max_bx)), nr);
                kernels::launch_pdl(block_max_dev_kernel, gb, dim3(128), 0, s, scores_base, qpos + r0, a.max_n_comp,
                                    n_blk_max, a.ratio, a.block_size, bscore_base);
                select_top_per_row(bscore_base, n_blk_max, std::min(a.cand_blocks, kMaxCandBlocks),
                                   a.cand_ids + (size_t) r0 * kMaxCandBlocks, kMaxCandBlocks, a.cand_n + r0, qpos + r0,
                                   a.ratio, a.block_size, sel_base, nr, s);
                check_launch("cand_blocks_dev");
            }
            select_top_per_row(scores_base, a.max_n_comp, kTopK, a.out_ids + (size_t) r0 * kTopK, kTopK, a.out_n + r0,
                               qpos + r0, a.ratio, 0, sel_base, nr, s);
            check_launch("idx_topk_dev");
        }
    }

    if (a.seg_dfly_sel && a.row_local) {
        kernels::launch_pdl(copy_dfly_sel_dev_kernel, dim3(a.n_rows), dim3(256), 0, s, a.out_ids, a.row_seg,
                            a.row_local, a.seg_dfly_sel);
        check_launch("copy_dfly_sel_dev");
    }
}

// ---- batched prompt entry points ------------------------------------------------------------------------------

void gemm_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) {
    if (n_tokens < 1 || in % kGemmK) throw std::invalid_argument("gemm_bf16: bad shape");
    if (out == kIdxHeads) {
        static_assert(kIdxHeads == 32);
        // Flatten both column tiles into grid.x so a million rows cannot overflow grid.y.
        index_weights_kernel<<<2 * (1 + (n_tokens - 1) / 16), 32, 0, as_stream(stream)>>>(w, x, n_tokens, in, y);
        check_launch("index_weights");
        return;
    }
    gemm_bf16_kernel<<<dim3((out + kGemmN - 1) / kGemmN, (n_tokens + kGemmM - 1) / kGemmM), 128, 0, as_stream(stream)>>>(
        w, x, n_tokens, in, out, y);
    check_launch("gemm_bf16");
}

void window_stage_copy(const uint8_t* ring, uint8_t* stage, int stage_cap, int64_t p_lo, int count, CacheFormat fmt,
                       void* stream) {
    if (count <= 0) return;
    window_copy_kernel<<<count, win_row_bytes(fmt) / 16, 0, as_stream(stream)>>>(reinterpret_cast<const uint4*>(ring),
                                                                    reinterpret_cast<uint4*>(stage), stage_cap, p_lo);
    check_launch("window_stage_copy");
}

void kv_window_stage(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps,
                     const float* rope_freq, uint8_t* stage, int stage_cap, uint8_t* ring, int ring_from, CacheFormat fmt,
                     void* stream) {
    if (n_tokens < 1) throw std::invalid_argument("kv_window_stage: bad token count");
    kv_window_stage_kernel<<<n_tokens, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, stage,
                                                                        stage_cap, ring, ring_from, fmt == CacheFormat::Fp8);
    check_launch("kv_window_stage");
}

size_t compress_batch_workspace_bytes(int max_tokens) {
    return (size_t) max_tokens * (3 * kLatent * sizeof(float) + sizeof(int32_t)) + 256;
}

void compress_batch(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > 65535 || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress_batch: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + (size_t) n_tokens * kLatent;
    float* pre = csc + (size_t) n_tokens * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + (size_t) n_tokens * kLatent);
    gemm_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemm_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    const float* sc = a.ratio > 1 ? csc : nullptr;
    compress_batch_kernel<<<n_tokens, kLatent, 0, s>>>(ckv, sc, pos, a.ratio, a.rms_eps, a.norm_w, a.rope_freq, a.state_kv,
                                                       a.state_score, a.comp_kv, pre, row_of, a.format == CacheFormat::Fp8);
    check_launch("compress_batch");
    compress_state_kernel<<<1, kLatent, 0, s>>>(ckv, sc, pos, n_tokens, a.ratio, a.state_kv, a.state_score);
    check_launch("compress_state");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}

namespace {
IdxWs carve_batch(void* base, int T, int max_comp) {
    IdxWs w;
    float* p = static_cast<float*>(base);
    w.iq = p;      p += (size_t) T * kIdxHeads * kIdxDim;
    w.iw = p;      p += (size_t) T * kIdxHeads;
    w.scores = p;  p += (size_t) T * max_comp;
    w.bscore = p;  p += (size_t) T * max_comp;
    w.blk_ok = reinterpret_cast<uint8_t*>(p);
    return w;
}
}  // namespace

size_t indexer_batch_workspace_bytes(int max_tokens, int max_comp) {
    return (size_t) max_tokens * (kIdxHeads * kIdxDim + kIdxHeads) * sizeof(float) +
           (size_t) max_tokens * max_comp * (2 * sizeof(float) + 1) + 256;
}

void indexer_select_batch(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens,
                          void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > 65535 || a.n_comp < 1) throw std::invalid_argument("indexer_select_batch: bad args");
    cudaStream_t s = as_stream(stream);
    const IdxWs w = carve_batch(workspace, n_tokens, a.n_comp);
    gemm_bf16(a.w_q, qr, n_tokens, 1280, kIdxHeads * kIdxDim, w.iq, stream);
    idx_rope_round_kernel<<<dim3(n_tokens, kIdxHeads), kIdxDim, 0, s>>>(w.iq, pos, a.rope_freq, a.format == CacheFormat::Fp8);
    gemm_bf16(a.w_proj, x, n_tokens, a.n_embd, kIdxHeads, w.iw, stream);
    const int n_blk = (a.n_comp + a.block_size - 1) / a.block_size;
    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    if (a.format == CacheFormat::Fp8 && a.mode == IndexMode::Level2) {
        run_level2_tc(a, w.iq, w.iw, pos, n_tokens, w_scale, w.scores, nullptr, s);
        return;
    }
    if (a.mode == IndexMode::Level2) mark_blocks_kernel<<<n_tokens, 256, 0, s>>>(a.cand_ids, a.cand_n, n_blk, pos, a.n_comp, a.ratio,
                                                          a.block_size, w.blk_ok);
    // the fp16 cache keeps idx_score_kernel
    if (a.format == CacheFormat::Fp8) {
        const int n_tiles = (a.n_comp + kTcRows - 1) / kTcRows;
        const int gy = (n_tokens + kTcTok - 1) / kTcTok;
        const int gx = std::max(1, std::min(n_tiles, gy == 1 ? 2 * device_sms() : kTcScoreBlocks));
        launch_idx_score_tc<kTcTok>(dim3(gx, gy), s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
    } else {
        dim3 grid(std::min((a.n_comp + 127) / 128, kScoreBlocks), n_tokens);
        idx_score_kernel<<<grid, 128, 0, s>>>(w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio,
                                              a.block_size, a.mode == IndexMode::Level2 ? w.blk_ok : nullptr, n_blk,
                                              w_scale, w.scores);
    }
    check_launch("idx_score");
    if (a.mode == IndexMode::Level1) {
        dim3 g((n_blk + 127) / 128, n_tokens);
        block_max_kernel<<<g, 128, 0, s>>>(w.scores, pos, a.n_comp, a.ratio, a.block_size, w.bscore);
        topk_kernel<<<n_tokens, kTopkThreads, 0, s>>>(w.bscore, n_blk, std::min(a.cand_blocks, kMaxCandBlocks), a.cand_ids,
                                                      kMaxCandBlocks, a.cand_n, pos, a.ratio, a.block_size);
        check_launch("cand_blocks");
    }
    topk_kernel<<<n_tokens, kTopkThreads, 0, s>>>(w.scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, 0);
    check_launch("idx_topk");
}


}  // namespace basalt::models::deepseek41
