// src/models/deepseek41/kernels/attn_index_shortlist_launch.cuh - overflow fallback kernel and host launchers
// for multi-block prefill select_top and exact stride-8 two-stage shortlist indexing.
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
#pragma once

#include "attn_index_shortlist.cuh"

namespace basalt::models::deepseek41 {
namespace {

// Multi-block select_top tiled into waves of `sel_cap` tokens so small-batch / long-context prefill calls
// (n > kSelOneBlock and n_tok < device_sms()) fan out across idle SMs without penalizing large batches that
// already saturate all SMs with single-kernel zero-SelState-DRAM topk_kernel.
void select_top_batched(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n,
                        const int32_t* pos, int ratio, int block_size, void* sel_ws, size_t sel_ws_bytes, int n_tok,
                        cudaStream_t s) {
    const size_t stride = align256_sz(sizeof(SelState));
    const int sms = device_sms();
    if (n <= kSelOneBlock || n_tok >= sms || sel_ws == nullptr || sel_ws_bytes < stride) {
        topk_kernel<<<n_tok, kTopkThreads, 0, s>>>(scores, n, K, out, out_ld, out_n, pos, ratio, block_size);
        return;
    }
    const uintptr_t aligned = align256_sz(reinterpret_cast<uintptr_t>(sel_ws));
    const size_t pad = aligned - reinterpret_cast<uintptr_t>(sel_ws);
    if (sel_ws_bytes <= pad || (sel_ws_bytes - pad) < stride) {
        topk_kernel<<<n_tok, kTopkThreads, 0, s>>>(scores, n, K, out, out_ld, out_n, pos, ratio, block_size);
        return;
    }
    SelState* st = reinterpret_cast<SelState*>(aligned);
    const int sel_cap = std::max(1, (int) ((sel_ws_bytes - pad) / stride));
    const int n4 = (n + 3) >> 2;
    for (int t0 = 0; t0 < n_tok; t0 += sel_cap) {
        const int step = std::min(sel_cap, n_tok - t0);
        const int cap_blk = std::max(4, std::min(kSelBlocks, (4 * sms + step - 1) / step));
        const int grid_h = std::max(1, std::min((n4 + kSelHistThreads - 1) / kSelHistThreads, cap_blk));
        const int grid_c = std::max(1, std::min((n4 + kSelThreads - 1) / kSelThreads, cap_blk));
        const float* sc = scores + (size_t) t0 * n;
        int32_t* oo = out + (size_t) t0 * out_ld;
        int32_t* on = out_n + t0;
        const int32_t* pp = pos + t0;
        select_begin_kernel<<<dim3(1, step), kTopkThreads, 0, s>>>(sc, n, K, oo, out_ld, on, pp, ratio, block_size,
                                                                   st, stride);
        select_hist12_kernel<<<dim3(grid_h, step), kSelHistThreads, 0, s>>>(sc, n, pp, ratio, block_size, st, stride);
        select_collect1_kernel<<<dim3(grid_c, step), kSelThreads, 0, s>>>(sc, n, K, pp, ratio, block_size, st, stride);
        select_collect2_kernel<<<dim3(grid_c, step), kSelThreads, 0, s>>>(sc, n, pp, ratio, block_size, st, stride);
        select_final_kernel<<<dim3(1, step), kTopkThreads, 0, s>>>(sc, n, oo, out_ld, on, pp, ratio, block_size, st,
                                                                   stride);
    }
}

void run_prefill_shortlist_fp8(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens,
                               void* workspace, cudaStream_t s) {
    const ShortlistWs w = carve_shortlist_batch(workspace, n_tokens, a.n_comp);
    gemm_bf16(a.w_q, qr, n_tokens, 1280, kIdxHeads * kIdxDim, w.iq, s);
    idx_rope_round_kernel<<<dim3(n_tokens, kIdxHeads), kIdxDim, 0, s>>>(w.iq, pos, a.rope_freq, true);
    gemm_bf16(a.w_proj, x, n_tokens, a.n_embd, kIdxHeads, w.iw, s);

    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    const int n_coarse = (a.n_comp + kIdxShortlistStride - 1) / kIdxShortlistStride;
    const int gy = (n_tokens + kTcTok - 1) / kTcTok;
    const int sms = device_sms();
    constexpr size_t kTcSmem = tc_smem_bytes<kTcTok>();
    static_assert(kTcSmem <= 49152, "shortlist MXFP4 indexer smem fits in default 48 KiB dynamic shared memory");

    // Stage 1: stride-8 coarse scoring + exact K-th largest threshold tau_ord[t].
    const int c_tiles = (n_coarse + kTcRows - 1) / kTcRows;
    const int c_gx = std::max(1, std::min(c_tiles, gy == 1 ? 2 * sms : kTcScoreBlocks));
    idx_score_tc_coarse_kernel<kTcTok><<<dim3(c_gx, gy), kTcTok * 64, kTcSmem, s>>>(
        w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.coarse);
    check_launch("idx_score_tc_coarse");
    coarse_threshold_kernel<<<n_tokens, kTopkThreads, 0, s>>>(
        w.coarse, a.n_comp, n_coarse, kTopK, pos, a.ratio, w.tau_ord, w.short_cnt, w.overflow, w.any_overflow);
    check_launch("coarse_threshold");

    // Stage 2: full scoring emitting only ord >= tau_ord[t] into compact shortlist (+ fused Level-1 block_max).
    const int f_tiles = (a.n_comp + kTcRows - 1) / kTcRows;
    const int f_gx = std::max(1, std::min(f_tiles, gy == 1 ? 2 * sms : kTcScoreBlocks));
    float* bscore = a.mode == IndexMode::Level1 ? w.coarse : nullptr;
    idx_score_tc_filter_kernel<kTcTok><<<dim3(f_gx, gy), kTcTok * 64, kTcSmem, s>>>(
        w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.tau_ord, w.short_scores, w.short_ids,
        w.short_cnt, w.overflow, w.any_overflow, bscore);
    check_launch("idx_score_tc_filter");

    // Stage 3: compact radix top-K + zero-sync exact overflow fallback.
    topk_shortlist_kernel<<<n_tokens, kTopkThreads, 0, s>>>(
        w.short_scores, w.short_ids, w.short_cnt, w.overflow, w.any_overflow, kTopK, a.out_ids, kTopK, a.out_n);
    check_launch("topk_shortlist");
    idx_score_overflow_topk_kernel<<<n_tokens, kL2Threads, kOverflowSmemBytes, s>>>(
        w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio, w_scale, kTopK, w.overflow, w.any_overflow, a.out_ids, kTopK,
        a.out_n);
    check_launch("idx_score_overflow_topk");

    // Level-1 candidate blocks (short_scores/short_ids are now dead and reused as SelState if n_coarse > kSelOneBlock).
    if (a.mode == IndexMode::Level1) {
        select_top_batched(w.coarse, n_coarse, std::min(a.cand_blocks, kMaxCandBlocks), a.cand_ids, kMaxCandBlocks,
                           a.cand_n, pos, a.ratio, a.block_size, w.sel, w.sel_avail, n_tokens, s);
        check_launch("cand_blocks_shortlist");
    }
}

}  // namespace
}  // namespace basalt::models::deepseek41
