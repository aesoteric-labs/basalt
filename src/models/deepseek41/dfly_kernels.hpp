// src/models/deepseek41/dfly_kernels.hpp - device kernels for DeepSeek-V4.1 DFly2 speculative decoding:
// fused norm+concat, slot-0 gated fusion, block input assembly, target KV context gather (Fp8/Fp4 & Fp16),
// split-K FP32 sparse+local MQA attention, gated causal block attention for attentive correction, and greedy
// argmax + calibrated softmax confidence.
#pragma once

#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

/// out[0..dim) = rms_norm(a, wa, eps); out[dim..2*dim) = rms_norm(b, wb, eps).
void dfly_norm_concat(const float* a, const float* b, const float* wa, const float* wb, int dim, float eps,
                      float* out, void* stream);

/// out[i] = base[i] + gate[i] * proj[i] for i in [0, dim).
void dfly_gated_add(const float* base, const float* proj, const float* gate, int dim, float* out, void* stream);

/// Populates the 4-stream mHC input `x4[block_size][4][dim]`, stream-0 `cur[block_size][dim]`, and `dpos[block_size]`
/// (`anchor_pos + r`). Row 0 receives `slot0[dim]`; rows 1..block_size-1 receive `mask_emb[dim]`.
void dfly_build_block_inputs(const float* slot0, const float* mask_emb, int dim, int block_size, int64_t anchor_pos,
                             float* x4, float* cur, int32_t* dpos, void* stream);

/// Gathers and dequantizes a target layer's sparse top-512 compressed rows (`comp_kv` indexed by `sel_ids[0..511]`,
/// masked to `[0, anchor_pos)`) into `ctx_kv[0..511][512]` and the 128-token local SWA window (`win_ring` at slots
/// `p % win_cap` for `p` in `[anchor_pos - 128, anchor_pos)`) into `ctx_kv[512..639][512]`. Sets `ctx_valid[0..639]`
/// (1 = valid, 0 = masked) and `ctx_valid[640..640+block_size-1] = 1` when `block_size > 0`.
void dfly_gather_context(const void* comp_kv, const void* win_ring, const int32_t* sel_ids, int64_t anchor_pos,
                         int win_cap, CacheFormat fmt, int block_size, float* ctx_kv, uint8_t* ctx_valid, void* stream);

/// Workspace floats required by `dfly_mqa_attend` for up to `max_queries` queries and `max_keys` keys.
size_t dfly_mqa_workspace_floats(int max_queries, int max_keys);

/// Split-K FP32 attention over `ctx_kv[n_keys][512]` masked by `ctx_valid[n_keys]` for `n_queries` queries
/// `q[n_queries][64][512]` with per-head `sinks[64]` and scale `512^-0.5`. Dead rows (all keys invalid) output zero.
/// When `apply_inv_rope` is true, applies inverse RoPE (`rope`, `pos[t]`) to dims 448..511 of `out`.
void dfly_mqa_attend(const float* q, const float* ctx_kv, const uint8_t* ctx_valid, int n_keys, int n_queries,
                     const float* sinks, const int32_t* pos, const RopeTable& rope, bool apply_inv_rope,
                     float* workspace, float* out, void* stream);

/// Attentive correction gated causal block attention at `slot` (1..block_size-1):
/// reads `block_kv[0..slot][512]` with `rel_bias[h][slot - k]` and `block_sink[h]`, gates by
/// `tanh(gate[h] + gate_bias[h][slot])`, and adds onto `ctx_read[64][512]` -> `out[64][512]` (before inverse RoPE).
void dfly_block_attention(const float* q, const float* block_kv, const float* ctx_read, const float* gate,
                          const float* gate_bias, const float* rel_bias, const float* block_sink, int slot,
                          int bias_stride, float* out, void* stream);

/// out[i] = a[i] + b[i] + c[i] for i in [0, n).
void dfly_add_three(const float* a, const float* b, const float* c, int n, float* out, void* stream);

/// Workspace bytes required by `dfly_top1_conf`.
size_t dfly_top1_conf_workspace_bytes();

/// Greedy argmax (tie-broken to lowest token id) + calibrated softmax top-1 probability over `logits[n_vocab]`.
void dfly_top1_conf(const float* logits, int n_vocab, int32_t* pick_out, float* conf_out, void* workspace,
                    void* stream);

}  // namespace basalt::models::deepseek41
