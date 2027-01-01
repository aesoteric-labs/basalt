// include/basalt/models/deepseek41/attn.hpp - DeepSeek-V4.1 attention, compute side: the query path, sparse MQA over
// the window and the selected compressed latents with an attention sink, the inverse RoPE, and the grouped low-rank
// output projection.
//
// All activations are fp32 device pointers; a call takes T tokens (1..8; the projections up to kAttnMaxRows). The
// exact FP32 path is bitwise independent of T and the token's place in the call; the packed/FP16 TC MQA path matches
// within FP16 tensor-core tolerance across T/row count because split-K adapts to batch size. Dense projections run
// basalt::kernels::native_mmvq on the GGUF blocks.
// Every launch enqueues on `stream`, which must be non-null (native_mmvq's rule).
//
// Layout summary (details in the function comments):
//   x_q8_1  the layer's attention input (after attn_norm) quantised with native_quantize_q8_1(x, xq, 5120, T)
//   qr      [T][1280]      normalised low-rank query (also the indexer's input)
//   q       [T][64][512]   query heads, RoPE applied to dims 448..511
//   attn    [T][64][512]   attention result, inverse RoPE applied to dims 448..511
//   out     [T][5120]      attention output (before the mHC post-mix)
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

constexpr int kAttnEmbd = 5120;
constexpr int kAttnHeads = 64;
constexpr int kAttnHeadDim = 512;
constexpr int kAttnRopeDim = 64;                       ///< the last dims of a head are rotated (interleaved pairs)
constexpr int kAttnNopeDim = kAttnHeadDim - kAttnRopeDim;
constexpr int kAttnQRank = 1280;
constexpr int kAttnGroups = 8;
constexpr int kAttnGroupIn = kAttnHeads * kAttnHeadDim / kAttnGroups;   ///< 4096
constexpr int kAttnOutRank = 1024;                     ///< per group
constexpr int kAttnWindow = 128;
constexpr int kAttnMaxTokens = 8;                      ///< tokens of a sparse_mqa call (a session's window)
constexpr int kAttnMaxRows = 64;                       ///< rows of host-marshaled MqaBatchArgs (a main-model batch window)
constexpr int kAttnBatchDevMaxRows = 128;              ///< rows of device-pointer sparse_mqa_batch_dev and dense attention projections
constexpr int kAttnChunk = 64;                         ///< keys per partial-attention block

// ---- RoPE -------------------------------------------------------------------------------------------------------

/// Per-pair angular steps of one RoPE flavour (YaRN folded in): the angle of pair i at position p is p * step[i].
struct RopeTable {
    float step[kAttnRopeDim / 2];
    float mscale;                                      ///< multiplies cos and sin
};

/// ggml's rope_ext parameters -> the table. ext_factor = 0 disables YaRN.
RopeTable make_rope_table(float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast,
                          float beta_slow, int n_ctx_orig);

/// Layers with compress ratio 0 (window only): base 10000, no scaling.
RopeTable rope_table_window();
/// Layers with a compressed cache (also the compressed rows themselves): the compressed base and the YaRN extension
/// (`factor` over `n_ctx_orig` trained positions); the defaults are the published ones.
RopeTable rope_table_compressed(float freq_base = 160000.0f, float factor = 16.0f, float beta_fast = 32.0f,
                                float beta_slow = 1.0f, int n_ctx_orig = 65536);

/// In-place RoPE of the last 64 dims of rows[n_rows][row_stride] (fp32) at positions pos[row / rows_per_pos].
/// `inverse` rotates the other way (the attention output's inverse RoPE).
void rope_rows(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos, const RopeTable& rope,
               bool inverse, void* stream);

// ---- query path -------------------------------------------------------------------------------------------------

struct QPathWeights {
    const void* wq_a;                                  ///< GGUF blocks, [1280 rows][5120]
    int wq_a_type;                                     ///< ggml type id (Q6_K = 14, Q8_0 = 8, ...)
    const float* q_norm;                               ///< [1280]
    const void* wq_b;                                  ///< [32768 rows][1280]
    int wq_b_type;
    float rms_eps = 1e-20f;
};

/// Bytes of qr's q8_1 rows for n_tokens.
size_t q_path_scratch_bytes(int n_tokens);

/// qr = rms_norm(wq_a . x) * q_norm; q = rope(wq_b . qr). `qr_q8_1` holds q_path_scratch_bytes; `pos` is the
/// device array of the T absolute token positions.
void q_path(const void* x_q8_1, const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope,
            void* qr_q8_1, float* qr, float* q, void* stream);
/// The two halves of q_path: the normed latent qr and its q8_1 rows, then the heads q from them.
void q_latent(const void* x_q8_1, const QPathWeights& w, int n_tokens, float* qr, void* qr_q8_1, void* stream);
/// In-place RMS norm + q8_1 quantization of pre-projected query latent qr[n_tokens][kAttnQRank].
void q_norm_q8_1(float* qr, const float* q_norm, float rms_eps, int n_tokens, void* qr_q8_1, void* stream);
/// Fused `q_norm_q8_1` + `kv_window_batch_dev` in one PDL launch (for `fuse_qkv` layers where `wq_a` and `wkv`
/// already ran together): blockIdx.y == 0 normalizes and quantizes `qr` into `qr_q8_1`; blockIdx.y == 1 normalizes,
/// rotates, and stores `kv_raw` into each row's device-resolved window ring `layer_rings[row_seg[t]]`.
/// `kv_packed == true` selects packed FP8 (`CacheFormat::Fp8`), `false` selects FP16 (`CacheFormat::Fp16`).
/// Bitwise identical to `q_norm_q8_1` + `kv_window_batch_dev`.
void q_norm_q8_1_kv_window_batch_dev(float* qr, const float* q_norm, void* qr_q8_1, const float* kv_raw,
                                     const float* kv_norm, const int32_t* pos, const float* freq,
                                     void* const* layer_rings, const uint8_t* row_seg, bool kv_packed, float rms_eps,
                                     int n_tokens, void* stream);
/// Unrotated query head projection `q = wq_b . qr_q8_1` (for callers fusing forward RoPE into sparse_mqa).
void q_heads_proj(const QPathWeights& w, int n_tokens, const void* qr_q8_1, float* q, void* stream);
void q_heads(const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope, const void* qr_q8_1,
             float* q, void* stream);

// ---- sparse MQA -------------------------------------------------------------------------------------------------

/// The rows a latent is read from: plain fp32 or fp16 [512], or the caches' packed rows (attn_index.hpp): Fp8 the
/// window rows (kWinRowBytes), Fp4 the compressed rows (kCompRowBytes).
enum class LatentType { F32, F16, Fp8, Fp4 };

/// Keys and values are the same 512-wide latent. Per token the keys are
///   window: win_n[t] rows, row j at slot (win_start[t] + j) % win_cap of `win` (ring order is irrelevant to the sum)
///   selected: sel[t][0..n_sel) row ids of `comp`; an id < 0 or >= comp_limit[t] is masked out.
/// score = q . k * scale; the per-head sink joins the softmax denominator and has no value. The type pairs read are
/// (Fp8, Fp4) and (F16, F16), the model's caches, and (F16, F32), (F32, F32).
struct MqaArgs {
    int n_tokens = 1;
    const float* q = nullptr;                          ///< [T][64][512]
    const void* win = nullptr;                         ///< ring [win_cap][512]
    LatentType win_type = LatentType::F32;
    int win_cap = kAttnWindow;
    const int32_t* win_start = nullptr;                ///< [T]
    const int32_t* win_n = nullptr;                    ///< [T], at most 128
    const void* comp = nullptr;                        ///< compressed rows
    LatentType comp_type = LatentType::F32;
    const int32_t* sel = nullptr;                      ///< [T][n_sel]; null or n_sel == 0: window only
    int n_sel = 0;                                     ///< at most 512
    const int32_t* comp_limit = nullptr;               ///< [T]: visible rows (ids at or above are masked)
    const float* sinks = nullptr;                      ///< [64]
    float scale = 0.044194174f;                        ///< 512^-0.5
    const int32_t* pos = nullptr;                      ///< [T] absolute positions (forward Q RoPE & inverse RoPE)
    RopeTable rope;                                    ///< the layer's flavour (the window rows' and queries')
    float* out = nullptr;                              ///< [T][64][512], inverse RoPE applied (may be null if out_q8)
    void* out_q8 = nullptr;                            ///< optional fused q8_1 output [T * 64 * 16] Q8_1 blocks
    bool apply_q_rope = false;                         ///< apply forward RoPE to dims 448..511 of `q` on load
};

/// Floats of workspace sparse_mqa needs.
size_t sparse_mqa_workspace_floats(int n_tokens, int n_sel);

void sparse_mqa(const MqaArgs& a, float* workspace, void* stream);

/// Per-segment cache pointers for ragged multi-segment sparse MQA.
/// `dpos` holds [pos, win_start, win_n, comp_limit] at stride `pos_stride` ints each.
struct MqaBatchSeg {
    const void* win = nullptr;                         ///< ring [win_cap][512]
    const void* comp = nullptr;                        ///< compressed rows (may be null when n_sel == 0)
    const int32_t* dpos = nullptr;                     ///< [4 * pos_stride]: pos, win_start, win_n, comp_limit
};

/// Ragged batch sparse MQA across 1..kAttnMaxRows rows belonging to 1..kAttnMaxRows segments; bitwise identical to
/// calling sparse_mqa() once per segment on the exact FP32 path and equivalent within FP16 tensor-core tolerance on
/// the packed/FP16 TC path (independent of `ws_cap`).
struct MqaBatchArgs {
    int n_rows = 0;                                    ///< total rows across segments (1..kAttnMaxRows)
    int n_segs = 0;                                    ///< segments (1..kAttnMaxRows)
    int pos_stride = kAttnMaxTokens;                   ///< int32 stride inside each segment's dpos
    int win_cap = kAttnWindow;
    LatentType win_type = LatentType::F32;
    LatentType comp_type = LatentType::F32;
    int n_sel = 0;                                     ///< at most 512
    float scale = 0.044194174f;
    const float* q = nullptr;                          ///< [n_rows][64][512]
    const int32_t* sel = nullptr;                      ///< [n_rows][n_sel]; null or n_sel == 0: window only
    const float* sinks = nullptr;                      ///< [64]
    const int32_t* qpos = nullptr;                     ///< [n_rows] absolute positions (forward Q RoPE & inverse RoPE)
    RopeTable rope;
    float* out = nullptr;                              ///< [n_rows][64][512] (may be null if out_q8)
    void* out_q8 = nullptr;                            ///< optional fused q8_1 output [n_rows * 64 * 16] Q8_1 blocks
    bool apply_q_rope = false;                         ///< apply forward RoPE to dims 448..511 of `q` on load
    MqaBatchSeg seg[kAttnMaxRows];
    uint8_t row_seg[kAttnMaxRows] = {};
    uint8_t row_local[kAttnMaxRows] = {};
};
static_assert(sizeof(MqaBatchArgs) <= 4096, "MqaBatchArgs must fit comfortably in CUDA kernel parameter space");

/// Runs ragged sparse MQA over `a.n_rows` rows in tiles of at most `ws_cap` rows (workspace sized for `ws_cap`).
void sparse_mqa_batch(const MqaBatchArgs& a, int ws_cap, float* workspace, void* stream);

/// Graph-capturable ragged batch sparse MQA: fixed per-(card, layer, n_rows) geometry in kernel params, with
/// per-segment pointers (`seg_win`, `seg_comp`, `seg_dpos`) and `row_seg`/`row_local` read from device memory at
/// replay time. Bitwise identical to sparse_mqa_batch().
struct MqaBatchDevArgs {
    int n_rows = 0;                                    ///< total rows across segments (1..kAttnBatchDevMaxRows)
    int pos_stride = kAttnMaxTokens;                   ///< int32 stride inside each segment's dpos
    int dpos_layer_offset = 0;                         ///< int32 offset into each segment's dpos for this layer
    int win_cap = kAttnWindow;
    LatentType win_type = LatentType::F32;
    LatentType comp_type = LatentType::F32;
    int n_sel = 0;                                     ///< at most 512
    float scale = 0.044194174f;
    const float* q = nullptr;                          ///< [n_rows][64][512]
    const int32_t* sel = nullptr;                      ///< [n_rows][n_sel]; null or n_sel == 0: window only
    const float* sinks = nullptr;                      ///< [64]
    const int32_t* qpos = nullptr;                     ///< [n_rows] absolute positions (forward Q RoPE & inverse RoPE)
    RopeTable rope;
    float* out = nullptr;                              ///< [n_rows][64][512] (may be null if out_q8)
    void* out_q8 = nullptr;                            ///< optional fused q8_1 output [n_rows * 64 * 16] Q8_1 blocks
    bool apply_q_rope = false;                         ///< apply forward RoPE to dims 448..511 of `q` on load
    const void* const* seg_win = nullptr;              ///< device ptr: [kAttnMaxRows] per-segment ring pointer
    const void* const* seg_comp = nullptr;             ///< device ptr: [kAttnMaxRows] per-segment comp_kv pointer (null when n_sel == 0)
    const int32_t* const* seg_dpos = nullptr;          ///< device ptr: [kAttnMaxRows] per-segment dpos base pointer
    const uint8_t* row_seg = nullptr;                  ///< device ptr: [kAttnMaxRows] segment index of row r
    const uint8_t* row_local = nullptr;                ///< device ptr: [kAttnMaxRows] local row index within segment
};

/// Runs graph-capturable ragged sparse MQA over `a.n_rows` rows in tiles of at most `ws_cap` rows.
void sparse_mqa_batch_dev(const MqaBatchDevArgs& a, int ws_cap, float* workspace, void* stream);

// ---- grouped output ---------------------------------------------------------------------------------------------

struct AttnOutWeights {
    const void* wo_a;                                  ///< [8 groups * 1024 rows][4096], group g = rows g*1024..
    int wo_a_type;
    const void* wo_b;                                  ///< [5120 rows][8192]
    int wo_b_type;
};

size_t attn_out_scratch_bytes(int n_tokens);
size_t attn_out_scratch_floats(int n_tokens);

/// oa[t][g*1024 + r] = wo_a[g] . attn[t][g*4096 ..]; out = wo_b . oa. `xq_scratch`: attn_out_scratch_bytes,
/// `oa_scratch`: attn_out_scratch_floats.
void attn_out(const float* attn, const AttnOutWeights& w, int n_tokens, void* xq_scratch, float* oa_scratch,
              float* out, void* stream);
/// Same as `attn_out`, consuming pre-quantized Q8_1 `attn` blocks in `xq_scratch` (from sparse_mqa's fused `out_q8`
/// epilogue) and fusing Q8_1 quantization of `oa` into `wo_a_grouped` when supported (storing Q8_1 blocks in
/// `oa_scratch` before `wo_b`).
void attn_out_q8(const AttnOutWeights& w, int n_tokens, void* xq_scratch, float* oa_scratch, float* out, void* stream);

}  // namespace basalt::models::deepseek41
