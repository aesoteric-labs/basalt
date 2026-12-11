// src/models/deepseek41/dfly_meta.hpp - host-only metadata, safetensors checkpoint validation, MXFP4 repacking, and
// tap-row indexing for DeepSeek-V4.1 DFly2 speculative decoding (AngelSlim/DS-V4.1-Flash-DFly2-B6).
#pragma once

#include "models/deepseek41/pack.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

constexpr int kDflyBlock = 6;            ///< block_size: [anchor, mask x5]
constexpr int kDflyDrafts = kDflyBlock - 1;
constexpr int kDflyMaxLayers = 8;
constexpr int kDflyMaxBlockSlots = 16;   ///< attentive correction rel_bias / gate_bias width
constexpr int kDflyContextWidth = 512 + 128;   ///< index_topk (512) + sliding_window (128)

/// Parsed and validated config.json of a standalone DFlyDeepseekV41DraftModel checkpoint.
struct DflyConfig {
    int n_layers = 0;                    ///< len(target_kv_layers) == 3
    int block_size = kDflyBlock;
    int mask_token_id = 0;
    int n_embd = 5120;
    int vocab_size = 129280;
    int n_heads = 64;
    int head_dim = 512;
    int rope_dim = 64;
    int q_lora = 1280;
    int o_lora = 1024;
    int o_groups = 8;
    int sliding_window = 128;
    int index_topk = 512;
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float rms_eps = 1e-20f;
    int n_routed_experts = 128;
    int n_used_experts = 3;
    int moe_ff = 2304;
    float routed_scaling_factor = 1.5f;
    float swiglu_limit = 10.0f;
    int hc_intermediate = 5120;          ///< hidden_correction MLP intermediate_size
    int corr_source_layer = 2;           ///< resolved non-negative layer index in [0, n_layers)
    int max_block_slots = kDflyMaxBlockSlots;
    float rope_theta = 160000.0f;
    int rope_orig_ctx = 65536;
    float rope_factor = 16.0f;
    float rope_beta_fast = 32.0f;
    float rope_beta_slow = 1.0f;
    std::vector<int> target_kv_layers;
    std::vector<int> target_index_layers;
};

struct DflyTensorLoc {
    int shard = 0;                       ///< index into DflyCheckpoint::shards
    uint64_t offset = 0;                 ///< absolute byte offset in the shard file
    uint64_t bytes = 0;
    std::string dtype;                   ///< "BF16", "F32", "I8", "U8", "F8_E8M0"
    std::vector<uint64_t> shape;         ///< safetensors order (outermost first)
};

struct DflyCheckpoint {
    std::string dir;
    DflyConfig cfg;
    std::vector<std::string> shards;     ///< full shard file paths
    std::map<std::string, DflyTensorLoc> tensors;
};

/// Parses and validates a standalone DFly2 HF directory (`config.json` + safetensors shards).
/// Checks all architecture invariants and verifies every required dense and MXFP4 expert tensor.
bool parse_dfly_checkpoint(const std::string& dir, DflyCheckpoint& out, std::string& err);

/// Validates that `cfg` matches the target DeepSeek-V4.1 model geometry `geo`.
bool dfly_validate_with_geometry(const DflyConfig& cfg, const Geometry& geo, std::string& err);

/// Returns the device memory (bytes) required for DFly2 weights (Q8_0 dense projections, F32 vectors/routers/mHC,
/// and MXFP4 routed experts).
uint64_t dfly_weight_bytes(const DflyConfig& cfg);

/// Convenience wrapper for split planning: parses `dir/config.json` (and verifies shards) and returns weight bytes.
bool dfly_dir_weight_bytes(const std::string& dir, uint64_t& bytes, std::string& err);

/// Repacks HF safetensors MXFP4 rows (`codes`: [rows, cols/2] with value 2i in low nibble and 2i+1 in high nibble;
/// `scales`: [rows, cols/32] E8M0) into ggml MXFP4 17-byte blocks (`[scale, b0..b15]` where byte `j` stores value `j`
/// in low nibble and `j+16` in high nibble). `cols` must be a positive multiple of 32.
void dfly_repack_mxfp4_rows(const uint8_t* codes, const uint8_t* scales, int rows, int cols, uint8_t* out);

/// Resolves the row index inside the last target decode window `[win_pos0, win_pos0 + win_n)` whose output produced
/// the anchor token at `anchor_pos` (i.e., source position `anchor_pos - 1`), or -1 when unavailable.
inline int dfly_source_row(int64_t win_pos0, int win_n, int64_t anchor_pos) {
    if (win_pos0 < 0 || win_n <= 0 || anchor_pos <= 0) return -1;
    const int64_t r = (anchor_pos - 1) - win_pos0;
    if (r < 0 || r >= win_n) return -1;
    return (int) r;
}

}  // namespace basalt::models::deepseek41
