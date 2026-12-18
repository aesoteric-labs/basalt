// src/models/deepseek41/proj_edit.hpp - runtime rank-r output-projection edits (y' = y - s B (B^T y)).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

constexpr int kProjEditMaxRank = 16;

enum class ProjEditSite : int {
    AttnWoB = 0,
    FfnSharedDown = 1,
};

/// Parsed projection edit in host memory. Basis columns are stored column-major [r][D] (element (i, k) at k * D + i)
/// so warp loads along D are coalesced on the GPU.
struct ProjEditHost {
    int n_layers = 0;
    int n_embd = 0;
    bool shared_basis = false;         ///< true when all layers share a single basis matrix
    std::vector<float> bases;          ///< concatenated FP32 column-major [r][D] basis matrices
    std::vector<size_t> basis_offset;  ///< float offset into `bases` per unique basis slot
    std::vector<int> basis_rank;       ///< rank r in [1, kProjEditMaxRank] per unique basis slot
    std::vector<int> layer_basis;      ///< [n_layers] basis slot index per layer, or -1 if unused
    std::vector<float> scale_wo_b;     ///< [n_layers] strength for attn_output_b
    std::vector<float> scale_shexp;    ///< [n_layers] strength for ffn_down_shexp
    int active_wo_b = 0;               ///< count of layers with scale_wo_b != 0
    int active_shexp = 0;              ///< count of layers with scale_shexp != 0
    int min_rank = 0;
    int max_rank = 0;
    int n_bases = 0;
    double max_norm_err = 0.0;         ///< max_b,k | ||b_k||_2 - 1 | across loaded bases
    double max_orth_err = 0.0;         ///< max_b,j<k | b_j . b_k | across loaded bases
};

/// Device-resident copy of a loaded projection edit, replicated onto each active compute card (1..kProjEditMaxCards).
constexpr int kProjEditMaxCards = 4;
struct ProjEditDevice {
    int n_layers = 0;
    int n_embd = 0;
    std::array<float*, kProjEditMaxCards> d_bases {nullptr, nullptr, nullptr, nullptr};
    std::array<int, kProjEditMaxCards> devices {-1, -1, -1, -1};
    std::vector<size_t> basis_offset;
    std::vector<int> basis_rank;
    std::vector<int> layer_basis;
    std::vector<float> scale_wo_b;
    std::vector<float> scale_shexp;

    bool active() const { return d_bases[0] != nullptr; }
};

/// Loads and validates a projection edit file (uncompressed .npz or .safetensors).
/// When expected_layers > 0 or expected_embd > 0, verifies the edit matches the loaded model geometry.
bool load_proj_edit(const std::string& path, int expected_layers, int expected_embd, ProjEditHost& out,
                    std::string& err);

/// In-place output-side rank-r projection edit on T contiguous FP32 rows y[T][D]:
///   y[t] <- y[t] - s * B * (B^T * y[t])
/// where B is column-major [r][D] (column k at B + k * D), 1 <= r <= kProjEditMaxRank.
/// No-op when s == 0, T <= 0, D <= 0, or r <= 0.
void proj_edit_rows(float* y, const float* B, int T, int D, int r, float s, void* stream);

}  // namespace basalt::models::deepseek41
