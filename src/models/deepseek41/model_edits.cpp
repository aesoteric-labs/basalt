// src/models/deepseek41/model_edits.cpp - runtime --proj-edit device upload and application for DeepSeek-V4.1.
#include "models/deepseek41/model.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <string>
#include <utility>

namespace basalt::models::deepseek41 {

bool DsModel::load_proj_edit_device(const std::string& path, std::string& err) {
    ProjEditHost host;
    if (!load_proj_edit(path, pack_.geo.n_layers, pack_.geo.n_embd, host, err)) {
        err = "--proj-edit " + path + ": " + err;
        return false;
    }
    const size_t bytes = host.bases.size() * sizeof(float);
    const int nc = cards();
    auto cleanup = [&] {
        for (size_t j = 0; j < proj_edit_.d_bases.size(); ++j) {
            if (!proj_edit_.d_bases[j]) continue;
            core::OnDevice here(proj_edit_.devices[j]);
            cudaFree(proj_edit_.d_bases[j]);
        }
        proj_edit_ = {};
    };
    for (int c = 0; c < nc; ++c) {
        const int dev = card_device(c);
        core::OnDevice here(dev);
        float* ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
            cleanup();
            err = "out of device memory for --proj-edit";
            return false;
        }
        if (cudaMemcpy(ptr, host.bases.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            cleanup();
            err = "failed uploading --proj-edit to GPU";
            return false;
        }
        proj_edit_.d_bases[(size_t) c] = ptr;
        proj_edit_.devices[(size_t) c] = dev;
    }
    proj_edit_.n_layers = host.n_layers;
    proj_edit_.n_embd = host.n_embd;
    proj_edit_.basis_offset = std::move(host.basis_offset);
    proj_edit_.basis_rank = std::move(host.basis_rank);
    proj_edit_.layer_basis = std::move(host.layer_basis);
    proj_edit_.scale_wo_b = std::move(host.scale_wo_b);
    proj_edit_.scale_shexp = std::move(host.scale_shexp);
    const std::string rank_str = host.min_rank == host.max_rank
                                     ? std::to_string(host.min_rank)
                                     : (std::to_string(host.min_rank) + ".." + std::to_string(host.max_rank));
    const std::string nc_tag = nc > 1 ? (" x" + std::to_string(nc) + " cards") : std::string();
    basalt::log::info("basalt deepseek41",
                      "proj-edit %s: rank %s, %s (%d %s, %.2f MiB%s), %d attn.wo_b + %d ffn.shexp active layers",
                      path.c_str(), rank_str.c_str(), host.shared_basis ? "shared basis" : "per-layer bases",
                      host.n_bases, host.n_bases == 1 ? "basis" : "bases", (double) bytes / (1024.0 * 1024.0),
                      nc_tag.c_str(), host.active_wo_b, host.active_shexp);
    if (host.max_norm_err > 1e-2 || host.max_orth_err > 1e-2) {
        basalt::log::warn("basalt deepseek41",
                          "proj-edit %s: basis is not orthonormal (max |norm-1|=%.3g, max |dot|=%.3g)",
                          path.c_str(), host.max_norm_err, host.max_orth_err);
    }
    return true;
}

void DsModel::apply_proj_edit(int il, ProjEditSite site, float* y, int T, void* stream) const {
    if (!proj_edit_.active() || il < 0 || il >= proj_edit_.n_layers || T <= 0) return;
    const float s = site == ProjEditSite::AttnWoB ? proj_edit_.scale_wo_b[(size_t) il]
                                                  : proj_edit_.scale_shexp[(size_t) il];
    if (s == 0.0f) return;
    const int slot = proj_edit_.layer_basis[(size_t) il];
    if (slot < 0) return;
    const int card = card_of(il);
    const float* B = proj_edit_.d_bases[(size_t) card] + proj_edit_.basis_offset[(size_t) slot];
    const int r = proj_edit_.basis_rank[(size_t) slot];
    proj_edit_rows(y, B, T, proj_edit_.n_embd, r, s, stream);
}

}  // namespace basalt::models::deepseek41
