// src/models/deepseek41/dfly.hpp - DeepSeek-V4.1 DFly2 speculative drafter (AngelSlim/DS-V4.1-Flash-DFly2-B6):
// 3 MoE layers (128 MXFP4 experts top-3 + shared expert + 4-stream mHC) reading target MLA KV latents (ratio-1
// compressed KV at layer 20 + 128-token local SWA window at target layers [28, 32, 36]) using the target's top-512
// indexer selections, zero own KV cache, non-causal block-6 forward, and sequential attentive hidden correction.
#pragma once

#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/dfly_meta.hpp"
#include "models/deepseek41/dspark.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;

/// Read-only view of one target layer's KV caches and indexer selection for a single source row.
struct DflyTargetLayerView {
    const void* win = nullptr;           ///< target layer's SWA ring (ring_[kv_layer])
    const void* comp = nullptr;          ///< target layer's compressed cache (comp_kv_[kv_source(kv_layer)])
    const int32_t* sel = nullptr;        ///< target indexer's top-512 ids for the source row ([kTopK] int32)
    CacheFormat fmt = CacheFormat::Fp8;
    int win_cap = kWindowSlots;
};

class DflyDrafter {
public:
    ~DflyDrafter();

    /// Loads a standalone DFly2 HF checkpoint directory onto `device` (must be the target model's head card so all
    /// target KV rings, compressed caches, indexer selections, final hidden states, and output head are local).
    static std::unique_ptr<DflyDrafter> create(const DsModel& main, const std::string& dir, int device,
                                               std::string& err);

    const DflyConfig& config() const;
    int device() const;
    uint64_t device_bytes() const;

    /// Enqueues the 3-layer DFly2 block pass + slot-0 KV + slot-1 correction/head asynchronously on the drafter's
    /// stream (waiting on `ready_event` if non-null). `target_hidden` is the target's post-output_norm hidden state
    /// [5120] for position `pos - 1`; `views` has `config().n_layers` entries for that same source row.
    bool draft_begin(int32_t anchor, int64_t pos, int n_out, const float* target_hidden,
                     const DflyTargetLayerView* views, void* ready_event, std::string& err,
                     const DsparkDrawMeta* draw = nullptr);

    /// Completes sequential correction slots 2..n_out and returns the drafts, calibrated confidences, and (when drawn
    /// stochastically) proposal distributions.
    bool draft_end(DsparkDraft& out, std::string& err);

private:
    struct Impl;
    explicit DflyDrafter(std::shared_ptr<Impl> p);
    std::shared_ptr<Impl> p_;
};

}  // namespace basalt::models::deepseek41
