// src/core/expert_tier_restore.cpp - bulk slot restoration and prefill-histogram warming for ExpertTier.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/dma_batch.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::recall(int layer, int64_t lo, int64_t n) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    std::vector<int32_t>& r = recall_[(size_t) layer];
    for (int64_t s = lo; s < lo + n; ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0 && std::find(r.begin(), r.end(), o) == r.end()) r.push_back(o);
    }
    const size_t base = (size_t) layer * n_expert_;
    std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
}

bool ExpertTier::recalled() const {
    for (const auto& r : recall_)
        if (!r.empty()) return true;
    return false;
}

void ExpertTier::flush_bulk() {
    if (bulk_dsts_.empty()) return;
    if (!bulk_submit_failed_) {
        if (const cudaError_t ce = core::copy_blobs_h2d(bulk_dsts_.data(), bulk_srcs_.data(), bulk_sizes_.data(),
                                                        bulk_dsts_.size(), copy_stream_, /*background=*/false);
            ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier bulk copy: %s", cudaGetErrorString(ce));
            bulk_submit_failed_ = true;
        }
    }
    bulk_dsts_.clear();
    bulk_srcs_.clear();
    bulk_sizes_.clear();
}

bool ExpertTier::bulk_place(int layer, int e) {
    if (bulk_submit_failed_ || !pinned(layer, e)) return false;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) e;
    if (res_[idx] >= 0 || inflight_[idx] != 0) return false;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int32_t slot = empty_slot_for(layer, bytes);
    if (slot < 0) return false;
    ++tick_;
    bulk_pending_.push_back({layer, e, slot});
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    inflight_[idx] = 1;
    stamp_[idx] = tick_;
    bulk_dsts_.push_back(const_cast<uint8_t*>(slot_ptr(slot)));
    bulk_srcs_.push_back(blob_of(layer, e));
    bulk_sizes_.push_back((size_t) bytes);
    constexpr size_t kBatchCap = 256;
    if (bulk_dsts_.size() >= kBatchCap) flush_bulk();
    return !bulk_submit_failed_;
}

bool ExpertTier::base_ready() {
    if (base_zero_pending_) {
        if (const cudaError_t ce = cudaDeviceSynchronize(); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier base zero sync: %s", cudaGetErrorString(ce));
            mark_tier_failed();
        }
        base_zero_pending_ = false;
    }
    return !tier_failed_;
}

bool ExpertTier::finish_bulk() {
    flush_bulk();
    const bool base_ok = base_ready();
    if (bulk_pending_.empty() && !ext_zero_pending_) return base_ok;
    const cudaError_t ce = cudaStreamSynchronize(copy_stream_);
    if (ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    const bool ok = base_ok && !bulk_submit_failed_ && ce == cudaSuccess;
    if (ok) {
        for (const BulkPending& b : bulk_pending_) {
            const size_t idx = (size_t) b.layer * (size_t) n_expert_ + (size_t) b.expert;
            res_[idx] = b.slot;
            busy_[(size_t) b.slot] = 0;
            inflight_[idx] = 0;
            sync_home_snap(b.layer, b.expert);
        }
    } else {
        // A submitted copy need not have landed. Keep the host source and recall entry, and retire the reservation.
        const int64_t nb = base_slots();
        for (const BulkPending& b : bulk_pending_) {
            const size_t idx = (size_t) b.layer * (size_t) n_expert_ + (size_t) b.expert;
            recall(b.layer, b.slot, 1);
            owner_[(size_t) b.slot] = -1;
            busy_[(size_t) b.slot] = 0;
            inflight_[idx] = 0;
            // Empty slots within an arena retained after a failed copy must again contain finite zero padding.
            if (!ext_zero_pending_ || b.slot < nb) {
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(b.slot)), 0,
                        (size_t) slot_cap(b.layer, b.slot), copy_stream_); zero != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier restore rollback zero: %s", cudaGetErrorString(zero));
                    mark_tier_failed();
                }
            }
        }
        if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier restore rollback sync: %s", cudaGetErrorString(drain));
            mark_tier_failed();
        }
        if (ext_zero_pending_) {   // its zeroing was part of the failed batch; a later grow opens it again
            ext_.close();
            ext_cap_.clear();
            ext_per_layer_ = 0;
            owner_.resize((size_t) nb);
            busy_.resize((size_t) nb);
        }
    }
    bulk_pending_.clear();
    bulk_dsts_.clear();
    bulk_srcs_.clear();
    bulk_sizes_.clear();
    bulk_submit_failed_ = false;
    ext_zero_pending_ = false;
    return ok;
}

void ExpertTier::restore_enqueue(bool ranked_too, const float* hist) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    const float* use_hist = s_.diag_tier_frozen ? nullptr : hist;
    const int64_t nb = base_slots();
    std::vector<int32_t> hist_order;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + (int64_t) l * ext_per_layer_;
        int64_t empty = 0;
        if (homes_.main == 0)
            for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0 && !busy_[(size_t) s];
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s)
            empty += owner_[(size_t) s] < 0 && !busy_[(size_t) s];
        if (empty <= 0) continue;
        const auto placed_or_held = [&](int e) {
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            return held(l, e) || inflight_[idx] != 0;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || placed_or_held(e)) return false;
            if (!bulk_place(l, e)) return false;
            --empty;
            return true;
        };
        if (use_hist) {
            const float* const hrow = use_hist + (size_t) l * (size_t) n_expert_;
            hist_order.clear();
            for (int e = 0; e < n_expert_; ++e) {
                const float h = hrow[(size_t) e];
                if (std::isfinite(h) && h > 0.0f && pinned(l, e) && !placed_or_held(e))
                    hist_order.push_back(e);
            }
            std::stable_sort(hist_order.begin(), hist_order.end(), [&](int32_t a, int32_t b) {
                return hrow[(size_t) a] > hrow[(size_t) b];
            });
            for (int32_t e : hist_order) {
                if (empty <= 0 || bulk_submit_failed_) break;
                (void) place(e);
            }
        }
        std::vector<int32_t>& r = recall_[(size_t) l];
        std::vector<int32_t> keep_rem;
        for (int32_t e : r) {
            if (!pinned(l, e) || placed_or_held(e)) continue;
            if (empty <= 0 || bulk_submit_failed_ || !place(e)) keep_rem.push_back(e);
        }
        r = std::move(keep_rem);
        for (int k = 0; ranked_too && k < n_expert_ && empty > 0 && !bulk_submit_failed_; ++k)
            (void) place(ranked(l, k));
    }
    flush_bulk();
}

bool ExpertTier::restore(bool ranked_too, const float* hist) {
    restore_enqueue(ranked_too, hist);
    return finish_bulk();
}

void ExpertTier::warm_from_hist(const float* hist, int64_t len, bool async_swaps) {
    if (s_.diag_tier_frozen || !hist || n_layers_ <= 0 || n_expert_ <= 0 || slots() <= 0) return;
    if (len < (int64_t) n_layers_ * (int64_t) n_expert_) return;
    if (!finish_bulk()) return;

    const int64_t nb = base_slots();
    // Step 1: fill any empty dynamic slots synchronously via batched H2D DMA (top-hist -> recall -> rank).
    bool any_empty = false;
    for (int l = 0; l < n_layers_ && !any_empty; ++l) {
        if (homes_.main == 0) {
            const int64_t lo = base_lo_[(size_t) l];
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] < 0 && !busy_[(size_t) s]) { any_empty = true; break; }
        }
        if (!any_empty && ext_per_layer_ > 0) {
            const int64_t xlo = nb + (int64_t) l * ext_per_layer_;
            for (int64_t s = xlo; s < xlo + ext_per_layer_; ++s)
                if (owner_[(size_t) s] < 0 && !busy_[(size_t) s]) { any_empty = true; break; }
        }
    }
    if (any_empty && !restore(true, hist)) return;

    // Step 2: replace cold (`looks_ == 0`) occupied dynamic slots when a prompt-hot pinned RAM expert has strictly
    // higher histogram mass than the resident expert and fits the slot capacity. Never touches `base_` home slots
    // when `homes_.main > 0` (especially compact permanent homes where `spare_[l] < 0`). Under file-spill `reads_`,
    // skip async background swaps so `read_misses()` can never evict a RAM slot while `copy_stream_` reads from it.
    const bool has_dynamic = homes_.main == 0 || ext_per_layer_ > 0;
    if (has_dynamic && !(async_swaps && reads_.is_open())) {
        constexpr size_t kBatchCap = 256;
        struct WarmItem {
            int layer = 0;
            int expert = 0;
            int32_t slot = -1;
            int event = -1;
        };
        std::vector<void*> dsts;
        std::vector<const void*> srcs;
        std::vector<size_t> sizes;
        std::vector<WarmItem> batch;
        std::vector<WarmItem> sync_batch;
        bool any_copied = false;
        bool submit_failed = false;
        auto rollback_items = [&](const std::vector<WarmItem>& items) {
            if (items.empty()) return;
            for (const WarmItem& it : items) {
                const size_t base = (size_t) it.layer * (size_t) n_expert_;
                res_[base + (size_t) it.expert] = -1;
                sync_home_snap(it.layer, it.expert);
                owner_[(size_t) it.slot] = -1;
                busy_[(size_t) it.slot] = 0;
                inflight_[base + (size_t) it.expert] = 0;
                if (it.event >= 0) {
                    std::erase_if(pending_, [&](const Pending& p) {
                        return p.slot == it.slot && p.event == it.event;
                    });
                    free_events_.push_back(it.event);
                }
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(it.slot)), 0,
                        (size_t) slot_cap(it.layer, it.slot), copy_stream_); zero != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier warm rollback zero: %s", cudaGetErrorString(zero));
                    mark_tier_failed();
                }
            }
            if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier warm rollback sync: %s", cudaGetErrorString(drain));
                mark_tier_failed();
            }
        };
        auto flush = [&] {
            if (dsts.empty()) return;
            const cudaError_t ce = core::copy_blobs_h2d(dsts.data(), srcs.data(), sizes.data(), dsts.size(),
                                                        copy_stream_, /*background=*/async_swaps);
            if (ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier warm copy: %s", cudaGetErrorString(ce));
                submit_failed = true;
                rollback_items(batch);
            } else if (async_swaps) {
                std::vector<WarmItem> ev_failed;
                for (const WarmItem& it : batch) {
                    if (const cudaError_t re = cudaEventRecord(events_[(size_t) it.event], copy_stream_);
                        re != cudaSuccess) {
                        basalt::log::error(s_.area.c_str(), "tier warm event: %s", cudaGetErrorString(re));
                        submit_failed = true;
                        ev_failed.push_back(it);
                    }
                }
                if (!ev_failed.empty()) rollback_items(ev_failed);
                if (ev_failed.size() < batch.size()) any_copied = true;
            } else {
                sync_batch.insert(sync_batch.end(), batch.begin(), batch.end());
                any_copied = true;
            }
            dsts.clear();
            srcs.clear();
            sizes.clear();
            batch.clear();
        };
        const size_t max_async_total = async_swaps ? std::min<size_t>(free_events_.size() / 2, (size_t) n_layers_ * 4) : 0;
        const size_t max_async_layer =
            async_swaps && max_async_total > 0 ? std::max<size_t>(1, max_async_total / (size_t) n_layers_) : 0;
        size_t total_async = 0;
        std::vector<int32_t> cands;
        for (int l = 0; l < n_layers_ && !submit_failed; ++l) {
            if (async_swaps && (total_async >= max_async_total || free_events_.empty())) break;
            const size_t base = (size_t) l * (size_t) n_expert_;
            const float* const hrow = hist + base;
            cands.clear();
            for (int e = 0; e < n_expert_; ++e) {
                const float h = hrow[(size_t) e];
                if (std::isfinite(h) && h > 0.0f && pinned(l, e) && !held(l, e) && inflight_[base + (size_t) e] == 0)
                    cands.push_back(e);
            }
            if (cands.empty()) continue;
            std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
                return hrow[(size_t) a] > hrow[(size_t) b];
            });
            const int64_t lo = base_lo_[(size_t) l], xlo = nb + (int64_t) l * ext_per_layer_;
            size_t layer_async = 0;
            for (int32_t e : cands) {
                if (submit_failed) break;
                if (async_swaps && (layer_async >= max_async_layer || total_async >= max_async_total || free_events_.empty()))
                    break;
                const float he = hrow[(size_t) e];
                const uint64_t need = blob_bytes_at(l, e);
                int32_t best_s = -1;
                float best_h = he;
                uint64_t best_cap = ~0ull;
                uint64_t best_st = ~0ull;
                auto scan = [&](int64_t s0, int64_t n) {
                    for (int64_t s = s0; s < s0 + n; ++s) {
                        if (busy_[(size_t) s]) continue;
                        const int32_t o = owner_[(size_t) s];
                        if (o < 0) continue;
                        if (!looks_.empty() && looks_[base + (size_t) o] != 0) continue;
                        const uint64_t cap = slot_cap(l, (int32_t) s);
                        if (cap < need) continue;
                        const float ho_raw = hrow[(size_t) o];
                        const float ho = std::isfinite(ho_raw) ? ho_raw : 0.0f;
                        if (!(ho < he)) continue;
                        const uint64_t st = stamp_[base + (size_t) o];
                        bool take = false;
                        if (best_s < 0) take = true;
                        else if (ho != best_h) take = ho < best_h;
                        else if (cap != best_cap) take = cap < best_cap;
                        else take = st < best_st;
                        if (take) {
                            best_s = (int32_t) s;
                            best_h = ho;
                            best_cap = cap;
                            best_st = st;
                        }
                    }
                };
                if (homes_.main == 0) scan(lo, live_n(l));
                if (ext_per_layer_ > 0) scan(xlo, ext_per_layer_);
                if (best_s < 0) continue;
                const int32_t o = owner_[(size_t) best_s];
                res_[base + (size_t) o] = -1;
                sync_home_snap(l, o);
                owner_[(size_t) best_s] = e;
                busy_[(size_t) best_s] = 1;
                inflight_[base + (size_t) e] = 1;
                ++tick_;
                stamp_[base + (size_t) e] = tick_;
                uint8_t* dst = const_cast<uint8_t*>(slot_ptr(best_s));
                dsts.push_back(dst);
                srcs.push_back(blob_of(l, e));
                sizes.push_back((size_t) need);
                if (async_swaps) {
                    const int ev = free_events_.back();
                    free_events_.pop_back();
                    pending_.push_back({l, e, best_s, ev, -1, -1});
                    batch.push_back({l, e, best_s, ev});
                    ++layer_async;
                    ++total_async;
                } else {
                    batch.push_back({l, e, best_s, -1});
                }
                if (dsts.size() >= kBatchCap) flush();
            }
        }
        flush();
        if (async_swaps) {
            if (any_copied) (void) cudaStreamQuery(copy_stream_);   // submit background warm DMA immediately for Token 1 overlap
        } else if (!sync_batch.empty()) {
            const cudaError_t ce = cudaStreamSynchronize(copy_stream_);
            if (ce != cudaSuccess) basalt::log::error(s_.area.c_str(), "tier warm sync: %s", cudaGetErrorString(ce));
            if (ce == cudaSuccess && !submit_failed) {
                for (const WarmItem& it : sync_batch) {
                    const size_t base = (size_t) it.layer * (size_t) n_expert_;
                    res_[base + (size_t) it.expert] = it.slot;
                    busy_[(size_t) it.slot] = 0;
                    inflight_[base + (size_t) it.expert] = 0;
                    sync_home_snap(it.layer, it.expert);
                }
            } else {
                rollback_items(sync_batch);
            }
        }
    }

    // Seed lookup counts up to [1, kLookCap / 2] for prompt-hot experts so decode admission protects them from
    // immediate one-hit eviction while letting decode-hot experts climb to kLookCap.
    if (!looks_.empty()) {
        const uint16_t cap = std::max<uint16_t>(1, core::policy::kLookCap / 2);
        for (int l = 0; l < n_layers_; ++l) {
            const size_t base = (size_t) l * (size_t) n_expert_;
            const float* const hrow = hist + base;
            float max_h = 0.0f;
            for (int e = 0; e < n_expert_; ++e) {
                const float h = hrow[(size_t) e];
                if (std::isfinite(h) && h > max_h) max_h = h;
            }
            if (max_h <= 0.0f) continue;
            for (int e = 0; e < n_expert_; ++e) {
                const float h = hrow[(size_t) e];
                if (!std::isfinite(h) || h <= 0.0f) continue;
                const uint16_t seeded =
                    (uint16_t) std::clamp<int>((int) ((h / max_h) * (float) cap + 0.5f), 1, (int) cap);
                if (looks_[base + (size_t) e] < seeded) looks_[base + (size_t) e] = seeded;
            }
        }
    }
}

}  // namespace basalt::core
