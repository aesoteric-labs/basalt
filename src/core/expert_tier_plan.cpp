// src/core/expert_tier_plan.cpp - the routed-expert tiers' sizing: the base and extra slots, what a prompt borrows and
// gives back, the regrowth, and the report.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/dma_batch.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/core/vmm.hpp"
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
            tier_failed_ = true;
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
                    tier_failed_ = true;
                }
            }
        }
        if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier restore rollback sync: %s", cudaGetErrorString(drain));
            tier_failed_ = true;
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
                    tier_failed_ = true;
                }
            }
            if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier warm rollback sync: %s", cudaGetErrorString(drain));
                tier_failed_ = true;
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

void ExpertTier::shrink() {
    if (ext_per_layer_ == 0) return;
    settle();
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
    for (int64_t s = nb; s < (int64_t) owner_.size(); ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0) res_[(size_t) ((s - nb) / ext_per_layer_) * n_expert_ + o] = -1;
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ext_.close();
    ext_cap_.clear();
    ext_per_layer_ = 0;
}

void ExpertTier::lend_all() {
    shrink();
    if (lent_per_layer_ > 0 || !cache_.valid() || homes_.main > 0) return;
    settle();
    for (int l = 0; l < n_layers_; ++l) recall(l, base_lo_[(size_t) l], live_n(l));
    std::fill(res_.begin(), res_.end(), -1);
    std::fill(inflight_.begin(), inflight_.end(), (uint8_t) 0);
    owner_.clear();
    busy_.clear();
    lent_per_layer_ = per_layer_;
    planned_per_layer_ = std::max(planned_per_layer_, per_layer_);
    per_layer_ = 0;
    set_base(0);
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    cache_.close();
    close_fetch_scratch();
}

bool ExpertTier::reopen_base(int64_t n, std::string& err) {
    std::string e;
    if (!open_base(n, e)) {
        set_base(0);
        phys_.clear();
        live_.clear();
        base_cap_.clear();
        err = s_.name + ": the VRAM expert tier cannot take back its " + std::to_string(n) + " slots per layer: " + e;
        return false;
    }
    per_layer_ = n;
    lent_per_layer_ = 0;
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    return true;
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    std::vector<int32_t> order((size_t) nb);   // [place in the arena] its slot
    std::vector<int> layer_of((size_t) nb);
    std::vector<int64_t> k_of((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t k = 0; k < base_n(l); ++k) {
            layer_of[(size_t) (base_lo_[(size_t) l] + k)] = l;
            k_of[(size_t) (base_lo_[(size_t) l] + k)] = k;
        }
    for (int64_t i = 0; i < nb; ++i) order[(size_t) i] = (int32_t) i;
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    bool any_tiered = false;
    if (homes_.main > 0 && homes_.file == 0 && any_per_expert() && nb > 0) {
        // Each VRAM home slot takes its initial resident's 256B-aligned blob size rather than a Hall-condition
        // multi-class allocation; dynamic home swaps preserve these capacities by matching compatible sizes.
        std::vector<uint64_t> caps((size_t) nb, 0);
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t N = base_n(l);
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            for (int64_t k = 0; k < N; ++k) {
                const uint64_t b = (blob_bytes_at(l, ranked(l, (int) k)) + 255) / 256 * 256;
                const uint64_t cap_b = b > 0 ? b : max_b;
                caps[(size_t) (base_lo_[(size_t) l] + k)] = cap_b;
                if (cap_b < max_b) any_tiered = true;
            }
        }
        if (any_tiered) base_cap_ = std::move(caps);
    } else if (nb > 0) {
        std::vector<uint64_t> caps((size_t) nb, 0);
        std::vector<SlotClass> cls;
        struct SlotTag {
            uint64_t cap;
            int64_t j;
            int64_t m;
        };
        std::vector<SlotTag> tags;
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t N = base_n(l);
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_layer_classes(l, N, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            // Interleave all capacity classes at rational positions j / m (largest cap first on ties, so slot 0 is
            // always max capacity) to preserve every class's ratio proportionally under VMM tail shrinking.
            tags.clear();
            tags.reserve((size_t) N);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (int64_t k = 0; k < N; ++k) caps[(size_t) (base_lo_[(size_t) l] + k)] = tags[(size_t) k].cap;
        }
        if (any_tiered) base_cap_ = std::move(caps);
    }
    const bool seg = s_.lend_segment > 0 && homes_.main == 0 && nb > 0 && core::vmm::supported();
    if (seg) {
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int la = layer_of[(size_t) a], lb = layer_of[(size_t) b];
            const int64_t x = (2 * k_of[(size_t) a] + 1) * base_n(lb), y = (2 * k_of[(size_t) b] + 1) * base_n(la);
            return x != y ? x < y : la < lb;
        });
        phys_.resize((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) phys_[(size_t) order[(size_t) i]] = (int32_t) i;
    }
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) nb);
    for (int32_t s : order)
        slot_bytes.push_back((int64_t) (any_tiered ? base_cap_[(size_t) s] : s_.layers[(size_t) layer_of[(size_t) s]].blob_bytes));
    cache_.set_segment_bytes(seg ? (int64_t) s_.lend_segment : 0);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    base_zero_pending_ = true;
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
void ExpertTier::count_live() {
    live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = cache_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < mapped) ++k;
        live_[(size_t) l] = k;
    }
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], kept = std::min(keep[(size_t) l], live_n(l));
        // the layer's slots holding an expert, base then beside, the most recently used first
        held.clear();
        for (int64_t s = lo; s < lo + live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        if (base_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            std::fill(hot.begin(), hot.end(), 0);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            // the hot ones outside the kept slots move into kept slots that hold none of them
            int64_t d = lo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= lo && src < lo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) d] >= 0) res_[base + owner_[(size_t) d]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr((int32_t) d)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) d] = e;
                res_[base + e] = (int32_t) d;
                owner_[(size_t) src] = -1;
                ++d;
            }
        } else if (kept > 0) {
            // Multi-class capacity-safe keep:
            // Step 1: pick the hottest feasible subset matching [lo, lo + kept)'s capacity multiset (tightest fit).
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = lo; s < lo + kept; ++s) {
                const uint64_t c = slot_cap(l, (int32_t) s);
                auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
                if (it != kcap.end() && *it == c) {
                    ++avail[(size_t) (it - kcap.begin())];
                } else {
                    const size_t pos = (size_t) (it - kcap.begin());
                    kcap.insert(it, c);
                    avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
                }
            }
            std::fill(hot.begin(), hot.end(), 0);
            std::vector<int32_t> outside_hot;
            for (int32_t src : held) {
                const int e = owner_[(size_t) src];
                const uint64_t sz = blob_bytes_at(l, e);
                size_t pick = kcap.size();
                for (size_t c = 0; c < kcap.size(); ++c) {
                    if (kcap[c] >= sz && avail[c] > 0) {
                        pick = c;
                        break;
                    }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < lo || src >= lo + kept) outside_hot.push_back(src);
            }
            // Step 2: place outside hot experts (largest first) via tightest free kept slot or exact BFS augmenting
            // chain executed backwards on copy_stream_ (guaranteed feasible by Berge's Lemma).
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            auto move_slot = [&](int32_t src, int32_t dst) {
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) dst] >= 0) res_[base + owner_[(size_t) dst]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) dst] = e;
                res_[base + e] = dst;
                owner_[(size_t) src] = -1;
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(lo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (lo + i));
                    if (c >= sz && c < direct_cap) {
                        direct = i;
                        direct_cap = c;
                    }
                }
                if (direct >= 0) {
                    move_slot(src, (int32_t) (lo + direct));
                    continue;
                }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (lo + i)) >= sz) {
                        parent[(size_t) i] = -1;
                        q.push_back(i);
                    }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (lo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (lo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(lo + v)) {
                            sink = v;
                            break;
                        }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur = sink;
                    while (parent[(size_t) cur] >= 0) {
                        const int64_t prev = parent[(size_t) cur];
                        move_slot((int32_t) (lo + prev), (int32_t) (lo + cur));
                        cur = prev;
                    }
                    move_slot(src, (int32_t) (lo + cur));
                }
            }
        }
        // the rest past the kept slots leave the card
        recall(l, lo + kept, live_n(l) - kept);
        if (ext_per_layer_) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live_n(l); ++s) drop(s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s) drop(s);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
}

bool ExpertTier::lend(uint64_t bytes) {
    if (!partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    const uint64_t miss = bytes + free_floor_ - free_b;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes();
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    keep_hottest(keep);
    shrink();
    if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - cache_.mapped_bytes())) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent, const float* hist) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const float* const h = s_.diag_tier_frozen ? nullptr : hist;
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_bytes() - mapped;
        const bool all = free_b >= free_floor_ + (uint64_t) lent;
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
        count_live();
        if (!ok || !all)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent && !restore(h != nullptr, h)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        return true;
    }
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t scratch_b = (uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_;
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes() + scratch_b;
            const int64_t could = tiered_copies
                ? fit_tiered_slots(avail, reclaim_room, free_floor_, planned_per_layer_)
                : core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) {
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t n = tiered_copies
        ? fit_tiered_slots(free_b, reclaim_room, free_floor_, want)
        : core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent && !restore(h != nullptr, h)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
    if (n < want)
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

// The start's one plan of the slots beside the base arena: read once, after everything else the start allocates, then
// held for good (a prompt's shrink and grow open the same size again). An exact --expert-cache the card cannot hold
// stops the start.
bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const int64_t uniform_ext = core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert()
            ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, reserve_ + modules_, free_floor_, max_ext))
            : uniform_ext;
    }
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    set_free_floor(mib);
    lend_all();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    if (lent_per_layer_ > 0) {
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b, reserve_, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) planned_per_layer_ = n;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const uint64_t room = reserve_ + (token_ > 0 ? 0 : modules_);
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    return true;
}

void ExpertTier::grow_start(const float* hist) {
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid() || !base_ready()) return;
    const int64_t n = ext_n_;
    std::vector<int64_t> slot_bytes;
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    if (any_per_expert()) {
        std::vector<SlotClass> cls;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, n, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) {
                    slot_bytes.push_back((int64_t) sc.cap);
                    caps.push_back(sc.cap);
                }
        }
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t s = 0; s < n; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    }
    std::string err;
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err, copy_stream_)) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_zero_pending_ = true;
    ext_per_layer_ = n;
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    const float* const h = s_.diag_tier_frozen ? nullptr : hist;
    if (h) {
        restore_enqueue(true, h);
        return;
    }
    if (recalled()) {   // what a shrink or lend took off the card goes back first
        restore_enqueue(true);
        return;
    }
    seed_copies_enqueue(n, /*base_shares=*/false);
}

bool ExpertTier::grow_finish() { return finish_bulk(); }

void ExpertTier::grow(const float* hist) {
    grow_start(hist);
    grow_finish();
}

bool ExpertTier::read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    if (!await_reads(err)) return false;
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    const size_t base = (size_t) layer * n_expert_;
    blobs_.clear();
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e))) {
            for (int j = 0; j < i; ++j) reading[i] = reading[i] || (reading[j] && ids[j] == e);
            continue;
        }
        const int v = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k);
        if (v < 0) continue;   // every place holds one of `ids`: the CPU reads this one from the mapped file
        ram_idx_[base + e] = ram_idx_[base + v];
        ram_idx_[base + v] = -1;
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e),
                          ram_[(size_t) layer] + (size_t) ram_idx_[base + e] * el.blob_bytes});
        reading[i] = true;
    }
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::await_reads(std::string& err) { return reads_.wait(err); }

uint64_t ExpertTier::closed_wanted(uint64_t free_bytes) const {
    uint64_t closed = 0;
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ > 0) {
        const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
        closed += tiered_copies ? tiered_base_bytes(want) : (uint64_t) want * one_each_;
    } else if (partial_lend() && cache_.mapped_bytes() < cache_.full_bytes()) {
        closed += (uint64_t) (cache_.full_bytes() - cache_.mapped_bytes());
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (ext_per_layer_ == 0 && ext_n_ > 0)
        closed += any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_;
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

void ExpertTier::report(const char* tag) const {
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (n == 0) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed));
    if (reads_.is_open())
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into the RAM tier (%s)", tag, (long long) read_,
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

}  // namespace basalt::core
