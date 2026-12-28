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

bool ExpertTier::place_with_reloc(int layer, int e, bool allow_base) {
    if (bulk_place(layer, e)) return true;
    if ((base_cap_.empty() && ext_cap_.empty()) || bulk_submit_failed_ || !pinned(layer, e)) return false;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) e;
    if (res_[idx] >= 0 || inflight_[idx] != 0) return false;
    const uint64_t need = blob_bytes_at(layer, e);
    const int64_t nb = base_slots();
    std::vector<int32_t> slots;
    if (allow_base) {
        const int64_t lo = base_lo_[(size_t) layer], n = live_n(layer);
        for (int64_t s = lo; s < lo + n; ++s)
            if (!busy_[(size_t) s]) slots.push_back((int32_t) s);
    }
    if (ext_per_layer_ > 0) {
        const int64_t xlo = nb + ext_lo(layer);
        for (int64_t s = xlo; s < xlo + ext_live_n(layer); ++s)
            if (!busy_[(size_t) s]) slots.push_back((int32_t) s);
    }
    bool any_empty = false;
    for (int32_t s : slots)
        if (owner_[(size_t) s] < 0) { any_empty = true; break; }
    if (!any_empty) return false;
    // Order by capacity ascending so BFS picks the tightest-fitting empty sink first (Hall's theorem on 1D capacities).
    std::sort(slots.begin(), slots.end(), [&](int32_t a, int32_t b) {
        const uint64_t ca = slot_cap(layer, a), cb = slot_cap(layer, b);
        return ca != cb ? ca < cb : a < b;
    });
    const size_t ns = slots.size();
    std::vector<int> parent(ns, -2);
    std::vector<size_t> q;
    q.reserve(ns);
    for (size_t i = 0; i < ns; ++i) {
        if (owner_[(size_t) slots[i]] >= 0 && slot_cap(layer, slots[i]) >= need) {
            parent[i] = -1;
            q.push_back(i);
        }
    }
    int sink = -1;
    for (size_t head = 0; head < q.size() && sink < 0; ++head) {
        const size_t u = q[head];
        const int32_t eu = owner_[(size_t) slots[u]];
        const uint64_t sz_u = blob_bytes_at(layer, eu);
        for (size_t v = 0; v < ns; ++v) {
            if (parent[v] != -2 || slot_cap(layer, slots[v]) < sz_u) continue;
            parent[v] = (int) u;
            if (owner_[(size_t) slots[v]] < 0) {
                sink = (int) v;
                break;
            }
            q.push_back(v);
        }
    }
    if (sink < 0) return false;
    int cur = sink;
    while (parent[(size_t) cur] >= 0) {
        const int prev = parent[(size_t) cur];
        const int32_t ps = slots[(size_t) prev], cs = slots[(size_t) cur];
        const int32_t eu = owner_[(size_t) ps];
        const uint64_t sz_u = blob_bytes_at(layer, eu);
        if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(cs)), slot_ptr(ps), (size_t) sz_u,
                                                   cudaMemcpyDeviceToDevice, copy_stream_);
            ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier relocate copy: %s", cudaGetErrorString(ce));
            bulk_submit_failed_ = true;
            return false;
        }
        owner_[(size_t) cs] = eu;
        owner_[(size_t) ps] = -1;
        busy_[(size_t) cs] = 1;
        busy_[(size_t) ps] = 1;
        d2d_pending_.push_back({layer, eu, ps, cs});
        cur = prev;
    }
    const int32_t dst_slot = slots[(size_t) cur];
    ++tick_;
    bulk_pending_.push_back({layer, e, dst_slot});
    owner_[(size_t) dst_slot] = e;
    busy_[(size_t) dst_slot] = 1;
    inflight_[idx] = 1;
    stamp_[idx] = tick_;
    bulk_dsts_.push_back(const_cast<uint8_t*>(slot_ptr(dst_slot)));
    bulk_srcs_.push_back(blob_of(layer, e));
    bulk_sizes_.push_back((size_t) need);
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
    if (bulk_pending_.empty() && d2d_pending_.empty() && !ext_zero_pending_) {
        const bool ok = base_ok && !bulk_submit_failed_;
        bulk_submit_failed_ = false;
        return ok;
    }
    const cudaError_t ce = cudaStreamSynchronize(copy_stream_);
    if (ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    const bool ok = base_ok && !bulk_submit_failed_ && ce == cudaSuccess;
    if (ok) {
        for (const D2dPending& d : d2d_pending_) {
            const size_t idx = (size_t) d.layer * (size_t) n_expert_ + (size_t) d.expert;
            res_[idx] = d.dst_slot;
            busy_[(size_t) d.dst_slot] = 0;
            sync_home_snap(d.layer, d.expert);
        }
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
        auto zero_slot = [&](int layer, int32_t s) {
            if (!ext_zero_pending_ || s < nb) {
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(s)), 0,
                        (size_t) slot_cap(layer, s), copy_stream_); zero != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier restore rollback zero: %s", cudaGetErrorString(zero));
                    mark_tier_failed();
                }
            }
        };
        for (const D2dPending& d : d2d_pending_) {
            const size_t idx = (size_t) d.layer * (size_t) n_expert_ + (size_t) d.expert;
            if (res_[idx] == d.src_slot) res_[idx] = -1;
            if (recall_.empty()) recall_.resize((size_t) n_layers_);
            auto& r = recall_[(size_t) d.layer];
            if (std::find(r.begin(), r.end(), d.expert) == r.end()) r.push_back(d.expert);
            if (owner_[(size_t) d.dst_slot] == d.expert) owner_[(size_t) d.dst_slot] = -1;
            busy_[(size_t) d.dst_slot] = 0;
            busy_[(size_t) d.src_slot] = 0;
            sync_home_snap(d.layer, d.expert);
            zero_slot(d.layer, d.dst_slot);
        }
        for (const BulkPending& b : bulk_pending_) {
            const size_t idx = (size_t) b.layer * (size_t) n_expert_ + (size_t) b.expert;
            recall(b.layer, b.slot, 1);
            owner_[(size_t) b.slot] = -1;
            busy_[(size_t) b.slot] = 0;
            inflight_[idx] = 0;
            sync_home_snap(b.layer, b.expert);
            zero_slot(b.layer, b.slot);
        }
        if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier restore rollback sync: %s", cudaGetErrorString(drain));
            mark_tier_failed();
        }
        if (ext_zero_pending_) {   // its zeroing was part of the failed batch; a later grow opens it again
            ext_.close();
            ext_cap_.clear();
            ext_phys_.clear();
            ext_live_.clear();
            ext_per_layer_ = 0;
            owner_.resize((size_t) nb);
            busy_.resize((size_t) nb);
        }
    }
    d2d_pending_.clear();
    bulk_pending_.clear();
    bulk_dsts_.clear();
    bulk_srcs_.clear();
    bulk_sizes_.clear();
    bulk_submit_failed_ = false;
    ext_zero_pending_ = false;
    vlru_dirty_ = true;
    return ok;
}

void ExpertTier::restore_enqueue(bool ranked_too, const float* hist) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    const float* use_hist = s_.diag_tier_frozen ? nullptr : hist;
    const int64_t nb = base_slots();
    std::vector<int32_t> hist_order;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + ext_lo(l);
        int64_t empty = 0;
        if (homes_.main == 0)
            for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0 && !busy_[(size_t) s];
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_live_n(l); ++s)
            empty += owner_[(size_t) s] < 0 && !busy_[(size_t) s];
        if (empty <= 0) continue;
        const auto placed_or_held = [&](int e) {
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            return held(l, e) || inflight_[idx] != 0;
        };
        const bool mixed = !base_cap_.empty() || !ext_cap_.empty();
        const bool allow_base = homes_.main == 0;
        const auto place = [&](int e) {
            if (!pinned(l, e) || placed_or_held(e)) return false;
            if (!(mixed ? place_with_reloc(l, e, allow_base) : bulk_place(l, e))) return false;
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
            if (mixed && (int64_t) hist_order.size() > empty) hist_order.resize((size_t) empty);
            if (mixed) {
                std::stable_sort(hist_order.begin(), hist_order.end(), [&](int32_t a, int32_t b) {
                    return blob_bytes_at(l, a) > blob_bytes_at(l, b);
                });
            }
            for (int32_t e : hist_order) {
                if (empty <= 0 || bulk_submit_failed_) break;
                (void) place(e);
            }
        }
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (!mixed) {
            std::vector<int32_t> keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || placed_or_held(e)) continue;
                if (empty <= 0 || bulk_submit_failed_ || !place(e)) keep_rem.push_back(e);
            }
            r = std::move(keep_rem);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0 && !bulk_submit_failed_; ++k)
                (void) place(ranked(l, k));
        } else {
            // Multi-class slots: sort missing candidates largest-first and relocate smaller resident copies via BFS
            // augmenting paths (copy slots only; main-homed slots are never touched) so oversized kept slots never
            // strand larger experts on CPU.
            std::vector<int32_t> rec_cands, keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || placed_or_held(e)) continue;
                if ((int64_t) rec_cands.size() < empty) rec_cands.push_back(e);
                else keep_rem.push_back(e);
            }
            std::stable_sort(rec_cands.begin(), rec_cands.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, a) > blob_bytes_at(l, b);
            });
            for (int32_t e : rec_cands) {
                if (empty > 0 && !bulk_submit_failed_ && place(e)) continue;
                keep_rem.push_back(e);
            }
            const size_t base = (size_t) l * (size_t) n_expert_;
            std::stable_sort(keep_rem.begin(), keep_rem.end(), [&](int32_t a, int32_t b) {
                return stamp_[base + a] > stamp_[base + b];
            });
            r = std::move(keep_rem);
            if (ranked_too && empty > 0 && !bulk_submit_failed_) {
                std::vector<int32_t> rk_cands;
                rk_cands.reserve((size_t) std::min<int64_t>(empty, n_expert_));
                for (int k = 0; k < n_expert_ && (int64_t) rk_cands.size() < empty; ++k) {
                    const int e = ranked(l, k);
                    if (pinned(l, e) && !placed_or_held(e)) rk_cands.push_back(e);
                }
                std::stable_sort(rk_cands.begin(), rk_cands.end(), [&](int32_t a, int32_t b) {
                    return blob_bytes_at(l, a) > blob_bytes_at(l, b);
                });
                for (int32_t e : rk_cands)
                    if (empty > 0 && !bulk_submit_failed_) (void) place(e);
                for (int k = 0; k < n_expert_ && empty > 0 && !bulk_submit_failed_; ++k)
                    (void) place(ranked(l, k));
            }
        }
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
            const int64_t xlo = nb + ext_lo(l);
            for (int64_t s = xlo; s < xlo + ext_live_n(l); ++s)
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
        std::vector<uint8_t> eligible((size_t) n_expert_, 0);
        std::vector<uint64_t> ebytes((size_t) n_expert_, 0);
        std::vector<core::policy::PrefillWarmSlot> dyn_slots;
        for (int l = 0; l < n_layers_ && !submit_failed; ++l) {
            if (async_swaps && (total_async >= max_async_total || free_events_.empty())) break;
            const size_t base = (size_t) l * (size_t) n_expert_;
            const float* const hrow = hist + base;
            for (int e = 0; e < n_expert_; ++e) {
                eligible[(size_t) e] =
                    (pinned(l, e) && !held(l, e) && inflight_[base + (size_t) e] == 0) ? 1u : 0u;
                ebytes[(size_t) e] = blob_bytes_at(l, e);
            }
            dyn_slots.clear();
            const int64_t lo = base_lo_[(size_t) l], xlo = nb + ext_lo(l);
            auto collect = [&](int64_t s0, int64_t n) {
                for (int64_t s = s0; s < s0 + n; ++s) {
                    dyn_slots.push_back(
                        {(int32_t) s, owner_[(size_t) s], slot_cap(l, (int32_t) s), busy_[(size_t) s] != 0});
                }
            };
            if (homes_.main == 0) collect(lo, live_n(l));
            if (ext_per_layer_ > 0) collect(xlo, ext_live_n(l));
            const size_t layer_cap =
                async_swaps ? std::min({max_async_layer, max_async_total - total_async, free_events_.size()}) : 0;
            const std::vector<core::policy::PrefillWarmSwap> swaps = core::policy::plan_prefill_warm_swaps(
                s_.diag_tier_frozen, n_expert_, hrow, eligible.data(), ebytes.data(),
                looks_.empty() ? nullptr : looks_.data() + base, stamp_.data() + base, dyn_slots, layer_cap);
            for (const core::policy::PrefillWarmSwap& sw : swaps) {
                if (submit_failed) break;
                const int32_t e = sw.incoming;
                const int32_t o = sw.evicted;
                const int32_t best_s = sw.slot;
                const uint64_t need = ebytes[(size_t) e];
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

    vlru_dirty_ = true;
    seed_heat_from_hist(hist, len);
}

void ExpertTier::seed_heat_from_hist(const float* hist, int64_t len) {
    if (s_.diag_tier_frozen || !hist || n_layers_ <= 0 || n_expert_ <= 0) return;
    if (len < (int64_t) n_layers_ * (int64_t) n_expert_) return;
    std::vector<int32_t> order;
    order.reserve((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * (size_t) n_expert_;
        const float* const hrow = hist + base;
        if (!looks_.empty() || !uses_.empty()) {
            core::policy::seed_prefill_counts(
                s_.diag_tier_frozen, n_expert_, hrow, looks_.empty() ? nullptr : looks_.data() + base,
                uses_.empty() ? nullptr : uses_.data() + base, s_.admit_uses);
        }
        // Warm LRU stamps in ascending histogram order so prompt-hot resident experts beat prompt-cold ones
        // under both pure-LRU and frequency+LRU policies, and feed prompt mass into persistent profile learning.
        order.clear();
        for (int e = 0; e < n_expert_; ++e) {
            const float h = hrow[(size_t) e];
            if (!std::isfinite(h) || h <= 0.0f) continue;
            order.push_back(e);
            if (!profile_looks_.empty())
                profile_looks_[base + (size_t) e] += (uint64_t) std::max<long long>(1ll, std::llround((double) h));
        }
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return hrow[(size_t) a] < hrow[(size_t) b];
        });
        for (int32_t e : order) stamp_[base + (size_t) e] = ++tick_;
    }
    vlru_dirty_ = true;
}

void ExpertTier::begin_spec_window(int64_t pos0, int n_rows) {
    if (n_rows <= 1) {
        spec_heat_.discard();
        return;
    }
    spec_heat_.begin(pos0, n_rows);
}

void ExpertTier::commit_spec_window(int64_t next_pos) {
    if (!spec_heat_.active()) return;
    const int accepted = spec_heat_.commit(next_pos, [this](int layer, int e) {
        if (layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) return;
        const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        map_.note(layer, e);
        if (!profile_looks_.empty()) ++profile_looks_[idx];
        if (!looks_.empty()) {
            core::policy::count_look(looks_[idx]);
            if (!vlru_dirty_ && res_[idx] >= 0) vlru_.touch(res_[idx], looks_[idx], layer, n_expert_, owner_, stamp_);
        }
    });
    if (accepted > 0) {
        if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) accepted))
            for (uint16_t& u : uses_) u >>= 1;
        if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) accepted, (uint64_t) s_.victim_half_life)) {
            for (uint16_t& u : looks_) u >>= 1;
            vlru_dirty_ = true;
        }
        token_ += (uint64_t) accepted;
    }
}

void ExpertTier::discard_spec_window() { spec_heat_.discard(); }

uint64_t ExpertTier::max_ram_spare_cap(int layer) const {
    if (ram_spares_.empty()) return 0;
    uint64_t best = 0;
    for (int32_t sp : ram_spares_[(size_t) layer]) best = std::max(best, ram_place_cap(layer, sp));
    return best;
}

int32_t ExpertTier::take_ram_spare(int layer, uint64_t out_bytes, uint64_t prefer_max_cap) {
    if (ram_spares_.empty()) return -1;
    auto& pool = ram_spares_[(size_t) layer];
    size_t best_pref = pool.size(), best_any = pool.size();
    uint64_t pref_cap = ~uint64_t{0}, any_cap = ~uint64_t{0};
    for (size_t i = 0; i < pool.size(); ++i) {
        const uint64_t cap = ram_place_cap(layer, pool[i]);
        if (cap < out_bytes) continue;
        if (cap <= prefer_max_cap && cap < pref_cap) {
            best_pref = i;
            pref_cap = cap;
        }
        if (cap < any_cap) {
            best_any = i;
            any_cap = cap;
        }
    }
    const size_t pick = best_pref < pool.size() ? best_pref : best_any;
    if (pick >= pool.size()) return -1;
    const int32_t sp = pool[pick];
    pool[pick] = pool.back();
    pool.pop_back();
    spare_[(size_t) layer] = pool.empty() ? -1 : pool.back();
    return sp;
}

void ExpertTier::return_ram_spare(int layer, int32_t place) {
    if (place < 0 || ram_spares_.empty()) return;
    auto& pool = ram_spares_[(size_t) layer];
    pool.push_back(place);
    spare_[(size_t) layer] = place;
}

void ExpertTier::ensure_vlru() const {
    if (!vlru_dirty_ && vlru_.ready() && vlru_.slot_count() == owner_.size()) return;
    std::vector<int64_t> base_live((size_t) n_layers_, 0), ext_live((size_t) n_layers_, 0);
    for (int l = 0; l < n_layers_; ++l) {
        base_live[(size_t) l] = live_n(l);
        ext_live[(size_t) l] = ext_per_layer_ > 0 ? ext_live_n(l) : 0;
    }
    vlru_.rebuild(n_layers_, n_expert_, owner_.size(), !looks_.empty(), base_lo_, base_live, base_slots(),
                  ext_per_layer_, ext_live, owner_, stamp_, looks_,
                  [this](int l, int32_t s) { return slot_cap(l, s); });
    vlru_dirty_ = false;
}

}  // namespace basalt::core
