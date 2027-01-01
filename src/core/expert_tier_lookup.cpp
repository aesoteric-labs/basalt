// src/core/expert_tier_lookup.cpp - the routed-expert tiers' work of a token: the landing of the copies in flight, the
// lookup of a layer's picks, the CPU rows, and the claims, fetches and promotions of copies.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/dma_batch.hpp"
#include "basalt/core/pcie_d2h_fence.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

const uint8_t* ExpertTier::blob_of(int layer, int e) const {
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    if (r >= 0) return ram_ptr(layer, e);
    return file_.data() + blob_off_at(layer, e);
}

const uint8_t* ExpertTier::slot_ptr(int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot < nb) return cache_.device_slot(phys_.empty() ? slot : phys_[(size_t) slot]);
    const int32_t es = (int32_t) (slot - nb);
    return ext_.device_slot(ext_phys_.empty() ? es : ext_phys_[(size_t) es]);
}

void ExpertTier::apply(const Pending& p) {
    const size_t in = (size_t) p.layer * n_expert_ + p.expert;
    res_[in] = p.slot;
    busy_[(size_t) p.slot] = 0;
    inflight_[in] = 0;
    free_events_.push_back(p.event);
    if (!vlru_dirty_) vlru_.touch(p.slot, looks_.empty() ? 0 : looks_[in], p.layer, n_expert_, owner_, stamp_);
    if (p.out >= 0) {   // the home that left has its RAM place, and the one that came gives its own up
        const size_t out_idx = (size_t) p.layer * n_expert_ + p.out;
        const int32_t in_place = ram_idx_[in];
        const uint64_t out_bytes = blob_bytes_at(p.layer, p.out);
        if (!ram_compact_.empty() && ram_compact_[(size_t) p.layer] &&
            ram_place_cap(p.layer, in_place) < ram_place_cap(p.layer, p.place)) {
            std::memcpy(ram_place_ptr(p.layer, in_place), ram_place_ptr(p.layer, p.place), (size_t) out_bytes);
            ram_idx_[out_idx] = in_place;
            return_ram_spare(p.layer, p.place);   // preserve larger spare capacity on cross-class fallback
        } else {
            ram_idx_[out_idx] = p.place;
            return_ram_spare(p.layer, in_place);
            ++rotated_swaps_;
            avoided_swap_bytes_ += out_bytes;
        }
        ram_idx_[in] = -1;
        sync_home_snap(p.layer, p.out);
    }
    sync_home_snap(p.layer, p.expert);
}

void ExpertTier::apply(const PeerMove& m) {
    const size_t base = (size_t) m.layer * n_expert_;
    core::PeerExperts* p = peer_for(m.layer);   // m.slot is that card's local slot
    p->admit(m.layer, m.out, -1);
    p->admit(m.layer, m.in, m.slot);
    const int32_t in_place = ram_idx_[base + m.in];
    if (!ram_compact_.empty() && ram_compact_[(size_t) m.layer] &&
        ram_place_cap(m.layer, in_place) < ram_place_cap(m.layer, m.place)) {
        std::memcpy(ram_place_ptr(m.layer, in_place), ram_place_ptr(m.layer, m.place), (size_t) m.out_bytes);
        ram_idx_[base + m.out] = in_place;
        return_ram_spare(m.layer, m.place);
    } else {
        ram_idx_[base + m.out] = m.place;
        return_ram_spare(m.layer, in_place);
        ++rotated_swaps_;
        avoided_swap_bytes_ += m.out_bytes;
    }
    ram_idx_[base + m.in] = -1;
    sync_home_snap(m.layer, m.out);
    sync_home_snap(m.layer, m.in);
}

// Reaps completed promotions (both H2D-only and home-swaps) for `layer` without stalling the CPU (`cudaEventQuery`).
// Only issues and synchronizes a home-swap (`p.out >= 0`) when `ids` actually touches its incoming or evicted expert
// (or when file-spill `reads_.is_open()` requires safe RAM slots for `read_misses()`).
void ExpertTier::land(int layer, const int32_t* ids, int k) {
    finish_bulk();
    if (tier_failed_) return;
    const bool sync_all = reads_.is_open();
    auto id_touches = [&](int e_in, int e_out) -> bool {
        if (sync_all) return true;
        for (int j = 0; ids && j < k; ++j)
            if (ids[j] == e_out || ids[j] == e_in) return true;
        return false;
    };
    bool need_issue = sync_all;
    for (const Queued& q : queue_)
        if (!need_issue && q.p.layer == layer && q.p.out >= 0 && id_touches(q.p.expert, q.p.out)) need_issue = true;
    for (const PeerMove& m : peer_moves_)
        if (!need_issue && m.layer == layer && m.in_off < m.in_bytes && (!ids || id_touches(m.in, m.out))) need_issue = true;
    if (need_issue) issue(layer, 0, /*swaps_only=*/!sync_all);
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        if (p.layer != layer) { pending_[keep++] = p; continue; }
        if (!sync_all && !(p.out >= 0 && id_touches(p.expert, p.out))) {
            const cudaError_t ce = cudaEventQuery(events_[(size_t) p.event]);
            if (ce == cudaSuccess) apply(p);
            else if (ce == cudaErrorNotReady) pending_[keep++] = p;
            else {
                basalt::log::error(s_.area.c_str(), "tier land layer %d query: %s", layer, cudaGetErrorString(ce));
                if (p.out >= 0) mark_tier_failed();
                else {
                    owner_[(size_t) p.slot] = -1;
                    busy_[(size_t) p.slot] = 0;
                    inflight_[(size_t) p.layer * (size_t) n_expert_ + (size_t) p.expert] = 0;
                    free_events_.push_back(p.event);
                    if (!vlru_dirty_) vlru_.mark_empty(p.slot);
                }
            }
            continue;
        }
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.resize(keep);
    if (peer_moves_.empty()) return;
    std::string err;
    keep = 0;
    for (size_t i = 0; i < peer_moves_.size(); ++i) {
        const PeerMove m = peer_moves_[i];
        if (m.layer != layer || (ids && !id_touches(m.in, m.out))) { peer_moves_[keep++] = m; continue; }
        peer_for(m.layer)->read_until(m.in_mark, err);
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    finish_bulk();
    issue(-1, kAllPieces);
    for (const Pending& p : pending_) {
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land_all layer %d sync: %s", p.layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.clear();
    std::fill(inflight_.begin(), inflight_.end(), (uint8_t) 0);
    claims_ = 0;
    if (peer_moves_.empty()) return;
    std::string err;
    for (const auto& p : peers_) p->read_wait(err);
    for (const PeerMove& m : peer_moves_) apply(m);
    peer_moves_.clear();
}

void ExpertTier::settle() {
    clear_prefetch();
    fetch_had_prefetch_ = false;
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    // Drain fetch_stream_ before land_all() so compact-RAM apply() memcpys never race an in-flight H2D read.
    if (const cudaError_t ce = cudaStreamSynchronize(fetch_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier settle fetch sync: %s", cudaGetErrorString(ce));
    land_all();
    for (const auto& [name, st] : std::array<std::pair<const char*, cudaStream_t>, 2>{
             {{"copy", copy_stream_}, {"out", out_stream_}}}) {
        if (const cudaError_t ce = cudaStreamSynchronize(st); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier settle %s sync: %s", name, cudaGetErrorString(ce));
    }
}

void ExpertTier::begin_token(int n_tokens) {
    clear_prefetch();
    fetch_had_prefetch_ = false;
    if (spec_heat_.active()) {
        if (spec_heat_.started()) {
            // A subsequent non-speculative/batch window started without an explicit commit_spec_window:
            // conservatively commit only the guaranteed-accepted anchor row 0 before starting the new window.
            commit_spec_window(spec_heat_.pos0() + 1);
        } else {
            spec_heat_.mark_started();
        }
    }
    if (!spec_heat_.active()) {
        if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
            for (uint16_t& u : uses_) u >>= 1;
        if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) n_tokens, (uint64_t) s_.victim_half_life)) {
            for (uint16_t& u : looks_) u >>= 1;
            vlru_dirty_ = true;
        }
        token_ += (uint64_t) n_tokens;
    }
    claims_ = 0;
    claim_cap_ = s_.claims_per_row > 0 ? s_.claims_per_row * std::max(n_tokens, 1) : (int) kMaxPending;
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() {
    spec_heat_.discard();
    std::fill(looks_.begin(), looks_.end(), (uint16_t) 0);
    std::fill(uses_.begin(), uses_.end(), (uint16_t) 0);
    vlru_dirty_ = true;
}

void ExpertTier::decay_use() {
    for (uint16_t& u : looks_) u >>= 1;
    vlru_dirty_ = true;
}

bool ExpertTier::lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err, const int* first_row) {
    land(layer, ids, k);
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    const uint64_t now = ++tick_;
    lk.k = k;
    if (reads_.is_open() && !read_misses(layer, ids, k, lk.reading, err)) return false;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = false;
        lk.fetched[i] = false;
        lk.fetch_queued[i] = false;
        lk.fetch_wave[i] = 0;
        lk.scratch[i] = false;
        lk.dropped[i] = e == -1 && route_tail_skip_ > 0;
        if (lk.dropped[i]) {
            lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
            continue;
        }
        if (e < 0 || e >= n_expert_) {
            err = s_.name + ": router returned a bad expert id";
            return false;
        }
        const size_t idx = (size_t) layer * n_expert_ + e;
        stamp_[idx] = now;
        const bool defer_heat = spec_heat_.active() && (first_row != nullptr || s_.top_k > 0);
        if (defer_heat) {
            spec_heat_.record(layer, e, first_row ? first_row[i] : (i / s_.top_k));
        } else {
            map_.note(layer, e);
            if (!profile_looks_.empty()) ++profile_looks_[idx];
            if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        }
        const int32_t s = res_[idx];
        lk.peer[i] = nullptr;
        if (s >= 0) {
            lk.dev[i] = slot_ptr(s);
            lk.host[i] = nullptr;
            if (!vlru_dirty_) vlru_.touch(s, looks_.empty() ? 0 : looks_[idx], layer, n_expert_, owner_, stamp_);
            add_counter(hits_, 1);
        } else if (!peers_.empty() && (lk.peer[i] = peer_for(layer)->slot_ptr(layer, e))) {
            lk.dev[i] = nullptr;
            lk.host[i] = nullptr;
            add_counter(peer_hits_, 1);
        } else {
            lk.dev[i] = nullptr;
            lk.host[i] = blob_of(layer, e);
            lk.again[i] = s_.admit_uses > 0 ? core::policy::count_use(uses_[idx], s_.admit_uses)
                                            : core::policy::repeat_miss(last_miss_[idx], token_, core::policy::kPromoteWindow);
            if (core::policy::file_lookup(pinned(layer, e), lk.reading[i])) add_counter(file_hits_, 1);
            else ++ram_hits_;
            last_miss_[idx] = token_ + 1;
            add_counter(cpu_, 1);
        }
    }
    if (const int fixed = lk.enforce_peer_disjoint(); fixed > 0)
        basalt::log::warn(s_.area.c_str(), "tier lookup layer %d repaired %d peer-disjoint violation(s)", layer, fixed);
    return true;
}

std::vector<ExpertTier::CardSlots> ExpertTier::slots_by_card() const {
    int dev = device_;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<CardSlots> out{{dev, slots(), (uint64_t) (cache_.mapped_bytes() + ext_.mapped_bytes())}};
    for (const auto& p : peers_)
        if (p) out.push_back({p->device(), p->cache().slots(), (uint64_t) p->cache().mapped_bytes()});
    return out;
}

uint64_t ExpertTier::ram_bytes() const {
    if (ram_.empty() || cover_ <= 0) return 0;
    uint64_t n = 0;
    for (int l = 0; l < n_layers_; ++l)
        n += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                 ? ram_compact_span_[(size_t) l]
                 : (uint64_t) (cover_ + 1) * s_.layers[(size_t) l].blob_bytes;
    return n;
}

int64_t ExpertTier::gpu_slots() const {
    int64_t n = slots();
    for (const auto& p : peers_)
        if (p) n += p->cache().slots();
    return n;
}

void ExpertTier::sync_home_snap(int layer, int e) {
    if (!home_snap_ || layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) return;
    const Source s = locate(layer, e);
    const uint8_t h =
        (uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File);
    home_snap_[(size_t) layer * (size_t) n_expert_ + (size_t) e].store(h, std::memory_order_relaxed);
}

void ExpertTier::refresh_home_snap() {
    if (!home_snap_) return;
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) sync_home_snap(l, e);
}

void ExpertTier::expert_pairs(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups) {
    if (!map_.is_open()) map_.open(n_layers_, n_expert_);
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    pair_home.resize(total);
    if (home_snap_) {
        for (size_t i = 0; i < total; ++i) pair_home[i] = home_snap_[i].load(std::memory_order_relaxed);
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int e = 0; e < n_expert_; ++e) {
                const Source s = locate(l, e);
                pair_home[(size_t) l * (size_t) n_expert_ + (size_t) e] =
                    (uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File);
            }
    }
    map_.take(lookups);
}

ExpertTier::Source ExpertTier::locate(int layer, int e) const {
    Source r;
    if (tier_failed_) {
        if (pinned(layer, e)) r.pinned = blob_of(layer, e);
        return r;
    }
    const int32_t s = res_[(size_t) layer * n_expert_ + e];
    if (s >= 0) {
        r.dev = slot_ptr(s);
        return r;
    }
    if (!peers_.empty()) r.peer = peer_for(layer)->slot_ptr(layer, e);
    if (!r.peer && pinned(layer, e)) r.pinned = blob_of(layer, e);
    return r;
}

const uint8_t* ExpertTier::host_blob(int layer, int e) const {
    if (pinned(layer, e) || homes_.file > 0) return blob_of(layer, e);
    return nullptr;
}

const uint8_t* ExpertTier::pinned_blob(int layer, int e) const {
    return pinned(layer, e) ? blob_of(layer, e) : nullptr;
}

bool ExpertTier::all_on_main() const {
    if (tier_failed_ || n_layers_ <= 0 || n_expert_ <= 0 || !pending_.empty() || !queue_.empty() || !bulk_pending_.empty() ||
        ext_zero_pending_)
        return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    if (slots() < (int64_t) total || res_.size() < total) return false;
    for (size_t i = 0; i < total; ++i)
        if (res_[i] < 0) return false;
    return true;
}

void ExpertTier::note_dev_all_hits(int layer, const int32_t* ids, int n_entries) {
    if (layer < 0 || layer >= n_layers_ || !ids || n_entries <= 0) return;
    for (auto& p : prefetch_) {
        if (p.layer == layer && p.count > 0) {
            prefetch_ctrl_.observe(p.count, 0);
            p.layer = -1;
            p.count = 0;
            p.used_bytes = 0;
        }
    }
    clear_prefetch_layer(layer);
    const uint64_t now = ++tick_;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    const bool defer_heat = spec_heat_.active() && s_.top_k > 0;
    for (int r = 0; r < n_entries; ++r) {
        const int e = ids[r];
        if ((uint32_t) e >= (uint32_t) n_expert_) continue;
        const size_t idx = base + (size_t) e;
        if (defer_heat) spec_heat_.record(layer, e, r / s_.top_k);
        if (stamp_[idx] == now) continue;   // deduplicate distinct experts in O(1)
        stamp_[idx] = now;
        if (!defer_heat) {
            map_.note(layer, e);
            if (!profile_looks_.empty()) ++profile_looks_[idx];
            if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        }
        if (!vlru_dirty_ && res_[idx] >= 0) vlru_.touch(res_[idx], looks_.empty() ? 0 : looks_[idx], layer, n_expert_, owner_, stamp_);
        add_counter(hits_, 1);
    }
}

void ExpertTier::start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, nullptr, nullptr, nullptr, rows, reading);
        return;
    }
    cpu_sync_ran_ = false;
    cpu_sync_ms_ = 0.0;
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.fetch_queued[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
        cpu_jobs_[n].blob = lk.host[i];
        cpu_jobs_[n].nt = 1;
        cpu_jobs_[n].nact[0] = act_;
        cpu_jobs_[n].out[0] = rows + (size_t) i * (size_t) s_.n_embd;
        ++n;
    }
    if (!n) {
        cpu_batch_active_ = false;
        return;
    }
    kernels::cpu::native_quant_act(f, x, act_);
    note_cpu_start(n, reading);
    const auto t0 = std::chrono::steady_clock::now();
    cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
    if (!cpu_batch_active_ && !reading) {
        cpu_sync_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        cpu_sync_ran_ = true;
    }
}

void ExpertTier::start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading) {
    int start[kMaxK + 1], tok[kMaxK * kMaxWindow], row[kMaxK * kMaxWindow];
    int e = 0;
    for (int i = 0; i < lk.k; ++i) {
        start[i] = e;
        for (int j = 0; j < use[i].nt; ++j, ++e) {
            tok[e] = use[i].tok[j];
            row[e] = use[i].row[j];
        }
    }
    start[lk.k] = e;
    start_cpu_rows(layer, x, lk, start, tok, row, rows, reading);
}

void ExpertTier::start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                float* rows, bool reading) {
    if (spec_heat_.active() && start && tok) {
        for (int i = 0; i < lk.k; ++i) {
            if (!lk.dropped[i] && start[i] < start[i + 1])
                spec_heat_.set_exact_row(layer, lk.experts[i], tok[start[i]]);
        }
    }
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, start, tok, row, rows, reading);
        return;
    }
    cpu_sync_ran_ = false;
    cpu_sync_ms_ = 0.0;
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    const size_t n_embd = (size_t) s_.n_embd;
    bool quantized[kMaxRows] = {};
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.fetch_queued[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if ((j - start[i]) % kernels::cpu::MAXT == 0) {   // a job takes MAXT rows: the expert's next rows start another
                if (n == kMaxJobs) break;
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                ++n;
            }
            kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
            const int t = tok[j];
            if (!quantized[t]) {
                kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                quantized[t] = true;
            }
            jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
            jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
            ++jb.nt;
        }
    }
    note_cpu_start(n, reading);
    if (n > 0) {
        kernels::cpu::sort_jobs_lpt(cpu_jobs_, n);
        const auto t0 = std::chrono::steady_clock::now();
        cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
        if (!cpu_batch_active_ && !reading) {
            cpu_sync_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cpu_sync_ran_ = true;
        }
    } else {
        cpu_batch_active_ = false;
    }
}

// v8: a layer whose experts have types of their own.  Experts that share the same activation format and kernel family
// (e.g. all PAIR1 bitrates on an STQ layer) run together in ONE asynchronous pool batch via per-job `ExpertJobMulti::fmt`,
// eliminating synchronous host waits between bitrates so CPU work fully overlaps GPU execution.
void ExpertTier::cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                   float* rows, bool reading) {
    const size_t n_embd = (size_t) s_.n_embd;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    bool done[kMaxK] = {};
    cpu_batch_active_ = false;
    cpu_sync_ran_ = false;
    cpu_sync_ms_ = 0.0;
    int total_jobs = 0;
    auto is_exl3_fam = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    for (int i0 = 0; i0 < lk.k; ++i0) {
        if (done[i0] || lk.dev[i0] || lk.peer[i0] || lk.fetch_queued[i0] || lk.dropped[i0] || lk.reading[i0] != reading)
            continue;
        // Only if a layer genuinely mixes incompatible activation formats (e.g. GGUF + STQ) do we finish the previous batch.
        if (cpu_batch_active_) {
            cpu_batch_active_ = false;
            const double prev_ms = pool_->finish_split_multi_native();
            if (!reading && prev_ms > 0.0) {
                cpu_sync_ms_ += prev_ms;
                cpu_sync_ran_ = true;
            }
        }
        const kernels::cpu::NativeFmt& f = fmt_at_[base + (size_t) lk.experts[i0]];
        const bool fam0 = is_exl3_fam(f.gu_type);
        bool quantized[kMaxRows] = {};
        int n = 0;
        for (int i = i0; i < lk.k; ++i) {
            if (done[i] || lk.dev[i] || lk.peer[i] || lk.fetch_queued[i] || lk.dropped[i] || lk.reading[i] != reading)
                continue;
            const kernels::cpu::NativeFmt& fi = fmt_at_[base + (size_t) lk.experts[i]];
            if (fi.gu_act != f.gu_act || is_exl3_fam(fi.gu_type) != fam0) continue;
            done[i] = true;
            if (start == nullptr) {
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                cpu_jobs_[n].fmt = &fi;
                cpu_jobs_[n].nt = 1;
                cpu_jobs_[n].nact[0] = act_;
                cpu_jobs_[n].out[0] = rows + (size_t) i * n_embd;
                ++n;
                continue;
            }
            for (int j = start[i]; j < start[i + 1]; ++j) {
                if ((j - start[i]) % kernels::cpu::MAXT == 0) {
                    if (n == kMaxJobs) break;
                    cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                    cpu_jobs_[n].blob = lk.host[i];
                    cpu_jobs_[n].fmt = &fi;
                    ++n;
                }
                kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
                const int t = tok[j];
                if (!quantized[t]) {
                    kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                    quantized[t] = true;
                }
                jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
                jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
                ++jb.nt;
            }
        }
        if (start == nullptr && n > 0) kernels::cpu::native_quant_act(f, x, act_);
        if (n > 0) {
            kernels::cpu::sort_jobs_lpt(cpu_jobs_, n);
            total_jobs += n;
            note_cpu_start(total_jobs, reading);
            const auto t0 = std::chrono::steady_clock::now();
            cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
            if (!cpu_batch_active_ && !reading) {
                cpu_sync_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                cpu_sync_ran_ = true;
            }
        }
    }
}

void ExpertTier::finish_cpu() {
    const bool had_cpu = cpu_batch_active_ || cpu_sync_ran_;
    double worker_ms = 0.0;
    if (cpu_batch_active_) {
        cpu_batch_active_ = false;
        worker_ms += pool_->finish_split_multi_native();
    }
    if (cpu_sync_ran_) {
        worker_ms += cpu_sync_ms_;
        cpu_sync_ran_ = false;
        cpu_sync_ms_ = 0.0;
    }
    note_cpu_finish(had_cpu, worker_ms);
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes,
                                uint64_t max_out_bytes, uint64_t recent_span) const {
    ensure_vlru();
    const bool allow_base = homes_.main == 0 || (homes_too && has_ram_spare(layer));
    const bool allow_ext = ext_per_layer_ > 0;
    return vlru_.oldest_slot(layer, n_expert_, allow_base, homes_.main > 0, allow_ext, best, need_bytes, max_out_bytes,
                             recent_span, tick_, busy_, owner_, stamp_, looks_,
                             [this](int l, int e) { return blob_bytes_at(l, e); });
}

bool ExpertTier::move_to_peer(int layer, int e, const uint8_t* src) {
    if (homes_.peer == 0 || peer_compact_ || !has_ram_spare(layer)) return false;
    const size_t base = (size_t) layer * n_expert_;
    // Disjoint guard: never duplicate an expert already resident on main or peer, or already moving on this layer.
    if (res_[base + (size_t) e] >= 0 || peer_for(layer)->has(layer, e)) return false;
    for (const PeerMove& pm : peer_moves_)
        if (pm.layer == layer && (pm.in == e || pm.out == e)) return false;
    const bool compact_layer = !ram_compact_.empty() && ram_compact_[(size_t) layer];
    uint64_t max_out_bytes = ~0ull;
    uint64_t in_place_cap = ~0ull;
    if (compact_layer) {
        const int32_t in_place = ram_idx_[base + (size_t) e];
        if (in_place < 0) return false;
        in_place_cap = ram_place_cap(layer, in_place);
        max_out_bytes = std::min(in_place_cap, max_ram_spare_cap(layer));
    }
    int32_t slot = -1;
    uint64_t oldest = ~0ull;
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s) {
        const int32_t pe = peer_owner_[(size_t) s];
        if (pe < 0) continue;
        if (compact_layer && blob_bytes_at(layer, pe) > max_out_bytes) continue;
        const uint64_t st = stamp_[base + pe];
        if (st != tick_ && st < oldest) {   // not in use by this very lookup
            oldest = st;
            slot = (int32_t) s;
        }
    }
    uint64_t on_main = ~0ull;
    oldest_slot(layer, /*homes_too=*/true, on_main);
    // the second card computes an expert ~3.6x slower than the main card: a promotion goes there only when what it
    // replaces has gone unused well longer than the main card's oldest
    if (slot < 0 || oldest + core::policy::kPeerMoveAge >= on_main) return false;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = blob_bytes_at(layer, e);
    const uint64_t out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : slot_stride;
    const int32_t place = take_ram_spare(layer, out_bytes, compact_layer ? in_place_cap : out_bytes);
    if (place < 0) return false;
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int32_t local = core::policy::local_slot(blocks_, homes_.peer, layer, (int) (slot - (int64_t) layer * homes_.peer));
    peer_moves_.push_back({layer, e, out_e, local, place, ram_place_ptr(layer, place), src, in_bytes, out_bytes});
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

int32_t ExpertTier::empty_slot_for(int layer, uint64_t need_bytes) const {
    ensure_vlru();
    return vlru_.empty_slot_for(layer, homes_.main == 0, ext_per_layer_ > 0, need_bytes, busy_);
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later,
                          bool defer_copy, int* out_event, uint64_t recent_span) {
    const size_t in = (size_t) layer * (size_t) n_expert_ + (size_t) e;
    if (inflight_[in] != 0) return -1;
    if (claims_ >= claim_cap_ || free_events_.empty()) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const bool compact_layer = !ram_compact_.empty() && ram_compact_[(size_t) layer];
    uint64_t max_out_bytes = 0;
    uint64_t in_place_cap = 0;
    if (homes_.main > 0 && homes_too && compact_layer && has_ram_spare(layer)) {
        const int32_t in_place = ram_idx_[in];
        if (in_place >= 0) {
            in_place_cap = ram_place_cap(layer, in_place);
            max_out_bytes = std::min(in_place_cap, max_ram_spare_cap(layer));
        }
    }
    const int32_t slot = oldest_slot(layer, homes_too, best, bytes, max_out_bytes, recent_span);
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    const bool home = homes_.main > 0 && slot < base_slots();
    const int32_t o = owner_[(size_t) slot];
    if (home && (!has_ram_spare(layer) || o < 0)) return -1;   // compact RAM has no swap spare; homes stay pinned
    if (defer_copy && (home || later)) return -1;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : slot_stride;
    int32_t place = -1;
    if (home) {
        if (compact_layer) {
            const int32_t in_place = ram_idx_[in];
            if (in_place < 0 || home_bytes > ram_place_cap(layer, in_place)) return -1;
        }
        place = take_ram_spare(layer, home_bytes, compact_layer ? in_place_cap : home_bytes);
        if (place < 0) return -1;
    }
    if (o >= 0) {
        res_[(size_t) layer * n_expert_ + o] = -1;
        sync_home_snap(layer, o);
    }
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    inflight_[in] = 1;
    stamp_[in] = tick_;
    if (!vlru_dirty_) vlru_.touch(slot, looks_.empty() ? 0 : looks_[in], layer, n_expert_, owner_, stamp_);
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
        const uint64_t piece = whole ? len : core::policy::kPieceBytes;
        for (uint64_t off = 0; off < len; off += piece)
            cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
    };
    uint8_t* const home_dst = home ? ram_place_ptr(layer, place) : nullptr;
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
    if (later) {
        Queued q{{layer, e, slot, ev, home ? o : -1, place}, dst, src, home_dst, bytes, home_bytes};
        queue_.push_back(q);
        return slot;
    }
    if (defer_copy) {
        pending_.push_back({layer, e, slot, ev, -1, -1});
        if (out_event) *out_event = ev;
        return slot;
    }
    if (home) {
        pieces(home_dst, dst, home_bytes, cudaMemcpyDeviceToHost);
        (void) flush_d2h_tail(home_dst, (size_t) home_bytes, stream);
    }
    pieces(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place});
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = left && cudaEventRecord(gap_ev_, main) == cudaSuccess;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    const uint64_t P = core::policy::kPieceBytes;
    // the slot's bytes out first, then the incoming expert's in: the stream keeps the order
    const auto piece = [&](PeerMove& m) {
        if (m.out_off < m.out_bytes) {
            peer_for(m.layer)->slot_out(m.slot, m.to, m.out_off, std::min(P, m.out_bytes - m.out_off));
            m.out_off += P;
            return;
        }
        peer_for(m.layer)->slot_in(m.slot, m.from, m.in_off, std::min(P, m.in_bytes - m.in_off));
        m.in_off += P;
        if (m.in_off >= m.in_bytes) m.in_mark = peer_for(m.layer)->mark_in();   // that card's own mark
    };
    for (PeerMove& m : peer_moves_)
        if (m.layer == layer)
            while (m.in_off < m.in_bytes) piece(m);
    for (size_t i = 0; i < peer_moves_.size() && pieces > 0; ++i)
        for (PeerMove& m = peer_moves_[i]; m.in_off < m.in_bytes && pieces > 0; --pieces) piece(m);
}

void ExpertTier::issue(int layer, int pieces, bool swaps_only) {
    if (swaps_only && pieces == 0) {
        bool need_main = false, need_peer = false;
        for (const Queued& q : queue_)
            if (q.p.layer == layer && q.p.out >= 0) { need_main = true; break; }
        for (const PeerMove& m : peer_moves_)
            if (m.layer == layer && m.in_off < m.in_bytes) { need_peer = true; break; }
        if (!need_main && !need_peer) return;
    }
    if (gap_marked_) {
        cudaStreamWaitEvent(copy_stream_, gap_ev_, 0);
        cudaStreamWaitEvent(out_stream_, gap_ev_, 0);
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (layer_card_[(size_t) m.layer] == (int) c) {
                    peers_[c]->copies_after(gap_ev_);
                    break;
                }
    }
    gap_marked_ = false;
    // the second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) issue_peer(layer, pieces == kAllPieces ? pieces : std::min(pieces, core::policy::kPeerGapPieces));
    if (queue_.empty()) return;
    const uint64_t P = core::policy::kPieceBytes;
    // A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most. The home's bytes go out on a stream of their own, so
    // the pieces in do not wait for them, nor they for the copies in.
    const auto out = [&](Queued& q) {   // the home q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.home_bytes) return;
        const size_t n = (size_t) (q.home_bytes - q.home_off);
        cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, n, cudaMemcpyDeviceToHost, out_stream_);
        cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_);   // out already; the pieces in overwrite it
        (void) flush_d2h_tail(q.home_to + q.home_off, n, out_stream_);
        q.home_off = q.home_bytes;
        cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_);
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0);
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0) cudaMemsetAsync(q.dst, 0, 4, copy_stream_);   // the copy overwrites it
        cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_);
        q.off += len;
        if (q.off >= q.bytes) {
            cudaEventRecord(events_[(size_t) q.p.event], copy_stream_);
            pending_.push_back(q.p);
        }
        return n;
    };
    // the layer's own copies whole: its lookup is next (with swaps_only, only home-swaps so H2D copies stay in the gaps)
    for (Queued& q : queue_)
        if (q.p.layer == layer && (!swaps_only || q.p.out >= 0)) drain(q, std::numeric_limits<int>::max());
    for (size_t i = 0; i < queue_.size() && pieces > 0; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    (void) cudaStreamQuery(out_stream_);   // submit the promotions' copies now, not at the next query
    (void) cudaStreamQuery(copy_stream_);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.p.layer == layer;
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.in_bytes);
    if (!main && !far) return;
    cudaStreamWaitEvent(copy_stream_, ev, 0);
    cudaStreamWaitEvent(out_stream_, ev, 0);
    if (far) peer_for(layer)->copies_after(ev);
    gap_marked_ = false;
    if (far) issue_peer(layer, 0);
    if (!main) return;
    issue(layer, 0);
}

void ExpertTier::pump(int layer, int pieces) {
    if (layer >= 0 && pieces == 0) {
        land(layer);
        return;
    }
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

}  // namespace basalt::core
