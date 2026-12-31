// src/core/expert_tier_fetch.cpp - non-evicting PCIe fetch scratch, batched H2D fetches, and background promotions.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/dma_batch.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

int ExpertTier::fetch(int layer, Lookup& lk, const Use* use, const std::vector<int>* warm, bool progressive) {
    return fetch_impl(layer, lk, use, nullptr, false, false, warm, progressive);
}

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start, bool pipeline_waves, bool multi_chunk,
                           bool progressive) {
    return fetch_impl(layer, lk, nullptr, start, pipeline_waves, multi_chunk, nullptr, progressive);
}

bool ExpertTier::progressive_split_at(int layer, int e, uint64_t& gu_b, uint64_t& dn_off, uint64_t& dn_b,
                                      uint64_t& tail_off, uint64_t& tail_b) const {
    if (layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) return false;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) e;
    const kernels::cpu::NativeFmt* fp = nullptr;
    if (has_per_expert(layer) && idx < fmt_at_.size()) fp = &fmt_at_[idx];
    else if ((size_t) layer < fmt_.size()) fp = &fmt_[(size_t) layer];
    if (!fp) return false;
    const uint64_t e_bytes = blob_bytes_at(layer, e);
    if (fp->bytes != e_bytes) return false;
    const auto sp = kernels::cpu::plan_progressive_blob_split(e_bytes, (uint64_t) fp->down_off, (uint64_t) fp->tail);
    if (!sp.valid) return false;
    gu_b = sp.gu_bytes;
    dn_off = sp.down_off;
    dn_b = sp.down_bytes;
    tail_off = sp.tail_off;
    tail_b = sp.tail_bytes;
    return true;
}

cudaError_t ExpertTier::submit_progressive_wave(int layer, void* const* dst, const void* const* src,
                                                const size_t* bytes, const int* experts, size_t count, int wave_idx,
                                                bool progressive) {
    if (count == 0) return cudaSuccess;
    assert(wave_idx >= 0 && wave_idx < kMaxFetchWaves);
    if (wave_idx < 0 || wave_idx >= kMaxFetchWaves) {
        basalt::log::error(s_.area.c_str(), "tier fetch wave_idx %d out of range [0, %d)", wave_idx, kMaxFetchWaves);
        return cudaErrorInvalidValue;
    }
    cudaEvent_t gu_ev = fetch_wave_gu_ev_[wave_idx];
    cudaEvent_t done_ev = fetch_wave_ev_[wave_idx];
    if (progressive && gu_ev && done_ev) {
        void* s1_dst[2 * kMaxK];
        const void* s1_src[2 * kMaxK];
        size_t s1_bytes[2 * kMaxK];
        void* s2_dst[kMaxK];
        const void* s2_src[kMaxK];
        size_t s2_bytes[kMaxK];
        size_t n1 = 0, n2 = 0;
        bool can_split = true;
        for (size_t i = 0; i < count; ++i) {
            uint64_t gu_b = 0, dn_off = 0, dn_b = 0, tail_off = 0, tail_b = 0;
            if (!progressive_split_at(layer, experts[i], gu_b, dn_off, dn_b, tail_off, tail_b)) {
                can_split = false;
                break;
            }
            auto* const d = static_cast<uint8_t*>(dst[i]);
            const auto* const s = static_cast<const uint8_t*>(src[i]);
            s1_dst[n1] = d;
            s1_src[n1] = s;
            s1_bytes[n1] = (size_t) gu_b;
            ++n1;
            if (tail_b > 0) {
                s1_dst[n1] = d + tail_off;
                s1_src[n1] = s + tail_off;
                s1_bytes[n1] = (size_t) tail_b;
                ++n1;
            }
            s2_dst[n2] = d + dn_off;
            s2_src[n2] = s + dn_off;
            s2_bytes[n2] = (size_t) dn_b;
            ++n2;
        }
        if (can_split && n1 > 0 && n2 > 0) {
            cudaError_t ce = core::copy_blobs_h2d(s1_dst, s1_src, s1_bytes, n1, fetch_stream_, /*background=*/false);
            if (ce != cudaSuccess) return ce;
            ce = cudaEventRecord(gu_ev, fetch_stream_);
            if (ce != cudaSuccess) return ce;
            (void) cudaStreamQuery(fetch_stream_);
            ce = core::copy_blobs_h2d(s2_dst, s2_src, s2_bytes, n2, fetch_stream_, /*background=*/false);
            if (ce != cudaSuccess) return ce;
            ce = cudaEventRecord(done_ev, fetch_stream_);
            if (ce != cudaSuccess) return ce;
            (void) cudaStreamQuery(fetch_stream_);
            fetch_wave_progressive_[wave_idx] = 1;
            fetch_wave_done_ev_[wave_idx] = done_ev;
            return cudaSuccess;
        }
    }
    cudaError_t ce = core::copy_blobs_h2d(dst, src, bytes, count, fetch_stream_, /*background=*/false);
    if (ce != cudaSuccess) return ce;
    if (done_ev) {
        ce = cudaEventRecord(done_ev, fetch_stream_);
        if (ce != cudaSuccess) return ce;
        (void) cudaStreamQuery(fetch_stream_);
        fetch_wave_done_ev_[wave_idx] = done_ev;
    }
    if (wave_idx >= 0 && wave_idx < kMaxFetchWaves) fetch_wave_progressive_[wave_idx] = 0;
    return cudaSuccess;
}

int ExpertTier::prefetch_predicted(int layer, const int32_t* pred_ids, int n_pred, bool far_lookahead,
                                   double overlap_window_ms) {
    if (!prefetch_eligible(layer) || !pred_ids || n_pred <= 0 || fetch_scratch_banks_ <= 0) return 0;
    const int nbanks = std::min(fetch_scratch_banks_, 2);
    if (!far_lookahead) {
        for (int b = 0; b < nbanks; ++b)
            if (prefetch_[b].layer >= 0 && prefetch_[b].layer < layer) {
                prefetch_[b].layer = -1;
                prefetch_[b].count = 0;
                prefetch_[b].used_bytes = 0;
            }
    }
    int bank = -1;
    bool top_up = false;
    for (int b = 0; b < nbanks; ++b) {
        if (prefetch_[b].layer == layer) {
            bank = b;
            top_up = true;
            break;
        }
    }
    if (bank < 0) {
        if (far_lookahead) {
            if (nbanks >= 2) {
                const int cur = fetch_scratch_bank_;
                const int standby = cur ^ 1;
                if (prefetch_[standby].layer < 0) {
                    bank = standby;
                } else if (!fetch_scratch_used_ && prefetch_[cur].layer < 0) {
                    bank = cur;
                } else {
                    return 0;
                }
            } else if (!fetch_scratch_used_ && prefetch_[0].layer < 0) {
                bank = 0;
            } else {
                return 0;
            }
        } else {
            const int cur = fetch_scratch_bank_;
            if (!fetch_scratch_used_ && (prefetch_[cur].layer < 0 || prefetch_[cur].layer <= layer)) {
                bank = cur;
            } else if (nbanks >= 2 && (prefetch_[cur ^ 1].layer < 0 || prefetch_[cur ^ 1].layer <= layer)) {
                bank = cur ^ 1;
            } else {
                return 0;
            }
        }
    }
    if (bank < 0 || (fetch_scratch_used_ && bank == fetch_scratch_bank_)) return 0;
    const int n_rows = window_tokens_.load(std::memory_order_relaxed);
    const int max_pf = top_up ? prefetch_ctrl_.peek_cap(n_rows) : prefetch_ctrl_.next_cap(n_rows);
    if (max_pf <= 0) return 0;
    PrefetchSlot& slot = prefetch_[bank];
    const int prev_count = top_up ? slot.count : 0;
    if (prev_count >= max_pf || prev_count >= kMaxK) return 0;
    harvest_fetch_timing();
    const double pf_window_ms =
        core::policy::prefetch_window_ms(n_rows, overlap_window_ms, far_lookahead, bus_ms_per_mib_);
    const uint64_t budget = core::policy::prefetch_byte_budget(
        fetch_scratch_bank_bytes_, fetch_scratch_max_blob_, bus_ms_per_mib_, max_pf, pf_window_ms);
    if (budget == 0) return 0;
    uint8_t* const bank_base = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_;
    void* dsts[kMaxK];
    const void* srcs[kMaxK];
    size_t sizes[kMaxK];
    int32_t exps[kMaxK];
    uint8_t* ptrs[kMaxK];
    int n_pf = 0;
    uint64_t off = top_up ? slot.used_bytes : 0ull;
    const size_t layer_base = (size_t) layer * (size_t) n_expert_;
    for (int i = 0; i < n_pred && (prev_count + n_pf) < max_pf && (prev_count + n_pf) < kMaxK; ++i) {
        const int32_t e = pred_ids[i];
        if (e < 0 || e >= n_expert_) continue;
        const size_t idx = layer_base + (size_t) e;
        if (res_[idx] >= 0 || !pinned(layer, e) || inflight_[idx] != 0) continue;
        bool dup = false;
        for (int j = 0; j < prev_count; ++j)
            if (slot.exp[j] == e) { dup = true; break; }
        for (int j = 0; !dup && j < n_pf; ++j)
            if (exps[j] == e) { dup = true; break; }
        if (dup) continue;
        const uint64_t e_bytes = blob_bytes_at(layer, e);
        const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
        if (e_bytes == 0 || off + aligned > budget) continue;
        uint8_t* dst = bank_base + (size_t) off;
        const uint8_t* src = ram_ptr(layer, e);
        if (!src) continue;
        dsts[n_pf] = dst;
        srcs[n_pf] = src;
        sizes[n_pf] = (size_t) e_bytes;
        exps[n_pf] = e;
        ptrs[n_pf] = dst;
        off += aligned;
        ++n_pf;
    }
    if (n_pf == 0) return 0;
    if (fetch_scratch_released_[bank]) {
        cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
        fetch_scratch_released_[bank] = false;
    }
    const cudaError_t ce = core::copy_blobs_h2d(dsts, srcs, sizes, (size_t) n_pf, fetch_stream_, /*background=*/false);
    if (ce != cudaSuccess) {
        basalt::log::warn(s_.area.c_str(), "tier prefetch layer %d copy: %s", layer, cudaGetErrorString(ce));
        (void) cudaGetLastError();
        return 0;
    }
    cudaEvent_t ev = prefetch_ev_[bank] ? prefetch_ev_[bank] : fetch_ev_;
    if (cudaEventRecord(ev, fetch_stream_) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    (void) cudaStreamQuery(fetch_stream_);
    cudaStreamWaitEvent(copy_stream_, ev, 0);
    slot.layer = layer;
    slot.used_bytes = off;
    for (int i = 0; i < n_pf; ++i) {
        slot.exp[prev_count + i] = exps[i];
        slot.ptr[prev_count + i] = ptrs[i];
    }
    slot.count = prev_count + n_pf;
    return n_pf;
}

bool ExpertTier::earns_fetch_slot(int layer, const Lookup& lk, int i) const {
    if (s_.admit_uses > 0 && !lk.again[i]) return false;
    if (s_.admit_margin > 0 && !looks_.empty()) {
        uint64_t best = 0;
        const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
        const int32_t vs = oldest_slot(layer, /*homes_too=*/false, best, need);
        if (vs < 0 || best == tick_) return false;
        const int32_t vo = owner_[(size_t) vs];
        const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
        // Only protect warm slots (lv > 0): untouched slots after prompt/clear_looks() must warm immediately.
        if (lv > 0 && (int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return false;
    }
    return true;
}

int ExpertTier::fetch_impl(int layer, Lookup& lk, const Use* use, const int* start, bool pipeline_waves,
                           bool multi_chunk, const std::vector<int>* warm, bool progressive) {
    fetch_active_.store(false, std::memory_order_relaxed);   // an early return leaves no stale fetch for finish_cpu to observe
    fetch_scratch_used_ = false;
    fetch_waves_ = 0;
    for (int w = 0; w < kMaxFetchWaves; ++w) {
        fetch_wave_progressive_[w] = 0;
        fetch_wave_done_ev_[w] = nullptr;
    }
    fetch_active_ev_ = nullptr;
    fetch_queue_layer_ = layer;
    fetch_queue_n_ = 0;
    fetch_queue_pos_ = 0;
    fetch_queue_recent_span_ = 0;
    fetch_had_prefetch_ = false;
    // with the RAM tier caching the file the bus stays with the reads and the promotions
    if (s_.diag_tier_frozen || reads_.is_open()) {
        clear_prefetch();
        return 0;
    }
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0;
    const int nbanks = std::min(fetch_scratch_banks_, 2);
    if (use_scratch) {
        for (int b = 0; b < nbanks; ++b)
            if (prefetch_[b].layer >= 0 && prefetch_[b].layer < layer) {
                prefetch_[b].layer = -1;
                prefetch_[b].count = 0;
                prefetch_[b].used_bytes = 0;
            }
        int pf_bank = -1;
        for (int b = 0; b < nbanks; ++b)
            if (prefetch_[b].layer == layer && prefetch_[b].count > 0) { pf_bank = b; break; }
        if (pf_bank >= 0) {
            fetch_scratch_bank_ = pf_bank;
        } else if (nbanks >= 2 && prefetch_[fetch_scratch_bank_].layer > layer &&
                   prefetch_[fetch_scratch_bank_ ^ 1].layer < 0) {
            fetch_scratch_bank_ ^= 1;
        }
    }
    const int bank = fetch_scratch_bank_;
    // Consume any in-flight speculative prefetch for `(layer, bank)` before pricing remaining unpredicted misses.
    const bool have_pf = use_scratch && bank >= 0 && bank < nbanks && prefetch_[bank].layer == layer &&
                         prefetch_[bank].count > 0;
    fetch_had_prefetch_ = have_pf;
    const int pf_count = have_pf ? prefetch_[bank].count : 0;
    const uint64_t pf_used_bytes = have_pf ? prefetch_[bank].used_bytes : 0ull;
    int pf_hits = 0;
    int started = 0;
    if (have_pf) {
        const PrefetchSlot& slot = prefetch_[bank];
        for (int i = 0; i < lk.k; ++i) {
            if (lk.dev[i] || lk.peer[i] || lk.dropped[i]) continue;
            const int32_t e = lk.experts[i];
            for (int p = 0; p < pf_count; ++p) {
                if (slot.exp[p] == e) {
                    lk.dev[i] = slot.ptr[p];
                    lk.host[i] = nullptr;
                    lk.fetched[i] = true;
                    lk.scratch[i] = true;
                    lk.fetch_wave[i] = 1;
                    add_counter(cpu_, -1);
                    add_counter(fetched_, 1);
                    ++pf_hits;
                    ++started;
                    break;
                }
            }
        }
        prefetch_ctrl_.observe(pf_count, pf_hits);
    }
    if (use_scratch && bank >= 0 && bank < nbanks) {
        prefetch_[bank].layer = -1;
        prefetch_[bank].count = 0;
        prefetch_[bank].used_bytes = 0;
    } else {
        clear_prefetch();
    }
    uint64_t scratch_off = pf_hits > 0 ? pf_used_bytes : 0ull;
    const uint64_t avail_bank_bytes =
        fetch_scratch_bank_bytes_ > scratch_off ? fetch_scratch_bank_bytes_ - scratch_off : 0ull;
    int np = 0, nf = 0;
    uint64_t miss_bytes = 0, max_miss_blob = 0;
    const auto warmed = [&](int i) {
        return warm && std::find(warm->begin(), warm->end(), lk.experts[i]) != warm->end();
    };
    const auto eligible = [&](int i) {
        return !lk.dropped[i] && pinned(layer, lk.experts[i]) &&
               (warm || use_scratch || s_.admit_uses == 0 || lk.again[i]);
    };
    for (int i = 0; i < lk.k; ++i)
        if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i] && !warmed(i)) {
            if (eligible(i)) {
                const uint64_t aligned = (blob_bytes_at(layer, lk.experts[i]) + 255ull) & ~uint64_t(255u);
                ++np;
                miss_bytes += aligned;
                if (aligned > max_miss_blob) max_miss_blob = aligned;
            } else {
                ++nf;
            }
        }
    harvest_fetch_timing();
    const int win_tok = window_tokens_.load(std::memory_order_relaxed);
    const int regime = core::policy::bus_regime(win_tok);
    const bool protect_lru = s_.admit_uses > 0 || win_tok >= 4;
    const bool single_miss_scratch = use_scratch && (np + pf_hits) == 1 && nf == 0 && win_tok < 4;
    fetch_queue_protect_lru_ = protect_lru;
    fetch_queue_single_miss_ = single_miss_scratch;
    core::PeerExperts* pc = peer_for(layer);   // this layer's second card: it computes the experts it fetches
    const bool can_multi = multi_chunk && use_scratch && !pc && max_miss_blob > 0 &&
                           fetch_scratch_bank_bytes_ >= max_miss_blob;
    // Order eligible RAM misses before splitting bus vs CPU. Prioritize experts shared by more tokens (one PCIe
    // transfer serves all of them on the GPU), then misses that earn a permanent VRAM slot; on mixed-rate v8 layers
    // where CPU compute time is nearly bitrate-independent while PCIe transfer scales linearly with blob size, prefer
    // sending smaller cold scratch misses over PCIe and leaving larger 1-row cold blobs at the tail for the CPU.
    int order[kMaxK];
    int n_ord = 0;
    bool ord_earns[kMaxK] = {};
    uint64_t ord_bytes[kMaxK] = {};
    const bool per_exp = has_per_expert(layer);
    for (int i = lk.k - 1; i >= 0; --i) {
        if (lk.dev[i] || lk.peer[i] || !eligible(i) || warmed(i)) continue;   // pinned sources only
        order[n_ord++] = i;
        if (per_exp) {
            ord_earns[i] = use_scratch && protect_lru && earns_fetch_slot(layer, lk, i);
            ord_bytes[i] = blob_bytes_at(layer, lk.experts[i]);
        }
    }
    if (n_ord > 1) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start ? start[a + 1] - start[a] : 1;
            const int nb = use ? use[b].nt : start ? start[b + 1] - start[b] : 1;
            if (na != nb) return na > nb;
            if (per_exp) {
                if (ord_earns[a] != ord_earns[b]) return ord_earns[a];
                if (ord_bytes[a] != ord_bytes[b]) return ord_bytes[a] < ord_bytes[b];
            }
            if (warm && !looks_.empty()) {
                const size_t offset = (size_t) layer * (size_t) n_expert_;
                return looks_[offset + lk.experts[a]] > looks_[offset + lk.experts[b]];
            }
            return lk.again[a] && !lk.again[b];
        });
    }
    int ord_rows[kMaxK];
    uint64_t ord_aligned_bytes[kMaxK];
    for (int j = 0; j < n_ord; ++j) {
        const int i = order[j];
        ord_rows[j] = use ? use[i].nt : start ? (start[i + 1] - start[i]) : 1;
        ord_aligned_bytes[j] = (blob_bytes_at(layer, lk.experts[i]) + 255ull) & ~uint64_t(255u);
    }
    const bool cpu_avail = pool_ != nullptr && pool_->workers() > 0;
    const float share = bus_share_[regime].load(std::memory_order_relaxed);
    const uint32_t obs = bus_obs_[regime].load(std::memory_order_relaxed);
    bool observe = true;
    int left;
    if (warm) {
        const bool probe = np > 0 && np + nf >= 2 && (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 7u) == 0;
        const auto split = core::policy::cold_bus_split(np, nf, share, probe);
        left = split.copies;
        observe = split.observe;
    } else {
        const uint64_t cap_bank_bytes = can_multi ? fetch_scratch_bank_bytes_ : avail_bank_bytes;
        const int measured = !pc
            ? core::policy::minimax_bus_count(np, nf, use_scratch, miss_bytes, cap_bank_bytes, bus_ms_per_mib_,
                                              cpu_ms_per_exp_[regime], can_multi, max_miss_blob,
                                              n_ord == np ? ord_rows : nullptr,
                                              n_ord == np ? ord_aligned_bytes : nullptr, cpu_avail)
            : -1;
        left = measured >= 0 ? measured : core::policy::adaptive_bus_count(np, nf, share);
        const bool ram_only_single = homes_.file == 0 && !pc;
        const double avg_mib = np > 0 ? ((double) miss_bytes / (double) np) / (1024.0 * 1024.0) : 0.0;
        const uint32_t probe_mask =
            core::policy::bus_probe_mask(obs, share, bus_ms_per_mib_, cpu_ms_per_exp_[regime], ram_only_single);
        const bool skip_probe =
            core::policy::skip_bus_probe(obs, avg_mib, bus_ms_per_mib_, cpu_ms_per_exp_[regime], ram_only_single);
        if (cpu_avail && nf == 0 && np >= 2 && left >= np && !skip_probe &&
            (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & probe_mask) == 0)
            left = np - 1;
        else if (left == 0 && np >= 1 && (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 255u) == 0)
            left = 1;
    }
    const double link0 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link0 : 1.0;
    const double link1 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link1 : 1.0;
    int far = pc ? std::min(core::policy::adaptive_peer_bus_count(left, link0, link1), pc->scratch_free()) : 0;
    // With one card and read-ahead (CPU pool warming or speculative H2D prefetch), permanent slot claims
    // give a burst of hits in the last eight windows a short lead over stale counts.
    const uint64_t recent_span = (warm || have_pf) && !pc ? 8ull * (uint64_t) n_layers_ : 0;
    fetch_queue_recent_span_ = recent_span;
    int far_started = 0;
    struct FetchItem {
        int lk_idx = -1;
        int expert = -1;
        int32_t slot = -1;
        int event = -1;
        const uint8_t* orig_host = nullptr;
    };
    void* h2d_dst[kMaxK];
    const void* h2d_src[kMaxK];
    size_t h2d_bytes[kMaxK];
    FetchItem h2d_items[kMaxK];
    size_t n_h2d = 0;
    for (int idx = 0; idx < n_ord && left > 0; ++idx) {
        const int i = order[idx];
        const uint64_t e_bytes = blob_bytes_at(layer, lk.experts[i]);
        const bool admit = !use_scratch
                               ? true
                               : (single_miss_scratch ? (lk.again[i] && earns_fetch_slot(layer, lk, i))
                                                      : (!protect_lru || earns_fetch_slot(layer, lk, i)));
        if (far > 0 && pc->scratch_fits(e_bytes)) {
            --left;
            if (admit && (!warm || earns_fetch_slot(layer, lk, i))) {
                const int32_t slot = claim(layer, lk.experts[i], lk.host[i], copy_stream_, false, false, /*later=*/true);
                if (slot < 0 && !use_scratch) continue;
            }
            lk.peer[i] = pc->fetch(lk.experts[i], lk.host[i], e_bytes);
            if (!lk.peer[i]) continue;
            --far;
            ++far_started;
        } else {
            int32_t slot = -1;
            int ev = -1;
            const uint8_t* const orig_host = lk.host[i];
            if (admit)
                slot = claim(layer, lk.experts[i], orig_host, fetch_stream_, false, /*whole=*/true, /*later=*/false,
                             /*defer_copy=*/true, &ev, recent_span);
            if (slot >= 0) {
                --left;
                const uint8_t* dst = slot_ptr(slot);
                h2d_dst[n_h2d] = const_cast<uint8_t*>(dst);
                h2d_src[n_h2d] = orig_host;
                h2d_bytes[n_h2d] = (size_t) e_bytes;
                h2d_items[n_h2d] = {i, lk.experts[i], slot, ev, orig_host};
                ++n_h2d;
                lk.dev[i] = dst;
                lk.host[i] = nullptr;
                ++started;
            } else if (use_scratch) {
                const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
                if (scratch_off + aligned > fetch_scratch_bank_bytes_) {
                    if (can_multi) {
                        for (int q = idx; q < n_ord && left > 0; ++q) {
                            const int qi = order[q];
                            const uint64_t qb = (blob_bytes_at(layer, lk.experts[qi]) + 255ull) & ~uint64_t(255u);
                            if (qb > fetch_scratch_bank_bytes_) continue;
                            fetch_queue_idx_[fetch_queue_n_++] = qi;
                            lk.fetch_queued[qi] = true;
                            --left;
                        }
                        break;
                    }
                    --left;
                    continue;
                }
                --left;
                uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
                h2d_dst[n_h2d] = dst;
                h2d_src[n_h2d] = orig_host;
                h2d_bytes[n_h2d] = (size_t) e_bytes;
                h2d_items[n_h2d] = {i, lk.experts[i], -1, -1, orig_host};
                ++n_h2d;
                scratch_off += aligned;
                lk.dev[i] = dst;
                lk.host[i] = nullptr;
                lk.scratch[i] = true;
                ++started;
            } else {
                --left;
                continue;
            }
        }
        lk.fetched[i] = true;
        add_counter(cpu_, -1);
        add_counter(fetched_, 1);
    }
    fetch_scratch_used_ = scratch_off > 0 || pf_hits > 0;
    bool h2d_active = false;
    if (n_h2d > 0) {
        size_t total_h2d_bytes = 0;
        int h2d_experts[kMaxK];
        for (size_t k = 0; k < n_h2d; ++k) {
            total_h2d_bytes += h2d_bytes[k];
            h2d_experts[k] = h2d_items[k].expert;
        }
        // When prefetched hits are already in flight on `fetch_stream_` (Wave 1), signal `fetch_wave_ev_[0]` right
        // before starting unpredicted misses (Waves 2..W) so GPU compute on prefetched hits overlaps subsequent H2D.
        const bool pf_wave1 = pf_hits > 0 && pipeline_waves && fetch_wave_ev_[0] != nullptr;
        const int wave_base = pf_wave1 ? 1 : 0;   // 0-indexed slot for first unpredicted wave
        const int max_plan_waves = kMaxFetchWaves - wave_base;
        assert(max_plan_waves >= 1);
        int w_sizes[kMaxFetchWaves] = {};
        const int n_h2d_waves =
            pipeline_waves ? core::policy::plan_fetch_waves((int) n_h2d, w_sizes, max_plan_waves)
                           : (w_sizes[0] = (int) n_h2d, 1);
        assert(n_h2d_waves >= 1 && wave_base + n_h2d_waves <= kMaxFetchWaves);
        size_t off = 0;
        for (int wi = 0; wi < n_h2d_waves; ++wi) {
            const uint8_t wid = (uint8_t) (wave_base + wi + 1);
            assert(wid >= 1 && wid <= kMaxFetchWaves);
            for (int j = 0; j < w_sizes[wi]; ++j) lk.fetch_wave[h2d_items[off + (size_t) j].lk_idx] = wid;
            off += (size_t) w_sizes[wi];
        }
        begin_fetch_h2d(bank);
        cudaError_t ce = cudaSuccess;
        if (pf_wave1) {
            ce = cudaEventRecord(fetch_wave_ev_[0], fetch_stream_);
            if (ce == cudaSuccess) {
                (void) cudaStreamQuery(fetch_stream_);
                fetch_wave_done_ev_[0] = fetch_wave_ev_[0];
                fetch_wave_progressive_[0] = 0;
            }
        }
        off = 0;
        for (int wi = 0; wi < n_h2d_waves && ce == cudaSuccess; ++wi) {
            const size_t cnt = (size_t) w_sizes[wi];
            ce = submit_progressive_wave(layer, h2d_dst + off, h2d_src + off, h2d_bytes + off, h2d_experts + off, cnt,
                                         wave_base + wi, progressive);
            off += cnt;
        }
        end_fetch_h2d(total_h2d_bytes, (int) n_h2d, ce, /*accumulate=*/false);
        if (ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier fetch layer %d copy: %s", layer, cudaGetErrorString(ce));
            (void) cudaStreamSynchronize(fetch_stream_);
            const size_t base = (size_t) layer * (size_t) n_expert_;
            for (size_t k = 0; k < n_h2d; ++k) {
                const FetchItem& it = h2d_items[k];
                lk.dev[it.lk_idx] = nullptr;
                lk.host[it.lk_idx] = it.orig_host;
                lk.fetched[it.lk_idx] = false;
                lk.fetch_wave[it.lk_idx] = 0;
                lk.scratch[it.lk_idx] = false;
                add_counter(cpu_, 1);
                add_counter(fetched_, -1);
                --started;
                if (it.slot >= 0) {
                    if (it.event >= 0) {
                        std::erase_if(pending_, [&](const Pending& p) {
                            return p.slot == it.slot && p.event == it.event;
                        });
                        free_events_.push_back(it.event);
                    }
                    owner_[(size_t) it.slot] = -1;
                    busy_[(size_t) it.slot] = 0;
                    inflight_[base + (size_t) it.expert] = 0;
                    vlru_dirty_ = true;
                    if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(it.slot)), 0,
                            (size_t) slot_cap(layer, it.slot), fetch_stream_); zero != cudaSuccess) {
                        basalt::log::error(s_.area.c_str(), "tier fetch rollback zero: %s", cudaGetErrorString(zero));
                        mark_tier_failed();
                    }
                }
            }
            for (int q = fetch_queue_pos_; q < fetch_queue_n_; ++q) lk.fetch_queued[fetch_queue_idx_[q]] = false;
            fetch_queue_n_ = fetch_queue_pos_ = 0;
            if (const cudaError_t drain = cudaStreamSynchronize(fetch_stream_); drain != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier fetch rollback sync: %s", cudaGetErrorString(drain));
                mark_tier_failed();
            }
            fetch_scratch_used_ = pf_hits > 0;
            for (int w = 0; w < kMaxFetchWaves; ++w) {
                fetch_wave_progressive_[w] = 0;
                fetch_wave_done_ev_[w] = nullptr;
            }
            if (pf_hits > 0) {
                fetch_waves_ = 1;
                fetch_active_ev_ = (bank >= 0 && bank < 2 && prefetch_ev_[bank]) ? prefetch_ev_[bank] : fetch_ev_;
                fetch_wave_done_ev_[0] = fetch_active_ev_;
            }
        } else {
            for (size_t k = 0; k < n_h2d; ++k) {
                const FetchItem& it = h2d_items[k];
                if (it.event < 0) continue;
                if (const cudaError_t re = cudaEventRecord(events_[(size_t) it.event], fetch_stream_);
                    re != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier fetch layer %d event: %s", layer, cudaGetErrorString(re));
                    const size_t base = (size_t) layer * (size_t) n_expert_;
                    std::erase_if(pending_, [&](const Pending& p) {
                        return p.slot == it.slot && p.event == it.event;
                    });
                    free_events_.push_back(it.event);
                    owner_[(size_t) it.slot] = -1;
                    busy_[(size_t) it.slot] = 0;
                    inflight_[base + (size_t) it.expert] = 0;
                    vlru_dirty_ = true;
                    lk.dev[it.lk_idx] = nullptr;
                    lk.host[it.lk_idx] = it.orig_host;
                    lk.fetched[it.lk_idx] = false;
                    lk.fetch_wave[it.lk_idx] = 0;
                    add_counter(cpu_, 1);
                    add_counter(fetched_, -1);
                    --started;
                    mark_tier_failed();
                }
            }
            if (started > 0) {
                int max_w = pf_hits > 0 ? 1 : 0;
                for (size_t k = 0; k < n_h2d; ++k) {
                    const uint8_t w = lk.fetch_wave[h2d_items[k].lk_idx];
                    if (w > 0) {
                        h2d_active = true;
                        max_w = std::max(max_w, (int) w);
                    }
                }
                assert(max_w >= 1 && max_w <= kMaxFetchWaves);
                fetch_waves_ = max_w;
            } else {
                fetch_waves_ = 0;
                for (int w = 0; w < kMaxFetchWaves; ++w) {
                    fetch_wave_progressive_[w] = 0;
                    fetch_wave_done_ev_[w] = nullptr;
                }
                if (fetch_queue_pos_ < fetch_queue_n_) {
                    for (int q = fetch_queue_pos_; q < fetch_queue_n_; ++q) lk.fetch_queued[fetch_queue_idx_[q]] = false;
                    fetch_queue_pos_ = fetch_queue_n_ = 0;
                }
            }
        }
    } else if (pf_hits > 0) {
        fetch_waves_ = 1;
        fetch_active_ev_ = (bank >= 0 && bank < 2 && prefetch_ev_[bank]) ? prefetch_ev_[bank] : fetch_ev_;
        fetch_wave_done_ev_[0] = fetch_active_ev_;
    }
    if (started > 0 && (h2d_active || pf_hits == 0)) {
        cudaEventRecord(fetch_ev_, fetch_stream_);
        fetch_active_ev_ = fetch_ev_;
        (void) cudaStreamQuery(fetch_stream_);   // submit the copies now: the driver can hold queued work until a query
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);   // keep background promotions behind this layer's critical-path fetch
        if (core::PeerExperts* p = peer_for(layer)) p->copies_after(fetch_ev_);
    }
    if (observe && (started > 0 || far_started > 0)) {
        fetch_main_ = started > 0;
        fetch_peer_ = far_started > 0 ? pc : nullptr;
        fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
    }
    if (const int fixed = lk.enforce_peer_disjoint(); fixed > 0)
        basalt::log::warn(s_.area.c_str(), "tier fetch layer %d repaired %d peer-disjoint violation(s)", layer, fixed);
    return started;
}

int ExpertTier::fetch_next_chunk(int layer, Lookup& lk, bool pipeline_waves, std::string* err, bool progressive) {
    fetch_scratch_used_ = false;
    fetch_waves_ = 0;
    for (int w = 0; w < kMaxFetchWaves; ++w) {
        fetch_wave_progressive_[w] = 0;
        fetch_wave_done_ev_[w] = nullptr;
    }
    fetch_active_ev_ = nullptr;
    for (int i = 0; i < lk.k; ++i) lk.fetch_wave[i] = 0;
    if (fetch_queue_pos_ >= fetch_queue_n_) return 0;
    const auto abort_queue = [&](const std::string& msg) {
        for (int q = fetch_queue_pos_; q < fetch_queue_n_; ++q) lk.fetch_queued[fetch_queue_idx_[q]] = false;
        fetch_queue_pos_ = fetch_queue_n_ = 0;
        fetch_scratch_used_ = false;
        mark_tier_failed();
        if (err) *err = msg;
        return -1;
    };
    if (layer != fetch_queue_layer_)
        return abort_queue(s_.name + ": tier fetch chunk called for mismatched layer " + std::to_string(layer));
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0;
    if (!use_scratch) return abort_queue(s_.name + ": tier fetch scratch unavailable with queued misses");
    struct FetchItem {
        int lk_idx = -1;
        int expert = -1;
        int32_t slot = -1;
        int event = -1;
        const uint8_t* orig_host = nullptr;
    };
    void* h2d_dst[kMaxK];
    const void* h2d_src[kMaxK];
    size_t h2d_bytes[kMaxK];
    FetchItem h2d_items[kMaxK];
    size_t n_h2d = 0;
    int started = 0;
    const int bank = fetch_scratch_bank_;
    if (bank >= 0 && bank < 2) {
        prefetch_[bank].layer = -1;
        prefetch_[bank].count = 0;
        prefetch_[bank].used_bytes = 0;
    }
    uint64_t scratch_off = 0;
    while (fetch_queue_pos_ < fetch_queue_n_) {
        const int i = fetch_queue_idx_[fetch_queue_pos_];
        const uint64_t e_bytes = blob_bytes_at(layer, lk.experts[i]);
        const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
        const uint8_t* const orig_host = lk.host[i];
        const bool admit = fetch_queue_single_miss_ ? (lk.again[i] && earns_fetch_slot(layer, lk, i))
                                                    : (!fetch_queue_protect_lru_ || earns_fetch_slot(layer, lk, i));
        int32_t slot = -1;
        int ev = -1;
        if (admit)
            slot = claim(layer, lk.experts[i], orig_host, fetch_stream_, false, /*whole=*/true, /*later=*/false,
                         /*defer_copy=*/true, &ev, fetch_queue_recent_span_);
        if (slot >= 0) {
            const uint8_t* dst = slot_ptr(slot);
            h2d_dst[n_h2d] = const_cast<uint8_t*>(dst);
            h2d_src[n_h2d] = orig_host;
            h2d_bytes[n_h2d] = (size_t) e_bytes;
            h2d_items[n_h2d] = {i, lk.experts[i], slot, ev, orig_host};
            ++n_h2d;
            lk.dev[i] = dst;
            lk.host[i] = nullptr;
            lk.fetched[i] = true;
            lk.fetch_queued[i] = false;
            ++started;
            ++fetch_queue_pos_;
            add_counter(cpu_, -1);
            add_counter(fetched_, 1);
            continue;
        }
        if (scratch_off + aligned > fetch_scratch_bank_bytes_) {
            if (started > 0) break;
            return abort_queue(s_.name + ": queued expert blob exceeds fetch scratch bank capacity");
        }
        uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
        h2d_dst[n_h2d] = dst;
        h2d_src[n_h2d] = orig_host;
        h2d_bytes[n_h2d] = (size_t) e_bytes;
        h2d_items[n_h2d] = {i, lk.experts[i], -1, -1, orig_host};
        ++n_h2d;
        scratch_off += aligned;
        lk.dev[i] = dst;
        lk.host[i] = nullptr;
        lk.fetched[i] = true;
        lk.fetch_queued[i] = false;
        lk.scratch[i] = true;
        ++started;
        ++fetch_queue_pos_;
        add_counter(cpu_, -1);
        add_counter(fetched_, 1);
    }
    fetch_scratch_used_ = scratch_off > 0;
    if (n_h2d == 0) return 0;
    const auto rollback_chunk = [&](const std::string& msg) {
        fetch_waves_ = 0;
        for (int w = 0; w < kMaxFetchWaves; ++w) {
            fetch_wave_progressive_[w] = 0;
            fetch_wave_done_ev_[w] = nullptr;
        }
        (void) cudaStreamSynchronize(fetch_stream_);
        const size_t base = (size_t) layer * (size_t) n_expert_;
        for (size_t k = 0; k < n_h2d; ++k) {
            const FetchItem& it = h2d_items[k];
            lk.dev[it.lk_idx] = nullptr;
            lk.host[it.lk_idx] = it.orig_host;
            lk.fetched[it.lk_idx] = false;
            lk.fetch_wave[it.lk_idx] = 0;
            lk.scratch[it.lk_idx] = false;
            add_counter(cpu_, 1);
            add_counter(fetched_, -1);
            if (it.slot >= 0) {
                if (it.event >= 0) {
                    std::erase_if(pending_, [&](const Pending& p) {
                        return p.slot == it.slot && p.event == it.event;
                    });
                    free_events_.push_back(it.event);
                }
                owner_[(size_t) it.slot] = -1;
                busy_[(size_t) it.slot] = 0;
                inflight_[base + (size_t) it.expert] = 0;
                vlru_dirty_ = true;
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(it.slot)), 0,
                        (size_t) slot_cap(layer, it.slot), fetch_stream_); zero != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier fetch chunk rollback zero: %s", cudaGetErrorString(zero));
                }
            }
        }
        (void) cudaStreamSynchronize(fetch_stream_);
        return abort_queue(msg);
    };
    size_t total_h2d_bytes = 0;
    int h2d_experts[kMaxK];
    for (size_t k = 0; k < n_h2d; ++k) {
        total_h2d_bytes += h2d_bytes[k];
        h2d_experts[k] = h2d_items[k].expert;
    }
    int w_sizes[kMaxFetchWaves] = {};
    const int n_h2d_waves =
        pipeline_waves ? core::policy::plan_fetch_waves((int) n_h2d, w_sizes, kMaxFetchWaves)
                       : (w_sizes[0] = (int) n_h2d, 1);
    assert(n_h2d_waves >= 1 && n_h2d_waves <= kMaxFetchWaves);
    size_t off = 0;
    for (int wi = 0; wi < n_h2d_waves; ++wi) {
        const uint8_t wid = (uint8_t) (wi + 1);
        assert(wid >= 1 && wid <= kMaxFetchWaves);
        for (int j = 0; j < w_sizes[wi]; ++j) lk.fetch_wave[h2d_items[off + (size_t) j].lk_idx] = wid;
        off += (size_t) w_sizes[wi];
    }
    begin_fetch_h2d(bank);
    cudaError_t ce = cudaSuccess;
    off = 0;
    for (int wi = 0; wi < n_h2d_waves && ce == cudaSuccess; ++wi) {
        const size_t cnt = (size_t) w_sizes[wi];
        ce = submit_progressive_wave(layer, h2d_dst + off, h2d_src + off, h2d_bytes + off, h2d_experts + off, cnt, wi,
                                     progressive);
        off += cnt;
    }
    end_fetch_h2d(total_h2d_bytes, (int) n_h2d, ce, /*accumulate=*/true);
    if (ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier fetch chunk layer %d copy: %s", layer, cudaGetErrorString(ce));
        return rollback_chunk(s_.name + ": tier fetch chunk copy failed: " + cudaGetErrorString(ce));
    }
    for (size_t k = 0; k < n_h2d; ++k) {
        const FetchItem& it = h2d_items[k];
        if (it.event < 0) continue;
        if (const cudaError_t re = cudaEventRecord(events_[(size_t) it.event], fetch_stream_); re != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier fetch chunk layer %d event: %s", layer, cudaGetErrorString(re));
            return rollback_chunk(s_.name + ": tier fetch chunk event failed: " + cudaGetErrorString(re));
        }
    }
    if (started > 0) {
        assert(n_h2d_waves >= 1 && n_h2d_waves <= kMaxFetchWaves);
        fetch_waves_ = n_h2d_waves;
        cudaEventRecord(fetch_ev_, fetch_stream_);
        fetch_active_ev_ = fetch_ev_;
        (void) cudaStreamQuery(fetch_stream_);
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);
    }
    return started;
}

void ExpertTier::await_fetch(cudaStream_t main) {
    cudaStreamWaitEvent(main, fetch_active_ev_ ? fetch_active_ev_ : fetch_ev_, 0);
}

void ExpertTier::await_fetch_wave(cudaStream_t main, int wave) {
    if (wave >= 1 && wave <= fetch_waves_ && fetch_wave_done_ev_[wave - 1]) {
        cudaStreamWaitEvent(main, fetch_wave_done_ev_[wave - 1], 0);
        return;
    }
    await_fetch(main);
}

void ExpertTier::await_fetch_wave_gu(cudaStream_t main, int wave) {
    if (wave >= 1 && wave <= fetch_waves_ && fetch_wave_progressive_[wave - 1] && fetch_wave_gu_ev_[wave - 1]) {
        cudaStreamWaitEvent(main, fetch_wave_gu_ev_[wave - 1], 0);
        return;
    }
    await_fetch_wave(main, wave);
}

void ExpertTier::release_fetch(cudaStream_t main) {
    if (!fetch_scratch_used_ || fetch_scratch_banks_ <= 0) return;
    const int bank = fetch_scratch_bank_;
    fetch_scratch_used_ = false;
    if (fetch_done_ev_[bank])
        fetch_scratch_released_[bank] = cudaEventRecord(fetch_done_ev_[bank], main) == cudaSuccess;
    if (fetch_scratch_banks_ > 1) fetch_scratch_bank_ ^= 1;
}

void ExpertTier::promote(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    const bool compact_layer = !ram_compact_.empty() && ram_compact_[(size_t) layer];
    const uint64_t recent_span =
        (fetch_had_prefetch_ && fetch_queue_layer_ == layer && peers_.empty()) ? 8ull * (uint64_t) n_layers_ : 0;
    for (int i = 0; i < lk.k; ++i) {
        const bool from_scratch = lk.scratch[i];
        if ((!from_scratch && (lk.dev[i] || lk.peer[i] || lk.fetched[i])) || lk.dropped[i] || !pinned(layer, lk.experts[i])) continue;   // pinned sources only
        const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) lk.experts[i];
        if (inflight_[idx] != 0) continue;
        // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
        if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[idx]) : !lk.again[i]) continue;
        if (s_.admit_margin > 0 && !looks_.empty()) {   // only an expert looked up enough more than its victim
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            uint64_t max_out_bytes = 0;
            if (homes_.main > 0 && compact_layer && has_ram_spare(layer)) {
                const int32_t in_place = ram_idx_[idx];
                if (in_place >= 0)
                    max_out_bytes = std::min(ram_place_cap(layer, in_place), max_ram_spare_cap(layer));
            }
            const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need, max_out_bytes);
            if (vs < 0 || best == tick_) {
                // Keep peer promotions reachable when the main card has no evictable slot; without peers nothing can claim.
                if (peers_.empty()) continue;
            } else {
                const int32_t vo = owner_[(size_t) vs];
                const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
                if ((int) looks_[idx] < lv + s_.admit_margin) continue;
            }
        }
        const uint8_t* const src = lk.host[i] ? lk.host[i] : ram_ptr(layer, lk.experts[i]);
        if (!move_to_peer(layer, lk.experts[i], src))
            claim(layer, lk.experts[i], src, copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true,
                  /*defer_copy=*/false, /*out_event=*/nullptr, recent_span);
    }
}

}  // namespace basalt::core
