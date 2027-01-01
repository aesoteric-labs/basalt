// src/core/expert_tier_ram.cpp - the routed-expert tiers' RAM copies and route tables, the slot classes of a layer and
// the seeding of the base slots.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/profile_learning.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/dma_batch.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    uint64_t max_blob = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) max_blob = std::max<uint64_t>(max_blob, e.blob_bytes);
    cover_ = homes_.ram;
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    spare_.assign((size_t) n_layers_, -1);
    ram_spares_.assign((size_t) n_layers_, {});
    vlru_dirty_ = true;
    last_miss_.assign((size_t) n_layers_ * n_expert_, 0);
    std::vector<int32_t> device_home;   // [layer * n_expert + e] the slot of a home on either card, or -1
    if (homes_.main > 0 || homes_.peer > 0) device_home.assign((size_t) n_layers_ * n_expert_, -1);
    if (!peers_.empty()) {   // peer_owner_ keeps the global slot l * homes_.peer + n; each card numbers its own from 0
        peer_owner_.assign((size_t) n_layers_ * homes_.peer, -1);
        for (size_t c = 0; c < peers_.size(); ++c) {
            std::vector<int64_t> sizes;
            for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
                const int lead = homes_.main > 0 ? homes_.main : std::min((int) base_n(l), homes_.ram);
                for (int s = 0; s < homes_.peer; ++s) {
                    const int64_t sz = (peer_compact_ && has_per_expert(l))
                                           ? (int64_t) blob_bytes_at(l, ranked(l, lead + s))
                                           : (int64_t) s_.layers[(size_t) l].blob_bytes;
                    sizes.push_back(sz);
                }
            }
            if (!peers_[c]->open_slots(sizes, err)) return false;
            // scratch slots for the misses the card fetches over its own link, in what its homes leave above its reserve
            const uint64_t prefill_keep = c < peer_init_room_.size() ? peer_prefill_keep(peer_init_room_[c]) : 0;
            const uint64_t keep = ((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + prefill_keep;
            uint64_t room = peers_[c]->room();
            if (c < s_.peer_max_bytes.size() && c < peer_init_room_.size()) {
                const uint64_t used = (uint64_t) peers_[c]->cache().mapped_bytes();
                const uint64_t budget_left = peer_init_room_[c] > used ? peer_init_room_[c] - used : 0;
                room = std::min(room, budget_left);
            }
            const uint64_t slot = (max_blob + 255) / 256 * 256;
            const int n = room > keep ? (int) std::min<uint64_t>(core::policy::kPeerFetchSlots, (room - keep) / slot) : 0;
            std::string se;
            if (n > 0 && !peers_[c]->open_scratch(n, max_blob, se))
                basalt::log::warn(s_.area.c_str(), "second card GPU %d fetches no misses over its link: %s",
                                  peers_[c]->device(), se.c_str());
        }
    }
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<int> held;
        int n_main = 0, n_peer = 0;
        for (int r = 0; r < n_expert_; ++r) {
            const int e = ranked(l, r);
            const size_t idx = (size_t) l * n_expert_ + e;
            switch (core::policy::place_of_rank(homes_, homes_.main > 0 ? 0 : (int) base_n(l), r)) {
                case core::policy::Place::Main: {
                    int32_t slot = -1;
                    if (base_cap_.empty()) {
                        slot = (int32_t) (base_lo_[(size_t) l] + n_main++);
                    } else {
                        const uint64_t need = blob_bytes_at(l, e);
                        uint64_t best_cap = ~0ull;
                        const int64_t lo = base_lo_[(size_t) l], hi = lo + base_n(l);
                        for (int64_t s = lo; s < hi; ++s) {
                            if (owner_[(size_t) s] >= 0) continue;
                            const uint64_t cap = slot_cap(l, (int32_t) s);
                            if (cap >= need && cap < best_cap) {
                                best_cap = cap;
                                slot = (int32_t) s;
                            }
                        }
                        if (slot < 0) {
                            err = s_.name + ": no main-card slot fits expert " + std::to_string(e) + " in layer " +
                                  std::to_string(l);
                            return false;
                        }
                        ++n_main;
                    }
                    res_[idx] = slot;
                    owner_[(size_t) slot] = e;
                    device_home[idx] = slot;
                    break;
                }
                case core::policy::Place::Peer: {
                    const int32_t slot = (int32_t) ((int64_t) l * homes_.peer + n_peer);   // global
                    const int32_t local = core::policy::local_slot(blocks_, homes_.peer, l, n_peer++);
                    peer_for(l)->admit(l, e, local);
                    peer_owner_[(size_t) slot] = e;
                    device_home[idx] = local;   // the load sink finds the card from the layer
                    break;
                }
                case core::policy::Place::Ram: held.push_back(e); break;
                case core::policy::Place::File: break;
            }
        }
        std::sort(held.begin(), held.end());
        for (size_t i = 0; i < held.size(); ++i) ram_idx_[(size_t) l * n_expert_ + held[i]] = (int32_t) i;
    }
    if (cover_ <= 0 && device_home.empty()) return true;
    ram_compact_.assign((size_t) n_layers_, 0);
    ram_compact_span_.assign((size_t) n_layers_, 0);
    ram_place_off_.assign((size_t) n_layers_, {});
    ram_place_cap_.assign((size_t) n_layers_, {});
    if (cover_ > 0) {
        for (int l = 0; l < n_layers_; ++l) {
            // When all RAM-homed experts of a v8 layer stay pinned in RAM with zero file spill,
            // pack them contiguously at their exact sizes; when ram_compact_spare_ is active
            // (homes_.main > 0 and host RAM has room), append one max-blob swap spare per layer
            // so base_ VRAM homes can swap dynamically with RAM homes without expanding to uniform stride.
            if (has_per_expert(l) && homes_.file == 0) {
                ram_compact_[(size_t) l] = 1;
                std::vector<uint64_t> spare_caps;
                if (ram_compact_spares_per_class_) {
                    for (int e = 0; e < n_expert_; ++e) spare_caps.push_back(blob_bytes_at(l, e));
                    std::sort(spare_caps.begin(), spare_caps.end());
                    spare_caps.erase(std::unique(spare_caps.begin(), spare_caps.end()), spare_caps.end());
                } else if (ram_compact_spare_) {
                    spare_caps.push_back(s_.layers[(size_t) l].blob_bytes);
                }
                const size_t n_places = (size_t) cover_ + spare_caps.size();
                auto& offs = ram_place_off_[(size_t) l];
                auto& caps = ram_place_cap_[(size_t) l];
                offs.assign(n_places, 0);
                caps.assign(n_places, 0);
                uint64_t off = 0;
                for (int e = 0; e < n_expert_; ++e) {
                    const int32_t r = ram_idx_[(size_t) l * n_expert_ + (size_t) e];
                    if (r >= 0) {
                        const uint64_t sz = blob_bytes_at(l, e);
                        offs[(size_t) r] = off;
                        caps[(size_t) r] = sz;
                        off += sz;
                    }
                }
                for (size_t k = 0; k < spare_caps.size(); ++k) {
                    const int32_t sp = (int32_t) ((size_t) cover_ + k);
                    offs[(size_t) sp] = off;
                    caps[(size_t) sp] = spare_caps[k];
                    off += spare_caps[k];
                    ram_spares_[(size_t) l].push_back(sp);
                }
                spare_[(size_t) l] = ram_spares_[(size_t) l].empty() ? -1 : ram_spares_[(size_t) l].back();
                ram_compact_span_[(size_t) l] = off;
            } else {
                spare_[(size_t) l] = cover_;   // one more RAM place per layer takes the experts on the move
                ram_spares_[(size_t) l].push_back(cover_);
            }
        }
    }
    ram_t0_ = std::chrono::steady_clock::now();
    ram_queued_ = true;
    // the layout: one span per layer, each with its swap spare (or exact compact bytes when ram_compact_[l])
    ram_allocations_.resize((size_t) n_layers_);
    uint64_t ram_total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        const uint64_t span = ram_compact_[(size_t) l]
                                  ? ram_compact_span_[(size_t) l]
                                  : s_.layers[(size_t) l].blob_bytes * (uint64_t) (cover_ + 1);
        ram_total += core::ram_padded(span);
    }
    const bool huge = !core::pin_reaches_cma(ram_total);   // (see pin_reaches_cma)
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        if (cover_ <= 0) continue;
        const uint64_t span = ram_compact_[(size_t) l] ? ram_compact_span_[(size_t) l] : el.blob_bytes * (uint64_t) (cover_ + 1);
        if (!ram_allocations_[(size_t) l].allocate(span, true, huge)) {
            err = s_.name + ": cannot allocate the RAM expert tier";
            return false;
        }
        ram_[(size_t) l] = ram_allocations_[(size_t) l].data();
    }
    // every expert's blob: into its RAM place, and onto the card that is its home, in the start's pass (the file's
    // share is not read)
    const int experts_file = plan.file_fd(s_.fd);
    int main_device = 0;
    if (cudaGetDevice(&main_device) != cudaSuccess) main_device = 0;
    for (int l = 0; l < n_layers_; ++l) {
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * n_expert_ + (size_t) e;
            core::LoadItem it;
            it.file = experts_file;
            it.off = blob_off_at(l, e);
            it.bytes = blob_bytes_at(l, e);
            if (ram_idx_[idx] >= 0) {
                it.host = ram_ptr(l, e);
                plan.add(it);
                it.host = nullptr;
            }
            if (!device_home.empty() && device_home[idx] >= 0) {
                const int32_t home = device_home[idx];
                if (res_[idx] >= 0) {
                    it.dev = const_cast<uint8_t*>(slot_ptr(home));
                    it.device = main_device;
                } else {
                    it.dev = peer_for(l)->slot_ptr(home);
                    it.device = peer_for(l)->device();
                }
                plan.add(it);
            }
        }
    }
    return true;
}

bool ExpertTier::attach(std::string& err) {
    if (!land_ram(err)) return false;
    if (homes_.main == 0 && !seed_copies(0, /*base_shares=*/true)) {
        err = s_.name + ": failed to seed the VRAM expert tier";
        return false;
    }
    promoted_ = 0;
    if (!plan_ext(err) || !open_route(err)) return false;   // after the RAM tier is pinned: its registration takes VRAM too
    open_fetch_scratch();
    return true;
}

uint64_t ExpertTier::fetch_scratch_ext_reserve_bytes() const {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || homes_.ram <= 0) return 0;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * fetch_scratch_max_blob_) & ~uint64_t(255u);
    return core::policy::fetch_scratch_ext_reserve(want_bank, fetch_scratch_max_blob_);
}

// Non-evicting flat byte-packed PCIe fetch scratch, allocated from headroom left free AFTER base/ext VRAM slots are
// placed. Before the first prompt loads prefill/cuBLAS modules, keeps free_floor_ + 192 MiB untouched; after decode
// starts (modules already resident), keeps free_floor_ + 64 MiB. Any enlargement above the baseline bank ceiling sizes
// strictly from surplus above effective_reserve() + (after_reclaim ? 0 : modules_), preserving prompt workspace and module room.
void ExpertTier::open_fetch_scratch(bool after_reclaim) {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || fetch_scratch_ != nullptr) return;
    // fetch_impl() only stages pinned RAM misses; skip the scratch arena when no experts live in RAM.
    if (homes_.ram <= 0) return;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return;
    const uint64_t headroom = after_reclaim ? (64ull << 20) : (192ull << 20);
    // Preserve VRAM earmarked for planned extension slots when called before grow_start() (e.g. inside reclaim()).
    const uint64_t ext_reserve =
        (ext_per_layer_ == 0 && ext_n_ > 0)
            ? (any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_)
            : (ext_partial_lend() && ext_.mapped_bytes() < ext_.full_mapped_bytes()
                   ? (uint64_t) (ext_.full_mapped_bytes() - ext_.mapped_bytes())
                   : 0);
    uint64_t reserve_room = effective_reserve() + (after_reclaim ? 0 : modules_);
    if (!after_reclaim && cap_per_layer_ >= 0 && copies_room_ > 0)
        reserve_room = std::max<uint64_t>(reserve_room, copies_room_ + (256ull << 20));
    const uint64_t max_blob = fetch_scratch_max_blob_;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * max_blob) & ~uint64_t(255u);
    const core::policy::FetchScratchPlan plan = core::policy::plan_fetch_scratch_budgeted(
        free_b, free_floor_, headroom, ext_reserve, reserve_room, want_bank, max_blob, s_.admit_uses == 0);
    if (plan.banks <= 0 || plan.bank_bytes == 0) return;
    const int banks = plan.banks;
    const uint64_t bank_bytes = plan.bank_bytes;
    const size_t total_alloc = (size_t) banks * (size_t) bank_bytes;
    bool ev_ok = true;
    for (int i = 0; i < banks; ++i)
        if (cudaEventCreateWithFlags(&fetch_done_ev_[i], cudaEventDisableTiming) != cudaSuccess) ev_ok = false;
    if (ev_ok && cudaMalloc(&fetch_scratch_, total_alloc) == cudaSuccess) {
        fetch_scratch_banks_ = banks;
        fetch_scratch_bank_bytes_ = bank_bytes;
        fetch_scratch_bank_ = 0;
        fetch_scratch_used_ = false;
        fetch_scratch_released_[0] = fetch_scratch_released_[1] = false;
        basalt::log::info(s_.area.c_str(), "PCIe fetch scratch: %d x %.0f MiB (%.0f MiB total)", banks,
                          (double) bank_bytes / 1048576.0, (double) total_alloc / 1048576.0);
    } else {
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (fetch_done_ev_[i]) {
                cudaEventDestroy(fetch_done_ev_[i]);
                fetch_done_ev_[i] = nullptr;
            }
        }
        fetch_scratch_ = nullptr;
        fetch_scratch_banks_ = 0;
        fetch_scratch_bank_bytes_ = 0;
    }
}

void ExpertTier::close_fetch_scratch() {
    clear_prefetch();
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (int i = 0; i < 2; ++i) {
        if (fetch_done_ev_[i]) {
            if (fetch_scratch_released_[i]) cudaEventSynchronize(fetch_done_ev_[i]);
            cudaEventDestroy(fetch_done_ev_[i]);
            fetch_done_ev_[i] = nullptr;
        }
        fetch_scratch_released_[i] = false;
    }
    if (fetch_scratch_) {
        cudaFree(fetch_scratch_);
        fetch_scratch_ = nullptr;
    }
    fetch_scratch_banks_ = 0;
    fetch_scratch_bank_bytes_ = 0;
    fetch_scratch_bank_ = 0;
    fetch_scratch_used_ = false;
}

void ExpertTier::harvest_fetch_timing() {
    if (!fetch_timing_pending_ || !fetch_t0_ || !fetch_t1_) return;
    const cudaError_t q = cudaEventQuery(fetch_t1_);
    if (q == cudaErrorNotReady) return;
    fetch_timing_pending_ = false;
    if (q != cudaSuccess) return;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, fetch_t0_, fetch_t1_) == cudaSuccess && ms > 0.0f && fetch_timing_bytes_ > 0) {
        const double mib = (double) fetch_timing_bytes_ / (1024.0 * 1024.0);
        bus_ms_per_mib_ = core::policy::update_ema(bus_ms_per_mib_, (double) ms / mib);
    }
}

void ExpertTier::begin_fetch_h2d(int bank) {
    cudaEvent_t active_ev = fetch_active_ev_ ? fetch_active_ev_ : fetch_ev_;
    const bool stream_busy = active_ev && cudaEventQuery(active_ev) == cudaErrorNotReady;
    const bool bank_busy = fetch_scratch_used_ && fetch_scratch_released_[bank] &&
                           cudaEventQuery(fetch_done_ev_[bank]) == cudaErrorNotReady;
    fetch_had_backlog_ = stream_busy || bank_busy;
    if (fetch_scratch_used_ && fetch_scratch_released_[bank]) {
        cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
        fetch_scratch_released_[bank] = false;
    }
    harvest_fetch_timing();
    fetch_t0_ok_ = !fetch_timing_pending_ && fetch_t0_ && fetch_t1_ &&
                   cudaEventRecord(fetch_t0_, fetch_stream_) == cudaSuccess;
}

void ExpertTier::end_fetch_h2d(size_t bytes, int count, cudaError_t ce, bool accumulate) {
    const bool t0_ok = fetch_t0_ok_;
    fetch_t0_ok_ = false;
    if (accumulate) {
        if (ce == cudaSuccess) {
            fetch_main_bytes_ += bytes;
            fetch_main_count_ += count;
        }
    } else {
        fetch_main_bytes_ = ce == cudaSuccess ? bytes : 0;
        fetch_main_count_ = ce == cudaSuccess ? count : 0;
    }
    if (ce == cudaSuccess && t0_ok && !fetch_timing_pending_ && fetch_t0_ && fetch_t1_ && bytes > 0 &&
        cudaEventRecord(fetch_t1_, fetch_stream_) == cudaSuccess) {
        fetch_timing_bytes_ = bytes;
        fetch_timing_pending_ = true;
    }
}

void ExpertTier::note_cpu_start(int jobs, bool reading) {
    cpu_batch_jobs_ = reading ? 0 : jobs;
}

void ExpertTier::note_cpu_finish(bool had_cpu, double worker_ms) {
    const int jobs = cpu_batch_jobs_;
    cpu_batch_jobs_ = 0;
    const double cpu_ms = (had_cpu && jobs > 0 && worker_ms > 0.0) ? worker_ms : 0.0;
    const int reg = core::policy::bus_regime(window_tokens_.load(std::memory_order_relaxed));
    if (cpu_ms > 0.0)
        cpu_ms_per_exp_[reg] = core::policy::update_ema(cpu_ms_per_exp_[reg], cpu_ms / (double) jobs);
    harvest_fetch_timing();
    if (!fetch_active_.exchange(false, std::memory_order_acquire) || !had_cpu) return;
    cudaEvent_t active_ev = fetch_active_ev_ ? fetch_active_ev_ : fetch_ev_;
    const cudaError_t q = (fetch_main_ && active_ev) ? cudaEventQuery(active_ev) : cudaSuccess;   // never a sync: the bus may still be copying
    const bool peer_busy = fetch_peer_ && fetch_peer_->fetch_busy();
    if (q == cudaSuccess || q == cudaErrorNotReady) {
        // the CPU share just joined: either PCIe link still busy says the bus share was too big, both idle says it was small.
        // If fetch_ev_ is only not ready because prior all-bus layers already had work queued on fetch_stream_ or a scratch
        // bank had not been released yet, compare measured backlog-free H2D time against worker cpu_ms so pipelining never
        // drags bus_share_ downward on fast-PCIe hosts.
        bool bus_busy = (q == cudaErrorNotReady) || peer_busy;
        const float cur = bus_share_[reg].load(std::memory_order_relaxed);
        const float eq = (!fetch_peer_ && fetch_main_ && fetch_main_count_ > 0 && fetch_main_bytes_ > 0)
            ? core::policy::measured_bus_share(
                  ((double) fetch_main_bytes_ / (double) fetch_main_count_) / (1024.0 * 1024.0),
                  bus_ms_per_mib_, cpu_ms_per_exp_[reg])
            : -1.0f;
        if (eq > 0.0f) {
            bus_busy = cur > eq;
        } else if (q == cudaErrorNotReady && !fetch_peer_ && fetch_had_backlog_ && bus_ms_per_mib_ > 0.0 && cpu_ms > 0.0) {
            const double est_bus_ms = ((double) fetch_main_bytes_ / (1024.0 * 1024.0)) * bus_ms_per_mib_;
            bus_busy = est_bus_ms > cpu_ms;
        }
        const uint32_t obs = bus_obs_[reg].fetch_add(1, std::memory_order_relaxed);
        bus_share_[reg].store(core::policy::update_bus_share(cur, bus_busy, obs), std::memory_order_relaxed);
    }
}

bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e) != nullptr);
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) basalt::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) basalt::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (cudaMalloc((void**) &held_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    const size_t ne = (size_t) n_expert_;
    for (int l = 0; l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                const int32_t v = held(layer, e) ? 0 : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    cudaEventRecord(held_ev_, stream);
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    return t;
}

bool ExpertTier::ensure_dev_ptab() {
    if (dev_ptab_ != nullptr) return true;
    if (device_ < 0 || n_layers_ <= 0 || n_expert_ <= 0) return false;
    core::OnDevice here(device_);
    const size_t n = (size_t) n_layers_ * (size_t) n_expert_;
    if (cudaMalloc((void**) &dev_ptab_, n * sizeof(uint64_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &ptab_pin_, n * sizeof(uint64_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaMemset(dev_ptab_, 0, n * sizeof(uint64_t)) != cudaSuccess ||
        cudaEventCreateWithFlags(&ptab_ev_, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        if (ptab_ev_) { cudaEventDestroy(ptab_ev_); ptab_ev_ = nullptr; }
        if (dev_ptab_) { cudaFree(dev_ptab_); dev_ptab_ = nullptr; }
        if (ptab_pin_) { cudaFreeHost(ptab_pin_); ptab_pin_ = nullptr; }
        return false;
    }
    std::memset(ptab_pin_, 0, n * sizeof(uint64_t));
    ptab_pub_.assign(n, 0ull);
    layer_all_main_.assign((size_t) n_layers_, 0);
    ptab_ev_recorded_ = false;
    ptab_patch_ring_.reset_all();
    ptab_patch_scratch_.resize(kPtabPatchCap);
    // Optional mapped-memory patch ring: avoids blocking the compute stream behind copy_stream_ on the PCIe copy engine.
    // Falls back cleanly to cudaMemcpyAsync if mapped pinned allocation is unavailable on the current device.
    const size_t ring_bytes = (size_t) kPtabPatchSlots * (size_t) kPtabPatchCap * sizeof(PtabPatchEntry);
    bool patch_ok =
        cudaHostAlloc((void**) &ptab_patch_host_, ring_bytes, cudaHostAllocPortable | cudaHostAllocMapped) ==
            cudaSuccess &&
        cudaHostGetDevicePointer((void**) &ptab_patch_dev_, ptab_patch_host_, 0) == cudaSuccess;
    for (int s = 0; patch_ok && s < kPtabPatchSlots; ++s)
        patch_ok = cudaEventCreateWithFlags(&ptab_patch_ev_[s], cudaEventDisableTiming) == cudaSuccess;
    if (!patch_ok) {
        (void) cudaGetLastError();
        for (int s = 0; s < kPtabPatchSlots; ++s) {
            if (ptab_patch_ev_[s]) {
                cudaEventDestroy(ptab_patch_ev_[s]);
                ptab_patch_ev_[s] = nullptr;
            }
        }
        if (ptab_patch_host_) {
            cudaFreeHost(ptab_patch_host_);
            ptab_patch_host_ = nullptr;
        }
        ptab_patch_dev_ = nullptr;
    }
    return true;
}

void ExpertTier::reap_and_publish_dev_ptab(cudaStream_t stream) {
    if (dev_ptab_ == nullptr) return;
    finish_bulk();
    // Non-blockingly reap any completed promotions across all layers so newly landed experts become visible in
    // dev_ptab_ at the start of the window without stalling the host thread (including when file spill is open).
    if (!tier_failed_ && !pending_.empty()) {
        size_t keep = 0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const Pending p = pending_[i];
            const cudaError_t ce = cudaEventQuery(events_[(size_t) p.event]);
            if (ce == cudaSuccess) apply(p);
            else if (ce == cudaErrorNotReady) pending_[keep++] = p;
            else {
                basalt::log::error(s_.area.c_str(), "tier ptab reap layer %d query: %s", p.layer, cudaGetErrorString(ce));
                if (p.out >= 0) mark_tier_failed();
                else {
                    owner_[(size_t) p.slot] = -1;
                    busy_[(size_t) p.slot] = 0;
                    inflight_[(size_t) p.layer * (size_t) n_expert_ + (size_t) p.expert] = 0;
                    free_events_.push_back(p.event);
                }
            }
        }
        pending_.resize(keep);
    }
    const size_t ne = (size_t) n_expert_;
    const size_t n_total = (size_t) n_layers_ * ne;
    const auto live_ptr = [&](int layer, int e) -> uint64_t {
        if (tier_failed_) return 0ull;
        const int32_t s = res_[(size_t) layer * ne + (size_t) e];
        return s >= 0 ? (uint64_t) (uintptr_t) slot_ptr(s) : 0ull;
    };
    const auto reset_dev_ptab_after_err = [&]() {
        (void) cudaStreamSynchronize(stream);
        (void) cudaMemset(dev_ptab_, 0, n_total * sizeof(uint64_t));
        std::fill(ptab_pub_.begin(), ptab_pub_.end(), 0ull);
        std::fill(layer_all_main_.begin(), layer_all_main_.end(), (uint8_t) 0);
        ptab_ev_recorded_ = false;
        ptab_patch_ring_.reset_all();
    };
    const PtabDirtyScan scan = scan_ptab_dirty(
        n_total, [&](size_t idx) { return live_ptr((int) (idx / ne), (int) (idx % ne)); }, ptab_pub_.data(),
        ptab_patch_scratch_.data(), kPtabPatchCap);
    if (scan.count > 0 || scan.overflow) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing =
            cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone;
        if (!scan.overflow && ptab_patch_host_ != nullptr && ptab_patch_dev_ != nullptr && !capturing) {
            bool needs_query = false;
            const int slot = ptab_patch_ring_.acquire_slot(needs_query);
            if (needs_query) {
                const cudaError_t q = cudaEventQuery(ptab_patch_ev_[slot]);
                if (q == cudaErrorNotReady) (void) cudaEventSynchronize(ptab_patch_ev_[slot]);
                else if (q != cudaSuccess) (void) cudaGetLastError();
                ptab_patch_ring_.mark_released(slot);
            }
            PtabPatchEntry* dst_host = ptab_patch_host_ + (size_t) slot * (size_t) kPtabPatchCap;
            const PtabPatchEntry* dst_dev = ptab_patch_dev_ + (size_t) slot * (size_t) kPtabPatchCap;
            std::memcpy(dst_host, ptab_patch_scratch_.data(), (size_t) scan.count * sizeof(PtabPatchEntry));
            std::atomic_thread_fence(std::memory_order_release);
            const cudaError_t ce =
                static_cast<cudaError_t>(launch_ptab_patch(dev_ptab_, dst_dev, scan.count, (void*) stream));
            if (ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier ptab patch (%u entries): %s", scan.count,
                                   cudaGetErrorString(ce));
                reset_dev_ptab_after_err();
                return;
            }
            apply_ptab_dirty(ptab_pub_.data(), ptab_patch_scratch_.data(), scan.count);
            ptab_patch_ring_.commit_slot(slot, cudaEventRecord(ptab_patch_ev_[slot], stream) == cudaSuccess);
        } else {
            if (!capturing && ptab_ev_recorded_) {
                (void) cudaEventSynchronize(ptab_ev_);
                ptab_ev_recorded_ = false;
            }
            for (int l = 0; l < n_layers_;) {
                const auto fill_if_changed = [&](int layer) {
                    bool c = false;
                    uint64_t* pin = ptab_pin_ + (size_t) layer * ne;
                    uint64_t* pub = ptab_pub_.data() + (size_t) layer * ne;
                    for (int e = 0; e < n_expert_; ++e) {
                        const uint64_t v = live_ptr(layer, e);
                        c |= (v != pub[e]);
                        pin[e] = pub[e] = v;
                    }
                    return c;
                };
                if (!fill_if_changed(l)) { ++l; continue; }
                int hi = l + 1;
                while (hi < n_layers_ && fill_if_changed(hi)) ++hi;
                const cudaError_t ce = cudaMemcpyAsync(dev_ptab_ + (size_t) l * ne, ptab_pin_ + (size_t) l * ne,
                                                       (size_t) (hi - l) * ne * sizeof(uint64_t),
                                                       cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier ptab publish layer %d..%d: %s", l, hi - 1,
                                       cudaGetErrorString(ce));
                    reset_dev_ptab_after_err();
                    return;
                }
                l = hi + 1;
            }
            if (!capturing) ptab_ev_recorded_ = (cudaEventRecord(ptab_ev_, stream) == cudaSuccess);
        }
    }
    // Recompute per-layer all-on-main mask from the exact published snapshot.
    const bool bulk_clean = !tier_failed_ && bulk_pending_.empty() && d2d_pending_.empty() && !ext_zero_pending_;
    for (int l = 0; l < n_layers_; ++l) {
        bool all = bulk_clean;
        if (all) {
            const uint64_t* pub = ptab_pub_.data() + (size_t) l * ne;
            for (int e = 0; e < n_expert_; ++e) {
                if (pub[e] == 0ull) { all = false; break; }
            }
        }
        if (all) {
            for (const Pending& p : pending_)
                if (p.layer == l) { all = false; break; }
        }
        if (all) {
            for (const Queued& q : queue_)
                if (q.p.layer == l) { all = false; break; }
        }
        layer_all_main_[(size_t) l] = all ? 1 : 0;
    }
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        ram_pins_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
        if (host_pinned)
            basalt::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        int unpinned = 0;
        for (const core::RamPin& p : ram_pins_) unpinned += p.registered_bytes == 0;
        if (unpinned > 0)
            basalt::log::warn(s_.area.c_str(), "RAM expert tier: %d of %d layers not pinned, locked: %s", unpinned, n_layers_,
                              ram_pins_[(size_t) n_layers_ - 1].lock_note.c_str());
        // Pinned past what the driver backs, the runtime stops answering on every card, and returning the pages does not
        // bring it back: the start ends here rather than at the first request.
        std::vector<int> cards{-1};   // the main card is the current one
        for (const auto& p : peers_) cards.push_back(p->device());
        std::string dead;
        if (!core::devices_allocate(cards, dead)) {
            err = s_.name + ": the device cannot allocate after pinning the RAM tier (" + dead +
                  "); pin less with a smaller --resident-budget-gib";
            return false;
        }
    }
    // what the load left in the page cache goes
    platform::advise_dontneed(s_.fd, s_.range.offset, s_.range.size());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    uint64_t loaded_bytes = 0;
    for (int l = 0; l < n_layers_; ++l)
        loaded_bytes += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                            ? ram_compact_span_[(size_t) l]
                            : s_.layers[(size_t) l].blob_bytes * (uint64_t) cover_;
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) loaded_bytes / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

void ExpertTier::append_profile(std::vector<std::pair<int32_t, int32_t>>& pairs) const {
    if (profile_looks_.empty()) return;
    std::vector<int32_t> order((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        for (int r = 0; r < n_expert_; ++r) order[(size_t) r] = ranked(l, r);
        rank_by_lookups(order, profile_looks_.data() + (size_t) l * n_expert_,
                        [this, l](int e) { return blob_bytes_at(l, e); });
        for (int e : order) pairs.emplace_back(s_.profile_layer_lo + l, e);
    }
}

// The routing order from the profile file: per layer, the order its pairs come in.  A tier that owns a SLICE of the
// model's layers (ExpertTierSpec::profile_*, a gpu-mode split card) reads the full profile and keeps the ranking of
// its own layers - the same slice core::build_expert_rank applies in the CPU unit tests.
bool ExpertTier::load_rank(std::string& err) {
    const std::string& path = s_.expert_profile;
    if (path.empty()) return true;
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange{path, 0, bytes}, total_layers, n_expert_, pairs, slots, err)) return false;
    return core::build_expert_rank(pairs, total_layers, s_.profile_layer_lo, n_layers_, n_expert_, rank_, err);
}

uint64_t ExpertTier::slot_cap(int layer, int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot >= 0 && slot < nb) {
        if ((size_t) slot < base_cap_.size()) return base_cap_[(size_t) slot];
        return s_.layers[(size_t) layer].blob_bytes;
    }
    if (slot >= nb && (size_t) (slot - nb) < ext_cap_.size()) return ext_cap_[(size_t) (slot - nb)];
    return s_.layers[(size_t) layer].blob_bytes;
}

std::vector<int64_t> ExpertTier::base_counts_for(int64_t per_layer, bool allow_weighted) const {
    const bool weighted = allow_weighted && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_;
    return weighted ? core::policy::layer_slots(per_layer, s_.layer_weights, std::min<int64_t>(per_layer, s_.top_k), n_expert_)
                    : std::vector<int64_t>((size_t) n_layers_, per_layer);
}

void ExpertTier::plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    std::vector<uint64_t> szs;
    for (int e = 0; e < n_expert_; ++e) {
        const uint64_t b = (blob_bytes_at(layer, e) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(n_expert_, N);
    const int64_t K2 = std::min<int64_t>(n_expert_, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    // Walk largest-to-smallest capacity classes using cumulative upper tails (> szs[i - 1]) so Hall's condition holds
    // for both the top-N profile prefix and the top-100 density (with +1 slack, floor 2 on the largest class when
    // N < n_expert_ for domain shift).
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < n_expert_) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

bool ExpertTier::any_per_expert() const {
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l)) return true;
    return false;
}

int64_t ExpertTier::fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap,
                                     bool allow_weighted) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t kVmmHeadroom = 4ull << 20;
    const uint64_t room = free_b - (room_reserve + floor_b);
    const uint64_t avail_b = room > kVmmHeadroom ? room - kVmmHeadroom : 0;
    if (cap >= n_expert_ && tiered_base_bytes(n_expert_, allow_weighted) <= avail_b) return n_expert_;
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - 1);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_base_bytes(mid, allow_weighted) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ExpertTier::compact_home_bytes(int64_t per_layer) const {
    const int64_t N = std::clamp<int64_t>(per_layer, 0, n_expert_);
    uint64_t total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
        if (!has_per_expert(l)) {
            total += (uint64_t) N * max_b;
            continue;
        }
        for (int64_t r = 0; r < N; ++r) {
            const uint64_t b = (blob_bytes_at(l, ranked(l, (int) r)) + 255) / 256 * 256;
            total += b > 0 ? b : max_b;
        }
    }
    return total;
}

int64_t ExpertTier::fit_home_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t kVmmHeadroom = 4ull << 20;
    const uint64_t room = free_b - (room_reserve + floor_b);
    const uint64_t avail_b = room > kVmmHeadroom ? room - kVmmHeadroom : 0;
    if (cap >= n_expert_ && compact_home_bytes(n_expert_) <= avail_b) return n_expert_;
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - 1);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (compact_home_bytes(mid) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// The ext_ arena's classes mirror plan_layer_classes, but over the experts beyond the permanently pinned homes_.main:
// ext_ is the dynamic LRU cache for [rank_off, n_expert_), so its Hall condition counts only those ranks.
void ExpertTier::plan_ext_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    const int64_t rank_off = (homes_.main > 0 && homes_.file == 0) ? homes_.main : 0;
    const int64_t avail = std::max<int64_t>(0, n_expert_ - rank_off);
    std::vector<uint64_t> szs;
    for (int64_t r = rank_off; r < n_expert_; ++r) {
        const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(avail, N);
    const int64_t K2 = std::min<int64_t>(avail, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) (rank_off + r))) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < avail) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

uint64_t ExpertTier::tiered_ext_bytes(int64_t ext_per_layer) const {
    std::vector<SlotClass> cls;
    uint64_t total = core::ExpertCache::kReadPast;
    for (int l = 0; l < n_layers_; ++l) {
        plan_ext_classes(l, ext_per_layer, cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

int64_t ExpertTier::fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t avail_b = free_b - (room_reserve + floor_b);
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - per_layer_);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_ext_bytes(mid) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ExpertTier::tiered_base_bytes(int64_t per_layer, bool allow_weighted) const {
    const std::vector<int64_t> counts = base_counts_for(per_layer, allow_weighted);
    std::vector<SlotClass> cls;
    uint64_t total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        plan_layer_classes(l, counts[(size_t) l], cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

// The base arena's layout: per_layer slots in every layer, or, for copies with layer weights, the same total spread by them.
void ExpertTier::set_base(int64_t per_layer) {
    const std::vector<int64_t> n = base_counts_for(per_layer, homes_.main == 0);
    base_lo_.assign((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) base_lo_[(size_t) l + 1] = base_lo_[(size_t) l] + n[(size_t) l];
}

// Copies the most routed RAM tier experts the main card does not hold yet into `n` slots of each layer.
void ExpertTier::seed_copies_enqueue(int64_t n_each, bool base_shares) {
    if (!base_ready()) return;
    const bool sized = !base_cap_.empty() || !ext_cap_.empty();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t n = base_shares ? base_n(l) : n_each;
        for (int64_t r = 0, placed = 0; r < n_expert_ && placed < n; ++r) {
            const int e = ranked(l, (int) r);
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            if (!pinned(l, e) || res_[idx] >= 0 || inflight_[idx] != 0) continue;
            if (!bulk_place(l, e)) {
                if (sized) continue;
                break;
            }
            ++placed;
        }
    }
    flush_bulk();
}

bool ExpertTier::seed_copies(int64_t n_each, bool base_shares) {
    seed_copies_enqueue(n_each, base_shares);
    return finish_bulk();
}

}  // namespace basalt::core
