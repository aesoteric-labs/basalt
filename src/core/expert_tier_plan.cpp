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

void ExpertTier::shrink() {
    if (ext_per_layer_ == 0) return;
    settle();
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) recall(l, nb + ext_lo(l), ext_live_n(l));
    for (int64_t s = nb; s < (int64_t) owner_.size(); ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0) res_[(size_t) ((s - nb) / ext_per_layer_) * n_expert_ + o] = -1;
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ext_.close();
    ext_cap_.clear();
    ext_phys_.clear();
    ext_live_.clear();
    ext_per_layer_ = 0;
    refresh_home_snap();
    vlru_dirty_ = true;
}

void ExpertTier::lend_all() {
    shrink();
    if (homes_.main > 0) {
        close_fetch_scratch();
        return;
    }
    if (lent_per_layer_ > 0 || !cache_.valid()) return;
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
    refresh_home_snap();
    vlru_dirty_ = true;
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
    vlru_dirty_ = true;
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
    vlru_dirty_ = true;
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
    vlru_dirty_ = true;
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held, before_e;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], kept = std::min(keep[(size_t) l], live_n(l));
        // the layer's slots holding an expert, base then beside, the most recently used first
        held.clear();
        for (int64_t s = lo; s < lo + live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = nb + ext_lo(l); ext_per_layer_ && s < nb + ext_lo(l) + ext_live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        std::fill(hot.begin(), hot.end(), 0);
        before_e.clear();
        before_e.reserve(held.size());
        for (int32_t s : held) before_e.push_back(owner_[(size_t) s]);
        auto move_slot = [&](int32_t src, int32_t dst) {
            const int e = owner_[(size_t) src];
            if (owner_[(size_t) dst] >= 0) res_[base + owner_[(size_t) dst]] = -1;
            if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src),
                                                       blob_bytes_at(l, e), cudaMemcpyDeviceToDevice, copy_stream_);
                ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier keep copy: %s", cudaGetErrorString(ce));
                mark_tier_failed();
            }
            owner_[(size_t) dst] = e;
            res_[base + e] = dst;
            owner_[(size_t) src] = -1;
        };
        if (base_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            // the hot ones outside the kept slots move into kept slots that hold none of them
            int64_t d = lo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= lo && src < lo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                move_slot(src, (int32_t) d);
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
        // Record every expert not retained in the kept prefix (both displaced kept-prefix owners and dropped tails).
        if (recall_.empty()) recall_.resize((size_t) n_layers_);
        std::vector<int32_t>& r = recall_[(size_t) l];
        for (int32_t e : before_e)
            if (e >= 0 && !hot[(size_t) e] && std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e);
        std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live_n(l); ++s) drop(s);
        for (int64_t s = nb + ext_lo(l); ext_per_layer_ && s < nb + ext_lo(l) + ext_live_n(l); ++s) drop(s);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
        mark_tier_failed();
    }
    refresh_home_snap();
    vlru_dirty_ = true;
}

bool ExpertTier::lend(uint64_t bytes) {
    if (tier_failed_ || !partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    return lend_bytes(bytes + free_floor_ - free_b);
}

bool ExpertTier::lend_bytes(uint64_t miss) {
    if (tier_failed_ || !partial_lend() || lent_per_layer_ > 0 || !cache_.valid() || miss > (uint64_t) INT64_MAX)
        return false;
    if (!miss) return true;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.mapped_bytes() : 0;
    // Fast path: when ext_ is VMM-segmented and its mapped bytes cover `miss`, unmap only the exact tail segments
    // needed from ext_ while keeping the hottest ext_ prefix and all base slots untouched.
    if (ext_partial_lend() && beside > 0 && miss <= beside) {
        const int64_t ext_mapped = ext_.mapped_bytes();
        const int64_t eseg = ext_.segment_bytes();
        const int64_t keep_ext_b = (eseg > 0 && ext_mapped > (int64_t) miss)
            ? (ext_mapped - (int64_t) miss) / eseg * eseg
            : 0;
        std::vector<int64_t> keep_ext((size_t) n_layers_);
        const int64_t kept_ext_slots = ext_.slots_within(keep_ext_b);
        for (int l = 0; l < n_layers_; ++l) {
            int64_t k = 0;
            while (k < ext_live_n(l) && ext_phys_[(size_t) (ext_lo(l) + k)] < kept_ext_slots) ++k;
            keep_ext[(size_t) l] = k;
        }
        settle();
        const int64_t had = slots();
        keep_hottest_ext(keep_ext);
        if (tier_failed_) return false;
        std::string e;
        const bool ok = ext_.shrink(keep_ext_b, e);
        count_ext_live();
        refresh_home_snap();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not partially lend ext slots: %s", e.c_str());
            return false;
        }
        basalt::log::info(s_.area.c_str(), "VRAM expert tier partially lends %.2f GiB from elastic ext: %lld of its %lld slots stay",
                          (double) (ext_mapped - ext_.mapped_bytes()) / 1073741824.0, (long long) slots(), (long long) had);
        return true;
    }
    if (live_.empty()) return false;   // base arena is unsegmented (homes_.main > 0) and miss exceeds ext_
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
    if (tier_failed_) return false;
    if (ext_partial_lend()) {
        if (ext_.mapped_bytes() > 0) {
            std::string ee;
            const bool ok = ext_.shrink(0, ee);
            count_ext_live();
            if (!ok) {
                refresh_home_snap();
                basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend ext slots: %s", ee.c_str());
                return false;
            }
        }
    } else {
        shrink();
    }
    if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            refresh_home_snap();
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    refresh_home_snap();
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - cache_.mapped_bytes())) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

bool ExpertTier::reclaim_to(int64_t boundary, std::string& err) {
    const int64_t base_cap = cache_.full_mapped_bytes();
    const int64_t max_boundary = base_cap + (ext_partial_lend() ? ext_.full_mapped_bytes() : 0);
    if (tier_failed_ || lent_per_layer_ > 0 || !partial_lend() || boundary < mapped_base() || boundary > max_boundary) {
        err = s_.name + ": invalid expert cache boundary";
        return false;
    }
    if (boundary == mapped_base()) return true;
    settle();
    const int64_t want_base = std::min(boundary, base_cap);
    if (!live_.empty() && want_base > cache_.mapped_bytes()) {
        std::string why;
        const bool full = cache_.grow(want_base, why);
        count_live();
        if (!full) basalt::log::warn(s_.area.c_str(), "partial expert cache restore: %s", why.c_str());
    }
    bool ext_tail_zeroed = false;
    if (ext_partial_lend() && boundary > base_cap && cache_.mapped_bytes() >= base_cap) {
        const int64_t want_ext = boundary - base_cap;
        const int64_t prev_ext = ext_.mapped_bytes();
        const int64_t prev_slots = ext_.slots();
        if (want_ext > prev_ext) {
            std::string why;
            const bool full = ext_.grow(want_ext, why);
            count_ext_live();
            const int64_t now_ext = ext_.mapped_bytes();
            if (now_ext > prev_ext && ext_.slots() > 0) {
                uint8_t* p0 = ext_.device_slot(0);
                const int64_t zero_from = prev_slots > 0 ? prev_ext : 0;
                if (p0 && cudaMemsetAsync(p0 + zero_from, 0, (size_t) (now_ext - zero_from), copy_stream_) != cudaSuccess) {
                    err = s_.name + ": cannot zero reclaimed ext tail";
                    return false;
                }
                ext_tail_zeroed = (p0 != nullptr);
            }
            if (!full) basalt::log::warn(s_.area.c_str(), "partial expert cache ext restore: %s", why.c_str());
        }
    }
    if (!restore(false)) {
        err = s_.name + ": failed to refill the expert cache";
        return false;
    }
    if (ext_tail_zeroed && cudaStreamSynchronize(copy_stream_) != cudaSuccess) {
        err = s_.name + ": cannot sync reclaimed ext tail zeroing";
        return false;
    }
    refresh_home_snap();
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
    const uint64_t eff_res = effective_reserve();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? eff_res : (mod_room > 0 ? std::min(eff_res, mod_room) : eff_res);
    const bool base_partial = !live_.empty() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_mapped_bytes();
    const bool ext_partial = ext_partial_lend() && lent_per_layer_ == 0 && ext_.mapped_bytes() < ext_.full_mapped_bytes();
    if (base_partial || ext_partial) {   // a bounded lend: map the unmapped tail(s) again
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        if (base_partial) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                err = s_.name + ": cannot query the free device memory: " + why;
                return false;
            }
            const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_mapped_bytes() - mapped;
            const bool all = free_b >= free_floor_ + (uint64_t) lent;
            const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
            std::string e;
            const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
            count_live();
            if (!ok || !all)
                basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                                  (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                                  ok ? "" : ": ", e.c_str());
        }
        bool ext_tail_zeroed = false;
        if (ext_partial && cache_.mapped_bytes() >= cache_.full_mapped_bytes()) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                err = s_.name + ": cannot query the free device memory: " + why;
                return false;
            }
            const int64_t mapped = ext_.mapped_bytes(), lent = ext_.full_mapped_bytes() - mapped;
            const int64_t prev_slots = ext_.slots();
            const bool all = free_b >= free_floor_ + (uint64_t) lent;
            const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
            std::string e;
            const bool ok = ext_.grow(all ? INT64_MAX : mapped + room, e);
            count_ext_live();
            const int64_t now_mapped = ext_.mapped_bytes();
            if (now_mapped > mapped && ext_.slots() > 0) {
                uint8_t* p0 = ext_.device_slot(0);
                const int64_t zero_from = prev_slots > 0 ? mapped : 0;
                if (p0 && cudaMemsetAsync(p0 + zero_from, 0, (size_t) (now_mapped - zero_from), copy_stream_) != cudaSuccess) {
                    err = s_.name + ": cannot zero reclaimed ext tail";
                    return false;
                }
                ext_tail_zeroed = (p0 != nullptr);
            }
            if (!ok || !all)
                basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB ext lent (%lld MiB free)%s%s",
                                  (double) (now_mapped - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                                  ok ? "" : ": ", e.c_str());
        }
        if (restore_lent && !restore(h != nullptr, h)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        if (ext_tail_zeroed && cudaStreamSynchronize(copy_stream_) != cudaSuccess) {
            err = s_.name + ": cannot sync reclaimed ext tail zeroing";
            return false;
        }
        refresh_home_snap();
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
        open_fetch_scratch(/*after_reclaim=*/token_ > 0);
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
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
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
        uint64_t scratch_room = exact_per_layer_ <= 0 ? fetch_scratch_ext_reserve_bytes() : 0;
        const uint64_t base_room = effective_reserve() + modules_;
        if (scratch_room > 0) {
            const int64_t all_need = n_expert_ - per_layer_;
            const int64_t u_all = core::policy::grow_slots(free_b, base_room, free_floor_, one_each_, per_layer_, n_expert_, -1);
            const int64_t t_all = any_per_expert() ? fit_tiered_ext_slots(free_b, base_room, free_floor_, all_need) : u_all;
            if (std::max(u_all, t_all) >= all_need) scratch_room = 0;
        }
        const uint64_t room = base_room + scratch_room;
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert()
            ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext))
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
        const uint64_t eff_res = effective_reserve();
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b, eff_res, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, eff_res, free_floor_, one_each_, lent_per_layer_);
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
        const uint64_t base_room = effective_reserve() + (token_ > 0 ? 0 : modules_);
        uint64_t scratch_room = exact_per_layer_ <= 0 ? fetch_scratch_ext_reserve_bytes() : 0;
        if (scratch_room > 0) {
            const int64_t all_need = n_expert_ - per_layer_;
            const int64_t u_all = core::policy::grow_slots(free_b, base_room, free_floor_, one_each_, per_layer_, n_expert_, -1);
            const int64_t t_all = any_per_expert() ? fit_tiered_ext_slots(free_b, base_room, free_floor_, all_need) : u_all;
            if (std::max(u_all, t_all) >= all_need) scratch_room = 0;
        }
        const uint64_t room = base_room + scratch_room;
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
    if (tier_failed_ || cache_.mapped_bytes() < cache_.full_mapped_bytes()) return;
    if (ext_partial_lend()) {
        const float* const h = s_.diag_tier_frozen ? nullptr : hist;
        if (ext_.mapped_bytes() < ext_.full_mapped_bytes()) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (core::device_memory(-1, free_b, total_b, why)) {
                const int64_t mapped = ext_.mapped_bytes(), lent = ext_.full_mapped_bytes() - mapped;
                const int64_t prev_slots = ext_.slots();
                const bool all = free_b >= free_floor_ + (uint64_t) lent;
                const uint64_t keep = std::max(free_floor_, effective_reserve());
                const int64_t room = all ? lent : (free_b > keep ? (int64_t) (free_b - keep) : 0);
                std::string e;
                (void) ext_.grow(all ? INT64_MAX : mapped + room, e);
                count_ext_live();
                refresh_home_snap();
                const int64_t now_mapped = ext_.mapped_bytes();
                const int64_t full_slots = ext_slots();
                const int64_t live_slots = ext_.slots();
                if (now_mapped > mapped) {
                    basalt::log::info(s_.area.c_str(),
                                      "VRAM expert tier regrew %lld of %lld extension slots (%.2f / %.2f GiB mapped)",
                                      (long long) live_slots, (long long) full_slots,
                                      (double) now_mapped / (1024.0 * 1024.0 * 1024.0),
                                      (double) ext_.full_mapped_bytes() / (1024.0 * 1024.0 * 1024.0));
                } else if (now_mapped < ext_.full_mapped_bytes()) {
                    basalt::log::warn(s_.area.c_str(),
                                      "VRAM expert tier kept %lld of %lld extension slots after regrow (%lld MiB free, floor %lld MiB%s%s)",
                                      (long long) live_slots, (long long) full_slots,
                                      (long long) (free_b >> 20), (long long) (keep >> 20),
                                      e.empty() ? "" : ": ", e.c_str());
                }
                bool tail_zeroed = false;
                if (now_mapped > mapped && ext_.slots() > 0) {
                    uint8_t* p0 = ext_.device_slot(0);
                    const int64_t zero_from = prev_slots > 0 ? mapped : 0;
                    if (p0 && cudaMemsetAsync(p0 + zero_from, 0, (size_t) (now_mapped - zero_from), copy_stream_) != cudaSuccess)
                        bulk_submit_failed_ = true;
                    tail_zeroed = (p0 != nullptr);
                }
                if (h) restore_enqueue(true, h);
                else if (recalled()) restore_enqueue(true);
                if (tail_zeroed && bulk_pending_.empty() && d2d_pending_.empty() &&
                    cudaStreamSynchronize(copy_stream_) != cudaSuccess)
                    bulk_submit_failed_ = true;
            }
        } else if (h) {
            restore_enqueue(true, h);
        } else if (recalled()) {
            restore_enqueue(true);
        }
        return;
    }
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid() || !base_ready()) return;
    const int64_t n = ext_n_;
    const int64_t ne = (int64_t) n_layers_ * n;
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) ne);
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    const bool seg = s_.lend_segment > 0 && core::vmm::supported();
    if (any_per_expert()) {
        std::vector<SlotClass> cls;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, n, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            struct SlotTag { uint64_t cap; int64_t j, m; };
            std::vector<SlotTag> tags;
            tags.reserve((size_t) n);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            if (seg) std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (const auto& tag : tags) {
                slot_bytes.push_back((int64_t) tag.cap);
                caps.push_back(tag.cap);
            }
        }
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t s = 0; s < n; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    }
    std::vector<int32_t> ext_phys;
    if (seg) {
        std::vector<int32_t> order((size_t) ne);
        std::vector<int> layer_of((size_t) ne);
        std::vector<int64_t> k_of((size_t) ne);
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t k = 0; k < n; ++k) {
                const int64_t idx = (int64_t) l * n + k;
                order[(size_t) idx] = (int32_t) idx;
                layer_of[(size_t) idx] = l;
                k_of[(size_t) idx] = k;
            }
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int la = layer_of[(size_t) a], lb = layer_of[(size_t) b];
            const int64_t ka = k_of[(size_t) a], kb = k_of[(size_t) b];
            return ka != kb ? ka < kb : la < lb;
        });
        ext_phys.resize((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) ext_phys[(size_t) order[(size_t) i]] = (int32_t) i;
        const auto logical = slot_bytes;
        for (int64_t i = 0; i < ne; ++i) slot_bytes[(size_t) i] = logical[(size_t) order[(size_t) i]];
    }
    std::string err;
    ext_.set_segment_bytes(seg ? std::min<int64_t>((int64_t) s_.lend_segment, 64ll << 20) : 0);
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err, copy_stream_)) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_zero_pending_ = true;
    ext_per_layer_ = n;
    ext_phys_ = std::move(ext_phys);
    ext_live_.clear();
    if (seg) count_ext_live();
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    vlru_dirty_ = true;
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
        sync_home_snap(layer, e);
        sync_home_snap(layer, v);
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
    } else if (!live_.empty() && cache_.mapped_bytes() < cache_.full_mapped_bytes()) {
        closed += (uint64_t) (cache_.full_mapped_bytes() - cache_.mapped_bytes());
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (ext_per_layer_ == 0 && ext_n_ > 0)
        closed += any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_;
    else if (ext_partial_lend() && ext_.mapped_bytes() < ext_.full_mapped_bytes())
        closed += (uint64_t) (ext_.full_mapped_bytes() - ext_.mapped_bytes());
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

void ExpertTier::report(const char* tag) const {
    const int64_t hits_n = hits_.load(std::memory_order_relaxed);
    const int64_t cpu_n = cpu_.load(std::memory_order_relaxed);
    const int64_t fetched_n = fetched_.load(std::memory_order_relaxed);
    const int64_t peer_n = peer_hits_.load(std::memory_order_relaxed);
    const int64_t file_n = file_hits_.load(std::memory_order_relaxed);
    const int64_t n = hits_n + cpu_n + fetched_n + peer_n;
    if (n == 0) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_n / (double) n, 100.0 * (double) peer_n / (double) n, 100.0 * (double) fetched_n / (double) n,
                 100.0 * (double) cpu_n / (double) n, 100.0 * (double) file_n / (double) n, (long long) promoted_, (long long) dropped_,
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
