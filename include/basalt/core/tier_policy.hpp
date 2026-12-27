// include/basalt/core/tier_policy.hpp - the admission and placement rules of the expert tiers, free of CUDA so a
// CPU test can drive them with synthetic id streams.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::core::policy {

constexpr int kPromoteWindow = 64;              // tokens within which a repeat miss earns a VRAM slot
constexpr uint64_t kPieceBytes = 1ull << 20;    // largest single promotion copy
constexpr int kPeerGapPieces = 3;               // second card exchange pieces per layer: about what one head leaves its bus
constexpr uint64_t kPeerMoveAge = 1280;         // lookups (~32 windows) the second card's victim must be older than the main card's
constexpr int kPromoteUses = 12;                // CPU uses that earn a VRAM slot when the RAM tier caches the file
constexpr int kUseHalfLife = 128;               // tokens after which those counts halve

/// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
    if (++uses < threshold) return false;
    uses = 0;
    return true;
}

/// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    return period > 0 && token / period != (token + n) / period;
}

/// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }

/// The most lookups a tier that picks its main card victims by use counts for an expert: one that was hot long ago gives way
/// within a few halvings.
constexpr uint16_t kLookCap = 15;

/// One more lookup of an expert, for a tier that picks its main card victims by use; the count stops at kLookCap.
inline void count_look(uint16_t& looks) {
    if (looks < kLookCap) ++looks;
}

/// A recent hit is worth two extra lookups for replacement only. Zero is an untouched slot.
inline uint16_t look_score(uint16_t looks, uint64_t stamp, uint64_t now, uint64_t recent_span) {
    return stamp && recent_span && now >= stamp && now - stamp <= recent_span ? (uint16_t) (looks + 2) : looks;
}

/// With victims picked by use: whether a slot whose expert has `looks_a` lookups and was last used at `stamp_a` gives way
/// before one with `looks_b` and `stamp_b`. Fewer lookups first; the one used longest ago among equals.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

/// `last` is the token + 1 of the previous miss of an expert (0 = never); true when it falls within `window` tokens.
inline bool repeat_miss(uint64_t last, uint64_t token, int window) {
    return last != 0 && token + 1 - last <= (uint64_t) window;
}

/// Which CPU lookup the SSD share counts: one whose blob has no RAM place (the CPU reads it from the mapped file), or whose
/// RAM place a file read is filling for this very lookup (`reading`). A lookup served from a place that an earlier lookup
/// already filled is a RAM lookup: that read was counted by the lookup that started it. The SSD lookups are a subset of
/// the CPU's, so VRAM, second card, bus copy and CPU still add up to the routed lookups.
inline bool file_lookup(bool in_ram_place, bool reading) { return !in_ram_place || reading; }

/// How many experts of every layer each place holds.
struct Homes {
    int main = 0;   ///< on the main card and nowhere else; 0 when its slots are only copies of the RAM tier
    int peer = 0;   ///< on the second card and nowhere else
    int ram = 0;    ///< pinned in RAM
    int file = 0;   ///< read from the pack
};

/// `main_slots`: what the main card can hold through a prompt at the full context; `peer_slots`: the room on the second
/// card (0 without one); `ram_slots`: the room in RAM above the floor right now; `ram_cap`: the places per layer the
/// machine has for the tier whatever else is running (its total RAM less the engine's own buffers and the floor, not
/// limited to one layer's experts), or -1 when the tier's size was given and `ram_slots` is all there is.
/// The main card keeps its homes unless `ram_cap` takes what the second card does not and as many places again as the
/// main card would have homed: copies-only decodes slower than homes, so it is picked only where RAM leaves no doubt.
/// The choice reads `ram_cap` alone, so page-cache state and other readings of free memory never move it; `ram_slots`
/// only sizes the tier. What RAM cannot take stays in the file, so a shortfall of N places puts N experts there.
inline Homes plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap) {
    Homes h;
    h.peer = peer_slots < n_expert ? peer_slots : n_expert;
    const int left = n_expert - h.peer;
    const int homed = main_slots < left ? main_slots : left;
    const bool roomy = ram_cap < 0 ? ram_slots >= left : ram_cap >= left + homed;
    if (!roomy) h.main = homed;
    const int rest = left - h.main;
    h.ram = ram_slots < rest ? ram_slots : rest;
    h.file = rest - h.ram;
    return h;
}

/// When the main card and peer card(s) together can hold more than `n_expert` experts per layer, caps `peer_slots` to
/// the overflow that does not fit on the main card so hot experts stay in fast local VRAM instead of being pushed onto
/// slower PCIe peer card(s) while leaving main-card slots empty. Never introduces file spill or shrinks a non-empty
/// peer tier below 1 expert per layer.
inline int cap_peer_to_overflow(int n_expert, int main_homes, int copies, int peer_slots, int ram_slots, int ram_cap) {
    if (peer_slots <= 0 || n_expert <= 0) return peer_slots;
    const Homes base = plan_homes(n_expert, main_homes, peer_slots, ram_slots, ram_cap);
    if (base.file > 0) return peer_slots;
    const int main_use = base.main > 0 ? main_homes : std::min(copies, ram_slots);
    if (main_use + peer_slots <= n_expert) return peer_slots;
    const int want_peer = std::max(1, n_expert - main_use);
    if (want_peer < peer_slots) {
        const Homes cand = plan_homes(n_expert, main_homes, want_peer, ram_slots, ram_cap);
        if (cand.file == 0 && (cand.main > 0 ? cand.main : copies) + cand.peer >= n_expert) return want_peer;
    }
    if (main_homes > 0 && main_homes + peer_slots > n_expert) {
        const int home_peer = std::max(1, n_expert - main_homes);
        if (home_peer < peer_slots) {
            const Homes hcand = plan_homes(n_expert, main_homes, home_peer, ram_slots, ram_cap);
            if (hcand.file == 0) return home_peer;
        }
    }
    return peer_slots;
}

/// Host RAM room a tier covering `n_layers` of the model's `total_layers` MoE layers counts toward `plan_homes`'s
/// `ram_cap` (the whole machine's expert RAM room shared proportionally by layer count). When this tier owns every
/// layer (`total_layers <= n_layers`, including `total_layers == 0`), returns `whole_room` unchanged.
inline uint64_t split_ram_share(uint64_t whole_room, int n_layers, int total_layers) {
    if (n_layers <= 0 || total_layers <= n_layers) return whole_room;
    const uint64_t n = (uint64_t) n_layers, t = (uint64_t) total_layers;
    return (whole_room / t) * n + (whole_room % t) * n / t;
}

/// `cap_places` for a v8 per-expert tier whose whole RAM footprint is `compact_ram_total` and whose `main_homes`
/// tiered main-card homes occupy `main_homes_bytes` of VRAM (for `min(main_homes, n_expert - min(peer_slots, n_expert))`
/// homes). Comparing excess RAM (`slice_room - compact_ram_total`) against `main_homes_bytes` rather than
/// `one_each_ram` keeps `plan_homes`'s `ram_cap >= left + homed` bar in the same byte units as tiered `main_homes`, so
/// higher tiered slot counts never flip a roomy discrete-GPU host out of copies-only mode.
inline uint64_t v8_cap_places(int n_expert, int main_homes, int peer_slots, uint64_t slice_room,
                              uint64_t compact_ram_total, uint64_t one_each_ram, uint64_t main_homes_bytes) {
    if (slice_room < compact_ram_total) return one_each_ram > 0 ? slice_room / one_each_ram : 0;
    const uint64_t excess = slice_room - compact_ram_total;
    const int left = n_expert - (peer_slots < n_expert ? peer_slots : n_expert);
    const int homed = main_homes < left ? main_homes : left;
    uint64_t extra = 0;
    if (homed > 0 && main_homes_bytes > 0) {
        const uint64_t h = (uint64_t) homed;
        if (excess >= main_homes_bytes) {
            extra = h + (one_each_ram > 0 ? (excess - main_homes_bytes) / one_each_ram : 0);
        } else {
            extra = excess <= UINT64_MAX / h
                ? (excess * h) / main_homes_bytes
                : std::min<uint64_t>(h - 1, (uint64_t) ((double) excess * ((double) h / (double) main_homes_bytes)));
        }
    } else if (one_each_ram > 0) {
        extra = excess / one_each_ram;
    }
    return (uint64_t) n_expert + 1 + extra;
}

/// Free host RAM left for the RAM expert tier on a unified-memory GPU (where GPU VRAM and host RAM share one physical
/// pool), after subtracting the main card's planned expert homes (`homes_bytes`) and their full-context prompt reserve.
inline uint64_t unified_ram_available_bytes(uint64_t host_avail, uint64_t homes_bytes, uint64_t gpu_reserve) {
    const uint64_t commit = homes_bytes <= UINT64_MAX - gpu_reserve ? homes_bytes + gpu_reserve : UINT64_MAX;
    return host_avail > commit ? host_avail - commit : 0;
}

inline uint64_t unified_ram_available(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t gpu_reserve) {
    const uint64_t homes = main_homes > 0 ? (uint64_t) main_homes * one_each_gpu : 0;
    return unified_ram_available_bytes(host_avail, homes, gpu_reserve);
}

/// Minimum `unified_ram_available_bytes(...)` needed so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve`.
inline uint64_t unified_ram_need_avail(uint64_t tier_reserve, uint64_t one_each_ram, int want_ram) {
    if (want_ram <= 0 || one_each_ram == 0) return tier_reserve;
    const uint64_t need_room = (uint64_t) (want_ram + 1) * one_each_ram;
    const uint64_t need_above = need_room + (need_room + 35) / 36;
    return tier_reserve <= UINT64_MAX - need_above ? tier_reserve + need_above : UINT64_MAX;
}

/// Target pinned RAM LRU slots per layer to carve from `main_homes` on a unified-memory GPU when experts spill to the
/// file (`main_homes + peer_slots < n_expert`). Keeping a small pinned RAM cache lets the async file reader and VRAM
/// promotion stay active instead of leaving cold domain experts permanently unpromotable on synchronous mmap faults.
inline int unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k) {
    const int left = n_expert - (peer_slots < n_expert ? peer_slots : n_expert);
    if (left <= 0 || main_homes >= left) return 0;
    const int min_main = top_k > 1 ? top_k : 1;
    if (main_homes <= min_main) return 0;
    const int rest = left - main_homes;
    const int target = 2 * top_k > 8 ? 2 * top_k : 8;
    const int cap_main = main_homes / 4;
    int want = rest < target ? rest : target;
    if (want > cap_main) want = cap_main;
    return want > 0 ? want : 0;
}

/// Main-card home slots to yield on a unified-memory GPU so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve` in `host_avail`. Never shrinks
/// `main_homes` below `min_main`.
inline int unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
                               uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main) {
    if (want_ram <= 0 || main_homes <= min_main || one_each_gpu == 0 || one_each_ram == 0) return 0;
    const uint64_t need_avail = unified_ram_need_avail(tier_reserve, one_each_ram, want_ram);
    const uint64_t cur_avail = unified_ram_available(host_avail, main_homes, one_each_gpu, gpu_reserve);
    if (cur_avail >= need_avail) return 0;
    const uint64_t short_bytes = need_avail - cur_avail;
    const uint64_t raw = (short_bytes + one_each_gpu - 1) / one_each_gpu;
    const int max_carve = main_homes - min_main;
    return raw >= (uint64_t) max_carve ? max_carve : (int) raw;
}

/// Main-card home slots to yield on a unified-memory GPU when `homes` slots occupy `homes_bytes_fn(homes)` bytes of
/// VRAM (non-uniform tiered v8 layouts), so `want_ram` pinned RAM slots fit above `tier_reserve`. Never shrinks
/// `main_homes` below `min_main`.
template <class HomesBytesFn>
inline int unified_carve_homes_by_bytes(uint64_t host_avail, int main_homes, HomesBytesFn&& homes_bytes_fn,
                                        uint64_t one_each_ram, uint64_t gpu_reserve, uint64_t tier_reserve,
                                        int want_ram, int min_main) {
    if (want_ram <= 0 || main_homes <= min_main || one_each_ram == 0) return 0;
    const uint64_t need_avail = unified_ram_need_avail(tier_reserve, one_each_ram, want_ram);
    int h = main_homes;
    while (h > min_main && unified_ram_available_bytes(host_avail, homes_bytes_fn(h), gpu_reserve) < need_avail) --h;
    return main_homes - h;
}

/// Where the expert at routing rank `r` lives: the main card's homes first, then the head of the RAM tier when the
/// main card's slots copy it (`copies` slots), the second card's homes, the rest of the RAM tier, the file.
enum class Place { Main, Peer, Ram, File };
inline Place place_of_rank(const Homes& h, int copies, int r) {
    if (r < h.main) return Place::Main;
    const int lead = h.main > 0 ? 0 : copies < h.ram ? copies : h.ram;
    if (r - h.main < lead) return Place::Ram;
    if (r - h.main - lead < h.peer) return Place::Peer;
    return r < h.main + h.peer + h.ram ? Place::Ram : Place::File;
}

/// Several second cards: card c holds the second-card homes of layers [lo[c], hi[c]) and of no other layer, so each layer
/// still has exactly one second card. Blocks are contiguous and differ by at most one layer, the larger ones first.
struct PeerBlocks {
    std::vector<int> lo, hi;
};
inline PeerBlocks split_layers(int n_layers, int n_cards) {
    PeerBlocks b;
    const int each = n_layers / n_cards, extra = n_layers % n_cards;
    for (int c = 0, at = 0; c < n_cards; ++c) {
        b.lo.push_back(at);
        at += each + (c < extra ? 1 : 0);
        b.hi.push_back(at);
    }
    return b;
}
inline int owner_of(const PeerBlocks& b, int layer) {
    for (size_t c = 0; c < b.lo.size(); ++c)
        if (layer >= b.lo[c] && layer < b.hi[c]) return (int) c;
    return -1;
}
/// The second-card homes every layer gets: the fewest any card holds for its own block. `block_bytes[c]`: one slot in
/// every layer of card c's block (256-rounded blobs, the per-layer term of the tier's `one_each`); `reserve`: what each
/// card leaves free. One card with every layer is the single second card's count.
inline int uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes, uint64_t reserve,
                              int n_expert) {
    uint64_t slots = (uint64_t) n_expert;
    for (size_t c = 0; c < room.size(); ++c)
        slots = std::min<uint64_t>(slots, room[c] > reserve && block_bytes[c] > 0 ? (room[c] - reserve) / block_bytes[c] : 0);
    return (int) slots;
}
/// Blocks sized to each card's room: the contiguous split, in card order and with every card holding at least one layer,
/// that gives every layer the most second-card homes `homes` such that each card's block fits:
/// homes * (one slot in every layer of the block) <= room - reserve. `layer_bytes[l]`: one slot of layer l (256-rounded,
/// as the tier's one_each). `homes` 0 (blocks by count, for the record) when even one home per layer does not fit or there
/// are more cards than layers. Feasibility only falls as homes rise, so a binary search finds the best count; each count
/// is checked exactly over every contiguous split (reach[c][i]: the first c cards can hold the first i layers). Filling
/// each card as far as it goes is NOT enough when the cards' rooms differ: a big early block can starve a small card.
/// Reserves are in bytes. Missing entries use zero and extra entries are ignored.
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
                                 const std::vector<uint64_t>& reserves, int n_expert, int& homes) {
    const int L = (int) layer_bytes.size(), n = (int) room.size();
    auto fill = [&](uint64_t h, PeerBlocks& b) {
        // from[c][i]: where card c-1's block starts when the first c cards hold exactly the first i layers, -1: cannot
        std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
        from[0][0] = 0;
        for (int c = 0; c < n; ++c) {
            const uint64_t reserve = (size_t) c < reserves.size() ? reserves[(size_t) c] : 0;
            const uint64_t cap = room[(size_t) c] > reserve ? room[(size_t) c] - reserve : 0;
            for (int i = 0; i < L; ++i) {
                if (from[(size_t) c][(size_t) i] < 0) continue;
                uint64_t sum = 0;
                for (int j = i; j < L; ++j) {   // card c takes layers [i, j]
                    sum += layer_bytes[(size_t) j];
                    if (h * sum > cap) break;
                    if (from[(size_t) c + 1][(size_t) j + 1] < 0) from[(size_t) c + 1][(size_t) j + 1] = i;
                }
            }
        }
        if (from[(size_t) n][(size_t) L] < 0) return false;
        b.lo.assign((size_t) n, 0);
        b.hi.assign((size_t) n, 0);
        for (int c = n, i = L; c > 0; --c) {
            b.hi[(size_t) c - 1] = i;
            i = from[(size_t) c][(size_t) i];
            b.lo[(size_t) c - 1] = i;
        }
        return true;
    };
    homes = 0;
    PeerBlocks best = split_layers(L, n > 0 ? n : 1);
    if (n < 1 || n > L) return best;
    int lo = 1, hi = n_expert;
    PeerBlocks b;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fill((uint64_t) mid, b)) {
            homes = mid;
            best = b;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve,
                                 int n_expert, int& homes) {
    return split_by_bytes(layer_bytes, room, std::vector<uint64_t>(room.size(), reserve), n_expert, homes);
}

/// A second-card slot in its own card's numbering: the card's first layer starts at 0. The tier's global slot of
/// (layer, n) is layer * homes_peer + n.
inline int32_t local_slot(const PeerBlocks& b, int homes_peer, int layer, int n) {
    return (int32_t) ((layer - b.lo[(size_t) owner_of(b, layer)]) * homes_peer + n);
}

/// Exact uniform peer homes per layer when each peer slot is sized to its assigned expert's 256-byte-aligned blob
/// (`ranked_bytes[layer][rank_offset[layer] + s]`). Each peer card `c` owns `[blocks.lo[c], blocks.hi[c])` and must fit
/// all `h` slots across its block plus `read_past` within `room[c] - reserve[c]`. Caps at `n_expert - rank_offset[l]`.
inline int compact_peer_slots(const PeerBlocks& blocks, const std::vector<std::vector<uint64_t>>& ranked_bytes,
                              const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                              const std::vector<uint64_t>& reserve, int n_expert, uint64_t read_past = 64) {
    if (blocks.lo.empty() || blocks.lo.size() != blocks.hi.size() || blocks.lo.size() != room.size() ||
        blocks.lo.size() != reserve.size() || n_expert <= 0)
        return 0;
    int best = n_expert;
    for (size_t c = 0; c < blocks.lo.size(); ++c) {
        const uint64_t cap = room[c] > reserve[c] + read_past ? room[c] - reserve[c] - read_past : 0;
        int max_c = n_expert;
        for (int l = blocks.lo[c]; l < blocks.hi[c]; ++l) {
            if (l < 0 || l >= (int) ranked_bytes.size()) return 0;
            const int off = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
            const int avail = std::min(n_expert, (int) ranked_bytes[(size_t) l].size()) - off;
            max_c = std::min(max_c, std::max(0, avail));
        }
        uint64_t used = 0;
        int h = 0;
        for (; h < max_c; ++h) {
            uint64_t step = 0;
            for (int l = blocks.lo[c]; l < blocks.hi[c]; ++l) {
                const int off = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
                const uint64_t b = ranked_bytes[(size_t) l][(size_t) (off + h)];
                step += (b + 255) / 256 * 256;
            }
            if (used + step > cap) break;
            used += step;
        }
        best = std::min(best, h);
    }
    return best;
}

/// Slots per layer in proportion to `weights` (one per layer), `per_layer` a layer on average: the same total as every layer
/// holding `per_layer`, each layer within [lo, hi]. Shares are rounded down, then the slots left go one at a time to the
/// layers furthest below their exact share (the lower layer first on a tie), so the same weights always give the same
/// layout. When the bounds cannot hold the total, it holds as much of it as they allow.
inline std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
    const size_t n = weights.size();
    std::vector<int64_t> out(n, 0);
    if (n == 0) return out;
    const int64_t total = per_layer * (int64_t) n;
    double sum = 0;
    for (float w : weights) sum += w > 0 ? w : 0;
    std::vector<double> exact(n);
    for (size_t l = 0; l < n; ++l) exact[l] = sum > 0 ? (double) total * (weights[l] > 0 ? weights[l] : 0) / sum : (double) per_layer;
    int64_t have = 0;
    for (size_t l = 0; l < n; ++l) {
        out[l] = std::clamp<int64_t>((int64_t) exact[l], lo, hi);
        have += out[l];
    }
    while (have != total) {
        const bool up = have < total;
        size_t pick = n;
        double gap = 0;
        for (size_t l = 0; l < n; ++l) {
            if (up ? out[l] >= hi : out[l] <= lo) continue;
            const double g = up ? exact[l] - (double) out[l] : (double) out[l] - exact[l];
            if (pick == n || g > gap) {
                pick = l;
                gap = g;
            }
        }
        if (pick == n) break;
        out[pick] += up ? 1 : -1;
        have += up ? 1 : -1;
    }
    return out;
}

/// Misses of a layer go half to the CPU (rounded up) and the rest to the bus; the file-backed ones can only go to the
/// CPU. Returns how many of the `pinned` misses the bus fetches, given `file` file-backed misses.
inline int bus_count(int pinned, int file) {
    const int m = pinned + file;
    const int cpu = (m + 1) / 2 > file ? (m + 1) / 2 : file;
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// Scratch slots on a second card for the misses its own link fetches: the most a layer sends it.
constexpr int kPeerFetchSlots = 8;

/// Splits `bus` PCIe-fetched misses between the main card's link (`link0`) and the peer card's link (`link1`),
/// weighted by their measured PCIe link rates. On symmetric links (`link0 == link1`), equals `bus / 2` for `bus >= 2`;
/// on asymmetric links (e.g., PCIe 5.0 x16 + PCIe 4.0 x4), keeps proportionally more misses on the faster link so the
/// slower link never becomes the straggler for the adaptive bus controller.
inline int adaptive_peer_bus_count(int bus, double link0 = 1.0, double link1 = 1.0) {
    if (bus < 2) return 0;
    if (link0 <= 0.0 || link1 <= 0.0) return bus / 2;
    const double share = link1 / (link0 + link1);
    const int n = (int) std::floor((double) bus * share + 1e-9);
    return std::clamp(n, 0, bus - 1);
}

/// Of the bus's misses (bus_count), how many a second card fetches over its own link and computes, the main card's link
/// taking the rest. Splits evenly across both links whenever the bus takes at least two misses (including odd miss counts
/// in speculative/batched windows where one link carrying 3+ blobs would bottleneck behind the CPU).
inline int peer_bus_count(int pinned, int file) { return adaptive_peer_bus_count(bus_count(pinned, file)); }

/// The bus's share of the misses an adaptive split hands to the PCIe bus instead of the CPU experts, per card and
/// decode-window regime (bus_regime): it starts at the even split, where adaptive_bus_count is bus_count, and walks
/// by kBusShareStep toward whatever the machine's bus and CPU finish first.
constexpr float kBusShareInit = 0.50f;
constexpr float kBusShareMin = 0.15f;
constexpr float kBusShareMax = 0.95f;
constexpr float kBusShareStep = 0.005f;
constexpr float kBusShareFastStep = 0.025f;
constexpr uint32_t kBusShareFastObs = 24;   // first N paired CPU+bus observations per regime
constexpr int kBusSmallMaxTokens = 2;   // a window of at most this many tokens is the small regime
constexpr int kBusRegimes = 2;

/// The regime a window of `n_tokens` decodes in: 0 the short windows, 1 the longer ones; their bus fetches and CPU
/// experts overlap differently, so each keeps its own share.
inline int bus_regime(int n_tokens) { return n_tokens <= kBusSmallMaxTokens ? 0 : 1; }

/// Like bus_count, at `share` instead of the even split: of `pinned + file` misses, `share` of them (rounded down)
/// would go to the bus, keeping at least 1 probe fetch whenever `pinned > 0` and `m >= 2` so small-K single-token
/// windows (e.g. K=6 at kBusShareMin=0.15) still observe fetch_ev_ and can recover from the floor; the CPU keeps every
/// file-backed miss and the bus never takes more than `pinned`. At share == kBusShareInit this is exactly bus_count.
inline int adaptive_bus_count(int pinned, int file, float share) {
    const float s = std::clamp(share, kBusShareMin, kBusShareMax);
    const int m = pinned + file;
    // Above the even split (PCIe faster than CPU, ratio r = s / (1 - s)), the exact integer k in [0, m]
    // minimizing max(k * t_bus, (m - k) * t_cpu) is min(m, floor((m + 1) * s)): whenever m <= r (small miss
    // counts on fast PCIe), all m misses go over the bus instead of stalling the GPU on CPU wait_word.
    // At or below the even split the floor keeps adaptive_bus_count(pinned, file, kBusShareInit) == bus_count(pinned, file).
    int want_bus = s > 0.55f ? std::min(m, (int) ((float) (m + 1) * s)) : (int) ((float) m * s);
    if (want_bus == 0 && pinned > 0 && m >= 2) want_bus = 1;
    const int cpu = std::max(file, m - want_bus);
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

struct BusSplit {
    int copies;
    bool observe;
};

/// The pool keeps the experts it warmed. Split the remaining cold reads, rounding to the nearest copy on a probe.
/// If the admission rule prevents that split, an early bus finish does not say to increase the share.
inline BusSplit cold_bus_split(int copyable, int cpu_only, float share, bool probe) {
    const int n = copyable + cpu_only;
    const int want = (int) (n * share + (probe || share > 0.55f ? 0.5f : 0.0f));
    const bool observe = probe && want > 0 && want <= copyable && n >= 2;
    const int copies = observe && want == n ? n - 1 : std::min(copyable, want);
    return {copies, observe};
}

/// One fetch observation (the CPU share joined, the bus not awaited): the share shrinks when the bus was still busy,
/// grows when it was idle, and always stays in [kBusShareMin, kBusShareMax]. The first kBusShareFastObs observations of
/// a regime ramp by kBusShareFastStep so a short cold probe reaches the measured split quickly.
inline float update_bus_share(float share, bool bus_busy, uint32_t obs = kBusShareFastObs) {
    const float step = obs < kBusShareFastObs ? kBusShareFastStep : kBusShareStep;
    const float next = share + (bus_busy ? -step : step);
    return next < kBusShareMin ? kBusShareMin : next > kBusShareMax ? kBusShareMax : next;
}

/// Equilibrium PCIe share implied by measured per-MiB H2D time and per-expert CPU time for an expert of `avg_mib`,
/// clamped to `[kBusShareMin, kBusShareMax]`, or `-1.0f` when rates are unmeasured.
inline float measured_bus_share(double avg_mib, double bus_ms_per_mib, double cpu_ms_per_exp) {
    if (avg_mib <= 0.0 || bus_ms_per_mib <= 0.0 || cpu_ms_per_exp <= 0.0) return -1.0f;
    const double t_bus = avg_mib * bus_ms_per_mib;
    const float eq = (float) (cpu_ms_per_exp / (t_bus + cpu_ms_per_exp));
    return std::clamp(eq, kBusShareMin, kBusShareMax);
}

/// Per-MiB H2D transfer time ceiling (ms/MiB) below which a link is treated as a high-bandwidth bus.
constexpr double kFastBusMsPerMib = 0.035;

/// Minimum paired CPU+bus observations before relaxing or skipping forced CPU re-probes on high-bandwidth RAM-home buses.
constexpr uint32_t kFastBusProbeMinObs = 4;

/// Bitmask controlling how often all-bus layers force a 1-expert CPU re-probe: every 32nd layer during initial
/// calibration or moderate PCIe ratios, relaxing to 1/256 once calibrated with high PCIe share (>= 0.80), and
/// to 1/1024 on high-bandwidth RAM-home buses once initial CPU timing is calibrated.
inline uint32_t bus_probe_mask(uint32_t obs, float share, double bus_ms_per_mib = 0.0,
                               double cpu_ms_per_exp = 0.0, bool ram_only = false) {
    if (ram_only && obs >= kFastBusProbeMinObs && bus_ms_per_mib > 0.0 && bus_ms_per_mib <= kFastBusMsPerMib &&
        cpu_ms_per_exp > 0.0) {
        if (share >= 0.80f || measured_bus_share(12.0, bus_ms_per_mib, cpu_ms_per_exp) >= 0.75f) return 1023u;
    }
    return (obs >= kBusShareFastObs && share >= 0.80f) ? 255u : 31u;
}

/// True when forced 1-expert CPU re-probes should be skipped on a high-bandwidth RAM-home single-GPU bus because
/// measured all-bus throughput clearly dominates CPU workers after initial calibration.
inline bool skip_bus_probe(uint32_t obs, double avg_mib, double bus_ms_per_mib, double cpu_ms_per_exp,
                           bool ram_only) {
    if (!ram_only || obs < kFastBusProbeMinObs || avg_mib <= 0.0 || bus_ms_per_mib <= 0.0 ||
        bus_ms_per_mib > kFastBusMsPerMib || cpu_ms_per_exp <= 0.0)
        return false;
    return measured_bus_share(avg_mib, bus_ms_per_mib, cpu_ms_per_exp) >= 0.80f;
}

/// Exponential moving average helper for positive timing samples (ignores non-positive samples).
inline double update_ema(double cur, double sample, double alpha = 0.2) {
    if (sample <= 0.0) return cur;
    return cur <= 0.0 ? sample : cur + alpha * (sample - cur);
}

/// Hysteresis factor favoring all-bus H2D over a bus+CPU split when eliminating CPU wakeup, join synchronization,
/// and host memory-bus contention outweighs the marginal transfer time.
constexpr double kAllBusHysteresis = 1.15;

/// Stronger hysteresis and fixed CPU dispatch/join synchronization overhead (ms) applied on high-bandwidth RAM-home
/// buses (`bus_ms_per_mib <= kFastBusMsPerMib`), where concurrent CPU workers contend with full-rate DMA on host
/// memory and stall the miss stream behind host-device join synchronization.
constexpr double kFastBusAllBusHysteresis = 1.25;
constexpr double kFastBusCpuJoinMs = 0.15;

/// True when H2D-fetching all `pinned` misses into non-evicting fetch scratch finishes within hysteresis of the
/// best minimax bus+CPU split over `1..pinned` CPU experts. Requires measured H2D rate (ms/MiB, backlog-free),
/// measured CPU time per expert (ms), zero file misses, and miss bytes fitting inside one scratch bank (or each blob
/// fitting inside one bank when `multi_chunk` streams overflow misses across double-buffered banks).
inline bool all_bus_faster(int pinned, int file, bool use_scratch, uint64_t total_bytes, uint64_t scratch_cap,
                           double bus_ms_per_mib, double cpu_ms_per_exp, bool multi_chunk = false,
                           uint64_t max_blob = 0) {
    if (file > 0 || pinned <= 0 || !use_scratch || total_bytes == 0 || scratch_cap == 0) return false;
    if (multi_chunk) {
        const double avg_bytes = (double) total_bytes / (double) pinned;
        if ((max_blob > 0 && max_blob > scratch_cap) || avg_bytes > (double) scratch_cap) return false;
    } else if (total_bytes > scratch_cap) {
        return false;
    }
    if (bus_ms_per_mib <= 0.0 || cpu_ms_per_exp <= 0.0) return false;
    const double bus_ms = ((double) total_bytes / (1024.0 * 1024.0)) * bus_ms_per_mib;
    const double t_bus = bus_ms / (double) pinned;
    const double t_cpu = cpu_ms_per_exp;
    const double c_opt = (double) pinned * t_bus / (t_bus + t_cpu);
    const int c_lo = std::clamp((int) std::floor(c_opt), 1, pinned);
    const int c_hi = std::clamp((int) std::ceil(c_opt), 1, pinned);
    const auto split_ms = [&](int c) {
        return std::max((double) (pinned - c) * t_bus, (double) c * t_cpu);
    };
    const double best_split_ms = std::min(split_ms(c_lo), split_ms(c_hi));
    const double eff_split_ms = bus_ms_per_mib <= kFastBusMsPerMib
                                    ? (best_split_ms * kFastBusAllBusHysteresis + kFastBusCpuJoinMs)
                                    : (best_split_ms * kAllBusHysteresis);
    return bus_ms <= eff_split_ms;
}

/// Minimax-optimal count of `pinned` misses to fetch over PCIe H2D given measured per-MiB bus time and per-expert
/// CPU time (leaving `file + pinned - k` misses on CPU). Prefers all-bus when `all_bus_faster` holds, respects
/// non-evicting scratch bank capacity when `use_scratch` is true (uncapped across banks when `multi_chunk` is true
/// and every miss fits in one bank), and returns `-1` when timing is not yet measured.
inline int minimax_bus_count(int pinned, int file, bool use_scratch, uint64_t total_bytes, uint64_t scratch_cap,
                             double bus_ms_per_mib, double cpu_ms_per_exp, bool multi_chunk = false,
                             uint64_t max_blob = 0) {
    if (pinned <= 0 || total_bytes == 0 || bus_ms_per_mib <= 0.0 || cpu_ms_per_exp <= 0.0) return -1;
    if (all_bus_faster(pinned, file, use_scratch, total_bytes, scratch_cap, bus_ms_per_mib, cpu_ms_per_exp,
                       multi_chunk, max_blob))
        return pinned;
    const double avg_bytes = (double) total_bytes / (double) pinned;
    const double t_bus = (avg_bytes / (1024.0 * 1024.0)) * bus_ms_per_mib;
    const double t_cpu = cpu_ms_per_exp;
    int k_max = pinned;
    if (use_scratch) {
        if (scratch_cap == 0 || (max_blob > 0 && max_blob > scratch_cap) || avg_bytes > (double) scratch_cap) {
            k_max = 0;
        } else if (!multi_chunk && total_bytes > scratch_cap) {
            k_max = std::min(pinned, (int) ((double) scratch_cap / avg_bytes));
        }
    }
    const int m = pinned + file;
    const double k_opt = (double) m * t_cpu / (t_bus + t_cpu);
    const int cands[3] = {
        std::clamp((int) std::floor(k_opt), 0, k_max),
        std::clamp((int) std::ceil(k_opt), 0, k_max),
        k_max,
    };
    int best_k = 0;
    double best_ms = 1e30;
    for (const int k : cands) {
        const double ms = std::max((double) k * t_bus, (double) (m - k) * t_cpu);
        if (ms < best_ms - 1e-12 || (std::fabs(ms - best_ms) <= 1e-12 && k > best_k)) {
            best_ms = ms;
            best_k = k;
        }
    }
    return best_k;
}

/// Minimum unidirectional PCIe link rate (bytes/s) considered a high-bandwidth link for enlarged fetch scratch.
constexpr double kFastPcieLinkBytes = 40.0e9;

/// Per-bank byte targets for non-evicting PCIe fetch scratch (standard vs single-GPU high-bandwidth PCIe hosts).
constexpr uint64_t kFetchScratchDefaultBytes = 80ull << 20;
constexpr uint64_t kFetchScratchFastBytes = 320ull << 20;

/// Computes the target per-bank fetch-scratch slot count (`ExpertTierSpec::fetch_scratch`) from the largest expert
/// blob size, whether the tier runs alone on a single GPU (no split or peer cards), and the card's PCIe link rate
/// in bytes/s (`0` when unknown). Single-GPU high-bandwidth PCIe hosts scale up to 256-320 MiB/bank ([16, 32] slots)
/// so wide-window miss bursts stream over PCIe instead of spilling onto CPU workers; all other hosts stay at 80 MiB.
inline int fetch_scratch_slots(uint64_t max_blob_bytes, bool single_gpu, double link_bytes) {
    if (max_blob_bytes == 0) return 0;
    if (single_gpu && link_bytes >= kFastPcieLinkBytes)
        return (int) std::clamp<uint64_t>(kFetchScratchFastBytes / max_blob_bytes, 16ull, 32ull);
    return (int) std::clamp<uint64_t>(kFetchScratchDefaultBytes / max_blob_bytes, 6ull, 12ull);
}

/// Planned non-evicting PCIe fetch-scratch bank geometry (`banks` in {0, 1, 2}, `bank_bytes` 256-byte aligned).
struct FetchScratchPlan {
    int banks = 0;
    uint64_t bank_bytes = 0;
};

/// Sizes a non-evicting PCIe fetch-scratch arena from post-slot free device memory `avail` (after floor, planned
/// extension slots, and headroom). Prefers 2 double-buffered banks of `want_bank` bytes; shrinks 2 banks down to
/// `min_bank` (`min(want_bank, 4 * max_blob)`) when `allow_shrink_two_banks` is true, else falls back to 1 bank.
inline FetchScratchPlan plan_fetch_scratch(uint64_t avail, uint64_t want_bank, uint64_t max_blob,
                                           bool allow_shrink_two_banks) {
    if (max_blob == 0 || want_bank < max_blob) return {};
    const uint64_t aligned_want = want_bank & ~uint64_t(255u);
    if (aligned_want < max_blob) return {};
    const uint64_t min_bank = std::min<uint64_t>(aligned_want, uint64_t{4} * max_blob);
    if (avail >= 2 * aligned_want) return {2, aligned_want};
    if (allow_shrink_two_banks && avail >= 2 * min_bank) return {2, (avail / 2) & ~uint64_t(255u)};
    if (avail >= aligned_want) return {1, aligned_want};
    if (avail >= min_bank) return {1, avail & ~uint64_t(255u)};
    return {};
}

/// Per-bank baseline ceiling (`kFetchScratchDefaultBytes`, [6, 12] slots) targeted by standard PCIe fetch scratch.
inline uint64_t baseline_fetch_scratch_bank(uint64_t want_bank, uint64_t max_blob) {
    if (max_blob == 0 || want_bank < max_blob) return 0;
    const uint64_t base_slots = std::clamp<uint64_t>(kFetchScratchDefaultBytes / max_blob, 6ull, 12ull);
    const uint64_t base_bank = (base_slots * max_blob) & ~uint64_t(255u);
    return std::min(want_bank & ~uint64_t(255u), base_bank);
}

/// Extra VRAM `plan_ext()` and `replan()` hold back above `reserve_ + modules_ + free_floor_` so enlarged fast-PCIe
/// fetch scratch (`want_bank > baseline`) gets 2 full banks without carving into `reserve_` or `modules_`. Returns 0
/// for standard baseline-sized scratch so non-enlarged slot counts stay unchanged.
inline uint64_t fetch_scratch_ext_reserve(uint64_t want_bank, uint64_t max_blob) {
    if (max_blob == 0 || want_bank < max_blob) return 0;
    const uint64_t aligned_want = want_bank & ~uint64_t(255u);
    const uint64_t base_bank = baseline_fetch_scratch_bank(aligned_want, max_blob);
    return aligned_want > base_bank ? 2 * aligned_want : 0;
}

/// Plans non-evicting PCIe fetch scratch from `free_b` while protecting `reserve_room` (`reserve_ + modules_` before
/// first decode, `reserve_` after) for any sizing above the baseline bank ceiling. Standard baseline-sized scratch
/// keeps the `free_floor + headroom + ext_reserve` floor; enlarged scratch sizes strictly from surplus above
/// `free_floor + ext_reserve + max(headroom, reserve_room)`, falling back to the baseline plan only if surplus cannot
/// match baseline.
inline FetchScratchPlan plan_fetch_scratch_budgeted(uint64_t free_b, uint64_t free_floor, uint64_t headroom,
                                                    uint64_t ext_reserve, uint64_t reserve_room,
                                                    uint64_t want_bank, uint64_t max_blob,
                                                    bool allow_shrink_two_banks) {
    if (max_blob == 0 || want_bank < max_blob) return {};
    const uint64_t aligned_want = want_bank & ~uint64_t(255u);
    const uint64_t base_bank = baseline_fetch_scratch_bank(aligned_want, max_blob);
    const uint64_t base_keep = free_floor + headroom + ext_reserve;
    const uint64_t avail_base = free_b > base_keep ? free_b - base_keep : 0;
    if (aligned_want <= base_bank)
        return plan_fetch_scratch(avail_base, aligned_want, max_blob, allow_shrink_two_banks);
    const uint64_t surplus_keep = free_floor + ext_reserve + std::max(headroom, reserve_room);
    const uint64_t avail_surplus = free_b > surplus_keep ? free_b - surplus_keep : 0;
    const FetchScratchPlan surplus_plan =
        plan_fetch_scratch(avail_surplus, aligned_want, max_blob, allow_shrink_two_banks);
    const FetchScratchPlan base_plan =
        plan_fetch_scratch(avail_base, base_bank, max_blob, allow_shrink_two_banks);
    const uint64_t surplus_total = (uint64_t) surplus_plan.banks * surplus_plan.bank_bytes;
    const uint64_t base_total = (uint64_t) base_plan.banks * base_plan.bank_bytes;
    if (surplus_plan.banks > 0 &&
        (surplus_plan.bank_bytes > base_plan.bank_bytes ||
         (surplus_plan.bank_bytes == base_plan.bank_bytes && surplus_total >= base_total)))
        return surplus_plan;
    return base_plan;
}

/// Threshold and Wave-1 size for 2-wave pipelined H2D miss fetching: when a layer fetches at least
/// `kFetchWave2MinCount` experts over PCIe, Wave 1 transfers `kFetchWave1Count` experts and signals early so GPU
/// compute overlaps Wave 2's remaining PCIe transfers.
constexpr int kFetchWave2MinCount = 6;
constexpr int kFetchWave1Count = 4;

/// Returns the Wave 1 expert count for 2-wave pipelined H2D fetching, or `0` when single-wave fetching applies.
inline int fetch_wave1_count(int n_h2d, int min_count = kFetchWave2MinCount, int wave1_target = kFetchWave1Count) {
    if (min_count < 2 || wave1_target < 1 || n_h2d < min_count) return 0;
    return wave1_target < n_h2d ? wave1_target : n_h2d - 1;
}

/// Maximum predicted experts prefetched per layer ahead of attention: bounds head-of-line transfer exposure to the
/// attention overlap window so false positives never stall true misses queued later on the FIFO fetch stream.
constexpr int kPrefetchMaxExperts = 2;

/// Target H2D overlap window (ms) for speculative pre-attention prefetch.
constexpr double kPrefetchWindowMs = 0.55;

/// Byte budget of one `fetch_scratch_` bank reserved for speculative lookahead prefetch: bounded by at most
/// `max_experts` experts (capped at `kPrefetchMaxExperts`), at most half the bank when the bank holds >= 2 blobs
/// (leaving room for unpredicted true misses without spilling into a second chunk), and — when measured H2D time
/// `bus_ms_per_mib > 0` — the bytes transferable within `kPrefetchWindowMs`.
inline uint64_t prefetch_byte_budget(uint64_t bank_bytes, uint64_t max_blob_bytes, double bus_ms_per_mib = 0.0,
                                     int max_experts = kPrefetchMaxExperts) {
    if (bank_bytes == 0 || max_blob_bytes == 0 || bank_bytes < max_blob_bytes || max_experts <= 0) return 0;
    const uint64_t aligned_bank = bank_bytes & ~uint64_t(255u);
    const uint64_t one_blob = (max_blob_bytes + 255ull) & ~uint64_t(255u);
    if (aligned_bank < one_blob) return 0;
    const int cap_n = std::min(max_experts, kPrefetchMaxExperts);
    const uint64_t count_cap = (uint64_t) cap_n * one_blob;
    const uint64_t half_bank = (aligned_bank / 2ull) & ~uint64_t(255u);
    const uint64_t bank_cap = std::min(aligned_bank, std::max(half_bank, one_blob));
    uint64_t budget = std::min(bank_cap, count_cap);
    if (bus_ms_per_mib > 0.0) {
        const double mib = kPrefetchWindowMs / bus_ms_per_mib;
        if (mib <= 0.0) return 0;
        const uint64_t time_cap = ((uint64_t) (mib * (1024.0 * 1024.0))) & ~uint64_t(255u);
        if (time_cap < one_blob) return 0;
        budget = std::min(budget, time_cap);
    }
    return budget >= max_blob_bytes ? budget : 0;
}

/// Online rolling hit-rate throttle for speculative pre-attention expert prefetch. Tracks recent `(issued, hits)`
/// outcomes with power-of-two halving: starts conservatively at 1 expert during warmup, opens to `kPrefetchMaxExperts`
/// at >= 50% hit rate, throttles to 1 expert in [25%, 50%), and pauses with exponential cooldown backoff below 25%,
/// re-probing conservatively with 1 expert once cooldown expires.
struct PrefetchController {
    static constexpr uint32_t kWarmupIssued = 8;
    static constexpr uint32_t kDecayThreshold = 32;
    static constexpr uint32_t kCooldownMin = 64;
    static constexpr uint32_t kCooldownMax = 256;

    uint32_t win_issued = 0;
    uint32_t win_hits = 0;
    uint32_t cooldown = 0;
    uint32_t backoff = kCooldownMin;
    bool probing = false;

    int peek_cap() const noexcept {
        if (cooldown > 0) return 0;
        if (probing) return 1;
        if (win_issued < kWarmupIssued) return 1;
        if (win_hits * 2u >= win_issued) return kPrefetchMaxExperts;
        if (win_hits * 4u >= win_issued) return 1;
        return 0;
    }

    int next_cap() noexcept {
        if (cooldown > 0) {
            --cooldown;
            if (cooldown == 0) probing = true;
            return 0;
        }
        return peek_cap();
    }

    void observe(int issued, int hits) noexcept {
        if (issued <= 0) return;
        const uint32_t iss = (uint32_t) issued;
        const uint32_t h = (uint32_t) std::clamp(hits, 0, issued);
        if (probing) {
            probing = false;
            if (h > 0) {
                backoff = kCooldownMin;
                cooldown = 0;
                win_issued = 3;
                win_hits = 1;
            } else {
                backoff = std::min(backoff * 2u, kCooldownMax);
                cooldown = backoff;
            }
            return;
        }
        win_issued += iss;
        win_hits += h;
        if (win_issued > kDecayThreshold) {
            win_issued >>= 1;
            win_hits >>= 1;
        }
        if (win_issued >= kWarmupIssued && win_hits * 4u < win_issued) {
            cooldown = backoff;
        } else if (win_issued >= kWarmupIssued && win_hits * 2u >= win_issued) {
            backoff = kCooldownMin;
        }
    }
};

/// The second card's share is queued before its plan, so its grouped kernels run this many groups side by side and stride
/// over the rest: about the experts a window of `n_tok` rows sends it.
inline int64_t peer_groups(int n_tok) { return 2 * (int64_t) n_tok + 1; }

/// Copies of at most kPieceBytes needed for `bytes`.
inline int pieces(uint64_t bytes) { return (int) ((bytes + kPieceBytes - 1) / kPieceBytes); }

/// Room to hold back beside `free_floor` when an operation needs `base + max(margin, free_floor)` rather than
/// `base + margin + free_floor` (avoids double-counting a fixed safety margin against `--vram-reserve-mib`).
inline uint64_t effective_margin_room(uint64_t base, uint64_t margin, uint64_t free_floor) {
    return base + (margin > free_floor ? margin - free_floor : 0);
}

/// Slots per layer that fit in `free_bytes` with `keep` left free; at most `most`.
inline int64_t slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
    if (free_bytes <= keep || one_each == 0 || most <= 0) return 0;
    const uint64_t n = (free_bytes - keep) / one_each;
    return n < (uint64_t) most ? (int64_t) n : most;
}

/// Copies-only slots per layer that fit in `free_bytes` with `keep + soft_beside` left free when at least `top_k`
/// slots still fit; otherwise falls back to leaving `keep` free so tight cards still open in copies-only mode.
inline int64_t copies_slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t soft_beside, uint64_t one_each,
                                   int64_t most, int top_k) {
    if (soft_beside > 0) {
        const int64_t soft = slots_beside(free_bytes, keep + soft_beside, one_each, most);
        if (soft >= std::max(top_k, 1)) return soft;
    }
    return slots_beside(free_bytes, keep, one_each, most);
}

/// Homes per layer that fit in `free_bytes` with `keep` left free and `per_off` more for each of the `most` experts a layer
/// leaves off the card (a prompt's staging of it): h one_each + (most - h) per_off + keep <= free_bytes. A home that
/// takes no more than the staging it spares fits none, as with no room.
inline int64_t homes_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, uint64_t per_off, int64_t most) {
    if (most <= 0 || (per_off > 0 && per_off >= one_each)) return 0;
    return slots_beside(free_bytes, keep + (uint64_t) most * per_off, one_each - per_off, most);
}

/// Extra slots per layer beside `per_layer` open ones: what `free_bytes` holds above the tier's own room (`room`) and the
/// reserve (`floor`), within the expert count and the slot cap (`cap` < 0: none).
inline int64_t grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int64_t cap) {
    const int64_t limit = cap >= 0 && cap < n_expert ? cap : n_expert;
    return slots_beside(free_bytes, room + floor, one_each, limit - per_layer);
}

/// The bytes of a KV floor held before the tier opens that an arrangement counts free: the floor (`floor_bytes`), at most
/// one whole-context conversation (`one_conv`) and the caches' share of the room the arrangement leaves (`caches`), never
/// the kernel modules' part of that room (`beside` less `modules`). Prompt workspaces cannot live in a floor's pages, so
/// room that holds workspaces alone counts none of it.
inline uint64_t kv_floor_credit(uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside, uint64_t modules) {
    const uint64_t room = beside > modules ? beside - modules : 0;
    return std::min(std::min(floor_bytes, one_conv), std::min(caches, room));
}

/// Whether a tier of `base` + `ext` slots per layer honours an exact count of `asked` per layer (`asked` <= 0: auto,
/// anything goes). The plan caps its slots at the count, so fewer than it means the card could not hold it.
inline bool holds_exact(int64_t asked, int64_t base, int64_t ext) { return asked <= 0 || base + ext >= asked; }

/// Slots per layer a lent arena opens again with: all `lent` when they fit above the reserve, else what fits above the
/// tier's own room and the reserve.
inline int64_t reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
    const int64_t whole = slots_beside(free_bytes, floor, one_each, lent);
    return whole == lent ? lent : slots_beside(free_bytes, room + floor, one_each, lent);
}

/// One dynamic slot considered as a victim for prefill-histogram warming (free of CUDA so CPU tests drive it).
struct PrefillWarmSlot {
    int32_t slot = -1;
    int32_t owner = -1;
    uint64_t cap = 0;
    bool busy = false;
};

/// One planned prefill-warm swap: promote `incoming` (pinned RAM expert) into dynamic `slot`, evicting `evicted`.
struct PrefillWarmSwap {
    int32_t slot = -1;
    int32_t incoming = -1;
    int32_t evicted = -1;
};

/// Plans dynamic-slot swaps for one layer from a prefill routing histogram `hrow` ([n_expert]): promotes the hottest
/// pinned non-resident experts into cold (`looks == 0`) occupied slots in `dyn_slots` whose current owner has strictly
/// lower histogram mass and whose capacity fits `blob_bytes[incoming]`. Ties among candidate victims break by lowest
/// histogram mass, tightest fitting slot capacity, then oldest LRU `stamp`. Strictly respects `frozen` (no-op),
/// never touches slots outside `dyn_slots` (protecting permanent homes), and caps output at `max_swaps` (0: uncapped).
inline std::vector<PrefillWarmSwap> plan_prefill_warm_swaps(
    bool frozen, int n_expert, const float* hrow, const uint8_t* eligible, const uint64_t* blob_bytes,
    const uint16_t* looks, const uint64_t* stamp, const std::vector<PrefillWarmSlot>& dyn_slots, size_t max_swaps = 0) {
    std::vector<PrefillWarmSwap> out;
    if (frozen || !hrow || !eligible || !blob_bytes || !stamp || n_expert <= 0 || dyn_slots.empty()) return out;
    std::vector<int32_t> cands;
    for (int e = 0; e < n_expert; ++e) {
        const float h = hrow[(size_t) e];
        if (std::isfinite(h) && h > 0.0f && eligible[(size_t) e]) cands.push_back(e);
    }
    if (cands.empty()) return out;
    std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
        return hrow[(size_t) a] > hrow[(size_t) b];
    });
    std::vector<uint8_t> taken(dyn_slots.size(), 0);
    for (int32_t e : cands) {
        if (max_swaps > 0 && out.size() >= max_swaps) break;
        const float he = hrow[(size_t) e];
        const uint64_t need = blob_bytes[(size_t) e];
        size_t best_idx = dyn_slots.size();
        float best_h = he;
        uint64_t best_cap = ~0ull;
        uint64_t best_st = ~0ull;
        for (size_t i = 0; i < dyn_slots.size(); ++i) {
            if (taken[i] || dyn_slots[i].busy) continue;
            const int32_t o = dyn_slots[i].owner;
            if (o < 0 || o >= n_expert) continue;
            if (looks && looks[(size_t) o] != 0) continue;
            const uint64_t cap = dyn_slots[i].cap;
            if (cap < need) continue;
            const float ho_raw = hrow[(size_t) o];
            const float ho = std::isfinite(ho_raw) ? ho_raw : 0.0f;
            if (!(ho < he)) continue;
            const uint64_t st = stamp[(size_t) o];
            bool take = false;
            if (best_idx == dyn_slots.size()) take = true;
            else if (ho != best_h) take = ho < best_h;
            else if (cap != best_cap) take = cap < best_cap;
            else take = st < best_st;
            if (take) {
                best_idx = i;
                best_h = ho;
                best_cap = cap;
                best_st = st;
            }
        }
        if (best_idx == dyn_slots.size()) continue;
        taken[best_idx] = 1;
        out.push_back({dyn_slots[best_idx].slot, e, dyn_slots[best_idx].owner});
    }
    return out;
}

/// Seeds per-layer lookup counts (`looks`, up to `[1, kLookCap / 2]`) and optional admission use counts (`uses`, up to
/// `admit_uses - 1` for top prompt-hot experts at or above half peak frequency) from a prefill routing histogram `hrow`.
/// Monotonic (never decreases existing counts) and a strict no-op when `frozen` is true.
inline void seed_prefill_counts(bool frozen, int n_expert, const float* hrow, uint16_t* looks, uint16_t* uses,
                                int admit_uses) {
    if (frozen || !hrow || n_expert <= 0 || (!looks && !uses)) return;
    float max_h = 0.0f;
    for (int e = 0; e < n_expert; ++e) {
        const float h = hrow[(size_t) e];
        if (std::isfinite(h) && h > max_h) max_h = h;
    }
    if (max_h <= 0.0f) return;
    const uint16_t look_cap = std::max<uint16_t>(1, kLookCap / 2);
    const uint16_t hot_thresh = std::max<uint16_t>(1, (uint16_t) ((look_cap + 1) / 2));
    const uint16_t use_seed = admit_uses > 1 ? (uint16_t) (admit_uses - 1) : 0;
    for (int e = 0; e < n_expert; ++e) {
        const float h = hrow[(size_t) e];
        if (!std::isfinite(h) || h <= 0.0f) continue;
        const uint16_t seeded =
            (uint16_t) std::clamp<int>((int) ((h / max_h) * (float) look_cap + 0.5f), 1, (int) look_cap);
        if (looks && looks[(size_t) e] < seeded) looks[(size_t) e] = seeded;
        if (uses && use_seed > 0 && seeded >= hot_thresh && uses[(size_t) e] < use_seed) uses[(size_t) e] = use_seed;
    }
}

/// The pinned expert of a layer to give up: the least recently used one not in `busy[0..n_busy)`; ties to the lowest id.
/// `idx[e] >= 0` marks pinned experts, `stamp[e]` the last use. Returns -1 when none qualifies.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy) {
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || stamp[e] < stamp[best]) best = e;
    }
    return best;
}

}  // namespace basalt::core::policy
