// src/models/deepseek41/prefill_ffn_stq.cpp - PrefillFfnImpl routed_stq, the STQ/EXL3 routed path.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "models/deepseek41/prefill_stq_plan.hpp"

namespace basalt::models::deepseek41 {

// STQ / EXL3 routed experts over a prompt chunk: supports single- and 3-way dual-peer offload; small experts run
// batched fused `exl3_expert_grouped_v8` (VRAM resident first, then staged ring waves), large experts run VRAM-first
// / ring-interleaved double-buffered FP16 dequant on `dq_st_` + cuBLAS GEMMs on `st`, while `copy_` streams RAM
// experts into a multi-slot staging ring and blind-prefetches layer `il + 1` once layer `il`'s copies are queued.
bool PrefillFfnImpl::routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out,
                                cudaStream_t st, std::string& err) {
    struct StqRingErrorGuard {
        PrefillFfnImpl* self = nullptr;
        cudaStream_t st = nullptr;
        bool armed = false;
        ~StqRingErrorGuard() {
            if (!armed || !self) return;
            armed = false;
            if (st) cudaStreamSynchronize(st);
            self->reset_stq_ring(/*sync_streams=*/true);
        }
        void disarm() { armed = false; }
    } ring_guard{this, st, true};

    const int K = g_.n_used, NE = g_.n_expert, n = g_.n_embd, ff = g_.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int tl = il - tier_lo_;
    // --gpu-mode peer / split: a long chunk hands an external peer card and/or a borrowed split partner card their
    // resident and priced shares of experts; under ~64 tokens the per-layer x-copy and return cost more than parallel
    // products save. When both peers are open on a split layer, all three GPUs compute in parallel.
    StqPeerPrefill* ext_sp = T >= 64 ? stq_ext_peer_for(tl) : nullptr;
    if (ext_sp && T > ext_sp->max_tokens()) ext_sp = nullptr;
    StqPeerPrefill* split_sp = T >= 64 ? split_stq_ : nullptr;
    if (split_sp && T > split_sp->max_tokens()) split_sp = nullptr;
    const bool dual_peer = (ext_sp != nullptr && split_sp != nullptr);
    StqPeerPrefill* const single_sp = dual_peer ? nullptr : (ext_sp ? ext_sp : split_sp);
    const bool single_is_split = (single_sp != nullptr && single_sp == split_sp);
    bool x_pre_staged = false, x_pre_scaled = false;
    if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
        cudaEventSynchronize(ids_ev_out_);
        x_pre_staged = ids_x_f16_ready_;
        x_pre_scaled = ids_x_f16_scaled_;
        ids_staged_layer_ = -1;
        ids_x_f16_ready_ = false;
        ids_x_f16_scaled_ = false;
    } else {
        cudaStreamSynchronize(st);
        basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
    }
    const int buf = il & 1;
    cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    bool unique_tok = true;
    for (int p = 0; p < T * K; ++p) {
        if (h_ids_[p] < 0 || h_ids_[p] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        auto& v = by[(size_t) h_ids_[p]];
        if (!v.empty() && v.back() / K == p / K) unique_tok = false;
        v.push_back(p);
    }
    record_route_hist(il, T, by);
    std::vector<StqActiveExp> res_small, other, ext_list, split_list, ram_list, overflow_list;
    double main_bytes = 0;
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        StqActiveExp ae;
        ae.e = e;
        ae.ne = (int64_t) by[(size_t) e].size();
        ae.L = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), n, ff);
        ae.ebytes = el.blob_size(e);
        if (ae.L.bytes != ae.ebytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert " + std::to_string(e) +
                  " blob size does not match STQ layout";
            return false;
        }
        if (tier_) ae.src = tier_->locate(tl, e);
        if (dual_peer) {
            if (ae.src.peer) {
                ext_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {
                ae.from_ram = true;
                ram_list.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows) {
                res_small.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.ne > kStqFusedRows) {
                const uint8_t* pb = tier_ ? tier_->pinned_blob(tl, e) : nullptr;
                ae.peer_blob = pb ? pb : ae.src.dev;
                ae.peer_on_main = (pb == nullptr);
                ae.from_ram = false;
                overflow_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;
            other.push_back(ae);
            continue;
        }
        if (single_sp) {
            if (ae.src.peer) {
                if (!single_is_split) {
                    ext_list.push_back(ae);
                    continue;
                }
                // External peer StqPeerPrefill is unavailable; main stages this peer-resident blob via P2P.
                main_bytes += (double) ae.ebytes;
                other.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {   // RAM-only experts: the second card may take a priced share
                ae.from_ram = true;
                ram_list.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows) {
                res_small.push_back(ae);
                continue;
            }
            if (single_is_split && ae.src.dev && ae.ne > kStqFusedRows) {
                // Split mode: main VRAM experts can also be offloaded to the idle partner GPU; prefer the pinned RAM
                // copy (uses partner's own PCIe RX without contending with main) and fall back to P2P from main VRAM.
                const uint8_t* pb = tier_ ? tier_->pinned_blob(tl, e) : nullptr;
                ae.peer_blob = pb ? pb : ae.src.dev;
                ae.peer_on_main = (pb == nullptr);
                ae.from_ram = false;
                ram_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;   // the main card's link reads them from the file
            other.push_back(ae);
            continue;
        }
        if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows)
            res_small.push_back(ae);
        else
            other.push_back(ae);
    }

    auto exp_work = [](int64_t ne) -> double {
        return ne > kStqFusedRows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
    bool ext_use_reduce = false;
    bool split_use_reduce = false;

    if (dual_peer) {
        bool ext_f16_ok = false;
        bool split_f16_ok = false;
        if (x_f16_ != nullptr) {
            uint64_t fused_ext_bytes = 0;
            for (const StqActiveExp& ae : ext_list)
                if (ae.ne <= kStqFusedRows) fused_ext_bytes += ae.ebytes;
            uint64_t fused_ram_bytes = 0;
            for (const StqActiveExp& ae : ram_list)
                if (ae.ne <= kStqFusedRows) fused_ram_bytes += ae.ebytes;
            const uint64_t ext_fused_ram = ext_list.empty() ? fused_ram_bytes : 0;
            if (prefillp::stq_peer_prefer_f16_x(ext_sp->fp16_x_only(), fused_ext_bytes, ext_fused_ram, x_f16_bytes)) {
                if (fused_ext_bytes > 0) {
                    size_t dst_i = 0;
                    for (size_t i = 0; i < ext_list.size(); ++i) {
                        if (ext_list[i].ne <= kStqFusedRows) {
                            main_bytes += (double) ext_list[i].ebytes;
                            other.push_back(ext_list[i]);
                        } else {
                            ext_list[dst_i++] = ext_list[i];
                        }
                    }
                    ext_list.resize(dst_i);
                }
                ext_f16_ok = true;
            }
            split_f16_ok = prefillp::stq_peer_prefer_f16_x(split_sp->fp16_x_only(), 0, fused_ram_bytes, x_f16_bytes);
        }
        ext_use_reduce = (ext_sp->has_reduce() && unique_tok);
        split_use_reduce = (split_sp->has_reduce() && unique_tok);

        std::sort(ext_list.begin(), ext_list.end(),
                  [](const StqActiveExp& a, const StqActiveExp& b) { return a.ne > b.ne; });
        std::sort(overflow_list.begin(), overflow_list.end(), [&](const StqActiveExp& a, const StqActiveExp& b) {
            return split_use_reduce ? (a.ne > b.ne) : (a.ne < b.ne);
        });

        double main_work = 0.0;
        for (const StqActiveExp& ae : res_small) main_work += exp_work(ae.ne);
        for (const StqActiveExp& ae : other) main_work += exp_work(ae.ne);

        std::vector<prefillp::StqPeerItem> ext_items, ram_items, ov_items;
        ext_items.reserve(ext_list.size());
        ram_items.reserve(ram_list.size());
        ov_items.reserve(overflow_list.size());
        for (const StqActiveExp& ae : ext_list) ext_items.push_back({ae.ne, ae.ebytes, false});
        for (const StqActiveExp& ae : ram_list) ram_items.push_back({ae.ne, ae.ebytes, true});
        for (const StqActiveExp& ae : overflow_list) ov_items.push_back({ae.ne, ae.ebytes, false});

        const prefill::ShareRates* er = stq_ext_rates_for(tl);
        const prefill::ShareRates* sr = &split_stq_rates_;
        prefillp::DualPeerStqRates dr;
        dr.main_link = sr->link0 > 0.0 ? sr->link0 : (er ? er->link0 : 0.0);
        dr.main_rows = sr->rows0 > 0.0 ? sr->rows0 : (er ? er->rows0 : 0.0);
        dr.ext_link = er ? er->link1 : 0.0;
        dr.ext_rows = er ? er->rows1 : 0.0;
        dr.split_link = sr->link1;
        dr.split_rows = sr->rows1;

        const prefillp::DualPeerStqSplit split = prefillp::plan_dual_peer_stq_split(
            dr, T, n, kStqFusedRows, ext_f16_ok, split_f16_ok, ext_use_reduce, split_use_reduce,
            main_work, main_bytes, ext_items, ram_items, ov_items);

        if (split.pull_from_ext > 0) {
            other.insert(other.end(), ext_list.begin(), ext_list.begin() + (ptrdiff_t) split.pull_from_ext);
            ext_list.erase(ext_list.begin(), ext_list.begin() + (ptrdiff_t) split.pull_from_ext);
        }
        for (size_t i = 0; i < ram_list.size(); ++i) {
            const prefillp::StqDualPeerDst dst =
                i < split.ram_dst.size() ? split.ram_dst[i] : prefillp::StqDualPeerDst::Main;
            if (dst == prefillp::StqDualPeerDst::ExtPeer) ext_list.push_back(ram_list[i]);
            else if (dst == prefillp::StqDualPeerDst::SplitPeer) split_list.push_back(ram_list[i]);
            else other.push_back(ram_list[i]);
        }
        split_list.insert(split_list.end(), overflow_list.begin(),
                          overflow_list.begin() + (ptrdiff_t) split.overflow_to_split);
        other.insert(other.end(), overflow_list.begin() + (ptrdiff_t) split.overflow_to_split, overflow_list.end());
    } else if (single_sp && (!ram_list.empty() || !ext_list.empty())) {
        std::vector<StqActiveExp>& peer_list = single_is_split ? split_list : ext_list;
        const bool can_reduce = single_sp->has_reduce();
        const bool use_reduce = (can_reduce && unique_tok && peer_list.empty());
        if (single_is_split) split_use_reduce = use_reduce;
        else ext_use_reduce = use_reduce;
        // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list to unlock half-size FP16 x_copy only when
        // the FP16 x_copy byte savings outweigh both pulled peer blobs and any small RAM experts that should offload.
        bool peer_f16_ok = false;
        if (x_f16_ != nullptr) {
            uint64_t fused_peer_bytes = 0;
            for (const StqActiveExp& ae : peer_list)
                if (ae.ne <= kStqFusedRows) fused_peer_bytes += ae.ebytes;
            uint64_t fused_ram_bytes = 0;
            for (const StqActiveExp& ae : ram_list)
                if (ae.from_ram && ae.ne <= kStqFusedRows) fused_ram_bytes += ae.ebytes;
            if (prefillp::stq_peer_prefer_f16_x(single_sp->fp16_x_only(), fused_peer_bytes, fused_ram_bytes,
                                                x_f16_bytes)) {
                if (fused_peer_bytes > 0) {
                    size_t dst_i = 0;
                    for (size_t i = 0; i < peer_list.size(); ++i) {
                        if (peer_list[i].ne <= kStqFusedRows) {
                            main_bytes += (double) peer_list[i].ebytes;
                            other.push_back(peer_list[i]);
                        } else {
                            peer_list[dst_i++] = peer_list[i];
                        }
                    }
                    peer_list.resize(dst_i);
                }
                peer_f16_ok = true;
            }
        }
        const prefill::ShareRates* rates = single_is_split ? &split_stq_rates_ : stq_ext_rates_for(tl);
        if (rates) {
            std::vector<StqActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const StqActiveExp& ae : ram_list) {
                if (peer_f16_ok && ae.ne <= kStqFusedRows) {
                    if (ae.from_ram) main_bytes += (double) ae.ebytes;
                    other.push_back(ae);
                } else {
                    ram_elig.push_back(ae);
                }
            }
            std::sort(peer_list.begin(), peer_list.end(),
                      [](const StqActiveExp& a, const StqActiveExp& b) { return a.ne > b.ne; });
            if (use_reduce) {
                // With peer-side reduction, output P2P volume is fixed at [T], so offload RAM-only experts first and
                // largest-row experts first to maximize peer compute per transferred blob.
                std::sort(ram_elig.begin(), ram_elig.end(), [](const StqActiveExp& a, const StqActiveExp& b) {
                    if (a.from_ram != b.from_ram) return a.from_ram > b.from_ram;
                    return a.ne > b.ne;
                });
            } else {
                std::sort(ram_elig.begin(), ram_elig.end(),
                          [](const StqActiveExp& a, const StqActiveExp& b) { return a.ne < b.ne; });
            }

            double main_work = 0.0;
            for (const StqActiveExp& ae : res_small) main_work += exp_work(ae.ne);
            for (const StqActiveExp& ae : other) main_work += exp_work(ae.ne);

            std::vector<prefillp::StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const StqActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes, false});
            for (const StqActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes, ae.from_ram});

            const prefillp::StqPeerSplit split = prefillp::plan_stq_peer_split(
                rates->link0, rates->link1, rates->rows0, rates->rows1, T, n, kStqFusedRows, peer_f16_ok,
                main_work, main_bytes, p_items, r_items, use_reduce);
            if (split.pull_from_peer > 0) {
                other.insert(other.end(), peer_list.begin(),
                             peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
                peer_list.erase(peer_list.begin(), peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
            }
            peer_list.insert(peer_list.end(), ram_elig.begin(),
                             ram_elig.begin() + (ptrdiff_t) split.give_from_ram);
            other.insert(other.end(), ram_elig.begin() + (ptrdiff_t) split.give_from_ram, ram_elig.end());
        } else {
            other.insert(other.end(), ram_list.begin(), ram_list.end());
        }
    }

    // Partition `other` into `other_small`, `vram_large`, and `nonres_large` BEFORE `assign_main_rows` so every
    // batched `other_small` wave holds strictly contiguous row indices in `tok_all_` / `rows_`.
    std::vector<StqActiveExp> other_small, vram_large, nonres_large;
    other_small.reserve(other.size());
    vram_large.reserve(other.size());
    nonres_large.reserve(other.size());
    for (const StqActiveExp& ae : other) {
        if (ae.ne <= kStqFusedRows) other_small.push_back(ae);
        else if (ae.src.dev) vram_large.push_back(ae);
        else nonres_large.push_back(ae);
    }

    // Order `other_small` by readiness tier (VRAM -> prefetched ring hit in earliest-staged order -> remaining pinned
    // RAM -> peer -> file) so wave 0 runs with zero PCIe wait, grouping by layout then ascending row count and id.
    std::stable_sort(other_small.begin(), other_small.end(), [&](const StqActiveExp& a, const StqActiveExp& b) {
        auto tier_rank = [&](const StqActiveExp& x, uint64_t& hit_stamp) -> int {
            if (x.src.dev) return 0;
            const int s = stq_ring_.find_ready(il, x.e);
            if (s >= 0) {
                hit_stamp = stq_ring_.slot(s).stamp;
                return 1;
            }
            return 1 + static_cast<int>(prefillp::expert_readiness_tier(false, x.src.pinned != nullptr,
                                                                        x.src.peer != nullptr));
        };
        uint64_t sa = 0, sb = 0;
        const int ra = tier_rank(a, sa), rb = tier_rank(b, sb);
        if (ra != rb) return ra < rb;
        if (ra == 1 && sa != sb) return sa < sb;
        if (a.L.gu_type != b.L.gu_type) return a.L.gu_type < b.L.gu_type;
        if (a.L.d_type != b.L.d_type) return a.L.d_type < b.L.d_type;
        if (a.ne != b.ne) return a.ne < b.ne;
        return a.e < b.e;
    });

    // Order `vram_large` by layout (when batching dequant) then ascending row count and id; order `nonres_large` by
    // readiness tier (pinned RAM -> peer -> file), then layout and blind-prefetch key order (ring hits first).
    const bool group_large_rates = stq_dq_batch_ > 1;
    std::stable_sort(vram_large.begin(), vram_large.end(), [&](const StqActiveExp& a, const StqActiveExp& b) {
        if (group_large_rates) {
            if (a.L.gu_type != b.L.gu_type) return a.L.gu_type < b.L.gu_type;
            if (a.L.d_type != b.L.d_type) return a.L.d_type < b.L.d_type;
        }
        if (a.ne != b.ne) return a.ne < b.ne;
        return a.e < b.e;
    });
    std::stable_sort(nonres_large.begin(), nonres_large.end(), [&](const StqActiveExp& a, const StqActiveExp& b) {
        const uint8_t ta = static_cast<uint8_t>(
            prefillp::expert_readiness_tier(false, a.src.pinned != nullptr, a.src.peer != nullptr));
        const uint8_t tb = static_cast<uint8_t>(
            prefillp::expert_readiness_tier(false, b.src.pinned != nullptr, b.src.peer != nullptr));
        if (ta != tb) return ta < tb;
        if (a.L.gu_type != b.L.gu_type) return a.L.gu_type < b.L.gu_type;
        if (a.L.d_type != b.L.d_type) return a.L.d_type < b.L.d_type;
        const int sa = stq_ring_.find_ready(il, a.e), sb = stq_ring_.find_ready(il, b.e);
        if ((sa >= 0) != (sb >= 0)) return sa >= 0;
        if (sa >= 0 && sb >= 0 && stq_ring_.slot(sa).stamp != stq_ring_.slot(sb).stamp)
            return stq_ring_.slot(sa).stamp < stq_ring_.slot(sb).stamp;
        return a.e < b.e;
    });

    int32_t main_tok_n = 0;
    int64_t row_cursor = 0;
    auto assign_main_rows = [&](std::vector<StqActiveExp>& list) {
        for (StqActiveExp& ae : list) {
            ae.pos = main_tok_n;
            for (int32_t p : by[(size_t) ae.e]) {
                map_h[(size_t) p] = main_tok_n;
                tok_h[main_tok_n++] = p / K;
            }
        }
        row_cursor = main_tok_n;
    };
    assign_main_rows(res_small);
    assign_main_rows(other_small);
    assign_main_rows(vram_large);
    assign_main_rows(nonres_large);

    auto prepare_peer_rows = [&](std::vector<StqActiveExp>& list, bool use_reduce, bool& reduce_out, int64_t& peer_pos,
                                 float*& acc_dev, std::vector<int32_t>& p_tok, std::vector<int32_t>& p_pair) {
        reduce_out = false;
        peer_pos = row_cursor;
        acc_dev = nullptr;
        if (list.empty()) return;
        int64_t peer_rows = 0;
        for (const StqActiveExp& ae : list) peer_rows += ae.ne;
        reduce_out = (use_reduce && peer_rows > T);
        p_tok.reserve((size_t) peer_rows);
        if (reduce_out) {
            acc_dev = rows_ + (size_t) peer_pos * (size_t) n;
            p_pair.reserve((size_t) peer_rows);
            for (StqActiveExp& ae : list) {
                ae.pos = (int64_t) p_tok.size();
                for (int32_t p : by[(size_t) ae.e]) {
                    map_h[(size_t) p] = -1;
                    p_tok.push_back(p / K);
                    p_pair.push_back(p);
                }
            }
            row_cursor += T;
        } else {
            for (StqActiveExp& ae : list) {
                ae.pos = (int64_t) p_tok.size();
                for (int32_t p : by[(size_t) ae.e]) {
                    map_h[(size_t) p] = (int32_t) row_cursor++;
                    p_tok.push_back(p / K);
                }
            }
        }
    };

    bool ext_reduce_out = false, split_reduce_out = false;
    int64_t ext_pos = 0, split_pos = 0;
    float *ext_acc_dev = nullptr, *split_acc_dev = nullptr;
    std::vector<int32_t> ext_tok, ext_pair, split_tok, split_pair;
    if (ext_sp) prepare_peer_rows(ext_list, ext_use_reduce, ext_reduce_out, ext_pos, ext_acc_dev, ext_tok, ext_pair);
    if (split_sp)
        prepare_peer_rows(split_list, split_use_reduce, split_reduce_out, split_pos, split_acc_dev, split_tok, split_pair);

    if (main_tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) main_tok_n * 4, cudaMemcpyHostToDevice, st);
    if (T * K > 0) cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (cublasSetStream(blas_, st) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(blas_, blas_ws_, prefillp::kStqCublasWorkspace) != CUBLAS_STATUS_SUCCESS) {
        err = "deepseek41: cublasSetStream/Workspace failed in STQ prefill";
        return false;
    }
    const float one = 1.0f, zero = 0.0f;
    const uint16_t h_one = 0x3c00u, h_zero = 0x0000u;
    const float limit = g_.clamp_exp[(size_t) il];
    auto* const x_f16 = (uint16_t*) xq1_;
    auto* const h_f16 = (uint16_t*) xq2_;
    namespace sf16 = basalt::prefill::stq_fp16;
    const sf16::StqPrefillPath stq_path =
        sf16::select_stq_prefill_path(n, ff, limit, m_.tiers().reproducible, sf16::device_cc_cached(device_));
    const bool want_scaled_x = (stq_path != sf16::StqPrefillPath::CublasF32 && x_scale_ != nullptr);
    if (x_f16_ && (!vram_large.empty() || !nonres_large.empty() || !ext_list.empty() || !split_list.empty())) {
        if (want_scaled_x) {
            if (!x_pre_staged || !x_pre_scaled) {
                sf16::cast_f32_to_f16_rowscaled(x, x_f16_, x_scale_, T, n, st);
                x_pre_staged = false;
            }
        } else if (!x_pre_staged || x_pre_scaled) {
            cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) n, st);
            x_pre_staged = false;
        }
    }

    // Start peer GPUs asynchronously before queueing main-card phases so all active GPUs overlap; when x_f16_ was
    // pre-staged before shared(), pass x_f16_ev_ so both peers start while shared() runs.
    StqPeerGuard ext_pj, split_pj;
    auto launch_peer = [&](StqPeerPrefill* peer_sp, bool is_ext, const std::vector<StqActiveExp>& list, bool reduce_out,
                           int64_t peer_pos, const std::vector<int32_t>& p_tok, const std::vector<int32_t>& p_pair,
                           StqPeerGuard& guard) -> bool {
        if (!peer_sp || list.empty()) return true;
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(list.size());
        for (const StqActiveExp& ae : list) {
            StqPeerPrefill::Expert pe;
            if (is_ext && ae.src.peer) {
                pe.blob = ae.src.peer;
                pe.on_peer = true;
            } else if (ae.src.pinned) {
                pe.blob = ae.src.pinned;
            } else {
                pe.blob = ae.peer_blob;
                pe.on_main = ae.peer_on_main;
            }
            pe.L = ae.L;
            pe.ebytes = ae.ebytes;
            pe.tok = p_tok.data() + ae.pos;
            pe.pair = reduce_out ? (p_pair.data() + ae.pos) : nullptr;
            pe.n = (int) ae.ne;
            pe.out_off = reduce_out ? 0 : ae.pos;
            peer_ex.push_back(pe);
        }
        if (!peer_sp->run(x, T, limit, peer_ex, rows_ + (size_t) peer_pos * (size_t) n, st, err, x_f16_,
                          reduce_out ? w : nullptr, reduce_out ? T * K : 0, x_pre_staged ? (void*) x_f16_ev_ : nullptr,
                          want_scaled_x ? x_scale_ : nullptr))
            return false;
        guard.sp = peer_sp;
        guard.stream = st;
        guard.armed = true;
        return true;
    };
    if (!launch_peer(ext_sp, /*is_ext=*/true, ext_list, ext_reduce_out, ext_pos, ext_tok, ext_pair, ext_pj))
        return false;
    if (!launch_peer(split_sp, /*is_ext=*/false, split_list, split_reduce_out, split_pos, split_tok, split_pair, split_pj))
        return false;

    // Build exact lookahead queue of pinned-RAM experts for layer `il` (in consumption order) and free any
    // prefetched slots that turned out unused or peer-offloaded so `copy_` immediately tops up the ring during Phase 1.
    std::vector<uint8_t> needed_ram((size_t) NE, 0);
    std::vector<const StqActiveExp*> ram_queue;
    ram_queue.reserve(other_small.size() + nonres_large.size());
    size_t rem_unpinned_nonres = 0;
    for (const StqActiveExp& ae : other_small) {
        if (!ae.src.dev && ae.src.pinned) {
            needed_ram[(size_t) ae.e] = 1;
            ram_queue.push_back(&ae);
        } else if (!ae.src.dev) {
            ++rem_unpinned_nonres;
        }
    }
    for (const StqActiveExp& ae : nonres_large) {
        if (ae.src.pinned) {
            needed_ram[(size_t) ae.e] = 1;
            ram_queue.push_back(&ae);
        } else {
            ++rem_unpinned_nonres;
        }
    }
    stq_ring_.invalidate_unused(il, needed_ram);
    size_t ram_q_pos = 0;
    std::vector<uint8_t> consumed_exp((size_t) NE, 0);
    auto pump_prefetch = [&]() {
        while (ram_q_pos < ram_queue.size()) {
            const StqActiveExp* cand = ram_queue[ram_q_pos];
            if (consumed_exp[(size_t) cand->e] || stq_ring_.contains(il, cand->e)) {
                ++ram_q_pos;
                continue;
            }
            const int s = stq_ring_.acquire_prefetch(il, il, cand->e);
            if (s < 0) return;
            cudaStreamWaitEvent(copy_, stq_ring_free_[(size_t) s], 0);
            cudaMemcpyAsync(stq_ring_ptr(s), cand->src.pinned, (size_t) cand->ebytes, cudaMemcpyHostToDevice, copy_);
            cudaEventRecord(stq_ring_ready_[(size_t) s], copy_);
            ++ram_q_pos;
        }
        if (ram_q_pos >= ram_queue.size() && rem_unpinned_nonres == 0)
            prefetch_stq_layer(il + 1, /*keep_layer=*/il);
    };
    pump_prefetch();

    // Phase 1: batch all VRAM-resident small experts (ne <= kStqFusedRows) into chunked exl3_expert_grouped_v8
    // launches using `gu_` as zero-extra-VRAM scratch (strictly ordered on `st` before Phase 2b touches `gu_`).
    size_t v8_plan_off = 0;
    if (!res_small.empty()) {
        std::vector<uint64_t> blob_ptrs;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && batch_rows + res_small[b1].ne <= stq_v8_max_rows_) {
                batch_rows += res_small[b1].ne;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            blob_ptrs.resize((size_t) ng);
            for (int g = 0; g < ng; ++g) blob_ptrs[(size_t) g] = (uint64_t) res_small[b0 + (size_t) g].src.dev;
            if (!launch_stq_v8_batch(&res_small[b0], blob_ptrs.data(), ng, buf, v8_plan_off, limit, x, st, err))
                return false;
            b0 = b1;
        }
    }

    // Phase 2a: small non-resident experts (ne <= kStqFusedRows), batched per ring wave into `exl3_expert_grouped_v8`
    // so H2D staging of wave k+1 overlaps fused execution of wave k.
    if (!other_small.empty()) {
        if (stq_v8_max_rows_ >= kStqFusedRows) {
            const int wave_stage_cap = std::max(1, stq_ring_.capacity() / 2);
            std::vector<int> slot_ids;
            std::vector<uint64_t> blob_ptrs;
            for (size_t b0 = 0; b0 < other_small.size();) {
                size_t b1 = b0;
                int64_t batch_rows = 0;
                int n_staged = 0, n_file = 0;
                while (b1 < other_small.size()) {
                    const StqActiveExp& cand = other_small[b1];
                    const bool need_stage = cand.src.dev == nullptr;
                    const bool from_file =
                        need_stage && !cand.src.pinned && !(cand.src.peer && tier_ && tier_->peer_for(tl));
                    if (b1 > b0 && batch_rows + cand.ne > stq_v8_max_rows_) break;
                    if (need_stage && n_staged + 1 > wave_stage_cap) break;
                    if (from_file && n_file + 1 > 1) break;
                    batch_rows += cand.ne;
                    if (need_stage) ++n_staged;
                    if (from_file) ++n_file;
                    ++b1;
                }
                const int ng = (int) (b1 - b0);
                slot_ids.assign((size_t) ng, -1);
                blob_ptrs.resize((size_t) ng);
                // Pass 1: claim all prefetched ring hits before acquiring miss slots so hits cannot be evicted.
                for (int g = 0; g < ng; ++g) {
                    const StqActiveExp& ae = other_small[b0 + (size_t) g];
                    consumed_exp[(size_t) ae.e] = 1;
                    if (!ae.src.dev && !ae.src.pinned && rem_unpinned_nonres > 0) --rem_unpinned_nonres;
                    if (ae.src.dev) {
                        blob_ptrs[(size_t) g] = (uint64_t) ae.src.dev;
                    } else {
                        slot_ids[(size_t) g] = stq_ring_.claim(il, ae.e);
                    }
                }
                // Pass 2: acquire and stage misses into the ring.
                for (int g = 0; g < ng; ++g) {
                    const StqActiveExp& ae = other_small[b0 + (size_t) g];
                    if (ae.src.dev) continue;
                    int s = slot_ids[(size_t) g];
                    if (s < 0) {
                        s = stq_ring_.acquire_active(il, ae.e);
                        if (s < 0) {
                            err = "deepseek41: STQ staging ring exhausted during small-expert wave";
                            return false;
                        }
                        if (!stage_stq_slot(s, tl, el, ae, err)) return false;
                        slot_ids[(size_t) g] = s;
                    }
                    cudaStreamWaitEvent(st, stq_ring_ready_[(size_t) s], 0);
                    blob_ptrs[(size_t) g] = (uint64_t) stq_ring_ptr(s);
                }
                if (!launch_stq_v8_batch(&other_small[b0], blob_ptrs.data(), ng, buf, v8_plan_off, limit, x, st, err))
                    return false;
                for (int g = 0; g < ng; ++g) {
                    const int s = slot_ids[(size_t) g];
                    if (s >= 0) {
                        cudaEventRecord(stq_ring_free_[(size_t) s], st);
                        stq_ring_.release(s);
                    }
                }
                pump_prefetch();
                b0 = b1;
            }
        } else {
            // Compact-scratch fallback when `gu_` cannot fit a single v8 small-expert batch.
            for (size_t i = 0; i < other_small.size(); ++i) {
                const StqActiveExp& ae = other_small[i];
                consumed_exp[(size_t) ae.e] = 1;
                if (!ae.src.dev && !ae.src.pinned && rem_unpinned_nonres > 0) --rem_unpinned_nonres;
                const void* blob_dev = ae.src.dev;
                int s = -1;
                if (!blob_dev) {
                    s = stq_ring_.claim(il, ae.e);
                    if (s < 0) {
                        s = stq_ring_.acquire_active(il, ae.e);
                        if (s < 0) {
                            err = "deepseek41: STQ staging ring exhausted";
                            return false;
                        }
                        if (!stage_stq_slot(s, tl, el, ae, err)) return false;
                    }
                    cudaStreamWaitEvent(st, stq_ring_ready_[(size_t) s], 0);
                    blob_dev = stq_ring_ptr(s);
                }
                const size_t pslot = (size_t) buf * (size_t) NE + i;
                StqFusedPlan& hp = h_fused_plan_[pslot];
                hp.ptr = (unsigned long long) blob_dev;
                hp.start[0] = 0;
                hp.start[1] = (int32_t) ae.ne;
                hp.ng = 1;
                StqFusedPlan* dp = stq_fused_plan_ + pslot;
                cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
                kernels::exl3_expert_grouped(ae.L, &dp->ptr, dp->start, &dp->ng, ident_ + ae.pos, tok_all_ + ae.pos, 1,
                                             ae.ne, x, stq_fused_scr_, rows_, st, 1, limit);
                if (s >= 0) {
                    cudaEventRecord(stq_ring_free_[(size_t) s], st);
                    stq_ring_.release(s);
                    pump_prefetch();
                }
            }
        }
    }

    // Phase 2b: large experts (ne > kStqFusedRows), batched by identical (gu_type, d_type) into pure-VRAM and
    // pure-non-resident batches and scheduled VRAM-first (or VRAM-lead + interleaved) so initial H2D transfers
    // overlap VRAM compute and ring slots drain continuously for `copy_`.
    struct LargeBatch {
        size_t i0 = 0;
        int m = 0;
    };
    auto build_batches = [&](const std::vector<StqActiveExp>& list, int max_m, bool cap_file) {
        std::vector<LargeBatch> out_b;
        for (size_t i = 0; i < list.size();) {
            const kernels::NativeExpertLayout& L0 = list[i].L;
            int m = 0, n_file = 0;
            while (i + (size_t) m < list.size() && m < max_m) {
                const StqActiveExp& cand = list[i + (size_t) m];
                if (m > 0 && (cand.L.gu_type != L0.gu_type || cand.L.d_type != L0.d_type)) break;
                const bool from_file =
                    cap_file && !cand.src.pinned && !(cand.src.peer && tier_ && tier_->peer_for(tl));
                if (from_file && n_file + 1 > 1) break;
                if (from_file) ++n_file;
                ++m;
            }
            out_b.push_back({i, m});
            i += (size_t) m;
        }
        return out_b;
    };
    const int nonres_batch_cap = std::min(stq_dq_batch_, std::max(1, stq_ring_.capacity() / 2));
    const std::vector<LargeBatch> vram_batches = build_batches(vram_large, stq_dq_batch_, /*cap_file=*/false);
    const std::vector<LargeBatch> nonres_batches = build_batches(nonres_large, nonres_batch_cap, /*cap_file=*/true);
    size_t prefetched_large_hits = 0;
    for (const StqActiveExp& ae : nonres_large)
        if (stq_ring_.find_ready(il, ae.e) >= 0) ++prefetched_large_hits;
    const std::vector<bool> sched = prefillp::order_stq_large_batches(
        vram_batches.size(), nonres_batches.size(), nonres_large.size(), stq_ring_.capacity(), prefetched_large_hits);

    const int64_t chunk_rows = std::min<int64_t>(stq_chunk_rows_, max_rows_);
    size_t vi = 0, ri = 0;
    for (bool is_vram : sched) {
        const std::vector<StqActiveExp>& src_list = is_vram ? vram_large : nonres_large;
        const LargeBatch b = is_vram ? vram_batches[vi++] : nonres_batches[ri++];
        const kernels::NativeExpertLayout& L0 = src_list[b.i0].L;
        const void* blob_devs[kStqDqBatch] = {};
        int slot_ids[kStqDqBatch];
        for (int j = 0; j < kStqDqBatch; ++j) slot_ids[j] = -1;

        if (is_vram) {
            for (int j = 0; j < b.m; ++j) blob_devs[j] = src_list[b.i0 + (size_t) j].src.dev;
        } else {
            for (int j = 0; j < b.m; ++j) {
                const StqActiveExp& ae = src_list[b.i0 + (size_t) j];
                consumed_exp[(size_t) ae.e] = 1;
                if (!ae.src.pinned && rem_unpinned_nonres > 0) --rem_unpinned_nonres;
                slot_ids[j] = stq_ring_.claim(il, ae.e);
            }
            for (int j = 0; j < b.m; ++j) {
                const StqActiveExp& ae = src_list[b.i0 + (size_t) j];
                int s = slot_ids[j];
                if (s < 0) {
                    s = stq_ring_.acquire_active(il, ae.e);
                    if (s < 0) {
                        err = "deepseek41: STQ staging ring exhausted during large-expert batch";
                        return false;
                    }
                    if (!stage_stq_slot(s, tl, el, ae, err)) return false;
                    slot_ids[j] = s;
                }
                blob_devs[j] = stq_ring_ptr(s);
            }
        }

        const int d = (int) (stq_dq_seq_++ & 1);
        for (int j = 0; j < b.m; ++j)
            if (slot_ids[j] >= 0) cudaStreamWaitEvent(dq_st_, stq_ring_ready_[(size_t) slot_ids[j]], 0);
        cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
        kernels::exl3_dequant_gu_f16_multi(L0, blob_devs, dq_gu_[d], b.m, dq_st_);
        kernels::exl3_dequant_down_f16_multi(L0, blob_devs, dq_dn_[d], b.m, dq_st_);
        cudaEventRecord(dq_done_[d], dq_st_);
        if (!is_vram) {
            for (int j = 0; j < b.m; ++j) {
                if (slot_ids[j] >= 0) {
                    cudaEventRecord(stq_ring_free_[(size_t) slot_ids[j]], dq_st_);
                    stq_ring_.release(slot_ids[j]);
                }
            }
            pump_prefetch();
        }

        cudaStreamWaitEvent(st, dq_done_[d], 0);
        for (int j = 0; j < b.m; ++j) {
            const StqActiveExp& ae = src_list[b.i0 + (size_t) j];
            const int64_t pos = ae.pos;
            const int64_t ne = ae.ne;
            for (int64_t r0 = 0; r0 < ne; r0 += chunk_rows) {
                const int nc = (int) std::min<int64_t>(chunk_rows, ne - r0);
                const bool use_f16_cublas =
                    stq_path == sf16::StqPrefillPath::CublasF16RowScaled && stq_row_scale_ && stq_h_scale_ &&
                    (size_t) nc * (size_t) std::max(2 * ff, n) * sizeof(uint16_t) <= gu_bytes_;
                if (use_f16_cublas) {
                    // Row-scaled FP16 activation + CUBLAS_COMPUTE_16F + fused inverse-scale SwiGLU +
                    // row-scaled Down GEMM rescaled to FP32.
                    if (x_f16_ && x_scale_)
                        sf16::gather_f16_with_scales(x_f16_, x_scale_, tok_all_ + pos + r0, x_f16, stq_row_scale_, nc,
                                                     n, st);
                    else
                        sf16::gather_f32_to_f16_rowscaled(x, tok_all_ + pos + r0, x_f16, stq_row_scale_, nc, n, st);
                    auto* const gu_f16 = reinterpret_cast<uint16_t*>(gu_);
                    if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &h_one, dq_gu_[d][j], CUDA_R_16F,
                                     n, x_f16, CUDA_R_16F, n, &h_zero, gu_f16, CUDA_R_16F, 2 * ff, CUBLAS_COMPUTE_16F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        err = "deepseek41: STQ prefill FP16-acc gate/up GEMM failed";
                        return false;
                    }
                    sf16::swiglu_interleaved_clamped_f16_rowscaled(gu_f16, stq_row_scale_, h_f16, stq_h_scale_, nc, ff,
                                                                   limit, st);
                    if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &h_one, dq_dn_[d][j], CUDA_R_16F, ff,
                                     h_f16, CUDA_R_16F, ff, &h_zero, gu_f16, CUDA_R_16F, n, CUBLAS_COMPUTE_16F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        err = "deepseek41: STQ prefill FP16-acc down GEMM failed";
                        return false;
                    }
                    sf16::rescale_f16_to_f32(gu_f16, stq_h_scale_, rows_ + (size_t) (pos + r0) * (size_t) n, nc, n, st);
                } else {
                    if (x_f16_ && !want_scaled_x)
                        gather_f16(x_f16_, tok_all_ + pos + r0, x_f16, nc, n, st);
                    else
                        gather_f32_to_f16(x, tok_all_ + pos + r0, x_f16, nc, n, st);
                    if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[d][j], CUDA_R_16F, n,
                                     x_f16, CUDA_R_16F, n, &zero, gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        err = "deepseek41: STQ prefill gate/up GEMM failed";
                        return false;
                    }
                    swiglu_interleaved_clamped_f16(gu_, h_f16, nc, ff, limit, st);
                    if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[d][j], CUDA_R_16F, ff,
                                     h_f16, CUDA_R_16F, ff, &zero, rows_ + (size_t) (pos + r0) * (size_t) n, CUDA_R_32F,
                                     n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        err = "deepseek41: STQ prefill down GEMM failed";
                        return false;
                    }
                }
            }
        }
        cudaEventRecord(dq_free_[d], st);
    }

    stq_ring_.invalidate_layer(il);
    prefetch_stq_layer(il + 1, /*keep_layer=*/-1);

    if (ext_pj.armed) {
        // Every active peer's rows or reduced accumulator must land before the weighted sum reads them.
        ext_pj.disarm();
        if (!ext_sp->join(st, err)) return false;
    }
    if (split_pj.armed) {
        split_pj.disarm();
        if (!split_sp->join(st, err)) return false;
    }
    cudaEventRecord(h_done_[buf], st);
    const float* primary_acc = ext_acc_dev ? ext_acc_dev : split_acc_dev;
    const float* secondary_acc = (ext_acc_dev && split_acc_dev) ? split_acc_dev : nullptr;
    weighted_sum_tokens(rows_, map_, w, T, K, n, out, st, primary_acc);
    if (secondary_acc) add_inplace(out, secondary_acc, T * n, st);
    if ((run_layers_ > 0 && il == tier_lo_ + run_layers_ - 1) || (m_.cards() > 1 && run_layers_ <= 0)) {
        cudaStreamSynchronize(copy_);
        cudaStreamSynchronize(dq_st_);
        stq_ring_.reset();
    }
    ring_guard.disarm();
    return true;
}

}  // namespace basalt::models::deepseek41
