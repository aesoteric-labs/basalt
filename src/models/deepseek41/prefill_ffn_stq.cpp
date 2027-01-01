// src/models/deepseek41/prefill_ffn_stq.cpp - PrefillFfnImpl routed_stq, the STQ/EXL3 routed path.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "models/deepseek41/prefill_stq_plan.hpp"

namespace basalt::models::deepseek41 {

// STQ / EXL3 routed experts over a prompt chunk: each active expert is dequantized to FP16 in a double-buffered
// ring on `dq_st_` (overlapping H2D copy on `copy_` and cuBLAS FP16 GEMMs + clamped SwiGLU on `st`).
bool PrefillFfnImpl::routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                std::string& err) {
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
    struct ActiveExp {
        int e = 0;
        int64_t pos = 0;
        int64_t ne = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout L{};
        core::ExpertTier::Source src{};
        const uint8_t* peer_blob = nullptr;
        bool peer_on_main = false;
        bool from_ram = true;
    };
    std::vector<ActiveExp> res_small, other, ext_list, split_list, ram_list, overflow_list;
    double main_bytes = 0;
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        ActiveExp ae;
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
            for (const ActiveExp& ae : ext_list)
                if (ae.ne <= kStqFusedRows) fused_ext_bytes += ae.ebytes;
            uint64_t fused_ram_bytes = 0;
            for (const ActiveExp& ae : ram_list)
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
                  [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
        std::sort(overflow_list.begin(), overflow_list.end(), [&](const ActiveExp& a, const ActiveExp& b) {
            return split_use_reduce ? (a.ne > b.ne) : (a.ne < b.ne);
        });

        double main_work = 0.0;
        for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
        for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);

        std::vector<prefillp::StqPeerItem> ext_items, ram_items, ov_items;
        ext_items.reserve(ext_list.size());
        ram_items.reserve(ram_list.size());
        ov_items.reserve(overflow_list.size());
        for (const ActiveExp& ae : ext_list) ext_items.push_back({ae.ne, ae.ebytes, false});
        for (const ActiveExp& ae : ram_list) ram_items.push_back({ae.ne, ae.ebytes, true});
        for (const ActiveExp& ae : overflow_list) ov_items.push_back({ae.ne, ae.ebytes, false});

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
        std::vector<ActiveExp>& peer_list = single_is_split ? split_list : ext_list;
        const bool can_reduce = single_sp->has_reduce();
        const bool use_reduce = (can_reduce && unique_tok && peer_list.empty());
        if (single_is_split) split_use_reduce = use_reduce;
        else ext_use_reduce = use_reduce;
        // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list to unlock half-size FP16 x_copy only when
        // the FP16 x_copy byte savings outweigh both pulled peer blobs and any small RAM experts that should offload.
        bool peer_f16_ok = false;
        if (x_f16_ != nullptr) {
            uint64_t fused_peer_bytes = 0;
            for (const ActiveExp& ae : peer_list)
                if (ae.ne <= kStqFusedRows) fused_peer_bytes += ae.ebytes;
            uint64_t fused_ram_bytes = 0;
            for (const ActiveExp& ae : ram_list)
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
            std::vector<ActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const ActiveExp& ae : ram_list) {
                if (peer_f16_ok && ae.ne <= kStqFusedRows) {
                    if (ae.from_ram) main_bytes += (double) ae.ebytes;
                    other.push_back(ae);
                } else {
                    ram_elig.push_back(ae);
                }
            }
            std::sort(peer_list.begin(), peer_list.end(),
                      [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
            if (use_reduce) {
                // With peer-side reduction, output P2P volume is fixed at [T], so offload RAM-only experts first and
                // largest-row experts first to maximize peer compute per transferred blob.
                std::sort(ram_elig.begin(), ram_elig.end(), [](const ActiveExp& a, const ActiveExp& b) {
                    if (a.from_ram != b.from_ram) return a.from_ram > b.from_ram;
                    return a.ne > b.ne;
                });
            } else {
                std::sort(ram_elig.begin(), ram_elig.end(),
                          [](const ActiveExp& a, const ActiveExp& b) { return a.ne < b.ne; });
            }

            double main_work = 0.0;
            for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
            for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);

            std::vector<prefillp::StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes, false});
            for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes, ae.from_ram});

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

    int32_t main_tok_n = 0;
    int64_t row_cursor = 0;
    auto assign_main_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = main_tok_n;
            for (int32_t p : by[(size_t) ae.e]) {
                map_h[(size_t) p] = main_tok_n;
                tok_h[main_tok_n++] = p / K;
            }
        }
        row_cursor = main_tok_n;
    };
    assign_main_rows(res_small);
    assign_main_rows(other);

    auto prepare_peer_rows = [&](std::vector<ActiveExp>& list, bool use_reduce, bool& reduce_out, int64_t& peer_pos,
                                 float*& acc_dev, std::vector<int32_t>& p_tok, std::vector<int32_t>& p_pair) {
        reduce_out = false;
        peer_pos = row_cursor;
        acc_dev = nullptr;
        if (list.empty()) return;
        int64_t peer_rows = 0;
        for (const ActiveExp& ae : list) peer_rows += ae.ne;
        reduce_out = (use_reduce && peer_rows > T);
        p_tok.reserve((size_t) peer_rows);
        if (reduce_out) {
            acc_dev = rows_ + (size_t) peer_pos * (size_t) n;
            p_pair.reserve((size_t) peer_rows);
            for (ActiveExp& ae : list) {
                ae.pos = (int64_t) p_tok.size();
                for (int32_t p : by[(size_t) ae.e]) {
                    map_h[(size_t) p] = -1;
                    p_tok.push_back(p / K);
                    p_pair.push_back(p);
                }
            }
            row_cursor += T;
        } else {
            for (ActiveExp& ae : list) {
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
    if (x_f16_ && (!other.empty() || !ext_list.empty() || !split_list.empty())) {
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
    auto launch_peer = [&](StqPeerPrefill* peer_sp, bool is_ext, const std::vector<ActiveExp>& list, bool reduce_out,
                           int64_t peer_pos, const std::vector<int32_t>& p_tok, const std::vector<int32_t>& p_pair,
                           StqPeerGuard& guard) -> bool {
        if (!peer_sp || list.empty()) return true;
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(list.size());
        for (const ActiveExp& ae : list) {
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

    // Phase 1: batch all VRAM-resident small experts (ne <= kStqFusedRows) into chunked exl3_expert_grouped_v8
    // launches using `gu_` as zero-extra-VRAM scratch (strictly ordered on `st` before Phase 2 touches `gu_`).
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
        uint32_t* const h_base = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        uint32_t* const d_base = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        size_t plan_off = 0;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && batch_rows + res_small[b1].ne <= stq_v8_max_rows_) {
                batch_rows += res_small[b1].ne;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            const int64_t batch_pos = res_small[b0].pos;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            int max_rows = 0;
            for (int g = 0; g < ng; ++g) {
                const ActiveExp& ae = res_small[b0 + (size_t) g];
                ptr[(size_t) g] = (unsigned long long) ae.src.dev;
                gstart[(size_t) g] = row_cur;
                row_cur += (int32_t) ae.ne;
                max_rows = std::max(max_rows, (int) ae.ne);
                vec_off[(size_t) g] = (uint32_t) (ae.L.bytes - vec_bytes);
                dn_off[(size_t) g] = (uint32_t) ae.L.down_off;
            }
            gstart[(size_t) ng] = row_cur;
            kernels::Exl3RateBucket gu_b[32], d_b[32];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= 32) {
                        err = "deepseek41: too many distinct STQ gate/up rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.gu_type;
                    const int off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[(size_t) g] && res_small[b0 + (size_t) g].L.gu_type == t) {
                            gdone[(size_t) g] = 1;
                            gu_idx[(size_t) gpos++] = g;
                        }
                    gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= 32) {
                        err = "deepseek41: too many distinct STQ down rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.d_type;
                    const int off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[(size_t) g] && res_small[b0 + (size_t) g].L.d_type == t) {
                            ddone[(size_t) g] = 1;
                            d_idx[(size_t) dpos++] = g;
                        }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            // Layout: [ptr(2*ng) | gstart(ng+1) | ng(1) | vec_off(ng) | dn_off(ng) | gu_idx(ng) | d_idx(ng)]
            const size_t off_start = 2 * (size_t) ng;
            const size_t off_ng = off_start + (size_t) ng + 1;
            const size_t off_vec = off_ng + 1;
            const size_t off_dn = off_vec + (size_t) ng;
            const size_t off_gui = off_dn + (size_t) ng;
            const size_t off_di = off_gui + (size_t) ng;
            const size_t total_words = off_di + (size_t) ng;
            uint32_t* const hp = h_base + plan_off;
            uint32_t* const dp = d_base + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
            hp[off_ng] = (uint32_t) ng;
            std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
            std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
            cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            ident_ + batch_pos, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                            (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, x, gu_, rows_, st,
                                            limit, max_rows);
            plan_off = (plan_off + total_words + 1) & ~size_t(1);
            b0 = b1;
        }
    }

    // Phase 2: non-resident small experts (staged fused) and all large experts (batched double-buffered FP16 dequant + GEMM).
    std::vector<ActiveExp> other_small, other_large;
    other_small.reserve(other.size());
    other_large.reserve(other.size());
    for (const ActiveExp& ae : other) {
        if (ae.ne <= kStqFusedRows) other_small.push_back(ae);
        else other_large.push_back(ae);
    }
    auto readiness_of = [](const ActiveExp& ae) {
        return static_cast<uint8_t>(
            prefillp::expert_readiness_tier(ae.src.dev != nullptr, ae.src.pinned != nullptr, ae.src.peer != nullptr));
    };
    if (other_small.size() > 1) {
        std::sort(other_small.begin(), other_small.end(), [&](const ActiveExp& a, const ActiveExp& b) {
            const uint8_t ta = readiness_of(a), tb = readiness_of(b);
            if (ta != tb) return ta < tb;
            if (a.ne != b.ne) return a.ne < b.ne;
            return a.e < b.e;
        });
    }
    // Small-row fast path: run fused exl3_expert_grouped directly on the compressed PAIR1 blob
    // instead of writing and re-reading 70.8 MiB of FP16 weights for a handful of tokens.
    for (size_t i = 0; i < other_small.size(); ++i) {
        const ActiveExp& ae = other_small[i];
        const int e = ae.e;
        const int64_t pos = ae.pos;
        const int64_t ne = ae.ne;
        const kernels::NativeExpertLayout& L = ae.L;
        const uint64_t ebytes = ae.ebytes;
        const core::ExpertTier::Source& src = ae.src;
        const void* blob_dev = nullptr;
        Stage* staged = nullptr;
        if (src.dev) {
            blob_dev = src.dev;
        } else {
            Stage& B = stage_[stq_stage_seq_++ & 1];
            staged = &B;
            cudaStreamWaitEvent(copy_, B.done, 0);
            if (src.pinned) {
                cudaMemcpyAsync(B.blobs, src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (src.peer && tier_ && tier_->peer_for(tl)) {
                int main_dev = 0;
                cudaGetDevice(&main_dev);
                const cudaError_t pe =
                    cudaMemcpyPeerAsync(B.blobs, main_dev, src.peer, tier_->peer_for(tl)->device(), (size_t) ebytes, copy_);
                if (pe != cudaSuccess) {
                    err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
                    return false;
                }
            } else {
                cudaEventSynchronize(B.copied);
                const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                if (!platform::pread_all(m_.experts_fd(), B.host, (size_t) ebytes, off)) {
                    err = "deepseek41: short read of an STQ expert blob";
                    return false;
                }
                cudaMemcpyAsync(B.blobs, B.host, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            blob_dev = B.blobs;
        }
        if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
        const size_t pslot = (size_t) buf * (size_t) NE + i;
        StqFusedPlan& hp = h_fused_plan_[pslot];
        hp.ptr = (unsigned long long) blob_dev;
        hp.start[0] = 0;
        hp.start[1] = (int32_t) ne;
        hp.ng = 1;
        StqFusedPlan* dp = stq_fused_plan_ + pslot;
        cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
        kernels::exl3_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_ + pos, tok_all_ + pos, 1, ne, x,
                                     stq_fused_scr_, rows_, st, 1, limit);
        if (staged) cudaEventRecord(staged->done, st);
    }

    // Order large experts by readiness tier (VRAM -> pinned RAM -> peer/file) so resident experts dequant and GEMM
    // while RAM/file blobs stage in parallel; within each tier group by (gu_type, d_type) when batching dequant,
    // then ascending row count and expert id.
    if (other_large.size() > 1) {
        const bool group_rates = stq_dq_batch_ > 1;
        std::sort(other_large.begin(), other_large.end(), [&](const ActiveExp& a, const ActiveExp& b) {
            const uint8_t ta = readiness_of(a), tb = readiness_of(b);
            if (ta != tb) return ta < tb;
            if (group_rates) {
                if (a.L.gu_type != b.L.gu_type) return a.L.gu_type < b.L.gu_type;
                if (a.L.d_type != b.L.d_type) return a.L.d_type < b.L.d_type;
            }
            if (a.ne != b.ne) return a.ne < b.ne;
            return a.e < b.e;
        });
    }
    const int64_t chunk_rows = std::min<int64_t>(stq_chunk_rows_, max_rows_);
    for (size_t i = 0; i < other_large.size();) {
        const kernels::NativeExpertLayout& L0 = other_large[i].L;
        int m = 0;
        size_t n_staged = 0;
        int n_file = 0;
        const bool vram_batch = other_large[i].src.dev != nullptr;
        while (i + (size_t) m < other_large.size() && m < stq_dq_batch_) {
            const ActiveExp& cand = other_large[i + (size_t) m];
            if (m > 0 && (cand.L.gu_type != L0.gu_type || cand.L.d_type != L0.d_type)) break;
            if (m > 0 && vram_batch && cand.src.dev == nullptr) break;
            const bool need_stage = cand.src.dev == nullptr;
            const bool from_file = need_stage && !cand.src.pinned && !(cand.src.peer && tier_ && tier_->peer_for(tl));
            if (need_stage && n_staged + 1 > stq_stage_cap_) break;
            if (from_file && n_file + 1 > 1) break;
            if (need_stage) ++n_staged;
            if (from_file) ++n_file;
            ++m;
        }
        const void* blob_devs[kStqDqBatch] = {};
        Stage* staged = nullptr;
        if (n_staged > 0) {
            Stage& B = stage_[stq_stage_seq_++ & 1];
            staged = &B;
            cudaStreamWaitEvent(copy_, B.done, 0);
            size_t sidx = 0;
            int main_dev = -1;
            for (int j = 0; j < m; ++j) {
                const ActiveExp& ae = other_large[i + (size_t) j];
                if (ae.src.dev) {
                    blob_devs[j] = ae.src.dev;
                    continue;
                }
                uint8_t* const dst_blob = B.blobs + sidx * slot_;
                ++sidx;
                if (ae.src.pinned) {
                    cudaMemcpyAsync(dst_blob, ae.src.pinned, (size_t) ae.ebytes, cudaMemcpyHostToDevice, copy_);
                } else if (ae.src.peer && tier_ && tier_->peer_for(tl)) {
                    if (main_dev < 0) cudaGetDevice(&main_dev);
                    const cudaError_t pe = cudaMemcpyPeerAsync(dst_blob, main_dev, ae.src.peer,
                                                               tier_->peer_for(tl)->device(), (size_t) ae.ebytes, copy_);
                    if (pe != cudaSuccess) {
                        err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") +
                              cudaGetErrorString(pe);
                        return false;
                    }
                } else {
                    cudaEventSynchronize(B.copied);
                    const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(ae.e);
                    if (!platform::pread_all(m_.experts_fd(), B.host, (size_t) ae.ebytes, off)) {
                        err = "deepseek41: short read of an STQ expert blob";
                        return false;
                    }
                    cudaMemcpyAsync(dst_blob, B.host, (size_t) ae.ebytes, cudaMemcpyHostToDevice, copy_);
                }
                blob_devs[j] = dst_blob;
            }
            cudaEventRecord(B.copied, copy_);
        } else {
            for (int j = 0; j < m; ++j) blob_devs[j] = other_large[i + (size_t) j].src.dev;
        }
        const int d = (int) (stq_dq_seq_++ & 1);
        if (staged) cudaStreamWaitEvent(dq_st_, staged->copied, 0);
        cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
        kernels::exl3_dequant_gu_f16_multi(L0, blob_devs, dq_gu_[d], m, dq_st_);
        kernels::exl3_dequant_down_f16_multi(L0, blob_devs, dq_dn_[d], m, dq_st_);
        cudaEventRecord(dq_done_[d], dq_st_);
        if (staged) cudaEventRecord(staged->done, dq_st_);

        cudaStreamWaitEvent(st, dq_done_[d], 0);
        for (int j = 0; j < m; ++j) {
            const ActiveExp& ae = other_large[i + (size_t) j];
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
        i += (size_t) m;
    }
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
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
        cudaStreamSynchronize(copy_);
        cudaStreamSynchronize(dq_st_);
    }
    const float* primary_acc = ext_acc_dev ? ext_acc_dev : split_acc_dev;
    const float* secondary_acc = (ext_acc_dev && split_acc_dev) ? split_acc_dev : nullptr;
    weighted_sum_tokens(rows_, map_, w, T, K, n, out, st, primary_acc);
    if (secondary_acc) add_inplace(out, secondary_acc, T * n, st);
    return true;
}

}  // namespace basalt::models::deepseek41
