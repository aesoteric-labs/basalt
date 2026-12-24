// src/models/deepseek41/ops_kernels_routed.cpp - KernelOps routed and shared experts: window lookup, id waits and the shared-expert graphs.
#include "models/deepseek41/ops_kernels_internal.hpp"

#include <bit>

namespace basalt::models::deepseek41 {

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
bool KernelOps::routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                                     std::string& err) {
    return routed_shared_window_impl(il, T, w, out, shared_out, stream, /*dev_hits_done=*/false, err);
}

bool KernelOps::dev_moe_eligible(int il, int T) const {
    if (!tier_ || !sc_ || il < sc_->il_lo || il >= sc_->il_lo + sc_->nl_card) return false;
    const int li = il - sc_->il_lo;
    if ((size_t) li >= sc_->layer_dev_stq.size()) return false;
    return dev_moe_layer_eligible(sc_->layer_dev_stq[(size_t) li] != 0, g_.n_embd, g_.n_ff_exp, g_.n_expert, g_.n_used,
                                  T, m_.batch_rows(), sc_->dev_moe_ready, tier_->dev_ptab_ready());
}

void KernelOps::harvest_dev_moe_hits() {
    if (!tier_ || !sc_ || !sc_->dev_moe_ready || sc_->dev_all_main_mask == 0ull) return;
    const uint32_t gen = sc_->dev_all_main_gen;
    uint64_t rem = sc_->dev_all_main_mask;
    while (rem != 0ull) {
        const int li = std::countr_zero(rem);
        const uint64_t bit = 1ull << li;
        rem &= ~bit;
        if (li < 0 || li >= sc_->nl_card) {
            sc_->dev_all_main_mask &= ~bit;
            continue;
        }
        const volatile uint64_t* slot = sc_->h_dev_status + (size_t) li * (size_t) kDevStatusStride;
        const uint64_t word = *slot;
        if (dev_moe_status_gen(word) != gen) continue;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t misses = dev_moe_status_misses(word);
        const uint32_t groups = dev_moe_status_groups(word);
        if (misses != 0u) {
            basalt::log::error("basalt deepseek41",
                               "device MoE all-on-main layer %d reported %u unexpected miss(es)", sc_->il_lo + li,
                               misses);
        }
        tier_->note_dev_hit_count((int64_t) groups);
        sc_->dev_all_main_mask &= ~bit;
    }
}

void KernelOps::prepare_dev_moe_window(void* stream) {
    if (!tier_ || !sc_ || !sc_->dev_moe_ready || !tier_->dev_ptab_ready()) return;
    harvest_dev_moe_hits();
    tier_->reap_and_publish_dev_ptab((cudaStream_t) stream);
    sc_->dev_moe_gen = dev_moe_next_gen(sc_->dev_moe_gen);
    sc_->dev_all_main_gen = sc_->dev_moe_gen;
    sc_->dev_all_main_mask = 0ull;
    kernels::pdl_state().plain = 1;
    put_words(&sc_->dev_moe_gen, sc_->d_dev_gen, 1, stream);
    kernels::pdl_state().plain = 1;
}

bool KernelOps::enqueue_dev_moe_graph(int il, int T, const float* x, const int32_t* ids, const float* w, float* sh_out,
                                      float* ffn_sum, void* stream, std::string& err) {
    if (!dev_moe_eligible(il, T)) {
        err = "deepseek41: layer " + std::to_string(il) + " is not eligible for device-side STQ MoE";
        return false;
    }
    const int tl = il - tier_lo_;
    const int li = il - sc_->il_lo;
    const int K = g_.n_used;
    const int n_entries = T * K;
    const uint64_t* d_ptab_layer = tier_->dev_ptab(tl);
    const kernels::Exl3ExpertDesc* layer_descs = sc_->dev_v8_descs + (size_t) li * (size_t) g_.n_expert;
    const int cap_groups = std::min(n_entries, g_.n_expert);
    const int grid_groups = dev_moe_grid_groups(n_entries, g_.n_expert);
    uint64_t wide_cond_gu = 0, wide_cond_dn = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    const unsigned wide_mask = kernels::exl3_expert_grouped_v8_dev_wide_mask(
        g_.n_embd, g_.n_ff_exp, cap_groups, n_entries, grid_groups, T);
    if (wide_mask != 0u) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaGraph_t cap_graph = nullptr;
#if CUDART_VERSION >= 13000
        const cudaError_t ci =
            cudaStreamGetCaptureInfo((cudaStream_t) stream, &cap_st, nullptr, &cap_graph, nullptr, nullptr, nullptr);
#else
        const cudaError_t ci = cudaStreamGetCaptureInfo_v3((cudaStream_t) stream, &cap_st, nullptr, &cap_graph,
                                                           nullptr, nullptr, nullptr);
#endif
        if (ci == cudaSuccess && cap_st == cudaStreamCaptureStatusActive && cap_graph != nullptr) {
            static_assert(sizeof(cudaGraphConditionalHandle) == sizeof(uint64_t), "conditional handle width");
            auto make_cond = [&](uint64_t& out_h) {
                cudaGraphConditionalHandle h = 0;
                if (cudaGraphConditionalHandleCreate(&h, cap_graph, 0u, cudaGraphCondAssignDefault) == cudaSuccess) {
                    out_h = static_cast<uint64_t>(h);
                    return true;
                }
                (void) cudaGetLastError();
                return false;
            };
            bool ok = true;
            if ((wide_mask & 1u) != 0u) ok = make_cond(wide_cond_gu);
            if (ok && (wide_mask & 2u) != 0u) (void) make_cond(wide_cond_dn);
        } else if (ci != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#endif
    // 1. Plain launch after router + row_ev_[1]: builds hit plan in d_dev_plan, copies ids -> d_ids_host_, sets
    //    conditional wide handles, and publishes (gen << 32) | (n_misses << 16) | n_groups to mapped host status.
    launch_ds41_dev_moe_plan(ids, n_entries, K, d_ptab_layer, g_.n_expert, sc_->d_dev_plan, d_ids_host_,
                             sc_->d_dev_gen, sc_->d_dev_status + (size_t) li * (size_t) kDevStatusStride, stream,
                             wide_cond_gu, wide_cond_dn);
    // 2. Shared expert runs immediately inside the graph while the host wakes up from the status word.
    if (!shared_impl(il, T, x, sh_out, stream, err)) return false;
    // 3. All VRAM-resident STQ PAIR1 hits run inside the graph via exl3_expert_grouped_v8_dev.
    kernels::exl3_expert_grouped_v8_dev(g_.n_embd, g_.n_ff_exp, layer_descs, ids, sc_->d_dev_plan->grp_ptr,
                                        sc_->d_dev_plan->grp_start, &sc_->d_dev_plan->n_groups,
                                        sc_->d_dev_plan->ent_dst, sc_->d_dev_plan->ent_tok, cap_groups, n_entries,
                                        (const float*) ex_xf32_, ex_scr_, ex_rows_, stream, grid_groups,
                                        g_.clamp_exp[(size_t) il], /*max_group_rows=*/T, wide_cond_gu, wide_cond_dn);
    // 4. Conditional all-hit weighted sum + shared add into ffn_sum_ (no-op when n_misses != 0).
    launch_ds41_wsum_dev_all_hits(ex_rows_, w, ids, sc_->d_dev_plan, sh_out, T, K, g_.n_embd, ffn_sum, stream);
    return true;
}

bool KernelOps::finish_dev_moe_layer(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                                     std::string& err) {
    const int tl = il - tier_lo_;
    const int li = il - sc_->il_lo;
    const int K = g_.n_used;
    const int n_entries = T * K;
    cudaStream_t st = (cudaStream_t) stream;
    // Zero-sync fast path when 100% of this layer's experts are resident on this card.
    if (tier_->layer_all_on_main(tl) && li >= 0 && li < 64) {
        sc_->dev_all_main_mask |= (1ull << li);
        // ds41_dev_moe_plan writes h_ids_ asynchronously without resetting it back to kIdPending; mark ids_read
        // so any subsequent non-dev_moe layer (mixed packs or eager fallback) does a safe host_sync in await_ids().
        sc_->ids_read = true;
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            if (!fn(ctx)) return false;
        }
        return true;
    }
    // Partial-tier path: wait for ds41_dev_moe_plan's status word (published right after router, BEFORE shared expert
    // and exl3_expert_grouped_v8_dev execute, so GPU stays busy while host inspects hit/miss status).
    (void) cudaStreamQuery(st);
    const uint32_t gen = sc_->dev_moe_gen;
    const volatile uint64_t* slot = sc_->h_dev_status + (size_t) li * (size_t) kDevStatusStride;
    uint64_t word = 0;
    {
        constexpr int kSpins = 1 << 22;
        core::window_sync::HostSpin spin;
        bool ready = false;
        for (int s = 0; s < kSpins; ++s) {
            word = *slot;
            if (dev_moe_status_gen(word) == gen) {
                std::atomic_thread_fence(std::memory_order_acquire);
                ready = true;
                break;
            }
            platform::cpu_relax();
        }
        if (!ready) {
            if (core::window_sync::host_sync(st) != cudaSuccess) {
                err = "deepseek41: device MoE status sync failed";
                return false;
            }
            word = *slot;
            if (dev_moe_status_gen(word) != gen) {
                err = "deepseek41: device MoE plan did not publish status";
                return false;
            }
        }
    }
    if (dev_moe_status_misses(word) == 0u) {
        // Every routed expert was a VRAM hit (or dropped by route_tail_skip): GPU graph already ran
        // exl3_expert_grouped_v8_dev and ds41_wsum_dev_all_hits. Update exact LRU/hits accounting and move on!
        tier_->note_dev_all_hits(tl, h_ids_, n_entries);
        if (!sc_->all_layers_dev_stq) {
            for (int r = 0; r < n_entries; ++r) h_ids_[r] = kIdPending;
        } else {
            // h_ids_ stays populated for dev_moe-only packs; flag ids_read so any later non-dev_moe path
            // (e.g. non-graphed fallback or dump mode) safely syncs in await_ids().
            sc_->ids_read = true;
        }
        bool overlap_ok = true;
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            overlap_ok = fn(ctx);
        }
        tier_->mark_gap(st);
        tier_->pump(-1, 2 + T);
        return overlap_ok;
    }
    // Miss fallback: GPU graph already computed all hits with published_dev_ptr(tl, e) != 0 into ex_rows_.
    // Host handles ONLY misses (PCIe fetch / peer / CPU / newly-landed VRAM) + weighted_sum_window.
    return routed_shared_window_impl(il, T, w, out, shared_out, stream, /*dev_hits_done=*/true, err);
}

bool KernelOps::routed_shared_window_impl(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                                          bool dev_hits_done, std::string& err) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (T > m_.batch_rows() || T * K > kLookupK) {
        err = "deepseek41: decode window exceeds expert lookup capacity";
        return false;
    }
    const int n = g_.n_embd;
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    PeerArm armed;
    if (peer && !peer->prepare_for_copy_pump(err)) return false;
    (void) cudaStreamQuery(st);   // submit router/stage_ids/shared_expert immediately while host pumps tier
    tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    if (peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
        armed.peer = peer;
    }
    if (!dev_hits_done) await_ids(st, T * K);
    else sc_->ids_read = true;   // h_ids_ already holds this layer's IDs; preserve safe sync on early error return
    // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];   // [t * K + k] -> index in uniq
    int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    const int n_exp_map = std::min(g_.n_expert, core::ExpertTier::kMaxK);
    int16_t eid_to_u[core::ExpertTier::kMaxK];
    std::memset(eid_to_u, -1, (size_t) n_exp_map * sizeof(int16_t));
    int drop_u = -1;
    const int n_entries = T * K;
    for (int r = 0; r < n_entries; ++r) {
        const int32_t e = h_ids_[r];
        int u;
        if ((uint32_t) e < (uint32_t) n_exp_map) {
            u = eid_to_u[e];
            if (u < 0) {
                u = nu++;
                eid_to_u[e] = (int16_t) u;
                uniq[u] = e;
            }
            ++start[u + 1];
        } else if (e == -1) {
            if (drop_u < 0) {
                drop_u = nu++;
                uniq[drop_u] = -1;
            }
            u = drop_u;   // --route-tail-skip dropped it: no rows (a token may drop several)
        } else {
            u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            ++start[u + 1];
        }
        uidx[r] = u;
    }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    // Snapshot which experts were already computed into ex_rows_ by the CUDA graph's exl3_expert_grouped_v8_dev
    // BEFORE lookup() reaps any promotions that finished after prepare_dev_moe_window().
    bool gpu_hit[core::ExpertTier::kMaxK] = {};
    if (dev_hits_done) {
        for (int i = 0; i < nu; ++i)
            gpu_hit[i] = (uniq[i] >= 0 && uniq[i] < g_.n_expert && tier_->published_dev_ptr(tl, uniq[i]) != 0ull);
    }
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    int n_fetched = tier_->fetch_rows(tl, lk, start, /*pipeline_waves=*/true, /*multi_chunk=*/true);
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    core::JoinWord jw;
    PeerFinish peer_join;
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        if (!peer->raise(tl, h_ids_, kind, err)) return false;
        peer_join.peer = peer;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false, on_peer = false, scratch = false;
    for (int i = 0; i < nu; ++i) {
        cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.fetch_queued[i] && !lk.reading[i] && !lk.dropped[i]);
        reading = reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
        scratch = scratch || lk.scratch[i] || lk.fetch_queued[i];
    }
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        put_words(&pl, dev_plan, (int) (sizeof(WindowPlan) / 4), stream);
        WindowPlan* dp = (WindowPlan*) dev_plan;
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                               dp->tok, ng, ne, act_buf, ex_scr_, ex_rows_, stream);
    };
    // Bundled v8 EXL3/PAIR1 dispatch: one compact put_words upload + one exl3_in/mid/out pass across all rates.
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base, uint8_t wave_filter = 0) -> bool {
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0, max_rows = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            if (!fetched && gpu_hit[i]) continue;
            if (wave_filter != 0 && lk.fetch_wave[i] != wave_filter) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            max_rows = std::max(max_rows, start[i + 1] - start[i]);
            for (int j = start[i]; j < start[i + 1]; ++j) {
                dst[ne] = row[j];
                tok_i[ne] = tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = 32;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0];
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0];
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il], max_rows);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base, uint8_t wave_filter = 0) -> bool {
        if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base, wave_filter);
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched) continue;
            if (wave_filter != 0 && lk.fetch_wave[i0] != wave_filter) continue;
            const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched) continue;
                if (wave_filter != 0 && lk.fetch_wave[i] != wave_filter) continue;
                if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) {
                cudaStreamSynchronize(st);
                kernels::pdl_state().plain = 1;
            }
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        while (n_fetched > 0) {
            bool ok = true;
            if (tier_->fetch_waves() == 2) {
                tier_->await_fetch_wave(st, 1);
                kernels::pdl_state().plain = 1;
                ok = dispatch_v8(true, ex_plan2_, 1);
                if (ok) {
                    tier_->await_fetch_wave(st, 2);
                    kernels::pdl_state().plain = 1;
                    ok = dispatch_v8(true, ex_plan2_, 2);
                }
            } else {
                tier_->await_fetch(st);
                kernels::pdl_state().plain = 1;
                ok = dispatch_v8(true, ex_plan2_, 1);
            }
            tier_->release_fetch(st);
            if (!ok) return false;
            if (!tier_->fetch_has_more()) break;
            n_fetched = tier_->fetch_next_chunk(tl, lk, /*pipeline_waves=*/true, &err);
            if (n_fetched < 0) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries, uint8_t wave_filter = 0) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                if (!fetched && gpu_hit[i]) continue;
                if (wave_filter != 0 && lk.fetch_wave[i] != wave_filter) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        while (n_fetched > 0) {
            if (tier_->fetch_waves() == 2) {
                const int ng1 = make_plan(plan, true, entries, 1);
                if (ng1) {
                    tier_->await_fetch_wave(st, 1);
                    kernels::pdl_state().plain = 1;
                    gpu_share_L(L, plan, ex_plan2_, ng1, entries);
                }
                const int ng2 = make_plan(plan, true, entries, 2);
                if (ng2) {
                    tier_->await_fetch_wave(st, 2);
                    kernels::pdl_state().plain = 1;
                    gpu_share_L(L, plan, ex_plan2_, ng2, entries);
                }
            } else {
                const int ng = make_plan(plan, true, entries, 1);
                if (ng) {
                    tier_->await_fetch(st);
                    kernels::pdl_state().plain = 1;
                    gpu_share_L(L, plan, ex_plan2_, ng, entries);
                }
            }
            tier_->release_fetch(st);
            if (!tier_->fetch_has_more()) break;
            n_fetched = tier_->fetch_next_chunk(tl, lk, /*pipeline_waves=*/true, &err);
            if (n_fetched < 0) return false;
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    const bool peer_p2p = peer && peer->has_p2p_out();
    WindowRowPtrs rp{};
    for (int r = 0; r < T * K; ++r)
        rp.p[r] = (lk.dev[uidx[r]] || (peer_p2p && lk.peer[uidx[r]])) ? ex_rows_ + (size_t) r * n
                  : lk.dropped[uidx[r]] ? tier_->zero_row() : d_rows_ + (size_t) r * n;
    if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
        kernels::pdl_state().plain = 1;
    }
    weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
    // Run any deferred host overlap work while GPU, peer, and CPU experts are all executing concurrently.
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    // the CPU's share ran while the GPU works; its rows land in their rows
    if (cpu) join.now();
    if (reading) {
        if (!tier_->await_reads(err)) return false;
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_, /*reading=*/true);
        join.tier = tier_.get();
        join.now();
    }
    if (cpu || reading || scratch) tier_->promote(tl, lk);
    if (!peer_join.now(err)) return false;
    jw.raise();
    tier_->mark_gap(st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
    tier_->pump(-1, 2 + T);
    for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
    sc_->ids_read = false;
    return overlap_ok;
}

// Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
// A launch that failed never writes them.
void KernelOps::await_ids(cudaStream_t st, int n_ids) {
    if (sc_->ids_read) {   // a layer that failed left its ids behind
        core::window_sync::host_sync(st);
        return;
    }
    sc_->ids_read = true;
    (void) cudaStreamQuery(st);   // submit the publish before polling its host word
    constexpr int kSpins = 1 << 22;
    const volatile int32_t* ids = h_ids_;
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        int done = 0;
        for (int s = 0; s < kSpins; ++s) {
            while (done < n_ids && ids[done] != kIdPending) ++done;
            if (done == n_ids) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(st);
}

// With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
bool KernelOps::routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                std::string& err) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (K > kMaxK) {
        err = "deepseek41: routed expert count exceeds single-token decode capacity";
        return false;
    }
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{}
                   : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    PeerArm armed;
    if (peer && !peer->prepare_for_copy_pump(err)) return false;
    tier_->pump(tl, 0);
    if (peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
        armed.peer = peer;
    }
    if (shared_out) await_ids(st, K);
    else core::window_sync::host_sync(st);
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;
    const int n_fetched = tier_->fetch(tl, lk);
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    core::JoinWord jw;
    PeerFinish peer_join;
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int k = 0; k < K; ++k) kind[k] = !lk.peer[k] ? 0 : lk.fetched[k] ? 3 : 2;
        if (!peer->raise(tl, lk.experts, kind, err)) return false;
        peer_join.peer = peer;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false, on_peer = false, scratch = false;
    for (int k = 0; k < K; ++k) {
        cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
        reading = reading || lk.reading[k];
        on_peer = on_peer || lk.peer[k];
        scratch = scratch || lk.scratch[k];
    }
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu(tl, h_x_, lk, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
    // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
    if (per_expert) {
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) {
            if (layer_is_exl3(el)) {
                unsigned long long ptr[kMaxK];
                int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                uint32_t vec_off[kMaxK], dn_off[kMaxK];
                int gu_t_of[kMaxK], d_t_of[kMaxK];
                size_t up_off_of[kMaxK];
                const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
                int ng = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                    const kernels::NativeExpertLayout lb =
                        kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                    ptr[ng] = (unsigned long long) lk.dev[k];
                    gstart[ng] = ng;
                    dst[ng] = k;
                    tok_i[ng] = 0;
                    vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                    dn_off[ng] = (uint32_t) lb.down_off;
                    gu_t_of[ng] = gt;
                    d_t_of[ng] = dt;
                    up_off_of[ng] = lb.up_off;
                    ++ng;
                }
                if (ng == 0) return;
                gstart[ng] = ng;
                int32_t gu_idx[kMaxK], d_idx[kMaxK];
                kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[g0]) {
                        const int t = gu_t_of[g0], off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                        gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                    }
                    if (!ddone[g0]) {
                        const int t = d_t_of[g0], off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                uint32_t words[9 * kMaxK + 4];
                const int off_start = 2 * ng;
                const int off_ng = off_start + ng + 1;
                const int off_dst = off_ng + 1;
                const int off_tok = off_dst + ng;
                const int off_vec = off_tok + ng;
                const int off_dn = off_vec + ng;
                const int off_gui = off_dn + ng;
                const int off_di = off_gui + ng;
                const int total_words = off_di + ng;
                std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                words[off_ng] = (uint32_t) ng;
                std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                put_words(words, dev_plan_base, total_words, stream);
                auto* dp = (uint32_t*) dev_plan_base;
                kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ng,
                                                (const float*) act_buf, ex_scr_, ex_rows_, stream,
                                                g_.clamp_exp[(size_t) il], /*max_group_rows=*/1);
                return;
            }
            bool done[kMaxK] = {};
            int bucket = 0;
            for (int k0 = 0; k0 < K; ++k0) {
                if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched) continue;
                const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
                ExpertPlan pl{};
                int m = 0;
                for (int k = k0; k < K; ++k) {
                    if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched) continue;
                    if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                    done[k] = true;
                    pl.ptr[m] = (unsigned long long) lk.dev[k];
                    pl.start[m] = m;
                    pl.dst[m] = k;
                    pl.tok[m] = 0;
                    ++m;
                }
                pl.start[m] = m;
                pl.ng[0] = m;
                void* slot_dev = (uint8_t*) dev_plan_base + (size_t) bucket * kPlanSlotBytes;
                put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) slot_dev;
                const kernels::NativeExpertLayout lb =
                    kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.n_ff_exp);
                kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                       dp->dst, dp->tok, m, m, act_buf, ex_scr_, ex_rows_, stream);
                ++bucket;
            }
        };
        dispatch_v8(false, ex_plan_);
        if (n_fetched) {
            tier_->await_fetch(st);
            kernels::pdl_state().plain = 1;
            dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
        }
    } else {
        const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
            int m = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        const int nhits = make_plan(*h_plan_, false);
        const auto gpu_share = [&] {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
        };
        if (shared_out && nhits) {
            cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) nhits];
            bool run_eager = false;
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    err = "deepseek41: cannot capture a layer's experts";
                    return false;
                }
                gpu_share();
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                if (ce != cudaSuccess) {
                    if (g) cudaGraphDestroy(g);
                    err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ce);
                    return false;
                }
                const cudaError_t ci = cudaGraphInstantiateWithFlags(&exec, g, 0);
                cudaGraphDestroy(g);
                if (ci == cudaErrorMemoryAllocation) {
                    if (exec) {
                        (void) cudaGraphExecDestroy(exec);
                        exec = nullptr;
                    }
                    (void) cudaGetLastError();
                    if (!sc_->share_g_oom_warned) {
                        sc_->share_g_oom_warned = true;
                        basalt::log::warn("basalt deepseek41",
                                          "expert graph instantiate out of memory: falling back to eager launch");
                    }
                    run_eager = true;
                } else if (ci != cudaSuccess) {
                    if (exec) {
                        (void) cudaGraphExecDestroy(exec);
                        exec = nullptr;
                    }
                    err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
                    return false;
                } else {
                    sc_->share_g_oom_warned = false;
                }
            }
            if (run_eager) {
                gpu_share();
                if (const cudaError_t ee = cudaGetLastError(); ee != cudaSuccess) {
                    err = std::string("deepseek41: launching a layer's experts failed: ") + cudaGetErrorString(ee);
                    return false;
                }
            } else if (core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                err = "deepseek41: launching a layer's experts failed";
                return false;
            }
        } else if (!shared_out && nhits) {
            gpu_share();
        }
        if (n_fetched) {
            ExpertPlan plan2;
            make_plan(plan2, true);
            tier_->await_fetch(st);
            kernels::pdl_state().plain = 1;
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    const bool peer_p2p = peer && peer->has_p2p_out();
    RowPtrs rp{};
    for (int k = 0; k < K; ++k)
        rp.p[k] = (lk.dev[k] || (peer_p2p && lk.peer[k])) ? ex_rows_ + (size_t) k * g_.n_embd
                  : lk.dropped[k] ? tier_->zero_row() : d_rows_ + (size_t) k * g_.n_embd;
    if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
        kernels::pdl_state().plain = 1;
    }
    weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out);
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    // the CPU's share ran while the GPU works; its rows land in the router index's row
    if (cpu) join.now();
    if (reading) {
        if (!tier_->await_reads(err)) return false;
        tier_->start_cpu(tl, h_x_, lk, h_rows_, /*reading=*/true);
        join.tier = tier_.get();
        join.now();
    }
    if (cpu || reading || scratch) tier_->promote(tl, lk);
    if (!peer_join.now(err)) return false;
    jw.raise();
    tier_->mark_gap(st);
    tier_->pump(-1, 3);
    for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
    sc_->ids_read = false;
    return overlap_ok;
}

bool KernelOps::shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
    if (gt->type == 46 && up->type == 46) {
        kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, sh_q1_, sh_g_, sh_u_, kAttnEmbd, nf, T, stream);
    } else {
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
        kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
    }
    kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, 1, nf * T, nf * T, stream);
    kernels::native_quantize_q8_1(sh_h_, sh_q2_, nf, T, stream);
    kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
    m_.apply_proj_edit(il, ProjEditSite::FfnSharedDown, out, T, stream);
    return true;
}

// the card's decode indexer workspace, one for every session (DsModel::decode_iws)
bool KernelOps::shared_iws(size_t bytes) {
    std::shared_ptr<void>& w = m_.decode_iws(card_);
    if (!w) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        const int dev = dev_;
        w = std::shared_ptr<void>(v, [dev](void* q) {
            core::OnDevice here(dev);
            cudaFree(q);
        });
    }
    iws_hold_ = w;
    iws_ = w.get();
    iws_bytes_ = bytes;
    return true;
}

bool KernelOps::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs_.push_back(v);
    *p = v;
    return true;
}

bool KernelOps::oom(std::string& err) {
    err = "out of device memory for the attention state";
    return false;
}

}  // namespace basalt::models::deepseek41
