// src/core/peer_experts_run.cpp - peer experts: planning, row compaction, on-peer weighted reduction, and launches.
#include "peer_experts_internal.hpp"
#include "basalt/core/pcie_d2h_fence.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/peer_plan.hpp"
#include "basalt/core/window_clock.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include "basalt/log.hpp"

namespace basalt::core {

namespace {

bool is_exl3_family(int t) {
    return basalt::kernels::cpu::exl3_supported(t) || basalt::kernels::cpu::stq_pair_supported(t);
}

bool is_full_stq_layout(const basalt::kernels::NativeExpertLayout& L) {
    return is_exl3_family(L.gu_type) && is_exl3_family(L.d_type);
}

bool reject_mixed_stq_native(const basalt::kernels::NativeExpertLayout& L, std::string& err) {
    if (is_exl3_family(L.gu_type) == is_exl3_family(L.d_type)) return false;
    err = "peer experts: mixed STQ/EXL3 and native gate/up/down layouts are not supported";
    return true;
}

/// Whether the current device runs the tile products for L: the tiles are built for Blackwell (an Ada peer keeps q8_1).
bool tile_layer(const basalt::kernels::NativeExpertLayout& L) {
    if (L.gu_type == 40) return false;   // NVFP4 tile products stall in the peer context at batch shapes; the grouped path serves them
    if (!basalt::kernels::moe::tile_layout_ok(L)) return false;
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           major >= 12;
}

/// A layer's experts for the plan block `dm` (device): the tile products on rows in `xh`, h in `scratch`, rows into `out`.
void tile_experts(const basalt::kernels::NativeExpertLayout& L, int n_expert, const Meta* dm, int pairs, const void* xh,
                  void* scratch, float* out, cudaStream_t s) {
    namespace moe = basalt::kernels::moe;
    const moe::TilePlan p{dm->ptr, dm->start, dm->count, dm->dst, dm->tok, pairs};
    moe::gate_up_layout(L, n_expert, p, static_cast<const uint16_t*>(xh), static_cast<uint16_t*>(scratch), s);
    moe::down_layout(L, n_expert, p, static_cast<const uint16_t*>(scratch), out, s);
}

void copy_reduce_plan(Meta& dst, const PeerActivePlan& ap, bool linear_dst = false) {
    for (int m = 0; m <= ap.n_active; ++m) dst.reduce_start[m] = ap.reduce_start[(size_t) m];
    for (int m = 0; m < ap.n_active; ++m) dst.reduce_dst[m] = linear_dst ? m : ap.reduce_dst[(size_t) m];
    const int total = (int) ap.reduce_src.size();
    for (int r = 0; r < total; ++r) {
        dst.reduce_src[r] = ap.reduce_src[(size_t) r];
        dst.reduce_w[r] = ap.reduce_w[(size_t) r];
    }
}

/// Copies only the active FP32 rows from host `src` to device `dst` (staging through pinned `h_stage` when given).
bool copy_active_fp32_runs(float* dst, const float* src, float* h_stage, const int32_t* active_tok, int n_active,
                           int64_t n_embd, cudaStream_t s, std::string& err) {
    if (h_stage != nullptr) {
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        for (int i = 0; i < n_active; ++i)
            std::memcpy(h_stage + (size_t) i * (size_t) n_embd, src + (size_t) active_tok[i] * (size_t) n_embd,
                        row_bytes);
        return ck(cudaMemcpyAsync(dst, h_stage, (size_t) n_active * row_bytes, cudaMemcpyHostToDevice, s),
                  "compacted input", err);
    }
    for (int i = 0; i < n_active;) {
        int j = i + 1;
        while (j < n_active && active_tok[j] == active_tok[j - 1] + 1) ++j;
        const size_t cnt = (size_t) (j - i);
        const size_t bytes = cnt * (size_t) n_embd * sizeof(float);
        if (!ck(cudaMemcpyAsync(dst + (size_t) i * (size_t) n_embd,
                                src + (size_t) active_tok[i] * (size_t) n_embd, bytes, cudaMemcpyHostToDevice, s),
                "compacted input", err))
            return false;
        i = j;
    }
    return true;
}

}  // namespace

bool PeerExperts::plan(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                       const float* weights, const int32_t* reduce_dst, int& groups, int& rows, int& active_tok,
                       std::string& err) {
    row_of_.clear();
    plan_experts_.clear();
    fplan_experts_.clear();
    groups = rows = active_tok = 0;
    fetched_groups_ = fetched_rows_ = fetched_reduce_toks_ = 0;
    Meta& m = *(Meta*) h_meta_;
    std::memset(m.count, 0, sizeof(m.count));
    m.start[0] = 0;

    PeerActivePlan ap;
    if (!build_peer_active_plan(ids, n_tok, k, kind, weights, reduce_dst, ap, err, g_cap)) return false;

    if (layer < 0 || layer >= n_layers_) {
        err = "peer experts: layer out of range";
        std::memset(m.count, 0, sizeof(m.count));
        return false;
    }
    for (int g = 0; g < ap.res_groups; ++g) {
        const int32_t eid = ap.res_experts[(size_t) g];
        if (eid < 0 || eid >= n_expert_) {
            err = "peer experts: expert id out of range";
            std::memset(m.count, 0, sizeof(m.count));
            return false;
        }
        const int32_t slot = res_[(size_t) (layer * n_expert_ + eid)];
        if (slot < 0) {
            err = "peer experts: an entry was planned for the peer but is not resident";
            std::memset(m.count, 0, sizeof(m.count));
            return false;
        }
        m.ptr[g] = (unsigned long long) cache_.device_slot(slot);
        m.start[g] = ap.res_start[(size_t) g];
    }
    m.start[ap.res_groups] = ap.res_rows;
    for (int r = 0; r < ap.res_rows; ++r) {
        m.dst[r] = ap.res_dst[(size_t) r];
        m.tok[r] = ap.res_tok[(size_t) r];
        m.out_row[r] = ap.res_out_row[(size_t) r];
    }
    for (int a = 0; a < ap.n_active; ++a) m.active_tok[a] = ap.active_tok[(size_t) a];

    if (ap.fetch_rows > 0) {
        if (!h_fplan_) {
            err = "peer experts: fetched entries planned without open_scratch";
            std::memset(m.count, 0, sizeof(m.count));
            return false;
        }
        Meta& fm = *(Meta*) h_fplan_;
        std::memset(fm.count, 0, sizeof(fm.count));
        for (int g = 0; g < ap.fetch_groups; ++g) {
            const int32_t eid = ap.fetch_experts[(size_t) g];
            int s = 0;
            while (s < scratch_used_ && scratch_[(size_t) s] != eid) ++s;
            if (s == scratch_used_) {
                err = "peer experts: an entry was planned in a scratch slot that holds no such expert";
                std::memset(m.count, 0, sizeof(m.count));
                return false;
            }
            fm.ptr[g] = (unsigned long long) scratch_ptr_[(size_t) s];
            fm.start[g] = ap.fetch_start[(size_t) g];
        }
        fm.start[ap.fetch_groups] = ap.fetch_rows;
        for (int r = 0; r < ap.fetch_rows; ++r) {
            fm.dst[r] = ap.fetch_dst[(size_t) r];
            fm.tok[r] = ap.fetch_tok[(size_t) r];
            fm.out_row[r] = ap.fetch_out_row[(size_t) r];
        }
        fm.count[0] = ap.fetch_groups;
        fm.count[1] = ap.fetch_rows;
        fm.count[2] = ap.n_active;
        fm.count[3] = ap.reduce ? 0 : ap.fetch_rows;
        fm.count[4] = ap.reduce ? ap.n_active : 0;
        if (ap.reduce) copy_reduce_plan(fm, ap);
        fplan_experts_ = std::move(ap.fetch_experts);
        fetched_groups_ = ap.fetch_groups;
        fetched_rows_ = ap.fetch_rows;
        fetched_reduce_toks_ = ap.reduce ? ap.n_active : 0;
        experts_ += ap.fetch_groups;
        entries_ += ap.fetch_rows;
    }

    m.count[0] = ap.res_groups;
    m.count[1] = ap.res_rows;
    m.count[2] = ap.n_active;
    if (ap.reduce) {
        m.count[3] = 0;
        m.count[4] = ap.fetch_rows == 0 ? ap.n_active : 0;
        if (ap.fetch_rows == 0) copy_reduce_plan(m, ap);
        row_of_ = ap.reduce_dst;
    } else {
        m.count[3] = ap.res_rows;
        m.count[4] = 0;
        row_of_ = ap.res_out_row;
    }
    plan_experts_ = std::move(ap.res_experts);
    groups = ap.res_groups;
    rows = ap.res_rows;
    active_tok = ap.n_active;
    experts_ += groups;
    entries_ += rows;
    return true;
}

bool PeerExperts::launch_stq_v8(int64_t layer, void* h_meta, const void* meta_map, void* d_meta,
                                const std::vector<int32_t>& experts, int groups, int rows, cudaStream_t s,
                                std::string& err, float* out_override, bool emit_scatter, int reduce_toks) {
    if (groups <= 0 || rows <= 0) return true;
    if (armed_L_.gate_softcap > 0.f || armed_L_.up_softcap > 0.f || armed_L_.gelu) {
        err = "peer experts: STQ/EXL3 peer dispatch does not support GELU or SwiGLU softcaps";
        return false;
    }
    if (groups > kMetaMax || (int) experts.size() != groups) {
        err = "peer experts: STQ group count mismatch";
        return false;
    }
    Meta* hm = (Meta*) h_meta;
    Meta* dm = (Meta*) d_meta;
    const bool has_layer_types = layer >= 0 && (size_t) layer < stq_gu_types_.size() && !stq_gu_types_[(size_t) layer].empty();
    const size_t vec_bytes = basalt::kernels::cpu::exl3_vec_bytes(n_embd_, n_ff_);
    int gu_t_of[kMetaMax], d_t_of[kMetaMax];
    size_t up_off_of[kMetaMax];
    for (int g = 0; g < groups; ++g) {
        int gt = armed_L_.gu_type;
        int dt = armed_L_.d_type;
        if (has_layer_types) {
            const int32_t e = experts[(size_t) g];
            if (e < 0 || (size_t) e >= stq_gu_types_[(size_t) layer].size() ||
                (size_t) e >= stq_d_types_[(size_t) layer].size()) {
                err = "peer experts: STQ expert id out of range";
                return false;
            }
            gt = stq_gu_types_[(size_t) layer][(size_t) e];
            dt = stq_d_types_[(size_t) layer][(size_t) e];
        }
        if (!basalt::kernels::exl3_expert_supported(gt, dt, n_embd_, n_ff_)) {
            err = "peer experts: unsupported STQ/EXL3 expert type";
            return false;
        }
        const basalt::kernels::NativeExpertLayout lb = basalt::kernels::exl3_expert_layout(gt, dt, n_embd_, n_ff_);
        hm->vec_off[g] = (uint32_t) (lb.bytes - vec_bytes);
        hm->dn_off[g] = (uint32_t) lb.down_off;
        gu_t_of[g] = gt;
        d_t_of[g] = dt;
        up_off_of[g] = lb.up_off;
    }
    constexpr int kMaxRateBuckets = 32;
    basalt::kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
    uint8_t gdone[kMetaMax], ddone[kMetaMax];
    std::fill_n(gdone, groups, (uint8_t) 0);
    std::fill_n(ddone, groups, (uint8_t) 0);
    for (int g0 = 0; g0 < groups; ++g0) {
        if (!gdone[g0]) {
            if (n_gu >= kMaxRateBuckets) {
                err = "peer experts: too many distinct STQ gate/up rates";
                return false;
            }
            const int t = gu_t_of[g0];
            const int off = gpos;
            for (int g = g0; g < groups; ++g)
                if (!gdone[g] && gu_t_of[g] == t) {
                    gdone[g] = 1;
                    hm->gu_idx[gpos++] = g;
                }
            gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
        }
        if (!ddone[g0]) {
            if (n_d >= kMaxRateBuckets) {
                err = "peer experts: too many distinct STQ down rates";
                return false;
            }
            const int t = d_t_of[g0];
            const int off = dpos;
            for (int g = g0; g < groups; ++g)
                if (!ddone[g] && d_t_of[g] == t) {
                    ddone[g] = 1;
                    hm->d_idx[dpos++] = g;
                }
            d_b[n_d++] = {t, off, dpos - off, 0};
        }
    }
    if (meta_map != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        if (reduce_toks > 0) {
            basalt::kernels::copy_i32_from_mapped_wide((int32_t*) d_meta, (const int32_t*) meta_map, kFullMetaWords, s);
        } else {
            // Skip active_tok and reduce_* (20 KB) when on-peer reduction is inactive so C=1/non-reduced STQ copies
            // match the compact 40 KB baseline.
            basalt::kernels::MappedSegs segs{};
            segs.count = 2;
            segs.dst[0] = (int32_t*) d_meta;
            segs.src[0] = (const int32_t*) meta_map;
            segs.n[0] = (int) (offsetof(Meta, active_tok) / 4);
            segs.dst[1] = (int32_t*) ((uint8_t*) d_meta + offsetof(Meta, vec_off));
            segs.src[1] = (const int32_t*) ((const uint8_t*) meta_map + offsetof(Meta, vec_off));
            segs.n[1] = (int) ((sizeof(Meta) - offsetof(Meta, vec_off)) / 4);
            basalt::kernels::copy_i32_segs_from_mapped(segs, s);
        }
    } else if (!ck(cudaMemcpyAsync(d_meta, h_meta, sizeof(Meta), cudaMemcpyHostToDevice, s), "stq plan", err)) {
        return false;
    }
    int max_rows = 0;
    for (int g = 0; g < groups; ++g) max_rows = std::max(max_rows, hm->start[g + 1] - hm->start[g]);
    basalt::kernels::exl3_expert_grouped_v8(n_embd_, n_ff_, dm->ptr, dm->start, dm->count, dm->dst, dm->tok,
                                            dm->vec_off, dm->dn_off, dm->gu_idx, gu_b, n_gu, dm->d_idx, d_b, n_d,
                                            rows, d_x_, d_scratch_, d_out_, s, armed_L_.swiglu_limit, max_rows);
    float* dst = out_override != nullptr ? out_override : scatter_dst();
    if (dst == nullptr) return true;
    if (reduce_toks > 0) {
        basalt::kernels::reduce_weighted_rows_f32(d_out_, dst, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                  dm->reduce_dst, reduce_toks, n_embd_, s);
    } else if (emit_scatter) {
        if (out_override != nullptr) {
            try {
                basalt::kernels::scatter_rows_f32(d_out_, out_override, dm->out_row, rows, n_embd_, s);
            } catch (const std::exception& e) {
                err = std::string("peer experts: scatter: ") + e.what();
                return false;
            }
        } else {
            basalt::kernels::scatter_rows_f32(d_out_, dst, dm->out_row, rows, n_embd_, s, dm->count + 3);
        }
    }
    return true;
}

namespace {

/// Whether two layouts run the same grouped kernels.
bool same_kernels(const basalt::kernels::NativeExpertLayout& a, const basalt::kernels::NativeExpertLayout& b) {
    return a.gu_type == b.gu_type && a.up_type == b.up_type && a.d_type == b.d_type && a.n_embd == b.n_embd &&
           a.n_ff == b.n_ff && (a.swiglu_limit > 0.0f) == (b.swiglu_limit > 0.0f) &&
           (a.gate_softcap > 0.0f) == (b.gate_softcap > 0.0f) && a.gelu == b.gelu;
}

}  // namespace

bool PeerExperts::reject_non_stq_on_older_peer(std::string& err) const {
    if (cc_major_ == 0 || cc_major_ >= 8) return false;
    if (cc_major_ == 7 && cc_minor_ == 5) {
        err = "peer experts: peer card is sm_75: -DPEER_TURING=ON supports STQ/EXL3 routed experts only";
        return true;
    }
    err = "peer experts: peer card is sm_" + std::to_string(cc_major_) + std::to_string(cc_minor_) +
          ": peer kernels require sm_80+ (or sm_75 for STQ/EXL3 with -DPEER_TURING=ON)";
    return true;
}

bool PeerExperts::preload_layouts(const std::vector<kernels::NativeExpertLayout>& layouts, std::string& err) {
    On on(device_);
    const cudaStream_t s = stream_;
    // Eagerly load wait_word on this device (*go_ is 0 at open_plain, so waiting for 0 returns immediately).
    if (go_map_ != nullptr && !armed_ && !queued_) basalt::kernels::wait_word(go_map_, 0, s);
    std::vector<kernels::NativeExpertLayout> preloaded;
    bool any_stq = has_stq_layers_;
    for (const kernels::NativeExpertLayout& L : layouts) {
        if (L.bytes == 0) continue;
        if (reject_mixed_stq_native(L, err)) return false;
        if (is_full_stq_layout(L)) {
            any_stq = true;
            continue;
        }
        if (reject_non_stq_on_older_peer(err)) return false;
        bool seen = false;
        for (const auto& o : preloaded) seen = seen || same_kernels(o, L);
        if (seen) continue;
        int32_t* none = nullptr;
        if (!ck(cudaMalloc(&none, 256), "preload plan", err)) return false;
        if (!ck(cudaMemsetAsync(none, 0, 256, s), "preload plan", err)) { cudaFree(none); return false; }
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
        if (tile_layer(L)) {
            basalt::kernels::PdlScope peer_plain(false);
            basalt::kernels::moe::rows_xh(L, d_x_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
            basalt::kernels::moe::rows_xh_active(L, d_x_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, none, none, s);
            const basalt::kernels::moe::TilePlan w{(const unsigned long long*) none, none, none, none, none, 1};
            basalt::kernels::moe::warm_layout(L, (int) n_expert_, w, (uint16_t*) d_q8_, (uint16_t*) d_scratch_, d_out_, s);
        } else {
            basalt::kernels::quantize_q8_1_rows_copy(d_x_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, s);
            basalt::kernels::quantize_q8_1_active_rows_copy(d_x_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, none, none, s);
            basalt::kernels::copy_q8_1_active_rows_copy(d_q8_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, none, none, s);
            basalt::kernels::quantize_q8_1_rows(d_x_, 1, n_embd_, d_q8_, s);
            basalt::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 1, d_q8_,
                                                   d_scratch_, d_out_, s, 1);
            basalt::kernels::native_grouped_set_mma_hint(true);
            basalt::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 1, d_q8_,
                                                   d_scratch_, d_out_, s, 1);
            basalt::kernels::native_grouped_set_mma_hint(false);
            basalt::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 160, d_q8_,
                                                   d_scratch_, d_out_, s, 1);
        }
        basalt::kernels::native_grouped_set_dependents(dep_prev);
        cudaFree(none);
        preloaded.push_back(L);
        if (std::none_of(loaded_.begin(), loaded_.end(), [&](const kernels::NativeExpertLayout& o) { return same_kernels(o, L); }))
            loaded_.push_back(L);
    }
    float* dst = rows_map_;
    if (!dst && h_out_ != nullptr) {
        float* dev_out = nullptr;
        if (!ck(cudaHostGetDevicePointer((void**) &dev_out, h_out_, 0), "preload scatter destination", err)) return false;
        dst = dev_out;
    }
    if (n_embd_ % 4 == 0) {
        if (dst == nullptr) dst = d_out_;
        int32_t* idx = nullptr;
        if (!ck(cudaMalloc(&idx, 16 * sizeof(int32_t)), "preload scatter", err)) return false;
        if (!ck(cudaMemsetAsync(idx, 0, 16 * sizeof(int32_t), s), "preload scatter", err)) { cudaFree(idx); return false; }
        basalt::kernels::scatter_rows_f32(d_out_, dst, idx, 1, n_embd_, s);
        basalt::kernels::scatter_rows_f32(d_out_, dst, idx, 1, n_embd_, s, idx + 1);
        basalt::kernels::gather_rows_f32(d_x_, d_x_, idx, 1, n_embd_, s, idx + 1);
        basalt::kernels::reduce_weighted_rows_f32(d_out_, dst, idx, idx, reinterpret_cast<const float*>(idx), idx, 1,
                                                  n_embd_, s, idx + 1);
        cudaFree(idx);
    }
    if (any_stq) maybe_preload_stq_turing();
    return ck(cudaStreamSynchronize(s), "peer kernel preload", err);
}

bool PeerExperts::preload_kernels(std::string& err) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    if ((int64_t) lay.fmt.size() < n_layers_) {
        err = "peer experts: the expert layout has fewer layer formats than the peer was opened with";
        return false;
    }
    std::vector<kernels::NativeExpertLayout> layouts;
    layouts.reserve((size_t) n_layers_);
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        const auto& f = lay.fmt[(size_t) layer];
        auto L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.swiglu_limit, f.up_type);
        L.gate_softcap = f.gate_softcap;
        L.up_softcap = f.up_softcap;
        L.gelu = f.gelu;
        layouts.push_back(L);
    }
    return preload_layouts(layouts, err);
}

bool PeerExperts::arm(const kernels::NativeExpertLayout& L, const float* x, int64_t n_tok, int64_t k, int64_t grid_groups,
                      std::string& err) {
    if (armed_ && !raise(0, nullptr, nullptr, err)) return false;
    if (queued_ && !idle(err)) return false;
    scratch_used_ = 0;
    scratch_off_ = 0;
    fetched_groups_ = fetched_rows_ = fetched_reduce_toks_ = 0;
    const int64_t cap = n_tok * k;
    if (cap <= 0 || cap > g_cap) { err = "peer experts: window too large"; return false; }
    On on(device_);
    const cudaStream_t s = stream_;
    if (x != x_host_) {
        if (!ck(cudaHostGetDevicePointer((void**) &x_map_, const_cast<float*>(x), 0), "mapped activations", err)) return false;
        x_host_ = x;
    }
    if (reject_mixed_stq_native(L, err)) return false;
    const bool stq = is_full_stq_layout(L) || (L.gu_type <= 0 && L.d_type <= 0 && has_stq_layers_);
    if (stq) {
        if (L.gate_softcap > 0.f || L.up_softcap > 0.f || L.gelu) {
            err = "peer experts: STQ/EXL3 peer dispatch does not support GELU or SwiGLU softcaps";
            return false;
        }
        if (!ensure_stq_scratch(err)) return false;
        maybe_preload_stq_turing();
        armed_ = true;
        armed_stq_ = true;
        armed_tok_ = n_tok;
        armed_k_ = k;
        armed_L_ = L;
        queued_ = false;
        return true;
    }
    if (reject_non_stq_on_older_peer(err)) return false;
    armed_stq_ = false;
    Meta* dm = (Meta*) d_meta_;
    const Meta* hm_map = (const Meta*) meta_map_;
    if (std::none_of(loaded_.begin(), loaded_.end(), [&](const kernels::NativeExpertLayout& o) { return same_kernels(o, L); })) {
        const int32_t* none = (const int32_t*) (go_map_ + 8);
        if (tile_layer(L)) {
            basalt::kernels::PdlScope peer_plain(false);
            basalt::kernels::moe::rows_xh_active(L, x_map_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, none, none, s);
            const basalt::kernels::moe::TilePlan w{dm->ptr, none, none, dm->dst, dm->tok, 1};
            basalt::kernels::moe::warm_layout(L, (int) n_expert_, w, (uint16_t*) d_q8_, (uint16_t*) d_scratch_, d_out_, s);
        } else {
            basalt::kernels::quantize_q8_1_active_rows_copy(x_map_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, none, none, s);
            const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
            basalt::kernels::native_expert_grouped(L, dm->ptr, none, none, dm->dst, dm->tok, 1, 1, d_q8_, d_scratch_, d_out_, s, 1);
            basalt::kernels::native_grouped_set_dependents(dep_prev);
        }
        if (float* dst = scatter_dst(); dst != nullptr) {
            basalt::kernels::scatter_rows_f32(d_out_, dst, dm->out_row, 1, n_embd_, s, none);
            basalt::kernels::reduce_weighted_rows_f32(d_out_, dst, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                      dm->reduce_dst, 1, n_embd_, s, none);
        }
        loaded_.push_back(L);
    }
    basalt::kernels::wait_word(go_map_, ++go_seq_, s);
    if (tile_layer(L)) {
        basalt::kernels::PdlScope peer_plain(false);
        basalt::kernels::moe::rows_xh_active(L, x_map_, (int) n_tok, (uint16_t*) d_q8_, meta_map_, d_meta_,
                                             kBaseMetaWords, hm_map->active_tok, hm_map->count + 2, s);
        tile_experts(L, (int) n_expert_, dm, (int) cap, d_q8_, d_scratch_, d_out_, s);
    } else {
        basalt::kernels::quantize_q8_1_active_rows_copy(x_map_, n_tok, n_embd_, d_q8_, meta_map_, d_meta_,
                                                        kBaseMetaWords, hm_map->active_tok, hm_map->count + 2, s);
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
        basalt::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, cap, cap, d_q8_, d_scratch_,
                                               d_out_, s, std::min(cap, std::max<int64_t>(1, grid_groups)));
        basalt::kernels::native_grouped_set_dependents(dep_prev);
    }
    if (float* dst = scatter_dst(); dst != nullptr) {
        basalt::kernels::scatter_rows_f32(d_out_, dst, dm->out_row, cap, n_embd_, s, dm->count + 3);
        basalt::kernels::reduce_weighted_rows_f32(d_out_, dst, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                  dm->reduce_dst, n_tok, n_embd_, s, dm->count + 4);
    }
    armed_ = queued_ = true;
    armed_tok_ = n_tok;
    armed_k_ = k;
    armed_L_ = L;
    return true;
}

bool PeerExperts::arm_q8(const kernels::NativeExpertLayout& L, const void* x_q8, int64_t n_tok, int64_t k,
                         int64_t grid_groups, std::string& err) {
    if (armed_ && !raise(0, nullptr, nullptr, err)) return false;
    if (queued_ && !idle(err)) return false;
    scratch_used_ = 0;
    scratch_off_ = 0;
    fetched_groups_ = fetched_rows_ = fetched_reduce_toks_ = 0;
    const int64_t cap = n_tok * k;
    if (cap <= 0 || cap > g_cap) { err = "peer experts: window too large"; return false; }
    On on(device_);
    if (reject_mixed_stq_native(L, err)) return false;
    if (is_full_stq_layout(L) || (L.gu_type <= 0 && L.d_type <= 0 && has_stq_layers_) || tile_layer(L)) {
        err = "peer experts: arm_q8 supports Q8_1 grouped formats only";
        return false;
    }
    if (reject_non_stq_on_older_peer(err)) return false;
    const cudaStream_t s = stream_;
    if (x_q8 != x_q8_host_) {
        if (!ck(cudaHostGetDevicePointer((void**) &x_q8_map_, const_cast<void*>(x_q8), 0), "mapped q8 activations", err))
            return false;
        x_q8_host_ = x_q8;
    }
    armed_stq_ = false;
    Meta* dm = (Meta*) d_meta_;
    const Meta* hm_map = (const Meta*) meta_map_;
    if (std::none_of(loaded_.begin(), loaded_.end(), [&](const kernels::NativeExpertLayout& o) { return same_kernels(o, L); })) {
        const int32_t* none = (const int32_t*) (go_map_ + 8);
        basalt::kernels::copy_q8_1_active_rows_copy(x_q8_map_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, none, none, s);
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
        basalt::kernels::native_expert_grouped(L, dm->ptr, none, none, dm->dst, dm->tok, 1, 1, d_q8_, d_scratch_, d_out_, s, 1);
        basalt::kernels::native_grouped_set_dependents(dep_prev);
        if (float* dst = scatter_dst(); dst != nullptr) {
            basalt::kernels::scatter_rows_f32(d_out_, dst, dm->out_row, 1, n_embd_, s, none);
            basalt::kernels::reduce_weighted_rows_f32(d_out_, dst, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                      dm->reduce_dst, 1, n_embd_, s, none);
        }
        loaded_.push_back(L);
    }
    basalt::kernels::wait_word(go_map_, ++go_seq_, s);
    basalt::kernels::copy_q8_1_active_rows_copy(x_q8_map_, n_tok, n_embd_, d_q8_, meta_map_, d_meta_, kBaseMetaWords,
                                                hm_map->active_tok, hm_map->count + 2, s);
    const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
    basalt::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, cap, cap, d_q8_, d_scratch_,
                                           d_out_, s, std::min(cap, std::max<int64_t>(1, grid_groups)));
    basalt::kernels::native_grouped_set_dependents(dep_prev);
    if (float* dst = scatter_dst(); dst != nullptr) {
        basalt::kernels::scatter_rows_f32(d_out_, dst, dm->out_row, cap, n_embd_, s, dm->count + 3);
        basalt::kernels::reduce_weighted_rows_f32(d_out_, dst, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                  dm->reduce_dst, n_tok, n_embd_, s, dm->count + 4);
    }
    armed_ = queued_ = true;
    armed_tok_ = n_tok;
    armed_k_ = k;
    armed_L_ = L;
    return true;
}

bool PeerExperts::raise(int64_t layer, const int32_t* ids, const int32_t* kind, std::string& err, const float* weights,
                        const int32_t* reduce_dst) {
    if (!armed_) return true;
    int groups = 0, rows = 0, active_tok = 0;
    const bool ok = plan(layer, ids, armed_tok_, armed_k_, kind, weights, reduce_dst, groups, rows, active_tok, err);
    armed_ = false;
    armed_layer_ = layer;
    armed_reduce_ = (weights != nullptr);
    armed_active_tok_ = active_tok;
    launched_rows_ = armed_reduce_ ? active_tok : rows;
    launched_direct_ = true;
    if (armed_stq_) {
        if (!ok) return false;
        if (active_tok == 0) return true;
        On on(device_);
        std::atomic_thread_fence(std::memory_order_release);
        if (active_tok == armed_tok_) {
            basalt::kernels::exl3_copy_rows(x_map_, d_x_, armed_tok_ * n_embd_, stream_);
        } else {
            const Meta* hm_map = (const Meta*) meta_map_;
            basalt::kernels::gather_rows_f32(x_map_, d_x_, hm_map->active_tok, active_tok, n_embd_, stream_);
        }
        queued_ = true;
        if (groups > 0 && !launch_stq_v8(layer, h_meta_, meta_map_, d_meta_, plan_experts_, groups, rows, stream_, err,
                                         nullptr, /*emit_scatter=*/!armed_reduce_,
                                         /*reduce_toks=*/(armed_reduce_ && fetched_rows_ == 0) ? active_tok : 0))
            return false;
        return true;
    }
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint32_t*) go_ = go_seq_;
    return ok;
}

bool PeerExperts::open_scratch(int n, uint64_t bytes, std::string& err) {
    On on(device_);
    const uint64_t stride = (bytes + 255) / 256 * 256;
    const bool ok = ck(cudaMalloc((void**) &scratch_base_, stride * (uint64_t) n), "scratch slots", err) &&
                    ck(cudaStreamCreateWithFlags(&fetch_, cudaStreamNonBlocking), "fetch stream", err) &&
                    ck(cudaEventCreateWithFlags(&fetch_ev_, cudaEventDisableTiming), "fetch event", err) &&
                    ck(cudaHostAlloc(&h_fplan_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "fetched plan staging", err) &&
                    ck(cudaHostGetDevicePointer(&fplan_map_, h_fplan_, 0), "mapped fetched plan", err) &&
                    ck(cudaMalloc(&d_fplan_, sizeof(Meta)), "fetched plan", err);
    if (!ok) return false;
    scratch_bytes_ = stride;
    scratch_total_bytes_ = stride * (uint64_t) n;
    scratch_off_ = 0;
    const int cap = std::min<int>((int) kMetaMax, std::max<int>(n, 2 * n));
    scratch_.assign((size_t) cap, -1);
    scratch_ptr_.assign((size_t) cap, nullptr);
    return true;
}

bool PeerExperts::scratch_fits(uint64_t bytes) const {
    const uint64_t aligned = (bytes + 255ull) & ~uint64_t(255u);
    return scratch_base_ != nullptr && scratch_used_ < (int) scratch_.size() &&
           aligned > 0 && scratch_off_ + aligned <= scratch_total_bytes_;
}

const uint8_t* PeerExperts::fetch(int64_t expert, const uint8_t* src, uint64_t bytes) {
    if (!scratch_fits(bytes)) return nullptr;
    const uint64_t aligned = (bytes + 255ull) & ~uint64_t(255u);
    const int s = scratch_used_++;
    scratch_[(size_t) s] = expert;
    uint8_t* dst = scratch_base_ + scratch_off_;
    scratch_off_ += aligned;
    scratch_ptr_[(size_t) s] = dst;
    On on(device_);
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, fetch_);
    cudaEventRecord(fetch_ev_, fetch_);
    return dst;
}

bool PeerExperts::fetched(int64_t expert) const {
    for (int s = 0; s < scratch_used_; ++s)
        if (scratch_[(size_t) s] == expert) return true;
    return false;
}

bool PeerExperts::fetch_busy() const {
    return scratch_used_ > 0 && fetch_ev_ != nullptr && cudaEventQuery(fetch_ev_) == cudaErrorNotReady;
}

bool PeerExperts::run_fetched(std::string& err) {
    if (fetched_rows_ == 0) return true;
    On on(device_);
    const cudaStream_t s = stream_;
    if (!ck(cudaStreamWaitEvent(s, fetch_ev_, 0), "fetched experts", err)) return false;
    if (armed_stq_) {
        if (!launch_stq_v8(armed_layer_, h_fplan_, fplan_map_, d_fplan_, fplan_experts_, fetched_groups_, fetched_rows_,
                           s, err, nullptr, /*emit_scatter=*/!armed_reduce_,
                           /*reduce_toks=*/armed_reduce_ ? fetched_reduce_toks_ : 0))
            return false;
    } else {
        Meta* dm = (Meta*) d_fplan_;
        if (tile_layer(armed_L_)) {
            basalt::kernels::PdlScope peer_plain(false);
            basalt::kernels::moe::rows_xh(armed_L_, nullptr, 0, nullptr, fplan_map_, d_fplan_, kBaseMetaWords, s);
            tile_experts(armed_L_, (int) n_expert_, dm, fetched_rows_, d_q8_, d_scratch_, d_out_, s);
        } else {
            basalt::kernels::quantize_q8_1_rows_copy(nullptr, 0, n_embd_, nullptr, fplan_map_, d_fplan_, kBaseMetaWords, s);
            const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
            basalt::kernels::native_expert_grouped(armed_L_, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, fetched_groups_, fetched_rows_,
                                                   d_q8_, d_scratch_, d_out_, s, fetched_groups_);
            basalt::kernels::native_grouped_set_dependents(dep_prev);
        }
        if (float* dst = scatter_dst(); dst != nullptr) {
            if (armed_reduce_) {
                basalt::kernels::reduce_weighted_rows_f32(d_out_, dst, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                          dm->reduce_dst, fetched_reduce_toks_, n_embd_, s,
                                                          dm->count + 4);
            } else {
                basalt::kernels::scatter_rows_f32(d_out_, dst, dm->out_row, fetched_rows_, n_embd_, s, dm->count + 3);
            }
        }
    }
    launched_rows_ += armed_reduce_ ? 0 : fetched_rows_;
    queued_ = true;
    fetched_groups_ = fetched_rows_ = fetched_reduce_toks_ = 0;
    return true;
}

bool PeerExperts::launch_layout(int64_t layer, const kernels::NativeExpertLayout& L, const float* x, const int32_t* ids,
                                int64_t n_tok, int64_t k, const int32_t* kind, std::string& err, float* out,
                                const float* weights, const int32_t* reduce_dst) {
    const bool direct = out != nullptr;
    const bool reduce = weights != nullptr;
    launched_direct_ = false;
    launched_rows_ = 0;
    int groups = 0, rows = 0, active_tok = 0;
    if (!plan(layer, ids, n_tok, k, kind, weights, reduce_dst, groups, rows, active_tok, err)) return false;
    if (groups == 0 || active_tok == 0) return true;
    Meta* hm = (Meta*) h_meta_;
    // Non-direct reduction writes compact rows 0..active_tok-1 into d_x_ -> D2H h_out_ -> finish() copies to row_of_[m].
    if (reduce && !direct) {
        for (int m = 0; m < active_tok; ++m) hm->reduce_dst[m] = m;
    }
    launched_rows_ = reduce ? active_tok : rows;
    On on(device_);
    const cudaStream_t s = stream_;
    if (reject_mixed_stq_native(L, err)) return false;
    if (is_full_stq_layout(L) || (L.gu_type <= 0 && L.d_type <= 0 && is_stq_layer(layer))) {
        armed_L_ = L;
        if (!ensure_stq_scratch(err)) return false;
        maybe_preload_stq_turing();
        if (!copy_active_fp32_runs(d_x_, x, direct ? nullptr : h_x_, hm->active_tok, active_tok, n_embd_, s, err))
            return false;
        float* stq_out = direct ? out : (reduce ? d_x_ : nullptr);
        if (!launch_stq_v8(layer, h_meta_, nullptr, d_meta_, plan_experts_, groups, rows, s, err, stq_out,
                           /*emit_scatter=*/direct && !reduce, /*reduce_toks=*/reduce ? active_tok : 0))
            return false;
        if (direct) {
            launched_direct_ = true;
            return true;
        }
        const size_t out_bytes = (size_t) launched_rows_ * (size_t) n_embd_ * sizeof(float);
        return ck(cudaMemcpyAsync(h_out_, reduce ? d_x_ : d_out_, out_bytes, cudaMemcpyDeviceToHost, s), "results", err) &&
               ck(flush_d2h_tail(h_out_, out_bytes, s), "results fence", err);
    }
    if (reject_non_stq_on_older_peer(err)) return false;
    Meta* dm = (Meta*) d_meta_;
    if (!ck(cudaMemcpyAsync(d_meta_, h_meta_, offsetof(Meta, vec_off), cudaMemcpyHostToDevice, s), "plan", err))
        return false;
    if (tile_layer(L)) {
        if (!copy_active_fp32_runs(d_x_, x, direct ? nullptr : h_x_, hm->active_tok, active_tok, n_embd_, s, err))
            return false;
        basalt::kernels::PdlScope peer_plain(false);
        basalt::kernels::moe::rows_xh(L, d_x_, active_tok, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
        tile_experts(L, (int) n_expert_, dm, rows, d_q8_, d_scratch_, d_out_, s);
    } else {
        // Row-compacted Q8_1 compact wire format: quantize only M_active rows into pinned h_q8_ (3.56x smaller than FP32).
        const size_t q8_row_bytes = (size_t) (n_embd_ / 32) * 36;
        for (int m = 0; m < active_tok; ++m)
            quantize_q8_1_row_cpu(x + (size_t) hm->active_tok[m] * (size_t) n_embd_,
                                  h_q8_ + (size_t) m * q8_row_bytes, n_embd_);
        if (!ck(cudaMemcpyAsync(d_q8_, h_q8_, (size_t) active_tok * q8_row_bytes, cudaMemcpyHostToDevice, s),
                "q8 compacted input", err))
            return false;
        basalt::kernels::native_grouped_set_mma_hint(rows >= 2 * groups);
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
        basalt::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, groups, rows, d_q8_,
                                               d_scratch_, d_out_, s);
        basalt::kernels::native_grouped_set_dependents(dep_prev);
        basalt::kernels::native_grouped_set_mma_hint(false);
    }
    if (reduce) {
        if (direct) {
            basalt::kernels::reduce_weighted_rows_f32(d_out_, out, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                      dm->reduce_dst, active_tok, n_embd_, s);
            launched_direct_ = true;
            return true;
        }
        basalt::kernels::reduce_weighted_rows_f32(d_out_, d_x_, dm->reduce_start, dm->reduce_src, dm->reduce_w,
                                                  dm->reduce_dst, active_tok, n_embd_, s);
        const size_t out_bytes = (size_t) active_tok * (size_t) n_embd_ * sizeof(float);
        return ck(cudaMemcpyAsync(h_out_, d_x_, out_bytes, cudaMemcpyDeviceToHost, s), "reduced results", err) &&
               ck(flush_d2h_tail(h_out_, out_bytes, s), "reduced results fence", err);
    }
    if (direct) {
        try {
            basalt::kernels::scatter_rows_f32(d_out_, out, dm->out_row, rows, n_embd_, s);
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
        launched_direct_ = true;
        return true;
    }
    const size_t out_bytes = (size_t) rows * (size_t) n_embd_ * sizeof(float);
    return ck(cudaMemcpyAsync(h_out_, d_out_, out_bytes, cudaMemcpyDeviceToHost, s), "results", err) &&
           ck(flush_d2h_tail(h_out_, out_bytes, s), "results fence", err);
}

}  // namespace basalt::core
