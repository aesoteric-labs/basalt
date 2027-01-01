// src/kernels/cuda/exl3_kernels.cu - see include/basalt/kernels/exl3_kernels.hpp.
//
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>


// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "exl3_common.cuh"
#include "exl3_in_out.cuh"
#include "exl3_rows.cuh"
#include "exl3_band_pair.cuh"
#include "exl3_gu_swiglu.cuh"
#include "exl3_down_out.cuh"
#include "exl3_dequant.cuh"
#include "exl3_launch.cuh"

namespace basalt::kernels {

bool exl3_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    // the dequantizer's grid y is n_out / 128
    const bool pair = cpu::stq_pair_supported(gu_type) && cpu::stq_pair_supported(d_type);
    return (pair || (cpu::exl3_supported(gu_type) && cpu::exl3_supported(d_type))) && n_embd > 0 && n_ff > 0 &&
           n_embd % kHad == 0 && n_ff % kHad == 0 && n_embd / kHad <= 65535 && n_ff / kHad <= 65535;
}

NativeExpertLayout exl3_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.up_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    const bool pair = cpu::stq_pair_supported(gu_type);
    L.gu_row = pair ? cpu::stq_pair_matrix_bytes(gu_type, n_embd, 1) : cpu::exl3_matrix_bytes(gu_type, n_embd, 1);
    L.up_row = L.gu_row;
    L.d_row = pair ? cpu::stq_pair_matrix_bytes(d_type, n_ff, 1) : cpu::exl3_matrix_bytes(d_type, n_ff, 1);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row + cpu::exl3_vec_bytes(n_embd, n_ff);
    return L;
}

namespace {

struct Exl3ScratchPlan {
    size_t s_xa, s_gu, s_ha, s_dn;
    size_t gu_off_unfused;
    size_t ha_off_unfused;
    size_t dn_off_unfused;
    size_t ha_off_fused;
    size_t dn_off_fused_gu;
    size_t total_bytes;
};

Exl3ScratchPlan plan_exl3_scratch(int64_t cap, int64_t n_embd, int64_t n_ff) {
    const size_t c = (size_t) cap, f = sizeof(float), h = sizeof(__half);
    auto split = [&](size_t rows, int64_t n) {
        return 2 * al256(rows * (size_t) n * h) + al256(rows * (size_t) (n / kHad) * f);
    };
    Exl3ScratchPlan sp{};
    sp.s_xa = split(2 * c, n_embd);
    sp.s_gu = al256(2 * c * (size_t) n_ff * f);
    sp.s_ha = split(c, n_ff);
    sp.s_dn = al256(c * (size_t) n_embd * f);
    // Non-overlapping lifetime aliasing across the PDL-serialized stages:
    //   Unfused GU:  xa [0, s_xa) -> gu [max(s_xa, s_ha), +s_gu) -> ha [0, s_ha) -> dn [s_ha, +s_dn)
    //   Fused GU:    xa [0, s_xa) -> ha [s_xa, +s_ha) -> dn [0, s_dn) (if unfused down; s_dn < s_xa always)
    sp.ha_off_unfused = 0;
    sp.gu_off_unfused = sp.s_ha <= sp.s_xa ? sp.s_xa : sp.s_ha;
    sp.dn_off_unfused = sp.s_ha;
    sp.ha_off_fused = sp.s_xa;
    sp.dn_off_fused_gu = 0;
    const size_t unfused_peak = std::max(sp.gu_off_unfused + sp.s_gu, sp.dn_off_unfused + sp.s_dn);
    sp.total_bytes = std::max(sp.s_xa + sp.s_ha, unfused_peak);
    return sp;
}

ActRef make_act_ref(uint8_t* base, size_t rows, int n) {
    ActRef r;
    const size_t hb = al256(rows * (size_t) n * sizeof(__half));
    r.hi = (__half*) base;
    r.lo = (__half*) (base + hb);
    r.inv = (float*) (base + 2 * hb);
    return r;
}

}  // namespace

// Lifetime-aliased scratch bytes for exl3_expert_grouped / _v8 / _v8_dev.
size_t exl3_expert_scratch_bytes(int64_t cap, int64_t n_embd, int64_t n_ff) {
    return plan_exl3_scratch(cap, n_embd, n_ff).total_bytes;
}

void exl3_copy_rows(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((((uintptr_t) x | (uintptr_t) y) & 15u) == 0 && (n & 3) == 0) {
        const long long n4 = (long long) (n >> 2);
        exl3_copy_f4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const float4*) x, (float4*) y, n4);
    } else {
        exl3_copy_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, (long long) n);
    }
    check("exl3_copy_rows");
}

void exl3_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit, void* down_ready_event) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!exl3_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff)) {
        basalt::log::error("basalt", "exl3_expert_grouped: types %d / %d at %lld x %lld", L.gu_type, L.d_type,
                           (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    if (cap_entries > 65535 || cap_groups > 65535) {   // grid y
        basalt::log::error("basalt", "exl3_expert_grouped: %lld entries, %lld groups", (long long) cap_entries,
                           (long long) cap_groups);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t c = (size_t) cap_entries;
    uint8_t* const p = (uint8_t*) scratch;
    const Exl3ScratchPlan sp = plan_exl3_scratch(cap_entries, ne, nf);
    const ActRef xa = make_act_ref(p, 2 * c, ne);
    float* gu = (float*) (p + sp.gu_off_unfused);
    const ActRef ha = make_act_ref(p + sp.ha_off_unfused, c, nf);
    float* dn = (float*) (p + sp.dn_off_unfused);
    const size_t vec_off = L.bytes - cpu::exl3_vec_bytes(ne, nf);
    const unsigned gy = (unsigned) ((grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups);
    const unsigned ce = (unsigned) cap_entries;

    const dim3 in_grid((unsigned) (2 * ne / kHad), ce);
    exl3_in_kernel<<<in_grid, kHad, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x, xa, vec_off,
                                            nullptr, ne, nf, (long long) cap_entries);
    pdl_note_plain(in_grid);
    PdlScope pdl(true);   // the four after the first start early (the plan and the weights predate the call)
    RowsArgs a{grp_ptr, grp_start, n_groups, xa, gu, 0, L.up_off, (long long) cap_entries, 2, ne, nf};
    if (cpu::stq_pair_supported(L.gu_type)) launch_pair_rows(cpu::stq_pair_n(L.gu_type), dim3((unsigned) (2 * nf / 16), gy), s, a);
    else launch_rows(cpu::exl3_k2(L.gu_type), dim3((unsigned) (2 * nf / 16), gy), s, a);
    launch_pdl(exl3_mid_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               (const float*) gu, ha, vec_off, (const uint32_t*) nullptr, ne, nf, (long long) cap_entries, swiglu_limit);
    if (down_ready_event != nullptr) {
        cudaStreamWaitEvent(s, (cudaEvent_t) down_ready_event, 0);
        pdl_state().plain = 1;
    }
    RowsArgs d{grp_ptr, grp_start, n_groups, ha, dn, L.down_off, (size_t) 0, (long long) cap_entries, 1, nf, ne};
    if (cpu::stq_pair_supported(L.d_type)) launch_pair_rows(cpu::stq_pair_n(L.d_type), dim3((unsigned) (ne / 16), gy), s, d);
    else launch_rows(cpu::exl3_k2(L.d_type), dim3((unsigned) (ne / 16), gy), s, d);
    launch_pdl(exl3_out_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups, ent_dst,
               (const float*) dn, out, vec_off, (const uint32_t*) nullptr, ne, nf);
    check("exl3_expert_grouped");
}

void exl3_expert_grouped_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, const uint32_t* grp_vec_off, const uint32_t* grp_down_off,
                            const int32_t* gu_grp_idx, const Exl3RateBucket* gu_buckets, int n_gu_buckets,
                            const int32_t* d_grp_idx, const Exl3RateBucket* d_buckets, int n_d_buckets,
                            int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                            float swiglu_limit, int max_group_rows, void* down_ready_event) {
    if (cap_entries <= 0 || n_gu_buckets <= 0 || n_d_buckets <= 0) return;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0 || cap_entries > 65535) {
        basalt::log::error("basalt", "exl3_expert_grouped_v8: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries;
    uint8_t* const p = (uint8_t*) scratch;
    const Exl3ScratchPlan sp = plan_exl3_scratch(cap_entries, ne, nf);
    const ActRef xa = make_act_ref(p, 2 * c, ne);
    const ActRef ha_fused = make_act_ref(p + sp.ha_off_fused, c, nf);
    const ActRef ha_unfused = make_act_ref(p + sp.ha_off_unfused, c, nf);
    float* gu = (float*) (p + sp.gu_off_unfused);
    const unsigned ce = (unsigned) cap_entries;

    const dim3 in_grid((unsigned) (2 * ne / kHad), ce);
    exl3_in_kernel<<<in_grid, kHad, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                                            0, grp_vec_off, ne, nf, (long long) cap_entries);
    pdl_note_plain(in_grid);
    PdlScope pdl(true);
    const bool gu_fused = try_launch_pair_v8_gu_mid(grp_ptr, grp_start, gu_grp_idx, grp_vec_off, gu_buckets,
                                                    n_gu_buckets, xa, ha_fused, (long long) cap_entries, ne, nf,
                                                    swiglu_limit, s, max_group_rows);
    const ActRef ha = gu_fused ? ha_fused : ha_unfused;
    float* dn = (float*) (p + (gu_fused ? sp.dn_off_fused_gu : sp.dn_off_unfused));
    if (!gu_fused) {
        if (!try_launch_pair_v8(grp_ptr, grp_start, gu_grp_idx, nullptr, gu_buckets, n_gu_buckets, xa, gu,
                                (long long) cap_entries, 2, ne, nf, s, max_group_rows)) {
            for (int bi = 0; bi < n_gu_buckets; ++bi) {
                const Exl3RateBucket& b = gu_buckets[bi];
                if (b.count <= 0) continue;
                RowsArgs a{grp_ptr, grp_start, n_groups, xa, gu, 0, b.up_off, (long long) cap_entries, 2, ne, nf,
                           gu_grp_idx + b.off, nullptr, b.count};
                const dim3 grid((unsigned) (2 * nf / 16), (unsigned) b.count);
                if (cpu::stq_pair_supported(b.type)) launch_pair_rows(cpu::stq_pair_n(b.type), grid, s, a);
                else launch_rows(cpu::exl3_k2(b.type), grid, s, a);
            }
        }
        launch_pdl(exl3_mid_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
                   (const float*) gu, ha, (size_t) 0, grp_vec_off, ne, nf, (long long) cap_entries, swiglu_limit);
    }
    if (down_ready_event != nullptr) {
        cudaStreamWaitEvent(s, (cudaEvent_t) down_ready_event, 0);
        pdl_state().plain = 1;
    }
    if (!try_launch_pair_v8_down_out(grp_ptr, grp_start, d_grp_idx, ent_dst, grp_vec_off, grp_down_off, d_buckets,
                                     n_d_buckets, ha, out, (long long) cap_entries, nf, ne, s, max_group_rows)) {
        if (!try_launch_pair_v8(grp_ptr, grp_start, d_grp_idx, grp_down_off, d_buckets, n_d_buckets, ha, dn,
                                (long long) cap_entries, 1, nf, ne, s, max_group_rows)) {
            for (int bi = 0; bi < n_d_buckets; ++bi) {
                const Exl3RateBucket& b = d_buckets[bi];
                if (b.count <= 0) continue;
                RowsArgs d{grp_ptr, grp_start, n_groups, ha, dn, 0, (size_t) 0, (long long) cap_entries, 1, nf, ne,
                           d_grp_idx + b.off, grp_down_off, b.count};
                const dim3 grid((unsigned) (ne / 16), (unsigned) b.count);
                if (cpu::stq_pair_supported(b.type)) launch_pair_rows(cpu::stq_pair_n(b.type), grid, s, d);
                else launch_rows(cpu::exl3_k2(b.type), grid, s, d);
            }
        }
        launch_pdl(exl3_out_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
                   ent_dst, (const float*) dn, out, (size_t) 0, grp_vec_off, ne, nf);
    }
    check("exl3_expert_grouped_v8");
}

Exl3ExpertDesc exl3_expert_desc_pair1(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    if (!cpu::stq_pair_supported(gu_type) || !cpu::stq_pair_supported(d_type) ||
        !exl3_expert_supported(gu_type, d_type, n_embd, n_ff)) {
        basalt::log::error("basalt", "exl3_expert_desc_pair1: unsupported types %d / %d at %lld x %lld",
                           gu_type, d_type, (long long) n_embd, (long long) n_ff);
        std::exit(1);
    }
    const NativeExpertLayout L = exl3_expert_layout(gu_type, d_type, n_embd, n_ff);
    const int gn = cpu::stq_pair_n(gu_type);
    const int dn = cpu::stq_pair_n(d_type);
    const PairRow gpr = kPairRows[(gn - 24) / 2];
    const PairRow dpr = kPairRows[(dn - 24) / 2];
    Exl3ExpertDesc d{};
    d.vec_off = (uint32_t) (L.bytes - cpu::exl3_vec_bytes(n_embd, n_ff));
    d.up_off = (uint32_t) L.up_off;
    d.down_off = (uint32_t) L.down_off;
    d.gu_n = (uint16_t) gn;
    d.d_n = (uint16_t) dn;
    d.gu_mult = gpr.mult;
    d.gu_mask0 = gpr.mask0;
    d.gu_mask1 = pair_mask1_rot3(gpr);
    d.d_mult = dpr.mult;
    d.d_mask0 = dpr.mask0;
    d.d_mask1 = pair_mask1_rot3(dpr);
    return d;
}

unsigned exl3_expert_grouped_v8_dev_wide_mask(int64_t n_embd, int64_t n_ff, int64_t cap_groups, int64_t cap_entries,
                                              int64_t grid_groups, int max_group_rows) noexcept {
    if (cap_groups <= 0 || cap_entries <= 0 || n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0)
        return 0u;
    const int64_t gg64 = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const bool need_wide = (max_group_rows > 4) || (max_group_rows <= 0 && cap_entries > 4);
    if (!need_wide) return 0u;
    const bool gu_fused = (long long) (n_ff / kHad) * gg64 >= 256;
    const bool gu_band = gu_fused || ((n_ff % 32 == 0) && ((long long) 2 * (n_ff / 32) * gg64 >= 256));
    const bool dn_fused = (long long) (n_embd / kHad) * gg64 >= 256;
    const bool dn_band = dn_fused || ((n_embd % 32 == 0) && ((long long) (n_embd / 32) * gg64 >= 256));
    return (gu_band ? 1u : 0u) | (dn_band ? 2u : 0u);
}

void exl3_dev_moe_plan_and_in(const Exl3DevPlanInArgs& args, void* stream) {
    if (args.n_entries <= 0 || args.n_entries > kDevPlanMaxEntries || args.n_expert <= 0 ||
        args.n_expert > kDevPlanMaxExperts || args.k <= 0 || args.n_embd <= 0 || args.n_ff <= 0 ||
        args.n_embd % kHad != 0 || args.n_ff % kHad != 0 || !args.ids || !args.ptab || !args.expert_descs ||
        !args.x || !args.scratch || !args.grp_ptr || !args.grp_start || !args.ent_dst || !args.ent_tok ||
        !args.out_meta) {
        basalt::log::error("basalt", "exl3_dev_moe_plan_and_in: invalid args entries=%d k=%d n_expert=%d %dx%d",
                           args.n_entries, args.k, args.n_expert, args.n_embd, args.n_ff);
        std::exit(1);
    }
    const ActRef xa = make_act_ref(static_cast<uint8_t*>(args.scratch), 2 * (size_t) args.n_entries, args.n_embd);
    const unsigned gy = args.n_entries <= 12 ? 1u : (args.n_entries <= 48 ? 2u : 4u);
    PlanInV8DevArgs ka{args.ids,        args.n_entries,   args.k,           args.n_expert,    args.n_embd,
                       args.n_ff,       args.n_entries,   args.ptab,        args.expert_descs, args.x,
                       xa,              args.grp_ptr,     args.grp_start,   args.ent_dst,     args.ent_tok,
                       args.out_meta,   args.d_ids_host,  args.d_gen,       args.d_status,    args.wide_cond_gu,
                       args.wide_cond_dn};
    exl3_dev_moe_plan_in_kernel<<<dim3((unsigned) (2 * args.n_embd / kHad), gy), kHad, 0, (cudaStream_t) stream>>>(ka);
    check("exl3_dev_moe_plan_and_in");
}

void exl3_expert_grouped_v8_dev(int64_t n_embd, int64_t n_ff, const Exl3ExpertDesc* expert_descs,
                                const int32_t* ent_expert_ids, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, int64_t grid_groups, float swiglu_limit,
                                int max_group_rows, uint64_t wide_cond_gu, uint64_t wide_cond_dn,
                                const int32_t* d_max_group_rows, bool skip_in) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const int64_t gg64 = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0 || cap_entries > 65535 || gg64 > 65535 ||
        !expert_descs || !ent_expert_ids) {
        basalt::log::error("basalt", "exl3_expert_grouped_v8_dev: bad geometry %lld x %lld, groups %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) gg64, (long long) cap_entries);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries;
    uint8_t* const p = (uint8_t*) scratch;
    const Exl3ScratchPlan sp = plan_exl3_scratch(cap_entries, ne, nf);
    const unsigned ce = (unsigned) cap_entries;
    const unsigned gg = (unsigned) gg64;
    const bool need_wide = (max_group_rows > 4) || (max_group_rows <= 0 && cap_entries > 4);
    const bool gu_fused = (long long) (nf / kHad) * gg >= 256;
    const bool dn_fused = (long long) (ne / kHad) * gg >= 256;
    const ActRef xa = make_act_ref(p, 2 * c, ne);
    const ActRef ha = make_act_ref(p + (gu_fused ? sp.ha_off_fused : sp.ha_off_unfused), c, nf);
    float* gu = (float*) (p + sp.gu_off_unfused);
    float* dn = (float*) (p + (gu_fused ? sp.dn_off_fused_gu : sp.dn_off_unfused));

    auto launch_dev_mat = [&](const PairV8DevArgs& a, uint64_t wide_cond) {
        const bool use_band_pair = (a.n_out % 32 == 0) && ((long long) a.n_mat * (a.n_out / 32) * gg >= 256);
        const dim3 grid((unsigned) (a.n_mat * (a.n_out / (use_band_pair ? 32 : 16))), gg);
        const int nb = a.n_in / kHad;
        if (nb % 4 == 0) launch_pair_v8_dev_w<4>(grid, s, a, use_band_pair, need_wide, wide_cond);
        else if (nb % 5 == 0) launch_pair_v8_dev_w<5>(grid, s, a, use_band_pair, need_wide, wide_cond);
        else if (nb % 6 == 0) launch_pair_v8_dev_w<6>(grid, s, a, use_band_pair, need_wide, wide_cond);
        else launch_pair_v8_dev_w<8>(grid, s, a, use_band_pair, need_wide, wide_cond);
    };
    if (!skip_in) {
        InV8DevArgs ia{grp_ptr, grp_start, n_groups, ent_tok, ent_dst, ent_expert_ids, expert_descs, x, xa, ne, nf,
                       (long long) cap_entries};
        launch_pdl(exl3_in_v8_dev_kernel, dim3((unsigned) (2 * ne / kHad), gg), dim3(kHad), 0, s, ia);
    }
    if (gu_fused) {
        PairV8DevGuMidArgs a{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, xa, ha,
                             (long long) cap_entries, ne, nf, swiglu_limit, d_max_group_rows};
        const dim3 grid((unsigned) (nf / kHad), gg);
        const int nb = ne / kHad;
        if (nb % 4 == 0) launch_pair_gu_mid_v8_dev_w<4>(grid, s, a, need_wide, wide_cond_gu);
        else if (nb % 5 == 0) launch_pair_gu_mid_v8_dev_w<5>(grid, s, a, need_wide, wide_cond_gu);
        else if (nb % 6 == 0) launch_pair_gu_mid_v8_dev_w<6>(grid, s, a, need_wide, wide_cond_gu);
        else launch_pair_gu_mid_v8_dev_w<8>(grid, s, a, need_wide, wide_cond_gu);
    } else {
        {
            PairV8DevArgs a{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, xa, gu,
                            (long long) cap_entries, 2, ne, nf, 0, d_max_group_rows};
            launch_dev_mat(a, wide_cond_gu);
        }
        launch_pdl(exl3_mid_v8_dev_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start,
                   n_groups, ent_dst, ent_expert_ids, expert_descs, (const float*) gu, ha, ne, nf,
                   (long long) cap_entries, swiglu_limit);
    }
    if (dn_fused) {
        PairV8DevDownOutArgs d{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, ha, out,
                               (long long) cap_entries, nf, ne, d_max_group_rows};
        const dim3 grid((unsigned) (ne / kHad), gg);
        const int nb = nf / kHad;
        if (nb % 4 == 0) launch_pair_down_out_v8_dev_w<4>(grid, s, d, need_wide, wide_cond_dn);
        else if (nb % 5 == 0) launch_pair_down_out_v8_dev_w<5>(grid, s, d, need_wide, wide_cond_dn);
        else if (nb % 6 == 0) launch_pair_down_out_v8_dev_w<6>(grid, s, d, need_wide, wide_cond_dn);
        else launch_pair_down_out_v8_dev_w<8>(grid, s, d, need_wide, wide_cond_dn);
    } else {
        {
            PairV8DevArgs d{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, ha, dn,
                            (long long) cap_entries, 1, nf, ne, 1, d_max_group_rows};
            launch_dev_mat(d, wide_cond_dn);
        }
        launch_pdl(exl3_out_v8_dev_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start,
                   n_groups, ent_dst, ent_expert_ids, expert_descs, (const float*) dn, out, ne, nf);
    }
    check("exl3_expert_grouped_v8_dev");
}

void exl3_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    exl3_dequant_gu_f16_multi(L, &blob, &dst, 1, stream);
}

void exl3_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream) {
    if (n <= 0) return;
    n = std::min(n, kDqBatch);
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    DqArgs a{};
    for (int i = 0; i < n; ++i) {
        const uint8_t* b = (const uint8_t*) blobs[i];
        const __half* vec = (const __half*) (b + L.bytes - cpu::exl3_vec_bytes(ne, nf));
        for (int mat = 0; mat < 2; ++mat) {   // row 2 r = gate r, row 2 r + 1 = up r
            DqMat& M = a.m[2 * i + mat];
            M.w = (const uint32_t*) (b + (mat ? L.up_off : 0));
            M.suh = vec + (mat ? ne + nf : 0);
            M.svh = vec + ne + (mat ? ne + nf : 0);
            M.dst = dst[i];
            M.n_in = ne; M.n_out = nf; M.row_mul = 2; M.row_add = mat;
        }
    }
    dequant_matrices(L.gu_type, a, 2 * n, (cudaStream_t) stream);
}

void exl3_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    exl3_dequant_down_f16_multi(L, &blob, &dst, 1, stream);
}

void exl3_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream) {
    if (n <= 0) return;
    n = std::min(n, kDqBatch);
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    DqArgs a{};
    for (int i = 0; i < n; ++i) {
        const uint8_t* b = (const uint8_t*) blobs[i];
        const __half* vec = (const __half*) (b + L.bytes - cpu::exl3_vec_bytes(ne, nf)) + 2 * (ne + nf);
        DqMat& M = a.m[i];
        M.w = (const uint32_t*) (b + L.down_off);
        M.suh = vec; M.svh = vec + nf;
        M.dst = dst[i];
        M.n_in = nf; M.n_out = ne; M.row_mul = 1; M.row_add = 0;
    }
    dequant_matrices(L.d_type, a, n, (cudaStream_t) stream);
}

namespace {

template <int NWARP>
void preload_v8_nwarp() {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, exl3_pair_gu_mid_v8_narrow_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_gu_mid_v8_wide_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_gu_mid_v8_dev_narrow_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_gu_mid_v8_dev_wide_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_down_out_v8_narrow_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_down_out_v8_wide_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_down_out_v8_dev_narrow_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_down_out_v8_dev_wide_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_bands_v8_narrow_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_bands_v8_wide_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_bands_v8_dev_narrow_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_bands_v8_dev_wide_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_rows_v8_kernel<NWARP>);
    (void) cudaFuncGetAttributes(&attr, exl3_pair_rows_v8_dev_kernel<NWARP>);
#define X(N) (void) cudaFuncGetAttributes(&attr, exl3_rows_kernel<0, N, NWARP>);
    STQ_PAIR_RATES(X)
#undef X
}

void preload_v8_for_blocks(int64_t nb) {
    if (nb <= 0) return;
    if (nb % 4 == 0) preload_v8_nwarp<4>();
    if (nb % 5 == 0) preload_v8_nwarp<5>();
    if (nb % 6 == 0) preload_v8_nwarp<6>();
    preload_v8_nwarp<8>();
}

}  // namespace

void exl3_preload_v8_kernels(int64_t n_embd, int64_t n_ff) {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, exl3_in_kernel);
    (void) cudaFuncGetAttributes(&attr, exl3_mid_kernel);
    (void) cudaFuncGetAttributes(&attr, exl3_out_kernel);
    (void) cudaFuncGetAttributes(&attr, exl3_in_v8_dev_kernel);
    (void) cudaFuncGetAttributes(&attr, exl3_dev_moe_plan_in_kernel);
    (void) cudaFuncGetAttributes(&attr, exl3_mid_v8_dev_kernel);
    (void) cudaFuncGetAttributes(&attr, exl3_out_v8_dev_kernel);
    if (n_embd > 0 && n_embd % kHad == 0) preload_v8_for_blocks(n_embd / kHad);
    if (n_ff > 0 && n_ff % kHad == 0) preload_v8_for_blocks(n_ff / kHad);
    (void) cudaGetLastError();
}

}  // namespace basalt::kernels
