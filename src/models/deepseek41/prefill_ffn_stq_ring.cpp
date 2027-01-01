// src/models/deepseek41/prefill_ffn_stq_ring.cpp - STQ/EXL3 prefill multi-slot staging ring helpers and batched v8
// small-expert launcher.
#include "models/deepseek41/prefill_ffn_internal.hpp"

namespace basalt::models::deepseek41 {

void PrefillFfnImpl::reset_stq_ring(bool sync_streams) {
    if (sync_streams) {
        if (copy_) cudaStreamSynchronize(copy_);
        if (dq_st_) cudaStreamSynchronize(dq_st_);
    }
    stq_ring_.reset();
}

void PrefillFfnImpl::prefetch_stq_layer(int next_il, int keep_layer, int override_tokens) {
    if (!tier_ || !copy_ || !stq_ring_blobs_ || next_il < 0 || (size_t) next_il >= m_.pack().experts.size()) return;
    const int next_tl = next_il - tier_lo_;
    if (next_tl < 0 || next_tl >= tier_n_) return;
    const ExpertLayer& el_next = m_.pack().experts[(size_t) next_il];
    const bool next_is_stq = layer_is_exl3(el_next);
    if (override_tokens >= 0) {
        if (!next_is_stq || stq_ring_.capacity() < prefillp::kStqAheadMinSlots ||
            override_tokens < prefillp::kStqAheadMinTokens)
            return;
    } else {
        const int next_tokens = next_tl < (int) layer_tokens_.size() ? layer_tokens_[(size_t) next_tl] : 0;
        if (!prefillp::stq_ahead_eligible(next_il, tier_lo_, run_layers_, next_tokens, stq_ring_.capacity(),
                                          next_is_stq, tier_ != nullptr))
            return;
    }
    const int NE = g_.n_expert;
    std::vector<prefillp::StqPrefetchKey> cands;
    cands.reserve((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        const core::ExpertTier::Source src = tier_->locate(next_tl, e);
        if (src.dev || src.peer || !src.pinned) continue;
        cands.push_back({el_next.gu_type_of(e), el_next.d_type_of(e), e});
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end());
    for (const prefillp::StqPrefetchKey& k : cands) {
        if (stq_ring_.contains(next_il, k.expert)) continue;
        const int s = stq_ring_.acquire_prefetch(keep_layer, next_il, k.expert);
        if (s < 0) break;
        const core::ExpertTier::Source src = tier_->locate(next_tl, k.expert);
        cudaStreamWaitEvent(copy_, stq_ring_free_[(size_t) s], 0);
        cudaMemcpyAsync(stq_ring_ptr(s), src.pinned, (size_t) el_next.blob_size(k.expert), cudaMemcpyHostToDevice,
                        copy_);
        cudaEventRecord(stq_ring_ready_[(size_t) s], copy_);
    }
}

bool PrefillFfnImpl::stage_stq_slot(int slot_idx, int tl, const ExpertLayer& el, const StqActiveExp& ae,
                                    std::string& err) {
    uint8_t* const dst = stq_ring_ptr(slot_idx);
    cudaStreamWaitEvent(copy_, stq_ring_free_[(size_t) slot_idx], 0);
    if (ae.src.pinned) {
        cudaMemcpyAsync(dst, ae.src.pinned, (size_t) ae.ebytes, cudaMemcpyHostToDevice, copy_);
    } else if (ae.src.peer && tier_ && tier_->peer_for(tl)) {
        const cudaError_t pe =
            cudaMemcpyPeerAsync(dst, device_, ae.src.peer, tier_->peer_for(tl)->device(), (size_t) ae.ebytes, copy_);
        if (pe != cudaSuccess) {
            err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
            return false;
        }
    } else {
        Stage& hb = stage_[stq_file_seq_++ & 1];
        cudaEventSynchronize(hb.copied);
        const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(ae.e);
        if (!platform::pread_all(m_.experts_fd(), hb.host, (size_t) ae.ebytes, off)) {
            err = "deepseek41: short read of an STQ expert blob";
            return false;
        }
        cudaMemcpyAsync(dst, hb.host, (size_t) ae.ebytes, cudaMemcpyHostToDevice, copy_);
        cudaEventRecord(hb.copied, copy_);
    }
    cudaEventRecord(stq_ring_ready_[(size_t) slot_idx], copy_);
    return true;
}

bool PrefillFfnImpl::launch_stq_v8_batch(const StqActiveExp* exps, const uint64_t* blob_ptrs, int ng, int buf,
                                         size_t& plan_off, float limit, const float* x, cudaStream_t st,
                                         std::string& err) {
    if (ng <= 0) return true;
    const int n = g_.n_embd, ff = g_.n_ff_exp;
    const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
    const int64_t batch_pos = exps[0].pos;
    std::vector<unsigned long long> ptr((size_t) ng);
    std::vector<int32_t> gstart((size_t) ng + 1);
    std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
    std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
    std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
    int32_t row_cur = 0;
    int max_rows = 0;
    for (int g = 0; g < ng; ++g) {
        const StqActiveExp& ae = exps[g];
        if (ae.pos != batch_pos + row_cur) {
            err = "deepseek41: non-contiguous STQ v8 batch row layout";
            return false;
        }
        ptr[(size_t) g] = (unsigned long long) blob_ptrs[g];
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
            const int t = exps[g0].L.gu_type;
            const int off = gpos;
            for (int g = g0; g < ng; ++g)
                if (!gdone[(size_t) g] && exps[g].L.gu_type == t) {
                    gdone[(size_t) g] = 1;
                    gu_idx[(size_t) gpos++] = g;
                }
            gu_b[n_gu++] = {t, off, gpos - off, exps[g0].L.up_off};
        }
        if (!ddone[(size_t) g0]) {
            if (n_d >= 32) {
                err = "deepseek41: too many distinct STQ down rates in prefill batch";
                return false;
            }
            const int t = exps[g0].L.d_type;
            const int off = dpos;
            for (int g = g0; g < ng; ++g)
                if (!ddone[(size_t) g] && exps[g].L.d_type == t) {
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
    if (plan_off + total_words > stq_v8_plan_words_) {
        err = "deepseek41: STQ v8 plan buffer exhausted";
        return false;
    }
    uint32_t* const hp = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_ + plan_off;
    uint32_t* const dp = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_ + plan_off;
    std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
    std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
    hp[off_ng] = (uint32_t) ng;
    std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
    std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
    std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
    std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
    cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp, (const int32_t*) (dp + off_start),
                                    (const int32_t*) (dp + off_ng), ident_ + batch_pos, tok_all_ + batch_pos,
                                    dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                    (const int32_t*) (dp + off_di), d_b, n_d, (int64_t) row_cur, x, gu_, rows_, st,
                                    limit, max_rows);
    plan_off = (plan_off + total_words + 1) & ~size_t(1);
    return true;
}

}  // namespace basalt::models::deepseek41
