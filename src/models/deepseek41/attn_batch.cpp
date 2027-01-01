// src/models/deepseek41/attn_batch.cpp - attention of a chunk of prompt tokens for one layer.
//
// The dense projections (wkv, wq_a, wq_b, wo_a, wo_b) run over sub-chunks of kSub tokens as MMQ GEMMs. Between them
// the window, compressor and indexer run over the whole sub-chunk and the sparse attention in groups of kMqaT tokens,
// with the positions, window bounds and top-k ids of the whole chunk held on the device. The window rows of a
// sub-chunk are staged in a larger ring than the decode ring, which still receives the rows decode will read.
#include "models/deepseek41/attn_batch.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/prefill_index.hpp"
#include "basalt/prefill/dense_tc_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/attn_batch_plan.hpp"
#include "models/deepseek41/attn_dense.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::deepseek41 {
namespace {

int kv_source(int il) {
    if (il < 2) return -1;
    if (il < 8) return 2;
    if (il < 14) return 8;
    if (il < 20) return 14;
    return 20;
}
IndexMode index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }

constexpr int kSub = 1024;                    // maximum tokens per dense sub-chunk
constexpr int kShortSub = 512;                // compact sub-chunk threshold for standing short-prompt workspaces
constexpr int kFixedTailSlots = 8;            // cached distinct tail-size index buffers (zero host/dev races across batched segments)
constexpr size_t kIndexBudget = 160u << 20;   // bytes of indexer workspace for full prompt workspaces
constexpr size_t kShortIndexBudget = 48u << 20;   // compact indexer workspace for <= kShortSub workspaces

// Device bytes of the buffers that do not grow with the chunk, in the order init allocates them.
struct Sizes {
    size_t xq, kvraw, qr, q, attn, oa, ident, stage, cws, iws, fixed, wob_bounds;
};
Sizes sizes(CacheFormat f, int sub, size_t index_budget) {
    namespace mmq = basalt::prefill::mmq;
    const size_t S = (size_t) sub;
    const size_t stage_slots = (size_t) (sub + kWindow);
    Sizes z;
    z.xq = std::max({mmq::q8_bytes((int64_t) S, kAttnEmbd), mmq::q8_bytes((int64_t) S, kAttnQRank),
                     mmq::q8_bytes((int64_t) S * kAttnGroups, kAttnGroupIn),
                     mmq::q8_bytes((int64_t) S, kAttnGroups * kAttnOutRank), (size_t) 1 << 16});
    z.kvraw = S * kLatent * 4;
    z.qr = S * kAttnQRank * 4;
    z.q = z.attn = S * kAttnHeads * kAttnHeadDim * 4;
    z.oa = S * kAttnGroups * kAttnOutRank * 4;
    z.ident = 0;
    z.stage = stage_slots * win_row_bytes(f);
    z.cws = compress_batch_workspace_bytes(sub);
    z.iws = index_budget;
    z.fixed = (size_t) (kAttnGroups * S + 16) * 4;   // each of the two sub-chunk sizes' index arrays
    z.wob_bounds = (size_t) kFixedTailSlots * 2 * sizeof(int32_t);
    return z;
}
// per token of the chunk: positions, window bounds, both visible-row limits, identity index, top-k ids and count,
// candidates and count
constexpr size_t kTokenBytes = 4 * (6 + kTopK + 1 + kMaxCandBlocks + 1);

class Impl final : public AttnBatch {
public:
    Impl(const DsModel& m, const AttnCaches& c, int cap, int max_pos, int attn_sub_cap)
        : m_(m), g_(m.geo()), c_(c), cap_(cap),
          sub_(std::clamp(attn_sub_cap > 0 ? std::min(cap, attn_sub_cap) : cap, 1, kSub)),
          stage_slots_(sub_ + kWindow),
          index_budget_((attn_sub_cap > 0 ? std::min(cap, attn_sub_cap) : cap) <= kShortSub ? kShortIndexBudget : kIndexBudget),
          max_pos_(max_pos), compact_sub_(attn_sub_cap > 0 && attn_sub_cap < cap) {
        if (c.device >= 0) {
            dev_ = c.device;
        } else {
            int cur = m_.device();
            (void) cudaGetDevice(&cur);
            dev_ = cur;
        }
    }
    ~Impl() override {
        core::OnDevice g(dev_);
        if (pos_copied_) {
            if (pos_live_) cudaEventSynchronize(pos_copied_);
            cudaEventDestroy(pos_copied_);
        }
        if (fixed_copied_) {
            if (fixed_stage_live_) cudaEventSynchronize(fixed_copied_);
            cudaEventDestroy(fixed_copied_);
        }
        if (wob_copied_) {
            if (wob_stage_live_) cudaEventSynchronize(wob_copied_);
            cudaEventDestroy(wob_copied_);
        }
        if (h_pos_) cudaFreeHost(h_pos_);
        if (fixed_stage_) cudaFreeHost(fixed_stage_);
        if (wob_stage_) cudaFreeHost(wob_stage_);
        for (void* p : allocs_) cudaFree(p);
    }

    bool init(std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const size_t C = (size_t) cap_;
        const Sizes z = sizes(c_.format, sub_, index_budget_);
        xq_bytes_ = z.xq;
        qa_buf_bytes_ = z.q + z.attn;
        bool ok = alloc(&xq_, z.xq) && alloc(&kvraw_, z.kvraw) && alloc(&qr_, z.qr) && alloc(&qa_buf_, qa_buf_bytes_) &&
                  alloc(&oa_, z.oa) && alloc(&ident_, C * 4) && alloc(&stage_, z.stage) &&
                  alloc(&cws_, z.cws) && alloc(&iws_, z.iws) &&
                  alloc(&d_pos_buf_, 5 * C * 4) && alloc(&ids_, C * kTopK * 4) && alloc(&idn_, C * 4) &&
                  alloc(&cand_, C * kMaxCandBlocks * 4) && alloc(&cand_n_, C * 4) &&
                  alloc(&wob_bounds_dev_, z.wob_bounds) &&
                  cudaHostAlloc((void**) &h_pos_, 5 * C * 4, cudaHostAllocPortable) == cudaSuccess &&
                  cudaEventCreateWithFlags(&pos_copied_, cudaEventDisableTiming) == cudaSuccess &&
                  cudaHostAlloc((void**) &fixed_stage_, z.fixed, cudaHostAllocPortable) == cudaSuccess &&
                  cudaEventCreateWithFlags(&fixed_copied_, cudaEventDisableTiming) == cudaSuccess &&
                  cudaHostAlloc((void**) &wob_stage_, (size_t) kFixedTailSlots * 2 * sizeof(int32_t),
                                cudaHostAllocPortable) == cudaSuccess &&
                  cudaEventCreateWithFlags(&wob_copied_, cudaEventDisableTiming) == cudaSuccess;
        if (ok) {
            q_ = qa_buf_;
            attn_ = qa_buf_ + (size_t) sub_ * kAttnHeads * kAttnHeadDim;
            d_pos_ = d_pos_buf_;
            d_start_ = d_pos_ + C;
            d_n_ = d_start_ + C;
            d_lim_[0] = d_n_ + C;
            d_lim_[1] = d_lim_[0] + C;
        }
        // layer-independent index arrays for full (kSub) and up to kFixedTailSlots distinct tail sizes
        fixed_full_.dev = nullptr;
        ok = ok && alloc(&fixed_full_.dev, z.fixed);
        for (Fixed& f : fixed_tail_) {
            f.dev = nullptr;
            ok = ok && alloc(&f.dev, z.fixed);
        }
        for (int i = 0; i < kFixedTailSlots; ++i) wob_slot_rows_[i] = -1;
        if (ok) {
            mmq::iota(ident_, (int64_t) C, nullptr);
            cudaDeviceSynchronize();
            // Compute how many deferred wo_b rows fit inside the dead contiguous [q_, attn_] q8 buffer and idle iws_.
            int xc = cap_;
            while (xc > sub_ && mmq::q8_bytes((int64_t) xc, kAttnGroups * kAttnOutRank) > qa_buf_bytes_) {
                xc = std::max(sub_, xc - sub_);
            }
            xq_wob_cap_ = mmq::q8_bytes((int64_t) xc, kAttnGroups * kAttnOutRank) <= qa_buf_bytes_ ? xc : sub_;
            iws_wob_cap_ = (int) (index_budget_ / prefillp::kWoBRowBytes);
        }
        if (!ok) err = "out of device memory for the batched attention";
        return ok;
    }

    bool run(int il, int64_t pos0, int T, const float* x, float* out, void* stream, std::string& err) override {
        cudaStream_t st = (cudaStream_t) stream;
        if (pos0 + T > max_pos_ || T > cap_) {
            err = "deepseek41: the chunk exceeds the compressed cache capacity";
            return false;
        }
        if (il == 0 || chunk_pos0_ != pos0 || chunk_n_ != T) upload_positions(pos0, T, st);
        return run_with_caches(c_, il, pos0, 0, T, x, out, stream, err);
    }

    bool prepare_segments(const AttnBatchSeg* segs, int n_segs, void* stream, std::string& err) override {
        if (!segs || n_segs < 1) {
            err = "deepseek41: empty segment batch for attention";
            return false;
        }
        int total = 0;
        for (int i = 0; i < n_segs; ++i) {
            if (segs[i].n_tokens < 1 || segs[i].pos0 < 0 || segs[i].row0 != total ||
                segs[i].pos0 + segs[i].n_tokens > max_pos_) {
                err = "deepseek41: segment batch attention bounds invalid";
                return false;
            }
            total += segs[i].n_tokens;
        }
        if (total > cap_) {
            err = "deepseek41: segment batch exceeds attention workspace capacity";
            return false;
        }
        cudaStream_t st = (cudaStream_t) stream;
        if (pos_live_) cudaEventSynchronize(pos_copied_);
        int32_t* pos = h_pos_;
        int32_t* start = pos + total;
        int32_t* n = start + total;
        int32_t* l1 = n + total;
        int32_t* l2 = l1 + total;
        for (int i = 0; i < n_segs; ++i) {
            const int r0 = segs[i].row0;
            for (int t = 0; t < segs[i].n_tokens; ++t) {
                const int32_t p = (int32_t) (segs[i].pos0 + t);
                const int idx = r0 + t;
                pos[idx] = p;
                start[idx] = std::max<int32_t>(0, p - (kWindow - 1));
                n[idx] = p - start[idx] + 1;
                l1[idx] = p + 1;
                l2[idx] = (p + 1) / 2;
            }
        }
        d_pos_ = d_pos_buf_;
        d_start_ = d_pos_ + total;
        d_n_ = d_start_ + total;
        d_lim_[0] = d_n_ + total;
        d_lim_[1] = d_lim_[0] + total;
        cudaMemcpyAsync(d_pos_buf_, h_pos_, (size_t) 5 * (size_t) total * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(pos_copied_, st);
        pos_live_ = true;
        chunk_pos0_ = -1;
        chunk_n_ = total;
        return true;
    }

    bool run_segment(const AttnCaches& caches, int il, int64_t pos0, int row0, int T, const float* x, float* out,
                     void* stream, std::string& err) override {
        if (pos0 < 0 || T < 1 || row0 < 0 || row0 + T > chunk_n_ || pos0 + T > max_pos_) {
            err = "deepseek41: segment attention range out of bounds";
            return false;
        }
        return run_with_caches(caches, il, pos0, row0, T, x, out, stream, err);
    }

    bool compress_only(int il, int64_t pos0, int T, const float* x, void* stream, std::string& err) override {
        if (pos0 + T > max_pos_ || T > cap_) {
            err = "deepseek41: the chunk exceeds the compressed cache capacity";
            return false;
        }
        if (chunk_pos0_ != pos0 || chunk_n_ != T) upload_positions(pos0, T, (cudaStream_t) stream);
        for (int s0 = 0; s0 < T; s0 += sub_)
            if (!compress_sub(c_, il, x + (size_t) s0 * kAttnEmbd, d_pos_ + s0, std::min(sub_, T - s0), stream, err)) return false;
        return true;
    }

    int32_t* cand_ids() const override { return cand_; }
    int32_t* cand_n() const override { return cand_n_; }

    void rebind(const AttnCaches& caches) override {
        detach();
        c_ = caches;
    }

    void detach() override {
        core::OnDevice g(dev_);
        if (pos_live_) {
            cudaEventSynchronize(pos_copied_);
            pos_live_ = false;
        }
        if (fixed_stage_live_) {
            cudaEventSynchronize(fixed_copied_);
            fixed_stage_live_ = false;
        }
        if (wob_stage_live_) {
            cudaEventSynchronize(wob_copied_);
            wob_stage_live_ = false;
        }
        c_ = {};
        chunk_pos0_ = -1;
        chunk_n_ = 0;
    }

private:
    // positions, window bounds and visible compressed rows of the whole chunk
    void upload_positions(int64_t pos0, int T, cudaStream_t st) {
        if (pos_live_) cudaEventSynchronize(pos_copied_);
        int32_t* pos = h_pos_;
        int32_t* start = pos + T;
        int32_t* n = start + T;
        int32_t* l1 = n + T;
        int32_t* l2 = l1 + T;
        for (int t = 0; t < T; ++t) {
            const int32_t p = (int32_t) (pos0 + t);
            pos[t] = p;
            start[t] = std::max<int32_t>(0, p - (kWindow - 1));
            n[t] = p - start[t] + 1;
            l1[t] = p + 1;
            l2[t] = (p + 1) / 2;
        }
        d_pos_ = d_pos_buf_;
        d_start_ = d_pos_ + T;
        d_n_ = d_start_ + T;
        d_lim_[0] = d_n_ + T;
        d_lim_[1] = d_lim_[0] + T;
        cudaMemcpyAsync(d_pos_buf_, h_pos_, (size_t) 5 * (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(pos_copied_, st);
        pos_live_ = true;
        chunk_pos0_ = pos0;
        chunk_n_ = T;
    }

    struct Fixed {
        int32_t* dev = nullptr;
        int S = -1;
    };

    void upload_fixed(Fixed& f, int S, cudaStream_t st) {
        if (fixed_stage_live_) cudaEventSynchronize(fixed_copied_);
        int32_t* h = fixed_stage_;
        for (int g = 0; g < kAttnGroups; ++g)
            for (int t = 0; t < S; ++t) h[(size_t) g * S + t] = t * kAttnGroups + g;
        int32_t* bd = h + (size_t) kAttnGroups * S;
        bd[0] = 0;
        bd[1] = S;
        for (int g = 0; g <= kAttnGroups; ++g) bd[2 + g] = g * S;
        cudaMemcpyAsync(f.dev, h, (size_t) (kAttnGroups * S + 16) * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(fixed_copied_, st);
        fixed_stage_live_ = true;
        f.S = S;
    }

    // Points wo_ids_ / bounds_ at a dedicated device buffer for S tokens without racing queued segments.
    void select_fixed(int S, void* stream) {
        cudaStream_t st = (cudaStream_t) stream;
        Fixed* slot = nullptr;
        if (S == sub_) {
            slot = &fixed_full_;
            if (slot->S != sub_) upload_fixed(*slot, sub_, st);
        } else {
            for (Fixed& f : fixed_tail_) {
                if (f.S == S) {
                    slot = &f;
                    break;
                }
            }
            if (!slot) {
                for (Fixed& f : fixed_tail_) {
                    if (f.S < 0) {
                        slot = &f;
                        break;
                    }
                }
                if (!slot) {
                    // More than kFixedTailSlots distinct tail sizes: wait for queued kernels before reusing a slot.
                    cudaStreamSynchronize(st);
                    slot = &fixed_tail_[fixed_rr_];
                    fixed_rr_ = (fixed_rr_ + 1) % kFixedTailSlots;
                }
                upload_fixed(*slot, S, st);
            }
        }
        wo_ids_ = slot->dev;
        bounds_ = slot->dev + (size_t) kAttnGroups * S;
    }

    // Cached 2-int32 bounds [0, B] for deferred full-chunk wo_b projections with B > sub_.
    const int32_t* select_wob_bounds(int B, void* stream) {
        cudaStream_t st = (cudaStream_t) stream;
        for (int i = 0; i < kFixedTailSlots; ++i) {
            if (wob_slot_rows_[i] == B) return wob_bounds_dev_ + (size_t) i * 2;
        }
        int slot = -1;
        for (int i = 0; i < kFixedTailSlots; ++i) {
            if (wob_slot_rows_[i] < 0) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            cudaStreamSynchronize(st);
            slot = wob_rr_;
            wob_rr_ = (wob_rr_ + 1) % kFixedTailSlots;
        }
        int32_t* h = wob_stage_ + (size_t) slot * 2;
        h[0] = 0;
        h[1] = B;
        cudaMemcpyAsync(wob_bounds_dev_ + (size_t) slot * 2, h, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(wob_copied_, st);
        wob_stage_live_ = true;
        wob_slot_rows_[slot] = B;
        return wob_bounds_dev_ + (size_t) slot * 2;
    }

    // y[S][rows] = x . W^T for one dense matrix (x already quantized for its type)
    void gemm_with_bounds(const DevTensor* w, int rows, int cols, const void* xq, const int32_t* bd, int S,
                          float* dst, void* stream) {
        namespace mmq = basalt::prefill::mmq;
        mmq::Product p;
        p.w = w->ptr;
        p.type = w->type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(w->type, rows, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = bd;
        p.ids = ident_;
        p.total_rows = S;
        p.max_rows = S;
        p.dst = dst;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }

    void gemm(const DevTensor* w, int rows, int cols, const void* xq, int S, float* dst, void* stream) {
        gemm_with_bounds(w, rows, cols, xq, bounds_, S, dst, stream);
    }

    // Final-layer KV-write-only fast path (out == nullptr): projects wkv and populates the window ring for the
    // trailing min(T, kWindowSlots) rows, eliding wq_a, wq_b, RoPE, sparse MQA, wo_a, and wo_b completely.
    bool kv_write_only(const AttnCaches& caches, int il, int row0, int T, const float* x, void* stream,
                       std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int ratio = g_.compress_ratio[(size_t) il];
        if (ratio != 0 && (kv_source(il) == il || index_source(il) == il)) {
            err = "deepseek41: kv_write_only requires a non-cache-owning, non-indexer layer";
            return false;
        }
        const DevTensor *wkv = m_.tensor(il, "attn_kv.weight"), *kvn = m_.tensor(il, "attn_kv_a_norm.weight");
        if (!wkv || !kvn) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        const int tail = std::min(T, kWindowSlots);
        const int s_off = T - tail;
        select_fixed(tail, stream);
        mmq::quantize(x + (size_t) s_off * kAttnEmbd, nullptr, xq_, wkv->type, kAttnEmbd, kAttnEmbd, tail, stream);
        gemm(wkv, kLatent, kAttnEmbd, xq_, tail, kvraw_, stream);
        const int kind = ratio ? 1 : 0;
        uint8_t* ring = (*caches.ring)[(size_t) il];
        kv_window_stage(kvraw_, (const float*) kvn->ptr, d_pos_ + row0 + s_off, tail, g_.rms_eps, caches.freq[kind],
                        (uint8_t*) stage_, stage_slots_, ring, /*ring_from=*/0, caches.format, stream);
        return true;
    }

    // Lazily allocates optional oa_defer_ on the first multi-slab call (after PrefillImpl::open() has already
    // allocated its chunk activation buffers) so cudaMemGetInfo reflects true post-open VRAM headroom.
    void maybe_alloc_oa_defer() {
        if (oa_defer_tried_ || compact_sub_ || cap_ <= sub_ || xq_wob_cap_ <= sub_) return;
        oa_defer_tried_ = true;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
        const int want = prefillp::plan_wob_defer_alloc_rows(cap_, sub_, xq_wob_cap_, free_b);
        if (want <= sub_) return;
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) want * prefillp::kWoBRowBytes) == cudaSuccess) {
            oa_defer_ = static_cast<float*>(p);
            oa_defer_cap_ = want;
            allocs_.push_back(p);
        } else {
            (void) cudaGetLastError();
        }
    }

    bool run_with_caches(const AttnCaches& caches, int il, int64_t pos0, int row0, int T, const float* x, float* out,
                         void* stream, std::string& err) {
        if (!out) return kv_write_only(caches, il, row0, T, x, stream, err);
        if (T > sub_) maybe_alloc_oa_defer();
        const bool uses_indexer = g_.compress_ratio[(size_t) il] != 0 && index_source(il) == il;
        const prefillp::WoBDeferPlan plan =
            prefillp::plan_wob_defer(T, sub_, uses_indexer, oa_defer_cap_, iws_wob_cap_, xq_wob_cap_);
        if (plan.scratch == prefillp::WoBScratch::PerSlab) {
            for (int s0 = 0; s0 < T; s0 += sub_) {
                const int S = std::min(sub_, T - s0);
                const float* xs = x + (size_t) s0 * kAttnEmbd;
                select_fixed(S, stream);
                if (!dense_in(caches, il, row0 + s0, S, xs, stream, err)) return false;
                if (!sub(caches, il, pos0, row0, s0, S, xs, stream, err)) return false;
                if (!dense_out_a(il, S, oa_, stream, err)) return false;
                if (!dense_out_b(il, S, oa_, out + (size_t) s0 * kAttnEmbd, stream, err)) return false;
            }
            return true;
        }
        float* oa_base = plan.scratch == prefillp::WoBScratch::Dedicated ? oa_defer_ : static_cast<float*>(iws_);
        for (int b0 = 0; b0 < T; b0 += plan.batch_rows) {
            const int B = std::min(plan.batch_rows, T - b0);
            for (int s0 = 0; s0 < B; s0 += sub_) {
                const int S = std::min(sub_, B - s0);
                const float* xs = x + (size_t) (b0 + s0) * kAttnEmbd;
                select_fixed(S, stream);
                if (!dense_in(caches, il, row0 + b0 + s0, S, xs, stream, err)) return false;
                if (!sub(caches, il, pos0, row0, b0 + s0, S, xs, stream, err)) return false;
                if (!dense_out_a(il, S, oa_base + (size_t) s0 * kAttnGroups * kAttnOutRank, stream, err)) return false;
            }
            if (!dense_out_b(il, B, oa_base, out + (size_t) b0 * kAttnEmbd, stream, err)) return false;
        }
        return true;
    }

    bool dense_in(const AttnCaches& caches, int il, int pos_off, int S, const float* x, void* stream, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        auto Tn = [&](const char* n) { return m_.tensor(il, n); };
        const DevTensor *wkv = Tn("attn_kv.weight"), *qa = Tn("attn_q_a.weight"), *qan = Tn("attn_q_a_norm.weight"),
                        *qb = Tn("attn_q_b.weight");
        if (!wkv || !qa || !qan || !qb) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        mmq::quantize(x, nullptr, xq_, wkv->type, kAttnEmbd, kAttnEmbd, S, stream);
        gemm(wkv, kLatent, kAttnEmbd, xq_, S, kvraw_, stream);
        if (qa->type != wkv->type) mmq::quantize(x, nullptr, xq_, qa->type, kAttnEmbd, kAttnEmbd, S, stream);
        gemm(qa, kAttnQRank, kAttnEmbd, xq_, S, qr_, stream);
        rms_norm_rows(qr_, (const float*) qan->ptr, kAttnQRank, g_.rms_eps, S, stream);
        if (!basalt::prefill::dense_tc::try_dense_tc(basalt::prefill::dense_tc::ProjRole::WqB, il, qb->ptr, qb->type,
                                                     qr_, q_, kAttnHeads * kAttnHeadDim, kAttnQRank, S,
                                                     m_.tiers().reproducible, xq_, xq_bytes_, stream)) {
            mmq::quantize(qr_, nullptr, xq_, qb->type, kAttnQRank, kAttnQRank, S, stream);
            gemm(qb, kAttnHeads * kAttnHeadDim, kAttnQRank, xq_, S, q_, stream);
        }
        rope_rows(q_, S * kAttnHeads, kAttnHeadDim, kAttnHeads, d_pos_ + pos_off,
                  caches.rope[g_.compress_ratio[(size_t) il] ? 1 : 0], false, stream);
        return true;
    }

    bool dense_out_a(int il, int S, float* oa_dst, void* stream, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const DevTensor* oa = m_.tensor(il, "attn_output_a.weight");
        if (!oa) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        // wo_a is block-diagonal: group g multiplies column g of every token's [8][4096] attention row
        if (!basalt::prefill::dense_tc::try_dense_tc_grouped(
                basalt::prefill::dense_tc::ProjRole::WoA, il, oa->ptr, oa->type, attn_, oa_dst, kAttnOutRank,
                kAttnGroupIn, S, kAttnGroups, kAttnGroups * kAttnOutRank, m_.tiers().reproducible, xq_, xq_bytes_,
                stream)) {
            mmq::quantize(attn_, wo_ids_, xq_, oa->type, kAttnGroupIn, kAttnGroupIn, (int64_t) kAttnGroups * S, stream);
            mmq::Product p;
            p.w = oa->ptr;
            p.type = oa->type;
            p.w_rows = kAttnOutRank;
            p.w_cols = kAttnGroupIn;
            p.expert_bytes = mmq::matrix_bytes(oa->type, kAttnOutRank, kAttnGroupIn);
            p.n = kAttnGroups;
            p.xq = xq_;
            p.bounds = bounds_ + 2;
            p.ids = wo_ids_;
            p.total_rows = (int64_t) kAttnGroups * S;
            p.max_rows = S;
            p.dst = oa_dst;
            p.ld_dst = kAttnOutRank;
            ctx_.run(p, stream);
        }
        return true;
    }

    bool dense_out_b(int il, int B, const float* oa_src, float* out, void* stream, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const DevTensor* ob = m_.tensor(il, "attn_output_b.weight");
        if (!ob) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        // For B > sub_, [q_, attn_] (qa_buf_) is dead and holds up to 16384 quantized wo_b rows (or transient MXFP8
        // slabs) with zero extra VRAM.
        void* xq_b = (B <= sub_) ? xq_ : static_cast<void*>(qa_buf_);
        const size_t xq_b_bytes = (B <= sub_) ? xq_bytes_ : qa_buf_bytes_;
        if (!basalt::prefill::dense_tc::try_dense_tc(basalt::prefill::dense_tc::ProjRole::WoB, il, ob->ptr, ob->type,
                                                     oa_src, out, kAttnEmbd, kAttnGroups * kAttnOutRank, B,
                                                     m_.tiers().reproducible, xq_b, xq_b_bytes, stream)) {
            const int32_t* bd = (B <= sub_) ? bounds_ : select_wob_bounds(B, stream);
            mmq::quantize(oa_src, nullptr, xq_b, ob->type, kAttnGroups * kAttnOutRank, kAttnGroups * kAttnOutRank, B,
                          stream);
            gemm_with_bounds(ob, kAttnEmbd, kAttnGroups * kAttnOutRank, xq_b, bd, B, out, stream);
        }
        m_.apply_proj_edit(il, ProjEditSite::AttnWoB, out, B, stream);
        return true;
    }

    // The compressed latents and index keys of S tokens of a kv-source layer.
    bool compress_sub(const AttnCaches& caches, int il, const float* x, const int32_t* d_pos, int S, void* stream,
                      std::string& err) {
        const int ratio = g_.compress_ratio[(size_t) il];
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *wc = Tn("attn_compressor_kv.weight"), *cn = Tn("attn_compressor_norm.weight");
        const DevTensor *wg = ratio == 2 ? Tn("attn_compressor_gate.weight") : nullptr;
        const DevTensor *ik = Tn("indexer.attn_k.weight"), *ikn = Tn("indexer.k_norm.weight");
        if (!wc || !cn || (ratio == 2 && !wg)) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
            return false;
        }
        CompressArgs ca;
        ca.ratio = ratio;
        ca.format = caches.format;
        ca.rms_eps = g_.rms_eps;
        ca.n_embd = kAttnEmbd;
        ca.w_kv = (const uint16_t*) wc->ptr;
        ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
        ca.norm_w = (const float*) cn->ptr;
        ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
        ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
        ca.rope_freq = caches.freq[1];
        ca.state_kv = (*caches.st_kv)[(size_t) il];
        ca.state_score = (*caches.st_sc)[(size_t) il];
        ca.comp_kv = (*caches.comp_kv)[(size_t) il];
        ca.comp_ik = (*caches.comp_ik)[(size_t) il];
        compress_batch(ca, x, d_pos, S, cws_, stream);
        return true;
    }

    // One sub-chunk of S tokens starting at token s0 of a segment (batch row offset `row0`): window, compressor,
    // indexer, sparse attention.
    bool sub(const AttnCaches& caches, int il, int64_t pos0, int row0, int s0, int S, const float* x, void* stream,
             std::string& err) {
        const int ratio = g_.compress_ratio[(size_t) il];
        const int kind = ratio ? 1 : 0;
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *kvn = Tn("attn_kv_a_norm.weight"), *sk = Tn("attn_sinks.weight");
        if (!kvn || !sk) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        const int boff = row0 + s0;
        const int32_t *d_pos = d_pos_ + boff, *d_start = d_start_ + boff, *d_n = d_n_ + boff;
        const int32_t* d_lim = ratio ? d_lim_[ratio == 2 ? 1 : 0] + boff : nullptr;
        const int64_t p0 = pos0 + s0;
        uint8_t* ring = (*caches.ring)[(size_t) il];

        const int64_t lo = std::max<int64_t>(0, p0 - (kWindow - 1));
        window_stage_copy(ring, (uint8_t*) stage_, stage_slots_, lo, (int) (p0 - lo), caches.format, stream);
        kv_window_stage(kvraw_, (const float*) kvn->ptr, d_pos, S, g_.rms_eps, caches.freq[kind], (uint8_t*) stage_, stage_slots_, ring,
                        std::max(0, S - kWindowSlots), caches.format, stream);

        int sel = 0;
        if (ratio) {
            const int ks = kv_source(il);
            if (ks == il) {
                if (!compress_sub(caches, il, x, d_pos, S, stream, err)) return false;
            }
            if (index_source(il) == il) {
                const DevTensor *iqb = Tn("indexer.attn_q_b.weight"), *ipj = Tn("indexer.proj.weight");
                if (!iqb || !ipj) {
                    err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                    return false;
                }
                // tokens per indexer call: accounts for compact stride-8 shortlist layout at long contexts
                const int n_comp_slab = std::max<int>(1, (int) ((p0 + S) / ratio));
                const IndexMode imode = index_mode(il);
                const bool use_shortlist = idx_shortlist_eligible(imode, caches.format, n_comp_slab, /*block_size=*/8);
                const int index_tokens =
                    indexer_batch_max_tokens(imode, caches.format, n_comp_slab, /*block_size=*/8, index_budget_, sub_);
                for (int g0 = 0; g0 < S; g0 += index_tokens) {
                    const int n = std::min(index_tokens, S - g0);
                    IndexerArgs ia;
                    ia.mode = imode;
                    ia.ratio = ratio;
                    ia.format = caches.format;
                    ia.n_embd = kAttnEmbd;
                    ia.n_comp = use_shortlist ? n_comp_slab : std::max<int>(1, (int) ((p0 + g0 + n) / ratio));
                    ia.w_q = (const uint16_t*) iqb->ptr;
                    ia.w_proj = (const uint16_t*) ipj->ptr;
                    ia.rope_freq = caches.freq[1];
                    ia.comp_ik = (*caches.comp_ik)[(size_t) ks];
                    ia.cand_ids = cand_ + (size_t) (boff + g0) * kMaxCandBlocks;
                    ia.cand_n = cand_n_ + boff + g0;
                    ia.out_ids = ids_ + (size_t) (boff + g0) * kTopK;
                    ia.out_n = idn_ + boff + g0;
                    indexer_select_batch(ia, qr_ + (size_t) g0 * kAttnQRank, x + (size_t) g0 * kAttnEmbd, d_pos + g0, n, iws_,
                                         stream);
                }
            }
            sel = kTopK;
        }

        for (int l0 = 0; l0 < S; l0 += sub_) {
            MqaArgs a;
            a.n_tokens = std::min(sub_, S - l0);
            a.q = q_ + (size_t) l0 * kAttnHeads * kAttnHeadDim;
            a.win = stage_;
            a.win_type = caches.format == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            a.win_cap = stage_slots_;
            a.win_start = d_start + l0;
            a.win_n = d_n + l0;
            if (ratio) {
                a.comp = (*caches.comp_kv)[(size_t) kv_source(il)];
                a.comp_type = caches.format == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                a.sel = ids_ + (size_t) (boff + l0) * kTopK;
                a.n_sel = sel;
                a.comp_limit = d_lim + l0;
            }
            a.sinks = (const float*) sk->ptr;
            a.pos = d_pos + l0;
            a.rope = caches.rope[kind];
            a.out = attn_ + (size_t) l0 * kAttnHeads * kAttnHeadDim;
            sparse_mqa_tc(a, nullptr, stream);
        }
        return true;
    }

    template <class P>
    bool alloc(P** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        allocs_.push_back(v);
        *p = (P*) v;
        return true;
    }

    const DsModel& m_;
    const Geometry& g_;
    AttnCaches c_;
    int dev_ = 0;
    int cap_, sub_, stage_slots_;
    size_t index_budget_;
    int max_pos_;
    bool compact_sub_ = false;
    int64_t chunk_pos0_ = -1;
    int chunk_n_ = 0;
    Fixed fixed_full_;
    Fixed fixed_tail_[kFixedTailSlots];
    int fixed_rr_ = 0;
    int32_t* fixed_stage_ = nullptr;
    cudaEvent_t fixed_copied_ = nullptr;
    bool fixed_stage_live_ = false;
    int32_t* wob_bounds_dev_ = nullptr;
    int32_t* wob_stage_ = nullptr;
    cudaEvent_t wob_copied_ = nullptr;
    bool wob_stage_live_ = false;
    int wob_slot_rows_[kFixedTailSlots] = {};
    int wob_rr_ = 0;
    size_t qa_buf_bytes_ = 0;
    int xq_wob_cap_ = 0;
    int iws_wob_cap_ = 0;
    int oa_defer_cap_ = 0;
    bool oa_defer_tried_ = false;
    void* stage_ = nullptr;
    std::vector<void*> allocs_;
    void *xq_ = nullptr, *cws_ = nullptr, *iws_ = nullptr;
    size_t xq_bytes_ = 0;
    float *kvraw_ = nullptr, *qr_ = nullptr, *qa_buf_ = nullptr, *q_ = nullptr, *attn_ = nullptr, *oa_ = nullptr,
          *oa_defer_ = nullptr;
    int32_t *d_pos_buf_ = nullptr, *h_pos_ = nullptr;
    cudaEvent_t pos_copied_ = nullptr;
    bool pos_live_ = false;
    int32_t *d_pos_ = nullptr, *d_start_ = nullptr, *d_n_ = nullptr, *d_lim_[2] = {nullptr, nullptr}, *ids_ = nullptr,
            *idn_ = nullptr, *cand_ = nullptr, *cand_n_ = nullptr, *ident_ = nullptr, *wo_ids_ = nullptr, *bounds_ = nullptr;
    basalt::prefill::mmq::Context ctx_;
};

}  // namespace

uint64_t attn_batch_fixed_bytes(CacheFormat format, int max_tokens) {
    const int sub = std::clamp(max_tokens, 1, kSub);
    const size_t ibudget = max_tokens <= kShortSub ? kShortIndexBudget : kIndexBudget;
    const Sizes z = sizes(format, sub, ibudget);
    return z.xq + z.kvraw + z.qr + z.q + z.attn + z.oa + z.ident + z.stage + z.cws + z.iws + z.wob_bounds +
           (1 + kFixedTailSlots) * z.fixed;
}

uint64_t attn_batch_token_bytes() { return kTokenBytes; }

std::unique_ptr<AttnBatch> make_attn_batch(const DsModel& model, const AttnCaches& caches, int max_tokens, int max_positions,
                                           std::string& err, int attn_sub_cap) {
    auto p = std::make_unique<Impl>(model, caches, max_tokens, max_positions, attn_sub_cap);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
