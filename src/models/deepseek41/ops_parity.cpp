// src/models/deepseek41/ops_parity.cpp - the layer loop's copy kernels across the bus: copy_rows (the routed experts'
// rows to mapped host memory and back) and copy_words (their ids), against the source bytes, with nothing written past
// the end, at the decode geometry (5120-wide rows, windows of 1 to 8 rows, 6 ids per row) and short counts. Prints
// microbench lines.
#include "models/deepseek41/dev_moe.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

constexpr int kN = 5120, kTestMaxT = 48, kMaxWords = 64;

template <class T>
T* mapped(size_t n, T** dev) {
    T* h = nullptr;
    check(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc");
    check(cudaHostGetDevicePointer((void**) dev, h, 0), "cudaHostGetDevicePointer");
    return h;
}

}  // namespace

int main() {
    dstest::Verdict v;
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    float* dxh = nullptr;
    float* xh = mapped<float>((size_t) kTestMaxT * kN, &dxh);
    int32_t* dwh = nullptr;
    int32_t* wh = mapped<int32_t>(kMaxWords, &dwh);

    for (int T : {1, 2, 3, 5, 8}) {
        const std::vector<float> x = dstest::randn((size_t) T * kN, 7 + T);
        Dev<float> dx(x), back((size_t) kTestMaxT * kN);
        std::fill(xh, xh + (size_t) kTestMaxT * kN, -1.f);
        copy_rows(dx.p, dxh, T * kN, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(xh, x.data(), x.size() * sizeof(float)) == 0;
        const bool tail = std::all_of(xh + (size_t) T * kN, xh + (size_t) kTestMaxT * kN, [](float f) { return f == -1.f; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(float), st), "memset");
        copy_rows(dxh, back.p, T * kN, st);
        const std::vector<float> b = back.down();
        const bool same_back = std::memcmp(b.data(), x.data(), x.size() * sizeof(float)) == 0;
        std::printf("copy_rows T=%d: to host %s, past the end %s, back %s\n", T, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_rows moves the rows' bytes and nothing else");
    }

    // stage_rows_q8_1: single-pass host staging + Q8_1 quantization, bitwise identical to copy_rows + quantize_q8_1_rows
    // across all decode window widths (1..8) and independent of window width / token position.
    {
        const size_t q8_row_bytes = (size_t) (kN / 32) * 36;
        const std::vector<float> x_all = dstest::randn((size_t) kTestMaxT * kN, 17);
        Dev<float> dx_all(x_all);
        Dev<uint8_t> q8_ref_all((size_t) kTestMaxT * q8_row_bytes);
        basalt::kernels::quantize_q8_1_rows(dx_all.p, kTestMaxT, kN, q8_ref_all.p, st);
        check(cudaStreamSynchronize(st), "q8 ref sync");
        const std::vector<uint8_t> q8_ref = q8_ref_all.down();

        Dev<uint8_t> q8_got((size_t) kTestMaxT * q8_row_bytes);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
            std::fill(xh, xh + (size_t) kTestMaxT * kN, -1.f);
            check(cudaMemsetAsync(q8_got.p, 0x5a, q8_got.n, st), "q8 poison");
            stage_rows_q8_1(dx_all.p, dxh, q8_got.p, T, kN, st);
            check(cudaStreamSynchronize(st), "stage_rows_q8_1 sync");
            const bool host_same = std::memcmp(xh, x_all.data(), (size_t) T * kN * sizeof(float)) == 0;
            const bool host_tail =
                std::all_of(xh + (size_t) T * kN, xh + (size_t) kTestMaxT * kN, [](float f) { return f == -1.f; });
            const std::vector<uint8_t> qb = q8_got.down();
            const size_t nbytes = (size_t) T * q8_row_bytes;
            const bool q8_same = std::memcmp(qb.data(), q8_ref.data(), nbytes) == 0;
            const bool q8_tail = std::all_of(qb.begin() + (ptrdiff_t) nbytes, qb.end(),
                                             [](uint8_t b) { return b == 0x5a; });
            std::printf("stage_rows_q8_1 T=%d: host %s, q8_1 %s, tail %s\n", T, host_same ? "bitwise" : "DIFFER",
                        q8_same ? "bitwise" : "DIFFER", (host_tail && q8_tail) ? "untouched" : "WRITTEN");
            v.expect(host_same && host_tail && q8_same && q8_tail,
                     "stage_rows_q8_1 matches copy_rows + quantize_q8_1_rows bitwise");
        }
        // position independence: row 5 alone matches row 5 of T=8 bitwise
        std::fill(xh, xh + (size_t) kN, -1.f);
        check(cudaMemsetAsync(q8_got.p, 0x5a, q8_row_bytes, st), "q8 poison pos");
        stage_rows_q8_1(dx_all.p + (size_t) 5 * kN, dxh, q8_got.p, 1, kN, st);
        check(cudaStreamSynchronize(st), "stage_rows_q8_1 pos sync");
        const std::vector<uint8_t> qp = q8_got.down();
        const bool pos_ok = std::memcmp(xh, x_all.data() + (size_t) 5 * kN, (size_t) kN * sizeof(float)) == 0 &&
                            std::memcmp(qp.data(), q8_ref.data() + (size_t) 5 * q8_row_bytes, q8_row_bytes) == 0;
        std::printf("stage_rows_q8_1 position independence: %s\n", pos_ok ? "bitwise" : "DIFFER");
        v.expect(pos_ok, "stage_rows_q8_1 independent of token position");
    }

    std::mt19937 g(11);
    for (int n : {1, 3, 5, 6, 18, 30, 48}) {
        std::vector<int32_t> w((size_t) n);
        for (int32_t& e : w) e = (int32_t) (g() & 0x7fffffff);
        Dev<int32_t> dw(w), back(kMaxWords);
        std::fill(wh, wh + kMaxWords, -1);
        copy_words(dw.p, dwh, n, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(wh, w.data(), w.size() * sizeof(int32_t)) == 0;
        const bool tail = std::all_of(wh + n, wh + kMaxWords, [](int32_t e) { return e == -1; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(int32_t), st), "memset");
        copy_words(dwh, back.p, n, st);
        const std::vector<int32_t> b = back.down();
        const bool same_back = std::memcmp(b.data(), w.data(), w.size() * sizeof(int32_t)) == 0 &&
                               std::all_of(b.begin() + n, b.end(), [](int32_t e) { return e == 0; });
        std::printf("copy_words %3d: to host %s, past the end %s, back %s\n", n, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_words moves the words and nothing else");
    }

    // Fused q_norm_q8_1_kv_window_batch_dev vs separate q_norm_q8_1 + kv_window_batch_dev (Fp8 + Fp16)
    {
        bool qkv_exact = true;
        float freq_h[kRopeDim / 2];
        rope_freq_table(RopeParams{}, freq_h);
        Dev<float> dfreq(std::vector<float>(freq_h, freq_h + kRopeDim / 2));
        const auto qn_h = dstest::randn(kAttnQRank, 51, 0.2f, 1.f);
        const auto kvn_h = dstest::randn(kLatent, 52, 0.2f, 1.f);
        Dev<float> dqn(qn_h), dkvn(kvn_h);
        for (bool packed : {true, false}) {
            const CacheFormat fmt = packed ? CacheFormat::Fp8 : CacheFormat::Fp16;
            const size_t ring_bytes = (size_t) kWindowSlots * win_row_bytes(fmt);
            for (int T : {1, 4, 8}) {
                const auto qr0 = dstest::randn((size_t) T * kAttnQRank, 60 + T);
                const auto kv0 = dstest::randn((size_t) T * kLatent, 70 + T);
                std::vector<int32_t> pos((size_t) T);
                std::vector<uint8_t> rseg((size_t) T);
                for (int t = 0; t < T; ++t) {
                    pos[(size_t) t] = 50 + t * 17;
                    rseg[(size_t) t] = (uint8_t) (t & 1);
                }
                Dev<float> dqr_ref(qr0), dqr_fus(qr0), dkv(kv0);
                Dev<int32_t> dpos(pos);
                Dev<uint8_t> drseg(rseg);
                Dev<uint8_t> q8_ref(q_path_scratch_bytes(T)), q8_fus(q_path_scratch_bytes(T));
                Dev<uint8_t> ring_ref0(ring_bytes), ring_ref1(ring_bytes), ring_fus0(ring_bytes), ring_fus1(ring_bytes);
                check(cudaMemsetAsync(ring_ref0.p, 0, ring_bytes, st), "r0");
                check(cudaMemsetAsync(ring_ref1.p, 0, ring_bytes, st), "r1");
                check(cudaMemsetAsync(ring_fus0.p, 0, ring_bytes, st), "f0");
                check(cudaMemsetAsync(ring_fus1.p, 0, ring_bytes, st), "f1");
                std::vector<void*> ptrs_ref{ring_ref0.p, ring_ref1.p};
                std::vector<void*> ptrs_fus{ring_fus0.p, ring_fus1.p};
                Dev<void*> dptrs_ref(ptrs_ref), dptrs_fus(ptrs_fus);
                q_norm_q8_1(dqr_ref.p, dqn.p, 1e-20f, T, q8_ref.p, st);
                kv_window_batch_dev(dkv.p, dkvn.p, dpos.p, T, 1e-20f, dfreq.p, dptrs_ref.p, drseg.p, fmt, st);
                q_norm_q8_1_kv_window_batch_dev(dqr_fus.p, dqn.p, q8_fus.p, dkv.p, dkvn.p, dpos.p, dfreq.p,
                                                dptrs_fus.p, drseg.p, packed, 1e-20f, T, st);
                check(cudaStreamSynchronize(st), "qkv sync");
                const auto qr_a = dqr_ref.down(), qr_b = dqr_fus.down();
                const auto q8_a = q8_ref.down(), q8_b = q8_fus.down();
                const auto r0a = ring_ref0.down(), r0b = ring_fus0.down();
                const auto r1a = ring_ref1.down(), r1b = ring_fus1.down();
                if (std::memcmp(qr_a.data(), qr_b.data(), qr_a.size() * 4) != 0 || q8_a != q8_b || r0a != r0b ||
                    r1a != r1b) {
                    qkv_exact = false;
                }
            }
        }
        std::printf("q_norm_q8_1_kv_window_batch_dev (Fp8+Fp16, T=1,4,8): %s\n", qkv_exact ? "bitwise" : "DIFFERS");
        v.expect(qkv_exact, "q_norm_q8_1_kv_window_batch_dev bitwise identity");
    }

    // Fused exl3_dev_moe_plan_and_in vs launch_ds41_dev_moe_plan + exl3_expert_grouped_v8_dev (plan + xa + output)
    {
        namespace K = basalt::kernels;
        constexpr int kE = 16, kK = 6, kNe = 512, kNf = 256;
        const int gt = 200, dt = 200;   // STQ PAIR1 N=24
        const K::NativeExpertLayout L = K::exl3_expert_layout(gt, dt, kNe, kNf);
        const K::Exl3ExpertDesc desc = K::exl3_expert_desc_pair1(gt, dt, kNe, kNf);
        std::vector<K::Exl3ExpertDesc> hdescs(kE, desc);
        Dev<K::Exl3ExpertDesc> ddescs(hdescs);
        std::vector<uint8_t> hblob(L.bytes, 0x3cu);
        Dev<uint8_t> dblob0(hblob), dblob1(hblob), dblob2(hblob);
        std::vector<uint64_t> hptab(kE, 0ull);
        hptab[1] = (uint64_t) (uintptr_t) dblob0.p;
        hptab[4] = (uint64_t) (uintptr_t) dblob1.p;
        hptab[9] = (uint64_t) (uintptr_t) dblob2.p;
        Dev<uint64_t> dptab(hptab);
        bool plan_in_ok = true;
        for (int T : {1, 4, 8}) {
            const int n_ent = T * kK;
            std::vector<int32_t> hids((size_t) n_ent);
            for (int r = 0; r < n_ent; ++r) {
                const int m = r % 5;
                hids[(size_t) r] = m == 0 ? 1 : m == 1 ? 4 : m == 2 ? 9 : m == 3 ? 2 : -1;
            }
            const auto hx = dstest::randn((size_t) T * kNe, 300 + T);
            Dev<int32_t> dids(hids), dids_h0((size_t) n_ent), dids_h1((size_t) n_ent);
            Dev<float> dx(hx), dout0((size_t) n_ent * kNe), dout1((size_t) n_ent * kNe);
            Dev<uint32_t> dgen(std::vector<uint32_t>{77u});
            Dev<uint64_t> dst0(1), dst1(1);
            Dev<Ds41DevMoePlan> dp0(1), dp1(1);
            const size_t scr_b = K::exl3_expert_scratch_bytes(n_ent, kNe, kNf);
            Dev<uint8_t> scr0(scr_b), scr1(scr_b);
            check(cudaMemsetAsync(dp0.p, 0, sizeof(Ds41DevMoePlan), st), "dp0");
            check(cudaMemsetAsync(dp1.p, 0, sizeof(Ds41DevMoePlan), st), "dp1");
            check(cudaMemsetAsync(dout0.p, 0, (size_t) n_ent * kNe * 4, st), "o0");
            check(cudaMemsetAsync(dout1.p, 0, (size_t) n_ent * kNe * 4, st), "o1");
            launch_ds41_dev_moe_plan(dids.p, n_ent, kK, dptab.p, kE, dp0.p, dids_h0.p, dgen.p, dst0.p, st);
            K::exl3_expert_grouped_v8_dev(kNe, kNf, ddescs.p, dids.p, dp0.p->grp_ptr, dp0.p->grp_start,
                                          &dp0.p->n_groups, dp0.p->ent_dst, dp0.p->ent_tok, std::min(n_ent, kE), n_ent,
                                          dx.p, scr0.p, dout0.p, st, std::min(n_ent, kE), 0.f, T, 0, 0, nullptr, false);
            K::Exl3DevPlanInArgs pia{};
            pia.ids = dids.p; pia.n_entries = n_ent; pia.k = kK; pia.ptab = dptab.p; pia.n_expert = kE;
            pia.expert_descs = ddescs.p; pia.x = dx.p; pia.scratch = scr1.p; pia.n_embd = kNe; pia.n_ff = kNf;
            pia.grp_ptr = dp1.p->grp_ptr; pia.grp_start = dp1.p->grp_start; pia.ent_dst = dp1.p->ent_dst;
            pia.ent_tok = dp1.p->ent_tok; pia.out_meta = &dp1.p->n_groups; pia.d_ids_host = dids_h1.p;
            pia.d_gen = dgen.p; pia.d_status = dst1.p;
            K::exl3_dev_moe_plan_and_in(pia, st);
            launch_ds41_dev_moe_l2_prefetch(dp1.p, dids.p, ddescs.p, kE, st);
            K::exl3_expert_grouped_v8_dev(kNe, kNf, ddescs.p, dids.p, dp1.p->grp_ptr, dp1.p->grp_start,
                                          &dp1.p->n_groups, dp1.p->ent_dst, dp1.p->ent_tok, std::min(n_ent, kE), n_ent,
                                          dx.p, scr1.p, dout1.p, st, std::min(n_ent, kE), 0.f, T, 0, 0, nullptr, true);
            check(cudaStreamSynchronize(st), "plan_in sync");
            const auto p0 = dp0.down(), p1 = dp1.down();
            const auto s0 = dst0.down(), s1 = dst1.down();
            const auto i0 = dids_h0.down(), i1 = dids_h1.down();
            const auto o0 = dout0.down(), o1 = dout1.down();
            if (p0[0].n_groups != p1[0].n_groups || p0[0].n_hits != p1[0].n_hits ||
                p0[0].n_misses != p1[0].n_misses || p0[0].n_dropped != p1[0].n_dropped ||
                p0[0].max_group_rows != p1[0].max_group_rows || s0 != s1 || i0 != i1 ||
                std::memcmp(p0[0].grp_ptr, p1[0].grp_ptr, (size_t) p0[0].n_groups * sizeof(unsigned long long)) != 0 ||
                std::memcmp(p0[0].grp_start, p1[0].grp_start, (size_t) (p0[0].n_groups + 1) * 4) != 0 ||
                std::memcmp(p0[0].ent_dst, p1[0].ent_dst, (size_t) p0[0].n_hits * 4) != 0 ||
                std::memcmp(p0[0].ent_tok, p1[0].ent_tok, (size_t) p0[0].n_hits * 4) != 0 ||
                std::memcmp(o0.data(), o1.data(), o0.size() * 4) != 0) {
                plan_in_ok = false;
            }
        }
        std::printf("exl3_dev_moe_plan_and_in + skip_in (T=1,4,8): %s\n", plan_in_ok ? "bitwise" : "DIFFERS");
        v.expect(plan_in_ok, "exl3_dev_moe_plan_and_in bitwise identity");
    }

    for (int N : {2304, kN}) {
        for (int T : {1, 2, 3, 6, 8, 16}) {
            const std::vector<float> x = dstest::randn((size_t) T * N, 31 + T + N);
            Dev<float> dx(x), dst((size_t) (T + 1) * 4 * N);
            check(cudaMemsetAsync(dst.p, 0, dst.n * sizeof(float), st), "memset");
            broadcast_streams(dx.p, dst.p, T, N, st);
            check(cudaStreamSynchronize(st), "sync");
            const std::vector<float> got = dst.down();
            bool same = true;
            for (int t = 0; t < T && same; ++t)
                for (int s = 0; s < 4 && same; ++s)
                    same = std::memcmp(got.data() + ((size_t) t * 4 + s) * N, x.data() + (size_t) t * N,
                                       (size_t) N * sizeof(float)) == 0;
            const bool tail = std::all_of(got.begin() + (ptrdiff_t) ((size_t) T * 4 * N), got.end(),
                                          [](float f) { return f == 0.f; });
            std::printf("broadcast_streams N=%d T=%2d: %s, past the end %s\n", N, T, same ? "same" : "DIFFER",
                        tail ? "untouched" : "WRITTEN");
            v.expect(same && tail, "broadcast_streams replicates each row into four streams and nothing else");
        }
    }

    Dev<float> dx((size_t) kTestMaxT * kN);
    // Verify DMA cudaMemcpyAsync D2H + CUDA Graph capture + cross-stream ordering with copy_words
    {
        const int T = 48;
        const std::vector<float> x = dstest::randn((size_t) T * kN, 4242);
        dx.up(x);
        std::fill(xh, xh + (size_t) kTestMaxT * kN, -1.f);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "dma begin capture");
        check(cudaMemcpyAsync(xh, dx.p, (size_t) T * kN * sizeof(float), cudaMemcpyDeviceToHost, st), "dma capture");
        check(cudaStreamEndCapture(st, &g), "dma end capture");
        check(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "dma instantiate");
        check(cudaGraphLaunch(exec, st), "dma launch");
        check(cudaStreamSynchronize(st), "dma sync");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
        const bool same = std::memcmp(xh, x.data(), x.size() * sizeof(float)) == 0;
        std::printf("cudaMemcpyAsync D2H graph capture T=%d: %s\n", T, same ? "same" : "DIFFER");
        v.expect(same, "cudaMemcpyAsync D2H graph capture");

        // Cross-stream ordering: row_st D2H -> event -> st copy_words -> host spin on wh sees all xh bytes landed
        cudaStream_t row_st = nullptr;
        cudaEvent_t ev = nullptr;
        check(cudaStreamCreate(&row_st), "row_st");
        check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev");
        Dev<int32_t> dids(1);
        bool order_ok = true;
        for (int it = 0; it < 32 && order_ok; ++it) {
            std::vector<float> xi((size_t) T * kN, float(it + 1));
            dx.up(xi);
            const int32_t tag = it + 100;
            dids.up(std::vector<int32_t>{tag});
            std::fill(xh, xh + (size_t) T * kN, -1.f);
            wh[0] = -1;
            check(cudaMemcpyAsync(xh, dx.p, (size_t) T * kN * sizeof(float), cudaMemcpyDeviceToHost, row_st), "d2h");
            check(cudaEventRecord(ev, row_st), "rec");
            check(cudaStreamWaitEvent(st, ev, 0), "wait");
            copy_words(dids.p, dwh, 1, st);
            (void) cudaStreamQuery(st);
            const volatile int32_t* wv = wh;
            while (wv[0] != tag) {}
            order_ok = xh[0] == float(it + 1) && xh[(size_t) T * kN - 1] == float(it + 1);
            check(cudaStreamSynchronize(st), "it sync");
        }
        std::printf("cudaMemcpyAsync D2H -> event -> copy_words host visibility (32 iters, T=%d): %s\n",
                    T, order_ok ? "ok" : "FAIL");
        v.expect(order_ok, "cudaMemcpyAsync D2H cross-stream visibility");
        cudaEventDestroy(ev);
        cudaStreamDestroy(row_st);
    }
    for (int T : {1, 3, 8, 16, 32, 48}) {
        char name[64];
        const double us_kern = dstest::bench_stream_us([&](void* s) { copy_rows(dx.p, dxh, T * kN, s); });
        const double us_dma = dstest::bench_stream_us([&](void* s) {
            cudaMemcpyAsync(xh, dx.p, (size_t) T * kN * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) s);
        });
        std::snprintf(name, sizeof name, "copy_rows T=%2d to host", T);
        dstest::bench_line(name, us_kern, (double) T * kN * 4);
        std::snprintf(name, sizeof name, "cudaMemcpyAsync D2H T=%2d (%.2fx)", T, us_kern / us_dma);
        dstest::bench_line(name, us_dma, (double) T * kN * 4);
    }
    Dev<uint8_t> dq8((size_t) kTestMaxT * (kN / 32) * 36);
    for (int T : {1, 4, 6, 8}) {
        const double bytes = (double) T * kN * 8.0 + (double) T * (kN / 32) * 36.0;
        char name[64];
        std::snprintf(name, sizeof name, "stage_rows unfused T=%d", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) {
                               copy_rows(dx.p, dxh, T * kN, s);
                               basalt::kernels::quantize_q8_1_rows(dx.p, T, kN, dq8.p, s);
                           }),
                           bytes);
        std::snprintf(name, sizeof name, "stage_rows_q8_1 T=%d", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) {
                               stage_rows_q8_1(dx.p, dxh, dq8.p, T, kN, s);
                           }),
                           bytes);
    }
    Dev<int32_t> dw(kMaxWords);
    dstest::bench_line("copy_words 18 to host", dstest::bench_stream_us([&](void* s) { copy_words(dw.p, dwh, 18, s); }),
                       18.0 * 4);
    Dev<float> bdst((size_t) 16 * 4 * kN);
    for (int N : {2304, kN}) {
        for (int T : {1, 6, 8}) {
            char name[64];
            std::snprintf(name, sizeof name, "broadcast_streams N=%d T=%d", N, T);
            dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { broadcast_streams(dx.p, bdst.p, T, N, s); }),
                               5.0 * (double) T * N * 4);
        }
    }
    // Single-launch 2D argmax_rows parity vs CPU reference and per-row argmax_index (ties, width/pos invariance, graph)
    {
        constexpr int kV = 129280, kMaxR = 32;
        std::vector<float> h_logits = dstest::randn((size_t) kMaxR * kV, 91);
        // Inject explicit ties across different blocks and lanes, plus an all-equal row.
        for (int r = 0; r < kMaxR; ++r) {
            float* row = h_logits.data() + (size_t) r * kV;
            if (r == 1) {
                row[17] = 100.0f;
                row[4096 + 17] = 100.0f;
                row[kV - 1] = 100.0f;
            } else if (r == 5) {
                std::fill(row, row + kV, -INFINITY);
            } else if (r == 9) {
                row[kV - 5] = 75.0f;
                row[12345] = 75.0f;
            }
        }
        std::vector<int32_t> ref((size_t) kMaxR, 0);
        for (int r = 0; r < kMaxR; ++r) {
            const float* row = h_logits.data() + (size_t) r * kV;
            float bv = -INFINITY;
            int32_t bi = 0;
            bool any = false;
            for (int i = 0; i < kV; ++i) {
                if (!any || row[i] > bv) {
                    bv = row[i];
                    bi = i;
                    any = true;
                }
            }
            ref[(size_t) r] = bi;
        }
        Dev<float> d_logits(h_logits);
        Dev<int32_t> d_out(kMaxR), d_ref(kMaxR);
        Dev<uint8_t> d_ws(argmax_rows_workspace_bytes(kMaxR));
        check(cudaMemsetAsync(d_ws.p, 0, d_ws.n, st), "argmax ws zero");
        bool exact = true;
        for (int R : {1, 2, 4, 8, 16, 32}) {
            check(cudaMemsetAsync(d_out.p, 0xff, (size_t) kMaxR * sizeof(int32_t), st), "argmax out poison");
            argmax_rows(d_logits.p, R, kV, d_out.p, d_ws.p, st);
            for (int r = 0; r < R; ++r)
                argmax_index(d_logits.p + (size_t) r * kV, kV, d_ref.p + r, d_ws.p, st);
            check(cudaStreamSynchronize(st), "argmax_rows sync");
            const auto got = d_out.down();
            const auto got_ref = d_ref.down();
            for (int r = 0; r < R; ++r)
                if (got[(size_t) r] != ref[(size_t) r] || got[(size_t) r] != got_ref[(size_t) r]) exact = false;
            for (int r = R; r < kMaxR; ++r)
                if (got[(size_t) r] != -1) exact = false;
        }
        // Graph capture + replay safety for single-launch 2D argmax_rows.
        cudaGraph_t ag = nullptr;
        cudaGraphExec_t age = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "argmax graph begin");
        argmax_rows(d_logits.p, kMaxR, kV, d_out.p, d_ws.p, st);
        check(cudaStreamEndCapture(st, &ag), "argmax graph end");
        check(cudaGraphInstantiateWithFlags(&age, ag, 0), "argmax graph instantiate");
        cudaGraphDestroy(ag);
        for (int rep = 0; rep < 3; ++rep) {
            check(cudaMemsetAsync(d_out.p, 0xff, (size_t) kMaxR * sizeof(int32_t), st), "argmax graph poison");
            check(cudaGraphLaunch(age, st), "argmax graph launch");
            check(cudaStreamSynchronize(st), "argmax graph sync");
            const auto got = d_out.down();
            for (int r = 0; r < kMaxR; ++r)
                if (got[(size_t) r] != ref[(size_t) r]) exact = false;
        }
        cudaGraphExecDestroy(age);
        std::printf("argmax_rows 2D (R=1..32, ties, graph replay): %s\n", exact ? "bitwise" : "DIFFERS");
        v.expect(exact, "argmax_rows 2D matches CPU reference and argmax_index bitwise");
        for (int R : {8, 16, 32}) {
            char name[64];
            std::snprintf(name, sizeof name, "argmax_rows 2D R=%2d V=%d", R, kV);
            dstest::bench_line(name, dstest::bench_stream_us([&](void* s) {
                                   argmax_rows(d_logits.p, R, kV, d_out.p, d_ws.p, s);
                               }),
                               (double) R * kV * sizeof(float));
        }
    }
    cudaFreeHost(xh);
    cudaFreeHost(wh);
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
