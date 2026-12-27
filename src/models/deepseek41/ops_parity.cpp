// src/models/deepseek41/ops_parity.cpp - the layer loop's copy kernels across the bus: copy_rows (the routed experts'
// rows to mapped host memory and back) and copy_words (their ids), against the source bytes, with nothing written past
// the end, at the decode geometry (5120-wide rows, windows of 1 to 8 rows, 6 ids per row) and short counts. Prints
// microbench lines.
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"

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

constexpr int kN = 5120, kMaxT = 48, kMaxWords = 64;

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
    float* xh = mapped<float>((size_t) kMaxT * kN, &dxh);
    int32_t* dwh = nullptr;
    int32_t* wh = mapped<int32_t>(kMaxWords, &dwh);

    for (int T : {1, 2, 3, 5, 8}) {
        const std::vector<float> x = dstest::randn((size_t) T * kN, 7 + T);
        Dev<float> dx(x), back((size_t) kMaxT * kN);
        std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
        copy_rows(dx.p, dxh, T * kN, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(xh, x.data(), x.size() * sizeof(float)) == 0;
        const bool tail = std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });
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
        const std::vector<float> x_all = dstest::randn((size_t) kMaxT * kN, 17);
        Dev<float> dx_all(x_all);
        Dev<uint8_t> q8_ref_all((size_t) kMaxT * q8_row_bytes);
        basalt::kernels::quantize_q8_1_rows(dx_all.p, kMaxT, kN, q8_ref_all.p, st);
        check(cudaStreamSynchronize(st), "q8 ref sync");
        const std::vector<uint8_t> q8_ref = q8_ref_all.down();

        Dev<uint8_t> q8_got((size_t) kMaxT * q8_row_bytes);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
            std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
            check(cudaMemsetAsync(q8_got.p, 0x5a, q8_got.n, st), "q8 poison");
            stage_rows_q8_1(dx_all.p, dxh, q8_got.p, T, kN, st);
            check(cudaStreamSynchronize(st), "stage_rows_q8_1 sync");
            const bool host_same = std::memcmp(xh, x_all.data(), (size_t) T * kN * sizeof(float)) == 0;
            const bool host_tail =
                std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });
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

    Dev<float> dx((size_t) kMaxT * kN);
    // Verify DMA cudaMemcpyAsync D2H + CUDA Graph capture + cross-stream ordering with copy_words
    {
        const int T = 48;
        const std::vector<float> x = dstest::randn((size_t) T * kN, 4242);
        dx.up(x);
        std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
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
    Dev<uint8_t> dq8((size_t) kMaxT * (kN / 32) * 36);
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
    cudaFreeHost(xh);
    cudaFreeHost(wh);
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
