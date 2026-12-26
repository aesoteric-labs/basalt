// Grouped output parity: attn_out's wo_a stage as one launch against one native single-column MMVQ launch per
// (token, group) (bitwise, with an output hash) and against a double-precision CPU reference on dequantised weights.
// Also the token's independence of the call's width. Prints a microbench line.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"
#include "test_util.hpp"

#include <cuda_fp16.h>

using namespace basalt::models::deepseek41;
using dstest::Dev;
namespace K = basalt::kernels;

namespace {

constexpr int kRows = kAttnGroups * kAttnOutRank;

const char* type_name(int type) { return type == 46 ? "mxfp8" : type == 14 ? "q6_k" : type == 13 ? "q5_k" : "q8_0"; }

double e4m3_val(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}

double ue8m0_val(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }

void put_half(uint8_t* p, float v) {
    const __half h = __float2half(v);
    std::memcpy(p, &h, 2);
}

uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

cudaStream_t g_stream;

int run(int type, int T, bool bench, dstest::Verdict& v) {
    const size_t bsz = type == 46 ? 132 : type == 14 ? 210 : type == 13 ? 176 : 34;
    const int elems = type == 46 ? 128 : type == 8 ? 32 : 256, kBlocks = kAttnGroupIn / elems;
    std::vector<uint8_t> w((size_t) kRows * kBlocks * bsz);
    std::mt19937 g(1234 + type);
    for (auto& b : w) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) kRows * kBlocks; ++i) {
        uint8_t* b = &w[i * bsz];
        if (type == 46) {
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t) (116 + g() % 8);
            for (int k = 0; k < 128; ++k)
                if ((b[4 + k] & 0x7F) == 0x7F) b[4 + k] = 0x38;
        } else if (type == 14) put_half(b + 208, 0.003f + 0.001f * (float) (g() % 7));
        else if (type == 13) { put_half(b, 0.004f); put_half(b + 2, 0.002f); }
        else put_half(b, 0.0002f + 0.0001f * (float) (g() % 7));
    }
    const std::vector<float> attn = dstest::randn((size_t) T * kAttnHeads * kAttnHeadDim, 77 + T);
    Dev<uint8_t> dw(w.size());
    dw.up(w);
    Dev<float> da(attn);
    const size_t xq_bytes = attn_out_scratch_bytes(T);
    Dev<uint8_t> xq(xq_bytes);
    Dev<float> oa_new((size_t) T * kAttnGroups * kAttnOutRank), oa_ref((size_t) T * kAttnGroups * kAttnOutRank);
    K::native_quantize_q8_1(da.p, xq.p, kAttnHeads * kAttnHeadDim, T, g_stream);
    if (!wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, g_stream)) { std::printf("FAIL: type unsupported\n"); return 1; }
    const size_t col_q8 = K::native_q8_1_bytes(kAttnGroupIn, 1);
    const size_t group_w = K::native_mmvq_weight_bytes(type, kAttnGroupIn, kAttnOutRank);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < kAttnGroups; ++gi)
            K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w, (const char*) xq.p + (size_t) (t * kAttnGroups + gi) * col_q8,
                           oa_ref.p + (size_t) t * kAttnGroups * kAttnOutRank + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank, 1, g_stream);
    dstest::check(cudaStreamSynchronize(g_stream), "sync");
    const auto got = oa_new.down(), ref = oa_ref.down();
    const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
    std::printf("type %d T=%d: bitwise vs native mmvq %s, hash %016llx\n", type, T, same ? "yes" : "NO", (unsigned long long) fnv(got));
    v.expect(same, "grouped wo_a equals native mmvq bitwise");
    // CPU reference on a row subset, unquantised activations
    double se = 0, sr = 0;
    std::vector<float> wrow(256);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < kAttnGroups; ++gi)
            for (int r = 0; r < kAttnOutRank; r += 61) {
                double acc = 0;
                for (int kb = 0; kb < kBlocks; ++kb) {
                    const uint8_t* b = &w[((size_t) (gi * kAttnOutRank + r) * kBlocks + kb) * bsz];
                    if (type == 46) {
                        for (int e = 0; e < 128; ++e) wrow[e] = (float) (e4m3_val(b[4 + e]) * ue8m0_val(b[e / 32]));
                    } else if (type == 14) basalt::dequantize_q6_K(b, wrow.data());
                    else if (type == 13) basalt::dequantize_q5_K(b, wrow.data());
                    else basalt::dequantize_q8_0(b, wrow.data());
                    for (int e = 0; e < elems; ++e) acc += (double) wrow[e] * attn[(size_t) (t * kAttnGroups + gi) * kAttnGroupIn + kb * elems + e];
                }
                const double o = got[(size_t) t * kAttnGroups * kAttnOutRank + (size_t) gi * kAttnOutRank + r];
                se += (o - acc) * (o - acc);
                sr += acc * acc;
            }
    const double rel = std::sqrt(se / sr);
    std::printf("  CPU reference rel RMS %.4f (q8_1 activation)\n", rel);
    v.expect(rel < 0.03, "CPU reference");
    if (bench && T > 1) {
        const double us_t = dstest::bench_stream_us([&](void* s) { wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, s); });
        char name[64];
        std::snprintf(name, sizeof name, "wo_a grouped %s T=%d", type_name(type), T);
        dstest::bench_line(name, us_t, (double) w.size());
    }
    if (bench && T == 1) {
        const double us_new = dstest::bench_stream_us([&](void* s) { wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, s); });
        const double us_old = dstest::bench_stream_us([&](void* s) {
            for (int gi = 0; gi < kAttnGroups; ++gi)
                K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w, (const char*) xq.p + (size_t) gi * col_q8,
                               oa_ref.p + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank, 1, s);
        });
        const double bytes = (double) w.size();
        char name[64];
        std::snprintf(name, sizeof name, "wo_a grouped %s T=1", type_name(type));
        dstest::bench_line(name, us_new, bytes);
        std::snprintf(name, sizeof name, "wo_a 8x native %s T=1", type_name(type));
        dstest::bench_line(name, us_old, bytes);
    }
    return 0;
}

void run_q80_fast_wide(dstest::Verdict& v) {
    constexpr int type = 8;
    constexpr size_t bsz = 34;
    constexpr int kBlocks = kAttnGroupIn / 32;
    std::vector<uint8_t> w((size_t) kRows * kBlocks * bsz);
    std::mt19937 g(5678);
    for (auto& b : w) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) kRows * kBlocks; ++i)
        put_half(&w[i * bsz], 0.0002f + 0.0001f * (float) (g() % 7));
    Dev<uint8_t> dw(w.size());
    dw.up(w);
    const size_t tile_q8 = K::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, 1);
    const bool prev_fw = K::native_mmvq_fast_wide();

    const std::vector<float> attn64 = dstest::randn((size_t) 64 * kAttnHeads * kAttnHeadDim, 8300);
    Dev<float> da64(attn64);
    Dev<uint8_t> xq64(attn_out_scratch_bytes(64));
    K::native_quantize_q8_1(da64.p, xq64.p, kAttnHeads * kAttnHeadDim, 64, g_stream);

    // Fast-wide cp.async Tensor Core MMA across T = 1..64: accuracy vs exact DP4A (rms_rel < 2e-7),
    // bitwise width/position invariance across all T, and microbench exact vs fast-mma.
    std::vector<float> tok0_fp32_ref;
    for (int T : {1, 2, 4, 6, 8, 9, 16, 32, 48, 64}) {
        Dev<float> oa_fast((size_t) T * kRows), oa_ref((size_t) T * kRows);

        K::native_mmvq_set_fast_wide(false);
        for (int t0 = 0; t0 < T; t0 += kAttnMaxTokens) {
            v.expect(wo_a_grouped(type, dw.p, (const char*) xq64.p + (size_t) t0 * tile_q8,
                                  oa_ref.p + (size_t) t0 * kRows, std::min(kAttnMaxTokens, T - t0), g_stream),
                     "exact chunked wo_a_grouped");
        }
        K::native_mmvq_set_fast_wide(true);
        v.expect(wo_a_grouped(type, dw.p, xq64.p, oa_fast.p, T, g_stream), "fast-wide wo_a_grouped");
        K::native_mmvq_set_fast_wide(prev_fw);
        dstest::check(cudaStreamSynchronize(g_stream), "sync fast-wide");

        const auto got = oa_fast.down(), ref = oa_ref.down();
        double max_abs = 0.0, max_ref = 0.0, se = 0.0, sr = 0.0;
        long long nonfinite = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++nonfinite; continue; }
            const double ad = std::fabs((double) got[i] - (double) ref[i]);
            max_abs = std::max(max_abs, ad);
            max_ref = std::max(max_ref, std::fabs((double) ref[i]));
            se += ad * ad;
            sr += (double) ref[i] * (double) ref[i];
        }
        const double rms_rel = std::sqrt(se / std::max(sr, 1e-30));
        const double max_rel = max_abs / std::max(max_ref, 1e-3);
        bool width_inv = true;
        if (tok0_fp32_ref.empty()) tok0_fp32_ref.assign(got.begin(), got.begin() + kRows);
        else width_inv = std::memcmp(tok0_fp32_ref.data(), got.data(), (size_t) kRows * sizeof(float)) == 0;
        std::printf("wo_a_grouped q8_0 fast-wide T=%2d: max_abs=%.3e max_rel=%.3e rms_rel=%.3e width-inv=%s nonfinite=%lld\n",
                    T, max_abs, max_rel, rms_rel, width_inv ? "yes" : "NO", nonfinite);
        v.expect(nonfinite == 0 && width_inv && max_abs < 1e-3 && max_rel < 1e-4 && rms_rel < 2e-7,
                 "wo_a_grouped fast-wide accuracy and width invariance");

        if (T != 9) {
            K::native_mmvq_set_fast_wide(false);
            const double us_exact = dstest::bench_stream_us([&](void* s) {
                for (int t0 = 0; t0 < T; t0 += kAttnMaxTokens)
                    wo_a_grouped(type, dw.p, (const char*) xq64.p + (size_t) t0 * tile_q8,
                                 oa_ref.p + (size_t) t0 * kRows, std::min(kAttnMaxTokens, T - t0), s);
            });
            K::native_mmvq_set_fast_wide(true);
            const double us_fast = dstest::bench_stream_us([&](void* s) {
                wo_a_grouped(type, dw.p, xq64.p, oa_fast.p, T, s);
            });
            K::native_mmvq_set_fast_wide(prev_fw);
            const double gbs = (double) w.size() / (us_fast * 1e3);
            std::printf("  bench wo_a_grouped q8_0 T=%2d: exact %7.1f us, fast-mma %7.1f us (%.2fx, %.0f GB/s)\n",
                        T, us_exact, us_fast, us_exact / us_fast, gbs);
        }
    }

    // Token-position invariance: token 0 placed at slot 7 of a T=16 batch matches T=1 bitwise.
    {
        std::vector<float> shifted = attn64;
        std::memcpy(shifted.data() + (size_t) 7 * kAttnHeads * kAttnHeadDim, attn64.data(),
                    (size_t) kAttnHeads * kAttnHeadDim * sizeof(float));
        Dev<float> ds(shifted);
        Dev<uint8_t> xqs(attn_out_scratch_bytes(16));
        Dev<float> oas((size_t) 16 * kRows);
        K::native_quantize_q8_1(ds.p, xqs.p, kAttnHeads * kAttnHeadDim, 16, g_stream);
        K::native_mmvq_set_fast_wide(true);
        v.expect(wo_a_grouped(type, dw.p, xqs.p, oas.p, 16, g_stream), "position invariance T=16");
        K::native_mmvq_set_fast_wide(prev_fw);
        dstest::check(cudaStreamSynchronize(g_stream), "sync pos inv");
        const auto hs = oas.down();
        const bool pos_inv = std::memcmp(tok0_fp32_ref.data(), hs.data() + (size_t) 7 * kRows,
                                         (size_t) kRows * sizeof(float)) == 0;
        std::printf("wo_a_grouped q8_0 fast-wide position invariance (T=1 vs slot 7 of T=16): %s\n",
                    pos_inv ? "bitwise" : "DIFF");
        v.expect(pos_inv, "wo_a_grouped fast-wide position invariance");
    }

    // CUDA Graph capture test for fast-wide wo_a_grouped at T = 1, 8, 48
    for (int T : {1, 8, 48}) {
        const std::vector<float> attn = dstest::randn((size_t) T * kAttnHeads * kAttnHeadDim, 999 + T);
        Dev<float> da(attn);
        Dev<uint8_t> xq(attn_out_scratch_bytes(T));
        Dev<float> oa_g((size_t) T * kRows), oa_ref((size_t) T * kRows);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        K::native_mmvq_set_fast_wide(true);
        dstest::check(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        K::native_quantize_q8_1(da.p, xq.p, kAttnHeads * kAttnHeadDim, T, g_stream);
        wo_a_grouped(type, dw.p, xq.p, oa_g.p, T, g_stream);
        dstest::check(cudaStreamEndCapture(g_stream, &graph), "end capture");
        dstest::check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        dstest::check(cudaGraphLaunch(exec, g_stream), "launch graph");
        K::native_mmvq_set_fast_wide(false);
        for (int t0 = 0; t0 < T; t0 += kAttnMaxTokens)
            wo_a_grouped(type, dw.p, (const char*) xq.p + (size_t) t0 * tile_q8,
                         oa_ref.p + (size_t) t0 * kRows, std::min(kAttnMaxTokens, T - t0), g_stream);
        K::native_mmvq_set_fast_wide(prev_fw);
        dstest::check(cudaStreamSynchronize(g_stream), "sync graph");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        const auto got = oa_g.down(), ref = oa_ref.down();
        double max_abs = 0.0, max_ref = 0.0, se = 0.0, sr = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double ad = std::fabs((double) got[i] - (double) ref[i]);
            max_abs = std::max(max_abs, ad);
            max_ref = std::max(max_ref, std::fabs((double) ref[i]));
            se += ad * ad;
            sr += (double) ref[i] * (double) ref[i];
        }
        const double rms_rel = std::sqrt(se / std::max(sr, 1e-30));
        const double max_rel = max_abs / std::max(max_ref, 1e-3);
        std::printf("wo_a_grouped q8_0 fast-wide graph capture T=%2d: max_abs=%.3e max_rel=%.3e rms_rel=%.3e\n",
                    T, max_abs, max_rel, rms_rel);
        v.expect(max_abs < 1e-3 && max_rel < 1e-4 && rms_rel < 2e-7, "wo_a_grouped fast-wide graph capture");
    }

    // Fused Q8_1 epilogue parity for wo_a_grouped_q81 (exact T=1..8 for Q8_0/Q5_K/Q6_K, fast-wide T=1..64 for Q8_0,
    // width/position invariance, end-to-end attn_out_q8 vs unfused, CUDA graph replay, and microbench).
    {
        // MXFP8 returns false cleanly (falls back to unfused quantize path in attn_out_q8).
        Dev<uint8_t> dummy_q8(K::native_q8_1_bytes(kRows, 1));
        v.expect(!wo_a_grouped_q81(46, dw.p, dummy_q8.p, dummy_q8.p, 1, g_stream), "wo_a_grouped_q81 rejects MXFP8");

        // Exact T=1..8 bitwise parity for Q8_0, Q5_K, Q6_K + width independence.
        for (int ty : {8, 13, 14}) {
            const size_t bsz_t = ty == 14 ? 210 : ty == 13 ? 176 : 34;
            const int elems_t = ty == 8 ? 32 : 256, nb_t = kAttnGroupIn / elems_t;
            std::vector<uint8_t> wt((size_t) kRows * nb_t * bsz_t);
            std::mt19937 gt(8100 + ty);
            for (auto& b : wt) b = (uint8_t) gt();
            for (size_t i = 0; i < (size_t) kRows * nb_t; ++i) {
                uint8_t* b = &wt[i * bsz_t];
                if (ty == 14) put_half(b + 208, 0.003f + 0.001f * (float) (gt() % 7));
                else if (ty == 13) { put_half(b, 0.004f); put_half(b + 2, 0.002f); }
                else put_half(b, 0.0002f + 0.0001f * (float) (gt() % 7));
            }
            Dev<uint8_t> dwt(wt.size());
            dwt.up(wt);
            const std::vector<float> attn8 = dstest::randn((size_t) 8 * kAttnHeads * kAttnHeadDim, 8200 + ty);
            Dev<float> da8(attn8), oa8((size_t) 8 * kRows);
            Dev<uint8_t> xq8(attn_out_scratch_bytes(8));
            const size_t oq8_1 = K::native_q8_1_bytes(kRows, 1);
            Dev<uint8_t> q8_ref(oq8_1 * 8), q8_fus(oq8_1 * 8), q8_solo(oq8_1 * 8);
            K::native_quantize_q8_1(da8.p, xq8.p, kAttnHeads * kAttnHeadDim, 8, g_stream);
            K::native_mmvq_set_fast_wide(false);
            v.expect(wo_a_grouped(ty, dwt.p, xq8.p, oa8.p, 8, g_stream), "wo_a_grouped exact T=8");
            K::native_quantize_q8_1(oa8.p, q8_ref.p, kRows, 8, g_stream);
            v.expect(wo_a_grouped_q81(ty, dwt.p, xq8.p, q8_fus.p, 8, g_stream), "wo_a_grouped_q81 exact T=8");
            for (int t = 0; t < 8; ++t) {
                v.expect(wo_a_grouped_q81(ty, dwt.p, xq8.p + (size_t) t * tile_q8, q8_solo.p + (size_t) t * oq8_1, 1,
                                          g_stream),
                         "wo_a_grouped_q81 exact T=1");
            }
            K::native_mmvq_set_fast_wide(prev_fw);
            dstest::check(cudaStreamSynchronize(g_stream), "sync fused exact");
            const auto hr = q8_ref.down(), hf = q8_fus.down(), hs = q8_solo.down();
            const bool same_q8 = (hr == hf), width_ok = (hf == hs);
            std::printf("wo_a_grouped_q81 %-4s T=8: vs native_quantize_q8_1 %s, width-independent %s\n", type_name(ty),
                        same_q8 ? "bitwise" : "DIFF", width_ok ? "yes" : "NO");
            v.expect(same_q8 && width_ok, "wo_a_grouped_q81 exact bitwise & width-independent");
        }

        // Fast-wide Q8_0 fused Q8_1 parity across T = {1, 2, 4, 6, 8, 9, 16, 32, 48, 64}, width/position invariance,
        // graph & microbench.
        const size_t oq8_1 = K::native_q8_1_bytes(kRows, 1);
        std::vector<uint8_t> tok0_ref;
        for (int T : {1, 2, 4, 6, 8, 9, 16, 32, 48, 64}) {
            Dev<float> oa_f((size_t) T * kRows);
            Dev<uint8_t> q8_ref(oq8_1 * (size_t) T), q8_fus(oq8_1 * (size_t) T);
            K::native_mmvq_set_fast_wide(true);
            v.expect(wo_a_grouped(type, dw.p, xq64.p, oa_f.p, T, g_stream), "fast-wide wo_a_grouped");
            K::native_quantize_q8_1(oa_f.p, q8_ref.p, kRows, T, g_stream);
            v.expect(wo_a_grouped_q81(type, dw.p, xq64.p, q8_fus.p, T, g_stream), "fast-wide wo_a_grouped_q81");
            K::native_mmvq_set_fast_wide(prev_fw);
            dstest::check(cudaStreamSynchronize(g_stream), "sync fused fast-wide");
            const auto hr = q8_ref.down(), hf = q8_fus.down();
            const bool eq = (hr == hf);
            bool inv = true;
            if (tok0_ref.empty()) tok0_ref.assign(hf.begin(), hf.begin() + (ptrdiff_t) oq8_1);
            else inv = std::memcmp(tok0_ref.data(), hf.data(), oq8_1) == 0;
            double us_unfus = 0.0, us_fus = 0.0;
            if (T == 1 || T == 4 || T == 8 || T == 16 || T == 32 || T == 48 || T == 64) {
                K::native_mmvq_set_fast_wide(true);
                us_unfus = dstest::bench_stream_us([&](void* s) {
                    wo_a_grouped(type, dw.p, xq64.p, oa_f.p, T, s);
                    K::native_quantize_q8_1(oa_f.p, q8_ref.p, kRows, T, s);
                });
                us_fus = dstest::bench_stream_us([&](void* s) {
                    wo_a_grouped_q81(type, dw.p, xq64.p, q8_fus.p, T, s);
                });
                K::native_mmvq_set_fast_wide(prev_fw);
            }
            std::printf("wo_a_grouped_q81 q8_0 fast-wide T=%2d: vs q8_1 %s, width-inv %s | unfused %6.1f vs fused %6.1f us\n",
                        T, eq ? "bitwise" : "DIFF", inv ? "yes" : "NO", us_unfus, us_fus);
            v.expect(eq && inv, "wo_a_grouped_q81 fast-wide bitwise & width-invariant");
        }

        // End-to-end attn_out_q8 vs attn_out (and CUDA graph capture at T = 1, 8, 48, exact & fast-wide).
        constexpr int kObBlocks = kRows / 32;
        std::vector<uint8_t> wob((size_t) kAttnEmbd * kObBlocks * bsz);
        for (auto& b : wob) b = (uint8_t) g();
        for (size_t i = 0; i < (size_t) kAttnEmbd * kObBlocks; ++i)
            put_half(&wob[i * bsz], 0.0002f + 0.0001f * (float) (g() % 7));
        Dev<uint8_t> dwob(wob.size());
        dwob.up(wob);
        AttnOutWeights ow{dw.p, type, dwob.p, type};
        for (const auto& [T, fw] : {std::pair<int, bool>{1, false}, {8, false}, {1, true}, {8, true}, {48, true}}) {
            Dev<float> oa_sc(attn_out_scratch_floats(T)), out_a((size_t) T * kAttnEmbd),
                out_q8((size_t) T * kAttnEmbd), out_g((size_t) T * kAttnEmbd);
            Dev<uint8_t> xq_sc(attn_out_scratch_bytes(T));
            K::native_mmvq_set_fast_wide(fw);
            attn_out(da64.p, ow, T, xq_sc.p, oa_sc.p, out_a.p, g_stream);
            K::native_quantize_q8_1(da64.p, xq_sc.p, kAttnHeads * kAttnHeadDim, T, g_stream);
            attn_out_q8(ow, T, xq_sc.p, oa_sc.p, out_q8.p, g_stream);
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            dstest::check(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal), "attn_out_q8 cap beg");
            attn_out_q8(ow, T, xq_sc.p, oa_sc.p, out_g.p, g_stream);
            dstest::check(cudaStreamEndCapture(g_stream, &gr), "attn_out_q8 cap end");
            dstest::check(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "attn_out_q8 cap inst");
            dstest::check(cudaGraphLaunch(ge, g_stream), "attn_out_q8 cap run");
            K::native_mmvq_set_fast_wide(prev_fw);
            dstest::check(cudaStreamSynchronize(g_stream), "sync attn_out_q8");
            cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);
            const auto ha = out_a.down(), hq = out_q8.down(), hg = out_g.down();
            const bool eq = (ha == hq && ha == hg);
            std::printf("attn_out_q8 e2e q8_0 T=%2d (fast=%d): vs attn_out + graph %s\n", T, fw ? 1 : 0,
                        eq ? "bitwise" : "DIFF");
            v.expect(eq, "attn_out_q8 matches attn_out and graph replay bitwise");
        }
    }
}

}  // namespace

int main() {
    dstest::check(cudaStreamCreate(&g_stream), "stream");
    dstest::Verdict v;
    for (int type : {14, 13, 8, 46})
        for (int T : {1, 2, 3, 4, 6, 8}) run(type, T, true, v);
    run(46, 16, true, v);
    run_q80_fast_wide(v);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
