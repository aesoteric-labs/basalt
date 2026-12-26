// Sparse MQA parity: sparse_mqa against a double-precision CPU reference at the real geometry (64 heads x 512, up to
// 128 window rows and 512 selected rows, with the sink and the inverse RoPE), the packed cache rows bit for bit against
// fp32 rows of their values, and the token's independence of the call's width. Prints microbench lines.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "test_util.hpp"

#include <cuda_fp16.h>
#include <deque>
#include <stdexcept>

using namespace basalt::models::deepseek41;
using dstest::Dev;
using dstest::Round;

namespace {

struct Case {
    int T, n_sel, win_cap, n_comp;
    LatentType wt, ct;
    bool masked_ids;
    std::vector<int> win_n;
};

std::vector<double> reference(const Case& c, const std::vector<float>& q, const std::vector<float>& win,
                              const std::vector<float>& comp, const std::vector<int32_t>& sel,
                              const std::vector<int32_t>& limit, const std::vector<int32_t>& wstart,
                              const std::vector<float>& sinks, const std::vector<int32_t>& pos, const RopeTable& rope) {
    std::vector<double> out((size_t) c.T * 64 * 512);
    for (int t = 0; t < c.T; ++t) {
        std::vector<const float*> keys;
        for (int j = 0; j < c.win_n[t]; ++j) keys.push_back(&win[(size_t) ((wstart[t] + j) % c.win_cap) * 512]);
        for (int i = 0; i < c.n_sel; ++i) {
            const int id = sel[(size_t) t * c.n_sel + i];
            if (id >= 0 && id < limit[t]) keys.push_back(&comp[(size_t) id * 512]);
        }
        for (int h = 0; h < 64; ++h) {
            const float* qh = &q[((size_t) t * 64 + h) * 512];
            std::vector<double> s(keys.size());
            double m = sinks[h];
            for (size_t k = 0; k < keys.size(); ++k) {
                double d = 0;
                for (int e = 0; e < 512; ++e) d += (double) qh[e] * keys[k][e];
                s[k] = d * 0.044194174;
                m = std::max(m, s[k]);
            }
            double den = std::exp(sinks[h] - m);
            std::vector<double> o(512, 0.0);
            for (size_t k = 0; k < keys.size(); ++k) {
                const double w = std::exp(s[k] - m);
                den += w;
                for (int e = 0; e < 512; ++e) o[e] += w * keys[k][e];
            }
            for (int e = 0; e < 512; ++e) o[e] /= den;
            for (int i = 0; i < 32; ++i) {   // inverse RoPE
                const double ang = (double) ((float) pos[t] * rope.step[i]);
                const double cs = std::cos(ang) * rope.mscale, sn = -std::sin(ang) * rope.mscale;
                const double x0 = o[448 + 2 * i], x1 = o[449 + 2 * i];
                o[448 + 2 * i] = x0 * cs - x1 * sn;
                o[449 + 2 * i] = x0 * sn + x1 * cs;
            }
            std::copy(o.begin(), o.end(), out.begin() + ((size_t) t * 64 + h) * 512);
        }
    }
    return out;
}

// The device rows of `type` for values v[rows][512]; v becomes the values the rows hold.
std::vector<uint8_t> device_rows(std::vector<float>& v, LatentType type) {
    const size_t n = v.size() / 512;
    std::vector<uint8_t> b;
    if (type == LatentType::F32) {
        b.resize(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
    } else if (type == LatentType::F16) {
        b.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            const __half h = __float2half(v[i]);
            v[i] = __half2float(h);
            std::memcpy(&b[2 * i], &h, 2);
        }
    } else {
        const Round k = type == LatentType::Fp8 ? Round::Fp8Pow2 : Round::Fp4E4m3;
        const int rb = type == LatentType::Fp8 ? kWinRowBytes : kCompRowBytes;
        for (size_t r = 0; r < n; ++r) {
            const auto row = dstest::ref_pack(&v[r * 512], 512, k, rb);
            const auto x = dstest::ref_unpack(row.data(), 512, k);
            std::copy(x.begin(), x.end(), v.begin() + (ptrdiff_t) (r * 512));
            b.insert(b.end(), row.begin(), row.end());
        }
    }
    return b;
}

struct Result {
    double max_abs, rms_rel;
    bool token_independent;
};

Result run(const Case& c, uint32_t seed, bool bench, const char* name) {
    auto q = dstest::randn((size_t) c.T * 64 * 512, seed, 0.6f);
    auto win = dstest::randn((size_t) c.win_cap * 512, seed + 1, 1.0f);
    auto comp = dstest::randn((size_t) c.n_comp * 512, seed + 2, 1.0f);
    auto sinks = dstest::randn(64, seed + 3, 1.0f);
    const auto wrows = device_rows(win, c.wt), crows = device_rows(comp, c.ct);
    std::mt19937 g(seed + 4);
    std::vector<int32_t> sel((size_t) c.T * std::max(c.n_sel, 1)), limit(c.T), wstart(c.T), pos(c.T), wn(c.win_n);
    for (int t = 0; t < c.T; ++t) {
        limit[t] = c.masked_ids ? c.n_comp * 3 / 4 : c.n_comp;
        wstart[t] = (int) (g() % 1000);
        pos[t] = 3000 + (int) (g() % 50000);
        for (int i = 0; i < c.n_sel; ++i) {
            int id = (int) (g() % c.n_comp);
            if (c.masked_ids && g() % 7 == 0) id = -1;
            sel[(size_t) t * c.n_sel + i] = id;
        }
    }
    const RopeTable rope = rope_table_compressed();
    const auto ref = reference(c, q, win, comp, sel, limit, wstart, sinks, pos, rope);

    Dev<uint8_t> wdev(wrows), cdev(crows), wf((size_t) win.size() * 4), cf((size_t) comp.size() * 4);
    dstest::check(basalt::core::device_copy(wf.p, win.data(), win.size() * 4, cudaMemcpyHostToDevice), "up");
    dstest::check(basalt::core::device_copy(cf.p, comp.data(), comp.size() * 4, cudaMemcpyHostToDevice), "up");
    Dev<float> dq(q), dsink(sinks), dout((size_t) c.T * 64 * 512), dws(sparse_mqa_workspace_floats(c.T, c.n_sel));
    Dev<int32_t> dsel(sel), dlim(limit), dws0(wstart), dwn(wn), dpos(pos);

    MqaArgs a;
    a.n_tokens = c.T; a.q = dq.p; a.win = wdev.p; a.win_type = c.wt; a.win_cap = c.win_cap;
    a.win_start = dws0.p; a.win_n = dwn.p; a.comp = cdev.p; a.comp_type = c.ct;
    a.sel = c.n_sel ? dsel.p : nullptr; a.n_sel = c.n_sel; a.comp_limit = dlim.p; a.sinks = dsink.p;
    a.pos = dpos.p; a.rope = rope; a.out = dout.p;
    cudaStream_t s;
    cudaStreamCreate(&s);
    sparse_mqa(a, dws.p, s);
    dstest::check(cudaStreamSynchronize(s), "run");
    const auto got = dout.down();
    const auto e = dstest::compare(got, ref, 1e-2);
    const bool tc_path = (c.wt == LatentType::Fp8 && (c.n_sel == 0 || c.ct == LatentType::Fp4)) ||
                         (c.wt == LatentType::F16 && (c.n_sel == 0 || c.ct == LatentType::F16));
    // the same values as fp32 rows give the same bits on the exact FP32 path
    bool same_f32 = true;
    if (!tc_path && (c.wt != LatentType::F32 || c.ct != LatentType::F32)) {
        MqaArgs b = a;
        b.win = wf.p; b.win_type = LatentType::F32; b.comp = cf.p; b.comp_type = LatentType::F32;
        Dev<float> o2((size_t) c.T * 64 * 512);
        b.out = o2.p;
        sparse_mqa(b, dws.p, s);
        dstest::check(cudaStreamSynchronize(s), "f32 rows");
        const auto v2 = o2.down();
        same_f32 = std::memcmp(v2.data(), got.data(), got.size() * 4) == 0;
    }

    // token t alone must match its slice inside the batch (bitwise on exact FP32, < 5e-4 rms_rel on dynamic split-K TC)
    bool same = true;
    for (int t = 0; t < c.T && same; ++t) {
        MqaArgs b = a;
        b.n_tokens = 1; b.q = dq.p + (size_t) t * 64 * 512; b.win_start = dws0.p + t; b.win_n = dwn.p + t;
        b.sel = c.n_sel ? dsel.p + (size_t) t * c.n_sel : nullptr; b.comp_limit = dlim.p + t; b.pos = dpos.p + t;
        Dev<float> o1(64 * 512);
        b.out = o1.p;
        sparse_mqa(b, dws.p, s);
        dstest::check(cudaStreamSynchronize(s), "run1");
        const auto v = o1.down();
        if (!tc_path) {
            same = std::memcmp(v.data(), got.data() + (size_t) t * 64 * 512, v.size() * sizeof(float)) == 0;
        } else {
            std::vector<float> slice(got.begin() + (ptrdiff_t) ((size_t) t * 64 * 512),
                                     got.begin() + (ptrdiff_t) ((size_t) (t + 1) * 64 * 512));
            const auto diff = dstest::compare(v, slice, 1e-2);
            same = std::isfinite(diff.rms_rel) && diff.rms_rel < 5e-4;
        }
    }
    bool all_finite = true;
    for (float f : got) {
        if (!std::isfinite(f)) { all_finite = false; break; }
    }
    if (bench) {
        const double us = dstest::bench_us([&] { sparse_mqa(a, dws.p, nullptr); });
        const auto row_bytes = [](LatentType t) {
            return t == LatentType::F32 ? 2048.0 : t == LatentType::F16 ? 1024.0 : t == LatentType::Fp8 ? kWinRowBytes : kCompRowBytes;
        };
        dstest::bench_line(name, us, ((double) c.win_n[0] * row_bytes(c.wt) + (double) c.n_sel * row_bytes(c.ct)) * c.T +
                                         (double) c.T * 64 * 512 * 8);
    }
    uint64_t hash = 1469598103934665603ull;   // FNV-1a of the output bits: equal across kernel versions = bitwise
    for (float f : got) { uint32_t u; std::memcpy(&u, &f, 4); hash = (hash ^ u) * 1099511628211ull; }
    std::printf("%-26s T=%d sel=%3d win=%3d  max_abs %.2e  rms_rel %.2e  token-independent %s  = fp32 rows %s  bits %016llx\n",
                name, c.T, c.n_sel, c.win_n[0], e.max_abs, e.rms_rel, same ? "yes" : "NO",
                tc_path ? "tc" : (same_f32 ? "yes" : "NO"), (unsigned long long) hash);
    cudaStreamDestroy(s);
    return {e.max_abs, e.rms_rel, all_finite && std::isfinite(e.rms_rel) && same && same_f32};
}

}  // namespace

int main() {
    dstest::Verdict v;
    struct Row { const char* name; Case c; };
    std::vector<Row> rows = {
        {"full f32 T1", {1, 512, 130, 3000, LatentType::F32, LatentType::F32, true, {128}}},
        {"full f32 T4", {4, 512, 130, 3000, LatentType::F32, LatentType::F32, true, {128, 100, 128, 7}}},
        {"full fp8/fp4 T3", {3, 512, 136, 4096, LatentType::Fp8, LatentType::Fp4, true, {128, 128, 64}}},
        {"full fp8/fp4 T8", {8, 512, 136, 4096, LatentType::Fp8, LatentType::Fp4, true, {128, 128, 64, 1, 128, 100, 9, 128}}},
        {"window only fp8 T2", {2, 0, 136, 10, LatentType::Fp8, LatentType::Fp4, false, {128, 33}}},
        {"full fp16 T3", {3, 512, 136, 4096, LatentType::F16, LatentType::F16, true, {128, 128, 64}}},
        {"window only fp16 T2", {2, 0, 136, 10, LatentType::F16, LatentType::F16, false, {128, 33}}},
        {"small wcap wrap fp8 T2", {2, 64, 37, 256, LatentType::Fp8, LatentType::Fp4, true, {128, 85}}},
        {"drafter f16/f32 T4", {4, 4, 136, 300, LatentType::F16, LatentType::F32, false, {128, 128, 2, 77}}},
        {"short sel f32 T2", {2, 200, 128, 300, LatentType::F32, LatentType::F32, false, {128, 20}}},
        {"window only T4", {4, 0, 128, 10, LatentType::F32, LatentType::F32, false, {128, 5, 77, 1}}},
        {"nothing visible T2", {2, 64, 128, 100, LatentType::F32, LatentType::F32, false, {0, 3}}},
    };
    for (auto& r : rows) {
        if (std::string(r.name) == "nothing visible T2") {
            r.c.masked_ids = true;
        }
        const bool tc_path = (r.c.wt == LatentType::Fp8 && (r.c.n_sel == 0 || r.c.ct == LatentType::Fp4)) ||
                             (r.c.wt == LatentType::F16 && (r.c.n_sel == 0 || r.c.ct == LatentType::F16));
        const auto res = run(r.c, 100 + (uint32_t) (&r - &rows[0]), false, r.name);
        v.expect(std::isfinite(res.rms_rel) && res.rms_rel < (tc_path ? 5e-4 : 2e-6), r.name);
        v.expect(res.token_independent, "token independence, packed rows equal fp32 rows");
    }
    run(rows[0].c, 7, true, "mqa T1 sel512 win128 f32");
    run(rows[1].c, 8, true, "mqa T4 sel512 win128 f32");
    Case h = rows[2].c; h.T = 1; h.win_n = {128};
    run(h, 9, true, "mqa T1 sel512 win128 fp8/fp4");
    h.T = 4; h.win_n = {128, 128, 128, 128};
    run(h, 10, true, "mqa T4 sel512 win128 fp8/fp4");
    h.T = 6; h.win_n = std::vector<int>(6, 128);
    run(h, 11, true, "mqa T6 sel512 win128 fp8/fp4");
    h.T = 8; h.win_n = std::vector<int>(8, 128);
    run(h, 12, true, "mqa T8 sel512 win128 fp8/fp4");
    // RoPE: forward then inverse restores the rows; forward against the CPU rotation
    {
        const RopeTable rope = rope_table_compressed();
        const int n = 4 * 64;
        auto x = dstest::randn((size_t) n * 512, 5);
        std::vector<int32_t> pos = {0, 17, 4000, 70000};
        Dev<float> dx(x);
        Dev<int32_t> dp(pos);
        cudaStream_t s; cudaStreamCreate(&s);
        rope_rows(dx.p, n, 512, 64, dp.p, rope, false, s);
        cudaStreamSynchronize(s);
        const auto fw = dx.down();
        std::vector<double> ref(x.begin(), x.end());
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < 32; ++i) {
                const double ang = (double) ((float) pos[r / 64] * rope.step[i]);
                const double c = std::cos(ang) * rope.mscale, sn = std::sin(ang) * rope.mscale;
                const double x0 = x[(size_t) r * 512 + 448 + 2 * i], x1 = x[(size_t) r * 512 + 449 + 2 * i];
                ref[(size_t) r * 512 + 448 + 2 * i] = x0 * c - x1 * sn;
                ref[(size_t) r * 512 + 449 + 2 * i] = x0 * sn + x1 * c;
            }
        const auto e = dstest::compare(fw, ref, 1e-3);
        rope_rows(dx.p, n, 512, 64, dp.p, rope, true, s);
        cudaStreamSynchronize(s);
        const auto back = dx.down();
        const auto e2 = dstest::compare(back, x, 1e-3);
        std::printf("rope fwd max_abs %.2e, fwd+inverse max_abs %.2e\n", e.max_abs, e2.max_abs);
        v.expect(e.max_abs < 1e-5 && e2.max_abs < 1e-5, "rope");
        const RopeTable w = rope_table_window();
        std::printf("rope steps: window[0]=%g [31]=%g, compressed[0]=%g [31]=%g mscale %g\n", w.step[0], w.step[31],
                    rope.step[0], rope.step[31], rope.mscale);
    }
    // Ragged multi-segment batch: sparse_mqa_batch (ws8 vs ws32 bitwise, within TC tolerance of per-segment sparse_mqa)
    {
        constexpr int kSegs = 8;
        const int nr[kSegs] = {1, 6, 3, 8, 2, 5, 4, 7};
        int row0[kSegs], R = 0;
        for (int i = 0; i < kSegs; ++i) { row0[i] = R; R += nr[i]; }
        constexpr int kSel = 512, kComp = 700;
        const RopeTable rope = rope_table_compressed();
        auto q = dstest::randn((size_t) R * kAttnHeads * kAttnHeadDim, 91);
        auto sinks = dstest::randn(kAttnHeads, 92, 2.f);
        std::vector<int32_t> sel((size_t) R * kSel), qpos(R);
        std::mt19937 rng(93);
        std::deque<Dev<uint8_t>> dwin, dcomp;
        std::deque<Dev<int32_t>> ddpos;
        for (int i = 0; i < kSegs; ++i) {
            auto w_raw = dstest::randn((size_t) kWindowSlots * kAttnHeadDim, 100u + (uint32_t) i);
            auto c_raw = dstest::randn((size_t) kComp * kAttnHeadDim, 200u + (uint32_t) i);
            dwin.emplace_back(device_rows(w_raw, LatentType::Fp8));
            dcomp.emplace_back(device_rows(c_raw, LatentType::Fp4));
            std::vector<int32_t> dp(4 * kMaxT, 0);
            const int base_pos = 150 + i * 73;
            for (int t = 0; t < nr[i]; ++t) {
                dp[t] = base_pos + t;
                dp[kMaxT + t] = std::max(0, dp[t] - (kAttnWindow - 1));
                dp[2 * kMaxT + t] = dp[t] - dp[kMaxT + t] + 1;
                dp[3 * kMaxT + t] = std::min(kComp, (dp[t] + 1) / 2);
                qpos[row0[i] + t] = dp[t];
                for (int j = 0; j < kSel; ++j)
                    sel[(size_t) (row0[i] + t) * kSel + j] = (j % 17 == 0) ? -1 : (int32_t) (rng() % (kComp + 20));
            }
            ddpos.emplace_back(dp);
        }
        Dev<float> dq(q), dsinks(sinks), out_ref((size_t) R * kAttnHeads * kAttnHeadDim),
            out_b8((size_t) R * kAttnHeads * kAttnHeadDim), out_b32((size_t) R * kAttnHeads * kAttnHeadDim);
        Dev<int32_t> dsel(sel), dqpos(qpos);
        Dev<float> ws8(sparse_mqa_workspace_floats(kMaxT, kSel)), ws32(sparse_mqa_workspace_floats(32, kSel));
        for (int i = 0; i < kSegs; ++i) {
            MqaArgs a;
            a.n_tokens = nr[i];
            a.q = dq.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
            a.win = dwin[i].p; a.win_type = LatentType::Fp8; a.win_cap = kWindowSlots;
            a.win_start = ddpos[i].p + kMaxT; a.win_n = ddpos[i].p + 2 * kMaxT;
            a.comp = dcomp[i].p; a.comp_type = LatentType::Fp4;
            a.sel = dsel.p + (size_t) row0[i] * kSel; a.n_sel = kSel; a.comp_limit = ddpos[i].p + 3 * kMaxT;
            a.sinks = dsinks.p; a.pos = ddpos[i].p; a.rope = rope;
            a.out = out_ref.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
            sparse_mqa(a, ws8.p, nullptr);
        }
        MqaBatchArgs ba;
        ba.n_rows = R; ba.n_segs = kSegs; ba.pos_stride = kMaxT; ba.win_cap = kWindowSlots;
        ba.win_type = LatentType::Fp8; ba.comp_type = LatentType::Fp4; ba.n_sel = kSel;
        ba.q = dq.p; ba.sel = dsel.p; ba.sinks = dsinks.p; ba.qpos = dqpos.p; ba.rope = rope;
        for (int i = 0; i < kSegs; ++i) {
            ba.seg[i] = {dwin[i].p, dcomp[i].p, ddpos[i].p};
            for (int t = 0; t < nr[i]; ++t) { ba.row_seg[row0[i] + t] = (uint8_t) i; ba.row_local[row0[i] + t] = (uint8_t) t; }
        }
        ba.out = out_b8.p;
        sparse_mqa_batch(ba, kMaxT, ws8.p, nullptr);
        ba.out = out_b32.p;
        sparse_mqa_batch(ba, 32, ws32.p, nullptr);
        cudaDeviceSynchronize();
        const auto r_ref = out_ref.down(), r_b8 = out_b8.down(), r_b32 = out_b32.down();
        const bool eq_ws = std::memcmp(r_b8.data(), r_b32.data(), r_b8.size() * sizeof(float)) == 0;
        const auto e8 = dstest::compare(r_b8, r_ref, 1e-2);
        const auto e32 = dstest::compare(r_b32, r_ref, 1e-2);
        std::printf("ragged batch 8 segs R=%d fp8/fp4: ws8 vs ws32=%s  vs per-seg rms_rel=%.2e/%.2e\n",
                    R, eq_ws ? "bitwise" : "DIFF", e8.rms_rel, e32.rms_rel);
        v.expect(eq_ws && std::isfinite(e8.rms_rel) && e8.rms_rel < 5e-4 &&
                 std::isfinite(e32.rms_rel) && e32.rms_rel < 5e-4, "ragged sparse_mqa_batch parity");

        const double bytes = (double) R * (kAttnWindow * kWinRowBytes + kSel * kCompRowBytes + 2 * kAttnHeads * kAttnHeadDim * 4);
        dstest::bench_line("mqa 8-seg seq R=36 fp8/fp4", dstest::bench_us([&] {
            for (int i = 0; i < kSegs; ++i) {
                MqaArgs a;
                a.n_tokens = nr[i];
                a.q = dq.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
                a.win = dwin[i].p; a.win_type = LatentType::Fp8; a.win_cap = kWindowSlots;
                a.win_start = ddpos[i].p + kMaxT; a.win_n = ddpos[i].p + 2 * kMaxT;
                a.comp = dcomp[i].p; a.comp_type = LatentType::Fp4;
                a.sel = dsel.p + (size_t) row0[i] * kSel; a.n_sel = kSel; a.comp_limit = ddpos[i].p + 3 * kMaxT;
                a.sinks = dsinks.p; a.pos = ddpos[i].p; a.rope = rope;
                a.out = out_ref.p + (size_t) row0[i] * kAttnHeads * kAttnHeadDim;
                sparse_mqa(a, ws8.p, nullptr);
            }
        }, 100), bytes);
        dstest::bench_line("mqa 8-seg batch ws8 R=36 fp8/fp4", dstest::bench_us([&] {
            ba.out = out_b8.p;
            sparse_mqa_batch(ba, kMaxT, ws8.p, nullptr);
        }, 100), bytes);
        dstest::bench_line("mqa 8-seg batch ws32 R=36 fp8/fp4", dstest::bench_us([&] {
            ba.out = out_b32.p;
            sparse_mqa_batch(ba, 32, ws32.p, nullptr);
        }, 100), bytes);
        {
            std::vector<const void*> h_sw(kSegs), h_sc(kSegs);
            std::vector<const int32_t*> h_sd(kSegs);
            std::vector<uint8_t> h_rs(R), h_rl(R);
            for (int i = 0; i < kSegs; ++i) {
                h_sw[i] = dwin[i].p;
                h_sc[i] = dcomp[i].p;
                h_sd[i] = ddpos[i].p;
            }
            for (int r = 0; r < R; ++r) { h_rs[r] = ba.row_seg[r]; h_rl[r] = ba.row_local[r]; }
            Dev<const void*> d_sw(h_sw), d_sc(h_sc);
            Dev<const int32_t*> d_sd(h_sd);
            Dev<uint8_t> d_rs(h_rs), d_rl(h_rl);
            Dev<float> out_dev((size_t) R * kAttnHeads * kAttnHeadDim);
            MqaBatchDevArgs da{};
            da.n_rows = R; da.pos_stride = kMaxT; da.dpos_layer_offset = 0; da.win_cap = kWindowSlots;
            da.win_type = LatentType::Fp8; da.comp_type = LatentType::Fp4; da.n_sel = kSel;
            da.q = dq.p; da.sel = dsel.p; da.sinks = dsinks.p; da.qpos = dqpos.p; da.rope = rope;
            da.out = out_dev.p; da.seg_win = d_sw.p; da.seg_comp = d_sc.p; da.seg_dpos = d_sd.p;
            da.row_seg = d_rs.p; da.row_local = d_rl.p;
            sparse_mqa_batch_dev(da, 32, ws32.p, nullptr);
            cudaDeviceSynchronize();
            const auto r_dev = out_dev.down();
            v.expect(std::memcmp(r_dev.data(), r_b32.data(), r_b32.size() * sizeof(float)) == 0,
                     "ragged sparse_mqa_batch_dev == sparse_mqa_batch bitwise R=36");
            dstest::bench_line("mqa 8-seg dev   ws32 R=36 fp8/fp4", dstest::bench_us([&] {
                sparse_mqa_batch_dev(da, 32, ws32.p, nullptr);
            }, 100), bytes);
        }

        // R=32 and R=48 ragged 8-seg batch: ws8 vs ws32 bitwise parity and latency
        for (int Rtest : {32, 48}) {
            const int per_seg = Rtest / kSegs;   // 4 for R=32, 6 for R=48
            auto qt = dstest::randn((size_t) Rtest * kAttnHeads * kAttnHeadDim, 300u + (uint32_t) Rtest);
            std::vector<int32_t> selt((size_t) Rtest * kSel), qpost(Rtest);
            std::deque<Dev<int32_t>> ddpost;
            for (int i = 0; i < kSegs; ++i) {
                std::vector<int32_t> dp(4 * kMaxT, 0);
                const int base_pos = 150 + i * 73;
                for (int t = 0; t < per_seg; ++t) {
                    dp[t] = base_pos + t;
                    dp[kMaxT + t] = std::max(0, dp[t] - (kAttnWindow - 1));
                    dp[2 * kMaxT + t] = dp[t] - dp[kMaxT + t] + 1;
                    dp[3 * kMaxT + t] = std::min(kComp, (dp[t] + 1) / 2);
                    qpost[i * per_seg + t] = dp[t];
                    for (int j = 0; j < kSel; ++j)
                        selt[(size_t) (i * per_seg + t) * kSel + j] = (j % 17 == 0) ? -1 : (int32_t) (rng() % (kComp + 20));
                }
                ddpost.emplace_back(dp);
            }
            Dev<float> dqt(qt), o8((size_t) Rtest * kAttnHeads * kAttnHeadDim), o32((size_t) Rtest * kAttnHeads * kAttnHeadDim);
            Dev<int32_t> dselt(selt), dqpost(qpost);
            MqaBatchArgs bat;
            bat.n_rows = Rtest; bat.n_segs = kSegs; bat.pos_stride = kMaxT; bat.win_cap = kWindowSlots;
            bat.win_type = LatentType::Fp8; bat.comp_type = LatentType::Fp4; bat.n_sel = kSel;
            bat.q = dqt.p; bat.sel = dselt.p; bat.sinks = dsinks.p; bat.qpos = dqpost.p; bat.rope = rope;
            for (int i = 0; i < kSegs; ++i) {
                bat.seg[i] = {dwin[i].p, dcomp[i].p, ddpost[i].p};
                for (int t = 0; t < per_seg; ++t) { bat.row_seg[i * per_seg + t] = (uint8_t) i; bat.row_local[i * per_seg + t] = (uint8_t) t; }
            }
            bat.out = o8.p;  sparse_mqa_batch(bat, kMaxT, ws8.p, nullptr);
            bat.out = o32.p; sparse_mqa_batch(bat, 32, ws32.p, nullptr);
            cudaDeviceSynchronize();
            const auto h8 = o8.down(), h32 = o32.down();
            const bool eq = std::memcmp(h8.data(), h32.data(), h8.size() * sizeof(float)) == 0;
            v.expect(eq, "ragged sparse_mqa_batch ws8 vs ws32 bitwise parity");
            const double bbytes = (double) Rtest * (kAttnWindow * kWinRowBytes + kSel * kCompRowBytes + 2 * kAttnHeads * kAttnHeadDim * 4);
            char lbl8[64], lbl32[64];
            std::snprintf(lbl8, sizeof lbl8, "mqa 8-seg batch ws8  R=%d fp8/fp4", Rtest);
            std::snprintf(lbl32, sizeof lbl32, "mqa 8-seg batch ws32 R=%d fp8/fp4", Rtest);
            dstest::bench_line(lbl8, dstest::bench_us([&] { bat.out = o8.p; sparse_mqa_batch(bat, kMaxT, ws8.p, nullptr); }, 60), bbytes);
            dstest::bench_line(lbl32, dstest::bench_us([&] { bat.out = o32.p; sparse_mqa_batch(bat, 32, ws32.p, nullptr); }, 60), bbytes);
        }
    }
    // Single-pass vs split-K matrix across R = {1, 5, 10, 16, 20, 30, 64}, both fp8/fp4 and fp16,
    // both window-only (L0..1, n_sel=0) and sparse (L2..39, n_sel=512), 400K positions, plus CUDA graph capture.
    {
        struct SweepCfg { int R, n_segs; };
        const SweepCfg cfgs[] = {{1, 1}, {5, 1}, {10, 2}, {16, 4}, {20, 4}, {30, 6}, {64, 8}};
        constexpr int kComp = 600, kSel = 512;
        Dev<float> ws8(sparse_mqa_workspace_floats(kMaxT, kSel)), ws32(sparse_mqa_workspace_floats(32, kSel));
        auto sinks = dstest::randn(kAttnHeads, 701, 1.5f);
        Dev<float> dsinks(sinks);
        cudaStream_t gs;
        dstest::check(cudaStreamCreate(&gs), "graph stream");

        for (bool fp16 : {false, true}) {
            const LatentType wt = fp16 ? LatentType::F16 : LatentType::Fp8;
            const LatentType ct = fp16 ? LatentType::F16 : LatentType::Fp4;
            for (bool sparse : {false, true}) {
                const int n_sel = sparse ? kSel : 0;
                const RopeTable rope = sparse ? rope_table_compressed() : rope_table_window();
                for (const SweepCfg& cfg : cfgs) {
                    const int R = cfg.R, n_segs = cfg.n_segs;
                    const int per_seg = R / n_segs;
                    const uint32_t seed = 800u + (uint32_t) R * 7u + (fp16 ? 1000u : 0u) + (sparse ? 2000u : 0u);
                    std::mt19937 rng(seed);
                    auto q = dstest::randn((size_t) R * kAttnHeads * kAttnHeadDim, seed + 1, 0.6f);
                    std::vector<int32_t> sel((size_t) R * std::max(n_sel, 1), -1), qpos(R);
                    std::deque<Dev<uint8_t>> dwin, dcomp;
                    std::deque<Dev<int32_t>> ddpos;
                    std::vector<std::vector<float>> hwin, hcomp;
                    std::vector<std::vector<int32_t>> hdp;

                    for (int s = 0; s < n_segs; ++s) {
                        auto w_raw = dstest::randn((size_t) kWindowSlots * kAttnHeadDim, seed + 10u + (uint32_t) s);
                        auto c_raw = dstest::randn((size_t) kComp * kAttnHeadDim, seed + 50u + (uint32_t) s);
                        dwin.emplace_back(device_rows(w_raw, wt));
                        dcomp.emplace_back(device_rows(c_raw, ct));
                        hwin.push_back(std::move(w_raw));
                        hcomp.push_back(std::move(c_raw));
                        std::vector<int32_t> dp(4 * kMaxT, 0);
                        const int base_pos = 395000 + s * 137;
                        for (int t = 0; t < per_seg; ++t) {
                            const int r = s * per_seg + t;
                            // Exercise all-empty and win_n==0 + tail-only-selected rows at split-K (R=5,30) and R=64.
                            const bool special_width = (R == 5 || R == 30 || R == 64);
                            const bool empty_row = special_width && (r == R - 1);
                            const bool tail_sel_row = special_width && (r == R / 2);
                            dp[t] = base_pos + t;
                            dp[kMaxT + t] = std::max(0, dp[t] - (kAttnWindow - 1));
                            dp[2 * kMaxT + t] = (empty_row || tail_sel_row) ? 0 : (t == 0 && s == 1 ? 33 : kAttnWindow);
                            dp[3 * kMaxT + t] = empty_row ? 0 : (kComp * 3 / 4);
                            qpos[r] = dp[t];
                            for (int j = 0; j < n_sel; ++j) {
                                if (tail_sel_row && j < n_sel - 16) sel[(size_t) r * n_sel + j] = -1;
                                else sel[(size_t) r * n_sel + j] = (j % 13 == 0) ? -1 : (int32_t) (rng() % kComp);
                            }
                        }
                        ddpos.emplace_back(dp);
                        hdp.push_back(std::move(dp));
                    }

                    Dev<float> dq(q), o8((size_t) R * kAttnHeads * kAttnHeadDim),
                        o32((size_t) R * kAttnHeads * kAttnHeadDim), odev8((size_t) R * kAttnHeads * kAttnHeadDim),
                        odev32((size_t) R * kAttnHeads * kAttnHeadDim), ograph((size_t) R * kAttnHeads * kAttnHeadDim);
                    Dev<int32_t> dsel(sel), dqpos(qpos);
                    MqaBatchArgs ba{};
                    ba.n_rows = R; ba.n_segs = n_segs; ba.pos_stride = kMaxT; ba.win_cap = kWindowSlots;
                    ba.win_type = wt; ba.comp_type = ct; ba.n_sel = n_sel;
                    ba.q = dq.p; ba.sel = sparse ? dsel.p : nullptr; ba.sinks = dsinks.p; ba.qpos = dqpos.p; ba.rope = rope;
                    std::vector<const void*> h_sw(n_segs), h_sc(n_segs);
                    std::vector<const int32_t*> h_sd(n_segs);
                    std::vector<uint8_t> h_rs(R), h_rl(R);
                    constexpr int kDposPad = 4 * kMaxT;
                    std::deque<Dev<int32_t>> ddpos_pad;
                    for (int s = 0; s < n_segs; ++s) {
                        ba.seg[s] = {dwin[s].p, sparse ? dcomp[s].p : nullptr, ddpos[s].p};
                        std::vector<int32_t> padded((size_t) kDposPad + hdp[s].size(), 0);
                        std::copy(hdp[s].begin(), hdp[s].end(), padded.begin() + kDposPad);
                        ddpos_pad.emplace_back(padded);
                        h_sw[s] = dwin[s].p;
                        h_sc[s] = sparse ? dcomp[s].p : nullptr;
                        h_sd[s] = ddpos_pad.back().p;
                        for (int t = 0; t < per_seg; ++t) {
                            ba.row_seg[s * per_seg + t] = (uint8_t) s;
                            ba.row_local[s * per_seg + t] = (uint8_t) t;
                            h_rs[s * per_seg + t] = (uint8_t) s;
                            h_rl[s * per_seg + t] = (uint8_t) t;
                        }
                    }
                    Dev<const void*> d_sw(h_sw), d_sc(h_sc);
                    Dev<const int32_t*> d_sd(h_sd);
                    Dev<uint8_t> d_rs(h_rs), d_rl(h_rl);
                    MqaBatchDevArgs da{};
                    da.n_rows = R; da.pos_stride = kMaxT; da.dpos_layer_offset = kDposPad; da.win_cap = kWindowSlots;
                    da.win_type = wt; da.comp_type = ct; da.n_sel = n_sel;
                    da.q = dq.p; da.sel = sparse ? dsel.p : nullptr; da.sinks = dsinks.p; da.qpos = dqpos.p; da.rope = rope;
                    da.seg_win = d_sw.p; da.seg_comp = sparse ? d_sc.p : nullptr; da.seg_dpos = d_sd.p;
                    da.row_seg = d_rs.p; da.row_local = d_rl.p;

                    ba.out = o8.p;    sparse_mqa_batch(ba, kMaxT, ws8.p, gs);
                    ba.out = o32.p;   sparse_mqa_batch(ba, 32, ws32.p, gs);
                    da.out = odev8.p; sparse_mqa_batch_dev(da, kMaxT, ws8.p, gs);
                    da.out = odev32.p; sparse_mqa_batch_dev(da, 32, ws32.p, gs);
                    dstest::check(cudaStreamSynchronize(gs), "sweep sync");
                    const auto h8 = o8.down(), h32 = o32.down(), hd8 = odev8.down(), hd32 = odev32.down();
                    const bool ws_eq = std::memcmp(h8.data(), h32.data(), h8.size() * sizeof(float)) == 0 &&
                                       std::memcmp(hd8.data(), h32.data(), h32.size() * sizeof(float)) == 0 &&
                                       std::memcmp(hd32.data(), h32.data(), h32.size() * sizeof(float)) == 0;

                    // Verify finite outputs across the full buffer and representative rows against FP64 CPU reference.
                    bool ref_ok = true;
                    for (float f : h32) {
                        if (!std::isfinite(f)) { ref_ok = false; break; }
                    }
                    double worst_rms = 0.0;
                    const int check_rows[] = {0, R / 2, R - 1};
                    for (int cr : check_rows) {
                        const int s = ba.row_seg[cr], t = ba.row_local[cr];
                        Case c1{1, n_sel, kWindowSlots, kComp, wt, ct, false, {hdp[s][2 * kMaxT + t]}};
                        std::vector<float> q1(q.begin() + (ptrdiff_t) ((size_t) cr * kAttnHeads * kAttnHeadDim),
                                              q.begin() + (ptrdiff_t) ((size_t) (cr + 1) * kAttnHeads * kAttnHeadDim));
                        std::vector<int32_t> sel1(std::max(n_sel, 1), -1);
                        if (n_sel > 0) std::copy_n(&sel[(size_t) cr * n_sel], n_sel, sel1.begin());
                        std::vector<int32_t> lim1{hdp[s][3 * kMaxT + t]}, ws1{hdp[s][kMaxT + t]}, pos1{qpos[cr]};
                        const auto ref1 = reference(c1, q1, hwin[s], hcomp[s], sel1, lim1, ws1, sinks, pos1, rope);
                        std::vector<float> got1(h32.begin() + (ptrdiff_t) ((size_t) cr * kAttnHeads * kAttnHeadDim),
                                                h32.begin() + (ptrdiff_t) ((size_t) (cr + 1) * kAttnHeads * kAttnHeadDim));
                        const auto er = dstest::compare(got1, ref1, 1e-2);
                        ref_ok = ref_ok && std::isfinite(er.rms_rel) && er.rms_rel < 5e-4;
                        if (std::isfinite(er.rms_rel)) worst_rms = std::max(worst_rms, er.rms_rel);
                    }

                    // CUDA Graph capture & replay bitwise parity on key widths (R=5, 30, 64; split-K vs fused
                    // depends on sm_count, e.g. sparse R=64 is fused on <=170-SM GPUs and 2-split on >=171-SM GPUs).
                    bool graph_eq = true;
                    if (R == 5 || R == 30 || R == 64) {
                        da.out = ograph.p;
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t exec = nullptr;
                        dstest::check(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal), "cap begin");
                        sparse_mqa_batch_dev(da, 32, ws32.p, gs);
                        dstest::check(cudaStreamEndCapture(gs, &graph), "cap end");
                        dstest::check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cap inst");
                        dstest::check(cudaGraphLaunch(exec, gs), "cap launch");
                        dstest::check(cudaStreamSynchronize(gs), "cap sync");
                        const auto hg = ograph.down();
                        graph_eq = std::memcmp(h32.data(), hg.data(), h32.size() * sizeof(float)) == 0;
                        cudaGraphExecDestroy(exec);
                        cudaGraphDestroy(graph);
                    }
                    // Multi-tile (ws_cap=1 -> eff_cap < R, r0 > 0) + device-table mutation replay at R=10 sparse fp8/fp4
                    if (!fp16 && sparse && R == 10) {
                        Dev<float> ws1(sparse_mqa_workspace_floats(1, n_sel));
                        Dev<float> ob1((size_t) R * kAttnHeads * kAttnHeadDim), od1((size_t) R * kAttnHeads * kAttnHeadDim);
                        ba.out = ob1.p; sparse_mqa_batch(ba, 1, ws1.p, gs);
                        da.out = od1.p; sparse_mqa_batch_dev(da, 1, ws1.p, gs);
                        dstest::check(cudaStreamSynchronize(gs), "ws1 sync");
                        const auto hb1 = ob1.down(), hd1 = od1.down();
                        bool mt_ok = std::memcmp(hb1.data(), h32.data(), h32.size() * sizeof(float)) == 0 &&
                                     std::memcmp(hd1.data(), h32.data(), h32.size() * sizeof(float)) == 0;
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t exec = nullptr;
                        da.out = ograph.p;
                        dstest::check(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal), "mt cap begin");
                        sparse_mqa_batch_dev(da, 1, ws1.p, gs);
                        dstest::check(cudaStreamEndCapture(gs, &graph), "mt cap end");
                        dstest::check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "mt cap inst");
                        dstest::check(cudaGraphLaunch(exec, gs), "mt cap launch 1");
                        dstest::check(cudaStreamSynchronize(gs), "mt cap sync 1");
                        auto hg1 = ograph.down();
                        mt_ok = mt_ok && std::memcmp(hg1.data(), h32.data(), h32.size() * sizeof(float)) == 0;

                        // Mutate device tables in place (swap segment order + remap row_seg/row_local/qpos) and replay.
                        std::vector<const void*> m_sw{h_sw[1], h_sw[0]}, m_sc{h_sc[1], h_sc[0]};
                        std::vector<const int32_t*> m_sd{h_sd[1], h_sd[0]};
                        std::vector<uint8_t> m_rs(R), m_rl(R);
                        std::vector<int32_t> m_qpos(R);
                        MqaBatchArgs mba = ba;
                        mba.seg[0] = ba.seg[1];
                        mba.seg[1] = ba.seg[0];
                        for (int r = 0; r < R; ++r) {
                            const int s = (r < 3) ? 0 : 1;
                            const int lt = (r * 3 + 1) % per_seg;
                            m_rs[r] = (uint8_t) s;
                            m_rl[r] = (uint8_t) lt;
                            m_qpos[r] = hdp[1 - s][lt];
                            mba.row_seg[r] = (uint8_t) s;
                            mba.row_local[r] = (uint8_t) lt;
                        }
                        dstest::check(basalt::core::device_copy(d_sw.p, m_sw.data(), m_sw.size() * sizeof(void*), cudaMemcpyHostToDevice), "mut sw");
                        dstest::check(basalt::core::device_copy(d_sc.p, m_sc.data(), m_sc.size() * sizeof(void*), cudaMemcpyHostToDevice), "mut sc");
                        dstest::check(basalt::core::device_copy(d_sd.p, m_sd.data(), m_sd.size() * sizeof(int32_t*), cudaMemcpyHostToDevice), "mut sd");
                        dstest::check(basalt::core::device_copy(d_rs.p, m_rs.data(), m_rs.size(), cudaMemcpyHostToDevice), "mut rs");
                        dstest::check(basalt::core::device_copy(d_rl.p, m_rl.data(), m_rl.size(), cudaMemcpyHostToDevice), "mut rl");
                        dstest::check(basalt::core::device_copy(dqpos.p, m_qpos.data(), m_qpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "mut qp");
                        dstest::check(cudaGraphLaunch(exec, gs), "mt cap launch 2");
                        mba.out = ob1.p;
                        sparse_mqa_batch(mba, 1, ws1.p, gs);
                        dstest::check(cudaStreamSynchronize(gs), "mt cap sync 2");
                        const auto hm_ref = ob1.down(), hm_got = ograph.down();
                        mt_ok = mt_ok && std::memcmp(hm_ref.data(), hm_got.data(), hm_ref.size() * sizeof(float)) == 0 &&
                                std::memcmp(hm_got.data(), h32.data(), hm_got.size() * sizeof(float)) != 0;
                        cudaGraphExecDestroy(exec);
                        cudaGraphDestroy(graph);
                        graph_eq = graph_eq && mt_ok;
                    }

                    std::printf("sweep %-4s %-6s R=%2d segs=%d | batch=dev %s | ref %s (%.2e) | graph %s\n",
                                fp16 ? "fp16" : "fp8", sparse ? "sparse" : "win", R, n_segs,
                                ws_eq ? "bitwise" : "DIFF", ref_ok ? "ok" : "FAIL", worst_rms,
                                graph_eq ? "bitwise" : "DIFF");
                    v.expect(ws_eq && ref_ok && graph_eq, "sweep single-pass/split-K/dev/graph parity");
                }
            }
        }
        // Small win_cap multi-wrap (win_cap=37, win_n=128) & win_cap < 1 rejection on sparse_mqa_batch_dev
        {
            constexpr int kWrapCap = 37, kWrapR = 6, kWrapSel = 64, kWrapComp = 128;
            auto q = dstest::randn((size_t) kWrapR * kAttnHeads * kAttnHeadDim, 950, 0.5f);
            auto w_raw = dstest::randn((size_t) kWrapCap * kAttnHeadDim, 951);
            auto c_raw = dstest::randn((size_t) kWrapComp * kAttnHeadDim, 952);
            Dev<uint8_t> dw(device_rows(w_raw, LatentType::Fp8)), dc(device_rows(c_raw, LatentType::Fp4));
            std::vector<int32_t> dp(4 * kMaxT, 0), sel(kWrapR * kWrapSel, -1), qpos(kWrapR);
            for (int t = 0; t < kWrapR; ++t) {
                dp[t] = 1000 + t;
                dp[kMaxT + t] = t == 0 ? -5 : (900 + t * 19);
                dp[2 * kMaxT + t] = kAttnWindow;
                dp[3 * kMaxT + t] = kWrapComp;
                qpos[t] = dp[t];
                for (int j = 0; j < kWrapSel; ++j) sel[(size_t) t * kWrapSel + j] = (j * 3 + t) % kWrapComp;
            }
            Dev<int32_t> ddp(dp), dsel(sel), dqpos(qpos);
            Dev<float> dq(q), ob((size_t) kWrapR * kAttnHeads * kAttnHeadDim), od((size_t) kWrapR * kAttnHeads * kAttnHeadDim);
            std::vector<const void*> h_sw{dw.p}, h_sc{dc.p};
            std::vector<const int32_t*> h_sd{ddp.p};
            std::vector<uint8_t> h_rs(kWrapR, 0), h_rl(kWrapR);
            for (int t = 0; t < kWrapR; ++t) h_rl[t] = (uint8_t) t;
            Dev<const void*> d_sw(h_sw), d_sc(h_sc);
            Dev<const int32_t*> d_sd(h_sd);
            Dev<uint8_t> d_rs(h_rs), d_rl(h_rl);
            MqaBatchArgs ba{};
            ba.n_rows = kWrapR; ba.n_segs = 1; ba.pos_stride = kMaxT; ba.win_cap = kWrapCap;
            ba.win_type = LatentType::Fp8; ba.comp_type = LatentType::Fp4; ba.n_sel = kWrapSel;
            ba.q = dq.p; ba.sel = dsel.p; ba.sinks = dsinks.p; ba.qpos = dqpos.p; ba.rope = rope_table_compressed();
            ba.out = ob.p; ba.seg[0] = {dw.p, dc.p, ddp.p};
            for (int t = 0; t < kWrapR; ++t) { ba.row_seg[t] = 0; ba.row_local[t] = (uint8_t) t; }
            MqaBatchDevArgs da{};
            da.n_rows = kWrapR; da.pos_stride = kMaxT; da.win_cap = kWrapCap;
            da.win_type = LatentType::Fp8; da.comp_type = LatentType::Fp4; da.n_sel = kWrapSel;
            da.q = dq.p; da.sel = dsel.p; da.sinks = dsinks.p; da.qpos = dqpos.p; da.rope = rope_table_compressed();
            da.out = od.p; da.seg_win = d_sw.p; da.seg_comp = d_sc.p; da.seg_dpos = d_sd.p;
            da.row_seg = d_rs.p; da.row_local = d_rl.p;
            sparse_mqa_batch(ba, kMaxT, ws8.p, gs);
            sparse_mqa_batch_dev(da, kMaxT, ws8.p, gs);
            // Non-tautological reference: exact FP32 path on unpacked values + finiteness check.
            Dev<float> dw_f32(w_raw), dc_f32(c_raw), of32((size_t) kWrapR * kAttnHeads * kAttnHeadDim);
            MqaBatchArgs b_f32 = ba;
            b_f32.win_type = LatentType::F32; b_f32.comp_type = LatentType::F32;
            b_f32.seg[0] = {dw_f32.p, dc_f32.p, ddp.p};
            b_f32.out = of32.p;
            sparse_mqa_batch(b_f32, kMaxT, ws8.p, gs);
            // Window-only null/zero edge combos on sparse_mqa_batch_dev: (sel!=null,n_sel=0) and (sel=null,n_sel>0) with seg_comp=null.
            Dev<float> ow0((size_t) kWrapR * kAttnHeads * kAttnHeadDim), ow1((size_t) kWrapR * kAttnHeads * kAttnHeadDim),
                ow2((size_t) kWrapR * kAttnHeads * kAttnHeadDim);
            MqaBatchDevArgs dw0 = da;
            dw0.sel = nullptr; dw0.n_sel = 0; dw0.seg_comp = nullptr; dw0.out = ow0.p;
            sparse_mqa_batch_dev(dw0, kMaxT, ws8.p, gs);
            MqaBatchDevArgs dw1 = dw0;
            dw1.sel = dsel.p; dw1.n_sel = 0; dw1.out = ow1.p;
            sparse_mqa_batch_dev(dw1, kMaxT, ws8.p, gs);
            MqaBatchDevArgs dw2 = dw0;
            dw2.sel = nullptr; dw2.n_sel = kWrapSel; dw2.out = ow2.p;
            sparse_mqa_batch_dev(dw2, kMaxT, ws8.p, gs);
            dstest::check(cudaStreamSynchronize(gs), "wrap sync");
            const auto hb = ob.down(), hd = od.down(), hf32 = of32.down();
            const auto hw0 = ow0.down(), hw1 = ow1.down(), hw2 = ow2.down();
            bool all_fin = true;
            for (float f : hd) { if (!std::isfinite(f)) { all_fin = false; break; } }
            const auto wrap_err = dstest::compare(hd, hf32, 1e-2);
            v.expect(all_fin && std::isfinite(wrap_err.rms_rel) && wrap_err.rms_rel < 5e-4,
                     "small win_cap multi-wrap finite & matches exact F32 reference");
            v.expect(std::memcmp(hb.data(), hd.data(), hb.size() * sizeof(float)) == 0,
                     "small win_cap multi-wrap sparse_mqa_batch_dev == sparse_mqa_batch");
            v.expect(std::memcmp(hw0.data(), hw1.data(), hw0.size() * sizeof(float)) == 0 &&
                     std::memcmp(hw0.data(), hw2.data(), hw0.size() * sizeof(float)) == 0,
                     "sparse_mqa_batch_dev null/zero sel+seg_comp edge cases match window-only bitwise");
            bool threw = false;
            try {
                MqaBatchDevArgs bad = da;
                bad.win_cap = 0;
                sparse_mqa_batch_dev(bad, kMaxT, ws8.p, gs);
            } catch (const std::invalid_argument&) { threw = true; }
            v.expect(threw, "sparse_mqa_batch_dev rejects win_cap < 1");
        }
        // Fused Q-RoPE + fused Q8_1 epilogue parity across exact FP32, TC split-K, and TC single-pass (solo, batch,
        // batch_dev, CUDA graph replay, and unfused vs fused microbench).
        {
            namespace K = basalt::kernels;
            const auto check_fused_single = [&](const char* lbl, LatentType wt, LatentType ct, int T, int n_sel,
                                                int wn_val) {
                constexpr int kComp = 400;
                const RopeTable rope = n_sel ? rope_table_compressed() : rope_table_window();
                auto q_raw = dstest::randn((size_t) T * kAttnHeads * kAttnHeadDim, 1400u + (uint32_t) T * 13u + (uint32_t) n_sel, 0.5f);
                auto w_raw = dstest::randn((size_t) kWindowSlots * kAttnHeadDim, 1401u + (uint32_t) wt);
                auto c_raw = dstest::randn((size_t) kComp * kAttnHeadDim, 1402u + (uint32_t) ct);
                Dev<uint8_t> dw(device_rows(w_raw, wt)), dc(device_rows(c_raw, ct));
                std::vector<int32_t> sel((size_t) T * std::max(n_sel, 1), -1), lim(T, kComp), wstart(T, 17),
                    wn(T, wn_val), pos(T);
                std::mt19937 rg(1403u + (uint32_t) T);
                for (int t = 0; t < T; ++t) {
                    pos[t] = 4096 + t * 53;
                    for (int j = 0; j < n_sel; ++j) sel[(size_t) t * n_sel + j] = (j % 11 == 0) ? -1 : (int32_t) (rg() % kComp);
                }
                Dev<float> dq_raw(q_raw), dq_rot(q_raw), dout((size_t) T * kAttnHeads * kAttnHeadDim),
                    dout_both((size_t) T * kAttnHeads * kAttnHeadDim), dws(sparse_mqa_workspace_floats(T, n_sel));
                Dev<int32_t> dsel(sel), dlim(lim), dws0(wstart), dwn(wn), dpos(pos);
                const size_t q8_b = K::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, T);
                Dev<uint8_t> dq8_ref(q8_b), dq8_only(q8_b), dq8_both(q8_b);
                rope_rows(dq_rot.p, T * kAttnHeads, kAttnHeadDim, kAttnHeads, dpos.p, rope, false, gs);
                MqaArgs ref{};
                ref.n_tokens = T; ref.q = dq_rot.p; ref.win = dw.p; ref.win_type = wt; ref.win_cap = kWindowSlots;
                ref.win_start = dws0.p; ref.win_n = dwn.p; ref.comp = dc.p; ref.comp_type = ct;
                ref.sel = n_sel ? dsel.p : nullptr; ref.n_sel = n_sel; ref.comp_limit = dlim.p;
                ref.sinks = dsinks.p; ref.pos = dpos.p; ref.rope = rope; ref.out = dout.p;
                sparse_mqa(ref, dws.p, gs);
                K::native_quantize_q8_1(dout.p, dq8_ref.p, kAttnHeads * kAttnHeadDim, T, gs);
                MqaArgs f_only = ref;
                f_only.q = dq_raw.p; f_only.out = nullptr; f_only.out_q8 = dq8_only.p; f_only.apply_q_rope = true;
                sparse_mqa(f_only, dws.p, gs);
                MqaArgs f_both = f_only;
                f_both.out = dout_both.p; f_both.out_q8 = dq8_both.p;
                sparse_mqa(f_both, dws.p, gs);
                Dev<uint8_t> dq8_from_both(q8_b);
                K::native_quantize_q8_1(dout_both.p, dq8_from_both.p, kAttnHeads * kAttnHeadDim, T, gs);
                dstest::check(cudaStreamSynchronize(gs), "fused mqa single sync");
                const auto q_after = dq_raw.down();
                const auto h_ref = dout.down(), h_both = dout_both.down();
                const bool q_unmut = std::memcmp(q_after.data(), q_raw.data(), q_raw.size() * sizeof(float)) == 0;
                const bool tc = (wt == LatentType::Fp8 && (n_sel == 0 || ct == LatentType::Fp4)) ||
                                (wt == LatentType::F16 && (n_sel == 0 || ct == LatentType::F16));
                const auto rope_err = dstest::compare(h_both, h_ref, 1e-2);
                const bool f32_ok = tc ? (std::isfinite(rope_err.rms_rel) && rope_err.rms_rel < 1e-5) : (h_ref == h_both);
                const auto hq_only = dq8_only.down(), hq_both = dq8_both.down(), hq_fb = dq8_from_both.down();
                const bool q8_eq = (hq_only == hq_both) && (hq_both == hq_fb) && (tc || hq_both == dq8_ref.down());
                std::printf("fused mqa %-22s T=%d sel=%3d wn=%3d: q_rope=%s (rms %.2e) q8_1=%s q_unmut=%s\n", lbl, T,
                            n_sel, wn_val, f32_ok ? (tc ? "ok" : "bitwise") : "DIFF", rope_err.rms_rel,
                            q8_eq ? "bitwise" : "DIFF", q_unmut ? "yes" : "NO");
                v.expect(q_unmut && f32_ok && q8_eq, lbl);
            };
            check_fused_single("f32 sparse", LatentType::F32, LatentType::F32, 3, 256, 64);
            check_fused_single("fp8/fp4 split-K", LatentType::Fp8, LatentType::Fp4, 1, 512, 128);
            check_fused_single("fp8/fp4 T4", LatentType::Fp8, LatentType::Fp4, 4, 512, 128);
            check_fused_single("fp8 win single-pass", LatentType::Fp8, LatentType::Fp4, 8, 0, 128);
            check_fused_single("fp16 win single-pass", LatentType::F16, LatentType::F16, 8, 0, 128);
            check_fused_single("fp8 empty keys", LatentType::Fp8, LatentType::Fp4, 8, 0, 0);

            // Batch & batch_dev fused Q-RoPE + Q8_1 parity (R=1, 8, 32, 64) + CUDA graph capture + microbench.
            for (int R : {1, 8, 32, 64}) {
                const int n_segs = std::min(R, 8), per_seg = R / n_segs;
                constexpr int kComp = 600, kSel = 512;
                const RopeTable rope = rope_table_compressed();
                std::mt19937 rg(1600u + (uint32_t) R);
                auto q_raw = dstest::randn((size_t) R * kAttnHeads * kAttnHeadDim, 1601u + (uint32_t) R, 0.5f);
                std::vector<int32_t> sel((size_t) R * kSel, -1), qpos(R);
                std::deque<Dev<uint8_t>> dwin, dcomp;
                std::deque<Dev<int32_t>> ddpos;
                for (int s = 0; s < n_segs; ++s) {
                    auto wr = dstest::randn((size_t) kWindowSlots * kAttnHeadDim, 1610u + (uint32_t) s);
                    auto cr = dstest::randn((size_t) kComp * kAttnHeadDim, 1620u + (uint32_t) s);
                    dwin.emplace_back(device_rows(wr, LatentType::Fp8));
                    dcomp.emplace_back(device_rows(cr, LatentType::Fp4));
                    std::vector<int32_t> dp(4 * kMaxT, 0);
                    for (int t = 0; t < per_seg; ++t) {
                        const int r = s * per_seg + t;
                        dp[t] = 5000 + s * 97 + t;
                        dp[kMaxT + t] = dp[t] - (kAttnWindow - 1);
                        dp[2 * kMaxT + t] = kAttnWindow;
                        dp[3 * kMaxT + t] = kComp * 3 / 4;
                        qpos[r] = dp[t];
                        for (int j = 0; j < kSel; ++j) sel[(size_t) r * kSel + j] = (j % 19 == 0) ? -1 : (int32_t) (rg() % kComp);
                    }
                    ddpos.emplace_back(dp);
                }
                Dev<float> dq_raw(q_raw), dq_rot(q_raw), dout((size_t) R * kAttnHeads * kAttnHeadDim);
                Dev<int32_t> dsel(sel), dqpos(qpos);
                const size_t q8_b = K::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, R);
                Dev<uint8_t> dq8_ref(q8_b), dq8_b(q8_b), dq8_dev(q8_b), dq8_g(q8_b);
                std::vector<const void*> h_sw(n_segs), h_sc(n_segs);
                std::vector<const int32_t*> h_sd(n_segs);
                std::vector<uint8_t> h_rs(R), h_rl(R);
                MqaBatchArgs ba{};
                ba.n_rows = R; ba.n_segs = n_segs; ba.pos_stride = kMaxT; ba.win_cap = kWindowSlots;
                ba.win_type = LatentType::Fp8; ba.comp_type = LatentType::Fp4; ba.n_sel = kSel;
                ba.q = dq_rot.p; ba.sel = dsel.p; ba.sinks = dsinks.p; ba.qpos = dqpos.p; ba.rope = rope; ba.out = dout.p;
                for (int s = 0; s < n_segs; ++s) {
                    ba.seg[s] = {dwin[s].p, dcomp[s].p, ddpos[s].p};
                    h_sw[s] = dwin[s].p; h_sc[s] = dcomp[s].p; h_sd[s] = ddpos[s].p;
                    for (int t = 0; t < per_seg; ++t) {
                        ba.row_seg[s * per_seg + t] = (uint8_t) s; ba.row_local[s * per_seg + t] = (uint8_t) t;
                        h_rs[s * per_seg + t] = (uint8_t) s; h_rl[s * per_seg + t] = (uint8_t) t;
                    }
                }
                Dev<const void*> d_sw(h_sw), d_sc(h_sc);
                Dev<const int32_t*> d_sd(h_sd);
                Dev<uint8_t> d_rs(h_rs), d_rl(h_rl);
                MqaBatchDevArgs da{};
                da.n_rows = R; da.pos_stride = kMaxT; da.win_cap = kWindowSlots;
                da.win_type = LatentType::Fp8; da.comp_type = LatentType::Fp4; da.n_sel = kSel;
                da.q = dq_raw.p; da.sel = dsel.p; da.sinks = dsinks.p; da.qpos = dqpos.p; da.rope = rope;
                da.out = nullptr; da.out_q8 = dq8_dev.p; da.apply_q_rope = true;
                da.seg_win = d_sw.p; da.seg_comp = d_sc.p; da.seg_dpos = d_sd.p; da.row_seg = d_rs.p; da.row_local = d_rl.p;
                MqaBatchArgs ba_f = ba;
                ba_f.q = dq_raw.p; ba_f.out = dout.p; ba_f.out_q8 = dq8_b.p; ba_f.apply_q_rope = true;
                sparse_mqa_batch(ba_f, 32, ws32.p, gs);
                K::native_quantize_q8_1(dout.p, dq8_ref.p, kAttnHeads * kAttnHeadDim, R, gs);
                sparse_mqa_batch_dev(da, 32, ws32.p, gs);
                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                MqaBatchDevArgs da_g = da; da_g.out_q8 = dq8_g.p;
                dstest::check(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal), "fused cap beg");
                sparse_mqa_batch_dev(da_g, 32, ws32.p, gs);
                dstest::check(cudaStreamEndCapture(gs, &gr), "fused cap end");
                dstest::check(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "fused cap inst");
                dstest::check(cudaGraphLaunch(ge, gs), "fused cap run");
                dstest::check(cudaStreamSynchronize(gs), "fused batch sync");
                cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);
                const auto h_ref = dq8_ref.down(), h_b = dq8_b.down(), h_d = dq8_dev.down(), h_g = dq8_g.down();
                const bool ok = h_ref == h_b && h_ref == h_d && h_ref == h_g;
                const double us_unfused = dstest::bench_stream_us([&](void* st) {
                    MqaBatchDevArgs du = da; du.q = dq_rot.p; du.out = dout.p; du.out_q8 = nullptr; du.apply_q_rope = false;
                    rope_rows(dq_rot.p, R * kAttnHeads, kAttnHeadDim, kAttnHeads, dqpos.p, rope, false, st);
                    sparse_mqa_batch_dev(du, 32, ws32.p, st);
                    K::native_quantize_q8_1(dout.p, dq8_ref.p, kAttnHeads * kAttnHeadDim, R, st);
                }, 60);
                const double us_fused = dstest::bench_stream_us([&](void* st) {
                    sparse_mqa_batch_dev(da, 32, ws32.p, st);
                }, 60);
                std::printf("fused batch_dev R=%2d: batch=dev=graph=ref %s | unfused %6.1f us vs fused %6.1f us (%.2fx)\n",
                            R, ok ? "bitwise" : "DIFF", us_unfused, us_fused, us_unfused / us_fused);
                v.expect(ok, "fused sparse_mqa_batch/dev/graph Q-RoPE + Q8_1 bitwise parity");
            }
        }
        cudaStreamDestroy(gs);
    }
    std::printf(v.failures ? "FAILED\n" : "PASSED\n");
    return v.failures ? 1 : 0;
}
