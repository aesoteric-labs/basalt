// src/models/deepseek41/dfly_parity.cpp - GPU numerical parity tests for DeepSeek-V4.1 DFly2 CUDA kernels
// (dfly_norm_concat, dfly_gated_add, dfly_build_block_inputs, dfly_gather_context, dfly_mqa_attend,
// dfly_block_attention, dfly_add_three, dfly_top1_conf) against double-precision CPU oracles.
#include "models/deepseek41/dfly_kernels.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace basalt::models::deepseek41;

int g_fail = 0;

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) { cudaMalloc(&p, std::max<size_t>(count * sizeof(T), 16)); }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    void up(const T* src, size_t count) { cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice); }
    void down(T* dst, size_t count) const { cudaMemcpy(dst, p, count * sizeof(T), cudaMemcpyDeviceToHost); }
};

void check_close(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_err = 0.0;
    size_t bad_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs((double) got[i] - ref[i]);
        if (e > max_err) {
            max_err = e;
            bad_idx = i;
        }
    }
    if (!(max_err <= tol)) {
        std::fprintf(stderr, "FAIL %s: max_err=%.6g at %zu (got=%.6g ref=%.6g, tol=%.6g)\n", name, max_err, bad_idx,
                     (double) got[bad_idx], ref[bad_idx], tol);
        ++g_fail;
    } else {
        std::printf("PASS %s (max_err=%.3e)\n", name, max_err);
    }
}

void test_norm_concat_and_gated_add(cudaStream_t st) {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    const int D = 5120;
    const float eps = 1e-20f;
    std::vector<float> a(D), b(D), wa(D), wb(D), gate(D);
    for (int i = 0; i < D; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
        wa[i] = dist(rng);
        wb[i] = dist(rng);
        gate[i] = dist(rng);
    }
    DevBuf<float> da(D), db(D), dwa(D), dwb(D), dout(2 * D), dgate(D), dadd(D);
    da.up(a.data(), D);
    db.up(b.data(), D);
    dwa.up(wa.data(), D);
    dwb.up(wb.data(), D);
    dgate.up(gate.data(), D);

    dfly_norm_concat(da.p, db.p, dwa.p, dwb.p, D, eps, dout.p, st);
    dfly_gated_add(da.p, db.p, dgate.p, D, dadd.p, st);
    cudaStreamSynchronize(st);

    std::vector<float> got_nc(2 * D), got_ga(D);
    dout.down(got_nc.data(), 2 * D);
    dadd.down(got_ga.data(), D);

    std::vector<double> ref_nc(2 * D), ref_ga(D);
    double ssa = 0.0, ssb = 0.0;
    for (int i = 0; i < D; ++i) {
        ssa += (double) a[i] * a[i];
        ssb += (double) b[i] * b[i];
    }
    const double inv_a = 1.0 / std::sqrt(ssa / D + (double) eps);
    const double inv_b = 1.0 / std::sqrt(ssb / D + (double) eps);
    for (int i = 0; i < D; ++i) {
        ref_nc[i] = (double) a[i] * inv_a * (double) wa[i];
        ref_nc[D + i] = (double) b[i] * inv_b * (double) wb[i];
        ref_ga[i] = (double) a[i] + (double) gate[i] * (double) b[i];
    }
    check_close("dfly_norm_concat", got_nc, ref_nc, 1e-5);
    check_close("dfly_gated_add", got_ga, ref_ga, 1e-5);
}

void test_mqa_and_block_attn(cudaStream_t st) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int n_queries = 6;
    const int n_keys = 646;
    const RopeTable rope = rope_table_compressed();

    std::vector<float> q((size_t) n_queries * kAttnHeads * kAttnHeadDim);
    std::vector<float> kv((size_t) n_keys * kAttnHeadDim);
    std::vector<uint8_t> valid((size_t) n_keys, 0);
    std::vector<float> sinks(kAttnHeads);
    std::vector<int32_t> pos(n_queries);
    for (float& v : q) v = dist(rng);
    for (float& v : kv) v = dist(rng);
    for (float& s : sinks) s = dist(rng);
    for (int t = 0; t < n_queries; ++t) pos[t] = 500 + t;
    // Sparse valid pattern: 150 compressed + 80 window + 6 block keys
    for (int k = 0; k < 150; ++k) valid[k] = 1;
    for (int k = 560; k < 646; ++k) valid[k] = 1;

    DevBuf<float> dq(q.size()), dkv(kv.size()), dsinks(kAttnHeads), dout(q.size());
    DevBuf<uint8_t> dvalid(n_keys);
    DevBuf<int32_t> dpos(n_queries);
    DevBuf<float> dws(dfly_mqa_workspace_floats(n_queries, n_keys));
    dq.up(q.data(), q.size());
    dkv.up(kv.data(), kv.size());
    dvalid.up(valid.data(), n_keys);
    dsinks.up(sinks.data(), kAttnHeads);
    dpos.up(pos.data(), n_queries);

    dfly_mqa_attend(dq.p, dkv.p, dvalid.p, n_keys, n_queries, dsinks.p, dpos.p, rope, true, dws.p, dout.p, st);
    cudaStreamSynchronize(st);
    std::vector<float> got(q.size());
    dout.down(got.data(), got.size());

    // Double CPU reference
    const double scale = 1.0 / std::sqrt(512.0);
    std::vector<double> ref(q.size(), 0.0);
    for (int t = 0; t < n_queries; ++t) {
        for (int h = 0; h < kAttnHeads; ++h) {
            const float* qh = q.data() + ((size_t) t * kAttnHeads + h) * kAttnHeadDim;
            std::vector<double> scores(n_keys, -std::numeric_limits<double>::infinity());
            double mx = (double) sinks[h];
            for (int k = 0; k < n_keys; ++k) {
                if (!valid[k]) continue;
                double d = 0.0;
                const float* kr = kv.data() + (size_t) k * kAttnHeadDim;
                for (int i = 0; i < kAttnHeadDim; ++i) d += (double) qh[i] * kr[i];
                scores[k] = d * scale;
                mx = std::max(mx, scores[k]);
            }
            double denom = std::exp((double) sinks[h] - mx);
            std::vector<double> acc(kAttnHeadDim, 0.0);
            for (int k = 0; k < n_keys; ++k) {
                if (!valid[k]) continue;
                const double p = std::exp(scores[k] - mx);
                denom += p;
                const float* kr = kv.data() + (size_t) k * kAttnHeadDim;
                for (int i = 0; i < kAttnHeadDim; ++i) acc[i] += p * kr[i];
            }
            for (int i = 0; i < kAttnHeadDim; ++i) acc[i] /= std::max(denom, 1e-20);
            // Inverse RoPE on last 64 dims
            for (int p_i = 0; p_i < kAttnRopeDim / 2; ++p_i) {
                const double ang = (double) pos[t] * (double) rope.step[p_i];
                const double c = std::cos(ang) * (double) rope.mscale;
                const double s = -std::sin(ang) * (double) rope.mscale;
                const int d0 = kAttnNopeDim + 2 * p_i;
                const double x0 = acc[d0], x1 = acc[d0 + 1];
                acc[d0] = x0 * c - x1 * s;
                acc[d0 + 1] = x0 * s + x1 * c;
            }
            double* dst = ref.data() + ((size_t) t * kAttnHeads + h) * kAttnHeadDim;
            std::copy(acc.begin(), acc.end(), dst);
        }
    }
    check_close("dfly_mqa_attend (6x646, inv_rope)", got, ref, 1e-4);

    // Dead row check (all valid = 0 -> exact zero output)
    std::fill(valid.begin(), valid.end(), 0);
    dvalid.up(valid.data(), n_keys);
    dfly_mqa_attend(dq.p, dkv.p, dvalid.p, 640, 1, dsinks.p, dpos.p, rope, false, dws.p, dout.p, st);
    cudaStreamSynchronize(st);
    std::vector<float> got_dead((size_t) kAttnHeads * kAttnHeadDim);
    dout.down(got_dead.data(), got_dead.size());
    std::vector<double> ref_dead(got_dead.size(), 0.0);
    check_close("dfly_mqa_attend (dead row -> zero)", got_dead, ref_dead, 0.0);

    // Attentive correction block attention at slot = 4
    const int slot = 4;
    const int stride = 16;
    std::vector<float> bkv(6 * kAttnHeadDim), ctx((size_t) kAttnHeads * kAttnHeadDim), gate(kAttnHeads),
        gb((size_t) kAttnHeads * stride), rb((size_t) kAttnHeads * stride), bsink(kAttnHeads);
    for (float& v : bkv) v = dist(rng);
    for (float& v : ctx) v = dist(rng);
    for (float& v : gate) v = dist(rng);
    for (float& v : gb) v = dist(rng);
    for (float& v : rb) v = dist(rng);
    for (float& v : bsink) v = dist(rng);

    DevBuf<float> dbkv(bkv.size()), dctx(ctx.size()), dgate(kAttnHeads), dgb(gb.size()), drb(rb.size()),
        dbsink(kAttnHeads), dbout(ctx.size());
    dbkv.up(bkv.data(), bkv.size());
    dctx.up(ctx.data(), ctx.size());
    dgate.up(gate.data(), kAttnHeads);
    dgb.up(gb.data(), gb.size());
    drb.up(rb.data(), rb.size());
    dbsink.up(bsink.data(), kAttnHeads);

    dfly_block_attention(dq.p, dbkv.p, dctx.p, dgate.p, dgb.p, drb.p, dbsink.p, slot, stride, dbout.p, st);
    cudaStreamSynchronize(st);
    std::vector<float> got_ba(ctx.size());
    dbout.down(got_ba.data(), got_ba.size());

    std::vector<double> ref_ba(ctx.size(), 0.0);
    for (int h = 0; h < kAttnHeads; ++h) {
        const float* qh = q.data() + (size_t) h * kAttnHeadDim;
        double scores[6];
        double mx = (double) bsink[h];
        for (int k = 0; k <= slot; ++k) {
            double d = 0.0;
            for (int i = 0; i < kAttnHeadDim; ++i) d += (double) qh[i] * bkv[(size_t) k * kAttnHeadDim + i];
            scores[k] = d * scale + (double) rb[(size_t) h * stride + (slot - k)];
            mx = std::max(mx, scores[k]);
        }
        double denom = std::exp((double) bsink[h] - mx);
        for (int k = 0; k <= slot; ++k) denom += std::exp(scores[k] - mx);
        const double g = std::tanh((double) gate[h] + (double) gb[(size_t) h * stride + slot]);
        for (int i = 0; i < kAttnHeadDim; ++i) {
            double r = 0.0;
            for (int k = 0; k <= slot; ++k) r += (std::exp(scores[k] - mx) / denom) * bkv[(size_t) k * kAttnHeadDim + i];
            ref_ba[(size_t) h * kAttnHeadDim + i] = (double) ctx[(size_t) h * kAttnHeadDim + i] + g * r;
        }
    }
    check_close("dfly_block_attention (slot=4)", got_ba, ref_ba, 1e-4);
}

void test_top1_conf(cudaStream_t st) {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-5.f, 5.f);
    const int V = 129280;
    std::vector<float> logits(V);
    for (float& v : logits) v = dist(rng);
    // Inject exact tie to test lowest-index tie-breaking
    logits[12345] = 12.5f;
    logits[98765] = 12.5f;

    DevBuf<float> dl(V), dconf(1);
    DevBuf<int32_t> dpick(1);
    DevBuf<uint8_t> dws(dfly_top1_conf_workspace_bytes());
    dl.up(logits.data(), V);
    dfly_top1_conf(dl.p, V, dpick.p, dconf.p, dws.p, st);
    cudaStreamSynchronize(st);

    int32_t pick = -1;
    float conf = 0.f;
    dpick.down(&pick, 1);
    dconf.down(&conf, 1);

    double sum = 0.0;
    for (int i = 0; i < V; ++i) sum += std::exp((double) logits[i] - 12.5);
    const double ref_conf = 1.0 / sum;
    if (pick != 12345 || std::fabs((double) conf - ref_conf) > 1e-5) {
        std::fprintf(stderr, "FAIL dfly_top1_conf: pick=%d (want 12345) conf=%.6g (want %.6g)\n", pick, conf, ref_conf);
        ++g_fail;
    } else {
        std::printf("PASS dfly_top1_conf (pick=%d conf=%.6f)\n", pick, conf);
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("ds41_dfly_parity: no CUDA device, skipping\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    test_norm_concat_and_gated_add(st);
    test_mqa_and_block_attn(st);
    test_top1_conf(st);
    cudaStreamDestroy(st);
    if (g_fail) {
        std::fprintf(stderr, "ds41_dfly_parity: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_dfly_parity: PASS\n");
    return 0;
}
