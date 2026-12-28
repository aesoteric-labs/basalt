// src/models/deepseek41/vision/attn_parity_test.cu - GPU parity and microbench for tiled online-softmax vision
// attention against both a materialized GPU reference and a double-precision CPU reference.
#include "basalt/models/deepseek41/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int E = 1024;
constexpr int H = 16;
constexpr int D = 64;
constexpr float kScale = 0.125f;

// Materialized reference kernel (row-major Q K^T -> softmax -> P V, matching the replaced cuBLAS+softmax path).
__global__ void k_ref_scores(const float* q, const float* k, float* s, int n, int h) {
    const int i = blockIdx.x;
    const int j = threadIdx.x + blockIdx.y * blockDim.x;
    if (i >= n || j >= n) return;
    const float* qr = q + (size_t) i * E + h * D;
    const float* kr = k + (size_t) j * E + h * D;
    float acc = 0.f;
    for (int d = 0; d < D; ++d) acc = fmaf(qr[d], kr[d], acc);
    s[(size_t) i * n + j] = acc * kScale;
}

__global__ void k_ref_softmax_pv(const float* s, const float* v, float* out, int n, int h) {
    const int i = blockIdx.x;
    const int d = threadIdx.x;
    if (i >= n || d >= D) return;
    const float* sr = s + (size_t) i * n;
    float mx = -INFINITY;
    for (int j = 0; j < n; ++j) mx = fmaxf(mx, sr[j]);
    float sum = 0.f;
    float acc = 0.f;
    for (int j = 0; j < n; ++j) {
        const float w = expf(sr[j] - mx);
        sum += w;
        acc = fmaf(w, v[(size_t) j * E + h * D + d], acc);
    }
    out[(size_t) i * E + h * D + d] = sum > 0.f ? (acc / sum) : 0.f;
}

void cpu_ref_attention(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                       std::vector<float>& out, int n) {
    out.assign((size_t) n * E, 0.f);
    std::vector<double> scores((size_t) n);
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < n; ++i) {
            const float* qr = &q[(size_t) i * E + h * D];
            double mx = -1e300;
            for (int j = 0; j < n; ++j) {
                const float* kr = &k[(size_t) j * E + h * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += (double) qr[d] * (double) kr[d];
                scores[(size_t) j] = dot * (double) kScale;
                mx = std::max(mx, scores[(size_t) j]);
            }
            double sum = 0.0;
            double acc[D] = {};
            for (int j = 0; j < n; ++j) {
                const double w = std::exp(scores[(size_t) j] - mx);
                sum += w;
                const float* vr = &v[(size_t) j * E + h * D];
                for (int d = 0; d < D; ++d) acc[d] += w * (double) vr[d];
            }
            float* out_r = &out[(size_t) i * E + h * D];
            for (int d = 0; d < D; ++d) out_r[d] = (float) (acc[d] / sum);
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool all_finite = true;
};

ErrStats compare(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats e;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            e.all_finite = false;
            continue;
        }
        const double a = std::fabs((double) got[i] - (double) ref[i]);
        const double r = a / std::max(1e-6, std::fabs((double) ref[i]));
        e.max_abs = std::max(e.max_abs, a);
        e.max_rel = std::max(e.max_rel, r);
    }
    return e;
}

}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess) {
        std::printf("ds41_vision_attn_parity_test: no CUDA device\n");
        return 77;
    }

    int failures = 0;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.f, 0.7f);

    const int sizes[] = {1, 7, 32, 33, 64, 127, 256};
    for (int n : sizes) {
        const size_t elems = (size_t) n * E;
        std::vector<float> hq(elems), hk(elems), hv(elems), hgot(elems), href_gpu(elems), href_cpu;
        for (size_t i = 0; i < elems; ++i) {
            hq[i] = dist(rng);
            hk[i] = dist(rng);
            hv[i] = dist(rng);
        }
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr, *dref = nullptr, *ds = nullptr;
        const size_t bytes = elems * sizeof(float);
        if (cudaMalloc(&dq, bytes) != cudaSuccess || cudaMalloc(&dk, bytes) != cudaSuccess ||
            cudaMalloc(&dv, bytes) != cudaSuccess || cudaMalloc(&dout, bytes) != cudaSuccess ||
            cudaMalloc(&dref, bytes) != cudaSuccess || cudaMalloc(&ds, (size_t) n * n * sizeof(float)) != cudaSuccess) {
            std::printf("cudaMalloc failed at n=%d\n", n);
            return 1;
        }
        cudaMemcpy(dq, hq.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), bytes, cudaMemcpyHostToDevice);

        const bool ok_launch = basalt::models::deepseek41::vision_attention_tiled(dq, dk, dv, dout, n);
        for (int h = 0; h < H; ++h) {
            dim3 g((unsigned) n, (unsigned) ((n + 255) / 256));
            k_ref_scores<<<g, 256>>>(dq, dk, ds, n, h);
            k_ref_softmax_pv<<<(unsigned) n, D>>>(ds, dv, dref, n, h);
        }
        cudaDeviceSynchronize();
        cudaMemcpy(hgot.data(), dout, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(href_gpu.data(), dref, bytes, cudaMemcpyDeviceToHost);
        cpu_ref_attention(hq, hk, hv, href_cpu, n);

        const ErrStats vs_gpu = compare(hgot, href_gpu);
        const ErrStats vs_cpu = compare(hgot, href_cpu);
        const bool pass = ok_launch && vs_gpu.all_finite && vs_gpu.max_abs < 1e-4 && vs_cpu.max_abs < 1e-4;
        std::printf("n=%-4d vs_gpu(abs=%.3e rel=%.3e) vs_cpu(abs=%.3e rel=%.3e) %s\n", n, vs_gpu.max_abs,
                    vs_gpu.max_rel, vs_cpu.max_abs, vs_cpu.max_rel, pass ? "ok" : "FAIL");
        if (!pass) ++failures;

        cudaFree(ds);
        cudaFree(dref);
        cudaFree(dout);
        cudaFree(dv);
        cudaFree(dk);
        cudaFree(dq);
    }

    // Microbenchmark on representative 1024-patch vision grid (typical 448x448 image).
    {
        constexpr int n = 1024;
        const size_t bytes = (size_t) n * E * sizeof(float);
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        if (cudaMalloc(&dq, bytes) == cudaSuccess && cudaMalloc(&dk, bytes) == cudaSuccess &&
            cudaMalloc(&dv, bytes) == cudaSuccess && cudaMalloc(&dout, bytes) == cudaSuccess) {
            std::vector<float> h((size_t) n * E);
            for (float& x : h) x = dist(rng);
            cudaMemcpy(dq, h.data(), bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, h.data(), bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, h.data(), bytes, cudaMemcpyHostToDevice);
            for (int i = 0; i < 5; ++i) basalt::models::deepseek41::vision_attention_tiled(dq, dk, dv, dout, n);
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0);
            cudaEventCreate(&t1);
            constexpr int kIters = 20;
            cudaEventRecord(t0);
            for (int i = 0; i < kIters; ++i) basalt::models::deepseek41::vision_attention_tiled(dq, dk, dv, dout, n);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, t0, t1);
            const double us = (double) ms * 1000.0 / kIters;
            const double flops = 4.0 * (double) H * (double) n * (double) n * (double) D;
            const double tflops = flops / (us * 1e6);
            std::printf("microbench n=%d H=%d D=%d: %.1f us/call (%.3f TFLOP/s, 0 B O(N^2) scratch)\n", n, H, D, us,
                        tflops);
            cudaEventDestroy(t0);
            cudaEventDestroy(t1);
        }
        if (dout) cudaFree(dout);
        if (dv) cudaFree(dv);
        if (dk) cudaFree(dk);
        if (dq) cudaFree(dq);
    }

    std::printf("ds41_vision_attn_parity_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures ? 1 : 0;
}
