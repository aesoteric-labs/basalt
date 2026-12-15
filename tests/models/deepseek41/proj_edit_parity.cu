// tests/models/deepseek41/proj_edit_parity.cu - GPU parity, batch invariance, matrix identity, and microbench for proj_edit_rows.
#include "models/deepseek41/proj_edit.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Orthonormal column-major B[r][D] in FP32.
std::vector<float> make_orthonormal_basis(int D, int r, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> Bd((size_t) r * D);
    for (int k = 0; k < r; ++k) {
        for (int i = 0; i < D; ++i) Bd[(size_t) k * D + i] = nd(rng);
        for (int j = 0; j < k; ++j) {
            double dot = 0.0;
            for (int i = 0; i < D; ++i) dot += Bd[(size_t) k * D + i] * Bd[(size_t) j * D + i];
            for (int i = 0; i < D; ++i) Bd[(size_t) k * D + i] -= dot * Bd[(size_t) j * D + i];
        }
        double n2 = 0.0;
        for (int i = 0; i < D; ++i) n2 += Bd[(size_t) k * D + i] * Bd[(size_t) k * D + i];
        const double inv = 1.0 / std::sqrt(n2);
        for (int i = 0; i < D; ++i) Bd[(size_t) k * D + i] *= inv;
    }
    std::vector<float> Bf((size_t) r * D);
    for (size_t i = 0; i < Bf.size(); ++i) Bf[i] = (float) Bd[i];
    return Bf;
}

void ref_proj_edit_f64(const float* y_in, const float* B, int T, int D, int r, float s, std::vector<double>& y_out) {
    y_out.resize((size_t) T * D);
    std::vector<double> c((size_t) r);
    for (int t = 0; t < T; ++t) {
        const float* row = y_in + (size_t) t * D;
        for (int k = 0; k < r; ++k) {
            double acc = 0.0;
            for (int i = 0; i < D; ++i) acc += (double) B[(size_t) k * D + i] * (double) row[i];
            c[(size_t) k] = (double) s * acc;
        }
        for (int i = 0; i < D; ++i) {
            double delta = 0.0;
            for (int k = 0; k < r; ++k) delta += c[(size_t) k] * (double) B[(size_t) k * D + i];
            y_out[(size_t) t * D + i] = (double) row[i] - delta;
        }
    }
}

int test_parity_sweep() {
    const int Ts[] = {1, 2, 7, 16, 64, 256};
    const int Rs[] = {1, 2, 4, 8, 16};
    const float Ss[] = {0.127f, 0.520f, 1.0f, 1.929f};
    const int Ds[] = {5120, 513, 9000};

    double worst_abs = 0.0, worst_rel = 0.0;
    int cases = 0;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 2.5f);

    for (int D : Ds) {
        const int max_T = (D == 5120) ? 256 : 16;
        std::vector<float> y_src((size_t) max_T * D);
        for (float& v : y_src) v = nd(rng);

        float *d_y = nullptr, *d_B = nullptr;
        check_cuda(cudaMalloc(&d_y, (size_t) max_T * D * sizeof(float)), "malloc d_y");
        check_cuda(cudaMalloc(&d_B, (size_t) kProjEditMaxRank * D * sizeof(float)), "malloc d_B");

        for (int r : Rs) {
            const std::vector<float> B = make_orthonormal_basis(D, r, (uint32_t) (D * 31 + r));
            check_cuda(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy B");

            // Check s == 0.0f is a bitwise no-op
            {
                const int T0 = 4;
                check_cuda(cudaMemcpy(d_y, y_src.data(), (size_t) T0 * D * sizeof(float), cudaMemcpyHostToDevice), "cpy y0");
                proj_edit_rows(d_y, d_B, T0, D, r, 0.0f, nullptr);
                check_cuda(cudaDeviceSynchronize(), "sync s=0");
                std::vector<float> got((size_t) T0 * D);
                check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy got0");
                if (std::memcmp(got.data(), y_src.data(), got.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: s=0 modified y (D=%d r=%d)\n", D, r);
                    return 1;
                }
            }

            for (float s : Ss) {
                // Capture T=1 bitwise reference for every row to verify batch/position invariance at D=5120.
                std::vector<float> row_t1;
                if (D == 5120 && r == 2 && s == 0.520f) {
                    row_t1.resize((size_t) max_T * D);
                    for (int t = 0; t < max_T; ++t) {
                        check_cuda(cudaMemcpy(d_y, y_src.data() + (size_t) t * D, (size_t) D * sizeof(float),
                                              cudaMemcpyHostToDevice), "cpy t1");
                        proj_edit_rows(d_y, d_B, 1, D, r, s, nullptr);
                        check_cuda(cudaMemcpy(row_t1.data() + (size_t) t * D, d_y, (size_t) D * sizeof(float),
                                              cudaMemcpyDeviceToHost), "cpy t1 out");
                    }
                    check_cuda(cudaDeviceSynchronize(), "sync t1");
                }

                for (int T : Ts) {
                    if (T > max_T) continue;
                    // For non-5120 D, run a focused subset of (T, s) to stay quick while covering every r.
                    if (D != 5120 && T != 1 && T != 7 && T != 16) continue;
                    if (D != 5120 && s != 0.520f && s != 1.929f) continue;

                    check_cuda(cudaMemcpy(d_y, y_src.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice), "cpy y");
                    proj_edit_rows(d_y, d_B, T, D, r, s, nullptr);
                    check_cuda(cudaDeviceSynchronize(), "sync kernel");

                    std::vector<float> got((size_t) T * D);
                    check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy got");

                    if (!row_t1.empty()) {
                        if (std::memcmp(got.data(), row_t1.data(), (size_t) T * D * sizeof(float)) != 0) {
                            std::fprintf(stderr, "FAIL: batch/position invariance violated at T=%d D=%d r=%d\n", T, D, r);
                            return 1;
                        }
                    }

                    std::vector<double> ref;
                    ref_proj_edit_f64(y_src.data(), B.data(), T, D, r, s, ref);
                    double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        const double diff = std::abs((double) got[i] - ref[i]);
                        max_abs = std::max(max_abs, diff);
                        sum_err2 += diff * diff;
                        sum_ref2 += ref[i] * ref[i];
                    }
                    const double rel_l2 = std::sqrt(sum_err2) / std::max(std::sqrt(sum_ref2), 1e-12);
                    worst_abs = std::max(worst_abs, max_abs);
                    worst_rel = std::max(worst_rel, rel_l2);
                    ++cases;
                    if (max_abs > 1e-5 || rel_l2 > 1e-6) {
                        std::fprintf(stderr, "FAIL parity: T=%d D=%d r=%d s=%.3f max_abs=%.3e rel_l2=%.3e\n",
                                     T, D, r, s, max_abs, rel_l2);
                        return 1;
                    }
                }
            }
        }
        cudaFree(d_y);
        cudaFree(d_B);
    }
    std::printf("parity sweep (%d cases, D=5120/513/9000, r=1..16, T=1..256): max_abs=%.3e max_rel=%.3e (batch/pos invariance: bitwise exact)\n",
                cases, worst_abs, worst_rel);
    return 0;
}

int test_modified_matrix_identity() {
    constexpr int T = 7, D = 5120, K = 128, r = 2;
    const float s = 1.15f;
    std::mt19937 rng(777);
    std::normal_distribution<double> nd(0.0, 0.25);

    std::vector<double> W((size_t) D * K), x((size_t) T * K);
    for (double& v : W) v = nd(rng);
    for (double& v : x) v = nd(rng);
    const std::vector<float> B = make_orthonormal_basis(D, r, 999);

    // Base GEMM output y = W x in FP32
    std::vector<float> y((size_t) T * D);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) {
            double acc = 0.0;
            for (int j = 0; j < K; ++j) acc += W[(size_t) i * K + j] * x[(size_t) t * K + j];
            y[(size_t) t * D + i] = (float) acc;
        }
    }

    float *d_y = nullptr, *d_B = nullptr;
    check_cuda(cudaMalloc(&d_y, y.size() * sizeof(float)), "malloc d_y id");
    check_cuda(cudaMalloc(&d_B, B.size() * sizeof(float)), "malloc d_B id");
    check_cuda(cudaMemcpy(d_y, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy y id");
    check_cuda(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy B id");
    proj_edit_rows(d_y, d_B, T, D, r, s, nullptr);
    check_cuda(cudaDeviceSynchronize(), "sync id");
    std::vector<float> got(y.size());
    check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy got id");
    cudaFree(d_y);
    cudaFree(d_B);

    // Explicit modified-matrix product (W - s B B^T W) x in FP64
    std::vector<double> BtW((size_t) r * K, 0.0);
    for (int k = 0; k < r; ++k)
        for (int j = 0; j < K; ++j)
            for (int i = 0; i < D; ++i) BtW[(size_t) k * K + j] += (double) B[(size_t) k * D + i] * W[(size_t) i * K + j];

    double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) {
            double ym = 0.0;
            for (int j = 0; j < K; ++j) {
                double corr = 0.0;
                for (int k = 0; k < r; ++k) corr += (double) B[(size_t) k * D + i] * BtW[(size_t) k * K + j];
                ym += (W[(size_t) i * K + j] - (double) s * corr) * x[(size_t) t * K + j];
            }
            const double diff = std::abs((double) got[(size_t) t * D + i] - ym);
            max_abs = std::max(max_abs, diff);
            sum_err2 += diff * diff;
            sum_ref2 += ym * ym;
        }
    }
    const double rel_l2 = std::sqrt(sum_err2) / std::max(std::sqrt(sum_ref2), 1e-12);
    std::printf("modified-matrix GPU identity (T=%d D=%d K=%d r=%d s=%.2f): max_abs=%.3e rel_l2=%.3e\n",
                T, D, K, r, s, max_abs, rel_l2);
    if (max_abs > 1e-5 || rel_l2 > 1e-6) {
        std::fprintf(stderr, "FAIL modified-matrix identity\n");
        return 1;
    }
    return 0;
}

void run_microbench() {
    constexpr int D = 5120;
    const int bench_cases[][2] = {{1, 2}, {7, 2}, {64, 2}, {256, 2}, {1024, 2}, {1, 8}, {256, 8}};
    float *d_y = nullptr, *d_B = nullptr;
    check_cuda(cudaMalloc(&d_y, (size_t) 1024 * D * sizeof(float)), "bench malloc y");
    check_cuda(cudaMalloc(&d_B, (size_t) kProjEditMaxRank * D * sizeof(float)), "bench malloc B");
    check_cuda(cudaMemset(d_y, 0, (size_t) 1024 * D * sizeof(float)), "bench memset y");
    const std::vector<float> B = make_orthonormal_basis(D, 8, 2026);
    check_cuda(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "bench cpy B");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");

    for (const auto& c : bench_cases) {
        const int T = c[0], r = c[1];
        for (int i = 0; i < 50; ++i) proj_edit_rows(d_y, d_B, T, D, r, 0.52f, nullptr);
        check_cuda(cudaDeviceSynchronize(), "bench warmup");

        const int iters = 500;
        check_cuda(cudaEventRecord(ev0), "ev0 rec");
        for (int i = 0; i < iters; ++i) proj_edit_rows(d_y, d_B, T, D, r, 0.52f, nullptr);
        check_cuda(cudaEventRecord(ev1), "ev1 rec");
        check_cuda(cudaEventSynchronize(ev1), "ev1 sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        const double us = (double) ms * 1000.0 / iters;
        // Minimum traffic: read y + write y + read B once (B stays L2-resident across rows).
        const double min_bytes = (2.0 * T + (double) r) * (double) D * 4.0;
        const double gbps = (min_bytes / 1e9) / (us * 1e-6);
        std::printf("microbench T=%4d D=%d r=%2d: %6.2f us/call, %6.1f GB/s (min %.1f KB)\n",
                    T, D, r, us, gbps, min_bytes / 1024.0);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_y);
    cudaFree(d_B);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("proj_edit_parity: no CUDA device\n");
        return 77;
    }
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "get props");
    std::printf("GPU 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    if (test_parity_sweep() != 0) return 1;
    if (test_modified_matrix_identity() != 0) return 1;
    run_microbench();
    std::printf("proj_edit_parity: PASS\n");
    return 0;
}
