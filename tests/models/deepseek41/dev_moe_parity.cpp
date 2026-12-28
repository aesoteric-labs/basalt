// tests/models/deepseek41/dev_moe_parity.cpp - GPU parity, CUDA-graph capture/replay coherency, batch-width/position
// invariance, and microbench for DeepSeek-V4.1 device-side routed STQ PAIR1 MoE (`ds41_dev_moe_plan`,
// `exl3_expert_grouped_v8_dev` band-pair cp.async, `ds41_wsum_dev_all_hits`) against:
//   (a) eager host-planned `exl3_expert_grouped_v8` + `weighted_sum_window`, and
//   (b) double-precision CPU STQ PAIR1 reference (`stq_dequant_inner` + Hadamard + clamped SwiGLU).
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "models/deepseek41/dev_moe.hpp"
#include "models/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ds = basalt::models::deepseek41;
namespace k = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int kNEmbd = 5120;
constexpr int kNFf = 2304;
constexpr int kNExpert = 384;
constexpr int kTopK = 6;
constexpr float kSwigluClamp = 7.0f;

// Representative mix of PAIR1 rates covering both N<=42 (KIND=1), N>=44 (KIND=2), static-specialized and dynamic rates.
constexpr int kPoolRates[] = {24, 26, 30, 32, 38, 40, 42, 44, 48, 50, 56, 60, 64};
constexpr int kPoolExperts = 16;   // unique random blobs allocated in VRAM; mapped across 384 logical expert IDs

int g_fail = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

#define CUDA_OK(call)                                                                              \
    do {                                                                                           \
        const cudaError_t e_ = (call);                                                             \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call,         \
                         cudaGetErrorString(e_));                                                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

void put_f16(uint8_t* p, float v) {
    const uint16_t b = k::f16_from_f32(v);
    std::memcpy(p, &b, 2);
}

double get_f16(const uint8_t* p, int i) {
    uint16_t b = 0;
    std::memcpy(&b, p + 2 * i, 2);
    return (double) k::f32_from_f16(b);
}

void hadamard_d(double* v, int n) {
    for (int b0 = 0; b0 < n; b0 += 128) {
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = v[b0 + j], c = v[b0 + j + len];
                    v[b0 + j] = a + c;
                    v[b0 + j + len] = a - c;
                }
        for (int i = 0; i < 128; ++i) v[b0 + i] /= std::sqrt(128.0);
    }
}

void matrix_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out,
              const double* x, double* y) {
    std::vector<double> xr((size_t) n_in);
    for (int i = 0; i < n_in; ++i) xr[(size_t) i] = x[i] * get_f16(suh, i);
    hadamard_d(xr.data(), n_in);
    for (int r = 0; r < n_out; ++r) {
        double s = 0.0;
        const float* w = inner.data() + (size_t) r * (size_t) n_in;
        for (int i = 0; i < n_in; ++i) s += (double) w[i] * xr[(size_t) i];
        y[r] = s;
    }
    hadamard_d(y, n_out);
    for (int r = 0; r < n_out; ++r) y[r] *= get_f16(svh, r);
}

struct PoolExpert {
    int gu_type = 0;
    int d_type = 0;
    k::NativeExpertLayout lay{};
    std::vector<uint8_t> host_blob;
    uint8_t* dev_blob = nullptr;
};

void build_pool_expert(PoolExpert& pe, int gu_n, int d_n, std::mt19937& rng) {
    pe.gu_type = cpu::kStqPairTypeBase + (gu_n - 24) / 2;
    pe.d_type = cpu::kStqPairTypeBase + (d_n - 24) / 2;
    pe.lay = k::exl3_expert_layout(pe.gu_type, pe.d_type, kNEmbd, kNFf);
    pe.host_blob.resize(pe.lay.bytes);
    const size_t vec_bytes = cpu::exl3_vec_bytes(kNEmbd, kNFf);
    const size_t tr = pe.lay.bytes - vec_bytes;
    for (size_t i = 0; i < tr; ++i) pe.host_blob[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.5f);
    uint8_t* v = pe.host_blob.data() + tr;
    const int dims[6] = {kNEmbd, kNFf, kNEmbd, kNFf, kNFf, kNEmbd};
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < dims[m]; ++i, v += 2)
            put_f16(v, ((rng() & 1u) ? -1.f : 1.f) * ((m & 1) ? sv(rng) : su(rng)));
    CUDA_OK(cudaMalloc(&pe.dev_blob, pe.lay.bytes));
    CUDA_OK(cudaMemcpy(pe.dev_blob, pe.host_blob.data(), pe.lay.bytes, cudaMemcpyHostToDevice));
}

void cpu_ref_expert(const PoolExpert& pe, const float* x, float clamp, double* y) {
    std::vector<float> g((size_t) kNEmbd * kNFf), u((size_t) kNEmbd * kNFf), d((size_t) kNEmbd * kNFf);
    cpu::stq_dequant_inner(pe.gu_type, pe.host_blob.data(), kNEmbd, kNFf, g.data());
    cpu::stq_dequant_inner(pe.gu_type, pe.host_blob.data() + pe.lay.up_off, kNEmbd, kNFf, u.data());
    cpu::stq_dequant_inner(pe.d_type, pe.host_blob.data() + pe.lay.down_off, kNFf, kNEmbd, d.data());
    const uint8_t* v = pe.host_blob.data() + pe.lay.bytes - cpu::exl3_vec_bytes(kNEmbd, kNFf);
    std::vector<double> xd(x, x + kNEmbd), gg((size_t) kNFf), uu((size_t) kNFf), hh((size_t) kNFf);
    matrix_d(g, v, v + 2 * kNEmbd, kNEmbd, kNFf, xd.data(), gg.data());
    matrix_d(u, v + 2 * (kNEmbd + kNFf), v + 2 * (2 * kNEmbd + kNFf), kNEmbd, kNFf, xd.data(), uu.data());
    for (int r = 0; r < kNFf; ++r) {
        double gv = gg[(size_t) r];
        double uv = uu[(size_t) r];
        if (clamp > 0.f) {
            gv = std::min(gv, (double) clamp);
            uv = std::clamp(uv, -(double) clamp, (double) clamp);
        }
        hh[(size_t) r] = (gv / (1.0 + std::exp(-gv))) * uv;
    }
    matrix_d(d, v + 4 * (kNEmbd + kNFf), v + 4 * (kNEmbd + kNFf) + 2 * kNFf, kNFf, kNEmbd, hh.data(), y);
}

// Host-planned eager v8 reference (mirrors ops_kernels_routed.cpp::dispatch_v8_exl3).
void run_eager_v8_host_planned(int R, const int32_t* h_ids, const float* d_w, const uint64_t* h_ptab,
                               const std::vector<int>& exp_pool, const std::vector<PoolExpert>& pool,
                               const float* d_x, void* d_scr, float* d_rows, const float* d_sh, float* d_out,
                               uint32_t* d_plan_words, cudaStream_t st) {
    const int n_entries = R * kTopK;
    ds::DevMoeRefPlan ref;
    ds::dev_moe_build_ref_plan(h_ids, n_entries, kTopK, h_ptab, kNExpert, ref);
    const int ng = ref.n_groups;
    if (ng > 0) {
        std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
        std::vector<int> gu_t((size_t) ng), d_t((size_t) ng);
        std::vector<size_t> up_off((size_t) ng);
        const size_t vec_bytes = cpu::exl3_vec_bytes(kNEmbd, kNFf);
        for (int g = 0; g < ng; ++g) {
            const int eid = h_ids[ref.ent_dst[ref.grp_start[g]]];
            const PoolExpert& pe = pool[(size_t) exp_pool[(size_t) eid]];
            vec_off[(size_t) g] = (uint32_t) (pe.lay.bytes - vec_bytes);
            dn_off[(size_t) g] = (uint32_t) pe.lay.down_off;
            gu_t[(size_t) g] = pe.gu_type;
            d_t[(size_t) g] = pe.d_type;
            up_off[(size_t) g] = pe.lay.up_off;
        }
        std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
        k::Exl3RateBucket gu_b[32], d_b[32];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[(size_t) g0]) {
                const int t = gu_t[(size_t) g0], off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[(size_t) g] && gu_t[(size_t) g] == t) { gdone[(size_t) g] = 1; gu_idx[(size_t) gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off[(size_t) g0]};
            }
            if (!ddone[(size_t) g0]) {
                const int t = d_t[(size_t) g0], off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[(size_t) g] && d_t[(size_t) g] == t) { ddone[(size_t) g] = 1; d_idx[(size_t) dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        const int ne = ref.n_hits;
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::vector<uint32_t> words((size_t) total_words);
        std::memcpy(words.data(), ref.grp_ptr, (size_t) ng * sizeof(uint64_t));
        std::memcpy(words.data() + off_start, ref.grp_start, (size_t) (ng + 1) * 4);
        words[(size_t) off_ng] = (uint32_t) ng;
        std::memcpy(words.data() + off_dst, ref.ent_dst, (size_t) ne * 4);
        std::memcpy(words.data() + off_tok, ref.ent_tok, (size_t) ne * 4);
        std::memcpy(words.data() + off_vec, vec_off.data(), (size_t) ng * 4);
        std::memcpy(words.data() + off_dn, dn_off.data(), (size_t) ng * 4);
        std::memcpy(words.data() + off_gui, gu_idx.data(), (size_t) ng * 4);
        std::memcpy(words.data() + off_di, d_idx.data(), (size_t) ng * 4);
        ds::put_words(words.data(), d_plan_words, total_words, st);
        k::exl3_expert_grouped_v8(kNEmbd, kNFf, (const unsigned long long*) d_plan_words,
                                  (const int32_t*) (d_plan_words + off_start), (const int32_t*) (d_plan_words + off_ng),
                                  (const int32_t*) (d_plan_words + off_dst), (const int32_t*) (d_plan_words + off_tok),
                                  d_plan_words + off_vec, d_plan_words + off_dn,
                                  (const int32_t*) (d_plan_words + off_gui), gu_b, n_gu,
                                  (const int32_t*) (d_plan_words + off_di), d_b, n_d, ne, d_x, d_scr, d_rows, st,
                                  kSwigluClamp, ref.max_group_rows);
    }
    if (ref.n_misses == 0 && d_out != nullptr) {
        static float* d_zero_row = nullptr;
        if (!d_zero_row) {
            CUDA_OK(cudaMalloc(&d_zero_row, (size_t) kNEmbd * sizeof(float)));
            CUDA_OK(cudaMemset(d_zero_row, 0, (size_t) kNEmbd * sizeof(float)));
        }
        ds::WindowRowPtrs rp{};
        for (int r = 0; r < n_entries; ++r)
            rp.p[r] = h_ids[r] >= 0 ? (d_rows + (size_t) r * kNEmbd) : d_zero_row;
        ds::weighted_sum_window(rp, d_w, R, kTopK, kNEmbd, d_out, st, d_sh);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool do_bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("ds41_dev_moe_parity: skipped (no CUDA device)\n");
        return 77;
    }
    CUDA_OK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CUDA_OK(cudaStreamCreate(&st));

    std::mt19937 rng(0x41D52026u);
    const int n_rates = (int) (sizeof(kPoolRates) / sizeof(kPoolRates[0]));
    std::vector<PoolExpert> pool(kPoolExperts);
    for (int i = 0; i < kPoolExperts; ++i) {
        const int gn = kPoolRates[i % n_rates];
        const int dn = kPoolRates[(i * 3 + 5) % n_rates];
        build_pool_expert(pool[(size_t) i], gn, dn, rng);
    }

    // Map 384 logical experts onto the 16 distinct VRAM blobs and build Exl3ExpertDesc[384].
    std::vector<int> exp_pool(kNExpert);
    std::vector<k::Exl3ExpertDesc> h_descs(kNExpert);
    std::vector<uint64_t> h_ptab_all(kNExpert);
    for (int e = 0; e < kNExpert; ++e) {
        const int pi = e % kPoolExperts;
        exp_pool[(size_t) e] = pi;
        h_descs[(size_t) e] = k::exl3_expert_desc_pair1(pool[(size_t) pi].gu_type, pool[(size_t) pi].d_type, kNEmbd, kNFf);
        h_ptab_all[(size_t) e] = (uint64_t) (uintptr_t) pool[(size_t) pi].dev_blob;
    }

    constexpr int kMaxR = 64;
    constexpr int kMaxEnt = kMaxR * kTopK;
    k::Exl3ExpertDesc* d_descs = nullptr;
    uint64_t* d_ptab = nullptr;
    ds::Ds41DevMoePlan* d_plan = nullptr;
    uint32_t *d_gen = nullptr, *d_eager_plan = nullptr;
    int32_t* d_ids = nullptr;
    float *d_x = nullptr, *d_w = nullptr, *d_sh = nullptr;
    float *d_rows_dev = nullptr, *d_rows_ref = nullptr, *d_out_dev = nullptr, *d_out_ref = nullptr;
    void* d_scr = nullptr;
    int32_t *h_ids_map = nullptr, *d_ids_map = nullptr;
    uint64_t *h_status_map = nullptr, *d_status_map = nullptr;

    const size_t scr_bytes = k::exl3_expert_scratch_bytes(kMaxEnt, kNEmbd, kNFf);
    CUDA_OK(cudaMalloc(&d_descs, (size_t) kNExpert * sizeof(k::Exl3ExpertDesc)));
    CUDA_OK(cudaMalloc(&d_ptab, (size_t) kNExpert * sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_plan, sizeof(ds::Ds41DevMoePlan)));
    CUDA_OK(cudaMalloc(&d_gen, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_eager_plan, 16384 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_ids, (size_t) kMaxEnt * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_x, (size_t) kMaxR * kNEmbd * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_w, (size_t) kMaxEnt * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sh, (size_t) kMaxR * kNEmbd * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_rows_dev, (size_t) kMaxEnt * kNEmbd * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_rows_ref, (size_t) kMaxEnt * kNEmbd * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out_dev, (size_t) kMaxR * kNEmbd * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out_ref, (size_t) kMaxR * kNEmbd * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_scr, scr_bytes));
    CUDA_OK(cudaHostAlloc(&h_ids_map, (size_t) kMaxEnt * sizeof(int32_t), cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_status_map, 64, cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostGetDevicePointer(&d_ids_map, h_ids_map, 0));
    CUDA_OK(cudaHostGetDevicePointer(&d_status_map, h_status_map, 0));
    CUDA_OK(cudaMemcpy(d_descs, h_descs.data(), (size_t) kNExpert * sizeof(k::Exl3ExpertDesc), cudaMemcpyHostToDevice));

    // Random inputs x[64][5120], weights w[64][6], shared_out[64][5120].
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> wd(0.05f, 0.35f);
    std::vector<float> h_x((size_t) kMaxR * kNEmbd), h_w((size_t) kMaxEnt), h_sh((size_t) kMaxR * kNEmbd);
    for (float& v : h_x) v = nd(rng);
    for (int t = 0; t < kMaxR; ++t) h_x[(size_t) t * kNEmbd + 700] = 55.f + (float) t;
    for (float& v : h_w) v = wd(rng);
    for (float& v : h_sh) v = nd(rng) * 0.25f;
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice));

    uint32_t gen = 0;
    double max_abs_vs_eager = 0.0;

    // 0. Check wide-mask helper across narrow, wide, and small-grid geometries.
    CHECK(k::exl3_expert_grouped_v8_dev_wide_mask(kNEmbd, kNFf, 24, 24, 24, 4) == 0u);
    CHECK(k::exl3_expert_grouped_v8_dev_wide_mask(kNEmbd, kNFf, 48, 48, 48, 8) == 3u);
    CHECK(k::exl3_expert_grouped_v8_dev_wide_mask(kNEmbd, kNFf, 1, 8, 1, 8) == 0u);
    CHECK(k::exl3_expert_grouped_v8_dev_wide_mask(kNEmbd, kNFf, 2, 16, 2, 8) == 3u);

    // 1. Parity across R = {1, 2, 4, 8, 16, 32, 64} for:
    //    (a) 100% resident all-hits inside a CAPTURED CUDA GRAPH with conditional wide skip (including dropped -1),
    //    (b) max_group_rows <= 4 at R >= 8 (wide conditional nodes skipped by GPU) vs max_group_rows > 4 (static
    //        N in {40, 48, 56} + dynamic wide executed) through the SAME captured graph without recapturing,
    //    (c) dynamic residency mutation between replays without recapturing (partial ~50% + all-miss 0%)!
    for (int R : {1, 2, 4, 8, 16, 32, 64}) {
        const int n_entries = R * kTopK;
        const int cap_groups = std::min(n_entries, kNExpert);
        const int grid_groups = ds::dev_moe_grid_groups(n_entries, kNExpert);

        // Capture one CUDA graph for width R (mirrors Session::enqueue_batch_post_attn_ffn + conditional wide skip!).
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        {
            uint64_t wide_cond_gu = 0, wide_cond_dn = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            const unsigned wmask =
                k::exl3_expert_grouped_v8_dev_wide_mask(kNEmbd, kNFf, cap_groups, n_entries, grid_groups, R);
            if (wmask != 0u) {
                cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
                cudaGraph_t cg = nullptr;
#if CUDART_VERSION >= 13000
                const cudaError_t ci = cudaStreamGetCaptureInfo(st, &cst, nullptr, &cg, nullptr, nullptr, nullptr);
#else
                const cudaError_t ci = cudaStreamGetCaptureInfo_v3(st, &cst, nullptr, &cg, nullptr, nullptr, nullptr);
#endif
                if (ci == cudaSuccess && cst == cudaStreamCaptureStatusActive && cg != nullptr) {
                    auto make_c = [&](uint64_t& h) {
                        cudaGraphConditionalHandle ch = 0;
                        if (cudaGraphConditionalHandleCreate(&ch, cg, 0u, cudaGraphCondAssignDefault) == cudaSuccess) {
                            h = static_cast<uint64_t>(ch);
                            return true;
                        }
                        (void) cudaGetLastError();
                        return false;
                    };
                    bool ok = true;
                    if (wmask & 1u) ok = make_c(wide_cond_gu);
                    if (ok && (wmask & 2u)) (void) make_c(wide_cond_dn);
                }
            }
#endif
            k::PdlScope pdl(true, /*first_plain=*/true);
            ds::launch_ds41_dev_moe_plan(d_ids, n_entries, kTopK, d_ptab, kNExpert, d_plan, d_ids_map, d_gen,
                                         d_status_map, st, wide_cond_gu, wide_cond_dn);
            k::exl3_expert_grouped_v8_dev(kNEmbd, kNFf, d_descs, d_ids, d_plan->grp_ptr, d_plan->grp_start,
                                          &d_plan->n_groups, d_plan->ent_dst, d_plan->ent_tok, cap_groups, n_entries,
                                          d_x, d_scr, d_rows_dev, st, grid_groups, kSwigluClamp, R, wide_cond_gu,
                                          wide_cond_dn);
            ds::launch_ds41_wsum_dev_all_hits(d_rows_dev, d_w, d_ids, d_plan, d_sh, R, kTopK, kNEmbd, d_out_dev, st);
        }
        CUDA_OK(cudaStreamEndCapture(st, &graph));
        CUDA_OK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        CUDA_OK(cudaGraphDestroy(graph));

        // Four residency/distribution scenarios replayed through the SAME captured graph without recapturing:
        //   mode 0: 100% resident all-hits with hot wide groups (> 4 and > 8 rows, incl. N in {40, 48, 56})
        //   mode 1: ~50% resident partial hits (miss fallback verifies hit rows match & wsum skipped!)
        //   mode 2: 0% resident all-misses (n_groups == 0, wide skipped, wsum skipped!)
        //   mode 3: 100% resident all-hits with STRICTLY max_group_rows <= 4 (wide skipped by GPU conditional node!)
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<uint64_t> cur_ptab(kNExpert, 0ull);
            if (mode == 0 || mode == 3) cur_ptab = h_ptab_all;
            else if (mode == 1) {
                for (int e = 0; e < kNExpert; ++e)
                    if ((e & 1) == 0) cur_ptab[(size_t) e] = h_ptab_all[(size_t) e];
            }
            CUDA_OK(cudaMemcpyAsync(d_ptab, cur_ptab.data(), (size_t) kNExpert * sizeof(uint64_t),
                                    cudaMemcpyHostToDevice, st));

            // Generate routed IDs: mode 3 spreads evenly so every expert has <= 4 rows (triggers wide skip).
            std::vector<int32_t> h_ids((size_t) n_entries);
            if (mode == 3) {
                for (int t = 0; t < R; ++t)
                    for (int j = 0; j < kTopK; ++j)
                        h_ids[(size_t) (t * kTopK + j)] = (t * kTopK + j) % kNExpert;
            } else {
                for (int t = 0; t < R; ++t) {
                    int used[kTopK];
                    for (int j = 0; j < kTopK; ++j) {
                        int32_t eid = -1;
                        if (mode == 0 && R >= 4 && t == R - 1 && j == kTopK - 1) {
                            eid = -1;   // exercise dropped entry in all-hit wsum
                        } else {
                            for (;;) {
                                eid = (j < 2) ? (int32_t) (rng() % 12u) : (int32_t) (rng() % (unsigned) kNExpert);
                                bool dup = false;
                                for (int u = 0; u < j; ++u)
                                    if (used[u] == eid) dup = true;
                                if (!dup) break;
                            }
                        }
                        used[j] = eid;
                        h_ids[(size_t) (t * kTopK + j)] = eid;
                    }
                }
            }
            CUDA_OK(cudaMemcpyAsync(d_ids, h_ids.data(), (size_t) n_entries * sizeof(int32_t), cudaMemcpyHostToDevice, st));

            // Poison outputs to detect unwritten rows or spurious wsum writes on miss modes.
            constexpr float kSentinel = -12345.5f;
            std::vector<float> sentinel((size_t) R * kNEmbd, kSentinel);
            CUDA_OK(cudaMemcpyAsync(d_out_dev, sentinel.data(), sentinel.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            CUDA_OK(cudaMemsetAsync(d_rows_dev, 0, (size_t) n_entries * kNEmbd * sizeof(float), st));
            CUDA_OK(cudaMemsetAsync(d_rows_ref, 0, (size_t) n_entries * kNEmbd * sizeof(float), st));

            gen = ds::dev_moe_next_gen(gen);
            CUDA_OK(cudaMemcpyAsync(d_gen, &gen, sizeof(uint32_t), cudaMemcpyHostToDevice, st));
            CUDA_OK(cudaGraphLaunch(exec, st));
            CUDA_OK(cudaStreamSynchronize(st));

            // Verify mapped host status & mirrored ids & device plan against CPU reference planner.
            ds::DevMoeRefPlan ref;
            ds::dev_moe_build_ref_plan(h_ids.data(), n_entries, kTopK, cur_ptab.data(), kNExpert, ref);
            const uint64_t status = *h_status_map;
            CHECK(ds::dev_moe_status_gen(status) == gen);
            CHECK(ds::dev_moe_status_misses(status) == (uint32_t) ref.n_misses);
            CHECK(ds::dev_moe_status_groups(status) == (uint32_t) ref.n_groups);
            for (int j = 0; j < n_entries; ++j) CHECK(h_ids_map[j] == h_ids[(size_t) j]);

            ds::Ds41DevMoePlan h_plan{};
            CUDA_OK(cudaMemcpy(&h_plan, d_plan, sizeof(h_plan), cudaMemcpyDeviceToHost));
            CHECK(h_plan.n_groups == ref.n_groups);
            CHECK(h_plan.n_hits == ref.n_hits);
            CHECK(h_plan.n_misses == ref.n_misses);
            CHECK(h_plan.n_dropped == ref.n_dropped);
            for (int g = 0; g < ref.n_groups; ++g) {
                CHECK(h_plan.grp_ptr[g] == ref.grp_ptr[g]);
                CHECK(h_plan.grp_start[g] == ref.grp_start[g]);
            }
            CHECK(h_plan.grp_start[ref.n_groups] == ref.n_hits);
            for (int e = 0; e < ref.n_hits; ++e) {
                CHECK(h_plan.ent_dst[e] == ref.ent_dst[e]);
                CHECK(h_plan.ent_tok[e] == ref.ent_tok[e]);
            }

            // Run eager host-planned v8 reference on the exact same inputs.
            run_eager_v8_host_planned(R, h_ids.data(), d_w, cur_ptab.data(), exp_pool, pool, d_x, d_scr, d_rows_ref,
                                      d_sh, d_out_ref, d_eager_plan, st);
            CUDA_OK(cudaStreamSynchronize(st));

            // Compare all hit rows (bitwise/float exact against eager v8!).
            std::vector<float> rows_dev((size_t) n_entries * kNEmbd), rows_ref((size_t) n_entries * kNEmbd);
            CUDA_OK(cudaMemcpy(rows_dev.data(), d_rows_dev, rows_dev.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(rows_ref.data(), d_rows_ref, rows_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < n_entries; ++r) {
                for (int i = 0; i < kNEmbd; ++i) {
                    const double diff = std::abs((double) rows_dev[(size_t) r * kNEmbd + i] -
                                                 (double) rows_ref[(size_t) r * kNEmbd + i]);
                    if (diff > max_abs_vs_eager) max_abs_vs_eager = diff;
                }
            }
            std::vector<float> out_dev((size_t) R * kNEmbd), out_ref((size_t) R * kNEmbd);
            CUDA_OK(cudaMemcpy(out_dev.data(), d_out_dev, out_dev.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (ref.n_misses == 0) {
                CUDA_OK(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < out_dev.size(); ++i) {
                    const double diff = std::abs((double) out_dev[i] - (double) out_ref[i]);
                    if (diff > max_abs_vs_eager) max_abs_vs_eager = diff;
                }
            } else {
                // Verify conditional wsum did NOT overwrite out_dev when misses > 0.
                for (size_t i = 0; i < out_dev.size(); ++i) CHECK(out_dev[i] == kSentinel);
            }
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
    }
    CHECK(max_abs_vs_eager <= 1e-5);

    // 2. Double-precision CPU reference parity + batch-width & token-position invariance (R = 1 vs R = 16 at pos 7).
    {
        const int32_t tok_ids[kTopK] = {0, 3, 7, 11, 13, 15};
        const float tok_w[kTopK] = {0.25f, 0.20f, 0.18f, 0.15f, 0.12f, 0.10f};
        std::vector<double> cpu_sum(kNEmbd, 0.0), y_e(kNEmbd, 0.0);
        for (int i = 0; i < kNEmbd; ++i) cpu_sum[(size_t) i] = (double) h_sh[i];
        for (int j = 0; j < kTopK; ++j) {
            cpu_ref_expert(pool[(size_t) exp_pool[(size_t) tok_ids[j]]], h_x.data(), kSwigluClamp, y_e.data());
            for (int i = 0; i < kNEmbd; ++i) cpu_sum[(size_t) i] += (double) tok_w[j] * y_e[(size_t) i];
        }

        // Run R = 1 (position 0) and R = 16 (same token placed at position 7 among 15 unrelated tokens).
        CUDA_OK(cudaMemcpy(d_ptab, h_ptab_all.data(), (size_t) kNExpert * sizeof(uint64_t), cudaMemcpyHostToDevice));
        auto run_pos = [&](int R, int target_pos) -> std::vector<float> {
            const int n_entries = R * kTopK;
            std::vector<float> bx((size_t) R * kNEmbd), bw((size_t) n_entries), bsh((size_t) R * kNEmbd);
            std::vector<int32_t> bids((size_t) n_entries);
            for (int t = 0; t < R; ++t) {
                std::memcpy(bx.data() + (size_t) t * kNEmbd, h_x.data() + (size_t) ((t == target_pos) ? 0 : (t + 1)) * kNEmbd,
                            kNEmbd * sizeof(float));
                std::memcpy(bsh.data() + (size_t) t * kNEmbd, h_sh.data() + (size_t) ((t == target_pos) ? 0 : (t + 1)) * kNEmbd,
                            kNEmbd * sizeof(float));
                for (int j = 0; j < kTopK; ++j) {
                    bids[(size_t) (t * kTopK + j)] = (t == target_pos) ? tok_ids[j] : (int32_t) ((t * 7 + j * 13) % kNExpert);
                    bw[(size_t) (t * kTopK + j)] = (t == target_pos) ? tok_w[j] : 0.16f;
                }
            }
            CUDA_OK(cudaMemcpy(d_x, bx.data(), bx.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_w, bw.data(), bw.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_sh, bsh.data(), bsh.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ids, bids.data(), bids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            gen = ds::dev_moe_next_gen(gen);
            CUDA_OK(cudaMemcpy(d_gen, &gen, sizeof(uint32_t), cudaMemcpyHostToDevice));
            {
                k::PdlScope pdl(true, /*first_plain=*/true);
                ds::launch_ds41_dev_moe_plan(d_ids, n_entries, kTopK, d_ptab, kNExpert, d_plan, d_ids_map, d_gen,
                                             d_status_map, st);
                k::exl3_expert_grouped_v8_dev(kNEmbd, kNFf, d_descs, d_ids, d_plan->grp_ptr, d_plan->grp_start,
                                              &d_plan->n_groups, d_plan->ent_dst, d_plan->ent_tok,
                                              std::min(n_entries, kNExpert), n_entries, d_x, d_scr, d_rows_dev, st,
                                              ds::dev_moe_grid_groups(n_entries, kNExpert), kSwigluClamp, R);
                ds::launch_ds41_wsum_dev_all_hits(d_rows_dev, d_w, d_ids, d_plan, d_sh, R, kTopK, kNEmbd, d_out_dev, st);
            }
            CUDA_OK(cudaStreamSynchronize(st));
            std::vector<float> out(kNEmbd);
            CUDA_OK(cudaMemcpy(out.data(), d_out_dev + (size_t) target_pos * kNEmbd, kNEmbd * sizeof(float),
                               cudaMemcpyDeviceToHost));
            return out;
        };
        const std::vector<float> y_solo = run_pos(1, 0);
        const std::vector<float> y_batch = run_pos(16, 7);
        double max_pos_diff = 0.0, max_cpu_abs = 0.0, max_cpu_ref = 0.0;
        for (int i = 0; i < kNEmbd; ++i) {
            max_pos_diff = std::max(max_pos_diff, std::abs((double) y_solo[(size_t) i] - (double) y_batch[(size_t) i]));
            max_cpu_abs = std::max(max_cpu_abs, std::abs((double) y_solo[(size_t) i] - cpu_sum[(size_t) i]));
            max_cpu_ref = std::max(max_cpu_ref, std::abs(cpu_sum[(size_t) i]));
        }
        const double max_cpu_rel = max_cpu_ref > 0.0 ? max_cpu_abs / max_cpu_ref : 0.0;
        std::printf("ds41_dev_moe_parity: max_abs_vs_eager=%.3e max_pos_invariance=%.3e max_abs_vs_cpu=%.3e max_rel_vs_cpu=%.3e\n",
                    max_abs_vs_eager, max_pos_diff, max_cpu_abs, max_cpu_rel);
        CHECK(max_pos_diff == 0.0);
        CHECK(max_cpu_rel < 2e-3);
    }

    // 3. Fused GU+SwiGLU and Down+Out epilogue parity against independent unfused `exl3_expert_grouped` oracle
    //    (bit-exact): covers both `exl3_expert_grouped_v8` and `exl3_expert_grouped_v8_dev`, clamped (7.0f) and
    //    unclamped (0.0f), narrow-only (max_group_rows=4), multi-chunk wide + narrow tail (nc=0..17), multi-group
    //    striding (grid_groups < ng), and all four warp layouts NWARP in {4, 5, 6, 8} on BOTH GU+SwiGLU (varying
    //    n_embd) and Down+Out (varying n_ff with n_embd=2560 -> 20*15=300 >= 256).
    {
        constexpr int kCases[8][2] = {
            {512, kNFf},  {640, kNFf},  {768, kNFf},  {896, kNFf},   // NWARP={4,5,6,8} for fused GU+SwiGLU
            {2560, 512},  {2560, 640},  {2560, 768},  {2560, 896},   // NWARP={4,5,6,8} for fused Down+Out
        };
        constexpr int kNG = 20;
        constexpr int kStridedGrid = 15;
        constexpr int kMaxTok = 17;
        for (int wi = 0; wi < 8; ++wi) {
            const int ne_dim = kCases[wi][0];
            const int nf_dim = kCases[wi][1];
            const float lim = (wi & 1) ? 0.0f : kSwigluClamp;
            const bool narrow_only = ((wi & 3) == 1);
            std::vector<k::NativeExpertLayout> lays(kNG);
            std::vector<k::Exl3ExpertDesc> descs(kNG);
            std::vector<uint8_t*> blobs(kNG, nullptr);
            std::vector<unsigned long long> ptrs(kNG);
            std::vector<int32_t> gstart(kNG + 1), edst, etok, eeid, gui(kNG), di(kNG);
            std::vector<uint32_t> vo(kNG), doff(kNG);
            std::vector<int> gu_t(kNG), d_t(kNG);
            const size_t vbytes = cpu::exl3_vec_bytes(ne_dim, nf_dim);
            int ne_tot = 0, max_r = 0;
            for (int g = 0; g < kNG; ++g) {
                const int gn = kPoolRates[g % n_rates];
                const int dn = kPoolRates[(g * 3 + 2) % n_rates];
                gu_t[g] = cpu::kStqPairTypeBase + (gn - 24) / 2;
                d_t[g] = cpu::kStqPairTypeBase + (dn - 24) / 2;
                lays[g] = k::exl3_expert_layout(gu_t[g], d_t[g], ne_dim, nf_dim);
                descs[g] = k::exl3_expert_desc_pair1(gu_t[g], d_t[g], ne_dim, nf_dim);
                std::vector<uint8_t> hb(lays[g].bytes);
                const size_t tr = lays[g].bytes - vbytes;
                for (size_t i = 0; i < tr; ++i) hb[i] = (uint8_t) rng();
                std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.5f);
                uint8_t* vp = hb.data() + tr;
                const int dims[6] = {ne_dim, nf_dim, ne_dim, nf_dim, nf_dim, ne_dim};
                for (int m = 0; m < 6; ++m)
                    for (int i = 0; i < dims[m]; ++i, vp += 2)
                        put_f16(vp, ((rng() & 1u) ? -1.f : 1.f) * ((m & 1) ? sv(rng) : su(rng)));
                CUDA_OK(cudaMalloc(&blobs[g], lays[g].bytes));
                CUDA_OK(cudaMemcpy(blobs[g], hb.data(), lays[g].bytes, cudaMemcpyHostToDevice));
                ptrs[g] = (unsigned long long) blobs[g];
                vo[g] = (uint32_t) (lays[g].bytes - vbytes);
                doff[g] = (uint32_t) lays[g].down_off;
                gstart[g] = ne_tot;
                const int cnt = (g == kNG - 1) ? 0 : (narrow_only ? (1 + (g % 4)) : (1 + (g % kMaxTok)));
                max_r = std::max(max_r, cnt);
                for (int j = 0; j < cnt; ++j) {
                    edst.push_back(ne_tot);
                    etok.push_back(j);
                    eeid.push_back(g);
                    ++ne_tot;
                }
            }
            gstart[kNG] = ne_tot;
            // Reverse ent_dst on Down+Out cases to verify non-identity scatter indexing in fused down+out epilogue.
            if (wi >= 4) {
                for (int idx = 0; idx < ne_tot; ++idx) edst[idx] = ne_tot - 1 - idx;
                std::vector<int32_t> eeid_by_dst((size_t) ne_tot, 0);
                for (int g = 0; g < kNG; ++g)
                    for (int idx = gstart[g]; idx < gstart[g + 1]; ++idx) eeid_by_dst[(size_t) edst[idx]] = g;
                eeid = std::move(eeid_by_dst);
            }
            std::vector<k::Exl3RateBucket> gu_b, d_b;
            std::vector<uint8_t> gd(kNG, 0), dd(kNG, 0);
            for (int g0 = 0, gp = 0, dp = 0; g0 < kNG; ++g0) {
                if (!gd[g0]) {
                    const int off = gp;
                    for (int g = g0; g < kNG; ++g)
                        if (!gd[g] && gu_t[g] == gu_t[g0]) { gd[g] = 1; gui[gp++] = g; }
                    gu_b.push_back({gu_t[g0], off, gp - off, lays[g0].up_off});
                }
                if (!dd[g0]) {
                    const int off = dp;
                    for (int g = g0; g < kNG; ++g)
                        if (!dd[g] && d_t[g] == d_t[g0]) { dd[g] = 1; di[dp++] = g; }
                    d_b.push_back({d_t[g0], off, dp - off, 0});
                }
            }
            std::vector<float> hx((size_t) kMaxTok * ne_dim);
            for (float& v : hx) v = nd(rng);
            float *fx = nullptr, *fy_ref = nullptr, *fy_v8 = nullptr, *fy_dev = nullptr;
            void* fscr = nullptr;
            unsigned long long* fptr = nullptr;
            int32_t *fst = nullptr, *fng = nullptr, *fdst = nullptr, *ftok = nullptr, *feid = nullptr, *fgui = nullptr, *fdi = nullptr;
            uint32_t *fvo = nullptr, *fdo = nullptr;
            k::Exl3ExpertDesc* fdescs = nullptr;
            CUDA_OK(cudaMalloc(&fx, hx.size() * sizeof(float)));
            CUDA_OK(cudaMalloc(&fy_ref, (size_t) ne_tot * ne_dim * sizeof(float)));
            CUDA_OK(cudaMalloc(&fy_v8, (size_t) ne_tot * ne_dim * sizeof(float)));
            CUDA_OK(cudaMalloc(&fy_dev, (size_t) ne_tot * ne_dim * sizeof(float)));
            CUDA_OK(cudaMalloc(&fscr, k::exl3_expert_scratch_bytes(ne_tot, ne_dim, nf_dim)));
            CUDA_OK(cudaMalloc(&fptr, (size_t) kNG * sizeof(unsigned long long)));
            CUDA_OK(cudaMalloc(&fst, (size_t) (kNG + 1) * sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&fng, sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&fdst, (size_t) ne_tot * sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&ftok, (size_t) ne_tot * sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&feid, (size_t) ne_tot * sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&fgui, (size_t) kNG * sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&fdi, (size_t) kNG * sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&fvo, (size_t) kNG * sizeof(uint32_t)));
            CUDA_OK(cudaMalloc(&fdo, (size_t) kNG * sizeof(uint32_t)));
            CUDA_OK(cudaMalloc(&fdescs, (size_t) kNG * sizeof(k::Exl3ExpertDesc)));
            CUDA_OK(cudaMemcpy(fx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemset(fy_ref, 0, (size_t) ne_tot * ne_dim * sizeof(float)));
            CUDA_OK(cudaMemset(fy_v8, 0, (size_t) ne_tot * ne_dim * sizeof(float)));
            CUDA_OK(cudaMemset(fy_dev, 0, (size_t) ne_tot * ne_dim * sizeof(float)));
            for (int g = 0; g < kNG; ++g) {
                const int cnt = gstart[g + 1] - gstart[g];
                if (cnt == 0) continue;
                const int32_t st1[2] = {0, cnt}, ng1 = 1;
                CUDA_OK(cudaMemcpy(fptr, &ptrs[g], sizeof(unsigned long long), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(fst, st1, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(fng, &ng1, sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(fdst, edst.data() + gstart[g], (size_t) cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(ftok, etok.data() + gstart[g], (size_t) cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
                k::exl3_expert_grouped(lays[g], fptr, fst, fng, fdst, ftok, 1, cnt, fx, fscr, fy_ref, st, 1, lim);
            }
            const int32_t ng_all = kNG;
            CUDA_OK(cudaMemcpy(fptr, ptrs.data(), (size_t) kNG * sizeof(unsigned long long), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fst, gstart.data(), (size_t) (kNG + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fng, &ng_all, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fdst, edst.data(), (size_t) ne_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(ftok, etok.data(), (size_t) ne_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(feid, eeid.data(), (size_t) ne_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fgui, gui.data(), (size_t) kNG * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fdi, di.data(), (size_t) kNG * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fvo, vo.data(), (size_t) kNG * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fdo, doff.data(), (size_t) kNG * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(fdescs, descs.data(), (size_t) kNG * sizeof(k::Exl3ExpertDesc), cudaMemcpyHostToDevice));
            k::exl3_expert_grouped_v8(ne_dim, nf_dim, fptr, fst, fng, fdst, ftok, fvo, fdo, fgui, gu_b.data(),
                                      (int) gu_b.size(), fdi, d_b.data(), (int) d_b.size(), ne_tot, fx, fscr, fy_v8,
                                      st, lim, max_r);
            {
                k::PdlScope pdl(true);
                k::exl3_expert_grouped_v8_dev(ne_dim, nf_dim, fdescs, feid, fptr, fst, fng, fdst, ftok, kNG, ne_tot, fx,
                                              fscr, fy_dev, st, (wi & 1) ? kStridedGrid : kNG, lim, max_r);
            }
            std::vector<float> hy_ref((size_t) ne_tot * ne_dim), hy_v8((size_t) ne_tot * ne_dim), hy_dev((size_t) ne_tot * ne_dim);
            CUDA_OK(cudaMemcpyAsync(hy_ref.data(), fy_ref, hy_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_OK(cudaMemcpyAsync(hy_v8.data(), fy_v8, hy_v8.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_OK(cudaMemcpyAsync(hy_dev.data(), fy_dev, hy_dev.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_OK(cudaStreamSynchronize(st));
            CHECK(std::memcmp(hy_ref.data(), hy_v8.data(), hy_ref.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(hy_ref.data(), hy_dev.data(), hy_ref.size() * sizeof(float)) == 0);
            for (uint8_t* p : blobs) cudaFree(p);
            cudaFree(fx); cudaFree(fy_ref); cudaFree(fy_v8); cudaFree(fy_dev); cudaFree(fscr);
            cudaFree(fptr); cudaFree(fst); cudaFree(fng); cudaFree(fdst); cudaFree(ftok);
            cudaFree(feid); cudaFree(fgui); cudaFree(fdi); cudaFree(fvo); cudaFree(fdo); cudaFree(fdescs);
        }
    }

    // 3b. Whole-stage-style graph (zero conditional nodes) with device-side `d_max_group_rows` wide early-exit guard:
    //     captures once with `wide_cond_gu = 0, wide_cond_dn = 0, d_max_group_rows = &d_plan->max_group_rows`,
    //     asserts the captured graph contains zero `cudaGraphNodeTypeConditional` nodes, and replays both
    //     `max_group_rows <= 4` (early exit) and `max_group_rows > 4` (wide execution) bit-exact vs eager!
    {
        constexpr int R = 16;
        const int n_entries = R * kTopK;
        const int cap_groups = std::min(n_entries, kNExpert);
        const int grid_groups = ds::dev_moe_grid_groups(n_entries, kNExpert);
        CUDA_OK(cudaMemcpy(d_ptab, h_ptab_all.data(), (size_t) kNExpert * sizeof(uint64_t), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        {
            k::PdlScope pdl(true, /*first_plain=*/true);
            ds::launch_ds41_dev_moe_plan(d_ids, n_entries, kTopK, d_ptab, kNExpert, d_plan, d_ids_map, d_gen,
                                         d_status_map, st, /*wide_cond_gu=*/0ull, /*wide_cond_dn=*/0ull);
            k::exl3_expert_grouped_v8_dev(kNEmbd, kNFf, d_descs, d_ids, d_plan->grp_ptr, d_plan->grp_start,
                                          &d_plan->n_groups, d_plan->ent_dst, d_plan->ent_tok, cap_groups, n_entries,
                                          d_x, d_scr, d_rows_dev, st, grid_groups, kSwigluClamp, R,
                                          /*wide_cond_gu=*/0ull, /*wide_cond_dn=*/0ull, &d_plan->max_group_rows);
            ds::launch_ds41_wsum_dev_all_hits(d_rows_dev, d_w, d_ids, d_plan, d_sh, R, kTopK, kNEmbd, d_out_dev, st);
        }
        CUDA_OK(cudaStreamEndCapture(st, &graph));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        size_t n_nodes = 0;
        CUDA_OK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
        std::vector<cudaGraphNode_t> nodes(n_nodes);
        if (n_nodes > 0) CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &n_nodes));
        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType nt = cudaGraphNodeTypeEmpty;
            CUDA_OK(cudaGraphNodeGetType(node, &nt));
            CHECK(nt != cudaGraphNodeTypeConditional);
        }
#endif
        CUDA_OK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        CUDA_OK(cudaGraphDestroy(graph));

        for (int scenario = 0; scenario < 2; ++scenario) {
            std::vector<int32_t> h_ids((size_t) n_entries);
            if (scenario == 0) {
                // Strictly max_group_rows <= 4: exercises device-side wide early exit.
                for (int t = 0; t < R; ++t)
                    for (int j = 0; j < kTopK; ++j)
                        h_ids[(size_t) (t * kTopK + j)] = (t * kTopK + j) % kNExpert;
            } else {
                // Hot experts (> 4 and > 8 rows): exercises wide kernels through the same graph.
                for (int t = 0; t < R; ++t)
                    for (int j = 0; j < kTopK; ++j)
                        h_ids[(size_t) (t * kTopK + j)] = j < 2 ? j : ((t * kTopK + j) % kNExpert);
            }
            std::vector<float> sentinel((size_t) R * kNEmbd, -9999.5f);
            CUDA_OK(cudaMemcpyAsync(d_out_dev, sentinel.data(), sentinel.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, st));
            CUDA_OK(cudaMemcpyAsync(d_ids, h_ids.data(), (size_t) n_entries * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st));
            gen = ds::dev_moe_next_gen(gen);
            CUDA_OK(cudaMemcpyAsync(d_gen, &gen, sizeof(uint32_t), cudaMemcpyHostToDevice, st));
            CUDA_OK(cudaGraphLaunch(exec, st));
            CUDA_OK(cudaStreamSynchronize(st));

            ds::Ds41DevMoePlan h_plan{};
            CUDA_OK(cudaMemcpy(&h_plan, d_plan, sizeof(h_plan), cudaMemcpyDeviceToHost));
            CHECK(scenario == 0 ? h_plan.max_group_rows <= 4 : h_plan.max_group_rows > 4);
            std::vector<float> got((size_t) R * kNEmbd), ref((size_t) R * kNEmbd);
            CUDA_OK(cudaMemcpy(got.data(), d_out_dev, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Eager reference (d_max_group_rows = nullptr) must match bit for bit.
            k::exl3_expert_grouped_v8_dev(kNEmbd, kNFf, d_descs, d_ids, d_plan->grp_ptr, d_plan->grp_start,
                                          &d_plan->n_groups, d_plan->ent_dst, d_plan->ent_tok, cap_groups, n_entries,
                                          d_x, d_scr, d_rows_ref, st, grid_groups, kSwigluClamp, R);
            ds::launch_ds41_wsum_dev_all_hits(d_rows_ref, d_w, d_ids, d_plan, d_sh, R, kTopK, kNEmbd, d_out_ref, st);
            CUDA_OK(cudaStreamSynchronize(st));
            CUDA_OK(cudaMemcpy(ref.data(), d_out_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
    }

    // 3c. 2-layer folded lookahead prep GPU parity vs CPU reference, token-position invariance, and graph capture.
    {
        std::vector<float> h_nw((size_t) kNEmbd);
        for (int i = 0; i < kNEmbd; ++i) h_nw[(size_t) i] = 0.5f + 0.5f * std::sin((float) i * 0.017f);
        float *d_nw = nullptr, *d_prep = nullptr;
        CUDA_OK(cudaMalloc(&d_nw, h_nw.size() * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_prep, (size_t) 16 * kNEmbd * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice));
        double max_prep_err = 0.0;
        for (int R : {1, 4, 16}) {
            std::vector<float> ref((size_t) R * kNEmbd), got((size_t) R * kNEmbd);
            ds::dev_moe_folded_lookahead_prep_ref(h_x.data(), h_sh.data(), h_nw.data(), R, kNEmbd, 1e-6f, 1.0f, ref.data());
            ds::launch_ds41_folded_lookahead_prep(d_x, d_sh, d_nw, R, kNEmbd, 1e-6f, 1.0f, d_prep, st);
            CUDA_OK(cudaStreamSynchronize(st));
            CUDA_OK(cudaMemcpy(got.data(), d_prep, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ref.size(); ++i)
                max_prep_err = std::max(max_prep_err, std::abs((double) got[i] - (double) ref[i]));
        }
        CHECK(max_prep_err < 1e-5);
        std::vector<float> t1(kNEmbd), tg(kNEmbd);
        ds::launch_ds41_folded_lookahead_prep(d_x + (size_t) 7 * kNEmbd, d_sh + (size_t) 7 * kNEmbd, d_nw, 1, kNEmbd,
                                              1e-6f, 1.0f, d_prep, st);
        CUDA_OK(cudaMemcpyAsync(t1.data(), d_prep, t1.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        cudaGraph_t pg = nullptr;
        cudaGraphExec_t pe_exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        ds::launch_ds41_folded_lookahead_prep(d_x, d_sh, d_nw, 16, kNEmbd, 1e-6f, 1.0f, d_prep, st);
        CUDA_OK(cudaStreamEndCapture(st, &pg));
        size_t pnodes = 0;
        CUDA_OK(cudaGraphGetNodes(pg, nullptr, &pnodes));
        std::vector<cudaGraphNode_t> pn(pnodes);
        if (pnodes > 0) CUDA_OK(cudaGraphGetNodes(pg, pn.data(), &pnodes));
        for (cudaGraphNode_t n : pn) {
            cudaGraphNodeType nt = cudaGraphNodeTypeEmpty;
            CUDA_OK(cudaGraphNodeGetType(n, &nt));
            CHECK(nt == cudaGraphNodeTypeKernel);
        }
        CUDA_OK(cudaGraphInstantiateWithFlags(&pe_exec, pg, 0));
        CUDA_OK(cudaGraphDestroy(pg));
        CUDA_OK(cudaGraphLaunch(pe_exec, st));
        CUDA_OK(cudaMemcpyAsync(tg.data(), d_prep + (size_t) 7 * kNEmbd, tg.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        CUDA_OK(cudaStreamSynchronize(st));
        CHECK(std::memcmp(t1.data(), tg.data(), t1.size() * sizeof(float)) == 0);
        CUDA_OK(cudaGraphExecDestroy(pe_exec));
        cudaFree(d_nw); cudaFree(d_prep);
    }

    // 3d. Progressive `[gate+up+vec]` / `[down]` PCIe miss overlap parity vs non-progressive `exl3_expert_grouped_v8`.
    {
        constexpr int R = 4;
        const PoolExpert& pe0 = pool[0];
        const PoolExpert& pe1 = pool[1];
        const size_t vec_b = cpu::exl3_vec_bytes(kNEmbd, kNFf);
        const auto sp0 = ds::dev_moe_plan_progressive_split(pe0.lay.bytes, pe0.lay.down_off, vec_b);
        const auto sp1 = ds::dev_moe_plan_progressive_split(pe1.lay.bytes, pe1.lay.down_off, vec_b);
        CHECK(sp0.valid && sp1.valid);
        uint8_t *h_b0 = nullptr, *h_b1 = nullptr, *d_b0 = nullptr, *d_b1 = nullptr;
        CUDA_OK(cudaHostAlloc(&h_b0, pe0.lay.bytes, cudaHostAllocDefault));
        CUDA_OK(cudaHostAlloc(&h_b1, pe1.lay.bytes, cudaHostAllocDefault));
        std::memcpy(h_b0, pe0.host_blob.data(), pe0.lay.bytes);
        std::memcpy(h_b1, pe1.host_blob.data(), pe1.lay.bytes);
        CUDA_OK(cudaMalloc(&d_b0, pe0.lay.bytes));
        CUDA_OK(cudaMalloc(&d_b1, pe1.lay.bytes));
        CUDA_OK(cudaMemset(d_b0, 0xA5, pe0.lay.bytes));
        CUDA_OK(cudaMemset(d_b1, 0xA5, pe1.lay.bytes));
        cudaStream_t fetch_st = nullptr;
        cudaEvent_t gu_ev = nullptr, dn_ev = nullptr;
        CUDA_OK(cudaStreamCreateWithFlags(&fetch_st, cudaStreamNonBlocking));
        CUDA_OK(cudaEventCreateWithFlags(&gu_ev, cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&dn_ev, cudaEventDisableTiming));
        CUDA_OK(cudaMemcpyAsync(d_b0, h_b0, (size_t) sp0.gu_bytes, cudaMemcpyHostToDevice, fetch_st));
        CUDA_OK(cudaMemcpyAsync(d_b0 + sp0.tail_off, h_b0 + sp0.tail_off, (size_t) sp0.tail_bytes, cudaMemcpyHostToDevice, fetch_st));
        CUDA_OK(cudaMemcpyAsync(d_b1, h_b1, (size_t) sp1.gu_bytes, cudaMemcpyHostToDevice, fetch_st));
        CUDA_OK(cudaMemcpyAsync(d_b1 + sp1.tail_off, h_b1 + sp1.tail_off, (size_t) sp1.tail_bytes, cudaMemcpyHostToDevice, fetch_st));
        CUDA_OK(cudaEventRecord(gu_ev, fetch_st));
        CUDA_OK(cudaMemcpyAsync(d_b0 + sp0.down_off, h_b0 + sp0.down_off, (size_t) sp0.down_bytes, cudaMemcpyHostToDevice, fetch_st));
        CUDA_OK(cudaMemcpyAsync(d_b1 + sp1.down_off, h_b1 + sp1.down_off, (size_t) sp1.down_bytes, cudaMemcpyHostToDevice, fetch_st));
        CUDA_OK(cudaEventRecord(dn_ev, fetch_st));
        unsigned long long ptrs[2] = {(unsigned long long) d_b0, (unsigned long long) d_b1};
        int32_t gstart[3] = {0, R, 2 * R}, ng_val = 2, dst_a[2 * R], tok_a[2 * R], gidx[2] = {0, 1};
        for (int t = 0; t < R; ++t) { dst_a[t] = t; tok_a[t] = t; dst_a[R + t] = R + t; tok_a[R + t] = t; }
        uint32_t vo[2] = {(uint32_t) sp0.tail_off, (uint32_t) sp1.tail_off};
        uint32_t dno[2] = {(uint32_t) sp0.down_off, (uint32_t) sp1.down_off};
        k::Exl3RateBucket gu_b[2] = {{pe0.gu_type, 0, 1, pe0.lay.up_off}, {pe1.gu_type, 1, 1, pe1.lay.up_off}};
        k::Exl3RateBucket d_b[2] = {{pe0.d_type, 0, 1, 0}, {pe1.d_type, 1, 1, 0}};
        unsigned long long* dp_ptr = nullptr;
        int32_t *dp_st = nullptr, *dp_ng = nullptr, *dp_dst = nullptr, *dp_tok = nullptr, *dp_idx = nullptr;
        uint32_t *dp_vo = nullptr, *dp_dno = nullptr;
        CUDA_OK(cudaMalloc(&dp_ptr, sizeof(ptrs))); CUDA_OK(cudaMalloc(&dp_st, sizeof(gstart)));
        CUDA_OK(cudaMalloc(&dp_ng, sizeof(ng_val))); CUDA_OK(cudaMalloc(&dp_dst, sizeof(dst_a)));
        CUDA_OK(cudaMalloc(&dp_tok, sizeof(tok_a))); CUDA_OK(cudaMalloc(&dp_idx, sizeof(gidx)));
        CUDA_OK(cudaMalloc(&dp_vo, sizeof(vo))); CUDA_OK(cudaMalloc(&dp_dno, sizeof(dno)));
        CUDA_OK(cudaMemcpyAsync(dp_ptr, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemcpyAsync(dp_st, gstart, sizeof(gstart), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemcpyAsync(dp_ng, &ng_val, sizeof(ng_val), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemcpyAsync(dp_dst, dst_a, sizeof(dst_a), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemcpyAsync(dp_tok, tok_a, sizeof(tok_a), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemcpyAsync(dp_idx, gidx, sizeof(gidx), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemcpyAsync(dp_vo, vo, sizeof(vo), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemcpyAsync(dp_dno, dno, sizeof(dno), cudaMemcpyHostToDevice, st));
        CUDA_OK(cudaMemsetAsync(d_rows_dev, 0, (size_t) (2 * R) * kNEmbd * sizeof(float), st));
        CUDA_OK(cudaMemsetAsync(d_rows_ref, 0, (size_t) (2 * R) * kNEmbd * sizeof(float), st));
        CUDA_OK(cudaStreamWaitEvent(st, gu_ev, 0));
        k::exl3_expert_grouped_v8(kNEmbd, kNFf, dp_ptr, dp_st, dp_ng, dp_dst, dp_tok, dp_vo, dp_dno, dp_idx, gu_b, 2,
                                  dp_idx, d_b, 2, 2 * R, d_x, d_scr, d_rows_dev, st, kSwigluClamp, R, (void*) dn_ev);
        unsigned long long ref_ptrs[2] = {(unsigned long long) pe0.dev_blob, (unsigned long long) pe1.dev_blob};
        CUDA_OK(cudaMemcpyAsync(dp_ptr, ref_ptrs, sizeof(ref_ptrs), cudaMemcpyHostToDevice, st));
        k::exl3_expert_grouped_v8(kNEmbd, kNFf, dp_ptr, dp_st, dp_ng, dp_dst, dp_tok, dp_vo, dp_dno, dp_idx, gu_b, 2,
                                  dp_idx, d_b, 2, 2 * R, d_x, d_scr, d_rows_ref, st, kSwigluClamp, R, nullptr);
        CUDA_OK(cudaStreamSynchronize(st));
        std::vector<float> got_p((size_t) (2 * R) * kNEmbd), ref_p((size_t) (2 * R) * kNEmbd);
        CUDA_OK(cudaMemcpy(got_p.data(), d_rows_dev, got_p.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ref_p.data(), d_rows_ref, ref_p.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(got_p.data(), ref_p.data(), got_p.size() * sizeof(float)) == 0);
        cudaFree(dp_ptr); cudaFree(dp_st); cudaFree(dp_ng); cudaFree(dp_dst); cudaFree(dp_tok);
        cudaFree(dp_idx); cudaFree(dp_vo); cudaFree(dp_dno);
        cudaEventDestroy(gu_ev); cudaEventDestroy(dn_ev); cudaStreamDestroy(fetch_st);
        cudaFree(d_b0); cudaFree(d_b1); cudaFreeHost(h_b0); cudaFreeHost(h_b1);
    }

    // 4. Optional microbench (--bench): DS41 5120x2304 K=6 fused v8_dev latency across T = {1, 4, 8, 16, 32, 48}.
    if (do_bench) {
        CUDA_OK(cudaMemcpy(d_ptab, h_ptab_all.data(), (size_t) kNExpert * sizeof(uint64_t), cudaMemcpyHostToDevice));
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_OK(cudaEventCreate(&ev0));
        CUDA_OK(cudaEventCreate(&ev1));
        for (int R : {1, 4, 8, 16, 32, 48}) {
            const int n_entries = R * kTopK;
            const int cap_groups = std::min(n_entries, kNExpert);
            const int grid_groups = ds::dev_moe_grid_groups(n_entries, kNExpert);
            std::vector<int32_t> bids((size_t) n_entries);
            for (int t = 0; t < R; ++t)
                for (int j = 0; j < kTopK; ++j)
                    bids[(size_t) (t * kTopK + j)] = (t * kTopK + j) % kNExpert;
            CUDA_OK(cudaMemcpy(d_ids, bids.data(), bids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            gen = ds::dev_moe_next_gen(gen);
            CUDA_OK(cudaMemcpy(d_gen, &gen, sizeof(uint32_t), cudaMemcpyHostToDevice));
            ds::launch_ds41_dev_moe_plan(d_ids, n_entries, kTopK, d_ptab, kNExpert, d_plan, d_ids_map, d_gen,
                                         d_status_map, st);
            CUDA_OK(cudaStreamSynchronize(st));
            auto run_once = [&]() {
                k::PdlScope pdl(true);
                k::exl3_expert_grouped_v8_dev(kNEmbd, kNFf, d_descs, d_ids, d_plan->grp_ptr, d_plan->grp_start,
                                              &d_plan->n_groups, d_plan->ent_dst, d_plan->ent_tok, cap_groups,
                                              n_entries, d_x, d_scr, d_rows_dev, st, grid_groups, kSwigluClamp, R);
            };
            for (int i = 0; i < 15; ++i) run_once();
            constexpr int kIters = 100;
            CUDA_OK(cudaEventRecord(ev0, st));
            for (int i = 0; i < kIters; ++i) run_once();
            CUDA_OK(cudaEventRecord(ev1, st));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            std::printf("bench ds41 v8_dev T=%2d (entries=%3d, gg=%3d, scr=%.2f MiB): %7.1f us/call\n",
                        R, n_entries, grid_groups, (double) k::exl3_expert_scratch_bytes(n_entries, kNEmbd, kNFf) / (1024.0 * 1024.0),
                        1e3 * (double) ms / kIters);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    for (PoolExpert& pe : pool) cudaFree(pe.dev_blob);
    cudaFreeHost(h_ids_map);
    cudaFreeHost(h_status_map);
    cudaFree(d_descs);
    cudaFree(d_ptab);
    cudaFree(d_plan);
    cudaFree(d_gen);
    cudaFree(d_eager_plan);
    cudaFree(d_ids);
    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_sh);
    cudaFree(d_rows_dev);
    cudaFree(d_rows_ref);
    cudaFree(d_out_dev);
    cudaFree(d_out_ref);
    cudaFree(d_scr);
    cudaStreamDestroy(st);

    if (g_fail != 0) {
        std::fprintf(stderr, "ds41_dev_moe_parity: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_dev_moe_parity: ok\n");
    return 0;
}
