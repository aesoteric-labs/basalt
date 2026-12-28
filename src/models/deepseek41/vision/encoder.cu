// DeepSeek-V4.1 vision encoder on one CUDA device. Weights stay bf16 as stored; the residual stream, attention
// accumulation and aligner output are fp32; the inputs of the products are bf16. Attention runs as a single tiled
// online-softmax kernel across all heads without materializing the O(N^2) score matrix. The graph follows llama.cpp's
// mtmd deepseek4v encoder (MIT).
#include "basalt/core/device_copy.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::models::deepseek41 {

namespace {

constexpr int E = 1024, F = 2816, H = 16, D = 64, QKV = 3 * E, MERGED = 9 * E;

__global__ void k_rmsnorm(const float* x, const float* w, __nv_bfloat16* ob, float* of, float eps) {
    __shared__ float red[8];
    const float* r = x + (size_t) blockIdx.x * E;
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) s += r[i] * r[i];
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float inv = (isfinite(t) && t >= 0.f) ? rsqrtf(t / E + eps) : 0.f;
    for (int i = threadIdx.x; i < E; i += 256) {
        const float v = r[i] * inv * w[i];
        if (ob) ob[(size_t) blockIdx.x * E + i] = __float2bfloat16(v);
        if (of) of[(size_t) blockIdx.x * E + i] = v;
    }
}

// g [n][3072] + bias -> q, k (rotated), v; all [n][1024] fp32. Pair p of a head turns (x[p], x[p + 32]); pairs 0..15
// use the patch row, 16..31 the patch column, each with frequencies 10000^(-e/16).
__global__ void k_qkv(const float* g, const float* bias, float* q, float* k, float* v, int n, int gx) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * E) return;
    const int t = (int) (idx / E), c = (int) (idx % E);
    const int h = c / D, p = c % D;
    const float* row = g + (size_t) t * QKV;
    v[idx] = row[2 * E + c] + bias[2 * E + c];
    if (p >= 32) return;
    const int e = p & 15;
    const float pos = (float) (p < 16 ? t / gx : t % gx);
    const float theta = pos * powf(10000.f, -(float) e / 16.f);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    for (int which = 0; which < 2; ++which) {
        const int base = which * E + h * D;
        const float x0 = row[base + p] + bias[base + p], x1 = row[base + p + 32] + bias[base + p + 32];
        float* o = (which ? k : q) + (size_t) t * E + h * D;
        o[p] = x0 * cs - x1 * sn;
        o[p + 32] = x0 * sn + x1 * cs;
    }
}

constexpr int kAttnBQ = 4;
constexpr int kAttnBKV = 32;
constexpr int kAttnPad = D + 1;

// Tiled online-softmax multi-head self-attention for head h over query rows [q_block * kAttnBQ, ...).
// Each warp owns one query row (two D-elements per lane); K and V tiles are staged in shared memory so the O(N^2)
// score matrix is never materialized in global memory.
__device__ __forceinline__ void vision_flash_attn_stage(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ ao, int n, int q_block, int h) {
    __shared__ float sK[kAttnBKV][kAttnPad];
    __shared__ float sV[kAttnBKV][kAttnPad];
    __shared__ float sP[kAttnBQ][kAttnBKV];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qi = q_block * kAttnBQ + warp;
    const int head_off = h * D;

    float q0 = 0.f, q1 = 0.f;
    if (qi < n) {
        const float* qr = q + (size_t) qi * E + head_off;
        q0 = qr[lane];
        q1 = qr[lane + 32];
    }

    float acc0 = 0.f, acc1 = 0.f;
    float m_i = -INFINITY;
    float l_i = 0.f;
    constexpr float kScale = 0.125f;   // 1 / sqrt(64)

    for (int k0 = 0; k0 < n; k0 += kAttnBKV) {
        const int tile = (k0 + kAttnBKV <= n) ? kAttnBKV : (n - k0);
        for (int idx = tid; idx < tile * D; idx += kAttnBQ * 32) {
            const int r = idx / D;
            const int d = idx % D;
            const size_t off = (size_t) (k0 + r) * E + head_off + d;
            sK[r][d] = k[off];
            sV[r][d] = v[off];
        }
        __syncthreads();

        if (qi < n) {
            for (int j = 0; j < tile; ++j) {
                float dot = q0 * sK[j][lane] + q1 * sK[j][lane + 32];
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
                if (lane == 0) {
                    const float sc = dot * kScale;
                    sP[warp][j] = isfinite(sc) ? sc : -INFINITY;
                }
            }
            __syncwarp();

            const float s_val = (lane < tile) ? sP[warp][lane] : -INFINITY;
            float m_tile = s_val;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, m));

            const float m_new = fmaxf(m_i, m_tile);
            const bool valid_max = isfinite(m_new);
            const float alpha = (valid_max && isfinite(m_i)) ? expf(m_i - m_new) : 0.f;
            const float p_val = (valid_max && lane < tile && isfinite(s_val)) ? expf(s_val - m_new) : 0.f;
            sP[warp][lane] = p_val;
            __syncwarp();

            float l_tile = p_val;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, m);

            acc0 *= alpha;
            acc1 *= alpha;
            l_i = l_i * alpha + l_tile;
            m_i = m_new;

            for (int j = 0; j < tile; ++j) {
                const float w = sP[warp][j];
                acc0 = fmaf(w, sV[j][lane], acc0);
                acc1 = fmaf(w, sV[j][lane + 32], acc1);
            }
        }
        __syncthreads();
    }

    if (qi < n) {
        const float inv_l = (l_i > 0.f && isfinite(l_i)) ? (1.f / l_i) : 0.f;
        float* out_r = ao + (size_t) qi * E + head_off;
        out_r[lane] = acc0 * inv_l;
        out_r[lane + 32] = acc1 * inv_l;
    }
}

__global__ void __launch_bounds__(kAttnBQ * 32)
k_flash_attn(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
             float* __restrict__ ao, int n) {
    vision_flash_attn_stage(q, k, v, ao, n, (int) blockIdx.x, (int) blockIdx.y);
}

__global__ void k_to_bf16(const float* a, __nv_bfloat16* b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2bfloat16(a[i]);
}

// x[t][c] += g[t][c] (+ bias[c])
__global__ void k_residual(float* x, const float* g, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += g[i] + (bias ? bias[i % cols] : 0.f);
}

__global__ void k_bias_add(float* x, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[i % cols];
}

__global__ void k_swiglu(const float* gate, const float* up, __nv_bfloat16* y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = gate[i], u = up[i];
        if (!isfinite(a) || !isfinite(u)) {
            y[i] = __float2bfloat16(0.f);
            return;
        }
        const float sig = a >= 0.f ? (1.f / (1.f + __expf(-a))) : (__expf(a) / (1.f + __expf(a)));
        y[i] = __float2bfloat16(a * sig * u);
    }
}

// merged row (oy, ox), column c * 9 + ky * 3 + kx = the ViT output of patch (oy*3 + ky, ox*3 + kx), zero past the grid
__global__ void k_merge(const float* y, __nv_bfloat16* out, int gx, int gy, int lw, int lh) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) lw * lh * MERGED) return;
    const int col = (int) (i % MERGED);
    const size_t row = i / MERGED;
    const int oy = (int) (row / lw), ox = (int) (row % lw);
    const int c = col / 9, ky = (col % 9) / 3, kx = col % 3;
    const int py = oy * 3 + ky, px = ox * 3 + kx;
    out[i] = __float2bfloat16(py < gy && px < gx ? y[((size_t) py * gx + px) * E + c] : 0.f);
}

// h = bf16(gelu_erf(g + bias))
__global__ void k_gelu(const float* g, const float* bias, __nv_bfloat16* y, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = g[i] + bias[i % cols];
        y[i] = __float2bfloat16(isfinite(a) ? (0.5f * a * (1.f + erff(a * 0.70710678118654752f))) : 0.f);
    }
}

// block rows: START, then lh rows of (lw merged rows, NEWLINE), END
__global__ void k_assemble(const float* aligned, const float* start, const float* end, const float* nl, float* out,
                           int lw, int lh, int width) {
    const int r = blockIdx.x;
    const float* src;
    if (r == 0) src = start;
    else if (r == lh * (lw + 1) + 1) src = end;
    else {
        const int j = r - 1, row = j / (lw + 1), col = j % (lw + 1);
        src = col == lw ? nl : aligned + ((size_t) row * lw + col) * width;
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[(size_t) r * width + i] = src[i];
}

}  // namespace

struct VisionEncoder::Impl {
    int layers = 0, proj = 0, cap = 0, ng_cap = 0, tok_cap = 0;
    float eps = 1e-6f;
    cublasHandle_t blas = nullptr;   // borrowed from the VisionBlas
    struct Layer {
        float *ln1, *ln2, *bqkv, *bo;
        __nv_bfloat16 *wqkv, *wo, *wgate, *wup, *wdown;
    };
    std::vector<Layer> L;
    std::vector<void*> owned;
    float *wpatch = nullptr, *bpatch = nullptr, *postw = nullptr, *b1 = nullptr, *b2 = nullptr, *start = nullptr, *endv = nullptr, *nl = nullptr;
    __nv_bfloat16 *w1 = nullptr, *w2 = nullptr;
    std::vector<void*> work;
    float *d_rows = nullptr, *x = nullptr, *g = nullptr, *g2 = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr,
          *y = nullptr, *aout = nullptr, *dout = nullptr;
    __nv_bfloat16 *act = nullptr, *mrg = nullptr, *h1 = nullptr;
    std::string err;

    ~Impl() {
        for (void* p : owned) cudaFree(p);
        for (void* p : work) cudaFree(p);
    }

    // A failed cudaMalloc stays the thread's last error, which the next launch check would read as its own: it is cleared.
    template <class T>
    T* upload(const basalt::vision::TensorRef* t) {
        void* p = nullptr;
        if (cudaMalloc(&p, t->bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        owned.push_back(p);
        if (basalt::core::device_copy(p, t->data, t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        return (T*) p;
    }
    template <class T>
    T* alloc(T*& slot, size_t count) {
        void* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        work.push_back(p);
        return slot = (T*) p;
    }

    // Y[M][N] = X[M][K] . W[N][K]^T with arbitrary row strides
    bool gemm(cudaDataType ta, const void* X, int ldx, const void* W, int ldw, float* Y, int ldy, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, ta, ldw, X, ta, ldx, &zero, Y, CUDA_R_32F, ldy,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }

    bool load(const basalt::vision::Mmproj& m, std::string& e) {
        using basalt::vision::TensorRef;
        const auto& hp = m.hp();
        if (hp.embd != E || hp.heads != H || hp.ffn != F || hp.patch != kVisionPatch || hp.merge != 3 || hp.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        layers = hp.layers;
        proj = hp.proj;
        eps = hp.eps;
        auto need = [&](const std::string& n, uint32_t type, int64_t elems) -> const TensorRef* {
            return m.need(n, type, elems, e);
        };
        auto f32 = [&](const std::string& n, int64_t elems) -> float* {
            const TensorRef* t = need(n, 0, elems);
            return t ? upload<float>(t) : nullptr;
        };
        auto bf = [&](const std::string& n, int64_t elems) -> __nv_bfloat16* {
            const TensorRef* t = need(n, 30, elems);
            return t ? upload<__nv_bfloat16>(t) : nullptr;
        };
        wpatch = f32("v.patch_embd.weight", (int64_t) E * kVisionPatchValues);
        bpatch = f32("v.patch_embd.bias", E);
        postw = f32("v.post_ln.weight", E);
        w1 = bf("mm.1.weight", (int64_t) MERGED * proj);
        b1 = f32("mm.1.bias", proj);
        w2 = bf("mm.2.weight", (int64_t) proj * proj);
        b2 = f32("mm.2.bias", proj);
        start = f32("v.token_embd.img_start", proj);
        endv = f32("v.token_embd.img_end", proj);
        nl = f32("v.image_newline", proj);
        if (!wpatch || !bpatch || !postw || !w1 || !b1 || !w2 || !b2 || !start || !endv || !nl) return false;
        L.assign(layers, {});
        for (int i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Layer& y = L[i];
            y.ln1 = f32(p + "ln1.weight", E);
            y.ln2 = f32(p + "ln2.weight", E);
            y.bqkv = f32(p + "attn_qkv.bias", QKV);
            y.bo = f32(p + "attn_out.bias", E);
            y.wqkv = bf(p + "attn_qkv.weight", (int64_t) QKV * E);
            y.wo = bf(p + "attn_out.weight", (int64_t) E * E);
            y.wgate = bf(p + "ffn_gate.weight", (int64_t) F * E);
            y.wup = bf(p + "ffn_up.weight", (int64_t) F * E);
            y.wdown = bf(p + "ffn_down.weight", (int64_t) E * F);
            if (!y.ln1 || !y.ln2 || !y.bqkv || !y.bo || !y.wqkv || !y.wo || !y.wgate || !y.wup || !y.wdown) return false;
        }
        return true;
    }

    void drop_work() {
        for (void* p : work) cudaFree(p);
        work.clear();
        d_rows = x = g = g2 = q = k = v = ao = y = aout = dout = nullptr;
        act = mrg = h1 = nullptr;
        cap = ng_cap = tok_cap = 0;
    }

    // Grows the work buffers to hold n patches, ng merged cells and ntok block rows; on failure none are held, so a retry
    // after the caller made room allocates them all again.
    bool ensure(int n, int ng, int ntok) {
        if (n <= cap && ng <= ng_cap && ntok <= tok_cap) return true;
        const int want = std::max(n, cap), want_ng = std::max(ng, ng_cap), want_tok = std::max(ntok, tok_cap);
        drop_work();
        const size_t N = want;
        const bool ok = alloc(d_rows, N * kVisionPatchValues) && alloc(x, N * E) && alloc(g, N * QKV) && alloc(g2, N * F) &&
                        alloc(q, N * E) && alloc(k, N * E) && alloc(v, N * E) && alloc(ao, N * E) &&
                        alloc(y, N * E) && alloc(act, N * F) && alloc(aout, (size_t) want_ng * proj) &&
                        alloc(mrg, (size_t) want_ng * MERGED) && alloc(h1, (size_t) want_ng * proj) &&
                        alloc(dout, (size_t) want_tok * proj);
        if (!ok) {
            drop_work();
            return false;
        }
        cap = want;
        ng_cap = want_ng;
        tok_cap = want_tok;
        return true;
    }

    // The bytes ensure(n, ng, ntok) holds.
    size_t work_bytes(int n, int ng, int ntok) const {
        const size_t N = n;
        return N * kVisionPatchValues * sizeof(float) + N * (6 * E + QKV + F) * sizeof(float) + N * F * sizeof(__nv_bfloat16) +
               (size_t) ng * proj * sizeof(float) + (size_t) ng * (MERGED + proj) * sizeof(__nv_bfloat16) +
               (size_t) ntok * proj * sizeof(float);
    }
};

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::width() const { return impl_->proj; }

struct VisionBlas::Impl {
    static constexpr size_t kWorkspaceBytes = 4u << 20;
    cublasHandle_t blas = nullptr;
    void* ws = nullptr;
    ~Impl() {
        if (blas) {
            (void) cublasSetWorkspace(blas, nullptr, 0);
            cublasDestroy(blas);
        }
        if (ws) cudaFree(ws);
    }
};

VisionBlas::VisionBlas() : impl_(new Impl) {}
VisionBlas::~VisionBlas() = default;

bool VisionBlas::open(std::string& err) {
    if (impl_->blas) return true;
    if (cublasCreate(&impl_->blas) != CUBLAS_STATUS_SUCCESS) {
        impl_->blas = nullptr;
        err = "cannot create the product handle";
        return false;
    }
    if (cudaMalloc(&impl_->ws, Impl::kWorkspaceBytes) != cudaSuccess ||
        cublasSetWorkspace(impl_->blas, impl_->ws, Impl::kWorkspaceBytes) != CUBLAS_STATUS_SUCCESS) {
        (void) cublasSetWorkspace(impl_->blas, nullptr, 0);
        cublasDestroy(impl_->blas);
        impl_->blas = nullptr;
        if (impl_->ws) {
            cudaFree(impl_->ws);
            impl_->ws = nullptr;
        }
        (void) cudaGetLastError();
        err = "cannot allocate the image encoder's cuBLAS workspace";
        return false;
    }
    // the first product of each kind loads its kernels; the encoder runs an fp32 and a bf16 kind
    constexpr int n = 64;
    void* buf = nullptr;
    bool ok = cudaMalloc(&buf, 3 * (size_t) n * n * sizeof(float)) == cudaSuccess;
    if (ok) {
        float* a = (float*) buf;
        float* b = a + n * n;
        float* c = b + n * n;
        cudaMemset(buf, 0, 3 * (size_t) n * n * sizeof(float));
        const float one = 1.f, zero = 0.f;
        ok = cublasGemmEx(impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_32F, n, b, CUDA_R_32F, n, &zero, c,
                          CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS &&
             cublasGemmEx(impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_16BF, n, b, CUDA_R_16BF, n, &zero, c,
                          CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS &&
             cudaStreamSynchronize(nullptr) == cudaSuccess;
        cudaFree(buf);
    }
    if (!ok) {
        (void) cublasSetWorkspace(impl_->blas, nullptr, 0);
        cublasDestroy(impl_->blas);
        impl_->blas = nullptr;
        if (impl_->ws) {
            cudaFree(impl_->ws);
            impl_->ws = nullptr;
        }
        err = "cannot run the first products of the image encoder";
    }
    return ok;
}

bool VisionEncoder::init(const basalt::vision::Mmproj& mp, VisionBlas& blas, std::string& err) {
    if (!blas.open(err)) return false;
    impl_->blas = blas.impl_->blas;
    if (!impl_->load(mp, err)) {
        if (err.empty()) err = "cannot upload the projector weights";
        return false;
    }
    return true;
}

bool VisionEncoder::reserve(const VisionPlan& pl, std::string& err) {
    Impl& s = *impl_;
    const int n = pl.n_patches(), ng = pl.lw * pl.lh, ntok = pl.n_tokens();
    if (s.ensure(n, ng, ntok)) return true;
    err = "no device memory for the image encoder's work buffers (" + std::to_string(s.work_bytes(n, ng, ntok) >> 20) + " MiB)";
    return false;
}

static int blocks(size_t n) { return (int) ((n + 255) / 256); }

bool vision_attention_tiled(const float* d_q, const float* d_k, const float* d_v, float* d_out, int n) {
    if (!d_q || !d_k || !d_v || !d_out || n <= 0) return false;
    const dim3 grid((unsigned) ((n + kAttnBQ - 1) / kAttnBQ), (unsigned) H, 1u);
    k_flash_attn<<<grid, kAttnBQ * 32>>>(d_q, d_k, d_v, d_out, n);
    return cudaGetLastError() == cudaSuccess;
}

bool VisionEncoder::encode(const std::vector<float>& rows, const VisionPlan& pl, std::vector<float>& out, std::string& err) {
    Impl& s = *impl_;
    const int n = pl.n_patches(), ng = pl.lw * pl.lh, ntok = pl.n_tokens();
    if ((size_t) n * kVisionPatchValues != rows.size()) {
        err = "patch rows do not match the plan";
        return false;
    }
    if (!patches_finite(rows)) {
        err = "non-finite pixel values in vision input";
        return false;
    }
    if (!reserve(pl, err)) return false;
    if (basalt::core::device_copy(s.d_rows, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "failed to upload vision patch rows";
        return false;
    }
    // patch embedding (fp32 product) + bias
    bool ok = s.gemm(CUDA_R_32F, s.d_rows, kVisionPatchValues, s.wpatch, kVisionPatchValues, s.x, E, n, E, kVisionPatchValues);
    k_bias_add<<<blocks((size_t) n * E), 256>>>(s.x, s.bpatch, (size_t) n * E, E);
    for (int l = 0; l < s.layers && ok; ++l) {
        const Impl::Layer& Ly = s.L[l];
        k_rmsnorm<<<n, 256>>>(s.x, Ly.ln1, s.act, nullptr, s.eps);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wqkv, E, s.g, QKV, n, QKV, E);
        k_qkv<<<blocks((size_t) n * E), 256>>>(s.g, Ly.bqkv, s.q, s.k, s.v, n, pl.gx);
        ok &= vision_attention_tiled(s.q, s.k, s.v, s.ao, n);
        k_to_bf16<<<blocks((size_t) n * E), 256>>>(s.ao, s.act, (size_t) n * E);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wo, E, s.g, E, n, E, E);
        k_residual<<<blocks((size_t) n * E), 256>>>(s.x, s.g, Ly.bo, (size_t) n * E, E);
        k_rmsnorm<<<n, 256>>>(s.x, Ly.ln2, s.act, nullptr, s.eps);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wgate, E, s.g, F, n, F, E);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wup, E, s.g2, F, n, F, E);
        k_swiglu<<<blocks((size_t) n * F), 256>>>(s.g, s.g2, s.act, (size_t) n * F);
        ok &= s.gemm(CUDA_R_16BF, s.act, F, Ly.wdown, F, s.g, E, n, E, F);
        k_residual<<<blocks((size_t) n * E), 256>>>(s.x, s.g, nullptr, (size_t) n * E, E);
    }
    if (!ok) {
        err = "a product failed";
        return false;
    }
    k_rmsnorm<<<n, 256>>>(s.x, s.postw, nullptr, s.y, s.eps);
    k_merge<<<blocks((size_t) ng * MERGED), 256>>>(s.y, s.mrg, pl.gx, pl.gy, pl.lw, pl.lh);
    ok &= s.gemm(CUDA_R_16BF, s.mrg, MERGED, s.w1, MERGED, s.aout, s.proj, ng, s.proj, MERGED);
    k_gelu<<<blocks((size_t) ng * s.proj), 256>>>(s.aout, s.b1, s.h1, (size_t) ng * s.proj, s.proj);
    ok &= s.gemm(CUDA_R_16BF, s.h1, s.proj, s.w2, s.proj, s.aout, s.proj, ng, s.proj, s.proj);
    k_bias_add<<<blocks((size_t) ng * s.proj), 256>>>(s.aout, s.b2, (size_t) ng * s.proj, s.proj);
    k_assemble<<<ntok, 256>>>(s.aout, s.start, s.endv, s.nl, s.dout, pl.lw, pl.lh, s.proj);
    out.resize((size_t) ntok * s.proj);
    const cudaError_t ce = basalt::core::device_copy(out.data(), s.dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    if (!ok || ce != cudaSuccess) {
        err = ok ? std::string("encode failed: ") + cudaGetErrorString(ce) : "a product failed";
        return false;
    }
    if (!patches_finite(out)) {
        out.clear();
        err = "non-finite vision encoder output";
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
