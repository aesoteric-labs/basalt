// src/models/deepseek41/dspark_moe_cpasync.cuh - cp.async + PDL grouped MXFP4 kernels for contiguous-VRAM DSpark MoE.
// Included inside dspark_moe_kernels.cu's anonymous namespace so all DSpark MoE kernels share one CUDA module.
#pragma once

constexpr int kDownBlks2304 = 2304 / kMxfp4BlockElems;   // 72 blocks = 1,224 bytes/row

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Unpacks one MXFP4 block from shared memory into non-interleaved (lo, hi) int8x4 quads so q8_1 activations dot
// without per-token byte permutations. Exact integer sum matches row_dot bit-for-bit.
__device__ __forceinline__ void unpack_mxfp4_block_smem(const uint8_t* __restrict__ s_slice, int b_local,
                                                        float& scale, int (&w_lo)[4], int (&w_hi)[4]) {
    const int off = b_local * kMxfp4BlockBytes;
    const int sh = (b_local & 3) * 8;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(s_slice + (off & ~3));
    const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
    scale = mxfp4_scale((uint8_t) ((w0 >> sh) & 0xff));
    const uint32_t ns[4] = {
        __funnelshift_rc(w0, w1, sh + 8),
        __funnelshift_rc(w1, w2, sh + 8),
        __funnelshift_rc(w2, w3, sh + 8),
        __funnelshift_rc(w3, w4, sh + 8),
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int2 p = mx4_signed_pair(ns[k]);
        w_lo[k] = p.x;
        w_hi[k] = p.y;
    }
}

template <int WARPS, int NC>
__device__ __forceinline__ void gu_paired_chunk(const uint8_t* __restrict__ gw_row0,
                                                const uint8_t* __restrict__ uw_row0, size_t step_bytes, int n_passes,
                                                int nb, uint8_t* __restrict__ sw_w, const Q81* __restrict__ x,
                                                const int* __restrict__ s_tok, float clamp, int warp, int lane,
                                                float (&h_smem)[5][32]) {
    constexpr int kRowGroupsGu = 32 / WARPS;
    auto issue_slice = [&](int q, int it, int buf) {
        uint8_t* dst = sw_w + buf * 1088;
        const size_t off = (size_t) q * step_bytes + (size_t) it * 544;
        const uint8_t* gp = gw_row0 + off;
        const uint8_t* up = uw_row0 + off;
        cp_async_ca_16(dst + lane * 16, gp + lane * 16);
        if (lane < 2) cp_async_ca_16(dst + (32 + lane) * 16, gp + (32 + lane) * 16);
        cp_async_ca_16(dst + 544 + lane * 16, up + lane * 16);
        if (lane < 2) cp_async_ca_16(dst + 544 + (32 + lane) * 16, up + (32 + lane) * 16);
        cp_async_commit();
    };
    const int total_steps = kRowGroupsGu * n_passes;
    issue_slice(0, 0, 0);
    float acc_g[NC], acc_u[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc_g[c] = 0.f;
        acc_u[c] = 0.f;
    }

    int q = 0, it = 0;
    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int nit = (it + 1 == n_passes) ? 0 : (it + 1);
        const int nq = (it + 1 == n_passes) ? (q + 1) : q;
        if (step + 1 < total_steps) {
            issue_slice(nq, nit, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        const uint8_t* s_g = sw_w + cur * 1088;
        const uint8_t* s_u = s_g + 544;
        const int b = lane + 32 * it;
        {
            float sg;
            int w_lo[4], w_hi[4];
            unpack_mxfp4_block_smem(s_g, lane, sg, w_lo, w_hi);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) s_tok[c] * nb + b;
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                const float xd = __low2float(__ldg(&xb->ds));
                int dg = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dg = __dp4a(w_lo[k], __ldg(qp + k), dg);
                    dg = __dp4a(w_hi[k], __ldg(qp + k + 4), dg);
                }
                acc_g[c] += sg * (xd * (float) dg);
            }
        }
        {
            float su;
            int w_lo[4], w_hi[4];
            unpack_mxfp4_block_smem(s_u, lane, su, w_lo, w_hi);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) s_tok[c] * nb + b;
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                const float xd = __low2float(__ldg(&xb->ds));
                int du = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    du = __dp4a(w_lo[k], __ldg(qp + k), du);
                    du = __dp4a(w_hi[k], __ldg(qp + k + 4), du);
                }
                acc_u[c] += su * (xd * (float) du);
            }
        }
        if (it == n_passes - 1) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float vg = warp_sum(acc_g[c]);
                const float vu = warp_sum(acc_u[c]);
                if (lane == 0) {
                    const float g_val = fminf(vg, clamp);
                    const float u_val = fminf(fmaxf(vu, -clamp), clamp);
                    h_smem[c][q * WARPS + warp] = g_val / (1.f + __expf(-g_val)) * u_val;
                }
                acc_g[c] = 0.f;
                acc_u[c] = 0.f;
            }
        }
        q = nq;
        it = nit;
    }
}

// Grid (n_ff / 32, max_tiles): 16 warps process 32 rows (2 row-groups) of paired gate+up for one DsparkMoeTile
// (<= 5 pairs of one expert), streaming 32-block (544-byte) slices via double-buffered 16-byte cp.async.ca.
__global__ void __launch_bounds__(512, 2) k_gate_up_cpasync(const uint8_t* __restrict__ gw,
                                                            const uint8_t* __restrict__ uw, int n_in, int n_ff,
                                                            const Q81* x, int k, float clamp,
                                                            const DsparkMoeGroupHdr* hdr,
                                                            kernels::Q81Fm* __restrict__ h_q8) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    constexpr int kWarps = 16;
    __shared__ alignas(16) uint8_t sw[kWarps * 2 * 1088];
    __shared__ float h_smem[5][32];
    __shared__ int s_tok[5];
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= hdr->n_tiles) return;
    const int32_t* sorted_pairs = reinterpret_cast<const int32_t*>(hdr + 1);
    const DsparkMoeTile tile = reinterpret_cast<const DsparkMoeTile*>(sorted_pairs + hdr->pairs_stride)[tile_idx];
    const int e = tile.expert;
    if (e < 0) return;
    const int n = tile.count;
    const int off = tile.offset;
    if ((int) threadIdx.x < n) s_tok[threadIdx.x] = sorted_pairs[off + threadIdx.x] / k;
    __syncthreads();
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nb = n_in / kMxfp4BlockElems;
    const int n_passes = nb / 32;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    const int r0 = (int) blockIdx.x * 32 + warp;
    const uint8_t* gw_row0 = gw + ((size_t) e * n_ff + r0) * row_bytes;
    const uint8_t* uw_row0 = uw + ((size_t) e * n_ff + r0) * row_bytes;
    const size_t step_bytes = (size_t) kWarps * row_bytes;
    uint8_t* sw_w = sw + warp * (2 * 1088);

    if (n == 1) {
        gu_paired_chunk<kWarps, 1>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, s_tok, clamp, warp, lane,
                                   h_smem);
    } else if (n == 2) {
        gu_paired_chunk<kWarps, 2>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, s_tok, clamp, warp, lane,
                                   h_smem);
    } else if (n == 3) {
        gu_paired_chunk<kWarps, 3>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, s_tok, clamp, warp, lane,
                                   h_smem);
    } else if (n == 4) {
        gu_paired_chunk<kWarps, 4>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, s_tok, clamp, warp, lane,
                                   h_smem);
    } else {
        gu_paired_chunk<kWarps, 5>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, s_tok, clamp, warp, lane,
                                   h_smem);
    }
    __syncthreads();
    if (warp < n) {
        const int pair = sorted_pairs[off + warp];
        kernels::q8_1_store_fm(h_smem[warp][lane], h_q8, (size_t) pair * (size_t) (n_ff / 32) + (size_t) blockIdx.x,
                               lane);
    }
}

template <int NFF_BLKS, int NC>
__device__ __forceinline__ void down_pair_dot(const uint8_t* __restrict__ sw_w, const Q81* __restrict__ h,
                                              const int* __restrict__ s_pair, int lane, int n_out, int r0,
                                              float* __restrict__ d) {
    constexpr int kRowB = NFF_BLKS * kMxfp4BlockBytes;
    constexpr int kIters = (NFF_BLKS + 31) / 32;
    const uint8_t* sr0 = sw_w;
    const uint8_t* sr1 = sw_w + kRowB;
    float a0[NC], a1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        a0[c] = 0.f;
        a1[c] = 0.f;
    }
#pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
        const int b = lane + 32 * it;
        if (b < NFF_BLKS) {
            {
                float sc0;
                int w_lo[4], w_hi[4];
                unpack_mxfp4_block_smem(sr0, b, sc0, w_lo, w_hi);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const Q81* hb = h + (size_t) s_pair[c] * NFF_BLKS + b;
                    const int* qp = reinterpret_cast<const int*>(hb->qs);
                    const float xd = __low2float(__ldg(&hb->ds));
                    int s0 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s0 = __dp4a(w_lo[k], __ldg(qp + k), s0);
                        s0 = __dp4a(w_hi[k], __ldg(qp + k + 4), s0);
                    }
                    a0[c] += sc0 * (xd * (float) s0);
                }
            }
            {
                float sc1;
                int w_lo[4], w_hi[4];
                unpack_mxfp4_block_smem(sr1, b, sc1, w_lo, w_hi);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const Q81* hb = h + (size_t) s_pair[c] * NFF_BLKS + b;
                    const int* qp = reinterpret_cast<const int*>(hb->qs);
                    const float xd = __low2float(__ldg(&hb->ds));
                    int s1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s1 = __dp4a(w_lo[k], __ldg(qp + k), s1);
                        s1 = __dp4a(w_hi[k], __ldg(qp + k + 4), s1);
                    }
                    a1[c] += sc1 * (xd * (float) s1);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float o0 = warp_sum(a0[c]);
        const float o1 = warp_sum(a1[c]);
        if (lane == 0) {
            d[(size_t) s_pair[c] * n_out + r0 + 0] = o0;
            d[(size_t) s_pair[c] * n_out + r0 + 1] = o1;
        }
    }
}

// Grid (n_out / 16, max_tiles): 16 contiguous rows streamed via cooperative 256-thread cp.async.ca; weights are
// preloaded ahead of pdl_wait() (hdr was written before k_dspark_moe_group / k_gate_up_cpasync released dependents).
// Dead tiles (tile.expert < 0) zero their inactive pairs after pdl_wait().
template <int NFF_BLKS>
__global__ void __launch_bounds__(256, 4) k_down_cpasync(const uint8_t* __restrict__ dw, int n_out, const Q81* h,
                                                         const DsparkMoeGroupHdr* hdr, float* __restrict__ d) {
    constexpr int kRowB = NFF_BLKS * kMxfp4BlockBytes;
    constexpr int kPairB = 2 * kRowB;
    constexpr int kBlkU4 = (16 * kRowB) / 16;
    __shared__ alignas(16) uint8_t sw[8 * kPairB];
    __shared__ int s_pair[5];
    const int tile_idx = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int blk_r0 = (int) blockIdx.x * 16;
    const int r0 = blk_r0 + warp * 2;
    if (tile_idx >= hdr->n_tiles) {
        kernels::pdl_wait();
        kernels::pdl_launch_dependents();
        return;
    }
    const int32_t* sorted_pairs = reinterpret_cast<const int32_t*>(hdr + 1);
    const DsparkMoeTile tile = reinterpret_cast<const DsparkMoeTile*>(sorted_pairs + hdr->pairs_stride)[tile_idx];
    const int e = tile.expert;
    const int n = tile.count;
    const int off = tile.offset;
    if (e < 0) {
        kernels::pdl_wait();
        kernels::pdl_launch_dependents();
        if (lane < 2) {
            for (int m = 0; m < n; ++m) {
                const int dp = sorted_pairs[off + m];
                d[(size_t) dp * n_out + r0 + lane] = 0.f;
            }
        }
        return;
    }
    const uint8_t* blk_src = dw + ((size_t) e * n_out + blk_r0) * kRowB;
    constexpr int kFull = kBlkU4 / 256, kRem = kBlkU4 % 256;
#pragma unroll
    for (int i = 0; i < kFull; ++i) {
        const int u = i * 256 + tid;
        cp_async_ca_16(sw + u * 16, blk_src + u * 16);
    }
    if constexpr (kRem > 0) {
        if (tid < kRem) {
            const int u = kFull * 256 + tid;
            cp_async_ca_16(sw + u * 16, blk_src + u * 16);
        }
    }
    cp_async_commit();
    if (tid < n) s_pair[tid] = sorted_pairs[off + tid];
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    cp_async_wait<0>();
    __syncthreads();
    uint8_t* sw_w = sw + warp * kPairB;

    if (n == 1) {
        down_pair_dot<NFF_BLKS, 1>(sw_w, h, s_pair, lane, n_out, r0, d);
    } else if (n == 2) {
        down_pair_dot<NFF_BLKS, 2>(sw_w, h, s_pair, lane, n_out, r0, d);
    } else if (n == 3) {
        down_pair_dot<NFF_BLKS, 3>(sw_w, h, s_pair, lane, n_out, r0, d);
    } else if (n == 4) {
        down_pair_dot<NFF_BLKS, 4>(sw_w, h, s_pair, lane, n_out, r0, d);
    } else {
        down_pair_dot<NFF_BLKS, 5>(sw_w, h, s_pair, lane, n_out, r0, d);
    }
}
