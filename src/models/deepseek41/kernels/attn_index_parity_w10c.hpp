// src/models/deepseek41/kernels/attn_index_parity_w10c.hpp - Wave 10C parity tests included by attn_index_parity.cpp:
// 1) -0.0f vs +0.0f float-to-radix-key ordering in top_rows (single-block, multi-block, massive tie)
// 2) dense-step indexer bypass (nv <= kTopK) across Full/Level1/Level2, pure-dense and mixed batches
// 3) multi-row request-grouped indexer_rank_batch_dev bitwise parity + CUDA Graph capture/replay invariants.
#pragma once

namespace {

void test_radix_signed_zero(Verdict& v) {
    auto bits_f = [](uint32_t u) {
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    const float neg0 = bits_f(0x80000000u);
    const float pos0 = bits_f(0x00000000u);
    const float neg_tiny = bits_f(0x80000001u);  // -FLT_TRUE_MIN
    const float pos_tiny = bits_f(0x00000001u);  // +FLT_TRUE_MIN

    for (int n : {1024, 16384}) {
        for (int K : {16, kTopK, 2048}) {
            if (K > n) continue;
            // Case 1: boundary tie between -0.0f (even, lower indices) and +0.0f (odd, higher indices).
            // Exact reference: all +pos_tiny first, then signed zeros tied by ascending index, then -neg_tiny.
            std::vector<float> s((size_t) n, -1.0f);
            const int n_pos = K / 2;
            for (int i = 0; i < n_pos; ++i) s[(size_t) (n - 1 - i)] = pos_tiny;
            for (int i = 0; i < n - n_pos; ++i) {
                if (i < K * 2 && i < n - n_pos) s[(size_t) i] = (i & 1) ? pos0 : neg0;
                else s[(size_t) i] = neg_tiny;
            }
            std::vector<int> idx(n);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
                const float fa = s[(size_t) a], fb = s[(size_t) b];
                if (fa != fb) return fa > fb;  // -0.0f == +0.0f in IEEE-754 -> tie broken by lower index
                return a < b;
            });
            std::vector<int32_t> want((size_t) 2048, -1);
            std::vector<int> top(idx.begin(), idx.begin() + K);
            std::sort(top.begin(), top.end());
            for (int i = 0; i < K; ++i) want[(size_t) i] = top[(size_t) i];

            Dev<float> ds(s);
            Dev<int32_t> out1(2048), outm(2048), n1(1), nm(1);
            Dev<int32_t> pos(std::vector<int32_t>{n - 1});
            Dev<char> ws(top_rows_workspace_bytes(n));
            poison_ws(ws);
            top_rows(ds.p, n, K, out1.p, 2048, n1.p, pos.p, 1, 0, nullptr, nullptr);
            top_rows(ds.p, n, K, outm.p, 2048, nm.p, pos.p, 1, 0, ws.p, nullptr);
            check(cudaDeviceSynchronize(), "radix signed zero");
            const bool ok1 = out1.down() == want && n1.down()[0] == K;
            const bool okm = outm.down() == want && nm.down()[0] == K;
            v.expect(ok1 && okm, "top_rows -0.0f == +0.0f tie ordering");
        }
    }

    // Case 2: massive tie (>2048 entries all alternating -0.0f and +0.0f) exercising overflow refinement.
    for (int n : {4096, 16384}) {
        std::vector<float> s((size_t) n);
        for (int i = 0; i < n; ++i) s[(size_t) i] = (i & 1) ? pos0 : neg0;
        std::vector<int32_t> want((size_t) kTopK);
        std::iota(want.begin(), want.end(), 0);
        Dev<float> ds(s);
        Dev<int32_t> out1(kTopK), outm(kTopK), n1(1), nm(1);
        Dev<int32_t> pos(std::vector<int32_t>{n - 1});
        Dev<char> ws(top_rows_workspace_bytes(n));
        poison_ws(ws);
        top_rows(ds.p, n, kTopK, out1.p, kTopK, n1.p, pos.p, 1, 0, nullptr, nullptr);
        top_rows(ds.p, n, kTopK, outm.p, kTopK, nm.p, pos.p, 1, 0, ws.p, nullptr);
        check(cudaDeviceSynchronize(), "radix signed zero massive tie");
        v.expect(out1.down() == want && n1.down()[0] == kTopK, "top_rows one-block massive +-0.0f tie");
        v.expect(outm.down() == want && nm.down()[0] == kTopK, "top_rows multi-block massive +-0.0f tie");
    }
    std::printf("radix_signed_zero: -0.0f vs +0.0f ordering verified\n");
}

void test_dense_step_bypass(Verdict& v) {
    const auto freq = make_table(true);
    Dev<uint16_t> dwq(rand_bf16((size_t) kIdxHeads * kIdxDim * 1280, 601, 0.03f));
    Dev<uint16_t> dwp(rand_bf16((size_t) kIdxHeads * D, 602, 0.03f));
    Dev<float> dfreq(freq);

    // Pure dense boundary values (nv = 0, 1, 255, 511, 512) and just-over-threshold (nv = 513) across ratio 1 & 2.
    for (int ratio : {1, 2}) {
        const int max_n_comp = 2048;
        const int bs = 8, cand_blocks = 300;
        const std::vector<int32_t> h_pos =
            ratio == 1 ? std::vector<int32_t>{0, 1, 254, 510, 511, 512}
                       : std::vector<int32_t>{0, 1, 509, 1021, 1023, 1025};  // nv = 0, 1, 255, 511, 512, 513
        const int R = (int) h_pos.size();
        Dev<uint8_t> dik(key_rows(max_n_comp, 610u + (uint32_t) ratio));
        Dev<float> dqr(randn((size_t) R * 1280, 611, 1.f)), dx(randn((size_t) R * D, 612, 1.f));
        Dev<float> iq_buf((size_t) R * kIdxHeads * kIdxDim), iw_buf((size_t) R * kIdxHeads);
        Dev<int32_t> dqpos(h_pos);
        Dev<int32_t> ids_ref((size_t) R * kTopK), n_ref(R), cand_ref((size_t) R * kMaxCandBlocks), cn_ref(R);
        Dev<int32_t> ids_dev((size_t) R * kTopK), n_dev(R), cand_dev((size_t) R * kMaxCandBlocks), cn_dev(R);
        Dev<int32_t> ids_bat((size_t) R * kTopK), n_bat(R), cand_bat((size_t) R * kMaxCandBlocks), cn_bat(R);

        std::vector<const void*> h_seg_ik(kMaxRows, dik.p);
        std::vector<uint8_t> h_row_seg((size_t) R, 0), h_row_loc((size_t) R, 0);
        for (int r = 0; r < R; ++r) h_row_loc[(size_t) r] = (uint8_t) r;
        Dev<const void*> d_seg_ik(h_seg_ik);
        Dev<uint8_t> d_row_seg(h_row_seg), d_row_loc(h_row_loc);

        const size_t ws_sz = indexer_decode_workspace_bytes(max_n_comp, CacheFormat::Fp8, false, R);
        Dev<char> ws_ref(indexer_workspace_bytes(max_n_comp)), ws_dev(ws_sz), ws_bat(ws_sz);

        for (int mode = 0; mode < 3; ++mode) {
            const IndexMode m = mode == 0 ? IndexMode::Full : mode == 1 ? IndexMode::Level1 : IndexMode::Level2;
            // Reference via single-row indexer_select with n_comp = max_n_comp (no host-side bypass since 2048 > 512).
            for (int r = 0; r < R; ++r) {
                poison_ws(ws_ref);
                IndexerArgs a;
                a.mode = m; a.ratio = ratio; a.n_comp = max_n_comp; a.block_size = bs; a.cand_blocks = cand_blocks;
                a.format = CacheFormat::Fp8; a.w_q = dwq.p; a.w_proj = dwp.p; a.rope_freq = dfreq.p; a.comp_ik = dik.p;
                a.cand_ids = cand_ref.p + (size_t) r * kMaxCandBlocks; a.cand_n = cn_ref.p + r;
                a.out_ids = ids_ref.p + (size_t) r * kTopK; a.out_n = n_ref.p + r;
                indexer_select(a, dqr.p + (size_t) r * 1280, dx.p + (size_t) r * D, dqpos.p + r, 1, ws_ref.p, nullptr);
            }
            // Device-indirect path (exercises device dense bypass for rows 0..4 and sparse scoring for row 5).
            poison_ws(ws_dev);
            IndexerBatchArgs wba;
            wba.n_segs = 1; wba.n_rows = R; wba.n_embd = D; wba.w_proj = dwp.p;
            indexer_weights_batch(wba, dx.p, iw_buf.p, nullptr);
            IndexerBatchDevArgs da;
            da.mode = m; da.ratio = ratio; da.n_embd = D; da.max_n_comp = max_n_comp; da.block_size = bs;
            da.cand_blocks = cand_blocks; da.format = CacheFormat::Fp8; da.w_q = dwq.p; da.rope_freq = dfreq.p;
            da.n_rows = R; da.seg_comp_ik = d_seg_ik.p; da.row_seg = d_row_seg.p; da.row_local = d_row_loc.p;
            da.cand_ids = mode == 2 ? cand_ref.p : cand_dev.p;
            da.cand_n = mode == 2 ? cn_ref.p : cn_dev.p;
            da.out_ids = ids_dev.p; da.out_n = n_dev.p;
            indexer_rank_batch_dev(da, dqr.p, dqpos.p, iq_buf.p, iw_buf.p, ws_dev.p, ws_sz, nullptr);

            // Eager batch path with per-row exact seg_n_comp (exercises host dense bypass on rows 0..4 + sparse row 5).
            poison_ws(ws_bat);
            IndexerBatchArgs ba;
            ba.mode = m; ba.ratio = ratio; ba.n_embd = D; ba.block_size = bs; ba.cand_blocks = cand_blocks;
            ba.format = CacheFormat::Fp8; ba.w_q = dwq.p; ba.w_proj = dwp.p; ba.rope_freq = dfreq.p;
            ba.n_segs = R; ba.n_rows = R;
            ba.cand_ids = mode == 2 ? cand_ref.p : cand_bat.p;
            ba.cand_n = mode == 2 ? cn_ref.p : cn_bat.p;
            ba.out_ids = ids_bat.p; ba.out_n = n_bat.p;
            for (int r = 0; r < R; ++r) {
                ba.comp_ik[r] = dik.p;
                ba.seg_row0[r] = r;
                ba.seg_nr[r] = 1;
                ba.seg_n_comp[r] = std::max(1, (h_pos[(size_t) r] + 1) / ratio);
            }
            indexer_rank_batch(ba, dqr.p, dqpos.p, iq_buf.p, iw_buf.p, ws_bat.p, ws_sz, nullptr);
            check(cudaDeviceSynchronize(), "dense_step_bypass");

            const auto r_ids = ids_ref.down(), d_ids = ids_dev.down(), b_ids = ids_bat.down();
            const auto r_n = n_ref.down(), d_n = n_dev.down(), b_n = n_bat.down();
            bool ok = (r_ids == d_ids && r_n == d_n && r_ids == b_ids && r_n == b_n);
            if (mode == 1) ok = ok && (cand_ref.down() == cand_dev.down() && cn_ref.down() == cn_dev.down() &&
                                       cand_ref.down() == cand_bat.down() && cn_ref.down() == cn_bat.down());
            // Verify exact dense rows 0..4 hold [0..nv-1] padded with -1.
            for (int r = 0; r < R - 1; ++r) {
                const int nv = (h_pos[(size_t) r] + 1) / ratio;
                if (d_n[(size_t) r] != nv) ok = false;
                for (int i = 0; i < kTopK; ++i)
                    if (d_ids[(size_t) r * kTopK + i] != (i < nv ? i : -1)) ok = false;
            }
            v.expect(ok, "dense_step_bypass bitwise parity");
        }
    }

    // Level1 with small cand_blocks (cand_blocks=8 < n_eff_blk=25 when nv=200): must NOT bypass Level1 cand selection!
    {
        const int n_comp = 200, bs = 8, cand_blocks = 8, R = 2;
        Dev<uint8_t> dik(key_rows(n_comp, 620));
        Dev<float> dqr(randn((size_t) R * 1280, 621, 1.f)), dx(randn((size_t) R * D, 622, 1.f));
        Dev<float> iq_buf((size_t) R * kIdxHeads * kIdxDim), iw_buf((size_t) R * kIdxHeads);
        Dev<int32_t> dpos(std::vector<int32_t>{198, 199});
        Dev<int32_t> ids_ref((size_t) R * kTopK), n_ref(R), cand_ref((size_t) R * kMaxCandBlocks), cn_ref(R);
        Dev<int32_t> ids_dev((size_t) R * kTopK), n_dev(R), cand_dev((size_t) R * kMaxCandBlocks), cn_dev(R);
        Dev<const void*> d_seg_ik(std::vector<const void*>(kMaxRows, dik.p));
        Dev<uint8_t> d_row_seg(std::vector<uint8_t>{0, 0}), d_row_loc(std::vector<uint8_t>{0, 1});
        const size_t ws_sz = indexer_decode_workspace_bytes(n_comp, CacheFormat::Fp8, false, R);
        Dev<char> ws_ref(indexer_workspace_bytes(n_comp)), ws_dev(ws_sz);
        IndexerArgs a;
        a.mode = IndexMode::Level1; a.ratio = 1; a.n_comp = n_comp; a.block_size = bs; a.cand_blocks = cand_blocks;
        a.format = CacheFormat::Fp8; a.w_q = dwq.p; a.w_proj = dwp.p; a.rope_freq = dfreq.p; a.comp_ik = dik.p;
        a.cand_ids = cand_ref.p; a.cand_n = cn_ref.p; a.out_ids = ids_ref.p; a.out_n = n_ref.p;
        indexer_select(a, dqr.p, dx.p, dpos.p, R, ws_ref.p, nullptr);
        IndexerBatchArgs wba; wba.n_segs = 1; wba.n_rows = R; wba.n_embd = D; wba.w_proj = dwp.p;
        indexer_weights_batch(wba, dx.p, iw_buf.p, nullptr);
        IndexerBatchDevArgs da;
        da.mode = IndexMode::Level1; da.ratio = 1; da.n_embd = D; da.max_n_comp = n_comp; da.block_size = bs;
        da.cand_blocks = cand_blocks; da.format = CacheFormat::Fp8; da.w_q = dwq.p; da.rope_freq = dfreq.p;
        da.n_rows = R; da.seg_comp_ik = d_seg_ik.p; da.row_seg = d_row_seg.p; da.row_local = d_row_loc.p;
        da.cand_ids = cand_dev.p; da.cand_n = cn_dev.p; da.out_ids = ids_dev.p; da.out_n = n_dev.p;
        indexer_rank_batch_dev(da, dqr.p, dpos.p, iq_buf.p, iw_buf.p, ws_dev.p, ws_sz, nullptr);
        check(cudaDeviceSynchronize(), "dense_step Level1 small cand_blocks");
        v.expect(ids_ref.down() == ids_dev.down() && n_ref.down() == n_dev.down() &&
                     cand_ref.down() == cand_dev.down() && cn_ref.down() == cn_dev.down() && cn_dev.down()[0] == 8,
                 "Level1 small cand_blocks does not falsely bypass");

        // Level2 with cand_blocks=8 < n_blk=25 and stale cn >= n_blk: eff_nv must clamp to score_ld (64).
        Dev<int32_t> stale_cn(std::vector<int32_t>{25, 25});
        da.mode = IndexMode::Level2;
        da.cand_ids = cand_dev.p; da.cand_n = stale_cn.p; da.out_ids = ids_dev.p; da.out_n = n_dev.p;
        indexer_rank_batch_dev(da, dqr.p, dpos.p, iq_buf.p, iw_buf.p, ws_dev.p, ws_sz, nullptr);
        check(cudaDeviceSynchronize(), "dense_step Level2 score_ld clamp");
        const auto l2_ids = ids_dev.down(), l2_n = n_dev.down();
        bool clamp_ok = (l2_n[0] == 64 && l2_n[1] == 64);
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < kTopK; ++i)
                if (l2_ids[(size_t) r * kTopK + i] != (i < 64 ? i : -1)) clamp_ok = false;
        v.expect(clamp_ok, "Level2 dense bypass clamps all_blks eff_nv to score_ld");
    }
    std::printf("[fp8] dense_step_bypass: boundary + mixed + Level1-guard verified\n");
}

void test_indexer_batch_dev_grouped(Verdict& v) {
    // 1) Speculative C=4 x K=6 (24 rows) + ragged heterogeneous contexts (dense + sparse) + tight workspace tiling.
    constexpr int kSegs = 6;
    const int nr[kSegs] = {6, 1, 6, 3, 6, 2};  // R = 24 rows, includes 6-token speculative requests
    const int seg_ncomp[kSegs] = {16384, 300, 9000, 512, 12289, 2500};
    int row0[kSegs], R = 0;
    for (int i = 0; i < kSegs; ++i) { row0[i] = R; R += nr[i]; }
    const int max_n_comp = 16389, ratio = 1, bs = 8, cand_blocks = 300;
    const auto freq = make_table(true);
    Dev<uint16_t> dwq(rand_bf16((size_t) kIdxHeads * kIdxDim * 1280, 701, 0.03f));
    Dev<uint16_t> dwp(rand_bf16((size_t) kIdxHeads * D, 702, 0.03f));
    Dev<uint16_t> dwq2(rand_bf16((size_t) kIdxHeads * kIdxDim * 1280, 703, 0.03f));
    Dev<uint16_t> dwp2(rand_bf16((size_t) kIdxHeads * D, 704, 0.03f));
    Dev<float> dqr(randn((size_t) R * 1280, 705, 1.f)), dx(randn((size_t) R * D, 706, 1.f)), dfreq(freq);
    Dev<float> iq_buf((size_t) R * kIdxHeads * kIdxDim), iw_buf((size_t) R * kIdxHeads);
    std::vector<int32_t> h_qpos(R);
    std::vector<uint8_t> h_row_seg(R), h_row_loc(R);
    std::vector<const void*> h_seg_ik(kMaxRows, nullptr);
    std::deque<Dev<uint8_t>> seg_ik;
    for (int i = 0; i < kSegs; ++i) {
        seg_ik.emplace_back(key_rows(max_n_comp, 710u + (uint32_t) i));
        h_seg_ik[(size_t) i] = seg_ik.back().p;
        for (int t = 0; t < nr[i]; ++t) {
            const int r = row0[i] + t;
            h_qpos[(size_t) r] = std::max(0, seg_ncomp[i] - nr[i] + t);
            h_row_seg[(size_t) r] = (uint8_t) i;
            h_row_loc[(size_t) r] = (uint8_t) t;
        }
    }
    Dev<int32_t> dqpos(h_qpos);
    Dev<uint8_t> d_row_seg(h_row_seg), d_row_loc(h_row_loc);
    Dev<const void*> d_seg_ik(h_seg_ik);
    Dev<int32_t> ids_ref((size_t) R * kTopK), n_ref(R), cand_ref((size_t) R * kMaxCandBlocks), cn_ref(R);
    Dev<int32_t> ids_dev((size_t) R * kTopK), n_dev(R), cand_dev((size_t) R * kMaxCandBlocks), cn_dev(R);
    const size_t ws_full = indexer_decode_workspace_bytes(max_n_comp, CacheFormat::Fp8, false, R);
    Dev<char> ws_bat(ws_full), ws_dev(ws_full);

    for (int mode = 0; mode < 3; ++mode) {
        const IndexMode m = mode == 0 ? IndexMode::Full : mode == 1 ? IndexMode::Level1 : IndexMode::Level2;
        IndexerBatchArgs ba;
        ba.mode = m; ba.ratio = ratio; ba.n_embd = D; ba.block_size = bs; ba.cand_blocks = cand_blocks;
        ba.format = CacheFormat::Fp8; ba.w_q = mode == 2 ? dwq2.p : dwq.p; ba.w_proj = mode == 2 ? dwp2.p : dwp.p;
        ba.rope_freq = dfreq.p; ba.n_segs = kSegs; ba.n_rows = R;
        ba.cand_ids = cand_ref.p; ba.cand_n = cn_ref.p; ba.out_ids = ids_ref.p; ba.out_n = n_ref.p;
        for (int i = 0; i < kSegs; ++i) {
            ba.comp_ik[i] = seg_ik[(size_t) i].p; ba.seg_row0[i] = row0[i]; ba.seg_nr[i] = nr[i];
            ba.seg_n_comp[i] = seg_ncomp[i];
        }
        poison_ws(ws_bat);
        indexer_weights_batch(ba, dx.p, iw_buf.p, nullptr);
        indexer_rank_batch(ba, dqr.p, dqpos.p, iq_buf.p, iw_buf.p, ws_bat.p, ws_full, nullptr);

        // Full workspace (single tile, all 6-token groups intact) + tight workspace (forced tiling & L2 union fallback).
        const size_t ws_tight = (mode == 2) ? (size_t) (cand_blocks * bs * sizeof(float) * 3 + 4096)
                                            : (size_t) (max_n_comp * sizeof(float) * 4 + 1024 * 1024);
        for (size_t cap_b : {ws_full, std::min(ws_full, ws_tight)}) {
            poison_ws(ws_dev);
            IndexerBatchDevArgs da;
            da.mode = m; da.ratio = ratio; da.n_embd = D; da.max_n_comp = max_n_comp; da.block_size = bs;
            da.cand_blocks = cand_blocks; da.format = CacheFormat::Fp8;
            da.w_q = mode == 2 ? dwq2.p : dwq.p; da.rope_freq = dfreq.p; da.n_rows = R;
            da.seg_comp_ik = d_seg_ik.p; da.row_seg = d_row_seg.p; da.row_local = d_row_loc.p;
            da.cand_ids = mode == 2 ? cand_ref.p : cand_dev.p;
            da.cand_n = mode == 2 ? cn_ref.p : cn_dev.p;
            da.out_ids = ids_dev.p; da.out_n = n_dev.p;
            indexer_rank_batch_dev(da, dqr.p, dqpos.p, iq_buf.p, iw_buf.p, ws_dev.p, cap_b, nullptr);
            check(cudaDeviceSynchronize(), "indexer_rank_batch_dev grouped");
            const bool ok_ids = ids_ref.down() == ids_dev.down() && n_ref.down() == n_dev.down();
            const bool ok_cand = mode != 1 || (cand_ref.down() == cand_dev.down() && cn_ref.down() == cn_dev.down());
            v.expect(ok_ids && ok_cand, "indexer_rank_batch_dev grouped bitwise parity");
        }
    }

    // 2) CUDA Graph capture + forbidden-node audit + replay across all-dense, all-sparse, and mixed regimes.
    cudaStream_t cap_st = nullptr;
    check(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking), "graph stream");
    IndexerBatchDevArgs ga;
    ga.mode = IndexMode::Level1; ga.ratio = 1; ga.n_embd = D; ga.max_n_comp = max_n_comp; ga.block_size = bs;
    ga.cand_blocks = cand_blocks; ga.format = CacheFormat::Fp8; ga.w_q = dwq.p; ga.rope_freq = dfreq.p;
    ga.n_rows = R; ga.seg_comp_ik = d_seg_ik.p; ga.row_seg = d_row_seg.p; ga.row_local = d_row_loc.p;
    ga.cand_ids = cand_dev.p; ga.cand_n = cn_dev.p; ga.out_ids = ids_dev.p; ga.out_n = n_dev.p;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    check(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed), "begin capture");
    indexer_rank_batch_dev(ga, dqr.p, dqpos.p, iq_buf.p, iw_buf.p, ws_dev.p, ws_full, cap_st);
    check(cudaStreamEndCapture(cap_st, &graph), "end capture");
    size_t n_nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n_nodes), "graph node count");
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    check(cudaGraphGetNodes(graph, nodes.data(), &n_nodes), "graph nodes");
    bool graph_clean = n_nodes > 0;
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty{};
        if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty == cudaGraphNodeTypeMemcpy ||
            ty == cudaGraphNodeTypeMemset || ty == cudaGraphNodeTypeConditional) {
            graph_clean = false;
        }
    }
    v.expect(graph_clean, "indexer_rank_batch_dev CUDA graph has zero forbidden nodes");
    check(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), "graph instantiate");

    // Replay 1: all-dense positions (nv <= 512) -> verify exact dense output.
    std::vector<int32_t> dense_pos(R);
    for (int r = 0; r < R; ++r) dense_pos[(size_t) r] = 100 + r * 10;
    dqpos.up(dense_pos);
    check(cudaGraphLaunch(gexec, cap_st), "graph launch dense");
    check(cudaStreamSynchronize(cap_st), "graph sync dense");
    {
        const auto g_ids = ids_dev.down(), g_n = n_dev.down();
        bool ok = true;
        for (int r = 0; r < R; ++r) {
            const int nv = dense_pos[(size_t) r] + 1;
            if (g_n[(size_t) r] != nv) ok = false;
            for (int i = 0; i < kTopK; ++i)
                if (g_ids[(size_t) r * kTopK + i] != (i < nv ? i : -1)) ok = false;
        }
        v.expect(ok, "CUDA graph replay all-dense parity");
    }

    // Replay 2: original mixed dense+sparse positions -> bitwise match against eager reference.
    dqpos.up(h_qpos);
    IndexerBatchArgs ref_l1;
    ref_l1.mode = IndexMode::Level1; ref_l1.ratio = ratio; ref_l1.n_embd = D; ref_l1.block_size = bs;
    ref_l1.cand_blocks = cand_blocks; ref_l1.format = CacheFormat::Fp8; ref_l1.w_q = dwq.p; ref_l1.w_proj = dwp.p;
    ref_l1.rope_freq = dfreq.p; ref_l1.n_segs = kSegs; ref_l1.n_rows = R;
    ref_l1.cand_ids = cand_ref.p; ref_l1.cand_n = cn_ref.p; ref_l1.out_ids = ids_ref.p; ref_l1.out_n = n_ref.p;
    for (int i = 0; i < kSegs; ++i) {
        ref_l1.comp_ik[i] = seg_ik[(size_t) i].p; ref_l1.seg_row0[i] = row0[i]; ref_l1.seg_nr[i] = nr[i];
        ref_l1.seg_n_comp[i] = seg_ncomp[i];
    }
    indexer_weights_batch(ref_l1, dx.p, iw_buf.p, cap_st);
    indexer_rank_batch(ref_l1, dqr.p, dqpos.p, iq_buf.p, iw_buf.p, ws_bat.p, ws_full, cap_st);
    check(cudaGraphLaunch(gexec, cap_st), "graph launch mixed");
    check(cudaStreamSynchronize(cap_st), "graph sync mixed");
    v.expect(ids_dev.down() == ids_ref.down() && n_dev.down() == n_ref.down() &&
                 cand_dev.down() == cand_ref.down() && cn_dev.down() == cn_ref.down(),
             "CUDA graph replay mixed dense+sparse parity");

    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(cap_st);
    std::printf("[fp8] indexer_rank_batch_dev grouped + CUDA graph replay: bitwise\n");
}

}  // namespace
