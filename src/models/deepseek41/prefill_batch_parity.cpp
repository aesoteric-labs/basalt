// src/models/deepseek41/prefill_batch_parity.cpp - GPU parity check for DeepSeek-V4.1 multi-prompt prefill batching.
//
// Compares coalesced `ModelSession::prefill_batch([sessA, sessB, ...])` against sequential
// `sessA->prefill_chunk(...) + sessB->prefill_chunk(...)` on a real DeepSeek-V4.1 pack across:
//   1. Two cold prompts (pos0 = 0),
//   2. Mixed continuation + cold prompt (pos0 = 256 vs pos0 = 0, testing Engram history & KV isolation),
//   3. Three cold prompts simultaneously (when sessions >= 3).
// Exits with code 77 (CTest skip) when no model pack path is supplied on the command line.
#include "basalt/model/adapter.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "models/deepseek41/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool build_gpu_cards(const std::string& gpu_arg, const std::string& gpu_mode, basalt::model::GpuCards& out, std::string& err) {
    out = {};
    if (gpu_mode.empty() || gpu_mode == "single" || gpu_mode == "one") out.mode = basalt::program::GpuMode::One;
    else if (gpu_mode == "split") out.mode = basalt::program::GpuMode::Split;
    else if (gpu_mode == "peer") out.mode = basalt::program::GpuMode::Peer;
    else {
        err = "unknown --gpu-mode '" + gpu_mode + "' (expected single, split, or peer)";
        return false;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        err = "no CUDA devices visible";
        return false;
    }
    std::stringstream ss(gpu_arg);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        char* end = nullptr;
        const long dev = std::strtol(item.c_str(), &end, 10);
        if (end == item.c_str() || *end != '\0' || dev < 0 || dev >= n_dev) {
            err = "invalid CUDA device ordinal '" + item + "'";
            return false;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, (int) dev) != cudaSuccess) {
            err = "cudaGetDeviceProperties failed for device " + item;
            return false;
        }
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice((int) dev) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            err = "cudaMemGetInfo failed for device " + item;
            return false;
        }
        basalt::model::GpuCards::Card c;
        c.device = (int) dev;
        c.index = (int) dev;
        c.free = (uint64_t) free_b;
        c.info.smi = (int) dev;
        c.info.name = prop.name;
        c.info.cc_major = prop.major;
        c.info.cc_minor = prop.minor;
        c.info.vram = (uint64_t) total_b;
        c.label = "GPU " + std::to_string(dev) + " (" + prop.name + ")";
        out.cards.push_back(std::move(c));
    }
    if (out.cards.empty()) {
        err = "no GPUs selected";
        return false;
    }
    if (out.cards.size() > 1 && out.mode == basalt::program::GpuMode::One) {
        err = "multiple GPUs require --gpu-mode split or peer";
        return false;
    }
    return true;
}

struct LogitDiff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool top1_match = false;
    int32_t tok_ref = -1;
    int32_t tok_bat = -1;
};

LogitDiff compare_logits(const std::vector<float>& ref, const std::vector<float>& bat, int32_t tok_ref, int32_t tok_bat) {
    LogitDiff d;
    d.tok_ref = tok_ref;
    d.tok_bat = tok_bat;
    d.top1_match = tok_ref == tok_bat;
    const size_t n = std::min(ref.size(), bat.size());
    for (size_t i = 0; i < n; ++i) {
        const double a = std::fabs((double) ref[i] - (double) bat[i]);
        const double denom = std::max(1.0, std::fabs((double) ref[i]));
        if (a > d.max_abs) d.max_abs = a;
        if (a / denom > d.max_rel) d.max_rel = a / denom;
    }
    return d;
}

std::vector<int32_t> make_tokens(uint32_t seed, int n, int64_t vocab) {
    std::mt19937 rng(seed);
    const int64_t hi = std::max<int64_t>(256, std::min<int64_t>(vocab - 1, 65000));
    std::uniform_int_distribution<int32_t> dist(16, (int32_t) hi);
    std::vector<int32_t> out((size_t) n);
    for (int32_t& t : out) t = dist(rng);
    return out;
}

bool decode_last(basalt::model::ModelSession& s, int32_t last_tok, int64_t pos, int64_t n_vocab, int32_t& next_out,
                 std::vector<float>& logits_out, std::string& err) {
    logits_out.assign((size_t) n_vocab, 0.0f);
    basalt::model::DecodeRequest dr;
    dr.tokens = &last_tok;
    dr.n_tokens = 1;
    dr.pos = pos;
    dr.next_token = &next_out;
    dr.logits = logits_out.data();
    const basalt::model::Result r = s.decode_window(dr);
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("ds41_prefill_batch_parity: pass <model.basalt> [--gpu 0,1,2 --gpu-mode split] (skipping)\n");
        return 77;
    }
    std::string pack_path = argv[1];
    std::string gpu_arg = "0";
    std::string gpu_mode = "single";
    int64_t max_ctx = 8192;
    bool with_draft = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_arg = argv[++i];
        else if (std::strcmp(argv[i], "--gpu-mode") == 0 && i + 1 < argc) gpu_mode = argv[++i];
        else if (std::strcmp(argv[i], "--max-context") == 0 && i + 1 < argc) max_ctx = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--draft") == 0) with_draft = true;
    }

    auto adapter = basalt::models::deepseek41::make_adapter();
    basalt::model::LoadRequest lreq;
    lreq.paths = {pack_path};
    lreq.max_context = max_ctx;
    lreq.sessions = 3;
    lreq.spec = with_draft ? 3 : 1;
    lreq.draft = with_draft;
    lreq.prompt_skip = false;
    {
        std::string gerr;
        if (!build_gpu_cards(gpu_arg, gpu_mode, lreq.gpus, gerr)) {
            std::fprintf(stderr, "ds41_prefill_batch_parity: bad gpu spec: %s\n", gerr.c_str());
            return 1;
        }
    }

    basalt::model::Started started;
    const basalt::model::Result lr = adapter->start(lreq, started);
    if (!lr.ok()) {
        std::fprintf(stderr, "ds41_prefill_batch_parity: load failed: %s\n", lr.message.c_str());
        return 1;
    }
    const int64_t n_vocab = started.model->desc().n_vocab;
    for (auto& s : started.sessions) {
        if (const basalt::model::Result pr = s->prepare(); !pr.ok()) {
            std::fprintf(stderr, "ds41_prefill_batch_parity: prepare failed: %s\n", pr.message.c_str());
            return 1;
        }
    }
    auto& s0 = *started.sessions[0];
    auto& s1 = *started.sessions[1];
    auto& s2 = *started.sessions[2];
    const int pb_rows = s0.prefill_batch_rows();
    std::printf("ds41_prefill_batch_parity: loaded %s (prefill_batch_rows=%d, vocab=%lld)\n",
                pack_path.c_str(), pb_rows, (long long) n_vocab);
    if (pb_rows < 512) {
        std::fprintf(stderr, "ds41_prefill_batch_parity: expected prefill_batch_rows >= 512, got %d\n", pb_rows);
        return 1;
    }

    int failures = 0;
    std::string err;

    // Case 1: Two cold prompts (512 + 640 tokens from pos0 = 0).
    {
        const auto seqA = make_tokens(101, 513, n_vocab);
        const auto seqB = make_tokens(202, 641, n_vocab);
        std::vector<float> lgA_ref, lgB_ref, lgA_bat, lgB_bat;
        int32_t tokA_ref = -1, tokB_ref = -1, tokA_bat = -1, tokB_bat = -1;

        basalt::model::PrefillRequest rA, rB;
        rA.tokens = seqA.data(); rA.n_tokens = 512; rA.pos = 0; rA.total_tokens = 512;
        rB.tokens = seqB.data(); rB.n_tokens = 640; rB.pos = 0; rB.total_tokens = 640;
        if (!s0.prefill_chunk(rA).ok() || !decode_last(s0, seqA[512], 512, n_vocab, tokA_ref, lgA_ref, err) ||
            !s1.prefill_chunk(rB).ok() || !decode_last(s1, seqB[640], 640, n_vocab, tokB_ref, lgB_ref, err)) {
            std::fprintf(stderr, "Case 1 reference failed: %s\n", err.c_str());
            return 1;
        }
        basalt::model::ModelSession* ss[2] = {&s0, &s1};
        basalt::model::PrefillRequest rr[2] = {rA, rB};
        if (const auto br = s0.prefill_batch(ss, rr, 2); !br.ok()) {
            std::fprintf(stderr, "Case 1 prefill_batch failed: %s\n", br.message.c_str());
            return 1;
        }
        if (!decode_last(s0, seqA[512], 512, n_vocab, tokA_bat, lgA_bat, err) ||
            !decode_last(s1, seqB[640], 640, n_vocab, tokB_bat, lgB_bat, err)) {
            std::fprintf(stderr, "Case 1 batched decode failed: %s\n", err.c_str());
            return 1;
        }
        const LogitDiff dA = compare_logits(lgA_ref, lgA_bat, tokA_ref, tokA_bat);
        const LogitDiff dB = compare_logits(lgB_ref, lgB_bat, tokB_ref, tokB_bat);
        std::printf("Case 1 (cold 512+640): A top1=%s (%d vs %d) max_abs=%.3e max_rel=%.3e | B top1=%s (%d vs %d) max_abs=%.3e max_rel=%.3e\n",
                    dA.top1_match ? "OK" : "DIFF", dA.tok_ref, dA.tok_bat, dA.max_abs, dA.max_rel,
                    dB.top1_match ? "OK" : "DIFF", dB.tok_ref, dB.tok_bat, dB.max_abs, dB.max_rel);
        if (!dA.top1_match || !dB.top1_match || dA.max_abs > 5e-2 || dB.max_abs > 5e-2) ++failures;
    }

    // Case 2: Mixed pos0 > 0 continuation (A at pos0=256) + cold prompt (B at pos0=0).
    {
        const auto seqA = make_tokens(303, 641, n_vocab);
        const auto seqB = make_tokens(404, 385, n_vocab);
        std::vector<float> lgA_ref, lgB_ref, lgA_bat, lgB_bat;
        int32_t tokA_ref = -1, tokB_ref = -1, tokA_bat = -1, tokB_bat = -1;

        basalt::model::PrefillRequest rA_pre, rA_suf, rB;
        rA_pre.tokens = seqA.data(); rA_pre.n_tokens = 256; rA_pre.pos = 0; rA_pre.total_tokens = 640;
        rA_suf.tokens = seqA.data() + 256; rA_suf.n_tokens = 384; rA_suf.pos = 256; rA_suf.total_tokens = 384;
        rB.tokens = seqB.data(); rB.n_tokens = 384; rB.pos = 0; rB.total_tokens = 384;
        if (!s0.prefill_chunk(rA_pre).ok() || !s0.prefill_chunk(rA_suf).ok() ||
            !decode_last(s0, seqA[640], 640, n_vocab, tokA_ref, lgA_ref, err) ||
            !s1.prefill_chunk(rB).ok() || !decode_last(s1, seqB[384], 384, n_vocab, tokB_ref, lgB_ref, err)) {
            std::fprintf(stderr, "Case 2 reference failed: %s\n", err.c_str());
            return 1;
        }
        if (!s0.prefill_chunk(rA_pre).ok()) return 1;
        basalt::model::ModelSession* ss[2] = {&s0, &s1};
        basalt::model::PrefillRequest rr[2] = {rA_suf, rB};
        if (const auto br = s0.prefill_batch(ss, rr, 2); !br.ok()) {
            std::fprintf(stderr, "Case 2 prefill_batch failed: %s\n", br.message.c_str());
            return 1;
        }
        if (!decode_last(s0, seqA[640], 640, n_vocab, tokA_bat, lgA_bat, err) ||
            !decode_last(s1, seqB[384], 384, n_vocab, tokB_bat, lgB_bat, err)) {
            std::fprintf(stderr, "Case 2 batched decode failed: %s\n", err.c_str());
            return 1;
        }
        const LogitDiff dA = compare_logits(lgA_ref, lgA_bat, tokA_ref, tokA_bat);
        const LogitDiff dB = compare_logits(lgB_ref, lgB_bat, tokB_ref, tokB_bat);
        std::printf("Case 2 (cont 256+384 & cold 384): A top1=%s (%d vs %d) max_abs=%.3e max_rel=%.3e | B top1=%s (%d vs %d) max_abs=%.3e max_rel=%.3e\n",
                    dA.top1_match ? "OK" : "DIFF", dA.tok_ref, dA.tok_bat, dA.max_abs, dA.max_rel,
                    dB.top1_match ? "OK" : "DIFF", dB.tok_ref, dB.tok_bat, dB.max_abs, dB.max_rel);
        if (!dA.top1_match || !dB.top1_match || dA.max_abs > 5e-2 || dB.max_abs > 5e-2) ++failures;
    }

    // Case 3: Three cold prompts simultaneously (384 + 512 + 320 = 1216 tokens).
    {
        const auto seqA = make_tokens(505, 385, n_vocab);
        const auto seqB = make_tokens(606, 513, n_vocab);
        const auto seqC = make_tokens(707, 321, n_vocab);
        std::vector<float> lgA_ref, lgB_ref, lgC_ref, lgA_bat, lgB_bat, lgC_bat;
        int32_t tokA_ref = -1, tokB_ref = -1, tokC_ref = -1, tokA_bat = -1, tokB_bat = -1, tokC_bat = -1;

        basalt::model::PrefillRequest rA, rB, rC;
        rA.tokens = seqA.data(); rA.n_tokens = 384; rA.pos = 0; rA.total_tokens = 384;
        rB.tokens = seqB.data(); rB.n_tokens = 512; rB.pos = 0; rB.total_tokens = 512;
        rC.tokens = seqC.data(); rC.n_tokens = 320; rC.pos = 0; rC.total_tokens = 320;
        if (!s0.prefill_chunk(rA).ok() || !decode_last(s0, seqA[384], 384, n_vocab, tokA_ref, lgA_ref, err) ||
            !s1.prefill_chunk(rB).ok() || !decode_last(s1, seqB[512], 512, n_vocab, tokB_ref, lgB_ref, err) ||
            !s2.prefill_chunk(rC).ok() || !decode_last(s2, seqC[320], 320, n_vocab, tokC_ref, lgC_ref, err)) {
            std::fprintf(stderr, "Case 3 reference failed: %s\n", err.c_str());
            return 1;
        }
        basalt::model::ModelSession* ss[3] = {&s0, &s1, &s2};
        basalt::model::PrefillRequest rr[3] = {rA, rB, rC};
        if (const auto br = s0.prefill_batch(ss, rr, 3); !br.ok()) {
            std::fprintf(stderr, "Case 3 prefill_batch failed: %s\n", br.message.c_str());
            return 1;
        }
        if (!decode_last(s0, seqA[384], 384, n_vocab, tokA_bat, lgA_bat, err) ||
            !decode_last(s1, seqB[512], 512, n_vocab, tokB_bat, lgB_bat, err) ||
            !decode_last(s2, seqC[320], 320, n_vocab, tokC_bat, lgC_bat, err)) {
            std::fprintf(stderr, "Case 3 batched decode failed: %s\n", err.c_str());
            return 1;
        }
        const LogitDiff dA = compare_logits(lgA_ref, lgA_bat, tokA_ref, tokA_bat);
        const LogitDiff dB = compare_logits(lgB_ref, lgB_bat, tokB_ref, tokB_bat);
        const LogitDiff dC = compare_logits(lgC_ref, lgC_bat, tokC_ref, tokC_bat);
        std::printf("Case 3 (cold 384+512+320): A %s %.3e | B %s %.3e | C %s %.3e\n",
                    dA.top1_match ? "OK" : "DIFF", dA.max_abs,
                    dB.top1_match ? "OK" : "DIFF", dB.max_abs,
                    dC.top1_match ? "OK" : "DIFF", dC.max_abs);
        if (!dA.top1_match || !dB.top1_match || !dC.top1_match ||
            dA.max_abs > 5e-2 || dB.max_abs > 5e-2 || dC.max_abs > 5e-2) ++failures;
    }

    // Case 4: Two prompts > kSub (1024) with mismatched non-kSub tails (1300 + 1500 = 2800 tokens),
    // exercising AttnBatch::select_fixed multi-tail isolation across all 40 layers.
    if (pb_rows >= 2800 && max_ctx >= 1600) {
        const auto seqA = make_tokens(808, 1301, n_vocab);
        const auto seqB = make_tokens(909, 1501, n_vocab);
        std::vector<float> lgA_ref, lgB_ref, lgA_bat, lgB_bat;
        int32_t tokA_ref = -1, tokB_ref = -1, tokA_bat = -1, tokB_bat = -1;

        basalt::model::PrefillRequest rA, rB;
        rA.tokens = seqA.data(); rA.n_tokens = 1300; rA.pos = 0; rA.total_tokens = 1300;
        rB.tokens = seqB.data(); rB.n_tokens = 1500; rB.pos = 0; rB.total_tokens = 1500;
        if (!s0.prefill_chunk(rA).ok() || !decode_last(s0, seqA[1300], 1300, n_vocab, tokA_ref, lgA_ref, err) ||
            !s1.prefill_chunk(rB).ok() || !decode_last(s1, seqB[1500], 1500, n_vocab, tokB_ref, lgB_ref, err)) {
            std::fprintf(stderr, "Case 4 reference failed: %s\n", err.c_str());
            return 1;
        }
        basalt::model::ModelSession* ss[2] = {&s0, &s1};
        basalt::model::PrefillRequest rr[2] = {rA, rB};
        if (const auto br = s0.prefill_batch(ss, rr, 2); !br.ok()) {
            std::fprintf(stderr, "Case 4 prefill_batch failed: %s\n", br.message.c_str());
            return 1;
        }
        if (!decode_last(s0, seqA[1300], 1300, n_vocab, tokA_bat, lgA_bat, err) ||
            !decode_last(s1, seqB[1500], 1500, n_vocab, tokB_bat, lgB_bat, err)) {
            std::fprintf(stderr, "Case 4 batched decode failed: %s\n", err.c_str());
            return 1;
        }
        const LogitDiff dA = compare_logits(lgA_ref, lgA_bat, tokA_ref, tokA_bat);
        const LogitDiff dB = compare_logits(lgB_ref, lgB_bat, tokB_ref, tokB_bat);
        std::printf("Case 4 (mismatched tails 1300+1500): A %s %.3e | B %s %.3e\n",
                    dA.top1_match ? "OK" : "DIFF", dA.max_abs,
                    dB.top1_match ? "OK" : "DIFF", dB.max_abs);
        if (!dA.top1_match || !dB.top1_match || dA.max_abs > 5e-2 || dB.max_abs > 5e-2) ++failures;
    }

    if (failures != 0) {
        std::fprintf(stderr, "ds41_prefill_batch_parity: %d case(s) FAILED\n", failures);
        return 1;
    }
    std::printf("ds41_prefill_batch_parity: PASS\n");
    return 0;
}
