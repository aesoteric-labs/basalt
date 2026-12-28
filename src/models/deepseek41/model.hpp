// src/models/deepseek41/model.hpp - a loaded DeepSeek-V4.1 pack: dense tensors on the GPU, the experts section and the
// Engram table as file ranges. gpu-mode split (model/split_hooks.hpp) divides the layers between two cards: card 0 runs the
// first layers, card 1 the rest with the output head, and the drafter rides with whichever card's expert tier the byte
// balance leaves the larger slots (cards(), card_of()).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/dense_dispatch.hpp"
#include "basalt/models/deepseek41/vision.hpp"
#include "basalt/vision/mmproj.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/graph_cache_policy.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/proj_edit.hpp"
#include "models/deepseek41/prompt_host.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace basalt::core {
class ExpertTier;
struct ExpertTierSpec;
}

namespace basalt::kernels::cpu {
class ExpertPool;
}

namespace basalt::models::deepseek41 {

struct DsparkPackSizes;

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    int device = 0;
    bool hc8 = false;
    std::vector<uint64_t> shape;
};

/// True when `name` is a layer's `hc_attn_fn.weight` or `hc_ffn_fn.weight` projection.
inline bool is_hc_fn_name(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return false;
    const std::string_view suf(name.data() + dot + 1, name.size() - dot - 1);
    return suf == "hc_attn_fn.weight" || suf == "hc_ffn_fn.weight";
}
inline bool is_hc_fn_f32(const std::string& name, int type, uint64_t bytes) {
    return is_hc_fn_name(name) && type == 0 && bytes >= 128 && (bytes % 128) == 0;
}

/// y[c][r] = W[r] . x[c] for `ncols` float columns, quantized through `scratch_q8_1`, whatever W's type.
inline void dense_f32(const DevTensor& w, const float* x, void* scratch_q8_1, float* y, int n_in, int n_out, int ncols,
                      void* stream) {
    kernels::native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    ds41_dense_proj(w.type, w.ptr, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

class AttnBatch;
class DsparkDrafter;
class DflyDrafter;
class Prefill;
class Session;

/// The most second cards whose expert tiers a start uses (gpu-mode peer takes no more cards than the main card and these).
constexpr int kMaxSecondCards = 4;
/// Maximum compute cards in a layer split (gpu-mode split).
constexpr int kMaxSplitCards = ctxp::kMaxSplitCards;

/// The drafter's weights ride with the card that runs it (context_policy.hpp's choose_drafter_card): its scratch takes
/// this much beside them whatever the session count.
constexpr uint64_t kDrafterScratch = 1ull << 30;
/// The device bytes `name` takes as it loads (0 for host/file-only tables like token_embd and per_layer_token_embd;
/// BF16 routers stay BF16 and verified exact-BF16 F32 routers pack to BF16).
uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t, bool exact_bf16_router = false);
/// The device bytes the drafter's weights take on its card (its scratch is kDrafterScratch beside them): the dspark
/// section's tensors at their payload sizes, each expert matrix scaled to the kept experts when a ranking profile trims
/// it and padded as dspark_load.cpp allocates it.
bool dspark_weight_bytes(const Pack& pack, int draft_experts, const std::string& profile_dir, uint64_t& bytes, std::string& err);
/// The device bytes of a session's drafter feature rows (DsparkDrafter::feature_floats over its window), 0 for a pack with
/// no drafter.
uint64_t dspark_feature_bytes(const Pack& pack);

class DsModel final : public model::LoadedModel, private model::SplitHooks {
public:
    ~DsModel() override;
    /// The dense tensors (every one but the token embedding, read per token from the file), the context, the sessions and
    /// then the expert tier, sized from what they leave; every read queued in `reads`.
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// The expert tier, its experts landed: pinned, its copies seeded and grown.
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// The start's reads while it plans (null after): what the sessions' shared parts (the tier, the drafter) queue into.
    core::LoadPlan* planning() const { return planning_; }

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_ ? ctx_ : ctxp_default(); }
    /// The second cards are the expert tier's (model/peer_hooks.hpp).
    model::PeerHooks* peer() const override;
    /// What each card holds of a split, for the start line (model/multi_gpu.hpp gpu_parts_line).
    std::string gpu_report(int card) const override;
    /// Fixes the context from --max-context (`set`) or the model's maximum, bounded by the free device memory. Called
    /// once the dense tensors are allocated, before a session is made. False with `err` when the request cannot be honoured.
    bool resolve_context(int64_t requested, std::string& err);
    /// The caches' format (--kv); set before resolve_context.
    CacheFormat cache_format() const { return cache_format_; }
    void set_cache_format(CacheFormat f) { cache_format_ = f; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    /// Device tensor `blk.<layer>.<suffix>` or a global name; null when absent.
    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const { return tensor("blk." + std::to_string(layer) + "." + suffix); }
    /// True when router tensor `name` is stored natively as BF16 on the device (either BF16 in pack or verified exact F32).
    bool router_stored_bf16(const std::string& name, const TensorRef& t) const {
        return is_router_weight(name) && (t.type == 30 || router_bf16_.count(name) != 0);
    }
    /// 2-bit proxy (external for Q6_K/fallback Q8_0, null for in-place bit-planed Q8_0) and shared scratch for
    /// kernels::q6k_vhead / q80_vhead / q80p_vhead_cert (live on card_device(head_card())); null when absent.
    void* vhead_proxy() const { return vhead_proxy_; }
    void* vhead_ws() const { return vhead_ws_; }
    /// True when `output.weight` on `head_card()` was packed in-place into bit planes (`q80p_pack`) for 0-MiB-proxy
    /// `q80p_vhead_cert` / `q80p_mmvq`.
    bool head_is_q80p() const { return head_is_q80p_; }
    /// True when the head card has an active two-stage verify head (either in-place `q80p_vhead_cert` or external proxy).
    bool vhead_ready() const { return (head_is_q80p_ || vhead_proxy_ != nullptr) && vhead_ws_ != nullptr; }
    /// One token-embedding row, dequantised into `out` (n_embd floats).
    bool embedding_row(int32_t token, float* out, std::string& err) const;
    /// Asks the OS file cache for the whole token embedding: a window reads a row per token, the drafter's anchor
    /// first, and a row the cache lacks waits for the disk.
    void warm_token_table() const;
    ngram::PleReader& engram_reader() const { return *engram_; }
    int experts_fd() const { return experts_fd_; }
    const std::string& path() const { return path_; }
    /// Diagnostics (off by default): replay recorded expert outputs; dump per-layer tensors.
    const std::string& diag_dump() const { return diag_dump_; }
    void set_diag_dump(std::string dump) { diag_dump_ = std::move(dump); }
    /// Fixed expert-tier sizes per layer for repeatable runs (-1 = sized from free memory).
    int diag_tier_ram() const { return diag_tier_ram_; }
    int diag_tier_vram() const { return diag_tier_vram_; }
    void set_diag_tier(int ram, int vram) { diag_tier_ram_ = ram; diag_tier_vram_ = vram; }
    /// The expert tier and the pinned rows it shares with a second card: one per model card of a layer split, whatever the sessions.
    struct SharedTier {
        std::shared_ptr<core::ExpertTier> tier;
        float* h_x = nullptr;
        float* h_rows = nullptr;
    };
    SharedTier& shared_tier(int card = 0) const { return shared_tier_[(size_t) card]; }
    /// Card `card`'s decode indexer workspace (it grows with the context): one call's scratch, so every session's ops share it
    /// (a session call syncs before it returns); allocated by the first session's ops on the card.
    std::shared_ptr<void>& decode_iws(int card) const { return decode_iws_[(size_t) card]; }
    /// What every session's windows share on card `card`: windows run one at a time, each to its end, so their rows, the
    /// attention's and the experts' scratch (the layer ops') and the window rows (the session's) live once a card, sized for a
    /// batch window. Made by the first session on the card.
    std::shared_ptr<void>& ops_scratch(int card) const { return ops_scratch_[(size_t) card]; }
    std::shared_ptr<void>& window_rows(int card) const { return window_rows_[(size_t) card]; }
    /// Per-card bounded LRU CUDA graph cache for batch decode (shared across all sessions; independent per card).
    std::shared_ptr<void>& batch_graphs(int card) const { return batch_graphs_[(size_t) card]; }
    /// Destroys every instantiated batch CUDA graph across all cards (called on memory pressure and teardown).
    void release_batch_graphs() const;
    /// Destroys every instantiated batch CUDA graph on card `card` only (returns true if any live graphs were freed).
    bool release_batch_graphs(int card) const;
    /// The session currently holding a standing prompt workspace (`short_prompt_` or `between_hold_`): any session
    /// needing prompt room, KV growth, image encoding, or memory replans releases it first.
    prefillp::HeldPrompt& held_prompt() const { return held_prompt_; }
    bool release_held_prompt(void* except = nullptr) const {
        const bool had = held_prompt_.release_if(except);
        if (!except) clear_shared_prefill();
        return had;
    }
    /// Reusable short-prompt Prefill and AttnBatch workspaces shared across sessions (rebound per slot with zero GPU allocs).
    std::mutex& shared_prefill_mutex() const { return shared_prefill_mu_; }
    std::shared_ptr<Prefill>& shared_prefill() const { return shared_prefill_; }
    std::shared_ptr<Prefill> shared_prefill_copy() const {
        std::lock_guard<std::mutex> lk(shared_prefill_mu_);
        return shared_prefill_;
    }
    bool has_shared_prefill() const {
        std::lock_guard<std::mutex> lk(shared_prefill_mu_);
        return shared_prefill_ != nullptr;
    }
    bool is_shared_prefill(const std::shared_ptr<Prefill>& p) const {
        std::lock_guard<std::mutex> lk(shared_prefill_mu_);
        return p && p == shared_prefill_;
    }
    void set_shared_prefill(std::shared_ptr<Prefill> p) const {
        std::lock_guard<std::mutex> lk(shared_prefill_mu_);
        shared_prefill_ = std::move(p);
    }
    std::shared_ptr<AttnBatch>& shared_attn_batch(int card) const { return shared_attn_batch_[(size_t) card]; }
    int& shared_attn_batch_cap(int card) const { return shared_attn_batch_cap_[(size_t) card]; }
    void clear_shared_prefill() const;
    /// The single session currently holding instantiated solo head/tail CUDA graphs (at most one session runs solo at
    /// a time, so handing ownership to another session releases the previous owner's solo graphs first).
    SoloGraphOwner<Session>& solo_graph_owner() const { return solo_graph_owner_; }
    /// Card `card`'s KV pool: the compressed caches of every session whose layers stand on it, sized at the start from what
    /// the weights and the sessions leave (the expert tier gives its copies way to the caches as before).
    core::SharedKvPool& kv_pool(int card) const { return kv_pool_[(size_t) card]; }
    /// What the sessions' batch windows share (model/batch_driver.hpp).
    model::BatchShared& batch_shared() const { return batch_; }
    /// The drafter the sessions share, while one holds it.
    std::weak_ptr<DsparkDrafter>& shared_drafter() const { return shared_drafter_; }
    std::weak_ptr<DflyDrafter>& shared_dfly() const { return shared_dfly_; }
    /// The sessions that will hold a context each.
    int sessions() const { return tiers_.sessions > 0 ? tiers_.sessions : 1; }
    /// Rows of the sessions' batch windows (model::batch_window_rows): every session's window side by side, at most kMaxRows.
    int batch_rows() const { return deepseek41::window_rows(sessions()); }
    /// What the flags ask of the expert tiers.
    const model::LoadRequest& tiers() const { return tiers_; }
    void set_tiers(const model::LoadRequest& req) { tiers_ = req; }
    /// The CUDA device the dense tensors live on.
    int device() const { return device_; }
    /// The cards the run splits its layers over: 1, or 2..kMaxSplitCards with gpu-mode split.
    int cards() const { return nc_; }
    /// The card that runs layer `l` and owns its caches (0 with one card).
    int card_of(int l) const {
        for (int c = nc_ - 1; c > 0; --c)
            if (l >= split_cuts_[(size_t) c]) return c;
        return 0;
    }
    /// The CUDA device card `card` runs on (the main device with one card, and with --diag-gpu-same for all parts).
    int card_device(int card) const {
        return (card >= 0 && card < nc_ && card_devs_[(size_t) card] >= 0) ? card_devs_[(size_t) card] : device_;
    }
    /// First layer run by card `card` (default card = 1; 0 when no split or card == 0).
    int split_at(int card = 1) const { return (nc_ > 1 && card > 0 && card < nc_) ? split_cuts_[(size_t) card] : 0; }
    /// One past the last layer run by card `card`.
    int split_end(int card) const {
        return (card >= 0 && card < nc_ && split_cuts_[(size_t) card + 1] > 0) ? split_cuts_[(size_t) card + 1]
                                                                               : pack_.geo.n_layers;
    }
    /// The card that runs the output head, the logits and the sampling: the last compute card (`nc_ - 1`).
    int head_card() const { return nc_ - 1; }
    /// The card the drafter runs on: chosen by `choose_drafter_card_n` (head card on 3+ stages when lighter); 0 without a split.
    int drafter_card() const { return nc_ > 1 ? drafter_card_ : 0; }
    /// Read-only replicated kv-source layer stored on `card` (e.g. L20 on Stage 2 of 14|14|12), or -1 if none.
    int replicated_kv_layer(int card) const {
        return (card >= 0 && card < nc_) ? rep_kv_layer_[(size_t) card] : -1;
    }
    /// True if `card` holds a read-only replica of kv-source layer `il` (ratio-1 L20).
    bool card_replicates_kv(int card, int il) const { return il >= 0 && replicated_kv_layer(card) == il; }
    /// True if `card` holds compressed caches for layer `il` (either primary owner or read-only replica).
    bool card_has_kv(int card, int il) const {
        if (il < 0 || il >= pack_.geo.n_layers) return false;
        const int ratio = pack_.geo.compress_ratio[(size_t) il];
        return (card_of(il) == card && ctxp::owns_cache(il, ratio)) || card_replicates_kv(card, il);
    }
    /// Compress ratios of every kv-source cache resident on `card` (primary owned + replicated).
    std::vector<int> card_cache_ratios(int card) const;
    /// The sizes the prompt path's workspaces depend on.
    prefillp::Dims prompt_dims() const;
    /// Device bytes of the compressed caches of a full context.
    uint64_t context_bytes() const;
    /// Device bytes of card `card`'s compressed caches of a full context (its kv-source layers only).
    uint64_t context_bytes(int card) const;
    /// Device bytes the caches of a full context take beyond what the load reported for a new sequence.
    uint64_t context_room() const { return context_room_; }
    /// Positions a new sequence keeps backed of `backed` (prefill_plan.hpp's keep_positions with this model's caches).
    int64_t keep_positions(int64_t backed) const;
    /// ... of card `card`'s caches.
    int64_t keep_positions(int64_t backed, int card) const;
    /// Per-card rewind variant preserving at least `min_keep` positions (prefill_plan.hpp's rewind_keep_positions).
    int64_t rewind_keep_positions(int64_t backed, int64_t min_keep, int card) const;
    /// Opens the image projector: the diagnostic standalone file when set, else the pack's vision section.
    /// False with `err` set when neither exists.
    bool open_mmproj(vision::Mmproj& mp, std::string& err) const;
    /// Deterministic vision token-plan INFO word when `--vision` is active and the pack holds a valid projector.
    const std::string& vision_plan_word() const { return vision_plan_word_; }
    /// The dry run of a start (memory_plan.hpp).
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
    /// The device bytes a card's sessions take before its expert tier opens: the tier's expert staging.
    uint64_t session_bytes() const;
    /// The device bytes of the rows a session keeps in its fixed region of card `card`'s KV pool beside its layers' state:
    /// the logits on the head card and, drafting, the drafter's feature rows (`logits_only`: the logits alone).
    uint64_t session_rows_bytes(int card, bool logits_only = false) const;
    /// The device memory a session past the first allocates on card `card` beside its pool pages (its ops' rotary
    /// frequency tables; the scratch and window rows are the first session's), which the start takes out of the card's
    /// pool budget for each such slot and --gpu-plan counts the same way.
    uint64_t slot_buffer_bytes(int card) const;
    /// The KV floor (--kv-pool full|N) on card `card` (core::KvFloorShape) from the pack and the flags alone, the one the
    /// start holds and --gpu-plan lays out: a conversation maps a session's fixed region of the card's pool and its
    /// kv-source layers' compressed rows; the expert tier, opened after it, keeps its least placement beside the staging.
    core::KvFloorShape kv_floor_shape(int card) const;
    /// What card `card`'s expert tier leaves free beside its slots (ExpertTier::Reserve).
    core::ExpertTier::Reserve tier_reserve(int card) const;
    /// What card `card`'s expert tier is told of this model's experts and flags (its host buffers are `prompt_host()`).
    /// Pass `for_plan = true` in dry-run sizing so no CPU worker pool is spawned.
    core::ExpertTierSpec tier_spec(int card = 0, bool for_plan = false) const;
    /// Fixed per-tier peer GPU overhead (PeerExperts + STQ scratch or MMQ PeerShare + slack) used when partitioning
    /// shared peer GPU VRAM across the compute halves of a split+peer run.
    uint64_t split_peer_overhead_bytes() const;
    /// Extracts the compute cards for a layer split (2 or 3 stages; any extra cards[nc..N-1] act as shared peer stores).
    static model::GpuCards split_compute_gpus(const model::GpuCards& gpus);
    /// Shared split spec + cut + drafter planner used by both live `split_open()` and dry-run `plan_memory()`.
    struct SplitPlanOutcome {
        std::vector<int> first;                  ///< [nc] first layer per compute stage
        std::vector<int> rep_kv;                 ///< [nc] replicated kv-source layer per stage (-1 if none)
        std::vector<uint64_t> need;              ///< [nc] mandatory non-expert bytes per stage (with drafter on drafter_card)
        int drafter_card = 0;                    ///< chosen drafter compute card index
        uint64_t dsp_head = 0, dsp_other = 0;    ///< drafter weights + scratch on head vs other cards
        uint64_t dsp_weights_head = 0, dsp_weights_other = 0;
        bool forced_other_dev = false;           ///< true if --drafter-device targets a non-compute card
        std::string error;
    };
    SplitPlanOutcome plan_split_layout(const model::GpuCards& compute_gpus, const model::LoadRequest& req,
                                       int64_t want_ctx, const std::vector<uint64_t>& room,
                                       const std::vector<int>& devices, const model::SplitCut* precomputed = nullptr) const;
    /// Builds the mandatory + expert-weighted SplitSpec for `model::split_cut()`.
    model::SplitSpec build_split_spec(const model::GpuCards& compute_gpus, const model::LoadRequest& req,
                                      int64_t want_ctx, const std::vector<uint64_t>& room,
                                      model::SplitSpec* mandatory_out = nullptr,
                                      uint64_t* dsp_head_out = nullptr, uint64_t* dsp_other_out = nullptr,
                                      uint64_t* dsp_w_head_out = nullptr, uint64_t* dsp_w_other_out = nullptr,
                                      DsparkPackSizes* dsp_sizes_out = nullptr) const;
    /// The global layer index card `card`'s tier layer 0 covers (0 with one card, where every layer is the tier's).
    int tier_lo(int card = 0) const { return tier_lo_[(size_t) card]; }
    /// The layer count of card `card`'s tier (every layer with one card).
    int tier_layers(int card = 0) const { return tier_n_[(size_t) card]; }
    /// The prompt path's and the images' host buffers, allocated before the RAM tier is sized.
    PromptHost& prompt_host() const { return prompt_host_; }
    /// The image encoders' cuBLAS handle, opened by the expert tier at load when images are on.
    VisionBlas& vision_blas() const { return vision_blas_; }
    /// Applies the loaded runtime output-projection edit (if active and non-zero for `il`/`site`) in place on `y[T][n_embd]`.
    void apply_proj_edit(int il, ProjEditSite site, float* y, int T, void* stream) const;

private:
    // ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;

    /// Scans F32 router weights in `fd` and records exact-BF16 tensors in `router_bf16_`.
    bool scan_exact_bf16_routers(int fd, std::string& err);
    /// Opens the pack and allocates every dense tensor, their reads queued in `reads` (or overridden in place).
    bool load(core::LoadPlan& reads, const std::string& ple_io, uint64_t ple_row_cache, const std::string& weight_override,
              std::string& err);
    void free_dense_slabs();
    /// Loads and uploads `--proj-edit` bases onto every active compute card.
    bool load_proj_edit_device(const std::string& path, std::string& err);

    core::LoadPlan* planning_ = nullptr;
    CacheFormat cache_format_ = CacheFormat::Fp8;
    Pack pack_;
    model::ModelDesc desc_;
    std::array<void*, kMaxSplitCards> dense_slab_{};
    std::array<int, kMaxSplitCards> dense_slab_dev_{-1, -1, -1, -1};
    std::map<std::string, DevTensor> dev_;
    std::unordered_set<std::string> router_bf16_;   ///< F32 router tensors verified exact BF16 at plan time
    void* vhead_proxy_ = nullptr;             ///< external 2-bit proxy of Q6_K/fallback Q8_0 output.weight on head_card()
    void* vhead_ws_ = nullptr;                ///< shared ~266 KiB scratch for q6k_vhead / q80_vhead / q80p_vhead_cert
    bool head_is_q80p_ = false;               ///< true when output.weight is packed in-place as q80p bit planes (0 MiB proxy)
    std::string diag_dump_, path_;
    int diag_tier_ram_ = -1, diag_tier_vram_ = -1;
    model::GpuCards gpus_;                    ///< the cards the load received
    int device_ = 0;
    int nc_ = 1;                              ///< active compute cards (1, or 2..kMaxSplitCards in split mode)
    std::array<int, kMaxSplitCards + 1> split_cuts_{0, 0, 0, 0, 0}; ///< [0..nc_] layer boundaries per compute card
    std::array<int, kMaxSplitCards> card_devs_{-1, -1, -1, -1};     ///< CUDA device per compute card
    std::array<int, kMaxSplitCards> rep_kv_layer_{-1, -1, -1, -1};  ///< replicated kv-source layer per card (-1: none)
    int drafter_card_ = 0;                    ///< gpu-mode split: the card the drafter runs on (0..nc_-1)
    mutable uint64_t split_dsp_head_ = 0;     ///< gpu-mode split: the drafter's bytes on the head card (0: no drafter counted)
    mutable uint64_t split_dsp_other_ = 0;    ///< ... on a non-head card, its copy of the output matrix included
    std::vector<uint64_t> split_need_;        ///< the split's bytes on each card, as the cut counted them
    mutable std::vector<uint64_t> split_room_;   ///< what each card had for the model at the cut
    std::vector<uint64_t> split_peer_free_;   ///< split+peer: initial free VRAM of peer cards gpus_[nc_..N-1] before tier open
    mutable model::SplitSpec split_spec_;     ///< the spec split_spec built, kept so a moved cut can re-count cards' bytes
    const model::LoadRequest* req_ = nullptr; ///< what split_spec reads while plan runs
    std::array<int, kMaxSplitCards> tier_lo_{};       ///< the first global layer each card's tier covers
    std::array<int, kMaxSplitCards> tier_n_{};        ///< the MoE layers each card's tier holds
    model::LoadRequest tiers_;
    mutable PromptHost prompt_host_;   // before the tier: the tier goes first
    mutable uint32_t split_ram_only_mask_ = 0;   // bits of cards whose tiers reported 0 file-backed experts
    mutable std::array<std::shared_ptr<void>, kMaxSplitCards> decode_iws_;
    mutable std::array<std::shared_ptr<void>, kMaxSplitCards> ops_scratch_, window_rows_, batch_graphs_;   // before shared_tier_: peers drain before ex_rows_ is freed
    mutable std::array<SharedTier, kMaxSplitCards> shared_tier_;
    mutable prefillp::HeldPrompt held_prompt_;
    mutable std::mutex shared_prefill_mu_;
    mutable std::shared_ptr<Prefill> shared_prefill_;
    mutable std::array<std::shared_ptr<AttnBatch>, kMaxSplitCards> shared_attn_batch_;
    mutable std::array<int, kMaxSplitCards> shared_attn_batch_cap_{};
    mutable SoloGraphOwner<Session> solo_graph_owner_;
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;   // gpu-mode split: one CPU pool all cards' tiers join
    mutable std::weak_ptr<DsparkDrafter> shared_drafter_;
    mutable std::weak_ptr<DflyDrafter> shared_dfly_;
    mutable model::BatchShared batch_;
    mutable std::array<core::SharedKvPool, kMaxSplitCards> kv_pool_;
    mutable VisionBlas vision_blas_;
    std::string vision_plan_word_;
    int64_t ctx_ = 0;
    uint64_t context_room_ = 0;
    static int64_t ctxp_default();
    int embd_fd_ = -1;
    int experts_fd_ = -1;
    core::RamTable engram_ram_;   // --ple-io ram: the table whole in memory, which the reader below reads
    std::unique_ptr<ngram::PleReader> engram_;
    ProjEditDevice proj_edit_;
};

}  // namespace basalt::models::deepseek41
