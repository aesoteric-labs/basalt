// src/models/deepseek41/session_prompt.cpp - Session prompt prefill: chunks, images, embeddings, the prompt path open and close, and the feature taps.
#include "models/deepseek41/prefill_joined_plan.hpp"
#include "models/deepseek41/session_internal.hpp"
#include "models/deepseek41/prefill_stq_plan.hpp"

namespace basalt::models::deepseek41 {

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    invalidate_dfly_tap();
    if (!running_guard_.begin_pos(r.pos)) return {model::Status::Error, kStoppedState};
    if (!prefillp::may_resume(r.pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(r.pos, prefillp::prompt_keep_positions(r.pos, r.n_tokens, r.total_tokens, r.rows_after));
    settle_tier();
    {
        std::string fe;
        if (!flush_features(r.pos, fe)) return {model::Status::Error, fe};
    }
    if (!in_prompt_ || r.pos == 0) {
        if (r.pos == 0 && !r.others && !r.between && !r.beside) {
            forget_tier_use();   // cold solo prompt: its topic may differ from the last one's
        } else {
            decay_tier_use();    // concurrent slots decoding or multi-turn continuation: decay gently instead of wiping
        }
        reopen_plan_ = 0;
    }
    in_prompt_ = r.more;
    if (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt) {
        std::string err;
        const int batched = r.n_tokens;
        // a read closed between chunks for the windows reopens for its remaining tokens, so a short
        // trailing remainder stays on the short-prompt path beside the warm VRAM tier instead of re-lending it
        const int prev_plan = reopen_plan_;
        const int plan_tokens = prefillp::plan_chunk_tokens(reopen_plan_, r.total_tokens, r.n_tokens, r.more, r.between);
        reopen_plan_ = 0;
        // a final short tail after a yield boundary runs decode windows on the whole tier
        // instead of reopening a prompt workspace just for a handful of tokens
        const prefillp::Dims pdims = m_.prompt_dims();
        if (!prefill_ && !r.more && prefillp::use_step_tail_no_lend(pdims, r.n_tokens) &&
            std::max(prev_plan, plan_tokens) >= kLendTierTokens) {
            if (!ensure_positions(r.pos + r.n_tokens, err)) return positions_failed(err);
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, err};
            }
            return {};
        }
        {
            const bool bounded_lend = can_bounded_lend();
            const int first_min = prefillp::min_prefill_chunk(pdims, plan_tokens, bounded_lend);
            if (prefill_ && !prefillp::reuse_prompt_workspace(pdims, prefill_->capacity(), plan_tokens, short_prompt_,
                                                              between_hold_, r.between,
                                                              r.grow_workspace ? prefill_planned_ : 0)) {
                if (short_prompt_) {
                    release_held_prompt();
                } else {
                    // growing an existing workspace (e.g. between_hold -> solo): drop without reclaiming and re-lending
                    drop_prefill();
                }
            }
            open_prompt_path(plan_tokens);
            if (!prefill_ && plan_tokens >= kLendTierTokens) lend_tiers(prefill_lend_bytes(plan_tokens));
            // the caches take their memory before the prompt workspaces do
            if (!ensure_positions_for_prompt(r.pos + r.n_tokens, err)) return positions_failed(err);
            // Under explicit pacing overrides on packs that expand above the default concurrent chunk, top up bounded
            // partial lending if KV growth reduced free VRAM before make_prefill_fit().
            if (!prefill_ && r.grow_workspace && bounded_lend &&
                prefillp::concurrent_max_chunk(pdims, bounded_lend) > prefillp::concurrent_chunk(pdims, bounded_lend) &&
                plan_tokens > prefillp::concurrent_chunk(pdims, bounded_lend))
                lend_tiers(prefill_lend_bytes(plan_tokens));
            if (!prefill_ && !make_prefill_fit(plan_tokens, err, first_min)) {
                // a long context's caches left no room: a short prompt/tail runs decode windows
                // beside the hot VRAM tier without lending it or wiping cached batch CUDA graphs;
                // a longer read borrows a bounded slice of the tier's memory first.
                if (prefillp::use_step_tail_no_lend(pdims, r.n_tokens)) {
                    if (short_prompt_) {
                        short_prompt_ = false;
                        m_.held_prompt().clear_if(this);
                        if (!r.more) in_prompt_ = false;
                    } else {
                        close_prompt_path(/*reset_prompt=*/!r.more, /*warm_for_decode=*/false, /*restore_lent=*/true);
                    }
                    if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                        in_prompt_ = false;
                        return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, err};
                    }
                    return {};
                }
                err.clear();
                short_prompt_ = false;
                lend_tiers(prefill_lend_bytes(plan_tokens));
                if (!make_prefill_fit(plan_tokens, err, first_min)) {
                    // Only drop cached CUDA graphs on genuine VRAM emergency after partial tier lending failed.
                    if (has_any_batch_graphs() || m_.solo_graph_owner().current != nullptr) {
                        err.clear();
                        release_any_solo_graphs();
                        if (make_prefill_fit(plan_tokens, err, first_min)) goto prefill_ready;
                    }
                    err.clear();
                    lend_tiers();
                    if (!make_prefill_fit(plan_tokens, err, prefillp::kMinChunk)) return prompt_no_room(err);
                }
            }
            prefill_ready:
            if (split_) {
                ensure_split_stq_headroom(plan_tokens);
                prefill_->open_split_shares(plan_tokens);
            }
            prefill_->progress = r.progress;
            prefill_->live = r.live;
            prefill_->stop = r.stop;
            tap_rows_ = 0;
            tap_features();
            if (!prefill_->run(r.tokens, batched, r.pos, r.rows_after, hist_, err, r.next_tokens, r.next_n)) {
                tap_rows_ = 0;
                running_guard_.mark_invalid();
                return positions_failed(err);
            }
            kv_valid_ = (int64_t) hist_.size();
            if (prefill_->stopped()) {
                tap_rows_ = 0;
                running_guard_.mark_invalid();
                close_prompt_path(/*reset_prompt=*/true, /*warm_for_decode=*/false, /*restore_lent=*/!short_prompt_);
                return {};
            }
            if (prefill_->left_rows()) whole_from_ = prefillp::whole_from(r.pos + r.n_tokens + r.rows_after, kWindow);
            if (!r.more) {
                close_prompt_path(/*reset_prompt=*/true, /*warm_for_decode=*/true);
            } else if (r.between) {   // keep the standing or partial-lend workspace intact; only reclaim if lend_all emptied a tier
                if (prefillp::keep_between_workspace(short_prompt_, any_tier_empty())) {
                    if (!short_prompt_) {
                        between_hold_ = true;
                        m_.held_prompt().set(this, /*is_between_hold=*/true, [this] { release_held_prompt(); });
                    }
                    pause_between_chunks();
                } else {
                    reopen_plan_ = plan_tokens;
                    close_prompt_path(/*reset_prompt=*/false, /*warm_for_decode=*/false, /*restore_lent=*/true);
                }
            }
        }
        return {};
    }
    // a short tail of a read in chunks takes the decode path on the whole tier, as after a read that closed for the windows
    if (prefill_) {
        if (!short_prompt_)
            close_prompt_path(/*reset_prompt=*/false, /*warm_for_decode=*/!r.more, /*restore_lent=*/true);
        else if (!r.more)
            close_prompt_path(/*reset_prompt=*/true, /*warm_for_decode=*/true);
    }
    {
        std::string err;
        if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
            if (any_kv_pool_short() && prefill_) {
                drop_prefill();
                err.clear();
                if (step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) return {};
            }
            in_prompt_ = false;
            return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, err};
        }
    }
    return {};
}

model::Result Session::prepare() {
    std::string e;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->expert_tier(e) && !e.empty()) return {model::Status::Error, e};
    return {};
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->turn_bytes();
    return n;
}

void Session::end_prompt() {
    in_prompt_ = false;
    reopen_plan_ = 0;
    tap_rows_ = 0;
    for (int c = 0; c < kMaxSplitCards; ++c) feat_ev_ready_[c] = false;
    last_drawn_.drawn = false;
    has_sampling_ = false;
    if (prefill_) {
        prefill_->cancel_ahead();
        close_prompt_path(/*reset_prompt=*/true, /*warm_for_decode=*/false, /*restore_lent=*/!short_prompt_);
    }
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (bias == nullptr) {   // no bias to upload, so no card to reach
        draws_.set_bias(nullptr, nullptr, e);
        return {};
    }
    ToCard hc(*this, head_);   // the bias rides the head card's stream into its draw
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, e};
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid&) {
    std::string err;
    core::OnDevice here(m_.card_device(0));   // the encoder runs on the run's first card
    core::ExpertTier* t0 = op_[(size_t) 0] ? op_[(size_t) 0]->expert_tier(err) : nullptr;
    if (!image_) {   // this slot's image buffers, filled per request
        image_ = t0 ? m_.prompt_host().take_image() : nullptr;
        if (!image_) return {model::Status::Error, err.empty() ? "deepseek41: no image buffers for this slot" : err};
    }
    vision::Image& img = image_->picture;
    if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, err};
    // The encoder's weights and this picture's work buffers go above the VRAM reserve: in what the tier's extra copies
    // leave, else in the room of all its copies; images_done gives it back. The room is read on the encoder's card.
    const auto above_floor = [&] {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
        return !t0 || free_b >= t0->free_floor();
    };
    const auto lend = [&] {
        if (!t0) return false;
        cudaStreamSynchronize(stream_on(0));
        t0->lend_all();
        return true;
    };
    if (!vis_) {
        m_.release_held_prompt();
        release_any_solo_graphs();
        cudaStreamSynchronize(stream_on(0));
        vis_borrowed_ = true;
        if (t0) t0->shrink();
        vision::Mmproj mp;
        if (!m_.open_mmproj(mp, err)) { images_done(); return {model::Status::Error, err}; }
        vis_ = std::make_unique<VisionEncoder>();
        bool loaded = vis_->init(mp, m_.vision_blas(), err);
        if (!loaded && lend()) {
            vis_ = std::make_unique<VisionEncoder>();
            err.clear();
            loaded = vis_->init(mp, m_.vision_blas(), err);
        }
        if (!loaded) { images_done(); return {model::Status::Error, err}; }
        vis_merge_ = mp.hp().merge;
        vis_min_pixels_ = mp.hp().min_pixels;
    }
    const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
    bool room = vis_->reserve(pl, err) && above_floor();
    if (!room && lend()) {
        err.clear();
        room = vis_->reserve(pl, err) && above_floor();
    }
    if (!room) {
        if (err.empty()) err = "not enough free device memory for the image encoder above the VRAM reserve";
        images_done();
        return {model::Status::Error, err};
    }
    std::vector<float>& patches = image_->patches;
    image_patches(img, pl, patches);
    if (!vis_->encode(patches, pl, rows, err)) { images_done(); return {model::Status::Error, err}; }
    n_rows = pl.n_tokens();
    return {};
}

void Session::images_done() {
    if (image_) {   // the picture's decode and patch rows leave with the request
        std::vector<uint8_t>().swap(image_->picture.rgb);
        std::vector<float>().swap(image_->patches);
    }
    if (!vis_borrowed_) return;
    vis_borrowed_ = false;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    vis_.reset();
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) {
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow_start();
        }
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->grow_finish();
    }
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (!running_guard_.begin_pos(pos)) return {model::Status::Error, kStoppedState};
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(pos, pos + n_rows);
    settle_tier();
    std::string err;
    const prefillp::Dims pdims = m_.prompt_dims();
    const int first_min = prefillp::min_prefill_chunk(pdims, n_rows, can_bounded_lend());
    if (prefill_ && !prefillp::reuse_prompt_workspace(pdims, prefill_->capacity(), n_rows, short_prompt_,
                                                      between_hold_, /*between=*/false)) {
        if (short_prompt_) {
            release_held_prompt();
        } else {
            drop_prefill();
        }
    }
    if (!in_prompt_ || pos == 0) {
        if (pos == 0 && m_.sessions() <= 1) forget_tier_use();
        else decay_tier_use();
    }
    reopen_plan_ = 0;
    in_prompt_ = true;   // keep prompt state across text -> image -> text so trailing text chunks do not forget mid-prompt
    open_prompt_path(n_rows);
    if (!prefill_ && n_rows >= kLendTierTokens) lend_tiers(prefill_lend_bytes(n_rows));
    if (!ensure_positions_for_prompt(pos + n_rows, err)) return positions_failed(err);
    if (!prefill_ && !make_prefill_fit(n_rows, err, first_min)) {
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(n_rows));
        if (!make_prefill_fit(n_rows, err, first_min)) {
            if (has_any_batch_graphs() || m_.solo_graph_owner().current != nullptr) {
                err.clear();
                release_any_solo_graphs();
                if (make_prefill_fit(n_rows, err, first_min)) goto emb_prefill_ready;
            }
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(n_rows, err, prefillp::kMinChunk)) return prompt_no_room(err);
        }
    }
    emb_prefill_ready:
    if (split_) {
        ensure_split_stq_headroom(n_rows);
        prefill_->open_split_shares(n_rows);
    }
    prefill_->progress = nullptr;
    prefill_->live = nullptr;
    prefill_->stop = nullptr;
    tap_rows_ = 0;
    tap_features();
    if (!prefill_->run_embeddings(rows, n_rows, pos, hist_, err)) {
        tap_rows_ = 0;
        running_guard_.mark_invalid();
        return positions_failed(err);
    }
    kv_valid_ = (int64_t) hist_.size();
    close_prompt_path(/*reset_prompt=*/false, /*warm_for_decode=*/false, /*restore_lent=*/!short_prompt_);
    return {};
}

// ---- the KV pool (model/adapter.hpp): each card's compressed caches back from that card's pool (DsModel::kv_pool)
model::Result Session::kv_back(int64_t positions) {
    if (positions > m_.context()) return {model::Status::Refused, "deepseek41: positions past the context"};
    std::string e;
    if (ensure_positions(positions, e)) {
        kv_reserved_ = std::max<int64_t>(0, positions);
        return {};
    }
    return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, e};
}

bool Session::can_bounded_lend() const {
    bool any = false;
    for (int c = 0; c < nc_; ++c) {
        const core::ExpertTier* t = m_.shared_tier(c).tier.get();
        if (!t) continue;
        any = true;
        if (!t->partial_lend() && t->main_card_homes() == 0) return false;
    }
    return any;
}

bool Session::split_stq_peer_eligible() const {
    bool distinct_dev = false;
    for (int c = 1; c < nc_; ++c)
        if (cs_[(size_t) c].dev != cs_[0].dev) {
            distinct_dev = true;
            break;
        }
    return prefillp::split_stq_peer_eligible(split_, nc_, m_.prompt_dims().stq_dq_bytes > 0, distinct_dev);
}

// The prompt path's workspaces and the expert tier share the card. The tier opens first; the workspaces size to
// the free memory beside it. Once a prompt has run they are released and the tier takes the memory as extra slots,
// which it gives back before the next prompt allocates them again.
// The prompt workspaces for the largest chunk the free memory carries (a long context's caches have taken part of
// the card). The estimate picks the first size to try, and the free memory left after the allocation confirms it.
bool Session::make_prefill_fit(int tokens, std::string& err, int min_chunk) {
    const prefillp::Dims d = m_.prompt_dims();
    const int eff_min = std::max(min_chunk, prefillp::kMinChunk);
    const int max_short = prefillp::short_chunk(d);
    // One session at a time holds a standing prompt workspace bound to its ops/streams. Detach a standing
    // short-prompt holder without freeing VRAM so we can rebind the shared Prefill + AttnBatch directly across slots;
    // any `between_hold` holder releases fully so its lent tier slots return first.
    m_.held_prompt().detach_short_if(this);
    if (std::shared_ptr<Prefill> shared = m_.shared_prefill_copy();
        shared && prefillp::short_prefill_reusable(short_prompt_, shared->capacity(), tokens, max_short) &&
        shared->capacity() >= eff_min) {
        LayerOps* ops_a[kMaxSplitCards] = {};
        void* sts[kMaxSplitCards] = {};
        for (int c = 0; c < nc_; ++c) {
            ops_a[c] = op_[(size_t) c].get();
            sts[c] = stream_on(c);
        }
        if (shared->rebind(ops_a, sts, nc_, err)) {
            prefill_ = std::move(shared);
            prefill_planned_ = 0;
            m_.held_prompt().set(this, /*is_between_hold=*/false, [this] { release_held_prompt(); },
                                 [this] { detach_short_prompt(); });
            return true;
        }
        err.clear();
        shared.reset();
        m_.clear_shared_prefill();
    } else if (m_.has_shared_prefill()) {
        // Long prompt or cached short workspace too small for `tokens` / `eff_min`: release VRAM before planning
        // without clearing `short_prompt_` (which `open_prompt_path` set for the incoming request).
        if (m_.held_prompt().owner == this && !m_.held_prompt().between_hold) m_.held_prompt().clear_if(this);
        if (prefill_) {
            prefill_->detach();
            prefill_.reset();
        }
        m_.clear_shared_prefill();
    }
    // what every card holds is what the chunk gets: a split sizes to the tighter card
    uint64_t free_b = ~0ull, total_b = 0;
    std::string why;
    for (int c = 0; c < nc_; ++c) {
        uint64_t f = 0;
        if (!core::device_memory(m_.card_device(c), f, total_b, why)) {
            err = "deepseek41: cannot read the free device memory: " + why;
            return false;
        }
        free_b = std::min(free_b, f);
    }
    // the reserve stays free through the read: the chunk halves to fit above it
    std::string te;
    uint64_t floor_b = 0;
    for (int c = 0; c < nc_; ++c)
        if (const core::ExpertTier* tier = op_[(size_t) c]->expert_tier(te)) floor_b = std::max(floor_b, tier->free_floor());
    const bool beside = short_prompt_;
    const uint64_t margin = std::max(beside ? prefillp::kShortMargin : prefillp::kMargin, floor_b);
    // a short read keeps its reusable short_chunk workspace when the tiers leave room for it; when they do not,
    // plan for its own size: the chunk this prompt needs may be smaller and still fit beside them, so the run
    // reads it without lending the VRAM expert tier
    int plan_t = beside ? max_short : tokens;   // the token count the standing plan was made for
    prefillp::Fit fit = prefillp::plan_chunk(d, free_b, margin, plan_t, prefillp::kMaxChunk,
                                             beside && tokens < plan_t ? plan_t : eff_min);
    if (beside && !fit.chunk && tokens < plan_t) {
        plan_t = tokens;
        fit = prefillp::plan_chunk(d, free_b, margin, plan_t, prefillp::kMaxChunk, eff_min);
    }
    const prefillp::JoinedWorkspacePlan joined =
        !beside ? prefillp::plan_joined_moe_workspace(d, free_b, margin, plan_t, fit.chunk, prefillp::kMaxChunk, eff_min)
                : prefillp::JoinedWorkspacePlan{};
    if (!fit.chunk && !joined.joined) {
        err = "deepseek41: " + fit.error;
        return false;
    }
    auto try_open = [&](int cap, int attn_cap) -> bool {
        std::string e;
        LayerOps* ops_a[kMaxSplitCards] = {};
        void* sts[kMaxSplitCards] = {};
        for (int c = 0; c < nc_; ++c) {
            ops_a[c] = op_[(size_t) c].get();
            sts[c] = stream_on(c);
        }
        prefill_ = split_ ? make_prefill(m_, ops_a, sts, nc_, cap, e, attn_cap)
                          : make_prefill(m_, *op_[0], stream_on(0), cap, e, attn_cap);
        const uint64_t after = prefillp::joined_chunk_bytes(d, cap, attn_cap, plan_t) -
                               prefillp::joined_workspace_bytes(d, cap, attn_cap) + margin;
        bool fits = prefill_ != nullptr;
        for (int c = 0; fits && c < nc_; ++c) {
            uint64_t f = 0;
            std::string w;
            fits = core::device_memory(m_.card_device(c), f, total_b, w) && f >= after;
        }
        if (fits) {
            cudaGetLastError();   // a larger size that did not fit left its error behind
            prefill_planned_ = short_prompt_ ? 0 : prefillp::target_chunk(tokens);
            if (short_prompt_) {
                m_.set_shared_prefill(prefill_);
                m_.held_prompt().set(this, /*is_between_hold=*/false, [this] { release_held_prompt(); },
                                     [this] { detach_short_prompt(); });
            }
            return true;
        }
        if (prefill_) {
            prefill_->detach();
            prefill_.reset();
        }
        if (!e.empty()) err = e;
        return false;
    };
    if (joined.joined) {
        int ok_attn = 0;
        if (try_open(joined.moe_cap, joined.attn_cap)) {
            ok_attn = joined.attn_cap;
        } else if (joined.attn_cap > prefillp::kMinChunk && prefillp::kMinChunk < joined.moe_cap &&
                   try_open(joined.moe_cap, prefillp::kMinChunk)) {
            ok_attn = prefillp::kMinChunk;
        }
        if (ok_attn > 0) {
            basalt::log::info("basalt deepseek41",
                              "joined-chunk MoE prefill: %d-token MoE sweep over %d-token attention sub-chunks",
                              joined.moe_cap, ok_attn);
            return true;
        }
    }
    for (int cap = fit.chunk; cap >= eff_min; cap /= 2) {
        if (try_open(cap, 0)) return true;
    }
    if (err.empty()) err = "deepseek41: not enough free device memory for the prompt workspaces";
    return false;
}

uint64_t Session::prefill_lend_bytes(int tokens) const {
    const bool split_peer = split_stq_peer_eligible() && tokens >= prefillp::kMinSplitShareTokens;
    return prefillp::lend_bytes(m_.prompt_dims(), tokens, split_peer);
}

// Both cards' tiers, and both cards' caches: a split run asks each card for its own layers.
// When need_bytes > 0 and segmented VMM lending is active, unmap only enough tail segments for the prompt
// workspaces so the remaining hottest experts stay resident in VRAM; fall back to lend_all() otherwise.
void Session::lend_tiers(uint64_t need_bytes) {
    std::string te;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(te)) {
            if (need_bytes > 0 && t->partial_lend() && t->lend(need_bytes)) continue;
            t->lend_all();
        }
    }
}

bool Session::partial_lend_card(int c, uint64_t need_bytes) {
    if (need_bytes == 0) return false;
    std::string te;
    core::OnDevice here(cs_[(size_t) c].dev);
    core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(te) : nullptr;
    if (!t || !t->partial_lend()) return false;
    const int64_t before = t->slots();
    (void) t->lend(need_bytes);
    return t->slots() < before;
}

bool Session::ensure_split_stq_headroom(int plan_tokens) {
    if (!prefill_ || !split_stq_peer_eligible() || plan_tokens < prefillp::kMinSplitShareTokens) return false;
    // Keep the standing zero-lend short_prompt fast path intact for short turns (< kShortChunk); for >= kShortChunk
    // (or any non-short_prompt workspace), partial-lend only tight cards so all split StqPeerPrefill links open.
    if (short_prompt_ && plan_tokens < prefillp::kShortChunk) return false;
    if (prefill_->split_stq_ready(plan_tokens)) return false;
    // If open shares are sized below the incoming chunk, close them first so free-VRAM checks do not count stale buffers.
    const bool had_open = prefill_->split_shares_open();
    if (had_open && prefill_->split_stq_need_reopen(plan_tokens)) prefill_->close_split_shares();
    const int max_t = std::min(prefill_->capacity(), plan_tokens);
    const uint64_t peer_need = prefillp::split_stq_peer_headroom(m_.prompt_dims(), max_t);
    if (peer_need == 0) return false;
    std::array<bool, kMaxSplitCards> card_short{};
    std::string te;
    for (int c = 0; c < nc_; ++c) {
        if (prefill_->split_stq_partner_open(c)) continue;   // card already hosts its open partner StqPeerPrefill
        const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(te) : nullptr;
        const uint64_t floor_b = t ? t->free_floor() : 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(cs_[(size_t) c].dev, free_b, total_b, why) || free_b < floor_b + peer_need)
            card_short[(size_t) c] = true;
    }
    bool lent_any = false;
    for (int c = 0; c < nc_; ++c) {
        if (!card_short[(size_t) c]) continue;
        if (partial_lend_card(c, peer_need + (128ull << 20))) lent_any = true;
    }
    if (!lent_any) return false;
    if (short_prompt_) {
        // Borrowing tier segments for split peer headroom means close_prompt_path must reclaim them on finish.
        m_.held_prompt().clear_if(this);
        short_prompt_ = false;
    }
    // If partial shares were already open (some links off), close them so open_split_shares() opens every link cleanly.
    if (prefill_->split_shares_open()) prefill_->close_split_shares();
    return true;
}

bool Session::ensure_positions(int64_t positions, std::string& err) {
    std::array<int64_t, kMaxSplitCards> prev{};
    for (int c = 0; c < nc_; ++c)
        prev[(size_t) c] = op_[(size_t) c] ? op_[(size_t) c]->backed_positions() : 0;
    const auto run_all = [&] {
        clear_kv_pool_short();
        for (int c = 0; c < nc_; ++c) {
            if (!op_[(size_t) c]->ensure_positions(positions, err)) {
                for (int i = 0; i < c; ++i) {
                    core::OnDevice here(cs_[(size_t) i].dev);
                    op_[(size_t) i]->trim_to(prev[(size_t) i]);
                    op_[(size_t) i]->reclaim_kv_loan();
                }
                return false;
            }
        }
        return true;
    };
    if (run_all()) return true;
    if (any_kv_pool_short() && m_.solo_graph_owner().current != nullptr) {
        release_any_solo_graphs();
        err.clear();
        if (run_all()) return true;
    }
    return false;
}

bool Session::ensure_positions_for_prompt(int64_t positions, std::string& err) {
    if (ensure_positions(positions, err)) return true;
    if (!any_kv_pool_short() || !prefill_) return false;
    // The caches take their memory before the prompt workspaces do: release an existing workspace and retry
    // so KV grows first and make_prefill_fit re-sizes the workspace to the remaining room.
    drop_prefill();
    err.clear();
    return ensure_positions(positions, err);
}

// A prompt that cannot run gives its workspaces back and lets the tier take the memory again, so the engine holds
// nothing for it; the request fails with `err` and the next one starts clean. `status` Refused: there was no room
// for it now (the workspaces or the KV pool), and the engine serves on (a batch admission waits for a slot to end).
model::Result Session::prompt_failed(const std::string& err, model::Status status) {
    in_prompt_ = false;
    reopen_plan_ = 0;
    drop_prefill();
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t) continue;
        if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->grow_finish();
    }
    return {status, err};
}

model::Result Session::positions_failed(const std::string& err) {
    return any_kv_pool_short() ? prompt_no_room(err) : prompt_failed(err);
}

void Session::open_prompt_path(int n_tokens) {
    std::string e;
    // the tiers open at their normal size before anything else takes the cards; the workspaces size to what is left
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t || prefill_) return;
    short_prompt_ = n_tokens <= prefillp::short_prompt_limit(m_.prompt_dims());   // its workspaces fit beside the copies
    if (short_prompt_) return;
    const uint64_t need = prefill_lend_bytes(n_tokens);
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        // For long prompts that immediately call lend_tiers(prefill_lend_bytes), preserve segmented ext_ so
        // lend() can unmap only the exact tail segments needed instead of closing the whole extension arena.
        if (n_tokens >= kLendTierTokens && tc->partial_lend() && tc->mapped_ext() > 0) continue;
        // For medium prompts (short_prompt_limit < n_tokens < kLendTierTokens), borrow only from segmented ext_
        // when its mapped tail covers the shortfall, preserving base slots for decode.
        if (need > 0 && !tc->frozen() && tc->partial_lend() && tc->mapped_ext() > 0) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (core::device_memory(-1, free_b, total_b, why)) {
                const uint64_t target = need + tc->free_floor();
                if (free_b >= target) continue;
                const uint64_t miss = target - free_b;
                if (miss <= (uint64_t) tc->mapped_ext() && tc->lend_bytes(miss)) continue;
            }
        }
        tc->shrink();
    }
}

void Session::settle_tier() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->settle();
    }
}

// A prompt starts, which may change the topic: the lookup counts that pick each card's main card victims start
// again (core::ExpertTier::forget_use; the slots keep their experts).
void Session::forget_tier_use() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->forget_use();
    }
}

void Session::decay_tier_use() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->decay_use();
    }
}

void Session::detach_short_prompt() {
    if (m_.held_prompt().owner == this && !m_.held_prompt().between_hold) m_.held_prompt().clear_if(this);
    if (!short_prompt_ && (!prefill_ || !m_.is_shared_prefill(prefill_))) return;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    if (prefill_) prefill_->detach();
    prefill_.reset();
    short_prompt_ = false;
    prefill_planned_ = 0;
}

void Session::drop_prefill() {
    const bool owns_shared = (prefill_ && m_.is_shared_prefill(prefill_)) ||
                             (m_.held_prompt().owner == this && !m_.held_prompt().between_hold);
    m_.held_prompt().clear_if(this);
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    if (prefill_) {
        prefill_->detach();
        prefill_.reset();
    }
    short_prompt_ = false;
    between_hold_ = false;
    prefill_planned_ = 0;
    if (owns_shared) m_.clear_shared_prefill();
}

void Session::release_held_prompt() {
    const bool was_short = short_prompt_ || (prefill_ && m_.is_shared_prefill(prefill_)) ||
                           (m_.held_prompt().owner == this && !m_.held_prompt().between_hold);
    m_.held_prompt().clear_if(this);
    if (was_short) {
        detach_short_prompt();
        m_.clear_shared_prefill();
        return;
    }
    if (between_hold_) {
        close_prompt_path(/*reset_prompt=*/false, /*warm_for_decode=*/false, /*restore_lent=*/true);
    }
}

bool Session::any_tier_empty() const {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::ExpertTier* tc = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (tc && tc->slots() == 0) return true;
    }
    return false;
}

void Session::pause_between_chunks() {
    // Keep split_shares_ (StqPeerPrefill / PeerShare) open across chunks of an in-progress prompt when every card
    // retains healthy VRAM headroom, avoiding per-chunk CUDA alloc, cuBLAS handle, and worker-thread churn; close them
    // immediately if any card falls below its free floor plus split-share headroom, and on prompt finish, cancel,
    // error, or VRAM pressure.
    std::string e;
    bool tight_vram = false;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (tc) tc->release_peer_reduce();
        if (split_ && prefill_) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            const uint64_t floor_b = tc ? tc->free_floor() : 0;
            if (!core::device_memory(cs_[(size_t) c].dev, free_b, total_b, why) ||
                free_b < floor_b + prefillp::kSplitShareHeadroom)
                tight_vram = true;
        }
    }
    if (tight_vram && prefill_) prefill_->close_split_shares();
}

// A short read's workspaces stay for the next one: the tier planned for them.
void Session::close_prompt_path(bool reset_prompt, bool warm_for_decode, bool restore_lent) {
    if (reset_prompt) in_prompt_ = false;
    std::string e;
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t) return;
    std::array<std::vector<float>, kMaxSplitCards> hists;
    const bool keep_hist_seed = !warm_for_decode && !reset_prompt && !short_prompt_;
    if ((warm_for_decode || keep_hist_seed) && prefill_) {
        for (int c = 0; c < nc_; ++c) {
            const std::vector<float>& rh = prefill_->route_hist(c);
            const size_t want = (size_t) m_.tier_layers(c) * (size_t) g_.n_expert;
            if (want > 0 && rh.size() == want) hists[(size_t) c] = rh;
        }
    }
    if (short_prompt_) {
        if (prefill_) {
            prefill_->close_split_shares();
            if (warm_for_decode || reset_prompt) prefill_->clear_route_hist();
            if (reset_prompt) {
                prefill_->progress = nullptr;
                prefill_->live = nullptr;
                prefill_->stop = nullptr;
            }
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
            if (!tc) continue;
            tc->release_peer_reduce();
            if (warm_for_decode && !hists[(size_t) c].empty()) {
                cudaStreamSynchronize(stream_on(c));   // prefill reads of resident slots finish before background swaps overwrite them
                tc->warm_from_hist(hists[(size_t) c].data(), (int64_t) hists[(size_t) c].size(), /*async_swaps=*/true);
            }
        }
        return;
    }
    drop_prefill();
    const bool do_restore = warm_for_decode || restore_lent;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        tc->release_peer_reduce();
        const float* hist = (warm_for_decode && !hists[(size_t) c].empty()) ? hists[(size_t) c].data() : nullptr;
        if (!tc->reclaim(e, /*restore=*/do_restore, hist))
            basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tc->grow_start(hist);
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        tc->grow_finish();
        if (warm_for_decode && !hists[(size_t) c].empty())
            tc->warm_from_hist(hists[(size_t) c].data(), (int64_t) hists[(size_t) c].size(), /*async_swaps=*/true);
        else if (keep_hist_seed && !hists[(size_t) c].empty())
            tc->seed_heat_from_hist(hists[(size_t) c].data(), (int64_t) hists[(size_t) c].size());
    }
}

// A chunk hands the drafter the target features of its last rows: the window a draft after it attends. Each card
// taps into its own feature rows; the flush assembles the slots across cards (with a split the callback runs on
// the card whose layer tapped, where the resolver stands for that card's rows).
void Session::tap_features() {
    if (!drafter_) return;
    prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
        const int card = m_.card_of(il);
        if (il == feat_first_on_[(size_t) card]) drafter_->after_staging(st);
        const int slot = drafter_->feature_slot(il);
        if (slot < 0) return;
        tap_rows_ = std::min(T, kDsparkWindow);
        const size_t n = (size_t) g_.n_embd;
        dspark_hc_mean(x + (size_t) (T - tap_rows_) * kHcMult * n, tap_rows_, (int) n,
                       dfeat_on(card) + (size_t) slot * n, drafter_->feature_floats(), st);
        if (il == feat_last_on_[(size_t) card]) {
            (void) cudaEventRecord(feat_ev_on(card), (cudaStream_t) st);
            feat_ev_ready_[(size_t) card] = true;
        }
    };
    prefill_->chunk_done = [this](int T, int64_t pos0, std::string& err) {
        clear_feat_stage_state();
        feat_pos0_ = pos0 + T - tap_rows_;
        feat_n_ = tap_rows_;
        tap_rows_ = 0;
        return flush_features(pos0 + T, err);
    };
}

// The features of the last rows before `upto` (the accepted ones) go to the drafter: when every tap card can reach
// the drafter's device directly (local or P2P), gather remote slots asynchronously onto `dfeat_on(drafter_card_)` on
// the drafter's stream behind each tap card's completion event and project directly from device memory without any
// host sync; otherwise fall back to reading each card's slots through pinned host staging.
bool Session::flush_features(int64_t upto, std::string& err) {
    if (!drafter_ || !feat_n_) return true;
    const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
    feat_n_ = 0;
    const bool p2p_gathered = feat_p2p_gathered_;
    feat_p2p_gathered_ = false;
    const auto clear_ready = [&]() {
        for (int c = 0; c < nc_; ++c) feat_ev_ready_[(size_t) c] = false;
    };
    if (staged_) {   // the window's rows were made beside it: the accepted ones move into the rings
        staged_ = false;
        if (drafter_->commit(dwin_, feat_pos0_, q, err)) {
            clear_ready();
            return true;
        }
        if (!err.empty()) {
            clear_ready();
            return false;
        }
    }
    if (!q) {
        clear_ready();
        return true;
    }
    TapSpan spans[16];
    const size_t n_spans = coalesce_tap_spans(
        feat_layers_.data(), feat_layers_.size(), [this](int il) { return m_.card_of(il); }, spans, 16);
    if (can_p2p_all_taps() && n_spans <= 16) {
        const int dst_card = drafter_card_;
        const int dst_dev = cs_[(size_t) dst_card].dev;
        const auto dst_st = static_cast<cudaStream_t>(drafter_->stream());
        for (int c = 0; c < nc_; ++c) {
            if (feat_first_on_[(size_t) c] < 0) continue;
            if (p2p_gathered && c != dst_card) continue;
            if (!feat_ev_ready_[(size_t) c]) {
                core::OnDevice src_here(cs_[(size_t) c].dev);
                if (cudaEventRecord(feat_ev_on(c), stream_on(c)) != cudaSuccess) {
                    clear_ready();
                    err = "deepseek41: cannot record the drafter's feature event";
                    return false;
                }
            }
            core::OnDevice dst_here(dst_dev);
            if (cudaStreamWaitEvent(dst_st, feat_ev_on(c), 0) != cudaSuccess) {
                clear_ready();
                err = "deepseek41: cannot order the drafter's feature rows";
                return false;
            }
        }
        core::OnDevice here(dst_dev);
        const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
        float* dst_base = dfeat_on(dst_card);
        if (!p2p_gathered) {
            for (size_t sp = 0; sp < n_spans; ++sp) {
                const TapSpan& ts = spans[sp];
                if (ts.card == dst_card) continue;
                const int src_dev = cs_[(size_t) ts.card].dev;
                const float* src_base = dfeat_on(ts.card);
                const size_t bytes = ts.count * n * sizeof(float);
                const bool same_dev = (src_dev == dst_dev);
                for (int r = 0; r < q; ++r) {
                    const size_t off = (size_t) r * ff + ts.slot0 * n;
                    const cudaError_t ce =
                        same_dev ? cudaMemcpyAsync(dst_base + off, src_base + off, bytes, cudaMemcpyDeviceToDevice, dst_st)
                                 : cudaMemcpyPeerAsync(dst_base + off, dst_dev, src_base + off, src_dev, bytes, dst_st);
                    if (ce != cudaSuccess) {
                        clear_ready();
                        err = "deepseek41: cannot P2P-copy the drafter's features";
                        return false;
                    }
                }
            }
            if (split_ && cudaEventRecord(feat_xfer_ev_on(dst_card), dst_st) != cudaSuccess) {
                clear_ready();
                err = "deepseek41: cannot record the drafter's feature transfer event";
                return false;
            }
        }
        clear_ready();
        return drafter_->inject_device(dwin_, feat_pos0_, q, dst_base, /*ready_stream=*/nullptr, err);
    }
    const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
    if (!split_) {
        if (feat_ev_ready_[0]) (void) cudaStreamWaitEvent(stream_, feat_ev_on(0), 0);
        clear_ready();
        if (cudaMemcpyAsync(h_dfeat_, dfeat_, (size_t) q * ff * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
        return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
    }
    for (int c = 0; c < nc_; ++c) {
        if (feat_first_on_[(size_t) c] < 0) continue;
        core::OnDevice here(cs_[(size_t) c].dev);
        const float* src = dfeat_on(c);
        const cudaStream_t st = stream_on(c);
        if (feat_ev_ready_[(size_t) c]) {
            if (cudaStreamWaitEvent(st, feat_ev_on(c), 0) != cudaSuccess) {
                clear_ready();
                err = "deepseek41: cannot order the drafter's features";
                return false;
            }
        }
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != c) continue;
            for (int r = 0; r < q; ++r)
                if (cudaMemcpyAsync(h_dfeat_ + (size_t) r * ff + sl * n, src + (size_t) r * ff + sl * n,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    clear_ready();
                    err = "deepseek41: cannot read the drafter's features";
                    return false;
                }
        }
        if (core::window_sync::host_sync(st) != cudaSuccess) {
            clear_ready();
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
    }
    clear_ready();
    return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
}

}  // namespace basalt::models::deepseek41
