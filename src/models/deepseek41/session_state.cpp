// src/models/deepseek41/session_state.cpp - Session state: running state, memory limits, expert counts and map, cell save and restore, KV trim and room.
#include "models/deepseek41/session_internal.hpp"
#include "basalt/core/profile_learning.hpp"

#include <thread>

namespace basalt::models::deepseek41 {

void Session::between_requests() {
    const auto& opt = m_.tiers();
    if (core::profile_save_due(!opt.expert_profile_save.empty(), opt.expert_profile_save_min,
                               profile_saved_at_, std::chrono::steady_clock::now()))
        save_profile("periodic");
}

void Session::end_serving() {
    if (!m_.tiers().expert_profile_save.empty()) save_profile("exit");
}

void Session::save_profile(const char* why) {
    // All slots share the model's tiers. The serving loop calls only slot zero once the last request finishes.
    int64_t lookups = 0;
    for (int card = 0; card < m_.cards(); ++card) {
        const auto& t = m_.shared_tier(card).tier;
        if (!t) return;
        lookups += t->lookups() + t->offloaded();
    }
    if (lookups == saved_lookups_) return;
    profile_saved_at_ = std::chrono::steady_clock::now();
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (int card = 0; card < m_.cards(); ++card) m_.shared_tier(card).tier->append_profile(pairs);
    const auto& path = m_.tiers().expert_profile_save;
    std::string err;
    if (pairs.size() != (size_t) g_.n_layers * g_.n_expert) {
        basalt::log::warn("basalt serve", "the expert profile was not saved: incomplete layer coverage");
    } else if (core::write_expert_profile(path, g_.n_layers, g_.n_expert, pairs, err)) {
        saved_lookups_ = lookups;
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", path.c_str(), why);
    } else {
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", err.c_str());
    }
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (!ops_) return {model::Status::NotImplemented, "no state yet"};
    if (save) {
        if (!running_guard_.can_save()) return {model::Status::Error, kStoppedState};
        if (!prefillp::may_save(pos, whole_from_)) return {model::Status::Error, kSkippedRows};
        sync_rewind(pos);
    }
    s.regions.clear();
    s.peer_regions.clear();
    s.further.clear();
    s.peer_stream = nullptr;
    s.peer_device = -1;
    op_[(size_t) 0]->turn_regions(s.regions);
    s.stream = stream_on(0);
    if (nc_ >= 2) {   // card 1's pieces follow card 0's in the checkpoint's bytes, moved on card 1
        op_[(size_t) 1]->turn_regions(s.peer_regions);
        s.peer_stream = stream_on(1);
        s.peer_device = cs_[(size_t) 1].dev;
    }
    for (int c = 2; c < nc_; ++c) {   // cards 2..nc_-1 follow peer_regions in card order
        core::RunningState::LaterCard later;
        op_[(size_t) c]->turn_regions(later.regions);
        later.stream = stream_on(c);
        later.device = cs_[(size_t) c].dev;
        s.further.push_back(std::move(later));
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    if (pos > kv_valid_) return {model::Status::Error, "deepseek41: cannot restore running state past valid KV cells"};
    for (int c = 0; c < nc_; ++c) op_[(size_t) c]->turn_restored();
    running_guard_.on_restore();
    whole_from_ = 0;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    feat_n_ = 0;
    clear_feat_stage_state();
    last_drawn_.drawn = false;
    if (drafter_) drafter_->forget_from(dwin_, pos);
    invalidate_dfly_tap();
    return {};
}

model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t[kMaxSplitCards] = {};
    for (int c = 0; c < nc_; ++c) {
        t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
    }
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    m_.release_held_prompt();
    if (low) release_any_solo_graphs();
    expert_slots = 0;
    if (low) {
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            t[c]->lend_all();
        }
    } else {
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->reclaim(e)) return {model::Status::Error, e};
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            t[c]->grow_start();
        }
        bool grew = true;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->grow_finish()) grew = false;
        }
        if (!grew) return {model::Status::Error, "failed to grow the VRAM expert tiers"};
    }
    for (int c = 0; c < nc_; ++c) expert_slots += t[c]->gpu_slots();
    return {};
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t[kMaxSplitCards] = {};
    for (int c = 0; c < nc_; ++c) {
        t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
    }
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    m_.release_held_prompt();
    release_any_solo_graphs();
    expert_slots = 0;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (!t[c]->replan(mib, e)) return {model::Status::Error, e};
        expert_slots += t[c]->gpu_slots();
    }
    return {};
}

Session::ExpertCounts Session::expert_counts() const { return core::tier_counts(tiers()); }

std::vector<Session::CardExperts> Session::experts_by_card() const { return core::tier_cards(tiers()); }

double Session::off_card_expert_share() const {
    const int64_t total = (int64_t) g_.n_layers * (int64_t) g_.n_expert;
    if (total <= 0) return 0.0;
    int64_t on_card = 0;
    for (const core::ExpertTier* t : tiers())
        if (t != nullptr) on_card += t->gpu_slots();
    return std::clamp((double) (total - on_card) / (double) total, 0.0, 1.0);
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return core::tier_map(tiers(), total, homes, routed);
}

std::string Session::info_words() const {
    const std::string kv = m_.cache_format() == CacheFormat::Fp8 ? "kv=fp8+fp4" : "kv=fp16";
    const std::string words = core::tier_info_words(tiers(), kv);
    // the caches grow with the conversation: a whole context's bytes beyond what the load reported
    const std::string room = m_.context_room() > 0
        ? " " + core::kv_room_word(core::LoadProgress::cuda(0), m_.context_room(), m_.context()) : std::string();
    const std::string vplan = m_.vision_plan_word().empty() ? std::string() : " " + m_.vision_plan_word();
    return (words.empty() ? kv : words) + room + vplan;
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->cache_bytes(positions);
    return n;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    std::string e;
    kv.clear();
    for (int c = 0; c < nc_; ++c) {
        std::vector<core::ConversationKv> part;
        if (!op_[(size_t) c]->save_cache(stream_on(c), positions, part, e)) return {model::Status::Error, e};
        kv.insert(kv.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
    }
    return {};
}

// The tokens below `positions` come back with them, so the n-gram history is the caller's `tokens`.
// Each card restores its own owned + replicated caches (uploading L20 to both Stage 1 and Stage 2 in parallel on 3+ stages).
model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    std::string e;
    if (!ensure_positions(positions, e))
        return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, e};
    bool all_distinct = nc_ > 1;
    for (int a = 0; all_distinct && a < nc_; ++a)
        for (int b = a + 1; b < nc_; ++b)
            if (cs_[(size_t) a].dev == cs_[(size_t) b].dev) all_distinct = false;
    if (nc_ > 2 && all_distinct) {
        std::array<std::string, kMaxSplitCards> errs;
        std::array<bool, kMaxSplitCards> ok{};
        std::vector<std::thread> th;
        th.reserve((size_t) (nc_ - 1));
        for (int c = 1; c < nc_; ++c) {
            th.emplace_back([&, c] {
                ok[(size_t) c] = op_[(size_t) c]->restore_cache(stream_on(c), kv, errs[(size_t) c]);
            });
        }
        ok[0] = op_[0]->restore_cache(stream_on(0), kv, errs[0]);
        for (std::thread& t : th) t.join();
        for (int c = 0; c < nc_; ++c)
            if (!ok[(size_t) c])
                return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, errs[(size_t) c]};
    } else {
        for (int c = 0; c < nc_; ++c)
            if (!op_[(size_t) c]->restore_cache(stream_on(c), kv, e))
                return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, e};
    }
    kv_valid_ = positions;
    running_guard_.on_restore();
    feat_n_ = 0;
    clear_feat_stage_state();
    last_drawn_.drawn = false;
    has_sampling_ = false;
    if (drafter_) drafter_->reset(dwin_);
    invalidate_dfly_tap();
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (n < 0 || (n > 0 && tokens == nullptr))
        return {model::Status::Error, "deepseek41: invalid token history"};
    if (prefill_) prefill_->cancel_ahead();
    drop_row0();
    if (n == 0) hist_.clear();
    else hist_.assign(tokens, tokens + n);
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* f = dynamic_cast<const Session*>(&from);
    if (!f || &f->m_ != &m_ || f == this || f->nc_ != nc_ || positions <= 0 || positions > m_.context())
        return false;
    if (!ops_ || !f->ops_ || positions > f->kv_valid_ || positions > (int64_t) f->hist_.size() ||
        !f->running_guard_.can_save() || !prefillp::may_save(positions, f->whole_from_))
        return false;
    for (int c = 0; c < nc_; ++c)
        if (!op_[(size_t) c] || !f->op_[(size_t) c] || f->op_[(size_t) c]->backed_positions() < positions)
            return false;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::Error, "deepseek41: source slot prefix is not available for sharing"};
    auto& f = static_cast<Session&>(from);
    if (positions > (int64_t) f.hist_.size())
        return {model::Status::Error, "deepseek41: source slot token history is shorter than shared prefix"};
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (cudaStreamSynchronize(f.stream_on(c)) != cudaSuccess)
            return {model::Status::Error, "deepseek41: source stream sync failed before prefix share"};
        if (cudaStreamSynchronize(stream_on(c)) != cudaSuccess)
            return {model::Status::Error, "deepseek41: destination stream sync failed before prefix share"};
    }
    const auto reset_ephemeral = [&] {
        for (int c = 0; c < nc_; ++c) op_[(size_t) c]->turn_restored();
        if (prefill_) prefill_->cancel_ahead();
        drop_row0();
        in_prompt_ = false;
        reopen_plan_ = 0;
        tap_rows_ = 0;
        whole_from_ = 0;
        feat_pos0_ = 0;
        feat_n_ = 0;
        clear_feat_stage_state();
        for (int c = 0; c < kMaxSplitCards; ++c) feat_ev_ready_[c] = false;
        holding_ = false;
        last_drawn_.drawn = false;
        last_alpha_n_ = 0;
        has_sampling_ = false;
        history_len_ = 0;
        head_vstate_ = {};
        if (drafter_) drafter_->reset(dwin_);
        invalidate_dfly_tap();
    };
    clear_kv_pool_short();
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        if (!op_[(size_t) c]->share_prefix_from(*f.op_[(size_t) c], positions, stream_on(c), e)) {
            for (int j = 0; j < nc_; ++j) {
                core::OnDevice here(cs_[(size_t) j].dev);
                op_[(size_t) j]->trim_to(0);
            }
            hist_.clear();
            kv_valid_ = 0;
            kv_reserved_ = 0;
            running_guard_.on_trim(0);
            reset_ephemeral();
            return {any_kv_pool_short() ? model::Status::Refused : model::Status::Error, e};
        }
    }
    hist_.assign(f.hist_.begin(), f.hist_.begin() + (size_t) positions);
    kv_valid_ = positions;
    kv_reserved_ = std::max(kv_reserved_, positions);
    running_guard_.on_restore();
    reset_ephemeral();
    return {};
}

void Session::kv_trim(int64_t positions) {
    const int64_t keep = std::max<int64_t>(0, positions);
    kv_reserved_ = std::min(kv_reserved_, keep);
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        op_[(size_t) c]->trim_to(keep);
    }
    kv_valid_ = std::min(kv_valid_, keep);
    running_guard_.on_trim(keep);
    if ((int64_t) hist_.size() > keep) {
        hist_.resize((size_t) keep);
        if (keep < whole_from_) whole_from_ = 0;
        feat_n_ = 0;
        clear_feat_stage_state();
        last_drawn_.drawn = false;
        if (drafter_) drafter_->forget_from(dwin_, keep);
        invalidate_dfly_tap();
    }
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool(0).pool;
    uint64_t backed = 0;
    for (const CardKv& c : kv_by_card()) backed += c.bytes;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) backed / 1048576.0);
    return line;
}

// Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted).
// While a concurrent prefill intentionally holds a bounded partial-lend workspace (`between_hold`), suppress
// reclaiming that slice here so `pool_yield` does not evict parked conversations or fight the held prompt.
uint64_t Session::kv_room_wanted(int64_t) {
    if (m_.held_prompt().between_hold) return 0;
    uint64_t want = 0;
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t || t->closed_wanted(0) == 0) continue;
        core::OnDevice here(cs_[(size_t) c].dev);
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
    }
    return want;
}

// Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the tiers' closed slots
// open again.
void Session::kv_room_take() {
    if (m_.held_prompt().between_hold) return;
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t || t->closed_wanted(0) == 0) continue;
        cudaDeviceSynchronize();
        if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow();
    }
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) out.push_back({m_.card_device(c), op_[(size_t) c]->kv_backing()});
    return out;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

}  // namespace basalt::models::deepseek41
