// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "state.hpp"

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media,
                                                   std::string_view scope) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    const uint64_t now_ns = o.conversation_cache_ttl_s > 0 ? basalt::core::conversation_monotonic_ns() : 0;
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        out[b].held = (int64_t) h->size();
        const bool is_solo = b == 0 && slot0_solo() && live_ok && !live.empty();
        const bool no_store = !is_solo && bs[b].no_store;
        const std::string& slot_scope = is_solo ? live_scope : bs[b].scope;
        const uint64_t slot_ts = is_solo ? live_ts : bs[b].last_used_ns;
        if (no_store || slot_scope != scope ||
            !basalt::core::conversation_fresh(slot_ts, o.conversation_cache_ttl_s, now_ns)) {
            continue;
        }
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        const auto& cks = is_solo ? checks : bs[b].checks;
        for (auto it = cks.rbegin(); it != cks.rend(); ++it) {
            const ConvCheckpoint& c = *it;
            if (c.scope != scope || !basalt::core::conversation_fresh(c.last_used_ns, o.conversation_cache_ttl_s, now_ns))
                continue;
            const int64_t cl = (int64_t) c.ids.size();
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()))
                match = cl;
            // the restore respells a reply sent back in other tokens against the slot's checkpoints too
            // (Request::respell_prompt): the slot meets the prompt there, not only at the ids before that reply
            else if (cl > match && cl > shared && shared > 0 && !media && c.imgs.empty() &&
                     text_tokenizer_note.empty()) {
                const HeldMeet m = meet_held(prompt.data(), n, c.ids.data(), cl, true, bytes);
                if (m.respelled() && respell_cap(respell_grown(m, n), n, 1, slot_context((int) b), false) > 0)
                    match = cl;
            }
        }
        out[b].match = n > 0 ? std::min(match, n - 1) : 0;
        out[b].turn = !media && match > 0 && match < out[b].held &&
                      (basalt::core::conversation_keeps_latest_turn(cks, match) ||
                       basalt::core::conversation_keeps_anchor(cks, match));
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    char* after = nullptr;
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, &after, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        prompts.erase(handle);
        return;
    }
    std::string scope;
    if (after != nullptr) {
        std::istringstream is(after);
        for (std::string tok; is >> tok;) {
            if (tok.rfind("scope=", 0) == 0) scope = tok.substr(6);
        }
    }
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p.ids, p.media, scope))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held) +
                 (m.turn ? ":turn" : "");
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
