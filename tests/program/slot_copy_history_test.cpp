// tests/program/slot_copy_history_test.cpp - SessionRuntime::copy_from_slot token-history synchronization (CPU only):
// verifies both turn-checkpoint (at != nullptr) and idle-end (at == nullptr) cross-slot prefix copies invoke
// set_history with the exact [0, pos) prefix tokens so a subsequent prefill/decode step at `pos` observes
// hist.size() == pos and satisfies consecutive-sequence validation.
#include "session_runtime.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

class FakeHistorySession final : public basalt::model::ModelSession {
public:
    static constexpr size_t kHeadBytes = 16;

    std::vector<int32_t> hist;
    int64_t kv_valid = 0;
    int64_t running_pos = -1;
    bool copy_updates_hist = false;
    bool fail_copy_cells = false;
    bool fail_set_history = false;
    std::string set_history_err = "mock set_history failure";
    std::vector<std::string> calls;
    std::vector<int32_t> last_set_history;
    int64_t last_step_hist_size = -1;

    bool copies_cells() const override { return true; }
    int64_t idle_copy_limit() const override { return 4096; }

    bool can_copy_cells_from(const ModelSession& from, int64_t positions) const override {
        const auto* f = dynamic_cast<const FakeHistorySession*>(&from);
        if (!f || f == this || positions <= 0) return false;
        if (positions > f->kv_valid) return false;
        if (copy_updates_hist && positions > (int64_t) f->hist.size()) return false;
        return true;
    }

    basalt::model::Result copy_cells_from(ModelSession& from, int64_t positions) override {
        calls.push_back("copy_cells_from:" + std::to_string(positions));
        if (!can_copy_cells_from(from, positions))
            return {basalt::model::Status::Error, "source prefix unavailable"};
        if (fail_copy_cells) {
            hist.clear();
            kv_valid = 0;
            return {basalt::model::Status::Refused, "mock kv pool short"};
        }
        auto& f = static_cast<FakeHistorySession&>(from);
        kv_valid = positions;
        if (copy_updates_hist) hist.assign(f.hist.begin(), f.hist.begin() + (size_t) positions);
        return {};
    }

    basalt::model::Result copy_idle_end(ModelSession& from, int64_t positions) override {
        calls.push_back("copy_idle_end:" + std::to_string(positions));
        if (!can_copy_cells_from(from, positions))
            return {basalt::model::Status::Error, "idle prefix unavailable"};
        auto& f = static_cast<FakeHistorySession&>(from);
        kv_valid = positions;
        running_pos = positions;
        if (copy_updates_hist) hist.assign(f.hist.begin(), f.hist.begin() + (size_t) positions);
        return {};
    }

    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState& s) override {
        s = {};
        s.head.assign(kHeadBytes, 0x5A);
        return {};
    }

    basalt::model::Result running_restored(int64_t pos, const uint8_t*) override {
        calls.push_back("running_restored:" + std::to_string(pos));
        if (pos > kv_valid) return {basalt::model::Status::Error, "restore past valid KV"};
        running_pos = pos;
        if ((int64_t) hist.size() > pos) hist.resize((size_t) pos);
        return {};
    }

    basalt::model::Result set_history(const int32_t* tokens, int64_t n) override {
        calls.push_back("set_history:" + std::to_string(n));
        if (fail_set_history) return {basalt::model::Status::Error, set_history_err};
        if (n < 0 || (n > 0 && tokens == nullptr))
            return {basalt::model::Status::Error, "invalid history"};
        if (n == 0) hist.clear();
        else hist.assign(tokens, tokens + n);
        last_set_history = hist;
        return {};
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        last_step_hist_size = (int64_t) hist.size();
        if (r.pos > 0 && (int64_t) hist.size() < r.pos)
            return {basalt::model::Status::Error, "positions must be consecutive from 0"};
        hist.resize((size_t) r.pos);
        hist.insert(hist.end(), r.tokens, r.tokens + r.n_tokens);
        kv_valid = (int64_t) hist.size();
        return {};
    }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        last_step_hist_size = (int64_t) hist.size();
        if (r.pos > 0 && (int64_t) hist.size() < r.pos)
            return {basalt::model::Status::Error, "positions must be consecutive from 0"};
        hist.resize((size_t) r.pos);
        hist.insert(hist.end(), r.tokens, r.tokens + r.n_tokens);
        kv_valid = (int64_t) hist.size();
        return {};
    }
};

class FakeLoadedModel final : public basalt::model::LoadedModel {
public:
    basalt::model::ModelDesc d{};
    FakeLoadedModel() { d.n_vocab = 32000; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile mf{};
    std::string err{};
    basalt::model::Started started{};
    FakeHistorySession* s0 = nullptr;
    FakeHistorySession* s1 = nullptr;
    std::unique_ptr<SessionRuntime> rt;

    Harness() {
        opts.batch = 2;
        opts.max_context = 4096;
        started.model = std::make_unique<FakeLoadedModel>();
        auto u0 = std::make_unique<FakeHistorySession>();
        auto u1 = std::make_unique<FakeHistorySession>();
        s0 = u0.get();
        s1 = u1.get();
        started.sessions.push_back(std::move(u0));
        started.sessions.push_back(std::move(u1));
        rt = std::make_unique<SessionRuntime>(opts, mf, err, started);
        rt->bs.resize(2);
    }
};

std::vector<int32_t> make_tokens(int32_t base, int count) {
    std::vector<int32_t> out((size_t) count);
    for (int i = 0; i < count; ++i) out[(size_t) i] = base + i;
    return out;
}

ConvCheckpoint make_checkpoint(const std::vector<int32_t>& prefix) {
    ConvCheckpoint ck;
    ck.source = ConvCheckpoint::kTurnEnd;
    ck.ids = prefix;
    ck.state_a.resize(FakeHistorySession::kHeadBytes);
    std::memset(ck.state_a.mutable_data(), 0x5A, FakeHistorySession::kHeadBytes);
    return ck;
}

// 1) Turn-checkpoint copy (at != nullptr) must invoke set_history([0, pos)) even when the session's own
//    copy_cells_from does not touch hist_, so a follow-up prefill and decode at `pos` succeed cleanly.
void test_checkpoint_copy_sets_history_and_continues() {
    Harness h;
    h.s0->copy_updates_hist = false;
    h.s1->copy_updates_hist = false;
    h.s0->hist = make_tokens(100, 40);
    h.s0->kv_valid = 40;
    const std::vector<int32_t> prefix(h.s0->hist.begin(), h.s0->hist.begin() + 26);
    const ConvCheckpoint ck = make_checkpoint(prefix);

    h.rt->set_active(1);
    std::string e;
    CHECK(h.rt->copy_from_slot(0, &ck, e));
    CHECK(e.empty());
    CHECK(h.s1->calls == (std::vector<std::string>{"copy_cells_from:26", "running_restored:26", "set_history:26"}));
    CHECK(h.s1->last_set_history == prefix);
    CHECK(h.s1->hist == prefix);
    CHECK(h.s1->kv_valid == 26);
    CHECK(h.s1->running_pos == 26);

    // Follow-up prefill at pos=26 and decode at pos=30 must see hist.size() == pos.
    const std::vector<int32_t> tail = make_tokens(500, 4);
    basalt::model::PrefillRequest pr{};
    pr.tokens = tail.data();
    pr.n_tokens = (int) tail.size();
    pr.pos = 26;
    CHECK(h.s1->prefill_chunk(pr).ok());
    CHECK(h.s1->last_step_hist_size == 26);
    CHECK(h.s1->hist.size() == 30);

    const int32_t next_tok = 900;
    basalt::model::DecodeRequest dr{};
    dr.tokens = &next_tok;
    dr.n_tokens = 1;
    dr.pos = 30;
    CHECK(h.s1->decode_window(dr).ok());
    CHECK(h.s1->last_step_hist_size == 30);
    CHECK(h.s1->hist.size() == 31);
}

// 2) Idle-end copy (at == nullptr) must also call set_history with src.ids[0..pos) so follow-up steps at pos pass.
void test_idle_end_copy_sets_history_and_continues() {
    Harness h;
    h.s0->copy_updates_hist = false;
    h.s1->copy_updates_hist = false;
    const std::vector<int32_t> src_ids = make_tokens(200, 32);
    h.s0->hist = src_ids;
    h.s0->kv_valid = 32;
    h.rt->bs[0].cached = true;
    h.rt->bs[0].active = false;
    h.rt->bs[0].partial = false;
    h.rt->bs[0].swapped = false;
    h.rt->bs[0].ids = src_ids;

    h.rt->set_active(1);
    std::string e;
    CHECK(h.rt->copy_from_slot(0, nullptr, e));
    CHECK(e.empty());
    CHECK(h.s1->calls == (std::vector<std::string>{"copy_idle_end:32", "set_history:32"}));
    CHECK(h.s1->last_set_history == src_ids);
    CHECK(h.s1->hist == src_ids);

    const int32_t next_tok = 777;
    basalt::model::DecodeRequest dr{};
    dr.tokens = &next_tok;
    dr.n_tokens = 1;
    dr.pos = 32;
    CHECK(h.s1->decode_window(dr).ok());
    CHECK(h.s1->last_step_hist_size == 32);
    CHECK(h.s1->hist.size() == 33);
}

// 3) Self-updating model contract (deepseek41): short source hist rejects can_copy_cells_from, rollback clears stale
//    destination history, and failure in restore_running_from or set_history propagates cleanly without stale state.
void test_guards_and_error_propagation() {
    // 3a) Source hist shorter than positions rejects slot_copy_possible / copy_from_slot.
    {
        Harness h;
        h.s0->copy_updates_hist = true;
        h.s1->copy_updates_hist = true;
        h.s0->kv_valid = 40;
        h.s0->hist = make_tokens(10, 12);   // shorter than checkpoint pos=26
        const ConvCheckpoint ck = make_checkpoint(make_tokens(10, 26));
        h.rt->set_active(1);
        CHECK(!h.rt->slot_copy_possible(0, 26));
        std::string e;
        CHECK(!h.rt->copy_from_slot(0, &ck, e));
        CHECK(!e.empty());
        CHECK(h.s1->hist.empty());
    }

    // 3b) Copy failure rolls back stale destination history and never calls running_restored or set_history.
    {
        Harness h;
        h.s0->copy_updates_hist = true;
        h.s1->copy_updates_hist = true;
        h.s0->kv_valid = 30;
        h.s0->hist = make_tokens(10, 30);
        h.s1->kv_valid = 15;
        h.s1->hist = make_tokens(900, 15);
        h.s1->fail_copy_cells = true;
        const ConvCheckpoint ck = make_checkpoint(make_tokens(10, 20));
        h.rt->set_active(1);
        std::string e;
        CHECK(!h.rt->copy_from_slot(0, &ck, e));
        CHECK(e == "mock kv pool short");
        CHECK(h.s1->hist.empty());
        CHECK(h.s1->kv_valid == 0);
        CHECK(h.s1->calls == (std::vector<std::string>{"copy_cells_from:20"}));
    }

    // 3c) Running-state size mismatch stops before set_history.
    {
        Harness h;
        h.s0->kv_valid = 30;
        h.s0->hist = make_tokens(10, 30);
        ConvCheckpoint bad_ck = make_checkpoint(make_tokens(10, 20));
        bad_ck.state_a.resize(FakeHistorySession::kHeadBytes - 4);
        h.rt->set_active(1);
        std::string e;
        CHECK(!h.rt->copy_from_slot(0, &bad_ck, e));
        CHECK(!e.empty());
        CHECK(h.s1->calls == (std::vector<std::string>{"copy_cells_from:20"}));
    }

    // 3d) set_history failure propagates on both checkpoint and idle-end paths.
    {
        Harness h;
        const std::vector<int32_t> src_ids = make_tokens(300, 24);
        h.s0->kv_valid = 24;
        h.s0->hist = src_ids;
        h.s1->fail_set_history = true;
        h.s1->set_history_err = "history write refused";
        const ConvCheckpoint ck = make_checkpoint(src_ids);
        h.rt->set_active(1);
        std::string e;
        CHECK(!h.rt->copy_from_slot(0, &ck, e));
        CHECK(e == "history write refused");
        CHECK(h.s1->calls == (std::vector<std::string>{"copy_cells_from:24", "running_restored:24", "set_history:24"}));

        h.s1->calls.clear();
        h.rt->bs[0].cached = true;
        h.rt->bs[0].ids = src_ids;
        e.clear();
        CHECK(!h.rt->copy_from_slot(0, nullptr, e));
        CHECK(e == "history write refused");
        CHECK(h.s1->calls == (std::vector<std::string>{"copy_idle_end:24", "set_history:24"}));
    }
}

}  // namespace

int main() {
    test_checkpoint_copy_sets_history_and_continues();
    test_idle_end_copy_sets_history_and_continues();
    test_guards_and_error_propagation();
    if (g_fail != 0) {
        std::printf("slot_copy_history_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("slot_copy_history_test: ok\n");
    return 0;
}
