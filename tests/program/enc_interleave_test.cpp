// tests/program/enc_interleave_test.cpp - SessionRuntime::enc_command interleaving with active batch decode windows
// (CPU only): verifies that multi-image ENC/ENCM releases encoder borrows (images_done) and runs next_batch_window()
// between images while slots decode, stays single-borrow when idle, interleaves after single-image ENCs, preserves
// queued STOP cancellation via enc_seq_/enc_stop_seq_, triggers post-batch idle hooks when the last slot ends during
// ENC, and aborts cleanly on fatal decode-window error without leaking a borrow.
#include "session_runtime.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

std::string quote_path(const std::string& p) {
    std::ostringstream os;
    os << std::quoted(p);
    return os.str();
}

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.arch = "fake";
        d.n_vocab = 64;
        d.n_embd = 4;
    }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {};
    }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {};
    }
};

struct FakeVisionSession final : basalt::model::ModelSession {
    bool borrowed = false;
    int begin_calls = 0;
    int done_calls = 0;
    int encode_calls = 0;
    int between_calls = 0;
    int sleep_ms = 2;
    std::vector<std::string>* events = nullptr;
    std::vector<int64_t> last_hold_positions;
    std::function<void(int)> after_encode;

    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    void between_requests() override { ++between_calls; }

    void images_begin(const std::vector<ImageKvHold>& holds) override {
        ++begin_calls;
        borrowed = true;
        last_hold_positions.clear();
        for (const auto& h : holds) last_hold_positions.push_back(h.positions);
        if (events) events->push_back("begin");
    }

    basalt::model::Result encode_image(const uint8_t*, size_t, std::vector<float>& rows, int& n_rows,
                                       basalt::model::ImageGrid& grid) override {
        if (sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        const int idx = encode_calls++;
        n_rows = 2;
        grid = {2, 1};
        rows.assign(8, (float) (idx + 1));
        if (events) events->push_back("enc" + std::to_string(idx));
        if (after_encode) after_encode(idx);
        return {};
    }

    void images_done() override {
        ++done_calls;
        borrowed = false;
        if (events) events->push_back("done");
    }
};

struct TestSessionRuntime final : SessionRuntime {
    FakeVisionSession* vses = nullptr;
    int window_calls = 0;
    int decode_while_borrowed = 0;
    int fail_on_window = -1;
    bool finish_all_on_window = false;
    std::vector<std::string>* events = nullptr;

    TestSessionRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                       std::string& err_s, basalt::model::Started& started, FakeVisionSession* vs)
        : SessionRuntime(opts, mf, err_s, started), vses(vs) {}

    bool next_batch_window() override {
        if (vses && vses->borrowed) ++decode_while_borrowed;
        ++window_calls;
        for (BSlot& sl : bs) {
            if (sl.active && !sl.swapped) {
                ++sl.p;
                if (finish_all_on_window) sl.active = false;
            }
        }
        if (events) events->push_back("win");
        if (fail_on_window > 0 && window_calls >= fail_on_window) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return true;
    }
};

struct TempFiles {
    std::filesystem::path dir;
    TempFiles(const char* name) {
        dir = std::filesystem::temp_directory_path() /
              ("basalt_enc_interleave_" + std::string(name) + "_" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(dir);
    }
    ~TempFiles() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::pair<std::string, std::string> make_pair(int idx) const {
        const auto inp = dir / ("in " + std::to_string(idx) + ".bin");
        const auto out = dir / ("out " + std::to_string(idx) + ".sve");
        std::ofstream f(inp, std::ios::binary);
        const char payload[] = "fakeimg";
        f.write(payload, sizeof(payload) - 1);
        return {inp.string(), out.string()};
    }
};

bool valid_sve(const std::string& path, int expected_rows) {
    std::ifstream f(path, std::ios::binary);
    int32_t hdr[5] = {};
    if (!f.read((char*) hdr, sizeof hdr)) return false;
    if (hdr[0] != kEmbeddingsMagic || hdr[1] != expected_rows || hdr[4] != 4) return false;
    std::vector<float> rows((size_t) expected_rows * 4);
    return static_cast<bool>(f.read((char*) rows.data(), (std::streamsize) (rows.size() * sizeof(float))));
}

basalt::model::Started make_started(int slots, FakeVisionSession*& out_ses) {
    basalt::model::Started st;
    st.model = std::make_unique<FakeModel>();
    for (int i = 0; i < slots; ++i) {
        auto s = std::make_unique<FakeVisionSession>();
        if (i == 0) out_ses = s.get();
        st.sessions.push_back(std::move(s));
    }
    return st;
}

void test_active_batch_interleaves_every_image() {
    TempFiles tf("active");
    basalt::program::CommonOptions opts{};
    opts.batch = 8;
    basalt::core::ModelFile mf{};
    std::string err;
    FakeVisionSession* ses = nullptr;
    auto started = make_started(8, ses);
    std::vector<std::string> events;
    ses->events = &events;
    TestSessionRuntime rt(opts, mf, err, started, ses);
    rt.events = &events;
    rt.bs.resize(8);
    for (int b = 0; b < 8; ++b) {
        rt.bs[(size_t) b].active = true;
        rt.bs[(size_t) b].p = 100 + b;
    }

    std::string cmd = "ENCM";
    std::vector<std::string> outs;
    for (int i = 0; i < 6; ++i) {
        auto [inp, out] = tf.make_pair(i);
        cmd += " " + quote_path(inp) + " " + quote_path(out);
        outs.push_back(out);
    }

    CHECK(rt.enc_command(cmd));
    CHECK(ses->encode_calls == 6);
    CHECK(ses->begin_calls == 6);
    CHECK(ses->done_calls == 6);
    CHECK(!ses->borrowed);
    CHECK(rt.decode_while_borrowed == 0);
    CHECK(rt.window_calls >= 6);
    for (const auto& out : outs) CHECK(valid_sve(out, 2));

    // Verify at least one decode window ran between every consecutive pair of images.
    for (int i = 0; i < 5; ++i) {
        auto a = std::find(events.begin(), events.end(), "enc" + std::to_string(i));
        auto b = std::find(events.begin(), events.end(), "enc" + std::to_string(i + 1));
        CHECK(a != events.end() && b != events.end() && a < b);
        CHECK(std::find(a, b, "done") != b);
        CHECK(std::find(a, b, "win") != b);
    }
    // Live slot positions advanced across interleaved windows and were passed to subsequent images_begin().
    CHECK(ses->last_hold_positions.size() == 8);
    CHECK(ses->last_hold_positions[0] > 100);
}

void test_idle_uses_single_borrow_fast_path() {
    TempFiles tf("idle");
    basalt::program::CommonOptions opts{};
    opts.batch = 4;
    basalt::core::ModelFile mf{};
    std::string err;
    FakeVisionSession* ses = nullptr;
    auto started = make_started(4, ses);
    TestSessionRuntime rt(opts, mf, err, started, ses);
    rt.bs.resize(4);

    std::string cmd = "ENC";
    std::vector<std::string> outs;
    for (int i = 0; i < 4; ++i) {
        auto [inp, out] = tf.make_pair(i);
        cmd += " " + quote_path(inp) + " " + quote_path(out);
        outs.push_back(out);
    }

    CHECK(rt.enc_command(cmd));
    CHECK(ses->encode_calls == 4);
    CHECK(ses->begin_calls == 1);
    CHECK(ses->done_calls == 1);
    CHECK(!ses->borrowed);
    CHECK(rt.window_calls == 0);
    for (const auto& out : outs) CHECK(valid_sve(out, 2));
}

void test_single_image_encs_interleave_when_batch_active() {
    TempFiles tf("single");
    basalt::program::CommonOptions opts{};
    opts.batch = 4;
    basalt::core::ModelFile mf{};
    std::string err;
    FakeVisionSession* ses = nullptr;
    auto started = make_started(4, ses);
    TestSessionRuntime rt(opts, mf, err, started, ses);
    rt.bs.resize(4);
    rt.bs[0].active = true;
    rt.bs[1].active = true;

    for (int i = 0; i < 3; ++i) {
        const int before = rt.window_calls;
        auto [inp, out] = tf.make_pair(i);
        CHECK(rt.enc_command("ENC " + quote_path(inp) + " " + quote_path(out)));
        CHECK(valid_sve(out, 2));
        CHECK(rt.window_calls > before);
        CHECK(rt.decode_while_borrowed == 0);
        CHECK(!ses->borrowed);
    }
}

void test_stop_cancels_multi_image_enc_promptly() {
    TempFiles tf("stop");
    basalt::program::CommonOptions opts{};
    opts.batch = 4;
    basalt::core::ModelFile mf{};
    std::string err;
    FakeVisionSession* ses = nullptr;
    auto started = make_started(4, ses);
    TestSessionRuntime rt(opts, mf, err, started, ses);
    rt.bs.resize(4);
    rt.bs[0].active = true;

    ses->after_encode = [&](int idx) {
        if (idx == 1) rt.stop_req.store(true);
    };

    std::string cmd = "ENC";
    for (int i = 0; i < 6; ++i) {
        auto [inp, out] = tf.make_pair(i);
        cmd += " " + quote_path(inp) + " " + quote_path(out);
    }

    CHECK(rt.enc_command(cmd));
    CHECK(ses->encode_calls == 2);
    CHECK(!ses->borrowed);
    CHECK(rt.decode_while_borrowed == 0);
}

void test_queued_stop_before_dispatch_cancels_enc_without_encoding() {
    TempFiles tf("qstop");
    basalt::program::CommonOptions opts{};
    opts.batch = 4;
    basalt::core::ModelFile mf{};
    std::string err;
    FakeVisionSession* ses = nullptr;
    auto started = make_started(4, ses);
    TestSessionRuntime rt(opts, mf, err, started, ses);
    rt.bs.resize(4);
    rt.bs[0].active = true;

    auto [inp, out] = tf.make_pair(0);
    // Simulate input reader thread: ENC queued (enc_seq_ = 1), then STOP arrives before command thread pops ENC.
    rt.enc_seq_.store(1);
    rt.stop_req.store(true);
    rt.enc_stop_seq_.store(1);

    CHECK(rt.enc_command("ENC " + quote_path(inp) + " " + quote_path(out)));
    CHECK(ses->encode_calls == 0);
    CHECK(!ses->borrowed);
    CHECK(!rt.stop_req.load());

    // A stale STOP from before the next ENC (enc_stop_seq_ == 1 < enc_seq_ == 2) must NOT cancel the next ENC.
    rt.enc_seq_.store(2);
    rt.stop_req.store(true);
    CHECK(rt.enc_command("ENC " + quote_path(inp) + " " + quote_path(out)));
    CHECK(ses->encode_calls == 1);
    CHECK(valid_sve(out, 2));
}

void test_dispatch_calls_between_requests_when_last_slot_ends_during_enc() {
    TempFiles tf("idle_hook");
    basalt::program::CommonOptions opts{};
    opts.batch = 2;
    basalt::core::ModelFile mf{};
    std::string err;
    FakeVisionSession* ses = nullptr;
    auto started = make_started(2, ses);
    TestSessionRuntime rt(opts, mf, err, started, ses);
    rt.bs.resize(2);
    rt.bs[0].active = true;
    rt.finish_all_on_window = true;

    auto [inp, out] = tf.make_pair(0);
    rt.in_lines.push_back("ENC " + quote_path(inp) + " " + quote_path(out));
    CHECK(rt.dispatch() == Flow::next);
    CHECK(!rt.batch_on());
    CHECK(ses->between_calls == 1);
}

void test_window_failure_returns_false_and_releases_borrow() {
    TempFiles tf("failwin");
    basalt::program::CommonOptions opts{};
    opts.batch = 2;
    basalt::core::ModelFile mf{};
    std::string err;
    FakeVisionSession* ses = nullptr;
    auto started = make_started(2, ses);
    TestSessionRuntime rt(opts, mf, err, started, ses);
    rt.bs.resize(2);
    rt.bs[0].active = true;
    rt.fail_on_window = 1;

    std::string cmd = "ENC";
    for (int i = 0; i < 3; ++i) {
        auto [inp, out] = tf.make_pair(i);
        cmd += " " + quote_path(inp) + " " + quote_path(out);
    }

    CHECK(!rt.enc_command(cmd));
    CHECK(ses->encode_calls == 1);
    CHECK(!ses->borrowed);
    CHECK(rt.decode_while_borrowed == 0);
}

}  // namespace

int main() {
    test_active_batch_interleaves_every_image();
    test_idle_uses_single_borrow_fast_path();
    test_single_image_encs_interleave_when_batch_active();
    test_stop_cancels_multi_image_enc_promptly();
    test_queued_stop_before_dispatch_cancels_enc_without_encoding();
    test_dispatch_calls_between_requests_when_last_slot_ends_during_enc();
    test_window_failure_returns_false_and_releases_borrow();
    if (g_fail) return 1;
    std::printf("enc_interleave_test: ok\n");
    return 0;
}
