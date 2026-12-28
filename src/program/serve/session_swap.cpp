// src/program/serve/session_swap.cpp - the session server's batch rounds: a slot swapped out and in, preemption, the next
// batch window, and the image encoder's commands.
#include "session_runtime.hpp"

#include <cctype>
#include <iomanip>

namespace basalt::program::serve {

// Slot `b` preempted: its cells to RAM and its pool pages back (swap preemption); false when they could not be saved.
bool SessionRuntime::swap_out(int b) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    basalt::core::RunningState rs;
    basalt::model::Result r = s.running_state(sl.p, true, rs);
    if (r.ok()) r = s.save_cells(sl.swap, sl.p);
    if (r.ok()) {   // the running state too (its head, then its regions): the session's own buffers go back with its cells
        sl.swap_state.resize(rs.bytes());
        std::copy(rs.head.begin(), rs.head.end(), sl.swap_state.begin());
        if (std::string e; !basalt::core::running_copy_out(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
    }
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not be preempted (%s)", b, r.message.c_str());
        sl.swap.clear();
        sl.swap_state.clear();
        return false;
    }
    s.kv_trim(0);
    sl.swapped = true;
    ++preempted_total_;
    basalt::log::info("basalt serve", "KV pool: slot %d preempted at %lld positions, its cells in RAM (%s)", b, (long long) sl.p,
                      s.kv_pool_line().c_str());
    return true;
}

// A request longer than every running slot's conversation that the pool cannot back takes its room from the newest running
// slots (preempted: they resume, oldest first, once the pool backs them); a shorter one waits for a slot's end.
// `refused` is the pool's refusal of the request: returned as it is when no slot is preempted, so the request ends
// with the pool's own reason.
basalt::model::Result SessionRuntime::preempt_for(int b, int64_t positions, basalt::model::Result refused) {
    std::vector<int> order;
    int64_t longest = 0;
    for (int i = 0; i < (int) bs.size(); ++i)
        if (i != b && bs[(size_t) i].active && !bs[(size_t) i].swapped) {
            order.push_back(i);
            longest = std::max(longest, bs[(size_t) i].p);
        }
    basalt::model::Result r = std::move(refused);
    if (order.empty() || positions <= longest) return r;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return bs[(size_t) x].t0 > bs[(size_t) y].t0; });
    for (const int y : order) {
        if (!swap_out(y)) continue;
        r = pool_back(b, positions, b != 0);
        if (r.status != basalt::model::Status::Refused) break;
    }
    return r;
}

// A preempted slot back on the card when the pool backs its cells and its next window; false while it cannot.
bool SessionRuntime::swap_in(int b) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    const int64_t want = std::min<int64_t>(sl.p + s.max_window(), o.max_context);
    // idle conversations leave VRAM for it first (pool_back), as for any running slot
    if (pool_back(b, want, true).status == basalt::model::Status::Refused) return false;
    basalt::model::Result r = s.restore_cells(sl.swap, sl.p);
    basalt::core::RunningState rs;
    if (r.ok()) r = s.running_state(sl.p, false, rs);
    if (r.ok() && rs.bytes() != sl.swap_state.size()) r = {basalt::model::Status::Error, "the running state's size"};
    if (std::string e; r.ok() && !basalt::core::running_copy_in(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
    if (r.ok()) r = s.running_restored(sl.p, sl.swap_state.data());
    if (r.ok() && (int64_t) sl.ids.size() >= sl.p) r = s.set_history(sl.ids.data(), sl.p);
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not resume (%s)", b, r.message.c_str());
        return false;
    }
    sl.swap.clear();
    sl.swap_state.clear();
    sl.swapped = false;
    basalt::log::info("basalt serve", "KV pool: slot %d resumes at %lld positions (%s)", b, (long long) sl.p, s.kv_pool_line().c_str());
    return true;
}

void SessionRuntime::sched_note() {
    int running = 0, swapped = 0;
    std::string which;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        running += sl.active && !sl.swapped;
        if (sl.active && sl.swapped) {
            ++swapped;
            which += (which.empty() ? "" : ",") + std::to_string(b);
        }
    }
    // a slot that resumes and another preempted in one round leave both counts as they were: the slots and the
    // preemption count still moved, so the line goes out again
    if (running == sched_running_ && swapped == sched_swapped_ && preempted_total_ == sched_preemptions_ &&
        which == sched_which_)
        return;
    sched_running_ = running;
    sched_swapped_ = swapped;
    sched_preemptions_ = preempted_total_;
    sched_which_ = which;
    std::printf("INFO running=%d preempted=%d preemptions=%lld preempted_slots=%s\n", running, swapped, (long long) preempted_total_,
                which.empty() ? "-" : which.c_str());
    std::fflush(stdout);
}

bool SessionRuntime::has_ripe_idle_slot(int b, int64_t positions, bool solo) {
    const double now = busy_now();
    bool any = false;
    for (const auto& it : pool_idle(b, solo)) {
        const bool expired = idle_expired(it.second);
        if ((now - it.first >= kParkAfterBusy || expired) && (!park_refused(it.second) || expired)) {
            any = true;
            break;
        }
    }
    return any && sessions_[(size_t) b]->kv_room_wanted(positions) > 0;
}

// Every active slot's next window backed from the KV pool, the longest running first. Preempted slots resume first, oldest
// first, as the pool has room. A slot the pool cannot back preempts the newest running slot (its cells to RAM) and asks
// again; when nothing newer is left to preempt it sits out the round. When none can run, the newest such request ends
// (finish `room`): its conversation stays cached, so the next round's room comes from it.
bool SessionRuntime::next_batch_window() {
    struct InWindow {
        bool& on;
        const bool was;
        ~InWindow() { on = was; }
    } in_window{in_window_, in_window_};
    in_window_ = true;
    std::vector<int> order;
    bool any_swapped = false;
    for (int b = 0; b < (int) bs.size(); ++b) {
        if (bs[(size_t) b].active) {
            order.push_back(b);
            if (bs[(size_t) b].swapped) any_swapped = true;
        }
    }
    if (any_swapped && pipeline_async_active()) {
        if (!drain_split_pipeline()) return false;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    for (const int b : order) {   // preempted slots resume oldest first; a younger one waits behind an older one
        BSlot& sl = bs[(size_t) b];
        if (!sl.swapped) continue;
        if (sl.stop) {   // a stopped request ends without coming back (end_slot drops its swapped state and cache)
            end_slot(b, "cancel");
            continue;
        }
        if (!swap_in(b)) break;
    }
    std::vector<uint8_t> was = std::move(pool_ready_);
    int ready = 0, newest = -1;
    bool retry_backing = true;
    while (retry_backing) {
        retry_backing = false;
        pool_ready_.assign(bs.size(), 1);
        ready = 0;
        newest = -1;
        bool skipped_inflight = false;
        for (const int b : order) {
            if (pipeline_slot_inflight(b)) {   // already backed before stage 0 and currently in flight in SplitPipe
                skipped_inflight = true;
                ++ready;
                continue;
            }
            const BSlot& sl = bs[(size_t) b];
            if (!sl.active) continue;
            if (sl.swapped) {
                pool_ready_[(size_t) b] = 0;
                continue;
            }
            const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
            // Keep the N-stage async ring flowing whenever `want` is already backed and no ripe idle slot needs parking;
            // drain cleanly before any KV granule growth or idle-slot eviction touches shared pools/expert tiers.
            if (pipeline_async_active() && (!sessions_[(size_t) b]->kv_backed(want) || has_ripe_idle_slot(b, want, true))) {
                if (!drain_split_pipeline()) return false;
                if (skipped_inflight) {
                    retry_backing = true;   // earlier in-flight slots advanced their positions on drain; re-back them
                    break;
                }
                if (!sl.active) continue;
            }
            const bool was_async = pipeline_async_active();
            basalt::model::Result r = pool_back(b, want, true);
            if (skipped_inflight && was_async && !pipeline_async_active()) {
                retry_backing = true;   // pool_back() drained SplitPipe; re-back earlier in-flight slots
                break;
            }
            // swap preemption: the newest running slot (younger than this one) gives its pages back, until this one fits
            bool drained_preempt = false;
            for (auto it = order.rbegin(); r.status == basalt::model::Status::Refused && it != order.rend() && *it != b; ++it) {
                const BSlot& y = bs[(size_t) *it];
                if (!y.active || y.swapped) continue;
                // a job in flight on the split pipeline lands before a running slot gives its pages up: the job may hold that slot
                bool job_in_flight = false;
                for (int s = 0; s < (int) bs.size() && !job_in_flight; ++s) job_in_flight = pipeline_slot_inflight(s);
                if (!drain_split_pipeline()) return false;
                if (job_in_flight) {   // the landed job may have freed the room: ask again before a running slot is swapped out
                    drained_preempt = true;
                    r = pool_back(b, want, true);
                    if (r.status != basalt::model::Status::Refused) continue;
                }
                if (!y.active || !swap_out(*it)) continue;   // the drain may have ended this slot
                r = pool_back(b, want, true);
            }
            if (drained_preempt && skipped_inflight) {
                retry_backing = true;   // re-back earlier slots that landed during preemption drain
                break;
            }
            const bool waited = (size_t) b < was.size() && !was[(size_t) b];
            if (r.ok()) {
                if (waited) basalt::log::info("basalt serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
                ++ready;
                continue;
            }
            if (r.status != basalt::model::Status::Refused) {
                std::printf("ERR %s\n", r.message.c_str());
                return false;
            }
            if (sl.stop) {   // a stopped request that cannot run its window ends here
                end_slot(b, "cancel");
                continue;
            }
            pool_ready_[(size_t) b] = 0;
            newest = b;
            if (!waited) basalt::log::info("basalt serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                           r.message.c_str());
        }
    }
    if (ready == 0 && newest >= 0 && disk.writing_here()) return true;   // beside a write: its end may make room
    if (ready == 0 && newest >= 0) {
        basalt::log::warn("basalt serve", "KV pool: every running slot waits for room; slot %d's request ends at %lld positions",
                          newest, (long long) bs[(size_t) newest].p);
        end_slot(newest, "room");
        pool_ready_[(size_t) newest] = 1;
        std::fflush(stdout);
        sched_note();
        return true;
    }
    const bool ok = batch_round();
    sched_note();
    return ok;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
// When batch slots are decoding, each image or video group releases its encoder borrow (`images_done`) before running
// fair decode windows (`prompt_decode_windows`), and CPU video decode/patchify runs on a worker thread beside those
// windows so active decoders do not stall across a multi-image or video encode.
bool SessionRuntime::enc_command(const std::string& cmd) {
    // Track per-ENC STOP sequence so a STOP sent while this ENC was queued in `in_lines` is preserved,
    // while a stale STOP from before this ENC was queued is ignored. When called directly without the input
    // reader thread (enc_seq_ == 0, e.g. unit tests), fall back to stop_req directly.
    const uint64_t queued_seq = enc_seq_.load(std::memory_order_acquire);
    const uint64_t my_seq = queued_seq > enc_handled_seq_ ? ++enc_handled_seq_ : 0;
    const auto enc_cancelled = [&]() -> bool {
        if (stdin_lost.load() || ram_stop.load()) return true;
        if (my_seq > 0) return enc_stop_seq_.load(std::memory_order_acquire) >= my_seq;
        return stop_req.load();
    };
    const auto enc_window_ready = [&]() -> bool {
        // Active batch decoders are stopped individually by BSTOP, never by STOP on ENC/ENCV.
        if (stdin_lost.load() || ram_stop.load() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        return prompt_read_queue(in_lines, bs);
    };
    if (my_seq > 0 && enc_stop_seq_.load(std::memory_order_acquire) < my_seq) stop_req.store(false);
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    const bool retain = cmd.rfind("ENCM ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    auto make_holds = [&] {
        std::vector<basalt::model::ModelSession::ImageKvHold> holds(sessions_.size());
        for (size_t b = 0; b < bs.size() && b < holds.size(); ++b) {
            const BSlot& sl = bs[b];
            if (!sl.swapped)
                holds[b] = {std::max<int64_t>((int64_t) sl.ids.size(), sl.active ? sl.p : 0), sl.active};
        }
        // Slot 0 also serves the solo path. Keep both books' positions if they name the same model session.
        if (solo_out != nullptr || live_ok || solo_busy) {
            const auto& ids = solo_out != nullptr ? solo_out->live : live;
            holds[0].positions = std::max<int64_t>(holds[0].positions, (int64_t) ids.size());
            holds[0].active = holds[0].active || solo_busy;
        }
        return holds;
    };
    struct BorrowGuard {
        basalt::model::ModelSession& s;
        bool on = false;
        void begin(const std::vector<basalt::model::ModelSession::ImageKvHold>& holds) {
            if (!on) {
                s.images_begin(holds);
                on = true;
            }
        }
        void end() {
            if (on) {
                s.images_done();
                on = false;
            }
        }
        ~BorrowGuard() { end(); }
    } borrow{session()};
    auto interleave_windows = [&](Clock::time_point work_start, bool stop_on_cancel) -> bool {
        if (borrow.on || !batch_on()) return true;
        if (stop_on_cancel && enc_cancelled()) return true;
        const int act = active_decoders();
        if (act <= 0) return true;
        auto ready = [&]() -> bool {
            if (stop_on_cancel && enc_cancelled()) return false;
            return enc_window_ready();
        };
        if (!prompt_decode_windows(work_start, ready, [&] { return next_batch_window(); }, act))
            return false;
        return drain_split_pipeline();
    };
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, basalt::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    Clock::time_point last_work = Clock::now();
    bool ran_any = false;
    bool window_failed = false;
    if (video) {
        std::string vpath, opath;
        basalt::vision::VideoOptions vo;
        const basalt::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        basalt::vision::Video v;
        std::vector<float> patches, rows;
        const auto te = Clock::now();
        if (!session().reads_patches()) fail = "this model reads no video";
        else if (!basalt::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else {
            auto prep_video = [&]() {
                if (!basalt::vision::read_video(vpath, vo, v, fail)) return;
                basalt::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
                std::vector<uint8_t>().swap(v.frames);   // release decoded RGB frames before group encoding
            };
            if (batch_on()) {
                // Pure-CPU FFmpeg decode and patchify run beside active decode windows (no GPU or session access).
                // Keep driving active decoders even if STOP cancels this video request while FFmpeg finishes.
                std::atomic<bool> prep_done{false};
                struct ThreadJoin {
                    std::thread t;
                    ~ThreadJoin() { if (t.joinable()) t.join(); }
                } worker{std::thread([&] {
                    prep_video();
                    prep_done.store(true, std::memory_order_release);
                })};
                while (!prep_done.load(std::memory_order_acquire)) {
                    basalt::core::progress_beat();
                    if (!window_failed && enc_window_ready()) {
                        if (!next_batch_window()) window_failed = true;
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                if (worker.t.joinable()) worker.t.join();
                if (!window_failed && !drain_split_pipeline()) window_failed = true;
            } else {
                prep_video();
            }
            if (window_failed) return false;
            if (fail.empty() && enc_cancelled()) fail = "cancelled";
            if (fail.empty()) {
                const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
                if (groups <= 0) {
                    fail = "video has no frames";
                } else {
                    const size_t per = patches.size() / (size_t) groups;
                    std::FILE* fo = basalt::platform::open_file_utf8(opath, "wb");
                    const int we = errno;                       // the code from the failed open, taken at the failing call
                    if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
                    for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                        basalt::core::progress_beat();
                        if (enc_cancelled()) { fail = "cancelled"; break; }
                        const bool active_batch = batch_on();
                        const auto tg = Clock::now();
                        const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                        borrow.begin(make_holds());
                        const basalt::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                        if (active_batch) borrow.end();
                        if (!er.ok()) fail = er.message;
                        else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
                        last_work = tg;
                        ran_any = true;
                        if (fail.empty() && active_batch && gi + 1 < groups) {
                            if (!interleave_windows(tg, /*stop_on_cancel=*/true)) {
                                if (fo) std::fclose(fo);
                                return false;
                            }
                        }
                    }
                    if (fo) std::fclose(fo);
                    if (fail.empty())
                        replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                          std::to_string(ms_since(te)) + " " +
                                          basalt::vision::times_text(basalt::vision::group_times(v.indices, v.fps)));
                }
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::string enc_scope;
        std::vector<std::string> words;
        constexpr const char* usage = "expected: ENC <image> <out> ...";
        for (;;) {
            in >> std::ws;
            if (in.eof()) break;
            const bool quoted_arg = in.peek() == '"';
            if (!(in >> std::quoted(word)) || word.empty()) { fail = usage; break; }
            const int next = in.peek();
            if (next != std::char_traits<char>::eof() && !std::isspace(static_cast<unsigned char>(next))) {
                fail = usage;
                break;
            }
            if (retain && words.empty() && enc_scope.empty() && !quoted_arg && word.rfind("scope=", 0) == 0) {
                enc_scope = word.substr(6);
                if (enc_scope.size() > 256) { fail = "scope: length exceeds maximum"; break; }
                continue;
            }
            words.push_back(word);
        }
        if (fail.empty() && (words.empty() || words.size() % 2 != 0)) fail = usage;
        for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
            basalt::core::progress_beat();
            if (enc_cancelled()) { fail = "cancelled"; break; }
            std::vector<uint8_t> bytes;
            if (std::FILE* fi = basalt::platform::open_file_utf8(words[i], "rb")) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
                std::fclose(fi);
            }
            if (bytes.empty()) { fail = "cannot read the image " + words[i]; break; }
            const auto te = Clock::now();
            if (retain && !enc_scope.empty()) {
                Block cached;
                std::string cached_handle;
                if (media_cache.get_encoded(enc_scope, bytes.data(), bytes.size(), cached_handle, cached) &&
                    cached.rows && embeddings_finite(cached.rows->data(), cached.rows->size())) {
                    std::FILE* fo = basalt::platform::open_file_utf8(words[i + 1], "wb");
                    const int we = errno;
                    const bool ok = fo && write_record(fo, *cached.rows, cached.n_rows, cached.grid);
                    if (fo) std::fclose(fo);
                    if (!ok) { fail = "cannot write " + words[i + 1] + (fo ? "" : " (errno " + std::to_string(we) + ")"); break; }
                    replies.push_back("ENC OK " + std::to_string(cached.n_rows) + " " + std::to_string(cached.grid.nx) + " " +
                                      std::to_string(cached.grid.ny) + " " + std::to_string(ms_since(te)) +
                                      " media=" + cached_handle);
                    last_work = te;
                    continue;
                }
            }
            std::vector<float> rows;
            int rows_n = 0;
            basalt::model::ImageGrid grid;
            const bool active_batch = batch_on();
            borrow.begin(make_holds());
            const basalt::model::Result er = session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (active_batch) borrow.end();
            if (!er.ok()) { fail = er.message; break; }
            if (!embeddings_finite(rows.data(), rows.size())) { fail = "non-finite image embeddings"; break; }
            std::FILE* fo = basalt::platform::open_file_utf8(words[i + 1], "wb");
            const int we = errno;                           // the code from the failed open, before write_record/fclose touch it
            const bool ok = fo && write_record(fo, rows, rows_n, grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1] + (fo ? "" : " (errno " + std::to_string(we) + ")"); break; }
            std::string handle;
            if (retain) {
                Block block;
                block.n_rows = rows_n;
                block.grid = grid;
                const int64_t dims[3] = {rows_n, grid.nx, grid.ny};
                block.hash = fnv1a(dims, sizeof dims);
                block.hash = fnv1a(rows.data(), rows.size() * sizeof(float), block.hash);
                block.rows = std::make_shared<const std::vector<float>>(std::move(rows));
                handle = enc_scope.empty()
                             ? media_cache.put(std::move(block))
                             : media_cache.put_encoded(enc_scope, bytes.data(), bytes.size(), std::move(block));
            }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)) + (handle.empty() ? "" : " media=" + handle));
            last_work = te;
            ran_any = true;
            if (active_batch && i + 2 < words.size()) {
                if (!interleave_windows(te, /*stop_on_cancel=*/true)) return false;
            }
        }
    }
    borrow.end();
    // the server raises the refusal to the client; the engine log keeps it beside the cache and KV lines that explain it
    if (!fail.empty()) basalt::log::info("basalt serve", "the %s could not be read: %s", video ? "video" : "image", fail.c_str());
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
    // Clear STOP that belonged to this ENC so a late STOP never stalls subsequent batch/write_beside windows.
    if (my_seq == 0 || enc_stop_seq_.load(std::memory_order_acquire) <= my_seq) stop_req.store(false);
    // Give active decode slots their fair windows after the reply is flushed so consecutive single-image ENC commands
    // from the server still interleave decode windows between every image.
    if (fail.empty() && ran_any && batch_on()) {
        if (!interleave_windows(last_work, /*stop_on_cancel=*/false)) return false;
    }
    return true;
}

}  // namespace basalt::program::serve
