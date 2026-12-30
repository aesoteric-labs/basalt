// src/ngram/ple_reader.cpp - see include/basalt/ngram/ple_reader.hpp.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/row_cache.hpp"

#include "basalt/core/spin_wait.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

namespace basalt::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr double COLLECT_SPIN_US = 2000;   // how long `collect` spins before it sleeps on the condition variable

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row's bytes inside the page
    uint8_t* dst;
    uint32_t bytes;        // the whole row, or its part on this page when the row straddles two pages
};

struct Job {
    uint64_t offset = 0;   // aligned file offset of one page
    uint32_t ticket = 0;
    std::vector<Use> uses;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
    bool advisory = false; // admit completed rows with advisory pin protection
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
    bool advisory = false; // admit split rows with advisory pin protection on collect
    std::vector<std::pair<uint32_t, uint8_t*>> split;  // rows read in two parts: cached from `dst` on collect
};

}  // namespace

// THREADING. One worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (the per-read call
// cost stays off the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe), and `done_gen`. The worker holds `mu` only for bookkeeping: it moves queued
// jobs into slots under it and submits them without it, so an `issue` or `collect` never waits out the submissions.
// A slot taken from `free_slots` belongs to the worker until it returns it there.
struct PleReader::Impl {
    DirectFile file;
    const uint8_t* mapped_data = nullptr;   // RAM mode: the table, which the opener keeps in memory
    bool ram_mode = false;
    bool coalescing = false;                // true when DirectFile coalesces adjacent pages in submit_batch
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of one page
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    bool inject_submit_fail = false;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::atomic<uint64_t> done_gen{0};    // bumped with every cv_done signal, for collectors that spin
    std::thread worker;
    std::vector<uint32_t> batch_slots;                  // worker scratch: row slots in the current submit_batch
    std::vector<platform::ReadRequest> batch_reqs;      // worker scratch: row requests for DirectFile::submit_batch
    std::vector<uint32_t> keepalive_slots;              // worker scratch: keep-alive slot(s) in the current submit
    std::vector<platform::ReadRequest> keepalive_reqs;  // worker scratch: keep-alive request(s)

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * PAGE; }
    /// Tells collectors that a ticket may have completed or the reader failed (`mu` held or not).
    void signal_done() {
        done_gen.fetch_add(1, std::memory_order_release);
        cv_done.notify_all();
    }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    /// Moves queued jobs into free slots and submits them via `DirectFile::submit_batch`, holding `lk` (on `mu`) only
    /// to take the slots and account for the outcome. `DirectFile::submit_batch` is atomic: either every request in a
    /// batch is enqueued or none is. After a row batch cannot go out, all of its slots and queued jobs roll back and
    /// the reader fails; a keep-alive read that cannot go out only turns the keep-alive off.
    void submit_queued(std::unique_lock<std::mutex>& lk) {
        batch_slots.clear();
        batch_reqs.clear();
        keepalive_slots.clear();
        keepalive_reqs.clear();
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            const Job& j = inflight[s];
            const platform::ReadRequest req{j.offset, slot_buf(s), PAGE, (uint64_t) s};
            if (j.keepalive) {
                keepalive_slots.push_back(s);
                keepalive_reqs.push_back(req);
            } else {
                batch_slots.push_back(s);
                batch_reqs.push_back(req);
            }
        }
        if (batch_slots.empty() && keepalive_slots.empty()) return;
        const bool fail_submit = inject_submit_fail;
        lk.unlock();

        std::string serr;
        bool row_ok = true;
        double row_issued_us = 0.0;
        double row_submit_us = 0.0;
        if (!batch_reqs.empty()) {
            row_issued_us = now_us();
            for (uint32_t s : batch_slots) inflight[s].issued_us = row_issued_us;
            if (fail_submit) batch_reqs.back().offset |= 1u;
            row_ok = file.submit_batch(batch_reqs.data(), batch_reqs.size(), serr);
            row_submit_us = now_us() - row_issued_us;
        }
        bool keepalive_ok = true;
        double keepalive_issued_us = 0.0;
        if (row_ok && !keepalive_reqs.empty()) {
            keepalive_issued_us = now_us();
            for (uint32_t s : keepalive_slots) inflight[s].issued_us = keepalive_issued_us;
            if (fail_submit) keepalive_reqs.back().offset |= 1u;
            std::string kerr;
            keepalive_ok = file.submit_batch(keepalive_reqs.data(), keepalive_reqs.size(), kerr);
        }

        lk.lock();
        if (!batch_slots.empty()) {
            if (row_ok) {
                last_read_us = std::max(last_read_us, row_issued_us);
                stats.submit_us += row_submit_us;
                stats.reads += (uint64_t) batch_slots.size();
            } else {
                for (uint32_t s : batch_slots) {
                    Job& j = inflight[s];
                    j.uses.clear();
                    auto it = tickets.find(j.ticket);
                    if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                    free_slots.push_back(s);
                }
            }
        }
        if (!keepalive_slots.empty()) {
            if (row_ok && keepalive_ok) {
                last_read_us = std::max(last_read_us, keepalive_issued_us);
            } else {
                if (row_ok) keep_us = 0;           // no more of them: the SSD may sleep as before
                for (uint32_t s : keepalive_slots) {
                    inflight[s].keepalive = false;
                    free_slots.push_back(s);
                }
            }
        }
        batch_slots.clear();
        batch_reqs.clear();
        keepalive_slots.clear();
        keepalive_reqs.clear();
        if (!row_ok) {
            if (error.empty()) error = serr.empty() ? "PleReader: submit_batch failed" : serr;
            cancel_queued();
            signal_done();
        }
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed at offset " + std::to_string(j.offset) + " (" +
                    platform::os_error_text(c.os_error) + ")";
            cancel_queued();
            j.uses.clear();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        for (const Use& u : j.uses) {
            if (u.in_page + u.bytes > c.bytes) {
                error = "PleReader: short read inside the table";
                cancel_queued();
                j.uses.clear();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                return false;
            }
        }
        const size_t n_uses = j.uses.size();
        const size_t pf_init = std::min(n_uses, RowCache::kPrefetchAhead);
        for (size_t k = 0; k < pf_init; ++k) {
            if (j.uses[k].bytes == row_bytes) cache.prefetch_lookup(j.uses[k].row);
        }
        for (size_t i = 0; i < n_uses; ++i) {
            if (i + RowCache::kPrefetchAhead < n_uses && j.uses[i + RowCache::kPrefetchAhead].bytes == row_bytes) {
                cache.prefetch_lookup(j.uses[i + RowCache::kPrefetchAhead].row);
            }
            const Use& u = j.uses[i];
            std::memcpy(u.dst, buf + u.in_page, u.bytes);
            if (u.bytes == row_bytes) {
                if (j.advisory) cache.insert_advisory(u.row, buf + u.in_page);
                else cache.insert(u.row, buf + u.in_page);
            }
        }
        auto it = tickets.find(j.ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        j.uses.clear();
        free_slots.push_back(s);
        return true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty()) submit_queued(lk);
            if (!delayed.empty()) {
                if (!release_delayed() && error.empty()) error = "PleReader: read failed";
                signal_done();
            }
            if (!error.empty()) {
                signal_done();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { signal_done(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            int timeout = -1;
            double nap_us = 0.0;
            if (!delayed.empty()) {
                const double now = now_us();
                double earliest = delay_us;
                for (const Completion& c : delayed) {
                    const double rem = delay_us - (now - inflight[(uint32_t) c.tag].issued_us);
                    if (rem < earliest) earliest = rem;
                }
                if (earliest <= 0.0) timeout = 0;
                else if (earliest >= 1000.0) timeout = (int) std::min<double>(earliest / 1000.0, 1000.0);
                else { timeout = 0; nap_us = earliest; }
            }
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            if (n == 0 && nap_us > 0.0)
                std::this_thread::sleep_for(std::chrono::microseconds(std::max<int64_t>(50, (int64_t) nap_us)));
            lk.lock();
            if (n < 0 || (timeout < 0 && n == 0)) {
                if (error.empty()) error = "PleReader: I/O wait ended with reads in flight";
                cancel_queued();
                for (uint32_t s = 0; s < max_inflight; ++s) {
                    Job& j = inflight[s];
                    if (!j.uses.empty()) {
                        auto it = tickets.find(j.ticket);
                        if (it != tickets.end()) it->second.pending = 0;
                        j.uses.clear();
                    }
                    j.keepalive = false;
                }
                delayed.clear();
                free_slots.clear();
                for (uint32_t s = max_inflight; s-- > 0;) free_slots.push_back(s);
                signal_done();
                continue;
            }
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            signal_done();
        }
    }

    PleReader::Ticket issue_rows(const uint32_t* rows, size_t n, uint8_t* out_raw, bool advisory);
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, uint32_t row_bytes, bool direct) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (cache_rows > UINT32_MAX) { err = "PleReader: too many cache slots"; return false; }
    // the table is a section of the model file, which the expert source maps and the loaders read
    if (!impl_->file.open(path, err, 0, /*mapped_elsewhere=*/true, direct)) return false;
    impl_->row_bytes = row_bytes;
    const uint64_t fsize = impl_->file.size();
    if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->coalescing = impl_->file.uses_io_uring();
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    try {
        impl_->inflight.assign(max_inflight, Job{});
        impl_->free_slots.clear();
        impl_->free_slots.reserve(max_inflight);
        for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
        impl_->batch_slots.reserve(max_inflight);
        impl_->batch_reqs.reserve(max_inflight);
        impl_->keepalive_slots.reserve(1);
        impl_->keepalive_reqs.reserve(1);
        impl_->cache.init(cache_rows, row_bytes);
    } catch (const std::bad_alloc&) {
        err = "PleReader: cannot allocate reader state";
        close();
        return false;
    }
    impl_->max_inflight = max_inflight;
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    {
        try {
            impl_->worker = std::thread([this] { impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

bool PleReader::open_ram(const uint8_t* rows, uint64_t n_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (n_rows > UINT64_MAX / (uint64_t) row_bytes) { err = "PleReader: the table's size does not fit 64 bits"; return false; }
    if (rows == nullptr && n_rows > 0) { err = "PleReader: no table in memory"; return false; }
    Impl& m = *impl_;
    m.mapped_data = rows;
    m.n_rows = n_rows;
    m.row_bytes = row_bytes;
    m.ram_mode = true;
    m.error.clear();
    reset_stats();
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    m.mapped_data = nullptr;
    m.ram_mode = false;
    m.coalescing = false;
    m.n_rows = 0;
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.batch_slots.clear();
    m.batch_reqs.clear();
    m.keepalive_slots.clear();
    m.keepalive_reqs.clear();
    m.max_inflight = 0;   // a later open that fails before its reads are set up has none to drain
    m.cache.init(0);
    m.stop = false;
    m.inject_submit_fail = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open(); }
bool PleReader::bypasses_cache() const { return !impl_->ram_mode && impl_->file.bypasses_cache(); }
bool PleReader::uses_io_uring() const { return !impl_->ram_mode && impl_->file.uses_io_uring(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }
uint64_t PleReader::ram_bytes() const { return impl_->ram_mode ? impl_->n_rows * (uint64_t) impl_->row_bytes : 0; }

void prefetch_mapped_rows(const uint8_t* base, uint64_t n_rows, uint32_t row_bytes, const uint32_t* rows, size_t count) {
    if (base == nullptr || rows == nullptr || row_bytes == 0 || count == 0) return;
    constexpr size_t kBatch = 256;
    const void* addrs[kBatch];
    uint64_t sizes[kBatch];
    size_t m = 0;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= n_rows) continue;
        addrs[m] = base + (uint64_t) rows[i] * row_bytes;
        sizes[m] = row_bytes;
        if (++m == kBatch) {
            platform::advise_willneed(addrs, sizes, m);
            m = 0;
        }
    }
    if (m > 0) platform::advise_willneed(addrs, sizes, m);
}

PleReader::Ticket PleReader::Impl::issue_rows(const uint32_t* rows, size_t n, uint8_t* out_raw, bool advisory) {
    Impl& m = *this;
    if (m.ram_mode) {
        const uint32_t rb = m.row_bytes;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            if (rows[i] >= m.n_rows) std::memset(dst, 0, rb);
            else std::memcpy(dst, m.mapped_data + (uint64_t) rows[i] * rb, rb);
        }
        std::lock_guard<std::mutex> lk(m.mu);
        const uint32_t id = m.next_ticket++;
        if (m.next_ticket == 0) m.next_ticket = 1;
        m.stats.requests += n;
        m.tickets[id].pending = 0;
        return PleReader::Ticket{id};
    }
    // A row the cache misses, by the page it starts on.
    struct Miss {
        uint64_t first;
        uint32_t in_page;
        uint32_t row;
        uint8_t* dst;
    };
    std::vector<Miss> miss;
    std::unique_lock<std::mutex> lk(m.mu);
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    const uint32_t rb = m.row_bytes;
    const bool coalescing = m.coalescing;
    const size_t pf_init = std::min(n, RowCache::kPrefetchAhead);
    for (size_t j = 0; j < pf_init; ++j) {
        if (rows[j] < m.n_rows) m.cache.prefetch_lookup(rows[j]);
    }
    for (size_t i = 0; i < n; ++i) {
        if (i + RowCache::kPrefetchAhead < n && rows[i + RowCache::kPrefetchAhead] < m.n_rows) {
            m.cache.prefetch_lookup(rows[i + RowCache::kPrefetchAhead]);
        }
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* hit = m.cache.find(rows[i], /*pin=*/advisory)) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        const uint64_t first = at / PAGE * PAGE;
        miss.push_back(Miss{first, (uint32_t) (at - first), rows[i], dst});
    }
    if (miss.empty()) {
        m.tickets[id].pending = 0;
        lk.unlock();
        if (rearm) m.cv_work.notify_one();   // the keep-alive had lapsed: start it again
        return PleReader::Ticket{id};
    }
    // the ticket is known before its reads are planned; it completes once every page it counts is read
    m.tickets[id].pending = 1;
    m.tickets[id].advisory = advisory;
    lk.unlock();
    // Expand every missed row into its 1 (or 2, when straddling a 4 KiB boundary) page slices, then sort and group
    // by page offset so any second page of a straddling row coalesces with rows starting on that same page.
    struct Part {
        uint64_t page;
        Use use;
    };
    std::vector<Part> parts;
    parts.reserve(miss.size() + miss.size() / 16 + 1);
    std::vector<std::pair<uint32_t, uint8_t*>> split;
    for (const Miss& x : miss) {
        const uint32_t head_bytes = std::min(rb, PAGE - x.in_page);
        parts.push_back(Part{x.first, Use{x.row, x.in_page, x.dst, head_bytes}});
        if (head_bytes < rb) {
            parts.push_back(Part{x.first + PAGE, Use{x.row, 0, x.dst + head_bytes, rb - head_bytes}});
            split.emplace_back(x.row, x.dst);
        }
    }
    std::stable_sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.page < b.page; });
    std::vector<uint32_t> start;          // the first entry of `parts` for each unique page, then the end
    start.reserve(parts.size() + 1);
    for (size_t i = 0; i < parts.size(); ++i)
        if (i == 0 || parts[i].page != parts[i - 1].page) start.push_back((uint32_t) i);
    const size_t pages = start.size();
    start.push_back((uint32_t) parts.size());
    // Scatter reads in a deterministic pseudo-random order over the request so a drive is not stalled by one ascending
    // sweep. When DirectFile coalesces adjacent pages in `submit_batch` (up to `DirectFile::max_coalesce_bytes()`),
    // keep contiguous runs within one coalescing window grouped together on a best-effort basis within each ticket's
    // planned batches while scattering distinct windows across the table.
    constexpr uint64_t kCoalesceWindow = DirectFile::max_coalesce_bytes();
    struct PageGroup {
        uint32_t begin;
        uint32_t end;
    };
    std::vector<PageGroup> groups;
    groups.reserve(pages);
    for (uint32_t p = 0; p < (uint32_t) pages;) {
        uint32_t q = p + 1;
        if (coalescing) {
            const uint64_t base = parts[start[p]].page;
            uint64_t prev = base;
            while (q < (uint32_t) pages) {
                const uint64_t pg = parts[start[q]].page;
                if (pg != prev + PAGE || pg - base + PAGE > kCoalesceWindow) break;
                prev = pg;
                ++q;
            }
        }
        groups.push_back(PageGroup{p, q});
        p = q;
    }
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (size_t i = groups.size(); i > 1; --i) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        std::swap(groups[i - 1], groups[(size_t) (z % i)]);
    }
    // Planned reads go to the worker in batches while the rest are planned, so the drive starts at once.
    constexpr size_t kBatch = 1024;
    std::vector<Job> jobs;
    jobs.reserve(std::min(pages, kBatch + kCoalesceWindow / PAGE));
    bool first_batch = true;
    const uint64_t dedup = parts.size() - pages;
    auto flush = [&](bool last) {
        lk.lock();
        TicketState& ts = m.tickets[id];
        if (first_batch) {
            ts.pending = (uint32_t) pages;
            ts.advisory = advisory;
            ts.split = std::move(split);
            m.stats.dedup_rows += dedup;
        }
        first_batch = false;
        // after a read failed the reader takes no more work: these pages count as done (collect reports it)
        const bool failed = !m.error.empty();
        if (failed) ts.pending -= std::min<uint32_t>(ts.pending, (uint32_t) jobs.size());
        else for (Job& j : jobs) m.queue.push_back(std::move(j));
        const bool any = !failed && !jobs.empty();
        if (failed) m.signal_done();
        jobs.clear();
        lk.unlock();
        if (any) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (last && pages == 0) {
            m.signal_done();
        }
    };
    for (const PageGroup& g : groups) {
        if (jobs.size() >= kBatch) flush(false);
        for (uint32_t p = g.begin; p < g.end; ++p) {
            const uint32_t a = start[p], b = start[p + 1];
            Job j;
            j.ticket = id;
            j.offset = parts[a].page;
            j.advisory = advisory;
            j.uses.reserve(b - a);
            for (uint32_t i = a; i < b; ++i) j.uses.push_back(parts[i].use);
            jobs.push_back(std::move(j));
        }
    }
    flush(true);
    return PleReader::Ticket{id};
}

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    return impl_->issue_rows(rows, n, out_raw, /*advisory=*/false);
}

PleReader::Ticket PleReader::issue_advisory(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    return impl_->issue_rows(rows, n, out_raw, /*advisory=*/true);
}

size_t PleReader::pin_rows(const uint32_t* rows, size_t n) {
    Impl& m = *impl_;
    if (m.ram_mode || rows == nullptr || n == 0) return 0;
    std::lock_guard<std::mutex> lk(m.mu);
    const size_t pf_init = std::min(n, RowCache::kPrefetchAhead);
    for (size_t j = 0; j < pf_init; ++j) {
        if (rows[j] < m.n_rows) m.cache.prefetch_sets(rows[j]);
    }
    size_t pinned = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i + RowCache::kPrefetchAhead < n && rows[i + RowCache::kPrefetchAhead] < m.n_rows) {
            m.cache.prefetch_sets(rows[i + RowCache::kPrefetchAhead]);
        }
        if (rows[i] < m.n_rows && m.cache.pin_if_present(rows[i])) ++pinned;
    }
    return pinned;
}

void PleReader::unpin_rows(const uint32_t* rows, size_t n) {
    Impl& m = *impl_;
    if (m.ram_mode || rows == nullptr || n == 0) return;
    std::lock_guard<std::mutex> lk(m.mu);
    const size_t pf_init = std::min(n, RowCache::kPrefetchAhead);
    for (size_t j = 0; j < pf_init; ++j) {
        if (rows[j] < m.n_rows) m.cache.prefetch_sets(rows[j]);
    }
    for (size_t i = 0; i < n; ++i) {
        if (i + RowCache::kPrefetchAhead < n && rows[i + RowCache::kPrefetchAhead] < m.n_rows) {
            m.cache.prefetch_sets(rows[i + RowCache::kPrefetchAhead]);
        }
        if (rows[i] < m.n_rows) m.cache.unpin(rows[i]);
    }
}

void PleReader::release_advisory_pins() {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    std::lock_guard<std::mutex> lk(m.mu);
    m.cache.advance_pin_generation();
}

bool PleReader::ready(Ticket t) const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    const auto it = m.tickets.find(t.id);
    return it == m.tickets.end() || it->second.pending == 0 || !m.error.empty();
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    std::unique_lock<std::mutex> lk(m.mu);
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    const auto done = [&] {
        const auto current = m.tickets.find(t.id);
        return current == m.tickets.end() || current->second.pending == 0;
    };
    // Spin before sleeping: a decode ticket completes within a few page reads, and a thread woken from the
    // condition variable resumes late and often on another core. The lock is only taken when the worker signals.
    if (!done()) {
        core::SpinWait spin;
        while (!done() && now_us() - start < COLLECT_SPIN_US) {
            const uint64_t gen = m.done_gen.load(std::memory_order_acquire);
            lk.unlock();
            while (m.done_gen.load(std::memory_order_acquire) == gen && now_us() - start < COLLECT_SPIN_US) spin();
            lk.lock();
        }
        m.cv_done.wait(lk, done);
    }
    it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    if (!m.error.empty()) {   // the ticket's reads are done: it goes, as on success
        err = m.error;
        m.tickets.erase(it);
        return false;
    }
    const auto& sp = it->second.split;
    const size_t pf_init = std::min(sp.size(), RowCache::kPrefetchAhead);
    for (size_t k = 0; k < pf_init; ++k) m.cache.prefetch_lookup(sp[k].first);
    for (size_t i = 0; i < sp.size(); ++i) {
        if (i + RowCache::kPrefetchAhead < sp.size()) m.cache.prefetch_lookup(sp[i + RowCache::kPrefetchAhead].first);
        if (it->second.advisory) m.cache.insert_advisory(sp[i].first, sp[i].second);
        else m.cache.insert(sp[i].first, sp[i].second);
    }
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
        // The window starts now, so the first request after load finds the SSD awake too.
        if (m.keep_us > 0 && m.last_issue_us <= 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::rearm_keepalive() {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (m.keep_us > 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

bool PleReader::keepalive_active() const {
    Impl& m = *impl_;
    if (m.ram_mode) return false;
    std::lock_guard<std::mutex> lk(m.mu);
    return m.keep_us > 0 && m.error.empty();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
void PleReader::set_injected_submit_fail(bool enable) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->inject_submit_fail = enable;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);          // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.capacity(); }
uint64_t PleReader::cache_size() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cache.size();
}
uint64_t PleReader::cache_eager_bytes() const { return impl_->cache.eager_bytes(); }
uint64_t PleReader::cache_capacity_for(uint64_t cache_rows) { return RowCache::capacity_for(cache_rows); }
uint64_t PleReader::estimate_cache_eager_bytes(uint64_t cache_rows) { return RowCache::eager_bytes_for(cache_rows); }

}  // namespace basalt::ngram
