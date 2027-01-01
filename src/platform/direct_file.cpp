// src/platform/direct_file.cpp - see include/basalt/platform/direct_file.hpp.
#include "basalt/platform/direct_file.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>) && __has_include(<sys/mman.h>)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#define BASALT_HAS_IO_URING 1
#endif
#endif
#endif
#endif

namespace basalt::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    // A fresh VirtualAlloc block starts at an allocation granularity boundary, so it satisfies the unbuffered
    // contract without the cache manager ever having held these pages.
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

std::string os_error_text(uint32_t code) {
    std::string text;
#if defined(_WIN32)
    char buf[512];
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, (DWORD) code,
                                   0, buf, (DWORD) sizeof buf, nullptr);
    text.assign(buf, n);
#else
    text = std::strerror((int) code);
#endif
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '.'))
        text.pop_back();
    return "error " + std::to_string(code) + (text.empty() ? "" : ": " + text);
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it .  One thread
/// issuing every read would limit the n-gram table's prompt reads to the kernel time per read, while an NVMe
/// drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

bool valid_workers(int workers, std::string& err) {
    if (workers >= 0 && workers <= 256) return true;
    err = "DirectFile: workers must be 0 (default) or 1..256";
    return false;
}

bool valid_request(uint64_t offset, const void* buffer, uint32_t length, std::string& err) {
    if (buffer == nullptr) { err = "DirectFile: null buffer"; return false; }
    const uint32_t align = DirectFile::alignment();
    if (length == 0 || (offset % align) != 0 || (length % align) != 0 ||
        (reinterpret_cast<uintptr_t>(buffer) % align) != 0 || offset > UINT64_MAX - length) {
        err = "DirectFile: unaligned request"; return false;
    }
    return true;
}

bool valid_batch(bool open, const ReadRequest* reqs, size_t count, std::string& err) {
    if (!open) { err = "DirectFile: not open"; return false; }
    if (count == 0) return true;
    if (reqs == nullptr) { err = "DirectFile: null batch"; return false; }
    for (size_t i = 0; i < count; ++i)
        if (!valid_request(reqs[i].offset, reqs[i].buffer, reqs[i].length, err)) return false;
    return true;
}
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One in-flight request. The OVERLAPPED is the first member so that a completion packet's OVERLAPPED* converts
/// back to the request it belongs to.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
};

/// The completion key of a posted packet that carries no request. A `wake` is turned into a WAKE_TAG completion
/// for the caller; the nudge of an immediate completion only says the internal buffer has something in it, and
/// never reaches the caller, so `wake()` keeps its meaning. The key of a real read is the one the file was
/// associated with (0) and it always carries an OVERLAPPED.
constexpr ULONG_PTR WAKE_KEY = 1;
constexpr ULONG_PTR NUDGE_KEY = 2;
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    bool no_buffering = false;          // opened with FILE_FLAG_NO_BUFFERING
    HANDLE port = nullptr;
    uint64_t size = 0;
    std::mutex mu;                      // guards everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // completions ready to hand out: a read that hit end of file or failed
                                        // without a port packet, a wake, and any that did not fit the last wait
    std::deque<Pending> queue;          // submitted, not yet issued
    size_t inflight = 0;                // reads whose completion packet has not been retrieved yet
    std::condition_variable cv;
    bool stop = false, init_done = false, init_ok = false;
    int init_errno = 0;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
            // Counted before the read starts: a read that finishes at once can have its packet retrieved by a
            // waiter before this thread would get the chance to record it, and a count that goes past zero leaves
            // close() waiting for a packet that has already been taken.
            ++inflight;
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                --inflight;   // a read the kernel never took produces no packet
                // at or past end of file: a zero-byte completion; anything else: a failed one
                const bool eof = e == ERROR_HANDLE_EOF;
                immediate.push_back(Completion{p.tag, 0, eof, eof ? 0u : (uint32_t) e});
                PostQueuedCompletionStatus(port, 0, NUDGE_KEY, nullptr);   // tell a waiter the buffer has work
                return;
            }
        }
    }

    /// Retrieve the packet of every read still in flight and hand its request back to the free list. A packet is
    /// queued only once the kernel has stopped writing the OVERLAPPED and the caller's buffer, so after this no
    /// late completion can land in memory the caller has released. Cancelling keeps a teardown from waiting out
    /// reads nobody wants any more; a cancelled read still produces a packet.
    void drain() {
        if (file != INVALID_HANDLE_VALUE) CancelIoEx(file, nullptr);
        if (port == nullptr) return;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (inflight == 0) return;
            }
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &ov, INFINITE);
            // A cancelled/failed read still supplies its OVERLAPPED and must be reaped before buffers are freed.
            if (ov == nullptr) {
                if (!ok) return;
                continue;
            }
            std::lock_guard<std::mutex> lk(mu);
            free_reqs.push_back((Req*) ov);
            --inflight;
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere, bool direct) {
    close();
    if (!valid_workers(workers, err)) return false;
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM. It is left out for
    // a file mapped elsewhere or when the caller asks for OS page-cache buffered reads (`direct == false`).
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    const DWORD buffering = (!direct || mapped_elsewhere) ? 0 : FILE_FLAG_NO_BUFFERING;
    impl_->no_buffering = buffering != 0;
    impl_->file = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              buffering | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    return finish_open(path, err, workers);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    const int n = workers == 0 ? 16 : workers;
    try {
        impl_->pool.reserve(n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        close();
        err = "DirectFile: cannot start issuing threads: " + std::string(e.what());
        return false;
    }
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();   // after this no thread is left that could issue another read
    impl_->drain();       // ... and every read already in flight has finished writing
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->immediate.clear();
    impl_->queue.clear();
    impl_->inflight = 0;   // the port is gone, so no packet is left to retrieve
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
bool DirectFile::uses_io_uring() const { return false; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (!valid_request(offset, buffer, length, err)) return false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv.notify_one();
    return true;
}

bool DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (!valid_batch(is_open(), reqs, count, err)) return false;
    if (count == 0) return true;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        const size_t prev = impl_->queue.size();
        try {
            for (size_t i = 0; i < count; ++i) impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
        } catch (const std::bad_alloc&) { impl_->queue.resize(prev); err = "DirectFile: out of memory"; return false; }
    }
    if (count == 1) impl_->cv.notify_one(); else impl_->cv.notify_all();
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0) return 0;
    using clock = std::chrono::steady_clock;
    const bool timed = timeout_ms >= 0;
    const auto deadline = clock::now() + std::chrono::milliseconds(timed ? timeout_ms : 0);
    int n = 0;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
        }
        if (n > 0 || !is_open()) return n;   // hand out whatever is ready rather than waiting to fill `max`
        DWORD t = INFINITE;
        if (timed) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count();
            t = (DWORD) (left > 0 ? left : 0);
        }
        // Packets are taken in batches of up to 64 whatever `max` is: a completion that does not fit the caller's
        // array goes into the buffer for the next call, so `out` never holds more than `max` and one call leaves
        // at most one batch behind in the buffer.
        OVERLAPPED_ENTRY entries[64];
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(impl_->port, entries, 64, &got, t, FALSE)) return n;
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (ULONG i = 0; i < got; ++i) {
            if (entries[i].lpOverlapped == nullptr) {
                // The nudge of an immediate completion is already represented by the buffered completion, so it
                // is swallowed here; only a real wake is turned into a completion of its own.
                if (entries[i].lpCompletionKey == WAKE_KEY) {
                    Completion w{WAKE_TAG, 0, true};
                    if (n < max) out[n++] = w;
                    else impl_->immediate.push_back(w);
                }
                continue;
            }
            Req* r = (Req*) entries[i].lpOverlapped;
            const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
            Completion c;
            c.tag = r->tag;
            c.bytes = entries[i].dwNumberOfBytesTransferred;
            // STATUS_END_OF_FILE is a legal short read at the table's last page.
            c.ok = status == 0 || status == 0xC0000011u;
            if (!c.ok) {
                // The packet carries an NTSTATUS; asking for the finished request's result turns it into the
                // system error code the message can name.
                DWORD b = 0;
                c.os_error = GetOverlappedResult(impl_->file, &r->ov, &b, FALSE) ? 0u : (uint32_t) GetLastError();
            }
            if (n < max) out[n++] = c;
            else impl_->immediate.push_back(c);
            impl_->free_reqs.push_back(r);
            --impl_->inflight;
        }
        // A batch of nothing but nudges hands the caller nothing: keep waiting until the deadline instead of
        // reporting a completion-less wait that had time left.
        if (n > 0) return n;
    }
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, WAKE_KEY, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
#if defined(BASALT_HAS_IO_URING)
namespace {

constexpr uint32_t kUringDepth = 128;
constexpr uint32_t kUringStagingSlots = 64;
constexpr uint32_t kUringMaxCoalesce = DirectFile::max_coalesce_bytes();
constexpr uint32_t kUringSubmitBurst = 4;        // cap SQEs per enter so blk_plug flushes promptly
constexpr size_t kUringMultiLaneMinOps = 8;
constexpr uint32_t kUringMaxTransientRetries = 64;

inline int sys_io_uring_setup(uint32_t entries, io_uring_params* params) { return (int) ::syscall(__NR_io_uring_setup, entries, params); }
inline int sys_io_uring_enter(int fd, uint32_t to_sub, uint32_t min_c, uint32_t flags) {
    return (int) ::syscall(__NR_io_uring_enter, fd, to_sub, min_c, flags, nullptr, (size_t) 0);
}
inline int sys_io_uring_register(int fd, unsigned int op, const void* arg, unsigned int nr) {
    return (int) ::syscall(__NR_io_uring_register, fd, op, arg, nr);
}

bool uring_disabled_by_env() {
    const char* v = std::getenv("BASALT_NO_IO_URING");
    if (v == nullptr || v[0] == '\0') return false;
    std::string s(v);
    for (char& c : s) c = (char) std::tolower(static_cast<unsigned char>(c));
    return s != "0" && s != "false" && s != "off" && s != "no";
}

int default_uring_lanes(int workers) {
    return workers > 0 ? std::min(workers, 8) : std::min(4, std::max(2, (int) (std::thread::hardware_concurrency() / 4)));
}

struct CoalescedOp {
    uint64_t offset = 0; uint32_t length = 0; bool use_fixed = true;
    Pending first{}; std::vector<Pending> extra;   // empty for single-fragment ops (zero heap alloc)
    template <typename Fn> void each(Fn&& fn) const { fn(first); for (const Pending& p : extra) fn(p); }
};

void coalesce_pending(std::vector<Pending>& raw, std::vector<CoalescedOp>& out) {
    if (raw.empty()) return;
    size_t n_small = 0;
    for (const Pending& p : raw) {
        if (p.length > kUringMaxCoalesce) out.push_back(CoalescedOp{p.offset, p.length, false, p, {}});
        else raw[n_small++] = p;
    }
    raw.resize(n_small);
    if (raw.empty()) return;
    if (raw.size() > 1)
        std::sort(raw.begin(), raw.end(), [](const Pending& a, const Pending& b) {
            return a.offset != b.offset ? a.offset < b.offset : a.length < b.length;
        });
    const size_t small_begin = out.size();
    for (const Pending& p : raw) {
        if (out.size() > small_begin) {
            CoalescedOp& cur = out.back();
            const uint64_t cur_end = cur.offset + cur.length;
            const uint64_t merged_end = std::max(cur_end, p.offset + p.length);
            if (p.offset <= cur_end && merged_end - cur.offset <= kUringMaxCoalesce) {
                cur.length = (uint32_t) (merged_end - cur.offset);
                cur.extra.push_back(p);
                continue;
            }
        }
        out.push_back(CoalescedOp{p.offset, p.length, true, p, {}});
    }
}

struct UringSlot {
    CoalescedOp op;
    uint32_t done = 0, retries = 0;
    bool active = false, force_async = false;
    struct iovec iov{};
};

/// One parked io_uring worker lane owning an independent ring, registered file, and fixed aligned staging arena.
struct UringLane {
    int ring_fd = -1;
    void *sq_ptr = nullptr, *cq_ptr = nullptr;
    size_t sq_ring_sz = 0, cq_ring_sz = 0, sqes_sz = 0;
    bool single_mmap = false, files_registered = false, buffers_registered = false, defer_taskrun = false;
    io_uring_sqe* sqes = nullptr;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_array = nullptr;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr;
    io_uring_cqe* cqes = nullptr;
    uint32_t sq_mask = 0, sq_entries = 0, cq_mask = 0, cq_entries = 0, max_inflight = 0, local_sq_tail = 0;
    uint8_t* staging_buf = nullptr;
    size_t staging_bytes = 0;
    std::vector<UringSlot> slots;
    std::vector<uint32_t> free_slots;

    std::mutex mu;
    std::condition_variable cv;
    std::vector<Pending> inbox_raw;
    std::list<std::vector<CoalescedOp>> inbox_batches;
    bool stop = false, init_done = false, init_ok = false;
    int init_errno = 0;
    std::atomic<bool> has_inbox{false}, stop_flag{false};
    std::thread thread;

    ~UringLane() { destroy(); }

    bool init(int file_fd, int& out_errno) {
        auto fail = [&](int e) -> bool { out_errno = e ? e : EINVAL; destroy(); return false; };
        io_uring_params p{};
        defer_taskrun = false;
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
        p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        ring_fd = sys_io_uring_setup(kUringDepth, &p);
        if (ring_fd >= 0) defer_taskrun = true;
        else if (errno == EINVAL) { p = {}; ring_fd = sys_io_uring_setup(kUringDepth, &p); }
#else
        ring_fd = sys_io_uring_setup(kUringDepth, &p);
#endif
        if (ring_fd < 0) { out_errno = errno; return false; }
        (void) fcntl(ring_fd, F_SETFD, FD_CLOEXEC);

        sq_ring_sz = (size_t) p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
        cq_ring_sz = (size_t) p.cq_off.cqes + (size_t) p.cq_entries * sizeof(io_uring_cqe);
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap) sq_ring_sz = cq_ring_sz = std::max(sq_ring_sz, cq_ring_sz);
        auto map_ring = [&](size_t sz, off_t off) -> void* {
            void* m = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, off);
            return m == MAP_FAILED ? nullptr : m;
        };
        if ((sq_ptr = map_ring(sq_ring_sz, IORING_OFF_SQ_RING)) == nullptr) return fail(errno);
        cq_ptr = single_mmap ? sq_ptr : map_ring(cq_ring_sz, IORING_OFF_CQ_RING);
        if (cq_ptr == nullptr) return fail(errno);
        sqes_sz = (size_t) p.sq_entries * sizeof(io_uring_sqe);
        if ((sqes = static_cast<io_uring_sqe*>(map_ring(sqes_sz, IORING_OFF_SQES))) == nullptr) return fail(errno);

        auto* sb = static_cast<uint8_t*>(sq_ptr), *cb = static_cast<uint8_t*>(cq_ptr);
        sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head); sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask = *reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask); sq_entries = *reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_entries);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head); cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask = *reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask); cq_entries = *reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_entries);
        cqes = reinterpret_cast<io_uring_cqe*>(cb + p.cq_off.cqes);
        if (sq_entries == 0 || cq_entries == 0 || (sq_entries & (sq_entries - 1)) != 0 ||
            (cq_entries & (cq_entries - 1)) != 0) return fail(EINVAL);
        local_sq_tail = *sq_tail;

        int fds[1] = {file_fd};
        if (sys_io_uring_register(ring_fd, IORING_REGISTER_FILES, fds, 1) != 0) return fail(errno);
        files_registered = true;
        max_inflight = std::min<uint32_t>(kUringStagingSlots, std::min(sq_entries, cq_entries));
        // Align registered staging buffer to OS page size (supports 16 KiB / 64 KiB Arm64 pages as well as 4 KiB).
        const size_t page_sz = (size_t) std::max<long>(DirectFile::alignment(), ::sysconf(_SC_PAGESIZE));
        staging_bytes = ((size_t) max_inflight * kUringMaxCoalesce + page_sz - 1) / page_sz * page_sz;
        void* pbuf = nullptr;
        if (posix_memalign(&pbuf, page_sz, staging_bytes) != 0 || pbuf == nullptr) return fail(ENOMEM);
        staging_buf = static_cast<uint8_t*>(pbuf);
        struct iovec iov{staging_buf, staging_bytes};
        if (sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, &iov, 1) != 0) return fail(errno);
        buffers_registered = true;
        slots.resize(max_inflight); free_slots.reserve(max_inflight);
        for (uint32_t s = max_inflight; s-- > 0;) free_slots.push_back(s);
        return true;
    }

    void destroy() {
        if (ring_fd >= 0) {
            if (buffers_registered) (void) sys_io_uring_register(ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            if (files_registered) (void) sys_io_uring_register(ring_fd, IORING_UNREGISTER_FILES, nullptr, 0);
            buffers_registered = files_registered = false;
        }
        if (sqes != nullptr) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr != nullptr && !single_mmap) ::munmap(cq_ptr, cq_ring_sz);
        if (sq_ptr != nullptr) { ::munmap(sq_ptr, sq_ring_sz); sq_ptr = nullptr; }
        cq_ptr = nullptr; single_mmap = false;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
        std::free(staging_buf); staging_buf = nullptr; staging_bytes = 0;
        slots.clear(); free_slots.clear();
    }

    template <typename PublishFn>
    void run(bool no_buffering, PublishFn&& publish_done) {
        std::vector<Pending> local_raw;
        std::vector<CoalescedOp> local_ops;
        std::vector<uint32_t> retry_slots;
        std::vector<Completion> batch_done;
        size_t next_op = 0;
        uint32_t inflight = 0, broken_err = 0;
        bool broken = false;

        auto fail_ops = [&](uint32_t err, bool stopping) {
            for (; next_op < local_ops.size(); ++next_op)
                if (!stopping)
                    local_ops[next_op].each([&](const Pending& p) { batch_done.push_back(Completion{p.tag, 0, false, err}); });
        };
        auto pull_inbox = [&](bool block) -> bool {
            std::list<std::vector<CoalescedOp>> batches;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (block) cv.wait(lk, [&] { return stop || !inbox_raw.empty() || !inbox_batches.empty(); });
                if (stop) { inbox_raw.clear(); inbox_batches.clear(); has_inbox.store(false, std::memory_order_relaxed); return false; }
                if (!inbox_raw.empty()) local_raw.swap(inbox_raw);
                batches.splice(batches.end(), inbox_batches);
                has_inbox.store(false, std::memory_order_relaxed);
            }
            for (auto& b : batches) for (CoalescedOp& op : b) local_ops.push_back(std::move(op));
            if (!local_raw.empty()) { coalesce_pending(local_raw, local_ops); local_raw.clear(); }
            return true;
        };
        auto prep_sqe = [&](uint32_t slot_idx) {
            UringSlot& slot = slots[slot_idx];
            const uint32_t idx = local_sq_tail & sq_mask;
            io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.flags = (uint8_t) (IOSQE_FIXED_FILE | (slot.force_async ? IOSQE_ASYNC : 0u));
            sqe.fd = 0; sqe.off = slot.op.offset + slot.done; sqe.user_data = slot_idx;
            if (slot.op.use_fixed) {
                sqe.opcode = IORING_OP_READ_FIXED;
                sqe.addr = (uint64_t) (uintptr_t) (staging_buf + (size_t) slot_idx * kUringMaxCoalesce + slot.done);
                sqe.len = slot.op.length - slot.done; sqe.buf_index = 0;
            } else {
                slot.iov.iov_base = static_cast<uint8_t*>(slot.op.first.buffer) + slot.done;
                slot.iov.iov_len = slot.op.length - slot.done;
                sqe.opcode = IORING_OP_READV; sqe.addr = (uint64_t) (uintptr_t) &slot.iov; sqe.len = 1;
            }
            sq_array[idx] = idx; ++local_sq_tail; ++inflight;
        };
        auto complete_slot = [&](uint32_t slot_idx, bool ok, uint32_t os_error, bool stopping) {
            UringSlot& slot = slots[slot_idx];
            if (!stopping) {
                if (!ok) {
                    slot.op.each([&](const Pending& p) { batch_done.push_back(Completion{p.tag, 0, false, os_error}); });
                } else if (slot.op.use_fixed) {
                    const uint8_t* src = staging_buf + (size_t) slot_idx * kUringMaxCoalesce;
                    slot.op.each([&](const Pending& p) {
                        const uint64_t rel = p.offset - slot.op.offset;
                        const uint32_t avail = rel < slot.done ? std::min<uint32_t>(p.length, slot.done - (uint32_t) rel) : 0u;
                        if (avail > 0) std::memcpy(p.buffer, src + rel, avail);
                        batch_done.push_back(Completion{p.tag, avail, true, 0});
                    });
                } else { batch_done.push_back(Completion{slot.op.first.tag, slot.done, true, 0}); }
            }
            slot.op.extra.clear(); slot.active = slot.force_async = false; slot.done = slot.retries = 0;
            free_slots.push_back(slot_idx);
        };
        auto reap_cqes = [&](bool stopping) -> uint32_t {
            uint32_t head = *cq_head, reaped = 0;
            const uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            for (; head != tail; ++head, ++reaped) {
                const io_uring_cqe& cqe = cqes[head & cq_mask];
                const uint32_t s = (uint32_t) cqe.user_data;
                const int32_t res = cqe.res;
                if (inflight > 0) --inflight;
                if (s >= max_inflight || !slots[s].active) continue;
                if (stopping) { complete_slot(s, true, 0, true); continue; }
                UringSlot& slot = slots[s];
                if (res < 0) {
                    const uint32_t err = (uint32_t) (-res);
                    if ((err == EAGAIN || err == EINTR) && slot.retries < kUringMaxTransientRetries) {
                        ++slot.retries; if (err == EAGAIN) slot.force_async = true;
                        retry_slots.push_back(s);
                    } else { complete_slot(s, false, err, false); }
                } else if (res == 0) { complete_slot(s, true, 0, false); }
                else {
                    slot.done = std::min(slot.op.length, slot.done + (uint32_t) res);
                    slot.retries = 0; slot.force_async = false;
                    if (slot.done >= slot.op.length || (no_buffering && (slot.done % DirectFile::alignment()) != 0))
                        complete_slot(s, true, 0, false);
                    else retry_slots.push_back(s);
                }
            }
            if (reaped > 0) __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            return reaped;
        };

        for (;;) {
            if (!pull_inbox(/*block=*/true)) return;
            if (broken) {
                fail_ops(broken_err, false); local_ops.clear(); next_op = 0;
                if (!batch_done.empty()) { publish_done(batch_done); batch_done.clear(); }
                continue;
            }
            while (next_op < local_ops.size() || !retry_slots.empty() || inflight > 0) {
                bool stopping = stop_flag.load(std::memory_order_acquire);
                if (!stopping && has_inbox.load(std::memory_order_acquire) && !pull_inbox(/*block=*/false))
                    stopping = true;
                if (stopping) {
                    local_ops.clear(); next_op = 0;
                    for (uint32_t s : retry_slots) complete_slot(s, true, 0, true);
                    retry_slots.clear();
                } else {
                    uint32_t sq_avail = std::min<uint32_t>(kUringSubmitBurst, sq_entries - (local_sq_tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE)));
                    while (sq_avail > 0 && !retry_slots.empty()) { prep_sqe(retry_slots.back()); retry_slots.pop_back(); --sq_avail; }
                    while (sq_avail > 0 && next_op < local_ops.size() && !free_slots.empty()) {
                        const uint32_t s = free_slots.back(); free_slots.pop_back();
                        UringSlot& slot = slots[s];
                        slot.op = std::move(local_ops[next_op++]);
                        slot.done = slot.retries = 0; slot.active = true; slot.force_async = false;
                        prep_sqe(s); --sq_avail;
                    }
                }
                __atomic_store_n(sq_tail, local_sq_tail, __ATOMIC_RELEASE);
                reap_cqes(stopping);
                const uint32_t pending_sq = local_sq_tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                const bool can_more = !stopping && (!retry_slots.empty() || (next_op < local_ops.size() && !free_slots.empty()));
                const bool need_wait = inflight > 0 && !can_more && batch_done.empty();
                if (pending_sq > 0 || need_wait) {
                    uint32_t enter_retries = 0;
                    for (;;) {
                        const uint32_t to_sub = local_sq_tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                        const uint32_t min_c = (need_wait && inflight > 0) ? 1u : 0u;
                        if (to_sub == 0 && min_c == 0) break;
                        const uint32_t enter_flags = (min_c > 0 || defer_taskrun) ? IORING_ENTER_GETEVENTS : 0u;
                        if (sys_io_uring_enter(ring_fd, to_sub, min_c, enter_flags) >= 0) break;
                        const int e = errno;
                        if (e == EINTR) continue;
                        if ((e == EBUSY || e == EAGAIN) && !stop_flag.load(std::memory_order_acquire) &&
                            enter_retries < kUringMaxTransientRetries) {
                            if (reap_cqes(stopping) > 0) break;
                            ++enter_retries; std::this_thread::yield(); continue;
                        }
                        // Fatal ring error: permanently retire this ring so in-flight SQEs never collide with reused slots.
                        broken = true; broken_err = (uint32_t) e;
                        for (uint32_t s = 0; s < max_inflight; ++s) {
                            if (!slots[s].active) continue;
                            if (!stopping)
                                slots[s].op.each([&](const Pending& p) { batch_done.push_back(Completion{p.tag, 0, false, broken_err}); });
                            slots[s].op.extra.clear(); slots[s].active = false;
                        }
                        retry_slots.clear(); free_slots.clear(); fail_ops(broken_err, stopping);
                        inflight = 0; break;
                    }
                    if (!broken) reap_cqes(stopping);
                }
                if (!batch_done.empty()) { publish_done(batch_done); batch_done.clear(); }
                if (stopping && inflight == 0) return;
                if (broken) break;
            }
            local_ops.clear(); next_op = 0;
        }
    }
};

}  // namespace
#endif  // defined(BASALT_HAS_IO_URING)

// Multi-lane io_uring on Linux when available, falling back automatically to an O_DIRECT pread thread pool.
struct DirectFile::Impl {
    int fd = -1;
    bool no_buffering = false, using_uring = false, stop = false;
    uint64_t size = 0;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    std::vector<std::thread> pool;
#if defined(BASALT_HAS_IO_URING)
    std::vector<std::unique_ptr<UringLane>> lanes;
    std::atomic<uint32_t> rr_lane{0};

    void publish_done(const std::vector<Completion>& batch) {
        std::lock_guard<std::mutex> lk(mu);
        const bool was_empty = done.empty();
        for (const Completion& c : batch) done.push_back(c);
        if (was_empty) cv_done.notify_all();
    }

    bool try_init_uring(int workers) {
        if (uring_disabled_by_env()) return false;
        const int n = default_uring_lanes(workers), file_fd = fd;
        const bool direct = no_buffering;
        try {
            lanes.reserve((size_t) n);
            for (int i = 0; i < n; ++i) {
                auto lane = std::make_unique<UringLane>();
                UringLane* lp = lane.get();
                // Create, drive, and destroy each ring strictly on its own worker thread (IORING_SETUP_SINGLE_ISSUER).
                lp->thread = std::thread([this, lp, file_fd, direct] {
                    int err = 0; bool ok = false;
                    try { ok = lp->init(file_fd, err); } catch (...) { err = ENOMEM; lp->destroy(); }
                    { std::lock_guard<std::mutex> lk(lp->mu); lp->init_ok = ok; lp->init_errno = err; lp->init_done = true; }
                    lp->cv.notify_one();
                    if (!ok) return;
                    lp->run(direct, [this](const auto& b) { publish_done(b); });
                    lp->destroy();
                });
                { std::unique_lock<std::mutex> lk(lp->mu); lp->cv.wait(lk, [&] { return lp->init_done; }); }
                if (!lp->init_ok) {
                    const int err = lp->init_errno;
                    lp->thread.join(); stop_uring();
                    basalt::log::warn("basalt", "DirectFile: io_uring unavailable (%s), falling back to pread pool",
                                      os_error_text((uint32_t) err).c_str());
                    return false;
                }
                lanes.push_back(std::move(lane));
            }
        } catch (const std::exception& e) {
            stop_uring();
            basalt::log::warn("basalt", "DirectFile: io_uring init failed (%s), falling back to pread pool", e.what());
            return false;
        }
        using_uring = true;
        return true;
    }

    void stop_uring() {
        for (auto& lane : lanes) {
            lane->stop_flag.store(true, std::memory_order_release);
            { std::lock_guard<std::mutex> lk(lane->mu); lane->stop = true; lane->inbox_raw.clear(); lane->inbox_batches.clear(); lane->has_inbox.store(false, std::memory_order_relaxed); }
            lane->cv.notify_one();
        }
        for (auto& lane : lanes) if (lane->thread.joinable()) lane->thread.join();
        lanes.clear(); using_uring = false;
    }

    void dispatch_coalesced(std::vector<CoalescedOp>& ops) {
        if (ops.empty() || lanes.empty()) return;
        const size_t nl = lanes.size();
        const size_t active = (ops.size() < kUringMultiLaneMinOps || nl == 1) ? 1u : std::min(nl, std::max<size_t>(2, ops.size() / 4));
        const size_t start = rr_lane.fetch_add((uint32_t) active, std::memory_order_relaxed) % nl;
        // Allocate all list nodes and shard vectors up front; list::splice under each lane lock is noexcept (atomic).
        std::vector<std::list<std::vector<CoalescedOp>>> shards(active);
        if (active == 1) { shards[0].push_back(std::move(ops)); }
        else {
            std::vector<std::vector<CoalescedOp>> vecs(active);
            for (size_t i = 0; i < active; ++i) vecs[i].reserve(ops.size() / active + 1);
            for (size_t k = 0; k < ops.size(); ++k) vecs[k % active].push_back(std::move(ops[k]));
            for (size_t i = 0; i < active; ++i) if (!vecs[i].empty()) shards[i].push_back(std::move(vecs[i]));
        }
        for (size_t i = 0; i < active; ++i) {
            if (shards[i].empty()) continue;
            UringLane& lane = *lanes[(start + i) % nl];
            { std::lock_guard<std::mutex> lk(lane.mu); lane.inbox_batches.splice(lane.inbox_batches.end(), shards[i]); lane.has_inbox.store(true, std::memory_order_release); }
            lane.cv.notify_one();
        }
    }
#endif

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front(); queue.pop_front();
            lk.unlock();
            uint32_t total = 0, os_error = 0;
            bool ok = true;
            auto* dst = static_cast<uint8_t*>(p.buffer);
            while (total < p.length) {
                const ssize_t got = pread(fd, dst + total, p.length - total, (off_t) (p.offset + total));
                if (got < 0) { if (errno == EINTR) continue; ok = false; os_error = (uint32_t) errno; total = 0; break; }
                if (got == 0) break;   // end of file
                total += (uint32_t) got;
                if (no_buffering && (total % DirectFile::alignment()) != 0) break;   // unaligned short O_DIRECT read is EOF
            }
            lk.lock();
            // only a waiter that found the list empty is blocked, so only the first completion needs to wake it
            const bool was_empty = done.empty();
            done.push_back(Completion{p.tag, total, ok, os_error});
            if (was_empty) cv_done.notify_all();
        }
    }

    void stop_pool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear(); stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere, bool direct) {
    close();
    if (!valid_workers(workers, err)) return false;
    (void) mapped_elsewhere;   // a mapping of the file does not hold up O_DIRECT reads of it here
    if (direct) {
        impl_->no_buffering = true;
        impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (impl_->fd < 0 && errno == EINVAL) {
            // File systems without O_DIRECT (tmpfs, FUSE, some ZFS/overlayfs mounts) return EINVAL: fall back to buffered.
            impl_->no_buffering = false; impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        }
    } else {
        impl_->no_buffering = false; impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (impl_->fd < 0) {
        impl_->no_buffering = false; err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) errno) + ")"; return false;
    }
    return finish_open(path, err, workers);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
#if defined(BASALT_HAS_IO_URING)
    if (impl_->try_init_uring(workers)) return true;
#endif
    // Fallback: one blocking read per thread so the drive sees a deep queue.
    const int n = workers == 0 ? 256 : workers;
    try {
        impl_->pool.reserve((size_t) n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        close(); err = "DirectFile: cannot start issuing threads: " + std::string(e.what()); return false;
    }
    return true;
}

void DirectFile::close() {
#if defined(BASALT_HAS_IO_URING)
    if (!impl_->lanes.empty()) impl_->stop_uring();
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1; impl_->no_buffering = false; impl_->using_uring = false; impl_->size = 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.clear(); impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
bool DirectFile::uses_io_uring() const { return is_open() && impl_->using_uring; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (!valid_request(offset, buffer, length, err)) return false;
#if defined(BASALT_HAS_IO_URING)
    if (impl_->using_uring) {
        UringLane& lane = *impl_->lanes[impl_->rr_lane.fetch_add(1, std::memory_order_relaxed) % impl_->lanes.size()];
        { std::lock_guard<std::mutex> lk(lane.mu); lane.inbox_raw.push_back(Pending{offset, buffer, length, tag}); lane.has_inbox.store(true, std::memory_order_release); }
        lane.cv.notify_one();
        return true;
    }
#endif
    { std::lock_guard<std::mutex> lk(impl_->mu); impl_->queue.push_back(Pending{offset, buffer, length, tag}); }
    impl_->cv_work.notify_one();
    return true;
}

bool DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (!valid_batch(is_open(), reqs, count, err)) return false;
    if (count == 0) return true;
#if defined(BASALT_HAS_IO_URING)
    if (impl_->using_uring) {
        try {
            std::vector<Pending> raw; raw.reserve(count);
            for (size_t i = 0; i < count; ++i) raw.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
            std::vector<CoalescedOp> ops; ops.reserve(count);
            coalesce_pending(raw, ops); impl_->dispatch_coalesced(ops);
            return true;
        } catch (const std::bad_alloc&) { err = "DirectFile: out of memory"; return false; }
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        const size_t prev = impl_->queue.size();
        try {
            for (size_t i = 0; i < count; ++i) impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
        } catch (const std::bad_alloc&) { impl_->queue.resize(prev); err = "DirectFile: out of memory"; return false; }
    }
    if (count == 1) impl_->cv_work.notify_one(); else impl_->cv_work.notify_all();
    return true;
}

void DirectFile::wake() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0 || !is_open()) return 0;
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) { out[n++] = impl_->done.front(); impl_->done.pop_front(); }
    return n;
}
#endif

}  // namespace basalt::platform
