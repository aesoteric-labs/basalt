#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <chrono>
#include <unistd.h>
#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif
#endif
#endif
using basalt::platform::DirectFile;
using basalt::platform::Completion;
using basalt::platform::ReadRequest;

static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
struct FileCloser { void operator()(std::FILE* f) const { std::fclose(f); } };

/// Reports a call that names its own failure. Handing `error.c_str()` straight to `check` would read the string
/// before the call that fills it, and that write can move the buffer, so the message is taken after it returned.
static void call_ok(bool ok, const std::string& error, const char* what) {
    if (!ok) throw std::runtime_error(error.empty() ? std::string(what) + ": failed" : error);
}

/// A path no other run of this test holds. mkstemp is POSIX; a name unique to this process and this call is what
/// the test needs. The build directory is where CMake points it, since a temporary directory is not always
/// writable for a test run from a build tree.
static std::string temp_path() {
#if defined(BASALT_TEST_TMPDIR)
    const std::string base = BASALT_TEST_TMPDIR;
#elif defined(_WIN32)
    char dir[MAX_PATH];
    const DWORD n = GetTempPathA((DWORD) sizeof dir, dir);
    const std::string base = (n > 0 && n < (DWORD) sizeof dir) ? std::string(dir, n) : std::string(".");
#else
    const std::string base = "/tmp";
#endif
#if defined(_WIN32)
    const unsigned long owner = (unsigned long) GetCurrentProcessId();
#else
    const unsigned long owner = (unsigned long) getpid();
#endif
    static std::atomic<unsigned> seq{0};
    return base + "/basalt-direct-test-" + std::to_string(owner) + "-" + std::to_string(seq++) + ".bin";
}

/// A test file of `page_count` alignment-sized pages and an aligned buffer with spare pages for reads that start
/// past the end of it. Both are released whichever way the test leaves.
struct Fixture {
    static constexpr unsigned spare = 8;
    std::string name;
    void* memory = nullptr;
    unsigned page_count = 0;

    Fixture(unsigned pages, char value) : page_count(pages) {
        const uint32_t page = DirectFile::alignment();
        name = temp_path();
        std::ofstream f(name, std::ios::binary);
        const std::string content((size_t) page_count * page, value);
        f.write(content.data(), (std::streamsize) content.size());
        check(f.is_open() && (bool) f, ("cannot write the test file to " + name).c_str());
        memory = DirectFile::alloc_aligned((size_t) (page_count + spare) * page);
        check(memory != nullptr, "buffer allocation");
    }
    ~Fixture() {
        DirectFile::free_aligned(memory);
        std::remove(name.c_str());
    }
    /// Page `i` of the buffer. Pages at or past `page_count` are scratch for reads beyond the end of the file, so
    /// a write that belongs to no completion cannot be mistaken for the data a real read must have left.
    char* at(size_t i) const { return static_cast<char*>(memory) + i * DirectFile::alignment(); }
};

/// Two opens of one file with a bounded issuing pool: reads stay positional, stay on the open that queued them,
/// and a close leaves neither an in-flight read nor a completion behind.
static void test_bounded_opens() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 12;
    Fixture fx(pages, 0);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string content(page, (char) ('a' + i));
            output.write(content.data(), content.size());
        }
        check((bool) output, "cannot write the test contents");
    }
    DirectFile first, second;
    std::string error;
    call_ok(first.open(fx.name, error, 1), error, "open with one worker");
    call_ok(second.open(fx.name, error, 2), error, "open with two workers");
    check(first.size() == (uint64_t) pages * page && second.size() == first.size(), "size mismatch");
    // More outstanding requests than either pool has workers, at descending offsets: an open that shared a file
    // position shows up as the data of another tag, a pool that serialized as a completion that never comes.
    for (unsigned i = 0; i < pages; ++i) {
        DirectFile& f = i % 2 ? second : first;
        call_ok(f.submit((uint64_t) (pages - 1 - i) * page, fx.at(i), page, i, error), error, "submit");
    }
    std::vector<bool> seen(pages, false);
    for (DirectFile* f : {&first, &second}) {
        unsigned received = 0;
        while (received < pages / 2) {
            Completion batch[3];
            const int n = f->wait(batch, 3, 5000);
            check(n > 0, "completion timed out");
            for (int j = 0; j < n; ++j) {
                const auto& c = batch[j];
                check(c.tag < pages && !seen[c.tag], "completion repeated or wrong");
                check(c.ok && c.bytes == page, "completion failed");
                check((c.tag % 2 == 0) == (f == &first), "completion reached the wrong open");
                seen[c.tag] = true;
                ++received;
                for (unsigned k = 0; k < page; ++k)
                    check(fx.at(c.tag)[k] == (char) ('a' + pages - 1 - c.tag), "data mismatch");
            }
        }
    }
    // The expert source reads the pack through its own handle at the same time; these reads must not move it.
    std::unique_ptr<std::FILE, FileCloser> plain(open_file_utf8(fx.name, "rb"));
    check(plain != nullptr, "cannot open the file for positional reads");
    check(fseek64(plain.get(), page + 23) == 0, "cannot position the positional reader");
    call_ok(first.submit(0, fx.at(0), page, 100, error), error, "submit beside a positional reader");
    Completion c;
    check(first.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100 && c.bytes == page && fx.at(0)[0] == 'a',
          "read beside a positional reader failed");
    check(std::ftell(plain.get()) == (long) page + 23, "the reads moved the positional reader");
    plain.reset();
    call_ok(second.submit(0, fx.at(1), page, 101, error), error, "read after the other handle closed");
    check(second.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 101 && c.bytes == page && fx.at(1)[0] == 'a',
          "closing the other handle invalidated this open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(second.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit before drain");
    second.close();
    std::memset(fx.memory, 0, (size_t) pages * page);
    call_ok(second.open(fx.name, error, 1), error, "reopen");
    check(second.wait(&c, 1, 0) == 0, "close left stale completions");
    call_ok(second.submit((pages - 1) * page, fx.at(0), page, 200, error), error, "reopened submit");
    check(second.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 200 && c.bytes == page && fx.at(0)[0] == 'l',
          "reopened read returned incorrect data");
    second.close();
    check(!second.submit(0, fx.at(0), page, 0, error), "closed file accepted a read that cannot complete");
    check(!second.open("basalt-direct-test-no-such-file.bin", error, 1) && !second.is_open(),
          "open of a missing file accepted");
    check(!second.open(fx.name, error, -1) && !second.is_open(), "negative worker count accepted");
    check(!second.open(fx.name, error, 257) && !second.is_open(), "excessive worker count accepted");
}

/// A file the process also maps and reads through a cached descriptor, read with either open: every read completes
/// once with the file's bytes, including the short last page and reads past the end.
static void test_mapped_elsewhere() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 40, tail = 123, past_end = 4;
    Fixture fx(pages + 1, 0);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string content(page, (char) ('A' + i % 26));
            output.write(content.data(), content.size());
        }
        const std::string last(tail, 'z');
        output.write(last.data(), last.size());
        check((bool) output, "cannot write the test contents");
    }
    const uint64_t file_bytes = (uint64_t) pages * page + tail;
    // The other users: a view whose pages are touched, and a cached descriptor that has read and stays open.
    std::string why;
    std::optional<MappedFile> view = MappedFile::open_ro(fx.name, &why);
    check(view.has_value() && view->size() == file_bytes, "cannot map the test file");
    unsigned sum = 0;
    for (uint64_t i = 0; i < file_bytes; i += page) sum += view->data()[i];
    check(sum > 0, "the mapped view reads as zeros");
    struct Fd { int fd; ~Fd() { close_fd(fd); } } cached{open_fd_utf8(fx.name)};
    check(cached.fd >= 0, "cannot open a cached descriptor");
    char head[64];
    check(pread_all(cached.fd, head, sizeof head, page + 5) && head[0] == 'B', "the cached read failed");
    for (bool mapped : {false, true}) {
        DirectFile f;
        std::string error;
        call_ok(f.open(fx.name, error, 2, mapped), error, "open beside a mapping");
        check(f.size() == file_bytes, "size mismatch beside a mapping");
        const unsigned reads = pages + 1 + past_end;   // the short last page, whole pages, then past the end
        std::memset(fx.memory, 0, (size_t) reads * page);
        for (unsigned i = 0; i < reads; ++i) {
            const unsigned at = i <= pages ? pages - i : pages + 1 + (i - pages);
            call_ok(f.submit((uint64_t) at * page, fx.at(i), page, i, error), error, "submit beside a mapping");
        }
        std::vector<bool> seen(reads, false);
        unsigned received = 0;
        while (received < reads) {
            Completion batch[8];
            const int n = f.wait(batch, 8, 5000);
            check(n > 0, "completion timed out beside a mapping");
            for (int j = 0; j < n; ++j) {
                const Completion& c = batch[j];
                check(c.tag < reads && !seen[c.tag], "completion repeated or wrong beside a mapping");
                seen[c.tag] = true;
                ++received;
                check(c.ok, "read failed beside a mapping");
                if (c.tag == 0) {
                    check(c.bytes == tail && fx.at(0)[0] == 'z' && fx.at(0)[tail - 1] == 'z', "short last page wrong");
                } else if (c.tag <= pages) {
                    const char want = (char) ('A' + (pages - c.tag) % 26);
                    check(c.bytes == page && fx.at(c.tag)[0] == want && fx.at(c.tag)[page - 1] == want,
                          "page data wrong beside a mapping");
                } else {
                    check(c.bytes == 0, "a read past the end returned bytes");
                }
            }
        }
        Completion extra;
        check(f.wait(&extra, 1, 0) == 0, "extra completion beside a mapping");
        f.close();
    }
    check(view->data()[file_bytes - 1] == 'z', "the view changed under the reads");
}

#if defined(_WIN32)
// ----------------------------------------------------------------------------------- Windows stress tests

/// The same descriptor serves concurrent positional reads without mixing offsets, including a short final sector.
static void test_unbuffered_descriptor() {
    namespace fp = basalt::platform;
    const size_t page = 4096, pages = 64;
    Fixture fx((unsigned) pages, 'x');
    std::string expected(page * pages + 17, 'z');
    for (size_t i = 0; i < pages; ++i)
        std::memset(expected.data() + i * page, (int) (i + 1), page);
    {
        std::ofstream f(fx.name, std::ios::binary | std::ios::trunc);
        f.write(expected.data(), (std::streamsize) expected.size());
        check((bool) f, "write positional fixture");
    }
    for (bool by_path : {false, true}) {
        const int cached = fp::open_fd_utf8(fx.name);
        check(cached >= 0, "open cached descriptor");
        const int fd = by_path ? fp::open_unbuffered(fx.name) : fp::open_unbuffered(cached);
        fp::close_fd(cached);
        check(fd >= 0, "open unbuffered descriptor");
        struct Close { int fd; ~Close() { fp::close_fd(fd); } } close{fd};
        std::atomic<bool> correct{true};
        std::vector<std::thread> readers;
        for (size_t w = 0; w < 8; ++w) readers.emplace_back([&, w] {
            for (int rep = 0; rep < 20; ++rep)
                for (size_t i = w; i < pages; i += 8) {
                    char* dst = fx.at(i);
                    if (fp::pread(fd, dst, page, i * page) != (int64_t) page ||
                        std::memcmp(dst, expected.data() + i * page, page) != 0) correct.store(false);
                }
        });
        for (auto& r : readers) r.join();
        check(correct.load(), "concurrent positional read bytes differ");
        check(fp::pread(fd, fx.at(pages), page, pages * page) == 17, "short final sector");
        check(std::memcmp(fx.at(pages), expected.data() + pages * page, 17) == 0, "short sector data");
        check(fp::pread(fd, fx.at(pages + 1), page, (pages + 1) * page) == 0, "read beyond EOF");
        check(fp::pread(fd, fx.memory, page, 1) == -1, "unaligned direct offset accepted");
        check(fp::pread(fd, fx.memory, 1, 0) == -1, "unaligned direct size accepted");
    }
    const int cached = fp::open_fd_utf8(fx.name);
    check(cached >= 0, "reopen cached descriptor");
    char byte = 0;
    const int64_t got = fp::pread(cached, &byte, 1, page + 1);
    fp::close_fd(cached);
    check(got == 1 && byte == expected[page + 1], "reused descriptor kept direct mode");
}

/// `close` must not return while a read can still write: a caller that abandons a prefill releases its buffers as
/// soon as close returns. No read here is ever waited on, so all of them are still queued or in flight when close
/// runs.
static void test_close_with_reads_in_flight() {
    const uint32_t page = DirectFile::alignment();
    const unsigned pages = 128;   // more than the issuers can have finished by the time close runs
    Fixture fx(pages, 'x');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    f.close();
    check(!f.is_open(), "close left the file open");
    // No write, late completion or otherwise, may land in the caller's buffer once close has returned.
    std::memset(fx.memory, 0, (size_t) pages * page);
    Sleep(200);
    for (unsigned i = 0; i < pages; ++i)
        check(fx.at(i)[0] == 0 && fx.at(i)[page - 1] == 0, "a read wrote into the buffer after close");
    // close() reaped the requests back into the free list, so these cycles reuse them: a request handed out
    // twice would put two reads on one OVERLAPPED and lose or repeat a completion.
    for (int cycle = 0; cycle < 3; ++cycle) {
        call_ok(f.open(fx.name, error), error, "reopen");
        for (unsigned i = 0; i < pages; ++i)
            call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit after reopen");
        std::vector<bool> seen(pages, false);
        unsigned got = 0;
        while (got < pages) {
            Completion c[16];
            const int n = f.wait(c, 16, 1000);
            check(n > 0, "completion timeout after reopen");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < pages && !seen[c[i].tag], "wrong or repeated completion after reopen");
                seen[c[i].tag] = true; ++got;
                check(c[i].ok && c[i].bytes == page, "incorrect completion after reopen");
                check(fx.at(c[i].tag)[0] == 'x' && fx.at(c[i].tag)[page - 1] == 'x', "read data mismatch after reopen");
            }
        }
        f.close();
        Completion extra;
        check(f.wait(&extra, 1, 0) == 0, "stale completion after close");
    }
}

/// Hand the completions of a mixed workload through an array of `max` slots followed by guard slots: nothing may
/// be written outside the slots, every completion arrives exactly once, and the caller sees only the wakes it
/// asked for, never the nudge left behind by a read that finished inside the backend.
static void test_wait_bounds_and_wakes(unsigned max) {
    const uint32_t page = DirectFile::alignment();
    const unsigned pages = 24, past_end = Fixture::spare, wakes = 3;
    Fixture fx(pages, 'y');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    // Reads starting past the end of the file finish inside the backend rather than as a packet of their own, and
    // each still owes exactly one completion.
    const uint64_t eof_tag = 900;
    for (unsigned i = 0; i < past_end; ++i)
        call_ok(f.submit((uint64_t) (pages + 4 + i) * page, fx.at(pages + i), page, eof_tag + i, error),
                error, "submit past the end of the file");
    for (unsigned i = 0; i < wakes; ++i) f.wake();

    constexpr unsigned slots = 32;
    Completion buf[slots];
    std::vector<bool> seen(pages, false), seen_end(past_end, false);
    unsigned real = 0, ended = 0, woken = 0, empty = 0;
    while (real < pages || ended < past_end || woken < wakes) {
        for (unsigned i = 0; i < slots; ++i) buf[i] = Completion{};
        const int n = f.wait(buf, (int) max, 1000);
        check(n >= 0 && n <= (int) max, "wait returned more completions than max");
        for (unsigned i = max; i < slots; ++i)
            check(buf[i].tag == 0 && buf[i].bytes == 0 && !buf[i].ok, "wait wrote past max");
        if (n == 0) ++empty; else empty = 0;
        check(empty < 10, "wait stopped making progress");
        for (int i = 0; i < n; ++i) {
            if (buf[i].tag == DirectFile::WAKE_TAG) {
                check(buf[i].ok && buf[i].bytes == 0, "a wake completion is wrong");
                ++woken;
                continue;
            }
            if (buf[i].tag >= eof_tag && buf[i].tag < eof_tag + past_end) {
                check(!seen_end[buf[i].tag - eof_tag], "a read past the end completed twice");
                seen_end[buf[i].tag - eof_tag] = true; ++ended;
                continue;
            }
            check(buf[i].tag < pages && !seen[buf[i].tag], "wrong or repeated completion");
            seen[buf[i].tag] = true; ++real;
            check(buf[i].ok && buf[i].bytes == page, "incorrect read completion");
            check(fx.at(buf[i].tag)[0] == 'y' && fx.at(buf[i].tag)[page - 1] == 'y', "read data mismatch");
        }
    }
    check(woken == wakes, "a wake was lost or an internal nudge reached the caller");
    check(ended == past_end, "a read past the end of the file did not complete exactly once");
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "extra completion after every one was returned");
    f.close();
}
#else
/// On file systems that reject O_DIRECT with EINVAL (such as tmpfs under /dev/shm), DirectFile falls back to buffered
/// reads, reports bypasses_cache() == false, and preserves the exact read / short-EOF / past-EOF contract.
static void test_buffered_fallback_on_tmpfs() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 4, tail = 29;
    const std::string path = "/dev/shm/basalt-direct-tmpfs-test-" + std::to_string((unsigned long) getpid()) + ".bin";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return;   // /dev/shm unavailable or read-only in this environment
        for (unsigned i = 0; i < pages; ++i) {
            const std::string chunk(page, (char) ('a' + i));
            out.write(chunk.data(), (std::streamsize) chunk.size());
        }
        const std::string last(tail, 'Z');
        out.write(last.data(), (std::streamsize) last.size());
        if (!out) {
            std::remove(path.c_str());
            return;
        }
    }
    struct Cleanup {
        std::string p;
        void* mem = nullptr;
        ~Cleanup() {
            DirectFile::free_aligned(mem);
            std::remove(p.c_str());
        }
    } cleanup{path, DirectFile::alloc_aligned((size_t) (pages + 2) * page)};
    check(cleanup.mem != nullptr, "tmpfs fallback buffer allocation");
    // Only assert bypasses_cache() == false when this mount actually rejects O_DIRECT.
    const int probe = basalt::platform::open_unbuffered(path);
    const bool rejects_direct = probe < 0;
    if (probe >= 0) basalt::platform::close_fd(probe);

    DirectFile f;
    std::string error;
    call_ok(f.open(path, error, 2), error, "open on /dev/shm tmpfs");
    check(f.is_open(), "tmpfs DirectFile not open");
    check(f.size() == (uint64_t) pages * page + tail, "tmpfs DirectFile size mismatch");
    if (rejects_direct) check(!f.bypasses_cache(), "tmpfs buffered fallback reported bypasses_cache() == true");

    const unsigned reads = pages + 2;   // full pages, short last page, and one past EOF
    std::memset(cleanup.mem, 0, (size_t) reads * page);
    for (unsigned i = 0; i < reads; ++i)
        call_ok(f.submit((uint64_t) i * page, static_cast<char*>(cleanup.mem) + (size_t) i * page, page, i, error),
                error, "tmpfs submit");
    std::vector<bool> seen(reads, false);
    unsigned got = 0;
    while (got < reads) {
        Completion batch[8];
        const int n = f.wait(batch, 8, 5000);
        check(n > 0, "tmpfs completion timeout");
        for (int i = 0; i < n; ++i) {
            const Completion& c = batch[i];
            check(c.tag < reads && !seen[c.tag], "tmpfs wrong or repeated completion");
            seen[c.tag] = true;
            ++got;
            check(c.ok, "tmpfs read failed");
            const char* p = static_cast<const char*>(cleanup.mem) + (size_t) c.tag * page;
            if (c.tag < pages) {
                const char want = (char) ('a' + c.tag);
                check(c.bytes == page && p[0] == want && p[page - 1] == want, "tmpfs page data mismatch");
            } else if (c.tag == pages) {
                check(c.bytes == tail && p[0] == 'Z' && p[tail - 1] == 'Z', "tmpfs short EOF mismatch");
            } else {
                check(c.bytes == 0, "tmpfs past-EOF read returned bytes");
            }
        }
    }
    f.close();
    check(!f.is_open() && !f.bypasses_cache(), "tmpfs close left state dirty");
    std::cout << "direct_file_async: passed Linux /dev/shm buffered fallback (rejects_direct="
              << (rejects_direct ? "true" : "false") << ")\n";
}
#endif

/// A read that fails names the OS error: the completion carries its code and `os_error_text` spells it out. A
/// directory stands in for a file whose reads fail: Linux opens it and fails the read (EISDIR), Windows refuses the
/// open, and either error must name its code.
static void test_failed_read_names_error() {
    const std::string t5 = basalt::platform::os_error_text(5);
    check(t5.rfind("error 5: ", 0) == 0 && t5.size() > 9 && t5.back() != '.' && t5.back() != '\n',
          "os_error_text format");
    const std::string dir = temp_path() + ".dir";
    std::filesystem::create_directory(dir);
    struct Cleanup {
        std::string d;
        void* mem;
        ~Cleanup() { DirectFile::free_aligned(mem); std::error_code ec; std::filesystem::remove(d, ec); }
    } cleanup{dir, DirectFile::alloc_aligned(4096)};
    check(cleanup.mem != nullptr, "failed-read buffer allocation");
    DirectFile f;
    std::string error;
    if (!f.open(dir, error)) {
        check(error.find("(error ") != std::string::npos, "a refused open does not name its OS error");
        return;
    }
    call_ok(f.submit(0, cleanup.mem, 4096, 7, error), error, "submit on a directory");
    Completion c;
    check(f.wait(&c, 1, 5000) == 1 && c.tag == 7, "failed read lost its completion");
    check(!c.ok && c.os_error != 0, "a failed read carries no OS error");
    check(basalt::platform::os_error_text(c.os_error).rfind("error " + std::to_string(c.os_error) + ": ", 0) == 0,
          "failed read's error text");
    f.close();
}

static uint8_t pattern_byte(uint64_t off) {
    return (uint8_t) (((off * 131ull) ^ (off >> 8) ^ (off >> 16) ^ 0x5Aull) & 0xFFu);
}

#if !defined(_WIN32)
struct ScopedEnvNoUring {
    std::string prev;
    bool had_prev = false;
    explicit ScopedEnvNoUring(const char* value) {
        if (const char* p = std::getenv("BASALT_NO_IO_URING")) { had_prev = true; prev = p; }
        if (value != nullptr) ::setenv("BASALT_NO_IO_URING", value, 1);
        else ::unsetenv("BASALT_NO_IO_URING");
    }
    ~ScopedEnvNoUring() {
        if (had_prev) ::setenv("BASALT_NO_IO_URING", prev.c_str(), 1);
        else ::unsetenv("BASALT_NO_IO_URING");
    }
};

static bool kernel_allows_io_uring(const std::string& path) {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_register)
    io_uring_params p;
    std::memset(&p, 0, sizeof(p));
    const int rfd = (int) ::syscall(__NR_io_uring_setup, 128u, &p);
    if (rfd < 0) return false;
    const int ffd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    bool ok = false;
    if (ffd >= 0) {
        int fds[1] = {ffd};
        if (::syscall(__NR_io_uring_register, rfd, IORING_REGISTER_FILES, fds, 1u) == 0) {
            const size_t page_sz = (size_t) std::max<long>(4096, ::sysconf(_SC_PAGESIZE));
            const size_t bytes = (64u * 65536u + page_sz - 1) / page_sz * page_sz;
            void* buf = nullptr;
            if (posix_memalign(&buf, page_sz, bytes) == 0 && buf != nullptr) {
                struct iovec iov{buf, bytes};
                ok = ::syscall(__NR_io_uring_register, rfd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0;
                if (ok) (void) ::syscall(__NR_io_uring_register, rfd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
                std::free(buf);
            }
            (void) ::syscall(__NR_io_uring_register, rfd, IORING_UNREGISTER_FILES, nullptr, 0u);
        }
        ::close(ffd);
    }
    ::close(rfd);
    return ok;
#else
    (void) path;
    return false;
#endif
}
#endif

static void run_scatter_coalesce_suite(const std::string& path, const std::vector<uint8_t>& ref,
                                       unsigned pages, uint32_t tail, bool expect_no_uring) {
    const uint32_t page = DirectFile::alignment();
    const uint64_t file_bytes = (uint64_t) pages * page + tail;
    DirectFile f;
    std::string error;
    call_ok(f.open(path, error, 0), error, "suite open");
    check(f.size() == file_bytes, "suite size mismatch");
    if (expect_no_uring) check(!f.uses_io_uring(), "BASALT_NO_IO_URING=1 failed to force pread fallback");

    // Empty batch succeeds and produces no completions; unaligned batch fails atomically without queueing.
    call_ok(f.submit_batch(nullptr, 0, error), error, "empty batch");
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "empty batch produced a completion");

    constexpr size_t kMaxSlots = 440;
    struct BufGuard {
        void* p = nullptr;
        ~BufGuard() { DirectFile::free_aligned(p); }
    } buf{DirectFile::alloc_aligned(kMaxSlots * page)};
    check(buf.p != nullptr, "suite buffer allocation");
    auto* base = static_cast<uint8_t*>(buf.p);

    ReadRequest bad_batch[2] = {
        {0, base, page, 1},
        {1, base + page, page, 2},   // unaligned offset
    };
    check(!f.submit_batch(bad_batch, 2, error), "unaligned batch accepted");
    check(f.wait(&extra, 1, 0) == 0, "rejected batch queued partial work");
    ReadRequest null_buf_req{0, nullptr, page, 3};
    check(!f.submit_batch(&null_buf_req, 1, error) && error.find("null buffer") != std::string::npos,
          "null buffer batch error message");

    auto run_batch = [&](const std::vector<ReadRequest>& reqs, const char* label) {
        std::memset(base, 0xCC, kMaxSlots * page);
        call_ok(f.submit_batch(reqs.data(), reqs.size(), error), error, label);
        std::vector<bool> seen(reqs.size(), false);
        size_t got = 0;
        while (got < reqs.size()) {
            Completion c[64];
            const int n = f.wait(c, 64, 10000);
            check(n > 0, label);
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < reqs.size() && !seen[c[i].tag], label);
                seen[c[i].tag] = true;
                ++got;
                check(c[i].ok, label);
                const ReadRequest& r = reqs[c[i].tag];
                const uint32_t expect_bytes =
                    r.offset >= file_bytes ? 0u : (uint32_t) std::min<uint64_t>(r.length, file_bytes - r.offset);
                check(c[i].bytes == expect_bytes, label);
                if (expect_bytes > 0)
                    check(std::memcmp(r.buffer, ref.data() + r.offset, expect_bytes) == 0, label);
            }
        }
        check(f.wait(&extra, 1, 0) == 0, label);
    };

    // 1. Random scattered 4 KiB offsets
    {
        std::vector<ReadRequest> reqs;
        uint64_t rng = 0x123456789ABCDEF1ull;
        for (size_t i = 0; i < 64; ++i) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            reqs.push_back(ReadRequest{(rng % pages) * page, base + i * page, page, i});
        }
        run_batch(reqs, "random scattered 4 KiB batch");
    }

    // 2. Exact 64 KiB coalescing run submitted in scrambled order
    {
        std::vector<ReadRequest> reqs;
        for (size_t i = 0; i < 16; ++i) {
            const size_t p = (i * 7 + 3) % 16;
            reqs.push_back(ReadRequest{(16 + p) * page, base + i * page, page, i});
        }
        run_batch(reqs, "64 KiB coalesced run");
    }

    // 3. Cross-boundary run > 64 KiB (25 contiguous pages = 100 KiB -> splits across 64 KiB)
    {
        std::vector<ReadRequest> reqs;
        for (size_t i = 0; i < 25; ++i)
            reqs.push_back(ReadRequest{(40 + (24 - i)) * page, base + i * page, page, i});
        run_batch(reqs, "cross-boundary >64 KiB run");
    }

    // 4. Duplicate offsets and overlapping ranges
    {
        std::vector<ReadRequest> reqs;
        for (size_t i = 0; i < 4; ++i) reqs.push_back(ReadRequest{5 * page, base + i * page, page, i});
        reqs.push_back(ReadRequest{10 * page, base + 4 * page, 2 * page, 4});
        reqs.push_back(ReadRequest{11 * page, base + 6 * page, 2 * page, 5});
        reqs.push_back(ReadRequest{10 * page, base + 8 * page, page, 6});
        run_batch(reqs, "duplicate and overlapping offsets");
    }

    // 5. EOF / short-read / past-EOF coalesced run straddling EOF
    {
        std::vector<ReadRequest> reqs;
        for (size_t i = 0; i < 6; ++i)
            reqs.push_back(ReadRequest{(pages - 3 + i) * page, base + i * page, page, i});
        run_batch(reqs, "EOF and past-EOF coalesced run");
    }

    // 6. Large multi-lane fan-out (>256 fragments) including >64 KiB single read (128 KiB)
    {
        std::vector<ReadRequest> reqs;
        size_t slot = 0;
        // Two 128 KiB reads (32 pages each) exercising the direct READV path alongside fixed buffers
        reqs.push_back(ReadRequest{0, base + slot * page, 32 * page, reqs.size()}); slot += 32;
        reqs.push_back(ReadRequest{32 * page, base + slot * page, 32 * page, reqs.size()}); slot += 32;
        // 320 scattered + adjacent 4 KiB fragments (total 322 requests > 256)
        uint64_t rng = 0xCAFEBABE1337BEEFull;
        for (size_t i = 0; i < 320; ++i) {
            uint64_t pg = 0;
            if (i < 64) pg = i;                         // contiguous 256 KiB -> four 64 KiB coalesced ops
            else if (i < 80) pg = 7;                    // 16 duplicates
            else { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; pg = rng % (pages + 2); }
            reqs.push_back(ReadRequest{pg * page, base + slot * page, page, reqs.size()});
            ++slot;
        }
        run_batch(reqs, "large multi-lane fan-out batch");
    }

    // 6b. Repeated single submit() parity across adjacent and scattered offsets (production submit() path)
    {
        constexpr size_t n_single = 64;
        std::memset(base, 0xCC, n_single * page);
        std::vector<uint64_t> offs(n_single);
        for (size_t i = 0; i < n_single; ++i) {
            offs[i] = (i < 32 ? (32 + i) : ((i * 19 + 5) % (pages + 2))) * page;
            call_ok(f.submit(offs[i], base + i * page, page, i, error), error, "single submit parity");
        }
        std::vector<bool> seen(n_single, false);
        size_t got = 0;
        while (got < n_single) {
            Completion c[32];
            const int n = f.wait(c, 32, 10000);
            check(n > 0, "single submit parity timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < n_single && !seen[c[i].tag] && c[i].ok, "single submit parity completion");
                seen[c[i].tag] = true; ++got;
                const uint64_t off = offs[c[i].tag];
                const uint32_t expect = off >= file_bytes ? 0u : (uint32_t) std::min<uint64_t>(page, file_bytes - off);
                check(c[i].bytes == expect, "single submit parity bytes");
                if (expect > 0) check(std::memcmp(base + c[i].tag * page, ref.data() + off, expect) == 0, "single submit data");
            }
        }
        check(f.wait(&extra, 1, 0) == 0, "single submit parity extra completion");
    }

    f.close();

    // 7. Repeated open/close lifecycle with in-flight close, zero post-close writes, and reopen
    for (int cycle = 0; cycle < 16; ++cycle) {
        call_ok(f.open(path, error, cycle % 3 == 0 ? 0 : (cycle % 4) + 1), error, "lifecycle open");
        if (expect_no_uring) check(!f.uses_io_uring(), "lifecycle pread fallback check");
        std::vector<ReadRequest> reqs;
        for (size_t i = 0; i < 32; ++i)
            reqs.push_back(ReadRequest{((size_t) (cycle * 3 + (int) i) % pages) * page, base + i * page, page, i});
        call_ok(f.submit_batch(reqs.data(), reqs.size(), error), error, "lifecycle in-flight submit");
        f.close();
        check(!f.is_open() && !f.uses_io_uring(), "lifecycle close state");
        check(!f.submit_batch(nullptr, 0, error), "empty batch accepted on closed DirectFile");
        if (cycle == 0) {
            std::memset(base, 0, 32 * page);
#if !defined(_WIN32)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
#endif
            for (size_t b = 0; b < 32 * page; ++b) check(base[b] == 0, "late buffer write after close");
        }
        call_ok(f.open(path, error, 0), error, "lifecycle reopen");
        check(f.wait(&extra, 1, 0) == 0, "lifecycle stale completion");
        const uint64_t pg = (uint64_t) (cycle % (int) pages);
        std::memset(base, 0, page);
        call_ok(f.submit(pg * page, base, page, 777, error), error, "lifecycle post-reopen submit");
        Completion c;
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 777 && c.bytes == page, "lifecycle post-reopen wait");
        check(std::memcmp(base, ref.data() + pg * page, page) == 0, "lifecycle post-reopen data");
        f.close();
    }
}

static void test_io_uring_and_pread_parity() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 128;
    constexpr uint32_t tail = 777;
    const uint64_t total = (uint64_t) pages * page + tail;
    const std::string path = temp_path();
    std::vector<uint8_t> ref(total);
    for (uint64_t i = 0; i < total; ++i) ref[i] = pattern_byte(i);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(ref.data()), (std::streamsize) ref.size());
        check((bool) out, "cannot write parity fixture");
    }
    struct Rm { std::string p; ~Rm() { std::remove(p.c_str()); } } rm{path};

#if !defined(_WIN32)
    const bool kernel_uring = kernel_allows_io_uring(path);
    bool uring_active = false;
    {
        ScopedEnvNoUring env(nullptr);
        DirectFile probe;
        std::string err;
        call_ok(probe.open(path, err, 0), err, "probe io_uring");
        uring_active = probe.uses_io_uring();
        probe.close();
        // When the host kernel permits io_uring_setup, DirectFile must actually activate io_uring (not silently regress).
        if (kernel_uring) check(uring_active, "kernel permits io_uring but DirectFile fell back to pread");
        run_scatter_coalesce_suite(path, ref, pages, tail, /*expect_no_uring=*/false);
    }
    if (kernel_uring) {
        for (const char* falsy : {"0", "false", "OFF"}) {
            ScopedEnvNoUring env(falsy);
            DirectFile probe;
            std::string err;
            call_ok(probe.open(path, err, 0), err, "probe falsy BASALT_NO_IO_URING");
            check(probe.uses_io_uring(), "falsy BASALT_NO_IO_URING unexpectedly disabled io_uring");
            probe.close();
        }
    }
    {
        ScopedEnvNoUring env("1");
        run_scatter_coalesce_suite(path, ref, pages, tail, /*expect_no_uring=*/true);
    }
    std::cout << "direct_file_async: passed scatter/coalesce/fan-out/lifecycle parity (io_uring="
              << (uring_active ? "active" : "fallback") << " + BASALT_NO_IO_URING=1)\n";
#else
    run_scatter_coalesce_suite(path, ref, pages, tail, /*expect_no_uring=*/true);
#endif
}

int main() {
    const std::string name = temp_path();
    void* memory = DirectFile::alloc_aligned(4096 * 18);
    try {
        check(memory != nullptr, "buffer allocation");
        {
            std::ofstream f(name, std::ios::binary);
            const std::string bytes(4096 * 16 + 17, 'x');
            f.write(bytes.data(), (std::streamsize) bytes.size());
            check(f.is_open() && (bool) f, ("cannot write the test file to " + name).c_str());
        }
        DirectFile f;
        std::string error;
        call_ok(f.open(name, error), error, "open");
        check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");
        for (unsigned i = 0; i < 17; ++i)
            call_ok(f.submit(i * 4096, static_cast<char*>(memory) + i * 4096, 4096, i, error), error, "submit");
        std::vector<bool> seen(17);
        unsigned count = 0;
        while (count < 17) {
            Completion c[17]; int n = f.wait(c, 17, 5000);
            check(n > 0, "completion timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated completion");
                seen[c[i].tag] = true; ++count;
                check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect full/EOF completion");
                check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "read data mismatch");
            }
        }
        std::jthread waker([&] { f.wake(); });
        Completion c; check(f.wait(&c, 1, 5000) == 1 && c.tag == DirectFile::WAKE_TAG, "wake lost");
        waker.join();
        call_ok(f.submit(0, memory, 4096, 99, error), error, "submit before close");
        f.close(); // Must drain outstanding buffer writes before returning.
        std::memset(memory, 0, 4096);
        call_ok(f.open(name, error), error, "reopen");
        check(f.wait(&c, 1, 0) == 0, "stale completion on reopen");
        call_ok(f.submit(0, memory, 4096, 100, error), error, "submit after reopen");
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100, "reopened read failed");
        f.close();
        test_bounded_opens();
        test_mapped_elsewhere();
        test_failed_read_names_error();
        test_io_uring_and_pread_parity();
#if defined(_WIN32)
        test_unbuffered_descriptor();
        test_close_with_reads_in_flight();
        const unsigned maxes[] = {1u, 2u, 3u, 7u, 17u};   // one slot and a batch across the boundary
        for (unsigned max : maxes) test_wait_bounds_and_wakes(max);
        std::cout << "direct_file_async: passed Windows close with reads in flight, waits bounded by max\n";
#else
        test_buffered_fallback_on_tmpfs();
#endif
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cout << "direct_file_async: passed queued reads, short EOF, wake, close drain, reopen, beside a view\n";
        return 0;
    } catch (const std::exception& e) {
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cerr << e.what() << '\n'; return 1;
    }
}
