#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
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
#include <sys/resource.h>
#include <unistd.h>
#endif
using basalt::platform::DirectFile;
using basalt::platform::Completion;
using basalt::platform::FileCache;
using basalt::platform::ReadScheduling;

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
    for (const FileCache cache : {FileCache::Bypass, FileCache::BypassOnLinux, FileCache::Use}) {
        DirectFile f;
        std::string error;
        call_ok(f.open(fx.name, error, 2, cache), error, "open beside a mapping");
        check(f.size() == file_bytes, "size mismatch beside a mapping");
        if (cache == FileCache::Use) check(!f.bypasses_cache(), "a cached open bypasses the cache");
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

/// Reads of many pages beside a touched view, with every open: one whole, one short at an end of the file inside a page.
/// Only Windows asks for such reads, and only around the cache.
static void test_long_reads_beside_a_view() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    constexpr uint32_t span = 4u << 20;
    const uint64_t file_bytes = (uint64_t) span + 3 * page + 1234;
    Fixture fx(2 * span / page, 0);
    std::string bytes((size_t) file_bytes, 0);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (char) (i * 31 + i / page);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), (std::streamsize) bytes.size());
        check((bool) output, "cannot write the test contents");
    }
    std::string why;
    std::optional<MappedFile> view = MappedFile::open_ro(fx.name, &why);
    check(view.has_value() && view->size() == file_bytes, "cannot map the test file");
    check(std::memcmp(view->data(), bytes.data(), bytes.size()) == 0, "the view differs from the file");
    for (const FileCache cache : {FileCache::Bypass, FileCache::BypassOnLinux, FileCache::Use}) {
        DirectFile f;
        std::string error;
        call_ok(f.open(fx.name, error, 2, cache), error, "open for long reads");
#if defined(_WIN32)
        check(f.prefers_large_reads() == f.bypasses_cache(), "an unbuffered open must prefer large reads");
        if (cache != FileCache::Bypass) check(!f.prefers_large_reads(), "a buffered open prefers large reads");
#else
        check(!f.prefers_large_reads(), "large reads preferred where small ones run side by side");
#endif
        std::memset(fx.memory, 0, 2 * (size_t) span);
        for (unsigned i = 0; i < 2; ++i)
            call_ok(f.submit((uint64_t) i * span, fx.at((size_t) i * (span / page)), span, i, error), error, "submit a long read");
        bool seen[2]{};
        for (unsigned got = 0; got < 2; ++got) {
            Completion c;
            check(f.wait(&c, 1, 5000) == 1 && c.ok, "a long read failed");
            check(c.tag < 2 && !seen[c.tag], "a long read repeated or wrong");
            seen[c.tag] = true;
            check(c.bytes == (c.tag == 0 ? span : (uint32_t) (file_bytes - span)), "a long read has the wrong length");
        }
        check(std::memcmp(fx.memory, bytes.data(), bytes.size()) == 0, "a long read's data mismatch");
        f.close();
        check(!f.prefers_large_reads(), "a closed file prefers large reads");
    }
}

#if defined(_WIN32)
// ----------------------------------------------------------------------------------- Windows stress tests

// One burst can finish before the first waiter returns. Each waiter has room for just one result.
static void test_buffered_waiters() {
    constexpr unsigned count = 8;
    const uint32_t page = DirectFile::alignment();
    Fixture fx(count, 'w');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error, 4, FileCache::Use), error, "open for buffered waiters");
    check(!f.bypasses_cache(), "expected buffered reads");
    std::atomic<unsigned> ready{0};
    Completion results[count]{};
    int received[count]{};
    std::vector<std::jthread> readers;
    for (unsigned i = 0; i < count; ++i) readers.emplace_back([&, i] {
        ++ready;
        received[i] = f.wait(&results[i], 1, 5000);
    });
    while (ready.load() != count) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    for (unsigned i = 0; i < count; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit to buffered waiters");
    readers.clear();
    bool seen[count]{};
    for (unsigned i = 0; i < count; ++i) {
        const Completion& c = results[i];
        check(received[i] == 1 && c.ok && c.bytes == page, "buffered waiter missed a read");
        check(c.tag < count && !seen[c.tag], "buffered waiter got a repeated or invalid tag");
        seen[c.tag] = true;
    }
}

/// A buffered open takes reads that start, end and land anywhere, and writes nothing around them. An unbuffered open of
/// the same file rejects every one of them.
static void test_unaligned_buffered_reads() {
    using basalt::platform::ReadRequest;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 8, tail = 123, slot_pages = 5;   // each read gets its own slot of the buffer
    const uint64_t file_bytes = (uint64_t) pages * page + tail;
    struct Case { uint64_t offset; uint32_t length, shift; };   // shift: of the destination from a page boundary
    const Case cases[] = {
        {0, page, 1},                           // only the destination is unaligned
        {1, page, 0},                           // only the offset
        {0, page - 1, 0},                       // only the length
        {page - 1, 2, page - 1},                // across a page boundary of the file and of the buffer
        {page + 3584, 2 * page + 513, 3584},    // all three, over several pages
        {3 * page + 7, 1, 511},
        {file_bytes - 777, 777, 5},             // up to the end of the file
        {file_bytes - 50, 100, 9},              // short there
        {file_bytes + 5, 10, 13},               // past it
    };
    constexpr unsigned count = sizeof cases / sizeof cases[0];
    Fixture fx(count * slot_pages, 0);
    std::string bytes((size_t) file_bytes, 0);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (char) (i * 31 + i / page);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), (std::streamsize) bytes.size());
        check((bool) output, "cannot write the test contents");
    }
    DirectFile strict, f;
    std::string error;
    call_ok(strict.open(fx.name, error, 1), error, "unbuffered open");
    call_ok(f.open(fx.name, error, 4, FileCache::Use), error, "buffered open");
    check(strict.bypasses_cache() && strict.needs_alignment(), "an unbuffered open must need alignment");
    check(!f.bypasses_cache() && !f.needs_alignment(), "a buffered open must not need alignment");

    constexpr char fill = 0x5a;
    std::memset(fx.memory, fill, (size_t) count * slot_pages * page);
    ReadRequest reqs[count];
    for (unsigned i = 0; i < count; ++i) {
        reqs[i] = ReadRequest{cases[i].offset, fx.at(i * slot_pages + 1) + cases[i].shift, cases[i].length, i};
        check(strict.submit_batch(&reqs[i], 1, error) == 0, "an unbuffered open accepted an unaligned read");
    }
    check(f.submit_batch(reqs, count, error) == count, "a buffered open rejected an unaligned read");
    bool seen[count]{};
    for (unsigned got = 0; got < count; ++got) {
        Completion c;
        check(f.wait(&c, 1, 5000) == 1 && c.ok, "unaligned read failed");
        check(c.tag < count && !seen[c.tag], "unaligned read repeated or wrong");
        seen[c.tag] = true;
        const Case& r = cases[c.tag];
        const uint64_t left = r.offset < file_bytes ? file_bytes - r.offset : 0;
        check(c.bytes == (left < r.length ? left : r.length), "unaligned read has the wrong length");
        const char* slot = fx.at(c.tag * slot_pages);
        const char* dst = slot + page + r.shift;
        check(c.bytes == 0 || std::memcmp(dst, bytes.data() + r.offset, c.bytes) == 0, "unaligned read data mismatch");
        for (const char* p = slot; p < slot + (size_t) slot_pages * page; ++p)
            check((p >= dst && p < dst + r.length) || *p == fill, "an unaligned read wrote outside its destination");
    }

    char byte = 0;
    error.clear();
    check(!f.submit(0, nullptr, 1, 0, error) && !error.empty(), "a read into a null buffer accepted");
    check(!f.submit(0, &byte, 0, 0, error), "an empty read accepted");
    check(!f.submit(UINT64_MAX, &byte, 1, 0, error) && !f.submit((uint64_t) INT64_MAX, &byte, 1, 0, error),
          "a read past the largest file offset accepted");
    check(!f.read_all(1, fx.at(0), page, error), "an unaligned synchronous read accepted");
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "a rejected read produced a completion");
}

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
#endif

/// `close` must not return while a read can still write: a caller that abandons a prefill releases its buffers as
/// soon as close returns. The caller closes the file before collecting any completions.
static void test_close_with_reads_in_flight(ReadScheduling scheduling, uint32_t read_size) {
    constexpr unsigned reads = 128;
    const unsigned pages_per_read = read_size / DirectFile::alignment();
    Fixture fx(reads * pages_per_read, 'x');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error, 0, FileCache::Bypass, -1, scheduling), error, "open");
    for (unsigned i = 0; i < reads; ++i)
        call_ok(f.submit((uint64_t) i * read_size, fx.at(i * pages_per_read), read_size, i, error), error, "submit");
    f.close();
    check(!f.is_open(), "close left the file open");
    // No write, late completion or otherwise, may land in the caller's buffer once close has returned.
    std::memset(fx.memory, 0, (size_t) reads * read_size);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (unsigned i = 0; i < reads; ++i) {
        const char* data = fx.at(i * pages_per_read);
        check(data[0] == 0 && data[read_size - 1] == 0, "a read wrote into the buffer after close");
    }
    // close() reaped the requests back into the free list, so these cycles reuse them: a request handed out
    // twice would put two reads on one slot and lose or repeat a completion.
    for (int cycle = 0; cycle < 3; ++cycle) {
        call_ok(f.open(fx.name, error), error, "reopen");
        for (unsigned i = 0; i < reads; ++i)
            call_ok(f.submit((uint64_t) i * read_size, fx.at(i * pages_per_read), read_size, i, error), error,
                    "submit after reopen");
        std::vector<bool> seen(reads, false);
        unsigned got = 0;
        while (got < reads) {
            Completion c[16];
            const int n = f.wait(c, 16, 5000);
            check(n > 0, "completion timeout after reopen");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < reads && !seen[c[i].tag], "wrong or repeated completion after reopen");
                seen[c[i].tag] = true; ++got;
                check(c[i].ok && c[i].bytes == read_size, "incorrect completion after reopen");
                const char* data = fx.at(c[i].tag * pages_per_read);
                check(data[0] == 'x' && data[read_size - 1] == 'x', "read data mismatch after reopen");
            }
        }
        f.close();
        Completion extra;
        check(f.wait(&extra, 1, 0) == 0, "stale completion after close");
    }
}

/// Hand the completions of a mixed workload through an array of `max` slots followed by guard slots: nothing may
/// be written outside the slots, every completion arrives exactly once, and the caller sees only the wakes it
/// asked for, never an internal nudge left behind by the backend.
static void test_wait_bounds_and_wakes(unsigned max) {
    const uint32_t page = DirectFile::alignment();
    const unsigned pages = 24, past_end = Fixture::spare, wakes = 3;
    Fixture fx(pages, 'y');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    // Reads starting past the end of the file still owe exactly one completion.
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
        const int n = f.wait(buf, (int) max, 5000);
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

#if defined(__linux__)
// This assertion is opt-in: run the test alone in a cgroup v2 unit with I/O PSI enabled.
static long long io_full_pressure_us() {
    std::ifstream cgroup("/proc/self/cgroup");
    std::string line;
    while (std::getline(cgroup, line)) {
        if (!line.starts_with("0::")) continue;
        std::ifstream pressure("/sys/fs/cgroup" + line.substr(3) + "/io.pressure");
        while (std::getline(pressure, line)) {
            if (!line.starts_with("full ")) continue;
            const auto total = line.find("total=");
            if (total != std::string::npos) return std::stoll(line.substr(total + 6));
        }
    }
    throw std::runtime_error("cgroup v2 I/O pressure unavailable");
}
#endif

static long long test_indefinite_idle_wake(DirectFile& f, bool check_psi) {
    long long delta = 0;
#if defined(__linux__)
    long long before = 0;
    if (check_psi) before = io_full_pressure_us();
#endif
    // The delayed wake must release a waiter that had no read to submit.
    std::jthread waker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(check_psi ? 500 : 20));
        f.wake();
    });
    Completion c;
    check(f.wait(&c, 1, -1) == 1 && c.tag == DirectFile::WAKE_TAG && c.ok && c.bytes == 0,
          "indefinite idle wake lost or corrupt");
#if defined(__linux__)
    if (check_psi) delta = io_full_pressure_us() - before;
#endif
    waker.join();
    check(f.wait(&c, 1, 0) == 0, "extra completion after idle wake");
    return delta;
}

/// Idle before and after a burst deep enough to start the read shards; every genuine read still completes.
static void test_indefinite_idle_after_reads(bool check_psi) {
    using basalt::platform::ReadRequest;
    constexpr unsigned pages = 300;
    const uint32_t page = DirectFile::alignment();
    Fixture fx(pages, 'k');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open for idle test");
    const long long before = test_indefinite_idle_wake(f, check_psi);
    std::memset(fx.memory, 0, (size_t) pages * page);
    std::vector<ReadRequest> reqs(pages);
    for (unsigned i = 0; i < pages; ++i)
        reqs[i] = ReadRequest{(uint64_t) i * page, fx.at(i), page, i};
    check(f.submit_batch(reqs.data(), reqs.size(), error) == pages, "submit idle-test burst");
    std::vector<bool> seen(pages, false);
    unsigned received = 0;
    while (received < pages) {
        Completion batch[32];
        const int n = f.wait(batch, 32, -1);
        check(n > 0, "indefinite read wait lost a completion");
        for (int i = 0; i < n; ++i) {
            const Completion& c = batch[i];
            check(c.ok && c.bytes == page && c.tag < pages && !seen[c.tag], "wrong read completion");
            seen[c.tag] = true;
            ++received;
            for (unsigned k = 0; k < page; ++k) check(fx.at(c.tag)[k] == 'k', "idle-test read data mismatch");
        }
    }
    const long long after = test_indefinite_idle_wake(f, check_psi);
    f.close();
    check(!f.is_open(), "idle test close failed");
    call_ok(f.open(fx.name, error), error, "idle test reopen");
    std::memset(fx.at(0), 0, page);
    call_ok(f.submit(0, fx.at(0), page, 1000, error), error, "idle test submit after reopen");
    Completion c;
    check(f.wait(&c, 1, -1) == 1 && c.ok && c.bytes == page && c.tag == 1000, "idle test reopen read failed");
    for (unsigned k = 0; k < page; ++k) check(fx.at(0)[k] == 'k', "idle test reopen read data mismatch");
    f.close();
    if (check_psi) {
        std::printf("500 ms idle waits, I/O full PSI delta: %lld us before, %lld us after %u reads\n",
                    before, after, pages);
        check(before >= 0 && before < 100000 && after >= 0 && after < 100000,
              "idle wake accounted as I/O stall");
    }
}

/// Batch submission past the ring capacity (600 pages), partial validation failure, and immediate wake poll.
static void test_submit_batch_and_overflow() {
    using basalt::platform::ReadRequest;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 600;
    Fixture fx(pages, 0);
    {
        std::ofstream out(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string chunk(page, (char) (1 + (i % 251)));
            out.write(chunk.data(), (std::streamsize) chunk.size());
        }
        check((bool) out, "cannot write batch fixture");
    }
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open for batch");
    std::vector<ReadRequest> reqs(pages);
    for (unsigned i = 0; i < pages; ++i) {
        const unsigned src_page = pages - 1 - i;
        reqs[i] = ReadRequest{(uint64_t) src_page * page, fx.at(i), page, i};
    }
    check(f.submit_batch(reqs.data(), reqs.size(), error) == pages, "submit_batch rejected aligned batch");
    std::vector<bool> seen(pages, false);
    unsigned got = 0;
    while (got < pages) {
        Completion batch[64];
        const int n = f.wait(batch, 64, 5000);
        check(n > 0, "batch completion timeout");
        for (int i = 0; i < n; ++i) {
            const Completion& c = batch[i];
            check(c.tag < pages && !seen[c.tag], "batch wrong or repeated completion");
            seen[c.tag] = true;
            ++got;
            check(c.ok && c.bytes == page, "batch read failed");
            const char want = (char) (1 + ((pages - 1 - c.tag) % 251));
            check(fx.at(c.tag)[0] == want && fx.at(c.tag)[page - 1] == want, "batch data mismatch");
        }
    }
    // Partial prefix acceptance: request 3 is unaligned, so 0..2 are queued and 3..4 are rejected.
    ReadRequest mixed[5];
    for (unsigned i = 0; i < 5; ++i) mixed[i] = ReadRequest{(uint64_t) i * page, fx.at(i), page, 1000 + i};
    mixed[3].offset += 1;
    error.clear();
    check(f.submit_batch(mixed, 5, error) == 3 && !error.empty(), "submit_batch partial prefix check failed");
    unsigned pgot = 0;
    while (pgot < 3) {
        Completion batch[4];
        const int n = f.wait(batch, 4, 5000);
        check(n > 0, "partial batch timeout");
        for (int i = 0; i < n; ++i) {
            check(batch[i].tag >= 1000 && batch[i].tag < 1003 && batch[i].ok && batch[i].bytes == page,
                  "partial batch completion wrong");
            ++pgot;
        }
    }
    // Wake picked up immediately by a non-blocking poll (timeout_ms == 0).
    f.wake();
    Completion w{};
    check(f.wait(&w, 1, 0) == 1 && w.tag == DirectFile::WAKE_TAG && w.ok, "non-blocking wake poll failed");
    check(f.wait(&w, 1, 0) == 0, "extra wake after non-blocking poll");
    f.close();
}

/// Large reads are handed out although small ones submitted after them keep completing.
static void test_large_reads_beside_small_ones(ReadScheduling scheduling) {
    using basalt::platform::ReadRequest;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned batch = 4, singles = 4;
    const unsigned span = (256u << 10) / page, slots = batch * span + singles;   // pages of a large read, and in all
    Fixture fx(slots, 0);
    {
        std::ofstream out(fx.name, std::ios::binary | std::ios::trunc);
        const std::string bytes((size_t) page * slots, 'x');
        out.write(bytes.data(), (std::streamsize) bytes.size());
        check((bool) out, "cannot write mixed fixture");
    }
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error, 0, FileCache::Bypass, -1, scheduling), error, "open for mixed reads");
    std::vector<ReadRequest> reqs(batch);
    for (unsigned i = 0; i < batch; ++i)
        reqs[i] = ReadRequest{(uint64_t) i * span * page, fx.at(i * span), span * page, i};
    check(f.submit_batch(reqs.data(), batch, error) == batch, "large reads rejected");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));   // its reads land before the first wait
    auto single = [&](uint64_t tag) {
        const unsigned at = batch * span + (unsigned) tag - batch;
        call_ok(f.submit((uint64_t) at * page, fx.at(at), page, tag, error), error, "single read");
    };
    for (unsigned i = 0; i < singles; ++i) single(batch + i);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));   // and so do these
    unsigned landed = 0, open = singles;
    bool seen_large[batch] = {};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (landed < batch || open > 0) {
        check(std::chrono::steady_clock::now() < deadline, "a landed read was held back by later ones");
        Completion c;
        check(f.wait(&c, 1, 5000) == 1 && c.ok, "mixed read failed");
        check(c.tag < batch + singles, "mixed read has the wrong tag");
        check(c.bytes == (c.tag < batch ? span * page : page), "mixed read has the wrong length");
        if (c.tag < batch) {
            check(!seen_large[c.tag], "large read completed twice");
            seen_large[c.tag] = true;
            const char* data = fx.at(c.tag * span);
            check(data[0] == 'x' && data[c.bytes - 1] == 'x', "large read data mismatch");
            ++landed;
            continue;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));   // the other single reads land meanwhile
        if (landed < batch) single(c.tag);
        else --open;
    }
    f.close();
}

#if defined(__linux__)
/// A deep load completes when the process may not open another descriptor for it.
static void test_deep_batch_without_descriptors() {
    using basalt::platform::ReadRequest;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned batch = 600;   // more than the caller's ring holds
    Fixture fx(batch, 0);
    {
        std::ofstream out(fx.name, std::ios::binary | std::ios::trunc);
        const std::string bytes((size_t) page * batch, 'x');
        out.write(bytes.data(), (std::streamsize) bytes.size());
        check((bool) out, "cannot write descriptor fixture");
    }
    for (rlim_t spare : {0, 1, 5}) {
        DirectFile f;
        std::string error;
        call_ok(f.open(fx.name, error), error, "open before the limit");
        struct Limit {
            rlimit was{};
            Limit() { check(getrlimit(RLIMIT_NOFILE, &was) == 0, "getrlimit"); }
            ~Limit() { (void) setrlimit(RLIMIT_NOFILE, &was); }
        } limit;
        const int next = ::dup(0);
        check(next >= 0, "dup");
        ::close(next);
        rlimit low = limit.was;
        low.rlim_cur = (rlim_t) next + spare;
        check(setrlimit(RLIMIT_NOFILE, &low) == 0, "setrlimit");
        std::vector<ReadRequest> reqs(batch);
        for (unsigned i = 0; i < batch; ++i) reqs[i] = ReadRequest{(uint64_t) i * page, fx.at(i), page, i};
        check(f.submit_batch(reqs.data(), batch, error) == batch, "deep batch rejected at the limit");
        std::vector<bool> seen(batch, false);
        for (unsigned got = 0; got < batch; ++got) {
            Completion c;
            check(f.wait(&c, 1, 5000) == 1 && c.ok && c.bytes == page, "read failed at the limit");
            check(c.tag < batch && !seen[c.tag], "wrong or repeated completion at the limit");
            seen[c.tag] = true;
        }
        f.close();
    }
}
#endif

#if !defined(_WIN32)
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
    check(f.needs_alignment() && !f.submit(1, cleanup.mem, page, 0, error), "tmpfs open accepted an unaligned read");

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

#if defined(__linux__)
/// Synthetic sysfs tree covering physical NVMe, partitioned disks, unencrypted md raid0/raid1/linear (whole and
/// partitioned, including partition slaves), and rejections (parity raid5, dm-crypt, md over dm, virtual, empty, loop).
static void test_sysfs_direct_physical_block() {
    namespace fs = std::filesystem;
    const fs::path root = fs::path(temp_path() + ".sysfs");
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{root};
    const auto write_text = [](const fs::path& p, const char* s) {
        fs::create_directories(p.parent_path());
        std::ofstream f(p);
        f << s;
        check((bool) f, "write fake sysfs file");
    };
    const fs::path blk = root / "block";
    fs::create_directories(blk);
    const auto link_dev = [&](const char* dev_id, const char* rel_target) {
        fs::create_directories((blk / rel_target).lexically_normal());
        fs::create_symlink(rel_target, blk / dev_id);
    };

    // Physical NVMe drives and a partition on nvme0n1
    link_dev("259:0", "../devices/pci0000:00/nvme0n1");
    write_text(root / "devices/pci0000:00/nvme0n1/dev", "259:0\n");
    link_dev("259:1", "../devices/pci0000:00/nvme1n1");
    write_text(root / "devices/pci0000:00/nvme1n1/dev", "259:1\n");
    link_dev("259:2", "../devices/pci0000:00/nvme0n1/nvme0n1p1");
    write_text(root / "devices/pci0000:00/nvme0n1/nvme0n1p1/partition", "1\n");

    // Unencrypted md raid0 over 2 physical NVMe drives + partition md0p1
    link_dev("9:0", "../devices/virtual/block/md0");
    write_text(root / "devices/virtual/block/md0/dev", "9:0\n");
    write_text(root / "devices/virtual/block/md0/md/level", "raid0\n");
    write_text(root / "devices/virtual/block/md0/slaves/nvme0n1/dev", "259:0\n");
    write_text(root / "devices/virtual/block/md0/slaves/nvme1n1/dev", "259:1\n");
    link_dev("259:10", "../devices/virtual/block/md0/md0p1");
    write_text(root / "devices/virtual/block/md0/md0p1/partition", "1\n");

    // Unencrypted md raid1 over a disk partition (nvme0n1p1) and linear over physical drive
    link_dev("9:1", "../devices/virtual/block/md1");
    write_text(root / "devices/virtual/block/md1/md/level", "raid1\n");
    write_text(root / "devices/virtual/block/md1/slaves/nvme0n1p1/dev", "259:2\n");
    link_dev("9:2", "../devices/virtual/block/md2");
    write_text(root / "devices/virtual/block/md2/md/level", "linear\n");
    write_text(root / "devices/virtual/block/md2/slaves/nvme0n1/dev", "259:0\n");

    // Rejections: parity raid5, dm-crypt, md raid0 over dm, virtual loop, empty md slaves, self-loop md
    link_dev("9:5", "../devices/virtual/block/md5");
    write_text(root / "devices/virtual/block/md5/md/level", "raid5\n");
    write_text(root / "devices/virtual/block/md5/slaves/nvme0n1/dev", "259:0\n");

    link_dev("253:0", "../devices/virtual/block/dm-0");
    fs::create_directories(root / "devices/virtual/block/dm-0/dm");

    link_dev("9:6", "../devices/virtual/block/md6");
    write_text(root / "devices/virtual/block/md6/md/level", "raid0\n");
    write_text(root / "devices/virtual/block/md6/slaves/dm-0/dev", "253:0\n");

    link_dev("7:0", "../devices/virtual/block/loop0");

    link_dev("9:7", "../devices/virtual/block/md7");
    write_text(root / "devices/virtual/block/md7/md/level", "raid0\n");
    fs::create_directories(root / "devices/virtual/block/md7/slaves");

    link_dev("9:8", "../devices/virtual/block/md8");
    write_text(root / "devices/virtual/block/md8/md/level", "raid0\n");
    write_text(root / "devices/virtual/block/md8/slaves/md8/dev", "9:8\n");

    const std::string sroot = blk.string();
    using basalt::platform::detail::is_direct_physical_block_in;
    check(is_direct_physical_block_in(259, 0, sroot.c_str()), "physical nvme must qualify");
    check(is_direct_physical_block_in(259, 2, sroot.c_str()), "physical nvme partition must qualify");
    check(is_direct_physical_block_in(9, 0, sroot.c_str()), "unencrypted md raid0 over physical nvme must qualify");
    check(is_direct_physical_block_in(259, 10, sroot.c_str()), "partition on unencrypted md raid0 must qualify");
    check(is_direct_physical_block_in(9, 1, sroot.c_str()), "unencrypted md raid1 over partition slave must qualify");
    check(is_direct_physical_block_in(9, 2, sroot.c_str()), "unencrypted md linear over physical nvme must qualify");
    check(!is_direct_physical_block_in(9, 5, sroot.c_str()), "parity md raid5 must be rejected");
    check(!is_direct_physical_block_in(253, 0, sroot.c_str()), "dm device must be rejected");
    check(!is_direct_physical_block_in(9, 6, sroot.c_str()), "md over dm slave must be rejected");
    check(!is_direct_physical_block_in(7, 0, sroot.c_str()), "virtual loop device must be rejected");
    check(!is_direct_physical_block_in(9, 7, sroot.c_str()), "md with empty slaves must be rejected");
    check(!is_direct_physical_block_in(9, 8, sroot.c_str()), "cyclic md slave graph must be rejected");
    check(!is_direct_physical_block_in(999, 999, sroot.c_str()), "missing sysfs entry must be rejected");
    constexpr auto direct = ReadScheduling::InlineOnPhysical;
    check(is_direct_physical_block_in(259, 0, sroot.c_str(), direct), "inline policy must keep physical NVMe");
    check(is_direct_physical_block_in(259, 2, sroot.c_str(), direct), "inline policy must keep physical partitions");
    check(!is_direct_physical_block_in(9, 0, sroot.c_str(), direct), "inline policy must keep shards on md");
    check(!is_direct_physical_block_in(259, 10, sroot.c_str(), direct), "inline policy must keep shards on md partitions");

    // Every member must resolve, even when other drives in the array qualify.
    const fs::path member = root / "devices/virtual/block/md0/slaves/extra";
    fs::create_directories(member);
    check(!is_direct_physical_block_in(9, 0, sroot.c_str()), "md with an incomplete slave entry must be rejected");
    write_text(member / "dev", "253:0\n");
    check(!is_direct_physical_block_in(9, 0, sroot.c_str()), "md with mixed physical and dm slaves must be rejected");
    std::cout << "direct_file_async: passed Linux sysfs direct-physical block classification (19 cases)\n";
}
#endif

#include "direct_file_async_main.inc"
