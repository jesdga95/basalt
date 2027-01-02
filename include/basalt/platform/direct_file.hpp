// include/basalt/platform/direct_file.hpp - unbuffered asynchronous reads and aligned positional I/O.
//
// Keeps large backing files (the n-gram table, KV disk backing) out of the OS page cache. Linux uses O_DIRECT via
// io_uring when available (falling back to a pread thread pool if io_uring is unavailable), with buffered fallback
// when the filesystem rejects O_DIRECT; Windows uses overlapped I/O with FILE_FLAG_NO_BUFFERING completed through an
// I/O completion port for async reads or a thread-local event for synchronous positional reads/writes.
//
// Contract of every request: offset, length and buffer address are multiples of `alignment()` (4096 here). Only the
// async reads of a file whose `needs_alignment()` is false are exempt.
// Async reads past end of file return the bytes that exist; `Completion::bytes` says how many. Synchronous
// `read_all` / `write_all` require exact full-length transfers and fail on EOF or short I/O.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::platform {

struct ReadRequest {
    uint64_t offset = 0;
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

struct Completion {
    uint64_t tag = 0;      ///< the caller's tag from `submit`
    uint32_t bytes = 0;    ///< bytes transferred (short only at end of file)
    bool ok = false;
    uint32_t os_error = 0; ///< why a read failed: a Windows system error code or a POSIX errno; 0 when `ok`
};

/// "error N: the system's text for it", for a `Completion::os_error` (or any code of the same kind).
std::string os_error_text(uint32_t code);

/// How `DirectFile::open` treats the OS file cache.
enum class FileCache : uint8_t {
    Bypass,          ///< around it, where the file system supports that
    BypassOnLinux,   ///< for small reads of a file also mapped or read cached, which NTFS runs one at a time unbuffered
    Use,             ///< through it on every platform
};

/// Submission policy for asynchronous reads. InlineOnPhysical keeps unbuffered reads on a directly attached
/// block device on the caller's Linux io_uring. Other backends use their default scheduling.
enum class ReadScheduling : uint8_t { Automatic, InlineOnPhysical };

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `workers` is 0 for the platform default, or 1..256 issuing threads. On Linux, if the file system rejects
    /// `O_DIRECT` with `EINVAL` (such as `tmpfs`, `FUSE`, or some `ZFS`/`overlayfs` mounts), `open` falls back to
    /// buffered reads and `bypasses_cache()` returns false. Windows does the same where the file system refuses
    /// `FILE_FLAG_NO_BUFFERING`.
    /// `needs_alignment()` says whether the alignment contract still holds for the async reads. With a `backing_fd`,
    /// open the file it already refers to and use `path` for diagnostics.
    bool open(const std::string& path, std::string& err, int workers = 0, FileCache cache = FileCache::Bypass,
              int backing_fd = -1, ReadScheduling scheduling = ReadScheduling::Automatic);
    /// Creates or truncates a read-write backing file for aligned async reads (`submit`/`wait`) and aligned
    /// synchronous positional I/O (`read_all`/`write_all`). Uses direct I/O when supported, falling back to buffered
    /// I/O (`bypasses_cache() == false`) if the filesystem rejects it.  The file is marked sparse where the platform
    /// supports it, so a high-offset write costs no allocated space until it is touched.
    bool create_rw(const std::string& path, std::string& err, int workers = 0);
    /// Like `create_rw`, but fails when `path` already exists: the caller then knows it did not create the file and
    /// must never remove it on a later failure.  On Windows the file also carries FILE_FLAG_DELETE_ON_CLOSE, so the
    /// OS removes it when the last handle closes - a killed engine leaves no scratch KV behind.
    bool create_rw_exclusive(const std::string& path, std::string& err, int workers = 0);
    void close();
    bool is_open() const;
    /// Whether the open file is read around the file cache: what `cache` asked for, unless the file system refused it and
    /// `open` fell back to buffered reads.
    bool bypasses_cache() const;
    /// Whether a few reads of many pages each outrun many small ones: true on Windows for a file read around the cache,
    /// whose reads NTFS runs one at a time while the file is also mapped or read cached.
    bool prefers_large_reads() const;
    /// Whether `submit` and `submit_batch` hold requests to the alignment contract. False only on Windows, for a file
    /// read through the file cache with synchronous reads: such a read may start, end and land anywhere. `read_all` and
    /// `write_all` keep the contract either way.
    bool needs_alignment() const;
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }

    /// Queue one read. Returns false (and sets `err`) if the request could not be queued; a queued request
    /// always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Queue a batch of reads in one submission; returns how many leading requests were accepted (all `count` on
    /// success; on failure sets `err` and leaves the remaining requests unqueued). Every accepted request produces
    /// exactly one completion.
    size_t submit_batch(const ReadRequest* reqs, size_t count, std::string& err);

    /// Synchronously write `length` bytes at `offset`. `offset`, `length` and `buffer` must be multiples of
    /// `alignment()` and `length > 0`. Fails if not opened via `create_rw`, unaligned, or on short/failed write.
    bool write_all(uint64_t offset, const void* buffer, uint64_t length, std::string& err);

    /// Synchronously read `length` bytes at `offset`. `offset`, `length` and `buffer` must be multiples of
    /// `alignment()` and `length > 0`. Fails on short read / EOF or any OS error.
    bool read_all(uint64_t offset, void* buffer, uint64_t length, std::string& err);

    /// Resizes an open writable backing file (including an unlinked POSIX fd or Windows delete-on-close handle).
    bool truncate(uint64_t bytes, std::string& err);

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG`.
    /// Any thread may call it, whatever the threads that waited before do now. Calls that overlap share the completions.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Hands it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& path, std::string& err, int workers);
    bool create_rw_body(const std::string& path, std::string& err, int workers, bool exclusive);
    struct Impl;
    Impl* impl_ = nullptr;
};

#if defined(__linux__)
namespace detail {
/// Direct physical devices and their partitions qualify under either policy. Only Automatic also admits small
/// bursts on md raid0/raid1/linear arrays whose members are all direct physical devices.
bool is_direct_physical_block_in(unsigned major, unsigned minor, const char* sysfs_root,
                                 ReadScheduling scheduling = ReadScheduling::Automatic);
}  // namespace detail
#endif

/// Monotonic time in microseconds, for latency accounting.
double now_us();

}  // namespace basalt::platform
