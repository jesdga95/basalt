// tests/platform/file_write_test.cpp - the file seam's writes and directory calls: create, write at offsets, flush,
// read back, list with sizes and write times, replace by rename, touch, remove, nested directories and free space, on a
// directory with a non-ASCII name (the bytes must reach the OS as UTF-8 on both platforms); where files have modes, the
// new directories and files are owner-only and an existing directory keeps its mode; on Linux the scratch directory
// follows $TMPDIR. CPU only.
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("file_write %-48s -> %s\n", what, ok ? "ok" : "FAILED");
    failures |= !ok;
}

#if !defined(_WIN32)
// the permission bits of `path`, or -1
int mode_of(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 ? (int) (st.st_mode & 0777) : -1;
}
#endif

const basalt::platform::DirFile* find(const std::vector<basalt::platform::DirFile>& files, const std::string& name) {
    for (const auto& f : files)
        if (f.name == name) return &f;
    return nullptr;
}
}  // namespace

int main() {
    using namespace basalt::platform;
    const std::string dir = temp_dir() + "/basalt-file-write-" + std::to_string((long long) process_id()) +
                            "/\xc3\xa9-\xe6\x97\xa5";   // é-日 under a fresh parent
#if !defined(_WIN32)
    ::umask(022);
#endif
    check(make_dirs(dir), "nested directories are made");
    check(make_dirs(dir), "making them again is fine");
#if !defined(_WIN32)
    const std::string parent = dir.substr(0, dir.rfind('/'));
    check(mode_of(dir) == 0700 && mode_of(parent) == 0700, "new directories are owner-only");
    ::chmod(parent.c_str(), 0755);
    check(make_dirs(dir + "/x") && mode_of(parent) == 0755 && mode_of(dir + "/x") == 0700,
          "an existing directory keeps its mode");
    remove_file(dir + "/x");
#endif

    const std::string a = dir + "/a.bin", b = dir + "/b.bin";
    std::vector<uint8_t> data(3 * 4096);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 7 + 1);
    int fd = open_write_utf8(a);
    check(fd >= 0, "a file is created for writing");
    check(pwrite_all(fd, data.data() + 4096, 8192, 4096) && pwrite_all(fd, data.data(), 4096, 0),
          "writes land at their offsets, out of order");
    check(sync_fd(fd), "the writes are flushed to the device");
    close_fd(fd);
    uint64_t size = 0;
    check(file_size(a, size) && size == data.size(), "the file has the bytes written");
    std::vector<uint8_t> back(data.size());
    fd = open_fd_utf8(a);
    check(fd >= 0 && pread_all(fd, back.data(), back.size(), 0) && back == data, "they read back the same");
    {
        // concurrent positional reads across threads, EOF short-read, and non-overlapped file_fd(FILE*) fallback
        std::atomic<bool> ok{true};
        std::vector<std::thread> ts;
        for (int t = 0; t < 4; ++t) {
            ts.emplace_back([&, t] {
                std::vector<uint8_t> part(2048);
                for (int r = 0; r < 64; ++r) {
                    const uint64_t off = (uint64_t) (((t * 13 + r * 37) % 5) * 2048 + (r & 63));
                    if (!pread_all(fd, part.data(), part.size(), off) ||
                        std::memcmp(part.data(), data.data() + off, part.size()) != 0) {
                        ok.store(false);
                        return;
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
        check(ok.load(), "concurrent positional reads across threads match");
        uint8_t tail[64] = {};
        const int64_t eof_got = basalt::platform::pread(fd, tail, sizeof tail, data.size() - 17);
        check(eof_got == 17 && std::memcmp(tail, data.data() + data.size() - 17, 17) == 0,
              "positional read crossing EOF returns exact tail");
        check(basalt::platform::pread(fd, tail, sizeof tail, data.size()) == 0, "positional read at EOF returns 0");
        std::FILE* fp = open_file_utf8(a, "rb");
        uint8_t fbuf[64] = {};
        const bool fp_ok = fp != nullptr && basalt::platform::pread(file_fd(fp), fbuf, sizeof fbuf, 128) == 64 &&
                           std::memcmp(fbuf, data.data() + 128, 64) == 0;
        if (fp != nullptr) std::fclose(fp);
        check(fp_ok, "positional read through FILE* descriptor matches");
    }
    close_fd(fd);

    fd = open_write_utf8(b);
    check(fd >= 0 && pwrite_all(fd, data.data(), 100, 0), "a second file");
    close_fd(fd);
#if !defined(_WIN32)
    check(mode_of(a) == 0600 && mode_of(b) == 0600, "written files are owner-only");
#endif
    std::vector<DirFile> files;
    check(list_files(dir, files) && files.size() == 2 && find(files, "a.bin") && find(files, "b.bin") &&
              find(files, "a.bin")->bytes == data.size() && find(files, "b.bin")->bytes == 100,
          "the listing names both with their sizes");
    const int64_t now = file_time_now();
    check(find(files, "a.bin") && now - find(files, "a.bin")->mtime >= -2 && now - find(files, "a.bin")->mtime < 600,
          "a write time is on the listing's clock");

    check(rename_replace(b, a), "a rename replaces the file there");
    check(list_files(dir, files) && files.size() == 1 && find(files, "a.bin") && find(files, "a.bin")->bytes == 100,
          "the replaced file has the moved bytes");
    check(touch_file(a), "a file is touched");
    check(disk_free_bytes(dir) > 0, "the volume reports free space");
    check(remove_file(a) && !file_size(a, size), "a file is removed");
    check(list_files(dir, files) && files.empty(), "the directory is empty again");

    const int direct = open_write_unbuffered(dir + "/c.bin");
    if (direct >= 0) {   // where the platform offers unbuffered writes: aligned buffer, offset and count
        void* buf = DirectFile::alloc_aligned(8192);
        if (buf != nullptr) {
            std::memset(buf, 0x5a, 8192);
            check(pwrite_all(direct, buf, 8192, 4096) && sync_fd(direct), "unbuffered aligned writes");
            DirectFile::free_aligned(buf);
        }
        close_fd(direct);
#if !defined(_WIN32)
        check(mode_of(dir + "/c.bin") == 0600, "an unbuffered file is owner-only");
#endif
        remove_file(dir + "/c.bin");
    }
    {   // one holder at a time, a second open in the same process included
        const std::string path = dir + "/held.lock";
        FileLock first;
        check(lock_file(path, first), "a lock file is created and locked");
        std::atomic<bool> taken{false};
        bool second_ok = false;
        std::thread other([&] {
            FileLock second;
            second_ok = lock_file(path, second);
            taken = true;
            unlock_file(second);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        check(!taken, "a second taker waits for the holder");
        unlock_file(first);
        other.join();
        check(second_ok && taken, "it has the lock once the holder lets go");
        unlock_file(first);
        check(first.handle == -1, "a lock let go twice is left alone");
        FileLock none;
        check(!lock_file(dir + "/missing/held.lock", none) && none.handle == -1, "a lock in a missing directory fails");
        remove_file(path);
    }
    static_assert(!std::is_copy_constructible_v<FileLock> && !std::is_copy_assignable_v<FileLock> &&
                  std::is_move_constructible_v<FileLock> && std::is_move_assignable_v<FileLock>,
                  "FileLock is move-only");
    {   // bounded wait: contention waits out the bound and says so; a permanent error returns at once
        const std::string path = dir + "/bounded.lock";
        FileLock holder;
        check(lock_file(path, holder), "a holder takes the lock for the bounded-wait checks");
        FileLock waited;
        std::atomic<int> beats{0};
        const auto t0 = std::chrono::steady_clock::now();
        check(!lock_file_within(path, 200, waited, [&] { beats.fetch_add(1); }),
              "contention gives up at the bound");
        const auto waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0).count();
        check(waited_ms >= 180 && waited_ms < 1500 && lock_waited_ms() >= 150 && lock_waited_ms() < 1500 &&
              beats.load() >= 1 && lock_errno() != 0 && waited.handle == -1,
              "the wait reports the actual elapsed time and beats while it waits");
#if !defined(_WIN32)
        check(lock_errno() == EWOULDBLOCK || lock_errno() == EAGAIN, "contention names EWOULDBLOCK");
#endif
        unlock_file(holder);
        FileLock quick;
        check(lock_file_within(path, 200, quick) && lock_waited_ms() < 200, "an uncontended take is instant");
        unlock_file(quick);
        FileLock missing;
        const auto t1 = std::chrono::steady_clock::now();
        check(!lock_file_within(dir + "/missing/bounded.lock", 2000, missing), "a missing directory is not waited out");
        check(std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t1).count() < 200 && missing.handle == -1,
              "a permanent error returns promptly");
#if !defined(_WIN32)
        check(lock_errno() == ENOENT, "a missing directory names ENOENT");
        FileLock isdir;
        check(!lock_file_within(dir, 2000, isdir) && lock_errno() == EISDIR && isdir.handle == -1,
              "a directory in the lock's place names EISDIR at once");
#endif
        remove_file(path);
    }
    remove_file(dir);
    remove_file(dir.substr(0, dir.rfind('/')));
#if !defined(_WIN32)
    {   // $TMPDIR when it names an absolute path, without trailing slashes; else /tmp
        const char* had = std::getenv("TMPDIR");
        const std::string saved = had != nullptr ? had : "";
        set_env("TMPDIR", "/scratch/basalt//");
        check(temp_dir() == "/scratch/basalt", "the scratch directory follows TMPDIR");
        set_env("TMPDIR", "/");
        check(temp_dir() == "/", "TMPDIR=/ stays /");
        set_env("TMPDIR", "relative/dir");
        check(temp_dir() == "/tmp", "a relative TMPDIR gives /tmp");
        set_env("TMPDIR", "");
        check(temp_dir() == "/tmp", "an empty TMPDIR gives /tmp");
        set_env("TMPDIR", saved);
    }
#endif
    std::printf("file_write: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
