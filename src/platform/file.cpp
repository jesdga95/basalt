// src/platform/file.cpp - see include/basalt/platform/file.hpp.
//
// One implementation per platform behind one spelling per call. The Linux half is the plain POSIX call the engine
// made there before; the Windows half is the wide-call form of it, plus what reading a CRT descriptor needs there.
#include "basalt/platform/file.hpp"
#include "basalt/platform/clock.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <direct.h>   // _wchdir, _wfullpath
#include <fcntl.h>    // _O_RDONLY, _O_BINARY
#include <io.h>       // _wopen, _waccess, _close, _fileno, _get_osfhandle
#include <sys/stat.h>  // _S_IREAD, _S_IWRITE
#include <atomic>
#include <mutex>
#include <unordered_set>
#else
#include <fcntl.h>    // O_RDONLY, posix_fadvise
#include <sys/file.h>  // ::flock
#include <sys/stat.h>  // ::stat
#include <unistd.h>   // ::open, ::close, ::pread, ::access, ::chdir, ::readlink, fileno
#endif

namespace basalt::platform {

namespace {
thread_local int g_lock_err = 0;        // the reason of this thread's last failed lock attempt
thread_local int64_t g_lock_waited_ms = 0;  // how long this thread's last lock_file_within waited
}  // namespace

int lock_errno() { return g_lock_err; }
int64_t lock_waited_ms() { return g_lock_waited_ms; }

namespace {
// Whether a failed lock attempt means another holder has the lock, as against a permanent failure (the file
// cannot be opened) that no wait will cure: only contention is retried.
#if defined(_WIN32)
bool lock_contended(int err) { return err == ERROR_LOCK_VIOLATION; }
#else
bool lock_contended(int err) { return err == EWOULDBLOCK || err == EAGAIN; }
#endif
}  // namespace

bool lock_failed_on_contention() { return lock_contended(g_lock_err); }

#if defined(_WIN32)
// --------------------------------------------------------------------------------------------- Windows

std::wstring to_wide(const std::string& utf8) {
    // -1 for the length so the terminator travels with the string; the result keeps its own instead. No
    // MB_ERR_INVALID_CHARS: bytes that are not valid UTF-8 become the replacement character, so the open that
    // follows them fails on the name rather than the conversion refusing it.
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
    if (n <= 0) return std::wstring();   // an empty string is the only one that converts to nothing
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, &w[0], n);
    w.pop_back();
    return w;
}

std::wstring to_wide_path(const std::string& utf8) {
    std::wstring w = to_wide(utf8);
    // MAX_PATH less the 12 characters a directory keeps for an 8.3 name: the longest path every plain call accepts.
    if (w.size() < MAX_PATH - 12 || w.rfind(L"\\\\?\\", 0) == 0 || w.rfind(L"\\\\.\\", 0) == 0) return w;
    // The prefixed form is taken literally: no `/` to `\` conversion and no `.` or `..` resolution, so the full
    // path is spelled out first.
    const DWORD n = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
    if (n == 0) return w;
    std::wstring full((size_t) n, L'\0');
    const DWORD got = GetFullPathNameW(w.c_str(), n, &full[0], nullptr);
    if (got == 0 || got >= n) return w;
    full.resize(got);
    if (full.rfind(L"\\\\", 0) == 0) return L"\\\\?\\UNC\\" + full.substr(2);   // \\server\share\...
    return L"\\\\?\\" + full;
}

std::string to_utf8(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return std::string();
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    s.pop_back();
    return s;
}

namespace {
constexpr int kFastFdCap = 8192;
std::atomic<uint64_t> overlapped_bits[kFastFdCap / 64]{};
std::mutex overlapped_mu;
std::unordered_set<int> overlapped_overflow;

// Reusable manual-reset event per thread for synchronous overlapped ReadFile calls; ReadFile resets it on each call.
struct ThreadEvent {
    HANDLE h = nullptr;
    ~ThreadEvent() {
        if (h != nullptr) CloseHandle(h);
    }
    HANDLE get() {
        if (h == nullptr) h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        return h;
    }
};
thread_local ThreadEvent tls_read_event;

bool is_overlapped_fd(int fd) {
    if (fd >= 0 && fd < kFastFdCap)
        return ((overlapped_bits[fd >> 6].load(std::memory_order_acquire) >> (fd & 63)) & 1ull) != 0;
    std::lock_guard<std::mutex> lock(overlapped_mu);
    return overlapped_overflow.count(fd) != 0;
}

/// The CRT owns the handle once it has a descriptor. Overlapped reads each use their own event and offset.
int read_descriptor(HANDLE h, bool overlapped = true) {
    if (h == INVALID_HANDLE_VALUE) return -1;
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
    if (fd < 0) { CloseHandle(h); return -1; }
    if (!overlapped) return fd;
    if (fd < kFastFdCap) {
        overlapped_bits[fd >> 6].fetch_or(1ull << (fd & 63), std::memory_order_release);
    } else {
        try {
            std::lock_guard<std::mutex> lock(overlapped_mu);
            overlapped_overflow.insert(fd);
        } catch (...) {
            _close(fd);
            throw;
        }
    }
    return fd;
}

/// This thread's handle for reading `fd`, valid until the read that asked for it is done. A handle opened without
/// FILE_FLAG_OVERLAPPED serializes the I/O issued through it, so threads reading through one shared descriptor would
/// take turns: each read opens the same file again and gets a file object of its own. The handle is not kept - a
/// caller that closed its descriptor has to have let go of the file, or nothing can replace it. Returns the shared
/// descriptor's handle when the file cannot be reopened (it still reads correctly, only in turn).
HANDLE read_handle(HANDLE cur) {
    if (cur == INVALID_HANDLE_VALUE) return INVALID_HANDLE_VALUE;
    const HANDLE own = ReOpenFile(cur, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
    return own == INVALID_HANDLE_VALUE ? cur : own;
}
}  // namespace

std::FILE* open_file_utf8(const std::string& path, const std::string& mode) {
    return _wfopen(to_wide_path(path).c_str(), to_wide(mode).c_str());
}

int open_fd_utf8(const std::string& path) {
    return read_descriptor(CreateFileW(to_wide_path(path).c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr));
}

int duplicate_fd(int fd) {
    if (fd < 0) return -1;
    const bool overlapped = is_overlapped_fd(fd);
    const HANDLE original = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    HANDLE copy = INVALID_HANDLE_VALUE;
    const HANDLE process = GetCurrentProcess();
    if (!DuplicateHandle(process, original, process, &copy, 0, FALSE, DUPLICATE_SAME_ACCESS)) return -1;
    return read_descriptor(copy, overlapped);
}

void close_fd(int fd) {
    if (fd < 0) return;
    if (fd < kFastFdCap) {
        overlapped_bits[fd >> 6].fetch_and(~(1ull << (fd & 63)), std::memory_order_release);
    } else {
        std::lock_guard<std::mutex> lock(overlapped_mu);
        overlapped_overflow.erase(fd);
    }
    _close(fd);
}

bool absolute_path(const std::string& path, std::string& out) {
    const std::wstring w = to_wide(path);
    if (w.empty()) return false;
    wchar_t real[4096];
    if (_wfullpath(real, w.c_str(), sizeof real / sizeof real[0] - 1) == nullptr) return false;
    out = to_utf8(real);
    return !out.empty();
}

int set_working_dir(const std::string& path) {
    return _wchdir(to_wide(path).c_str());
}

bool path_executable(const std::string& path) {
    // The mode asks only that the file exist: there is no executable bit to test here.
    return _waccess(to_wide_path(path).c_str(), 0) == 0;
}

std::string module_path() {
    wchar_t exe[4096];
    const DWORD cap = (DWORD) (sizeof exe / sizeof exe[0]) - 1;
    const DWORD n = GetModuleFileNameW(nullptr, exe, cap);
    if (n == 0 || n >= cap) return std::string();
    exe[n] = 0;
    return to_utf8(exe);
}

std::string temp_dir() {
    wchar_t dir[MAX_PATH];
    const DWORD cap = (DWORD) (sizeof dir / sizeof dir[0]);
    const DWORD n = GetTempPathW(cap, dir);
    if (n == 0 || n >= cap) return ".";
    std::string s = to_utf8(dir);
    // The OS names the directory with its own trailing separator; the engine joins its own. A bare drive root
    // keeps its separator: without it "C:" names a directory relative to the current one on that drive.
    while (s.size() > 3 && (s.back() == '\\' || s.back() == '/')) s.pop_back();
    return s.empty() ? std::string(".") : s;
}

int64_t pread(int fd, void* dst, size_t n, uint64_t off) {
    if (fd < 0) return -1;   // asking the CRT for a negative descriptor's handle stops the process here
    const bool overlapped = is_overlapped_fd(fd);
    const HANDLE shared = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    const HANDLE h = overlapped ? shared : read_handle(shared);
    if (h == INVALID_HANDLE_VALUE) return -1;
    const DWORD want = (DWORD) (n < (size_t) (1ull << 30) ? n : (size_t) (1ull << 30));
    OVERLAPPED ov{};
    ov.Offset = (DWORD) (off & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD) (off >> 32);
    if (overlapped) {
        ov.hEvent = tls_read_event.get();
        if (ov.hEvent == nullptr) return -1;
    }
    struct Close {
        HANDLE own;
        ~Close() {
            if (own != INVALID_HANDLE_VALUE) CloseHandle(own);
        }
    } close{h != shared ? h : INVALID_HANDLE_VALUE};
    DWORD got = 0;
    if (!ReadFile(h, dst, want, &got, &ov)) {
        const DWORD e = GetLastError();
        if (e == ERROR_IO_PENDING) {
            got = 0;
            if (!GetOverlappedResult(h, &ov, &got, TRUE) && GetLastError() != ERROR_HANDLE_EOF)
                return -1;
        } else if (e != ERROR_HANDLE_EOF) {
            return -1;
        }
    }
    return (int64_t) got;
}

bool file_size(const std::string& path, uint64_t& out) {
    // Both calls follow a symbolic link, as the opens do; file attributes describe the link itself.
    const std::filesystem::path p(to_wide_path(path));
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return false;   // file_size alone also answers for a directory
    const uint64_t bytes = std::filesystem::file_size(p, ec);
    if (ec) return false;
    out = bytes;
    return true;
}

int fseek64(std::FILE* f, int64_t off, int whence) {
    return _fseeki64(f, (long long) off, whence);
}

int file_fd(std::FILE* f) {
    return _fileno(f);
}

void advise_dontneed(int fd, uint64_t off, uint64_t bytes) {
    // Nothing to ask: the cache manager takes clean pages back on pressure by itself, and a handle takes no range
    // hint. Bytes read through a descriptor are cached unless the caller opted out of that cache.
    (void) fd; (void) off; (void) bytes;
}

int open_unbuffered(int fd) {
    if (fd < 0) return -1;
    const HANDLE original = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    return read_descriptor(ReOpenFile(original, GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED));
}

int open_unbuffered(const std::string& path) {
    return read_descriptor(CreateFileW(to_wide_path(path).c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr));
}

int open_write_utf8(const std::string& path) {
    return _wopen(to_wide_path(path).c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
}

int open_write_unbuffered(const std::string& path) {
    // As for reads: a caller that gets -1 writes through the file cache.
    (void) path;
    return -1;
}

bool pwrite_all(int fd, const void* src, uint64_t n, uint64_t off) {
    if (fd < 0) return false;
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return false;
    const uint8_t* p = (const uint8_t*) src;
    while (n > 0) {
        const DWORD want = (DWORD) (n < (1ull << 30) ? n : (1ull << 30));
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (off >> 32);
        DWORD put = 0;
        if (!WriteFile(h, p, want, &put, &ov)) {
            if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(h, &ov, &put, TRUE)) return false;
        }
        if (put == 0) return false;
        p += put;
        off += put;
        n -= put;
    }
    return true;
}

bool sync_fd(int fd) {
    if (fd < 0) return false;
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    return h != INVALID_HANDLE_VALUE && FlushFileBuffers(h) != 0;
}

namespace {
std::filesystem::path fs_path(const std::string& utf8) { return std::filesystem::path(to_wide_path(utf8)); }
std::string fs_name(const std::filesystem::path& p) { return to_utf8(p.filename().wstring().c_str()); }
}  // namespace

namespace {
bool lock_file_with(const std::string& path, FileLock& out, DWORD flags) {
    const HANDLE h = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ | GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { g_lock_err = (int) GetLastError(); return false; }
    OVERLAPPED ov{};
    if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | flags, 0, MAXDWORD, MAXDWORD, &ov)) {
        g_lock_err = (int) GetLastError();
        CloseHandle(h);
        return false;
    }
    out.handle = (intptr_t) h;
    return true;
}
}  // namespace

bool lock_file(const std::string& path, FileLock& out) {
    return lock_file_with(path, out, 0);
}

bool try_lock_file(const std::string& path, FileLock& out) {
    return lock_file_with(path, out, LOCKFILE_FAIL_IMMEDIATELY);
}

bool lock_file_within(const std::string& path, int64_t wait_ms, FileLock& out,
                      const std::function<void()>& progress) {
    const auto start = std::chrono::steady_clock::now();
    const auto finish = [&](bool ok) {
        g_lock_waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start).count();
        return ok;
    };
    if (try_lock_file(path, out)) return finish(true);
    if (!lock_contended(g_lock_err)) return finish(false);  // permanent: no wait will open it
    const auto until = start + std::chrono::milliseconds(wait_ms);
    int64_t poll_ms = 20;
    while (std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        if (progress) progress();
        if (try_lock_file(path, out)) return finish(true);
        if (!lock_contended(g_lock_err)) return finish(false);
        // jitter the next poll (15-25 ms, from the elapsed time): holders that let go on a timer do not
        // find every waiter arriving together
        poll_ms = 15 + std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start).count() % 11;
    }
    return finish(false);
}

void unlock_file(FileLock& lock) {
    if (lock.handle == -1) return;
    const HANDLE h = (HANDLE) lock.handle;
    OVERLAPPED ov{};
    UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
    CloseHandle(h);
    lock.handle = -1;
}

bool make_dirs(const std::string& path) {
    // the new directories take the parent's inherited access list
    std::error_code ec;
    std::filesystem::create_directories(fs_path(path), ec);
    return std::filesystem::is_directory(fs_path(path), ec);
}

#else
// ----------------------------------------------------------------------------------------------- POSIX

std::FILE* open_file_utf8(const std::string& path, const std::string& mode) {
    return std::fopen(path.c_str(), mode.c_str());
}

int open_fd_utf8(const std::string& path) {
    return ::open(path.c_str(), O_RDONLY);
}

int duplicate_fd(int fd) {
    return fd < 0 ? -1 : ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
}

void close_fd(int fd) {
    if (fd >= 0) ::close(fd);
}

bool absolute_path(const std::string& path, std::string& out) {
    // Spelled out against the working directory, with no link followed: the server resolves the config file's own
    // relative paths against this path's directory, so following the file's symlink would move that directory into a
    // cache's blob store (a Hugging Face snapshot's config.json is a link into `blobs/`).
    if (path.empty()) return false;
    std::error_code ec;
    // `.` and `..` fold as written, as _wfullpath does on Windows
    const std::filesystem::path full = std::filesystem::absolute(std::filesystem::path(path), ec).lexically_normal();
    if (ec) return false;
    out = full.string();
    if (out.size() > 1 && out.back() == '/') out.pop_back();   // "dir/." normalizes to "dir/"
    return !out.empty();
}

int set_working_dir(const std::string& path) {
    return ::chdir(path.c_str());
}

bool path_executable(const std::string& path) {
    return ::access(path.c_str(), X_OK) == 0;
}

std::string module_path() {
    char exe[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) return std::string();
    exe[n] = 0;
    return std::string(exe);
}

std::string temp_dir() {
    // $TMPDIR when it names an absolute path, as GetTempPathW follows TMP and TEMP on Windows; else /tmp
    const char* env = std::getenv("TMPDIR");
    std::string dir = env != nullptr && env[0] == '/' ? env : "/tmp";
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    return dir;
}

int64_t pread(int fd, void* dst, size_t n, uint64_t off) {
    return (int64_t) ::pread(fd, dst, n, (off_t) off);
}

bool file_size(const std::string& path, uint64_t& out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    out = (uint64_t) st.st_size;
    return true;
}

int fseek64(std::FILE* f, int64_t off, int whence) {
    return fseeko(f, (off_t) off, whence);
}

int file_fd(std::FILE* f) {
    return fileno(f);
}

void advise_dontneed(int fd, uint64_t off, uint64_t bytes) {
    // A hint, and its own failure is not the caller's problem: the pages it declines to release are reclaimed
    // under pressure. A `bytes` of 0 is the rest of the file, spelled the same way here.
    (void) posix_fadvise(fd, (off_t) off, (off_t) bytes, POSIX_FADV_DONTNEED);
}

int open_unbuffered(int fd) {
    if (fd < 0) return -1;
    // The descriptor's own path, reopened: /proc/self/fd names the file a descriptor stands for, so this is a second
    // handle on it with the unbuffered flag, and the first keeps its mapping and its cached reads.
    const std::string self = "/proc/self/fd/" + std::to_string(fd);
    return ::open(self.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
}

int open_unbuffered(const std::string& path) {
    // The same flag taken from the path directly. A file system that refuses it answers -1, and the caller reads the
    // bytes cached, which is the copy the flag exists to avoid.
    return ::open(path.c_str(), O_RDONLY | O_DIRECT);
}

int open_write_utf8(const std::string& path) {
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
}

int open_write_unbuffered(const std::string& path) {
    // A file system that refuses the flag answers -1, and the caller writes through the cache.
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
}

bool pwrite_all(int fd, const void* src, uint64_t n, uint64_t off) {
    const uint8_t* p = (const uint8_t*) src;
    while (n > 0) {
        const ssize_t put = ::pwrite(fd, p, (size_t) (n < (1ull << 30) ? n : (1ull << 30)), (off_t) off);
        if (put <= 0) {
            if (put < 0 && errno == EINTR) continue;
            return false;
        }
        p += put;
        off += (uint64_t) put;
        n -= (uint64_t) put;
    }
    return true;
}

bool sync_fd(int fd) {
    return ::fdatasync(fd) == 0;
}

namespace {
std::filesystem::path fs_path(const std::string& utf8) { return std::filesystem::path(utf8); }
std::string fs_name(const std::filesystem::path& p) { return p.filename().string(); }
}  // namespace

namespace {
bool lock_file_with(const std::string& path, FileLock& out, int flags) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) { g_lock_err = errno; return false; }
    // flock locks the open file description: a second open in the same process waits like another process does
    int r;
    do r = ::flock(fd, LOCK_EX | flags);
    while (r != 0 && errno == EINTR);
    if (r != 0) {
        g_lock_err = errno;
        ::close(fd);
        return false;
    }
    out.handle = fd;
    return true;
}
}  // namespace

bool lock_file(const std::string& path, FileLock& out) {
    return lock_file_with(path, out, 0);
}

bool try_lock_file(const std::string& path, FileLock& out) {
    return lock_file_with(path, out, LOCK_NB);
}

bool lock_file_within(const std::string& path, int64_t wait_ms, FileLock& out,
                      const std::function<void()>& progress) {
    const auto start = std::chrono::steady_clock::now();
    const auto finish = [&](bool ok) {
        g_lock_waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start).count();
        return ok;
    };
    if (try_lock_file(path, out)) return finish(true);
    if (!lock_contended(g_lock_err)) return finish(false);  // permanent: no wait will open it
    const auto until = start + std::chrono::milliseconds(wait_ms);
    int64_t poll_ms = 20;
    while (std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        if (progress) progress();
        if (try_lock_file(path, out)) return finish(true);
        if (!lock_contended(g_lock_err)) return finish(false);
        // jitter the next poll (15-25 ms, from the elapsed time): holders that let go on a timer do not
        // find every waiter arriving together
        poll_ms = 15 + std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start).count() % 11;
    }
    return finish(false);
}

void unlock_file(FileLock& lock) {
    if (lock.handle == -1) return;
    const int fd = (int) lock.handle;
    ::close(fd);
    lock.handle = -1;
}

bool make_dirs(const std::string& path) {
    // each missing directory is made owner-only; existing ones keep their mode
    std::error_code ec;
    std::filesystem::path cur;
    for (const auto& part : fs_path(path)) {
        cur /= part;
        if (std::filesystem::is_directory(cur, ec)) continue;
        if (::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST) return false;
    }
    return std::filesystem::is_directory(fs_path(path), ec);
}

#endif

OpenedFile::~OpenedFile() { close_fd(fd_); }

std::shared_ptr<const OpenedFile> OpenedFile::open(const std::string& path) {
    std::unique_ptr<OpenedFile> file(new OpenedFile);
#if defined(_WIN32)
    file->fd_ = open_fd_utf8(path);
    if (file->fd_ < 0) return {};
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(file->fd_));
    LARGE_INTEGER size{};
    if (GetFileType(h) != FILE_TYPE_DISK || !GetFileSizeEx(h, &size) || size.QuadPart < 0) return {};
    file->size_ = (uint64_t) size.QuadPart;
#else
    // Opening a FIFO must not block before fstat can refuse it.
    file->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (file->fd_ < 0) return {};
    struct stat st{};
    if (::fstat(file->fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        ::fcntl(file->fd_, F_SETFL, 0) < 0) return {};
    file->size_ = (uint64_t) st.st_size;
#endif
    return std::shared_ptr<const OpenedFile>(std::move(file));
}

bool list_files(const std::string& dir, std::vector<DirFile>& out) {
    out.clear();
    std::error_code ec;
    std::filesystem::directory_iterator it(fs_path(dir), ec), end;
    if (ec) return false;
    for (; it != end; it.increment(ec)) {
        if (ec) return false;
        std::error_code fe;
        if (!it->is_regular_file(fe) || fe) continue;
        DirFile f;
        f.name = fs_name(it->path());
        f.bytes = (uint64_t) it->file_size(fe);
        if (fe) continue;
        const auto t = it->last_write_time(fe);
        if (fe) continue;
        f.mtime = (int64_t) std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
        out.push_back(std::move(f));
    }
    return true;
}

bool rename_replace(const std::string& from, const std::string& to) {
    std::error_code ec;
    std::filesystem::rename(fs_path(from), fs_path(to), ec);
    return !ec;
}

bool remove_file(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove(fs_path(path), ec);
    return !std::filesystem::exists(fs_path(path), ec);
}

bool touch_file(const std::string& path) {
    std::error_code ec;
    std::filesystem::last_write_time(fs_path(path), std::filesystem::file_time_type::clock::now(), ec);
    return !ec;
}

int64_t file_time_now() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(
               std::filesystem::file_time_type::clock::now().time_since_epoch()).count();
}

uint64_t disk_free_bytes(const std::string& path) {
    std::error_code ec;
    const auto s = std::filesystem::space(fs_path(path), ec);
    return ec ? 0 : (uint64_t) s.available;
}

bool pread_all(int fd, void* dst, uint64_t n, uint64_t off) {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const int64_t got = pread(fd, p, (size_t) (n < (1ull << 30) ? n : (1ull << 30)), off);
        if (got <= 0) {
#if !defined(_WIN32)
            // A signal can interrupt a read before it has transferred anything; that one is restarted.
            if (got < 0 && errno == EINTR) continue;
#endif
            return false;
        }
        p += got;
        off += (uint64_t) got;
        n -= (uint64_t) got;
    }
    return true;
}

bool OpenedFile::identity(std::string& out) const {
#if defined(_WIN32)
    if (fd_ < 0) return false;
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd_));
    FILE_ID_INFO id{};
    FILE_BASIC_INFO times{};
    LARGE_INTEGER size{};
    if (!GetFileInformationByHandleEx(h, FileIdInfo, &id, sizeof id) ||
        !GetFileInformationByHandleEx(h, FileBasicInfo, &times, sizeof times) ||
        !GetFileSizeEx(h, &size)) return false;
    out.assign(reinterpret_cast<const char*>(id.FileId.Identifier), sizeof id.FileId.Identifier);
    out += ":" + std::to_string(id.VolumeSerialNumber) + ":" + std::to_string(size.QuadPart) + ":" +
           std::to_string(times.LastWriteTime.QuadPart) + ":" + std::to_string(times.ChangeTime.QuadPart);
    return true;
#else
    return file_identity(fd_, out);
#endif
}

bool file_identity(int fd, std::string& out) {
#if defined(_WIN32)
    (void) fd;
    (void) out;
    return false;  // no stable file identity on this platform yet: callers refuse what depended on it
#else
    struct stat st {};
    if (::fstat(fd, &st) != 0) return false;
    out = std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino) + ":" + std::to_string(st.st_size) + ":" +
          std::to_string(st.st_mtim.tv_sec) + ":" + std::to_string(st.st_mtim.tv_nsec) + ":" +
          std::to_string(st.st_ctim.tv_sec) + ":" + std::to_string(st.st_ctim.tv_nsec);
    return true;
#endif
}

std::string install_root() {
    std::string dir = module_path();
    for (int up = 0; up < 2; ++up) {   // the executable's name, then its directory
        const size_t cut = dir.find_last_of("/\\");
        if (cut == std::string::npos || cut == 0) return std::string();
        dir.resize(cut);
    }
    return dir;
}

}  // namespace basalt::platform
