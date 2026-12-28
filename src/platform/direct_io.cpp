// Strict unbuffered positional I/O for the cold KV store.
// Inspired by HorizonKV (HKV) v0.5.4 by Ash Hart (MIT License).

#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if defined(_WIN32)
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include "basalt/platform/win.hpp"
#include <winioctl.h>
#else
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include "basalt/platform/direct_io.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::platform {
namespace {

constexpr uint64_t kMinSector = 4096;

bool pointer_aligned(const void* p, uint64_t alignment) noexcept {
    return p != nullptr && alignment != 0 && (reinterpret_cast<uintptr_t>(p) % alignment) == 0;
}

#if defined(_WIN32)
std::string format_win_error(DWORD code) {
    char buf[1024];
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, buf,
                                   static_cast<DWORD>(sizeof buf), nullptr);
    std::string text(buf, n);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '.'))
        text.pop_back();
    return "Win32 error " + std::to_string(static_cast<unsigned long>(code)) + (text.empty() ? "" : ": " + text);
}
#else
std::string posix_error_text(int e) {
    return "errno " + std::to_string(e) + ": " + std::strerror(e);
}
#endif

#if defined(_WIN32)
std::wstring widen_utf8(const std::string& s) {
    if (s.empty()) return {};
    const int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (need > 0) {
        std::wstring w(static_cast<size_t>(need), L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), w.data(), need);
        return w;
    }
    const int fallback = MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (fallback <= 0) return {};
    std::wstring w(static_cast<size_t>(fallback), L'\0');
    MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), w.data(), fallback);
    return w;
}

std::filesystem::path path_from_utf8(const std::string& s) { return std::filesystem::path(widen_utf8(s)); }
#else
std::filesystem::path path_from_utf8(const std::string& s) { return std::filesystem::path(s); }
#endif

bool ensure_parent_directory(const std::string& utf8_path, std::string& err) {
    const std::filesystem::path p = path_from_utf8(utf8_path);
    if (!p.has_parent_path()) return true;
    std::error_code ec;
    const std::filesystem::path parent = p.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            err = "cannot create NVMe parent directory '" + parent.string() + "': " + ec.message();
            return false;
        }
    }
    return true;
}

#if defined(_WIN32)
// Query the mounted volume's logical and physical sector sizes. Direct I/O
// needs at least the physical sector alignment; this implementation uses
// max(4096, logical, physical). Falls back to GetDiskFreeSpace only if the
// storage-property ioctl is unavailable.
uint32_t query_sector_size_windows(const std::string& utf8_path, std::string& err) {
    const std::filesystem::path p = path_from_utf8(utf8_path);
    wchar_t root[1024] = {};
    std::wstring volume_root;
    if (GetVolumePathNameW(p.c_str(), root, static_cast<DWORD>(std::size(root)))) {
        volume_root = root;
    } else {
        volume_root = p.root_path().wstring();
    }
    if (volume_root.empty()) {
        err = "cannot determine volume root for '" + utf8_path + "'";
        return 0;
    }
    uint32_t logical = 0;
    uint32_t physical = 0;
    bool got = false;
    HANDLE hv = CreateFileW(volume_root.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (hv == INVALID_HANDLE_VALUE) {
        hv = CreateFileW(volume_root.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_EXISTING, 0, nullptr);
    }
    if (hv != INVALID_HANDLE_VALUE) {
        STORAGE_PROPERTY_QUERY query{};
        query.PropertyId = StorageAccessAlignmentProperty;
        query.QueryType = PropertyStandardQuery;
        STORAGE_ACCESS_ALIGNMENT_DESCRIPTOR align{};
        DWORD returned = 0;
        if (DeviceIoControl(hv, IOCTL_STORAGE_QUERY_PROPERTY, &query, static_cast<DWORD>(sizeof query), &align,
                            static_cast<DWORD>(sizeof align), &returned, nullptr) &&
            returned >= static_cast<DWORD>(sizeof align) && align.BytesPerLogicalSector > 0 &&
            align.BytesPerPhysicalSector > 0) {
            logical = align.BytesPerLogicalSector;
            physical = align.BytesPerPhysicalSector;
            got = true;
        }
        CloseHandle(hv);
    }
    if (!got) {
        DWORD sectors_per_cluster = 0;
        DWORD bytes_per_sector = 0;
        DWORD free_clusters = 0;
        DWORD total_clusters = 0;
        if (GetDiskFreeSpaceW(volume_root.c_str(), &sectors_per_cluster, &bytes_per_sector, &free_clusters,
                              &total_clusters) &&
            bytes_per_sector > 0) {
            logical = bytes_per_sector;
            physical = bytes_per_sector;
            got = true;
        }
    }
    if (!got) {
        err = "cannot query NVMe volume sector size (" + format_win_error(GetLastError()) + ")";
        return 0;
    }
    const uint64_t chosen = std::max<uint64_t>({kMinSector, logical, physical});
    if (chosen > std::numeric_limits<uint32_t>::max()) {
        err = "volume sector alignment is too large";
        return 0;
    }
    return static_cast<uint32_t>(chosen);
}
#endif

}  // namespace

// Windows completes overlapped requests through a thread-local event.
// POSIX uses positional I/O on a direct file descriptor.
struct DirectIoFile::Impl {
    ~Impl() { workers_.clear(); close_file(); }

    bool open_file(const std::string& path, uint32_t sector_size, std::string& err) {
        workers_.clear();
        close_file();
        err.clear();
        if (path.empty()) {
            err = "empty NVMe path";
            return false;
        }
        if (!ensure_parent_directory(path, err)) return false;
#if defined(_WIN32)
        const std::filesystem::path p = path_from_utf8(path);
        HANDLE h = CreateFileW(p.c_str(), GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "cannot create direct-I/O file '" + path + "' (" + format_win_error(GetLastError()) + ")";
            return false;
        }
        h_ = h;
        sector_ = sector_size;
        size_ = 0;
        direct_ = true;
        return true;
#else
        int flags = O_RDWR | O_CREAT | O_TRUNC;
#if defined(O_DIRECT)
        flags |= O_DIRECT;
#elif !defined(F_NOCACHE)
        err = "this platform does not expose a direct-I/O file API";
        return false;
#endif
        int fd = ::open(path.c_str(), flags, 0644);
        if (fd < 0) {
            err = "cannot create direct-I/O file '" + path + "' (" + posix_error_text(errno) + ")";
            return false;
        }
#if !defined(O_DIRECT) && defined(F_NOCACHE)
        if (::fcntl(fd, F_NOCACHE, 1) == -1) {
            const int error = errno;
            ::close(fd);
            err = "cannot enable F_NOCACHE for '" + path + "' (" + posix_error_text(error) + ")";
            return false;
        }
#endif
        fd_ = fd;
        sector_ = sector_size;
        size_ = 0;
        direct_ = true;
        return true;
#endif
    }

    void close_file() noexcept {
#if defined(_WIN32)
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        direct_ = false;
        size_ = 0;
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return h_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }
    bool bypasses_os_cache() const noexcept { return is_open() && direct_; }
    uint64_t size() const noexcept { return size_; }

    // Extend the file high-water mark (used before writing a fresh extent).
    // Fails cleanly; the caller will not use the extent on failure.
    bool grow_to(uint64_t new_size, std::string& err) {
        if (!is_open()) {
            err = "NVMe file is not open";
            return false;
        }
        if (new_size <= size_) return true;
        if (new_size % sector_ != 0) {
            err = "NVMe grow size is not sector aligned";
            return false;
        }
#if defined(_WIN32)
        FILE_END_OF_FILE_INFO info{};
        info.EndOfFile.QuadPart = static_cast<LONGLONG>(new_size);
        if (!SetFileInformationByHandle(h_, FileEndOfFileInfo, &info, static_cast<DWORD>(sizeof info))) {
            err = "extending NVMe file failed (" + format_win_error(GetLastError()) + ")";
            return false;
        }
#else
        if (::ftruncate(fd_, static_cast<off_t>(new_size)) != 0) {
            err = "ftruncate NVMe file failed (" + posix_error_text(errno) + ")";
            return false;
        }
#endif
        size_ = new_size;
        return true;
    }

    bool write_exact_at(uint64_t offset, const void* buffer, uint64_t length, std::string& err) {
        return transfer(true, offset, const_cast<void*>(buffer), length, err);
    }
    bool read_exact_at(uint64_t offset, void* buffer, uint64_t length, std::string& err) {
        return transfer(false, offset, buffer, length, err);
    }
    bool batch(bool write, std::span<Io> requests, std::string& err) {
        if (requests.empty()) return true;
        if (requests.size() == 1) {
            auto& io = requests.front();
            return transfer(write, io.offset, io.buffer, io.bytes, err);
        }
        std::unique_lock lock(io_mu_);
        if (workers_.empty())
            for (unsigned i = 0; i < 4; ++i) workers_.emplace_back([this](std::stop_token stop) { worker(stop); });
        writing_ = write;
        pending_ = requests;
        next_ = 0;
        remaining_ = requests.size();
        ready_.notify_all();
        done_.wait(lock, [&] { return remaining_ == 0; });
        pending_ = {};
        for (auto& io : requests) {
            if (io.error.empty()) continue;
            err = std::move(io.error);
            return false;
        }
        return true;
    }

private:
    void worker(std::stop_token stop) {
        std::unique_lock lock(io_mu_);
        while (ready_.wait(lock, stop, [&] { return next_ < pending_.size(); })) {
            auto& io = pending_[next_++];
            const bool write = writing_;
            lock.unlock();
            try {
                (void) transfer(write, io.offset, io.buffer, io.bytes, io.error);
            } catch (const std::exception& e) {
                io.error = e.what();
            }
            lock.lock();
            if (--remaining_ == 0) done_.notify_one();
        }
    }

    std::mutex io_mu_;
    std::condition_variable_any ready_;
    std::condition_variable done_;
    std::span<Io> pending_;
    size_t next_ = 0;
    size_t remaining_ = 0;
    bool writing_ = false;
    std::vector<std::jthread> workers_;
    bool transfer(bool is_write, uint64_t offset, void* buffer, uint64_t length, std::string& err) {
        err.clear();
        if (!is_open()) {
            err = "NVMe file is not open";
            return false;
        }
        if (length == 0) return true;
        if (offset % sector_ != 0 || length % sector_ != 0 || !pointer_aligned(buffer, sector_)) {
            err = std::string("unaligned direct I/O ") + (is_write ? "write" : "read") + " (offset=" +
                  std::to_string(offset) + ", length=" + std::to_string(length) + ", alignment=" +
                  std::to_string(sector_) + ")";
            return false;
        }
        uint8_t* p = static_cast<uint8_t*>(buffer);
        uint64_t off = offset;
        uint64_t left = length;
#if defined(_WIN32)
        struct Event {
            HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ~Event() { if (handle) CloseHandle(handle); }
        };
        thread_local Event event;
        if (!event.handle) { err = "cannot create an overlapped I/O event"; return false; }
        if (off > static_cast<uint64_t>(std::numeric_limits<LONGLONG>::max()) - length) {
            err = "NVMe offset out of range";
            return false;
        }
        while (left > 0) {
            const DWORD want = static_cast<DWORD>(std::min<uint64_t>(left, 1ull << 30));
            if (ResetEvent(event.handle) == 0) {
                err = "ResetEvent failed (" + format_win_error(GetLastError()) + ")";
                return false;
            }
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            ov.hEvent = event.handle;
            DWORD got = 0;
            const BOOL immediate =
                is_write ? WriteFile(h_, p, want, &got, &ov) : ReadFile(h_, p, want, &got, &ov);
            if (immediate != 0) {
                // For an overlapped handle the documented completion path is
                // GetOverlappedResult; an immediate completion is already signaled.
                if (GetOverlappedResult(h_, &ov, &got, FALSE) == 0) {
                    const DWORD ge = GetLastError();
                    if (!is_write && (ge == ERROR_HANDLE_EOF || ge == ERROR_BROKEN_PIPE)) {
                        err = "NVMe short read / EOF at offset " + std::to_string(off) + " (" +
                              format_win_error(ge) + ")";
                    } else {
                        err = std::string(is_write ? "NVMe write" : "NVMe read") + " failed at offset " +
                              std::to_string(off) + " (" + format_win_error(ge) + ")";
                    }
                    return false;
                }
            } else {
                const DWORD e = GetLastError();
                if (e != ERROR_IO_PENDING) {
                    if (!is_write && (e == ERROR_HANDLE_EOF || e == ERROR_BROKEN_PIPE)) {
                        err = "NVMe short read / EOF at offset " + std::to_string(off) + " (" +
                              format_win_error(e) + ")";
                    } else {
                        err = std::string(is_write ? "NVMe write" : "NVMe read") + " failed at offset " +
                              std::to_string(off) + " (" + format_win_error(e) + ")";
                    }
                    return false;
                }
                const DWORD wait = WaitForSingleObject(event.handle, INFINITE);
                if (wait != WAIT_OBJECT_0) {
                    const DWORD we = GetLastError();
                    // Reap the request before returning so no late completion can
                    // write into the caller's buffer after this function exits.
                    CancelIoEx(h_, &ov);
                    DWORD ignored = 0;
                    GetOverlappedResult(h_, &ov, &ignored, TRUE);
                    err = "waiting for NVMe I/O failed (" + format_win_error(we) + ")";
                    return false;
                }
                if (GetOverlappedResult(h_, &ov, &got, FALSE) == 0) {
                    const DWORD ge = GetLastError();
                    if (!is_write && (ge == ERROR_HANDLE_EOF || ge == ERROR_BROKEN_PIPE)) {
                        err = "NVMe short read / EOF at offset " + std::to_string(off) + " (" +
                              format_win_error(ge) + ")";
                    } else {
                        err = std::string(is_write ? "NVMe write" : "NVMe read") + " failed at offset " +
                              std::to_string(off) + " (" + format_win_error(ge) + ")";
                    }
                    return false;
                }
            }
            if (is_write) {
                if (got == 0) {
                    err = "NVMe zero-byte write at offset " + std::to_string(off);
                    return false;
                }
                if (got > want || got % sector_ != 0) {
                    err = "NVMe partial write is not sector aligned (got=" + std::to_string(got) + ")";
                    return false;
                }
            } else {
                if (got != want) {
                    err = "NVMe short read / EOF at offset " + std::to_string(off) + " (wanted " +
                          std::to_string(want) + ", got " + std::to_string(got) + ")";
                    return false;
                }
            }
            p += got;
            off += got;
            left -= got;
        }
        return true;
#else
        if (off > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - length) {
            err = "NVMe offset out of range for off_t";
            return false;
        }
        while (left > 0) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(left, 1ull << 30));
            ssize_t got = 0;
            do {
                got = is_write ? ::pwrite(fd_, p, want, static_cast<off_t>(off))
                               : ::pread(fd_, p, want, static_cast<off_t>(off));
            } while (got < 0 && errno == EINTR);
            if (got < 0) {
                err = std::string("direct I/O ") + (is_write ? "write" : "read") + " failed at offset " +
                      std::to_string(off) + " (" + posix_error_text(errno) + ")";
                return false;
            }
            if (got == 0) {
                err = std::string("direct I/O ") + (is_write ? "zero-byte write" : "short read / EOF") +
                      " at offset " + std::to_string(off);
                return false;
            }
            if (static_cast<size_t>(got) != want) {
                if (is_write) {
                    err = "direct I/O partial write at offset " + std::to_string(off);
                } else {
                    err = "direct I/O short read / EOF at offset " + std::to_string(off) + " (wanted " +
                          std::to_string(want) + ", got " + std::to_string(got) + ")";
                }
                return false;
            }
            p += got;
            off += static_cast<uint64_t>(got);
            left -= static_cast<uint64_t>(got);
        }
        return true;
#endif
    }

#if defined(_WIN32)
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    uint32_t sector_ = 4096;
    uint64_t size_ = 0;
    bool direct_ = false;
};

DirectIoFile::DirectIoFile() = default;
DirectIoFile::~DirectIoFile() = default;

uint32_t DirectIoFile::alignment_for(const std::string& path, std::string& err) {
    if (!ensure_parent_directory(path, err)) return 0;
#if defined(_WIN32)
    return query_sector_size_windows(path, err);
#else
    return 4096;
#endif
}

bool DirectIoFile::open_file(const std::string& path, uint32_t sector_size, std::string& err) {
    impl_ = std::make_unique<Impl>();
    return impl_->open_file(path, sector_size, err);
}

void DirectIoFile::close_file() noexcept { impl_.reset(); }
bool DirectIoFile::is_open() const noexcept { return impl_ && impl_->is_open(); }
bool DirectIoFile::bypasses_os_cache() const noexcept { return impl_ && impl_->bypasses_os_cache(); }
uint64_t DirectIoFile::size() const noexcept { return impl_ ? impl_->size() : 0; }

bool DirectIoFile::grow_to(uint64_t bytes, std::string& err) { return impl_->grow_to(bytes, err); }

bool DirectIoFile::write_exact_at(uint64_t offset, const void* buffer, uint64_t bytes, std::string& err) {
    return impl_->write_exact_at(offset, buffer, bytes, err);
}

bool DirectIoFile::read_exact_at(uint64_t offset, void* buffer, uint64_t bytes, std::string& err) {
    return impl_->read_exact_at(offset, buffer, bytes, err);
}

bool DirectIoFile::batch(bool write, std::span<Io> requests, std::string& err) {
    return impl_->batch(write, requests, err);
}

void* DirectIoFile::alloc_aligned(std::size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    constexpr std::size_t alignment = 65536;
    const std::size_t rounded = ((bytes + alignment - 1) / alignment) * alignment;
    if (rounded < bytes) return nullptr;
    if (posix_memalign(&p, alignment, rounded) != 0) return nullptr;
    return p;
#endif
}

void DirectIoFile::free_aligned(void* p) noexcept {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

}  // namespace basalt::platform
