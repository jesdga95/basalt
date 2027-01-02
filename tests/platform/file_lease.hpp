// tests/platform/file_lease.hpp - a write lease on a file, for tests of a read that hangs.
//
// While the lease is held, another open() of the file waits (Linux gives the holder a while to let go).  A test takes the
// lease, starts the read, sees it arrive (`wanted`) and decides when it may go on (`release`).  Where there are no leases
// (other systems, some file systems) `held` is false and the test skips; `opened` tells a file that could not be opened apart.
#pragma once

#include <filesystem>

#if defined(__linux__)
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace file_lease {

class Lease {
public:
#if defined(__linux__)
    explicit Lease(const std::filesystem::path& file) : old_(std::signal(SIGIO, SIG_IGN)) {   // a waiting open() signals the holder
        fd_ = ::open(file.c_str(), O_RDWR | O_CLOEXEC);
        held_ = fd_ >= 0 && ::fcntl(fd_, F_SETLEASE, F_WRLCK) == 0;
    }
    ~Lease() {
        release();
        if (fd_ >= 0) ::close(fd_);
        std::signal(SIGIO, old_);
    }
    bool opened() const { return fd_ >= 0; }
    /// Whether an open() of the file waits for the lease now.
    bool wanted() const { return held_ && ::fcntl(fd_, F_GETLEASE) != F_WRLCK; }
    void release() {
        if (held_) ::fcntl(fd_, F_SETLEASE, F_UNLCK);
        held_ = false;
    }
#else
    explicit Lease(const std::filesystem::path&) {}
    bool opened() const { return true; }
    bool wanted() const { return false; }
    void release() {}
#endif
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    bool held() const { return held_; }

private:
    bool held_ = false;
#if defined(__linux__)
    int fd_ = -1;
    void (*old_)(int) = SIG_DFL;
#endif
};

}   // namespace file_lease
