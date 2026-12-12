// src/core/ram_table.cpp - see include/basalt/core/ram_table.hpp.
#include "basalt/core/ram_table.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace basalt::core {
namespace {

constexpr uint64_t kSharedMagic = 0x425352545441424Cull;  // "BSRTTABL"
constexpr uint32_t kSharedVersion = 1;
constexpr uint32_t kStateLoading = 1;
constexpr uint32_t kStateReady = 2;
constexpr uint32_t kStateFailed = 3;

#if defined(_WIN32)
constexpr uint64_t kSharedHeaderBytes = 64ull << 10;  // MapViewOfFile allocation granularity
#else
constexpr uint64_t kSharedHeaderBytes = 2ull << 20;   // 2 MiB so data_ stays 2 MiB-aligned for THP
#endif

struct SharedHeader {
    uint64_t magic;
    std::atomic<uint32_t> state;
    uint32_t version;
    uint64_t owner_pid;
    uint64_t file_size;
    uint64_t offset;
    uint64_t bytes;
};

static_assert(sizeof(SharedHeader) <= 4096);

// Backs every page of a fresh region: one write per 4 KiB, on a few threads.  The memory is then taken, whatever
// reads the free RAM next.
void back_pages(uint8_t* p, uint64_t bytes) {
    constexpr uint64_t kPage = 4096, kSlice = 64ull << 20;
    const uint64_t slices = (bytes + kSlice - 1) / kSlice;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n = (unsigned) std::min<uint64_t>({8, slices, hw > 0 ? hw : 1});
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < n; ++t)
        pool.emplace_back([=] {
            for (uint64_t s = t; s < slices; s += n) {
                const uint64_t end = std::min(bytes, (s + 1) * kSlice);
                for (uint64_t off = s * kSlice; off < end; off += kPage) p[off] = 0;
            }
        });
    for (std::thread& t : pool) t.join();
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string canonical_or_raw(const std::string& path) {
    std::error_code ec;
    const auto p = std::filesystem::weakly_canonical(path, ec);
    return ec ? path : p.string();
}

std::string shared_key(const std::string& group, const std::string& path, uint64_t fsize, uint64_t offset,
                       uint64_t bytes) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    const std::string canon = canonical_or_raw(path);
    mix(group.data(), group.size());
    const uint8_t sep = 0xff;
    mix(&sep, 1);
    mix(canon.data(), canon.size());
    mix(&fsize, sizeof(fsize));
    mix(&offset, sizeof(offset));
    mix(&bytes, sizeof(bytes));
    char buf[32];
    std::snprintf(buf, sizeof(buf), "basalt_rt_%016llx", (unsigned long long) h);
    return buf;
}

std::string env_share_group() {
    const char* v = std::getenv("BASALT_RAM_TABLE_SHARE");
    return (v && *v) ? std::string(v) : std::string();
}

bool owner_alive(uint64_t pid) {
    if (pid == 0) return false;
#if defined(_WIN32)
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, (DWORD) pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;
    const DWORD w = WaitForSingleObject(h, 0);
    CloseHandle(h);
    return w == WAIT_TIMEOUT;
#else
    if ((pid_t) pid == getpid()) return true;
    return kill((pid_t) pid, 0) == 0 || errno != ESRCH;
#endif
}

bool wait_for_ready(SharedHeader* hdr, const char* part) {
    const auto t0 = std::chrono::steady_clock::now();
    int checks = 0;
    while (true) {
        const uint32_t s = hdr->state.load(std::memory_order_acquire);
        if (s == kStateReady) return true;
        if (s == kStateFailed) return false;
        if (++checks % 10 == 0) {
            if (!owner_alive(hdr->owner_pid)) {
                basalt::log::warn("basalt", "%s shared RAM owner (pid %llu) exited before load completed",
                                  part, (unsigned long long) hdr->owner_pid);
                return false;
            }
            if (seconds_since(t0) > 600.0) {
                basalt::log::warn("basalt", "%s timed out waiting for shared RAM owner", part);
                return false;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

#if !defined(_WIN32)
int create_memfd(const char* name) {
#if defined(__linux__)
#ifdef SYS_memfd_create
    return (int) syscall(SYS_memfd_create, name, (unsigned) 0x0001u /* MFD_CLOEXEC */);
#else
    (void) name;
    errno = ENOSYS;
    return -1;
#endif
#else
    (void) name;
    errno = ENOSYS;
    return -1;
#endif
}

socklen_t make_abstract_addr(const std::string& key, sockaddr_un& addr) {
    std::memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    const size_t n = std::min(key.size(), sizeof(addr.sun_path) - 2);
    addr.sun_path[0] = '\0';
    std::memcpy(addr.sun_path + 1, key.data(), n);
    return (socklen_t) (offsetof(sockaddr_un, sun_path) + 1 + n);
}

bool send_fd(int sock, int fd) {
    char tag = 'M';
    iovec iov{&tag, 1};
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));
    return sendmsg(sock, &msg, MSG_NOSIGNAL) == 1;
}

int recv_fd(int sock) {
    char tag = 0;
    iovec iov{&tag, 1};
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    const ssize_t n = recvmsg(sock, &msg, 0);
    if (n <= 0) return -1;
    for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
            cmsg->cmsg_len >= CMSG_LEN(sizeof(int))) {
            int fd = -1;
            std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
            return fd;
        }
    }
    return -1;
}
#endif

}  // namespace

struct RamTable::SharedImpl {
    void* map_base = nullptr;
    uint64_t map_bytes = 0;
    SharedHeader* hdr = nullptr;
    bool is_owner = false;
#if defined(_WIN32)
    HANDLE mapping = nullptr;
#else
    int memfd = -1;
    int listen_fd = -1;
    int wake_pipe[2] = {-1, -1};
    std::thread server_thread;
#endif

    ~SharedImpl() { cleanup(); }

    void cleanup() {
        if (is_owner && hdr != nullptr) {
            uint32_t expected = kStateLoading;
            hdr->state.compare_exchange_strong(expected, kStateFailed, std::memory_order_release);
        }
#if defined(_WIN32)
        if (map_base != nullptr) {
            UnmapViewOfFile(map_base);
            map_base = nullptr;
        }
        if (mapping != nullptr) {
            CloseHandle(mapping);
            mapping = nullptr;
        }
#else
        if (wake_pipe[1] >= 0) {
            const char b = 1;
            if (write(wake_pipe[1], &b, 1) < 0) {}
        }
        if (server_thread.joinable()) server_thread.join();
        if (listen_fd >= 0) { ::close(listen_fd); listen_fd = -1; }
        if (wake_pipe[0] >= 0) { ::close(wake_pipe[0]); wake_pipe[0] = -1; }
        if (wake_pipe[1] >= 0) { ::close(wake_pipe[1]); wake_pipe[1] = -1; }
        if (map_base != nullptr) {
            munmap(map_base, (size_t) map_bytes);
            map_base = nullptr;
        }
        if (memfd >= 0) { ::close(memfd); memfd = -1; }
#endif
        hdr = nullptr;
        map_bytes = 0;
        is_owner = false;
    }
};

RamTable::RamTable() = default;
RamTable::~RamTable() { close(); }

bool RamTable::open(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                    std::string& err) {
    return open_shared(path, offset, bytes, part, plan, env_share_group(), err);
}

bool RamTable::open_shared(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                           const std::string& share_group, std::string& err) {
    close();
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize)) {
        err = std::string("the ") + part + ": cannot stat " + path;
        return false;
    }
    if (offset > fsize || bytes > fsize - offset) {
        err = std::string("the ") + part + " extends past the end of " + path;
        return false;
    }
    if (bytes == 0) return true;

    const auto t0 = std::chrono::steady_clock::now();
    const double gib = (double) bytes / (double) (1ull << 30);

    // Try shared RAM backing when a share group is active (e.g. gpu-mode pool replicas).
    if (!share_group.empty()) {
        const std::string key = shared_key(share_group, path, fsize, offset, bytes);
        const uint64_t total_bytes = kSharedHeaderBytes + bytes;
        auto sh = std::make_unique<SharedImpl>();

#if defined(_WIN32)
        const std::wstring wname = L"Local\\" + std::wstring(key.begin(), key.end());
        const DWORD hi = (DWORD) (total_bytes >> 32);
        const DWORD lo = (DWORD) (total_bytes & 0xffffffffu);
        HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, hi, lo, wname.c_str());
        if (h != nullptr) {
            const bool existed = (GetLastError() == ERROR_ALREADY_EXISTS);
            void* base = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T) total_bytes);
            if (base != nullptr) {
                sh->mapping = h;
                sh->map_base = base;
                sh->map_bytes = total_bytes;
                sh->hdr = static_cast<SharedHeader*>(base);
                sh->is_owner = !existed;
            } else {
                CloseHandle(h);
            }
        }
#else
        int sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (sock >= 0) {
            sockaddr_un addr{};
            const socklen_t alen = make_abstract_addr(key, addr);
            if (bind(sock, reinterpret_cast<sockaddr*>(&addr), alen) == 0) {
                // We are the owner replica: allocate kernel-backed memfd (does not use /dev/shm).
                int mfd = create_memfd("basalt-ram-table");
                if (mfd >= 0 && ftruncate(mfd, (off_t) total_bytes) == 0) {
                    void* base = mmap(nullptr, (size_t) total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
                    if (base != MAP_FAILED && listen(sock, 16) == 0 && pipe(sh->wake_pipe) == 0) {
                        fcntl(sh->wake_pipe[0], F_SETFD, FD_CLOEXEC);
                        fcntl(sh->wake_pipe[1], F_SETFD, FD_CLOEXEC);
                        sh->memfd = mfd;
                        sh->listen_fd = sock;
                        sh->map_base = base;
                        sh->map_bytes = total_bytes;
                        sh->hdr = static_cast<SharedHeader*>(base);
                        sh->is_owner = true;
                        mfd = -1;
                        sock = -1;
                    } else if (base != MAP_FAILED) {
                        munmap(base, (size_t) total_bytes);
                    }
                }
                if (mfd >= 0) ::close(mfd);
            } else if (errno == EADDRINUSE) {
                // Another replica owns this key: connect and receive its memfd via SCM_RIGHTS.
                bool connected = false;
                for (int attempt = 0; attempt < 50; ++attempt) {
                    if (connect(sock, reinterpret_cast<sockaddr*>(&addr), alen) == 0) {
                        connected = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
                if (connected) {
                    int mfd = recv_fd(sock);
                    if (mfd >= 0) {
                        void* base = mmap(nullptr, (size_t) total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
                        if (base != MAP_FAILED) {
                            sh->memfd = mfd;
                            sh->map_base = base;
                            sh->map_bytes = total_bytes;
                            sh->hdr = static_cast<SharedHeader*>(base);
                            sh->is_owner = false;
                            mfd = -1;
                        }
                        if (mfd >= 0) ::close(mfd);
                    }
                }
            }
            if (sock >= 0) ::close(sock);
        }
#endif

        if (sh->map_base != nullptr && sh->is_owner) {
            sh->hdr->magic = kSharedMagic;
            sh->hdr->version = kSharedVersion;
#if defined(_WIN32)
            sh->hdr->owner_pid = (uint64_t) GetCurrentProcessId();
#else
            sh->hdr->owner_pid = (uint64_t) getpid();
#endif
            sh->hdr->file_size = fsize;
            sh->hdr->offset = offset;
            sh->hdr->bytes = bytes;
            sh->hdr->state.store(kStateLoading, std::memory_order_release);

#if !defined(_WIN32)
            const int lfd = sh->listen_fd;
            const int wfd = sh->wake_pipe[0];
            const int mfd = sh->memfd;
            sh->server_thread = std::thread([lfd, wfd, mfd] {
                pollfd pfds[2] = {{lfd, POLLIN, 0}, {wfd, POLLIN, 0}};
                while (true) {
                    const int r = poll(pfds, 2, -1);
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) break;
                    if (pfds[0].revents & POLLIN) {
                        const int cfd = accept(lfd, nullptr, nullptr);
                        if (cfd >= 0) {
                            (void) send_fd(cfd, mfd);
                            ::close(cfd);
                        }
                    }
                }
            });
#endif

            data_ = static_cast<uint8_t*>(sh->map_base) + kSharedHeaderBytes;
            bytes_ = bytes;
            back_pages(data_, bytes);
            platform::advise_hugepages(data_, bytes);
            if (platform::hugepage_hint_withheld()) {
                (void) platform::collapse_hugepages(data_, bytes);
            }
            std::string held_how;
            held_ = hold_ram(data_, bytes, held_how);
            if (held_) hold_bytes_ = bytes;
            else
                basalt::log::warn("basalt", "%s not held in RAM (%s); its pages stay resident but can be paged out",
                                  part, held_how.c_str());

            SharedHeader* hdr = sh->hdr;
            shared_ = std::move(sh);
            attached_ = false;

            LoadItem it;
            it.file = plan.file(path);
            it.off = offset;
            it.bytes = bytes;
            it.host = data_;
            it.part = part;
            plan.add(it);
            plan.after_reads([hdr](std::string&) {
                hdr->state.store(kStateReady, std::memory_order_release);
                return true;
            });
            basalt::log::info("basalt", "%s %.2f GiB: shared RAM created in %.1f s (%s), read in the start's pass",
                              part, gib, seconds_since(t0), held_ ? held_how.c_str() : "not held");
            return true;
        }

        if (sh->map_base != nullptr && !sh->is_owner) {
            const bool hdr_ok = (sh->hdr->magic == kSharedMagic && sh->hdr->version == kSharedVersion &&
                                 sh->hdr->file_size == fsize && sh->hdr->offset == offset && sh->hdr->bytes == bytes);
            if (hdr_ok && wait_for_ready(sh->hdr, part)) {
                data_ = static_cast<uint8_t*>(sh->map_base) + kSharedHeaderBytes;
                bytes_ = bytes;
                std::string held_how;
                held_ = hold_ram(data_, bytes, held_how);
                if (held_) hold_bytes_ = bytes;
                shared_ = std::move(sh);
                attached_ = true;
                basalt::log::info("basalt", "%s %.2f GiB: attached to shared RAM in %.1f s (%s), skipping duplicate read",
                                  part, gib, seconds_since(t0), held_ ? held_how.c_str() : "shared resident");
                return true;
            }
            basalt::log::warn("basalt", "%s shared RAM attach failed; falling back to private RAM", part);
            sh->cleanup();
        }
    }

    // Default private anonymous RAM path.
    platform::RegionBacking backing = platform::RegionBacking::NormalPages;
    std::string note;
    void* p = platform::alloc_region(bytes, backing, note, "", 0, mapping_base_, mapping_bytes_);
    if (p == nullptr) {
        err = std::string("the ") + part + " needs " + std::to_string((bytes + (1ull << 20) - 1) >> 20) +
              " MiB of RAM, which the system did not give (" + note + ")";
        return false;
    }
    data_ = static_cast<uint8_t*>(p);
    bytes_ = bytes;
    back_pages(data_, bytes);
    std::string held_how = "huge pages the OS never pages out";
    if (backing == platform::RegionBacking::LargePages) {
        held_ = true;
    } else {
        const uint64_t span = mapping_bytes_ ? mapping_bytes_ : bytes;
        // Pages backed as base pages (the kernel's defrag policy would have stalled the faults on compaction) get their
        // huge pages now: every token's row gathers read the table, and held pages do not move.
        if (platform::hugepage_hint_withheld()) {
            const auto c0 = std::chrono::steady_clock::now();
            const platform::Collapse c = platform::collapse_hugepages(data_, span);
            basalt::log::info("basalt", "%s %s (%.1f s)", part,
                              c == platform::Collapse::Done       ? "collapsed into transparent huge pages"
                              : c == platform::Collapse::Deferred ? "left to khugepaged for huge pages"
                                                                  : "stays on base pages (the kernel refused)",
                              seconds_since(c0));
        }
        held_ = hold_ram(data_, span, held_how);
        if (held_) hold_bytes_ = span;
        else
            basalt::log::warn("basalt", "%s not held in RAM (%s); its pages stay resident but can be paged out", part,
                              held_how.c_str());
    }
    LoadItem it;
    it.file = plan.file(path);
    it.off = offset;
    it.bytes = bytes;
    it.host = data_;
    it.part = part;
    plan.add(it);
    basalt::log::info("basalt", "%s %.2f GiB: its RAM taken in %.1f s (%s; %s), read in the start's pass", part, gib,
                      seconds_since(t0), note.c_str(), held_ ? held_how.c_str() : "not held");
    return true;
}

void RamTable::close() {
    if (hold_bytes_ > 0) release_ram(data_, hold_bytes_);
    if (shared_) shared_.reset();
    if (mapping_base_ != nullptr) platform::free_region(mapping_base_, mapping_bytes_);
    data_ = nullptr;
    bytes_ = 0;
    mapping_base_ = nullptr;
    mapping_bytes_ = 0;
    hold_bytes_ = 0;
    held_ = false;
    attached_ = false;
}

const uint8_t* RamTable::device() const { return hold_bytes_ > 0 ? held_ram_device(data_) : nullptr; }

}  // namespace basalt::core
