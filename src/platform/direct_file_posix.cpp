// src/platform/direct_file_posix.cpp - POSIX/io_uring backend for DirectFile.
#if !defined(_WIN32)
#include "basalt/platform/direct_file.hpp"
#include "direct_file_internal.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) && defined(__has_include)
#include <cstdio>
#include <dirent.h>
#include <sys/sysmacros.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register) && \
    defined(IO_URING_OP_SUPPORTED)
#define BASALT_HAS_IO_URING 1
#endif
#endif
#endif

namespace basalt::platform {
using direct_file_detail::Pending;

#if defined(__linux__)
namespace detail {
namespace {
bool is_direct_physical_block_impl(unsigned maj, unsigned mn, const char* sysfs_root, int depth) {
    if (depth > 4 || !sysfs_root) return false;
    char base[320];
    if (std::snprintf(base, sizeof base, "%s/%u:%u", sysfs_root, maj, mn) >= (int) sizeof base) return false;
    struct stat st{};
    if (::stat(base, &st) != 0) return false;
    char sub[384];
    if (std::snprintf(sub, sizeof sub, "%s/dm", base) >= (int) sizeof sub) return false;
    if (::stat(sub, &st) == 0) return false;
    if (std::snprintf(sub, sizeof sub, "%s/md", base) >= (int) sizeof sub) return false;
    if (::stat(sub, &st) == 0) {
        char lvl_path[384], lvl[32] = {};
        if (std::snprintf(lvl_path, sizeof lvl_path, "%s/md/level", base) >= (int) sizeof lvl_path) return false;
        FILE* f = std::fopen(lvl_path, "r");
        const bool got = f && std::fgets(lvl, sizeof lvl, f) != nullptr;
        if (f) std::fclose(f);
        if (!got) return false;
        size_t len = std::strlen(lvl);
        while (len > 0 && (lvl[len - 1] == '\n' || lvl[len - 1] == '\r' || lvl[len - 1] == ' ')) lvl[--len] = '\0';
        if (std::strcmp(lvl, "raid0") != 0 && std::strcmp(lvl, "raid1") != 0 && std::strcmp(lvl, "linear") != 0)
            return false;
        if (std::snprintf(sub, sizeof sub, "%s/slaves", base) >= (int) sizeof sub) return false;
        DIR* dir = ::opendir(sub);
        if (!dir) return false;
        int n_slaves = 0;
        bool ok = true;
        while (struct dirent* e = ::readdir(dir)) {
            if (e->d_name[0] == '.') continue;
            char dp[768];
            if (std::snprintf(dp, sizeof dp, "%s/%s/dev", sub, e->d_name) >= (int) sizeof dp) { ok = false; break; }
            FILE* df = std::fopen(dp, "r");
            unsigned smaj = 0, smn = 0;
            const bool parsed = df && std::fscanf(df, "%u:%u", &smaj, &smn) == 2;
            if (df) std::fclose(df);
            if (!parsed || !is_direct_physical_block_impl(smaj, smn, sysfs_root, depth + 1)) { ok = false; break; }
            ++n_slaves;
        }
        ::closedir(dir);
        return n_slaves > 0 && ok;
    }
    if (std::snprintf(sub, sizeof sub, "%s/partition", base) >= (int) sizeof sub) return false;
    if (::stat(sub, &st) == 0) {
        char dp[384];
        if (std::snprintf(dp, sizeof dp, "%s/../dev", base) >= (int) sizeof dp) return false;
        FILE* df = std::fopen(dp, "r");
        unsigned pmaj = 0, pmn = 0;
        const bool parsed = df && std::fscanf(df, "%u:%u", &pmaj, &pmn) == 2;
        if (df) std::fclose(df);
        return parsed && (pmaj != maj || pmn != mn) && is_direct_physical_block_impl(pmaj, pmn, sysfs_root, depth + 1);
    }
    char link[256];
    const ssize_t n = ::readlink(base, link, sizeof link - 1);
    if (n <= 0) return false;
    link[n] = '\0';
    return std::strstr(link, "/devices/virtual/") == nullptr;
}
}  // namespace

bool is_direct_physical_block_in(unsigned major, unsigned minor, const char* sysfs_root) {
    return is_direct_physical_block_impl(major, minor, sysfs_root, 0);
}
}  // namespace detail
#endif
using direct_file_detail::update_size;
using direct_file_detail::valid_aligned_io;
using direct_file_detail::valid_request;
using direct_file_detail::valid_workers;
// ------------------------------------------------------------------------------------------------ POSIX
// Linux submits reads through io_uring in batches, a deep queue over several rings; other POSIX hosts and restricted
// Linux environments where io_uring_setup is unavailable fall back to a pool of threads issuing blocking preads.
struct DirectFile::Impl {
    int fd = -1;
    bool no_buffering = false;
    bool writable = false;
    std::atomic<uint64_t> size{0};
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;

#if defined(BASALT_HAS_IO_URING)
    // True when `dev` resolves in sysfs to a direct physical block device, or an unencrypted md raid0/raid1/linear
    // array (or partition thereof) whose slaves are all direct physical block devices (not dm-crypt/LUKS/LVM, parity
    // RAID, or virtual). Keeps small 4 KiB bursts up to kPhysicalOwnDepth on the caller's own ring, avoiding
    // shard-thread wakeup latency; encrypted, parity, or unknown mounts keep the lower kOwnDepth shard gate.
    static bool is_direct_physical_block(dev_t dev) {
        return detail::is_direct_physical_block_in(major(dev), minor(dev), "/sys/dev/block");
    }

    struct Uring {
        struct Req {
            uint64_t offset = 0;
            void* buffer = nullptr;
            uint32_t length = 0;
            uint32_t done = 0;
            uint64_t tag = 0;
        };

        static constexpr uint64_t kPollEvfdTag = ~0ULL;

        bool active = false;
        bool fixed_file = false;
        bool poll_add_ok = false;
        bool evfd_poll_armed = false;
        int ring_fd = -1;
        int evfd = -1;
        void* sq_ptr = MAP_FAILED;
        void* cq_ptr = MAP_FAILED;
        void* sqe_ptr = MAP_FAILED;
        size_t sq_sz = 0, cq_sz = 0, sqe_sz = 0;
        uint32_t* sq_head = nullptr;
        uint32_t* sq_tail = nullptr;
        uint32_t* sq_mask = nullptr;
        uint32_t* sq_array = nullptr;
        struct io_uring_sqe* sqes = nullptr;
        uint32_t* cq_head = nullptr;
        uint32_t* cq_tail = nullptr;
        uint32_t* cq_mask = nullptr;
        struct io_uring_cqe* cqes = nullptr;
        uint32_t sq_cap = 0;
        uint32_t sq_tail_local = 0;
        uint32_t sq_pending = 0;
        size_t inflight_io = 0;
        int submit_error = 0;
        std::vector<Req> reqs;
        std::vector<uint32_t> free_ids;
        std::deque<uint32_t> overflow;
        std::deque<Completion> ready;
        std::mutex wake_mu;

        bool init(uint32_t entries, int target_fd) {
            cleanup_resources();
            evfd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            if (evfd < 0) return false;
            struct io_uring_params p{};
            ring_fd = (int) ::syscall(__NR_io_uring_setup, entries, &p);
            if (ring_fd < 0 || p.sq_entries < 4 || p.cq_entries < p.sq_entries) {
                cleanup_resources();
                return false;
            }
            // Old kernels can create a ring without supporting non-vectored READ. Also check
            // submission access: a sandbox may allow setup but block enter.
            alignas(io_uring_probe) uint8_t storage[sizeof(io_uring_probe) + 255 * sizeof(io_uring_probe_op)]{};
            auto* probe = reinterpret_cast<io_uring_probe*>(storage);
            if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_PROBE, probe, 255) < 0 ||
                probe->ops_len <= IORING_OP_READ ||
                (probe->ops[IORING_OP_READ].flags & IO_URING_OP_SUPPORTED) == 0 ||
                ::syscall(__NR_io_uring_enter, ring_fd, 0, 0, 0, nullptr, 0) < 0) {
                cleanup_resources();
                return false;
            }
            poll_add_ok = probe->ops_len > IORING_OP_POLL_ADD &&
                          (probe->ops[IORING_OP_POLL_ADD].flags & IO_URING_OP_SUPPORTED) != 0;
            if (target_fd >= 0 &&
                ::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_FILES, &target_fd, 1) == 0) {
                fixed_file = true;
            }
            sq_sz = p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
            cq_sz = p.cq_off.cqes + (size_t) p.cq_entries * sizeof(struct io_uring_cqe);
            const bool single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if (single_mmap) {
                if (cq_sz > sq_sz) sq_sz = cq_sz;
                cq_sz = sq_sz;
            }
            sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                            IORING_OFF_SQ_RING);
            if (sq_ptr == MAP_FAILED) { cleanup_resources(); return false; }
            if (single_mmap) {
                cq_ptr = sq_ptr;
            } else {
                cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                                IORING_OFF_CQ_RING);
                if (cq_ptr == MAP_FAILED) { cleanup_resources(); return false; }
            }
            sqe_sz = (size_t) p.sq_entries * sizeof(struct io_uring_sqe);
            sqe_ptr = ::mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                             IORING_OFF_SQES);
            if (sqe_ptr == MAP_FAILED) { cleanup_resources(); return false; }

            auto* sb = static_cast<uint8_t*>(sq_ptr);
            auto* cb = static_cast<uint8_t*>(cq_ptr);
            sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
            sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
            sq_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
            sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
            sqes = static_cast<struct io_uring_sqe*>(sqe_ptr);
            cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
            cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
            cq_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
            cqes = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);
            sq_cap = p.sq_entries;
            sq_tail_local = *sq_tail;
            sq_pending = 0;
            inflight_io = 0;
            submit_error = 0;
            evfd_poll_armed = false;
            active = true;
            return true;
        }

        uint32_t sq_space() const {
            const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            return sq_cap - (sq_tail_local - head);
        }

        bool arm_evfd_poll() {
            if (!poll_add_ok || evfd < 0) return false;
            if (evfd_poll_armed) return true;
            if (sq_space() == 0) return false;
            const uint32_t idx = sq_tail_local & *sq_mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof sqe);
            sqe.opcode = IORING_OP_POLL_ADD;
            sqe.fd = evfd;
            sqe.poll32_events = POLLIN;
            sqe.user_data = kPollEvfdTag;
            sq_array[idx] = idx;
            ++sq_tail_local;
            ++sq_pending;
            evfd_poll_armed = true;
            return true;
        }

        void push_read_sqe(int fd, uint32_t id) {
            const uint32_t idx = sq_tail_local & *sq_mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof sqe);
            const Req& r = reqs[id];
            sqe.opcode = IORING_OP_READ;
            if (fixed_file) {
                sqe.flags = IOSQE_FIXED_FILE;
                sqe.fd = 0;
            } else {
                sqe.fd = fd;
            }
            sqe.off = r.offset + r.done;
            sqe.addr = (uint64_t) reinterpret_cast<uintptr_t>(static_cast<uint8_t*>(r.buffer) + r.done);
            sqe.len = r.length - r.done;
            sqe.user_data = (uint64_t) id;
            sq_array[idx] = idx;
            ++sq_tail_local;
            ++sq_pending;
            ++inflight_io;
        }

        void fail(uint32_t id) {
            Req& req = reqs[id];
            ready.push_back(Completion{req.tag, 0, false, (uint32_t) submit_error});
            free_ids.push_back(id);
        }

        // No SQPOLL thread consumes this ring's SQ. When enter returns, we can withdraw
        // the unconsumed tail without cancelling or losing any previously submitted reads.
        void withdraw_pending(bool closing = false) {
            const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            for (uint32_t at = head; at != sq_tail_local; ++at) {
                const uint32_t idx = sq_array[at & *sq_mask];
                if (sqes[idx].user_data == kPollEvfdTag) {
                    evfd_poll_armed = false;
                    continue;
                }
                if (!closing) fail((uint32_t) sqes[idx].user_data);
                --inflight_io;
            }
            sq_tail_local = head;
            sq_pending = 0;
            __atomic_store_n(sq_tail, head, __ATOMIC_RELEASE);
            if (!closing)
                for (uint32_t id : overflow) fail(id);
            overflow.clear();
        }

        void submit_pending() {
            if (sq_pending == 0) return;
            __atomic_store_n(sq_tail, sq_tail_local, __ATOMIC_RELEASE);
            while (sq_pending > 0) {
                const long r = ::syscall(__NR_io_uring_enter, ring_fd, sq_pending, 0, 0, nullptr, 0);
                const int e = r < 0 ? errno : EAGAIN;
                sq_pending = sq_tail_local - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                if (sq_pending == 0) return;
                if (r > 0 || e == EINTR) continue;
                // Reap already-submitted reads on a busy ring. If there are none, waiting would
                // deadlock, so report the outstanding requests as failures.
                if ((e == EAGAIN || e == EBUSY) && inflight_io > 0) return;
                submit_error = e;
                withdraw_pending();
                return;
            }
        }

        // Submits any pending SQEs and waits for at least one CQE in a single io_uring_enter syscall.
        bool submit_and_wait() {
            if (sq_pending > 0) __atomic_store_n(sq_tail, sq_tail_local, __ATOMIC_RELEASE);
            const long r = ::syscall(__NR_io_uring_enter, ring_fd, sq_pending, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
            const int e = r < 0 ? errno : 0;
            sq_pending = sq_tail_local - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            if (r >= 0 || e == EINTR || e == EAGAIN || e == EBUSY) return true;
            if (sq_pending > 0) {
                submit_error = e;
                withdraw_pending();
            }
            return false;
        }

        void nudge() {
            const uint64_t one = 1;
            ssize_t r;
            do { r = ::write(evfd, &one, sizeof one); } while (r < 0 && errno == EINTR);
        }

        void clear_nudge() {
            uint64_t cnt = 0;
            ssize_t r;
            do { r = ::read(evfd, &cnt, sizeof cnt); } while (r < 0 && errno == EINTR);
        }

        void queue_read(const Pending& p) {
            uint32_t id = 0;
            if (!free_ids.empty()) {
                id = free_ids.back();
                free_ids.pop_back();
            } else {
                id = (uint32_t) reqs.size();
                reqs.emplace_back();
            }
            reqs[id] = Req{p.offset, p.buffer, p.length, 0, p.tag};
            if (submit_error != 0) fail(id);
            else overflow.push_back(id);
        }

        void pump_overflow(int fd) {
            // Reserve one SQ slot for the eventfd poll SQE when IORING_OP_POLL_ADD is active.
            const uint32_t reserve_inflight = poll_add_ok ? 1u : 0u;
            const uint32_t reserve_sq = (poll_add_ok && !evfd_poll_armed) ? 1u : 0u;
            while (!overflow.empty() && sq_space() > reserve_sq && inflight_io + reserve_inflight < sq_cap) {
                const uint32_t id = overflow.front();
                overflow.pop_front();
                push_read_sqe(fd, id);
            }
        }

        void reap_cqes(bool no_buffering, bool closing) {
            uint32_t head = *cq_head;
            const uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            const uint32_t mask = *cq_mask;
            while (head != tail) {
                const struct io_uring_cqe& cqe = cqes[head & mask];
                const uint64_t ud = cqe.user_data;
                const int32_t res = cqe.res;
                ++head;
                if (ud == kPollEvfdTag) {
                    evfd_poll_armed = false;
                    continue;
                }
                const uint32_t id = (uint32_t) ud;
                if (inflight_io > 0) --inflight_io;
                Req& req = reqs[id];
                if (closing) continue;
                if (res < 0) {
                    const int err_no = -res;
                    if (err_no == EINTR && submit_error == 0) {
                        overflow.push_back(id);
                    } else {
                        ready.push_back(Completion{req.tag, 0, false, (uint32_t) err_no});
                        free_ids.push_back(id);
                    }
                } else if (res == 0) {
                    ready.push_back(Completion{req.tag, req.done, true, 0});
                    free_ids.push_back(id);
                } else {
                    req.done += (uint32_t) res;
                    if (req.done >= req.length || (no_buffering && (req.done % DirectFile::alignment()) != 0)) {
                        ready.push_back(Completion{req.tag, req.done, true, 0});
                        free_ids.push_back(id);
                    } else if (submit_error != 0) {
                        fail(id);
                    } else {
                        overflow.push_back(id);
                    }
                }
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        }

        void close_ring(bool no_buffering) {
            if (!active) return;
            withdraw_pending(/*closing=*/true);
            while (inflight_io > 0) {
                reap_cqes(no_buffering, /*closing=*/true);
                if (inflight_io > 0) {
                    // Drain every kernel-submitted read, even if a later enter failed, before
                    // returning the buffers to the caller.
                    const long r = ::syscall(__NR_io_uring_enter, ring_fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
                    if (r < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) {
                        struct pollfd pfd{ring_fd, POLLIN, 0};
                        (void) ::poll(&pfd, 1, -1);
                    }
                }
            }
            cleanup_resources();
        }

        void cleanup_resources() {
            {
                std::lock_guard<std::mutex> lk(wake_mu);
                if (evfd >= 0) { ::close(evfd); evfd = -1; }
            }
            if (sqe_ptr != MAP_FAILED) { ::munmap(sqe_ptr, sqe_sz); sqe_ptr = MAP_FAILED; }
            if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) ::munmap(cq_ptr, cq_sz);
            cq_ptr = MAP_FAILED;
            if (sq_ptr != MAP_FAILED) { ::munmap(sq_ptr, sq_sz); sq_ptr = MAP_FAILED; }
            if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
            sq_sz = cq_sz = sqe_sz = 0;
            sq_head = sq_tail = sq_mask = sq_array = nullptr;
            sqes = nullptr;
            cq_head = cq_tail = cq_mask = nullptr;
            cqes = nullptr;
            sq_cap = sq_tail_local = sq_pending = 0;
            inflight_io = 0;
            submit_error = 0;
            fixed_file = false;
            poll_add_ok = false;
            evfd_poll_armed = false;
            reqs.clear();
            free_ids.clear();
            overflow.clear();
            ready.clear();
            active = false;
        }
    } uring;   // the caller's own ring

    /// A ring with a thread that submits to it and reaps it. The kernel completes a read, and on a dm-crypt volume may
    /// decrypt it, on the CPU that submitted it, so one submitting thread would hold a deep queue to one core.
    struct Shard {
        Uring ring;
        std::mutex mu;
        std::vector<Pending> in;
        bool stop = false;
        std::atomic<bool> failed{false};   // its ring no longer takes reads
        std::thread thread;
    };
    static constexpr unsigned kShards = 8;
    static constexpr uint32_t kShardDepth = 64;
    static constexpr size_t kOwnDepth = 16;              // shard gate on dm-crypt/virtual/unknown mounts
    static constexpr size_t kPhysicalOwnDepth = 256;     // shard gate on direct physical block devices
    static constexpr size_t kShardBatch = 8;             // fewer small reads than this are not worth another shard
    static constexpr uint32_t kLargeRead = 256u << 10;   // a read this long is worth a shard by itself
    bool physical_block = false;
    bool inline_on_physical = false;
    std::vector<std::unique_ptr<Shard>> shards;          // started by the first load that wants them
    bool shards_tried = false;
    size_t next_shard = 0;
    size_t outstanding = 0;                              // accepted and not yet handed out by `wait`
    size_t burst_reads = 0;                              // accepted since `outstanding` last reached zero

    void shard_loop(Shard& s) {
        Uring& u = s.ring;
        std::vector<Pending> take;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(s.mu);
                if (s.stop) return;   // close_ring drains what the kernel still holds
                take.swap(s.in);
            }
            for (const Pending& p : take) u.queue_read(p);
            take.clear();
            u.reap_cqes(no_buffering, false);
            u.pump_overflow(fd);
            if (!u.ready.empty()) {
                u.submit_pending();
                if (u.submit_error != 0) s.failed.store(true, std::memory_order_relaxed);
                bool was_empty;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    was_empty = done.empty();
                    done.insert(done.end(), u.ready.begin(), u.ready.end());
                }
                u.ready.clear();
                if (was_empty) uring.nudge();
                continue;
            }
            if (*u.cq_head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
                u.submit_pending();
                if (u.submit_error != 0) s.failed.store(true, std::memory_order_relaxed);
                continue;
            }
            // Clear eventfd BEFORE checking s.in so any submission after the check re-signals eventfd.
            u.clear_nudge();
            {
                std::lock_guard<std::mutex> lk(s.mu);
                if (s.stop || !s.in.empty()) continue;
            }
            // Blocking GETEVENTS accounts the waiter as I/O-stalled even with only an eventfd poll SQE.
            // A shard with no submitted/pending read must sleep in poll; a new submission or stop nudges evfd.
            // Keep the combined submit/wait path for actual reads, including reads just queued by pump_overflow.
            if (u.inflight_io > 0 && u.arm_evfd_poll()) {
                (void) u.submit_and_wait();
                if (u.submit_error != 0) s.failed.store(true, std::memory_order_relaxed);
            } else {
                u.submit_pending();
                if (u.submit_error != 0) s.failed.store(true, std::memory_order_relaxed);
                struct pollfd pfds[2]{{u.ring_fd, POLLIN, 0}, {u.evfd, POLLIN, 0}};
                (void) ::poll(pfds, 2, -1);
                u.clear_nudge();
            }
        }
    }

    /// Starts as many shards as descriptors and threads allow. With none, the caller's ring takes every read.
    void start_shards() {
        if (shards_tried) return;
        shards_tried = true;
        try {
            shards.reserve(kShards);
            while (shards.size() < kShards) {
                auto s = std::make_unique<Shard>();
                if (!s->ring.init(kShardDepth, fd)) return;
                shards.push_back(std::move(s));
                Shard* p = shards.back().get();
                p->thread = std::thread([this, p] { shard_loop(*p); });
            }
        } catch (const std::exception&) {
            if (!shards.empty() && !shards.back()->thread.joinable()) {
                shards.back()->ring.close_ring(no_buffering);
                shards.pop_back();
            }
        }
    }

    void stop_rings() {
        for (auto& s : shards) {
            { std::lock_guard<std::mutex> lk(s->mu); s->stop = true; }
            s->ring.nudge();
        }
        for (auto& s : shards) {
            s->thread.join();
            s->ring.close_ring(no_buffering);
        }
        shards.clear();
        shards_tried = false;
        next_shard = 0;
        outstanding = 0;
        burst_reads = 0;
        physical_block = false;
        inline_on_physical = false;
        uring.close_ring(no_buffering);
    }

    Shard* live_shard() {
        for (size_t i = 0; i < shards.size(); ++i) {
            Shard& s = *shards[next_shard++ % shards.size()];
            if (!s.failed.load(std::memory_order_relaxed)) return &s;
        }
        return nullptr;
    }

    /// Hands the reads to the shards when that is the faster way. False: they are the caller's ring's.
    bool submit_to_shards(const ReadRequest* reqs, size_t count) {
        if (inline_on_physical && no_buffering && physical_block) return false;
        const bool large = std::any_of(reqs, reqs + count, [](const ReadRequest& r) { return r.length >= kLargeRead; });
        const size_t own_depth = physical_block ? kPhysicalOwnDepth : kOwnDepth;
        if (!large && burst_reads + count <= own_depth) return false;
        start_shards();
        Shard* s = live_shard();
        if (s == nullptr) return false;
        const size_t part = std::max<size_t>(large ? 1 : kShardBatch, (count + shards.size() - 1) / shards.size());
        for (size_t at = 0; at < count; at += part) {
            if (at > 0)
                if (Shard* next = live_shard()) s = next;   // a failed one still completes its reads, as failed
            {
                std::lock_guard<std::mutex> lk(s->mu);
                for (size_t i = at; i < std::min(count, at + part); ++i)
                    s->in.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
            }
            s->ring.nudge();
        }
        return true;
    }

    /// Moves what the shards and `wake` left behind the caller's own completions.
    void take_done() {
        std::lock_guard<std::mutex> lk(mu);
        uring.ready.insert(uring.ready.end(), done.begin(), done.end());
        done.clear();
    }
#endif

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            uint32_t total = 0;
            bool ok = true;
            uint32_t os_error = 0;
            auto* dst = static_cast<uint8_t*>(p.buffer);
            while (total < p.length) {
                const ssize_t got = pread(fd, dst + total, p.length - total, (off_t) (p.offset + total));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    os_error = (uint32_t) errno;
                    total = 0;
                    break;
                }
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
        if (pool.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err, int workers, FileCache cache, int backing_fd,
                      ReadScheduling scheduling) {
    close();
    if (!valid_workers(workers, err)) return false;
    impl_->no_buffering = cache != FileCache::Use;
    impl_->writable = false;
    if (impl_->no_buffering)
        impl_->fd = backing_fd >= 0 ? open_unbuffered(backing_fd) : ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl_->fd < 0 && (!impl_->no_buffering || backing_fd >= 0 || errno == EINVAL)) {
        // A duplicate keeps buffered reads on the loaded file even if its path now resolves to another file.
        impl_->no_buffering = false;
        impl_->fd = backing_fd >= 0 ? ::fcntl(backing_fd, F_DUPFD_CLOEXEC, 0) : ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (impl_->fd < 0) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
#if defined(BASALT_HAS_IO_URING)
    impl_->inline_on_physical = scheduling == ReadScheduling::InlineOnPhysical;
#else
    (void) scheduling;
#endif
    return finish_open(path, err, workers);
}

bool DirectFile::create_rw(const std::string& path, std::string& err, int workers) {
    return create_rw_body(path, err, workers, /*exclusive=*/false);
}

bool DirectFile::create_rw_exclusive(const std::string& path, std::string& err, int workers) {
    return create_rw_body(path, err, workers, /*exclusive=*/true);
}

// exclusive: O_EXCL instead of O_TRUNC, so a name collision fails instead of truncating a file this engine did
// not create, and the file is unlinked at open so a killed engine leaves no scratch KV behind.
bool DirectFile::create_rw_body(const std::string& path, std::string& err, int workers, bool exclusive) {
    close();
    if (!valid_workers(workers, err)) return false;
    impl_->no_buffering = true;
    const int flags = O_RDWR | O_CREAT | (exclusive ? O_EXCL : O_TRUNC) | O_CLOEXEC | O_DIRECT;
    impl_->fd = ::open(path.c_str(), flags, 0600);
    if (impl_->fd < 0 && errno == EINVAL) {
        impl_->no_buffering = false;
        impl_->fd = ::open(path.c_str(), flags & ~O_DIRECT, 0600);
    }
    if (impl_->fd < 0) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot create " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    if (exclusive && ::unlink(path.c_str()) != 0) {
        const int e = errno;
        ::close(impl_->fd);
        impl_->fd = -1;
        impl_->no_buffering = false;
        err = "DirectFile: cannot unlink " + path + " (" + os_error_text((uint32_t) e) + ")";
        return false;
    }
    impl_->writable = true;
    return finish_open(path, err, workers == 0 ? 64 : workers);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size.store((uint64_t) st.st_size, std::memory_order_release);
#if defined(BASALT_HAS_IO_URING)
    impl_->physical_block = Impl::is_direct_physical_block(st.st_dev);
    if (impl_->uring.init(512, impl_->fd)) return true;
#endif
    // one blocking read per thread: a drive serves random pages at its full rate only with a deep queue
    const int n = workers == 0 ? 256 : workers;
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
#if defined(BASALT_HAS_IO_URING)
    impl_->stop_rings();
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->no_buffering = false;
    impl_->writable = false;
    impl_->size.store(0, std::memory_order_release);
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
bool DirectFile::needs_alignment() const { return true; }   // the buffered fallback keeps the contract of O_DIRECT
bool DirectFile::prefers_large_reads() const { return false; }
uint64_t DirectFile::size() const { return impl_->size.load(std::memory_order_acquire); }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadRequest req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err) == 1;
}

size_t DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (count == 0) return 0;
    if (!is_open()) { err = "DirectFile: not open"; return 0; }
    if (reqs == nullptr) { err = "DirectFile: unaligned request"; return 0; }
    size_t accepted = 0;
    while (accepted < count && valid_request(reqs[accepted])) ++accepted;
    if (accepted < count) err = "DirectFile: unaligned request";
    if (accepted == 0) return 0;
#if defined(BASALT_HAS_IO_URING)
    if (impl_->uring.active) {
        auto& u = impl_->uring;
        if (u.submit_error != 0) {
            err = "DirectFile: io_uring submission failed (" + os_error_text((uint32_t) u.submit_error) + ")";
            return 0;
        }
        if (impl_->outstanding == 0) impl_->burst_reads = 0;
        const bool sharded = impl_->submit_to_shards(reqs, accepted);
        impl_->outstanding += accepted;
        impl_->burst_reads += accepted;
        if (sharded) return accepted;
        for (size_t i = 0; i < accepted; ++i)
            u.queue_read(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
        u.pump_overflow(impl_->fd);
        u.submit_pending();
        return accepted;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < accepted; ++i)
            impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
    }
    if (accepted == 1) impl_->cv_work.notify_one();
    else impl_->cv_work.notify_all();
    return accepted;
}

bool DirectFile::write_all(uint64_t offset, const void* buffer, uint64_t length, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (!impl_->writable) { err = "DirectFile: not writable"; return false; }
    if (!valid_aligned_io(offset, buffer, length)) { err = "DirectFile: unaligned request"; return false; }
    errno = 0;
    if (!pwrite_all(impl_->fd, buffer, length, offset)) {
        const int e = errno;
        err = e != 0 ? "DirectFile: write failed (" + os_error_text((uint32_t) e) + ")" : "DirectFile: short write";
        return false;
    }
    update_size(impl_->size, offset + length);
    return true;
}

bool DirectFile::read_all(uint64_t offset, void* buffer, uint64_t length, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (!valid_aligned_io(offset, buffer, length)) { err = "DirectFile: unaligned request"; return false; }
    errno = 0;
    if (!pread_all(impl_->fd, buffer, length, offset)) {
        const int e = errno;
        err = e != 0 ? "DirectFile: read failed (" + os_error_text((uint32_t) e) + ")" : "DirectFile: short read / EOF";
        return false;
    }
    return true;
}

bool DirectFile::truncate(uint64_t bytes, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (!impl_->writable) { err = "DirectFile: not writable"; return false; }
    if (::ftruncate(impl_->fd, (off_t) bytes) != 0) {
        err = "DirectFile: truncate failed (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    impl_->size.store(bytes, std::memory_order_release);
    return true;
}

void DirectFile::wake() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    }
    impl_->cv_done.notify_all();
#if defined(BASALT_HAS_IO_URING)
    std::lock_guard<std::mutex> lk(impl_->uring.wake_mu);
    if (impl_->uring.evfd >= 0) impl_->uring.nudge();
#endif
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0 || !is_open()) return 0;
#if defined(BASALT_HAS_IO_URING)
    if (impl_->uring.active) {
        auto& u = impl_->uring;
        using clock = std::chrono::steady_clock;
        const auto deadline = clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        for (;;) {
            u.reap_cqes(impl_->no_buffering, false);
            u.pump_overflow(impl_->fd);
            impl_->take_done();
            if (u.ready.empty()) {
                u.clear_nudge();   // before another look, so a later arrival nudges again
                impl_->take_done();
            }
            if (!u.ready.empty()) {
                u.submit_pending();
                int n = 0;
                while (n < max && !u.ready.empty()) {
                    if (u.ready.front().tag != WAKE_TAG) --impl_->outstanding;
                    out[n++] = u.ready.front();
                    u.ready.pop_front();
                }
                if (impl_->outstanding == 0) impl_->burst_reads = 0;
                return n;
            }
            if (*u.cq_head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
                u.submit_pending();
                continue;
            }
            if (timeout_ms == 0) {
                u.submit_pending();
                return 0;
            }
            // An eventfd-only indefinite GETEVENTS wait is not physical I/O, yet Linux charges it as I/O PSI.
            // Shard-only work and idle wake() use the existing poll fallback; actual local reads retain GETEVENTS.
            if (timeout_ms < 0 && u.inflight_io > 0 && u.arm_evfd_poll()) {
                if (!u.submit_and_wait()) return 0;
                continue;
            }
            u.submit_pending();
            int timeout = -1;
            if (timeout_ms > 0) {
                const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - clock::now()).count();
                if (left <= 0) return 0;
                timeout = (int) std::min<int64_t>(left, INT_MAX);
            }
            struct pollfd pfds[2]{{u.ring_fd, POLLIN, 0}, {u.evfd, POLLIN, 0}};
            const int r = ::poll(pfds, 2, timeout);
            if (r < 0 && errno != EINTR && errno != ENOMEM) return 0;
            if (r == 0) return 0;
        }
    }
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}

}  // namespace basalt::platform
#endif  // !defined(_WIN32)
