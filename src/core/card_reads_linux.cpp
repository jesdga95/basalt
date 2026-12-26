// src/core/card_reads_linux.cpp - CardReads by io_uring from the raw drives, see include/basalt/core/card_reads.hpp.
#include "card_reads_internal.hpp"

#if defined(__linux__) && __has_include(<vulkan/vulkan.h>)
#define BASALT_CARD_READS 1
#endif

#if defined(BASALT_CARD_READS)
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <vector>

#include "drive_map.hpp"

namespace basalt::core {
namespace {

// The io_uring words used here, spelled out: the installed uapi header may predate dma-buf buffers.
struct SqOff { uint32_t head, tail, mask, entries, flags, dropped, array, r1; uint64_t r2; };
struct CqOff { uint32_t head, tail, mask, entries, overflow, cqes, flags, r1; uint64_t r2; };
struct Params { uint32_t sq, cq, flags, cpu, idle, features, wq, r[3]; SqOff so; CqOff co; };
struct Sqe { uint8_t op, flags; uint16_t prio; int32_t fd; uint64_t off, addr; uint32_t len, rw; uint64_t user; uint16_t buf, pers; int32_t splice; uint64_t pad[2]; };
struct Cqe { uint64_t user; int32_t res; uint32_t flags; };
static_assert(sizeof(Sqe) == 64 && sizeof(Cqe) == 16 && sizeof(Params) == 120);
struct RegSparse { uint32_t nr, flags; uint64_t r, data, tags; };
struct RegUpdate { uint32_t offset, flags; uint64_t data, tags; uint32_t nr, r; };
struct BufDesc { uint32_t type, flags; uint64_t size, uaddr; int32_t dmabuf_fd, target_fd; uint64_t r[6]; };
constexpr int kReadFixed = 4, kRegBuffers2 = 15, kRegBuffersUpdate = 16, kGetEvents = 1;
struct BarReq { uint64_t addr, len; int32_t fd; uint32_t runs; };
constexpr unsigned kEntries = 1024;
constexpr int kMostDisks = 8, kMaxInFlight = 256;
constexpr uint64_t kChunk = 1ull << 30;

void* map_ring_part(int ring, size_t bytes, uint64_t off) {
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, (off_t) off);
    return p == MAP_FAILED ? nullptr : p;
}

void unmap_ring_part(void*& p, size_t bytes) {
    if (p) { ::munmap(p, bytes); p = nullptr; }
}


bool pread_exact(int fd, uint8_t* buf, size_t n, uint64_t at) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, buf + got, n - got, (off_t) (at + got));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        got += (size_t) r;
    }
    return true;
}

bool load_map_file(const std::string& path, std::vector<uint8_t>& bytes, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) { err = "cannot read " + path + ": " + std::strerror(errno); return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { const int e = errno; ::close(fd); err = path + ": " + std::strerror(e); return false; }
    if (!S_ISREG(st.st_mode)) { ::close(fd); err = path + " is not a regular file"; return false; }
    if (st.st_size <= 0) { ::close(fd); err = path + " is empty"; return false; }
    const size_t n = (size_t) st.st_size;
    try {
        bytes.resize(n);
    } catch (const std::bad_alloc&) {
        ::close(fd);
        err = path + " is too large to load";
        return false;
    }
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, bytes.data() + got, n - got, (off_t) got);
        if (r < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            ::close(fd);
            err = path + ": " + std::strerror(e);
            return false;
        }
        if (r == 0) { ::close(fd); err = path + " changed while it was read"; return false; }
        got += (size_t) r;
    }
    uint8_t extra = 0;
    for (;;) {
        const ssize_t r = ::pread(fd, &extra, 1, (off_t) n);
        if (r < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            ::close(fd);
            err = path + ": " + std::strerror(e);
            return false;
        }
        if (r != 0) { ::close(fd); err = path + " changed while it was read"; return false; }
        break;
    }
    ::close(fd);
    return true;
}

}  // namespace

struct CardReads::Impl {
    CardWindow window;
    std::vector<DrivePiece> map;
    int disk[kMostDisks] = {};   // -1 until opened
    int n_disks = 0, ring = -1, dmabuf = -1;
    void* ring_map = nullptr;
    size_t ring_bytes = 0;
    void* sq_map = nullptr;
    size_t sq_bytes = 0;
    bool broken = false;   // an io_uring call failed and left unusable entries; no further batch is submitted
    uint32_t *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr, *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    Sqe* sqes = nullptr;
    Cqe* cqes = nullptr;

    Impl() { for (int& d : disk) d = -1; }
    ~Impl() {
        unmap_ring_part(ring_map, ring_bytes);
        unmap_ring_part(sq_map, sq_bytes);
        if (ring >= 0) ::close(ring);
        if (dmabuf >= 0) ::close(dmabuf);
        for (int i = 0; i < kMostDisks; ++i)
            if (disk[i] >= 0) ::close(disk[i]);
    }

    bool uring(std::string& err);
};

bool CardReads::Impl::uring(std::string& err) {
    Params p{};
    ring = (int) syscall(SYS_io_uring_setup, kEntries, &p);
    if (ring < 0) { err = std::string("io_uring: ") + std::strerror(errno); return false; }
    ring_bytes = std::max((size_t) p.so.array + p.sq * 4, (size_t) p.co.cqes + p.cq * sizeof(Cqe));
    sq_bytes = (size_t) p.sq * sizeof(Sqe);
    ring_map = map_ring_part(ring, ring_bytes, 0);
    if (!ring_map) { err = "io_uring: cannot map the ring"; return false; }
    sq_map = map_ring_part(ring, sq_bytes, 0x10000000);
    if (!sq_map) { err = "io_uring: cannot map the ring"; return false; }
    sqes = (Sqe*) sq_map;
    void* q = ring_map;
    void* s = sq_map;
    sq_tail = (uint32_t*) ((uint8_t*) q + p.so.tail);
    sq_mask = (uint32_t*) ((uint8_t*) q + p.so.mask);
    sq_array = (uint32_t*) ((uint8_t*) q + p.so.array);
    cq_head = (uint32_t*) ((uint8_t*) q + p.co.head);
    cq_tail = (uint32_t*) ((uint8_t*) q + p.co.tail);
    cq_mask = (uint32_t*) ((uint8_t*) q + p.co.mask);
    cqes = (Cqe*) ((uint8_t*) q + p.co.cqes);
    RegSparse rs{(uint32_t) n_disks, 1, 0, 0, 0};
    if (syscall(SYS_io_uring_register, ring, kRegBuffers2, &rs, sizeof rs) < 0) { err = std::string("io_uring buffers: ") + std::strerror(errno); return false; }
    for (int i = 0; i < n_disks; ++i) {
        BufDesc d{};
        d.type = 2;   // IO_REGBUF_TYPE_DMABUF
        d.dmabuf_fd = dmabuf;
        d.target_fd = disk[i];
        RegUpdate u{(uint32_t) i, 2, (uint64_t) &d, 0, 1, 0};   // IORING_RSRC_UPDATE_EXTENDED
        if (syscall(SYS_io_uring_register, ring, kRegBuffersUpdate, &u, sizeof u) < 0) {
            err = std::string("io_uring dma-buf: ") + std::strerror(errno);
            return false;
        }
    }
    return true;
}

bool CardReads::open(const std::string& map_path, const std::string&, int pack_fd, uint64_t bytes, std::string& err) {
    if (data_ || p_) return data_ != nullptr;
    if (bytes == 0 || bytes % 512 != 0) { err = "the region is not a non-empty sector multiple"; return false; }
    struct stat pack{};
    if (pack_fd < 0 || fstat(pack_fd, &pack) != 0) { err = "the pack is not open"; return false; }
    if (!S_ISREG(pack.st_mode)) { err = "the pack is not a regular file"; return false; }
    if (pack.st_size <= 0) { err = "the pack is empty"; return false; }
    const uint64_t pack_bytes = (uint64_t) pack.st_size;

    std::vector<uint8_t> raw;
    if (!load_map_file(map_path, raw, err)) return false;
    DriveMap dmap;
    if (!parse_drive_map(raw.data(), raw.size(), dmap, err)) { err = map_path + " is not a valid map: " + err + "; make it with tools/direct/setup.sh"; return false; }
    if (dmap.pack_bytes != pack_bytes) { err = map_path + " does not describe this pack: make it again with tools/direct/setup.sh"; return false; }

    std::unique_ptr<Impl> u(new Impl);
    uint64_t drive_bytes[kMostDisks] = {};
    for (int i = 0; i < dmap.n_drives; ++i) {
        const std::string& path = dmap.paths[(size_t) i];
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) { err = path + ": " + std::strerror(errno); return false; }
        u->disk[i] = fd;
        u->n_disks = i + 1;
        struct stat ds{};
        if (fstat(fd, &ds) != 0) { err = path + ": " + std::strerror(errno); return false; }
        if (!S_ISBLK(ds.st_mode)) { err = path + " is not a block device: not a Basalt view"; return false; }
        const off_t end = ::lseek(fd, 0, SEEK_END);
        if (end < 0) { err = path + ": " + std::strerror(errno); return false; }
        if (end <= 0) { err = path + " is empty"; return false; }
        drive_bytes[i] = (uint64_t) end;
    }
    if (!check_drive_map_bounds(dmap, drive_bytes, err)) { err = map_path + ": " + err + "; make it again with tools/direct/setup.sh"; return false; }
    u->map = std::move(dmap.pieces);

    {   // the pack may have moved since the map was made, and a view may hold other storage than the map says
        std::mt19937_64 rng(pack_bytes);
        uint8_t* a = (uint8_t*) aligned_alloc(4096, 8192);
        if (!a) { err = "cannot sample the pack: out of memory"; return false; }
        bool ok = true;
        for (int i = 0; ok && i < 64; ++i) {
            const DrivePiece& p = u->map[rng() % u->map.size()];
            if (p.bytes < 4096) continue;
            ok = pread_exact(u->disk[p.disk], a, 4096, p.at) && pread_exact(pack_fd, a + 4096, 4096, p.file) && std::memcmp(a, a + 4096, 4096) == 0;
        }
        std::free(a);
        if (!ok) { err = "the map does not match the pack: make it again with tools/direct/setup.sh"; return false; }
    }
    if (!u->window.open(bytes, bytes, err)) return false;
    const int k = ::open("/dev/bardma", O_RDWR | O_CLOEXEC);
    if (k < 0) { err = std::string("/dev/bardma: ") + std::strerror(errno); return false; }
    BarReq r{(uint64_t) u->window.host(), u->window.mapped(), -1, 0};
    if (ioctl(k, _IOWR('k', 1, BarReq), &r) != 0) {
        const int e = errno;
        ::close(k);
        err = std::string("/dev/bardma: ") + std::strerror(e);
        return false;
    }
    ::close(k);
    if (r.fd < 0) { err = "/dev/bardma: it returned no dma-buf"; return false; }
    u->dmabuf = r.fd;
    if (!u->uring(err)) return false;
    p_ = u.release();
    pack_bytes_ = pack_bytes;
    run_on(p_->window.device(), bytes);
    return true;
}

CardReads::~CardReads() {
    stop();
    delete p_;
    p_ = nullptr;
    data_ = nullptr;
}

bool CardReads::order(CUstream_st*) const { return p_ != nullptr; }   // the window is the region

bool CardReads::read_batch() {
    Impl& u = *p_;
    if (u.broken) return false;
    if (batch_.empty()) return true;
    struct Op { uint64_t off, addr; uint32_t len; int disk, blob; };
    std::vector<Op> ops;
    int left[kMost] = {};
    bool ok = true;
    try {
        for (size_t b = 0; b < batch_.size() && ok; ++b) {
            const Blob& x = batch_[b];
            auto it = std::upper_bound(u.map.begin(), u.map.end(), x.off, [](uint64_t v, const DrivePiece& p) { return v < p.file; });
            if (it == u.map.begin()) { ok = false; break; }
            --it;
            uint64_t o = 0;
            while (o < x.bytes) {
                const uint64_t target = x.off + o;
                while (it != u.map.end() && it->file + it->bytes <= target) ++it;
                if (it == u.map.end() || it->file > target || it->disk >= (uint64_t) u.n_disks) { ok = false; break; }
                const uint64_t skip = target - it->file, avail = it->bytes - skip;
                const uint64_t len = std::min(avail, x.bytes - o);
                if (len == 0 || x.at > u.window.mapped() || o > u.window.mapped() - x.at) { ok = false; break; }
                const uint64_t step = std::min(len, kChunk);
                if (step == 0 || step > UINT32_MAX || step % 512 != 0 || step > u.window.mapped() - x.at - o ||
                    it->at > UINT64_MAX - skip || x.at > UINT64_MAX - o) {
                    ok = false;
                    break;
                }
                ops.push_back({it->at + skip, x.at + o, (uint32_t) step, (int) it->disk, (int) b});
                ++left[b];
                o += step;
            }
        }
    } catch (const std::bad_alloc&) {
        ok = false;
    }
    if (!ok) return false;
    if (ops.empty()) return true;

    uint32_t queued = 0, flying = 0;   // SQEs waiting for acceptance, then accepted and waiting for completion
    int open = (int) batch_.size();
    const auto submit_pending = [&]() -> bool {
        while (queued > 0) {
            const long r = syscall(SYS_io_uring_enter, u.ring, queued, 0, 0, nullptr, 0);
            if (r > 0) {
                const uint32_t took = std::min(queued, (uint32_t) r);
                queued -= took;
                flying += took;
                continue;
            }
            if (r < 0 && (errno == EINTR || errno == EAGAIN || errno == EBUSY)) continue;
            return false;
        }
        return true;
    };
    const auto wait_one = [&]() -> bool {
        for (;;) {
            const long r = syscall(SYS_io_uring_enter, u.ring, 0, 1, kGetEvents, nullptr, 0);
            if (r >= 0) return true;
            if (errno == EINTR || errno == EAGAIN || errno == EBUSY) continue;
            return false;
        }
    };
    const auto reap = [&]() {
        uint32_t h = *u.cq_head;
        const uint32_t t = __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE);
        for (; h != t; ++h) {
            const Cqe& c = u.cqes[h & *u.cq_mask];
            if (flying == 0) { ok = false; continue; }
            --flying;
            const int b = (int) (c.user >> 32);
            const uint32_t len = (uint32_t) c.user;
            if (b < 0 || b >= (int) batch_.size() || len == 0 || len > kChunk || c.res < 0 || (uint32_t) c.res != len) {
                ok = false;
                continue;
            }
            if (left[b] > 0 && --left[b] == 0) {
                const Blob& x = batch_[(size_t) b];
                volatile uint8_t* host = u.window.host();
                if (!host || x.at > u.window.mapped() || x.bytes > u.window.mapped() - x.at) {
                    ok = false;
                    continue;
                }
                // a read of the card's window behind the drives' writes: they are in its memory before it answers
                (void) host[x.at];
                (void) host[x.at + x.bytes - 1];
                state_[b].store(1, std::memory_order_release);
                --open;
            }
        }
        __atomic_store_n(u.cq_head, h, __ATOMIC_RELEASE);
    };
    const auto room = [&]() -> bool {
        while (flying + queued >= kMaxInFlight) {
            if (queued > 0 && !submit_pending()) return false;
            if (flying >= kMaxInFlight) {
                if (__atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE) == *u.cq_head && !wait_one()) return false;
                reap();
            }
        }
        return true;
    };
    for (size_t k = 0; k < ops.size() && ok; ++k) {
        const Op& op = ops[k];
        if (op.len == 0 || op.len > kChunk || op.blob < 0 || op.blob >= (int) batch_.size() || op.disk < 0 || op.disk >= u.n_disks) {
            ok = false;
            break;
        }
        if (!room()) { ok = false; break; }
        const uint32_t t = *u.sq_tail, i = t & *u.sq_mask;
        Sqe& s = u.sqes[i];
        std::memset(&s, 0, sizeof s);
        s.op = kReadFixed;
        s.fd = u.disk[op.disk];
        s.off = op.off;
        s.addr = op.addr;
        s.len = op.len;
        s.buf = (uint16_t) op.disk;
        s.user = (uint64_t) op.blob << 32 | op.len;
        u.sq_array[i] = i;
        __atomic_store_n(u.sq_tail, t + 1, __ATOMIC_RELEASE);
        ++queued;
        if (queued >= 8 && !submit_pending()) { ok = false; break; }   // the first pieces are on their way while the rest are queued
    }
    if (queued > 0 && !submit_pending()) ok = false;
    while (flying > 0) {   // no accepted read is abandoned, successful or not, before this returns
        if (__atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE) == *u.cq_head && !wait_one()) { ok = false; u.broken = true; break; }
        reap();
    }
    if (queued > 0) { u.broken = true; ok = false; }   // entries left in the SQ ring: this ring is not used again
    return ok && open == 0;
}

}  // namespace basalt::core

#else   // no io_uring dma-buf reads here

namespace basalt::core {
struct CardReads::Impl {};
CardReads::~CardReads() = default;
bool CardReads::open(const std::string&, const std::string&, int, uint64_t, std::string& err) { err = "not in this build"; return false; }
bool CardReads::read_batch() { return false; }
bool CardReads::order(CUstream_st*) const { return false; }
}  // namespace basalt::core

#endif
