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
#include <random>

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
constexpr int kMostDisks = 8;

}  // namespace

struct Piece { uint64_t file, bytes, disk, at; };   // of the map file

struct CardReads::Impl {
    CardWindow window;
    std::vector<Piece> map;
    int disk[kMostDisks], n_disks = 0, ring = -1, dmabuf = -1;
    uint32_t *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr, *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    Sqe* sqes = nullptr;
    Cqe* cqes = nullptr;

    bool uring(std::string& err);
};

bool CardReads::Impl::uring(std::string& err) {
    Params p{};
    ring = (int) syscall(SYS_io_uring_setup, kEntries, &p);
    if (ring < 0) { err = std::string("io_uring: ") + std::strerror(errno); return false; }
    const size_t ring_bytes = std::max((size_t) p.so.array + p.sq * 4, (size_t) p.co.cqes + p.cq * sizeof(Cqe));
    auto* q = (uint8_t*) mmap(nullptr, ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, 0);
    auto* s = mmap(nullptr, p.sq * sizeof(Sqe), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, 0x10000000);
    if (q == MAP_FAILED || s == MAP_FAILED) { err = "io_uring: cannot map the ring"; return false; }
    sqes = (Sqe*) s;
    sq_tail = (uint32_t*) (q + p.so.tail);
    sq_mask = (uint32_t*) (q + p.so.mask);
    sq_array = (uint32_t*) (q + p.so.array);
    cq_head = (uint32_t*) (q + p.co.head);
    cq_tail = (uint32_t*) (q + p.co.tail);
    cq_mask = (uint32_t*) (q + p.co.mask);
    cqes = (Cqe*) (q + p.co.cqes);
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

CardReads::~CardReads() {
    stop();
    if (!p_) return;
    if (p_->ring >= 0) ::close(p_->ring);
    if (p_->dmabuf >= 0) ::close(p_->dmabuf);
    for (int i = 0; i < p_->n_disks; ++i) ::close(p_->disk[i]);
    delete p_;
}

bool CardReads::open(const std::string& map, const std::string&, int pack_fd, uint64_t bytes, std::string& err) {
    if (data_ || p_) return data_ != nullptr;
    p_ = new Impl;
    std::FILE* f = std::fopen(map.c_str(), "rb");
    char magic[8];
    uint64_t head[3] = {};   // pieces, the pack's bytes, drives
    char path[kMostDisks][64] = {};
    struct stat pack{};
    bool ok = f && std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "PUMICE01", 8) == 0 && std::fread(head, 8, 3, f) == 3 && head[2] >= 1 &&
              head[2] <= kMostDisks && std::fread(path, 64, head[2], f) == head[2] && fstat(pack_fd, &pack) == 0 && (uint64_t) pack.st_size == head[1] &&
              head[0] <= head[1] / 512 + 1;
    if (ok) {
        p_->map.resize(head[0]);
        ok = std::fread(p_->map.data(), sizeof(Piece), p_->map.size(), f) == p_->map.size();
        for (const Piece& p : p_->map) ok = ok && p.disk < head[2];
    }
    if (f) std::fclose(f);
    if (!ok || p_->map.empty()) { err = map + " is not a map of this pack: make it with tools/direct/setup.sh"; return false; }
    for (int i = 0; i < (int) head[2]; ++i) {
        path[i][63] = 0;
        p_->disk[i] = ::open(path[i], O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (p_->disk[i] < 0) { err = std::string(path[i]) + ": " + std::strerror(errno); return false; }
        p_->n_disks = i + 1;
    }
    {   // the pack may have moved since the map was made
        std::mt19937_64 rng(head[1]);
        auto* a = (uint8_t*) aligned_alloc(4096, 8192);
        for (int i = 0; ok && i < 64; ++i) {
            const Piece& p = p_->map[rng() % p_->map.size()];
            if (p.bytes < 4096) continue;
            ok = ::pread(p_->disk[p.disk], a, 4096, (off_t) p.at) == 4096 && ::pread(pack_fd, a + 4096, 4096, (off_t) p.file) == 4096 && std::memcmp(a, a + 4096, 4096) == 0;
        }
        free(a);
        if (!ok) { err = "the map does not match the pack: make it again with tools/direct/setup.sh"; return false; }
    }
    if (!p_->window.open(bytes, bytes, err)) return false;
    const int k = ::open("/dev/bardma", O_RDWR | O_CLOEXEC);
    BarReq r{(uint64_t) p_->window.host(), p_->window.mapped(), -1, 0};
    if (k < 0 || ioctl(k, _IOWR('k', 1, BarReq), &r) != 0) { err = std::string("/dev/bardma: ") + std::strerror(errno); if (k >= 0) ::close(k); return false; }
    ::close(k);
    p_->dmabuf = r.fd;
    if (!p_->uring(err)) return false;
    run_on(p_->window.device(), bytes);
    return true;
}

bool CardReads::order(CUstream_st*) const { return true; }   // the window is the region

bool CardReads::read_batch() {
    Impl& u = *p_;
    int left[kMost] = {}, open = 0;
    uint32_t pend = 0, flying = 0;
    bool ok = true;
    const auto enter = [&](uint32_t least) {
        while (pend > 0 || least > 0) {
            const long r = syscall(SYS_io_uring_enter, u.ring, pend, least, least ? kGetEvents : 0, nullptr, 0);
            if (r < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EBUSY) continue;
                return false;
            }
            pend -= std::min(pend, (uint32_t) r);
            least = 0;
        }
        return true;
    };
    const auto publish = [&](int b) {
        // a read of the card's window behind the drives' writes: they are in its memory before it answers
        (void) u.window.host()[batch_[(size_t) b].at];
        (void) u.window.host()[batch_[(size_t) b].at + batch_[(size_t) b].bytes - 1];
        state_[b].store(1, std::memory_order_release);
        --open;
    };
    const auto reap = [&] {
        uint32_t h = *u.cq_head;
        const uint32_t t = __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE);
        for (; h != t; ++h) {
            const Cqe& c = u.cqes[h & *u.cq_mask];
            const int b = (int) (c.user >> 32);
            --flying;
            if (c.res != (int32_t) (uint32_t) c.user) { ok = false; continue; }
            if (--left[b] == 0) publish(b);
        }
        __atomic_store_n(u.cq_head, h, __ATOMIC_RELEASE);
    };
    for (size_t b = 0; b < batch_.size(); ++b) left[b] = 1 << 20;   // not whole before its last piece is queued
    for (size_t b = 0; b < batch_.size() && ok; ++b) {
        const Blob& x = batch_[b];
        auto it = std::upper_bound(p_->map.begin(), p_->map.end(), x.off, [](uint64_t v, const Piece& p) { return v < p.file; });
        if (it == p_->map.begin()) return false;
        --it;
        ++open;
        int n = 0;
        for (uint64_t o = 0; o < x.bytes; ++it) {
            if (it == p_->map.end() || it->file > x.off + o) return false;
            const uint64_t skip = x.off + o - it->file, len = std::min(it->bytes - skip, x.bytes - o);
            while (flying >= kEntries) { if (!enter(1)) return false; reap(); }
            const uint32_t t = *u.sq_tail, i = t & *u.sq_mask;
            Sqe& s = u.sqes[i];
            std::memset(&s, 0, sizeof s);
            s.op = kReadFixed;
            s.fd = u.disk[it->disk];
            s.off = it->at + skip;
            s.addr = x.at + o;
            s.len = (uint32_t) len;
            s.buf = (uint16_t) it->disk;
            s.user = (uint64_t) b << 32 | (uint32_t) len;
            u.sq_array[i] = i;
            __atomic_store_n(u.sq_tail, t + 1, __ATOMIC_RELEASE);
            ++pend;
            ++flying;
            ++n;
            o += len;
            if (pend >= 8 && !enter(0)) return false;   // the first pieces are on their way while the rest are queued
        }
        left[b] += n - (1 << 20);
        if (left[b] == 0) publish((int) b);
    }
    if (!enter(0)) return false;
    while (flying > 0) {
        if (__atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE) == *u.cq_head && !enter(1)) return false;
        reap();
    }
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
