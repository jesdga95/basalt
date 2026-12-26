// src/core/card_reads_windows.cpp - CardReads by an I/O ring from the pack file, see include/basalt/core/card_reads.hpp.
//
// The drives write an expert into the window, and the card copies it from there to its place (CardWindow says why).
//
// The ring locks the window's pages once, by their place on the bus. Windows may still move the memory behind them when
// programs ask for more than the card has, and a drive would then write where the window was. So a mark goes into the end of
// every piece before its read. A mark still there afterwards means that the read landed elsewhere: the piece is then read again
// through RAM, and so is everything after it.
#include "card_reads_internal.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/region_reads.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <memory>
#include <new>

namespace basalt::core {
namespace {
constexpr uint32_t kPiece = 1u << 20;
constexpr uint32_t kDepth = 1024;
constexpr uint64_t kWindow = 72ull << 20;   // the experts that are on their way at a time
constexpr size_t kStart = 4;                // reads the ring takes at a time
}  // namespace

struct CardReads::Impl {
    CardWindow window;
    platform::RegionReads reads;   // before the window goes: it holds the window's pages
    std::vector<uint8_t> stage;
    int fd = -1;
    uint64_t pack_bytes = 0;
    bool moved = false;
    bool broken = false;
    uint64_t copies = 0;   // the last one started

    ~Impl() {
        if (fd >= 0) platform::close_fd(fd);
        fd = -1;
    }

    volatile uint64_t& last_word(uint64_t end) const { return *reinterpret_cast<volatile uint64_t*>(window.host() + end - 8); }

    bool through_ram(uint64_t off, uint64_t at, uint32_t bytes) {
        const uint64_t mapped = window.mapped();
        if (fd < 0 || bytes == 0 || bytes > kPiece || (uint64_t) bytes > stage.size()) return false;
        if (off % 512 != 0 || bytes % 512 != 0) return false;
        if (at > mapped || bytes > mapped - at) return false;
        if (pack_bytes == 0 || off > pack_bytes || bytes > pack_bytes - off) return false;
        if (!platform::pread_all(fd, stage.data(), bytes, off)) return false;
        std::memcpy(const_cast<uint8_t*>(window.host() + at), stage.data(), bytes);
        (void) last_word(at + bytes);   // the combined writes are on the card before it answers
        return true;
    }
};

CardReads::~CardReads() {
    stop();
    delete p_;
    p_ = nullptr;
    data_ = nullptr;
}

bool CardReads::open(const std::string&, const std::string& pack, int, uint64_t bytes, std::string& err) {
    if (data_ || p_) return data_ != nullptr;
    uint64_t pack_bytes = 0;
    if (!platform::file_size(pack, pack_bytes) || pack_bytes == 0) { err = "cannot size " + pack; return false; }
    if (bytes == 0 || bytes % 512 != 0) { err = "the region is not a non-empty sector multiple"; return false; }
    std::unique_ptr<Impl> u;
    try {
        u.reset(new Impl);
    } catch (const std::bad_alloc&) {
        err = "cannot make the I/O ring reads: out of memory";
        return false;
    }
    u->fd = platform::open_fd_around_cache(pack);
    if (u->fd < 0) { err = "cannot open " + pack; return false; }
    if (!u->window.open(bytes, kWindow, err)) return false;
    const uint64_t mapped = u->window.mapped();
    if (u->window.host() == nullptr || mapped == 0 || mapped > UINT32_MAX) { err = "Vulkan: the window is not mapped"; return false; }
    if (!u->reads.open(pack, const_cast<uint8_t*>(u->window.host()), (uint32_t) mapped, kDepth, err)) return false;
    try {
        u->stage.resize(kPiece);
    } catch (const std::bad_alloc&) {
        err = "cannot make the staging buffer: out of memory";
        return false;
    }
    u->pack_bytes = pack_bytes;
    p_ = u.release();
    pack_bytes_ = pack_bytes;
    run_on(p_->window.device(), bytes);
    return true;
}

bool CardReads::order(CUstream_st* stream) const {
    if (!p_) return false;
    return p_->window.order(stream, p_->copies);
}

bool CardReads::read_batch() {
    if (!p_) return false;
    Impl& u = *p_;
    if (u.broken) return false;

    const uint64_t mapped = u.window.mapped();
    const uint64_t region = bytes_;
    const uint64_t pack_bytes = pack_bytes_;
    if (u.window.host() == nullptr || mapped == 0 || mapped > UINT32_MAX) return false;
    if (region == 0 || pack_bytes == 0 || batch_.size() > (size_t) kMost) return false;

    // Every blob and the window place it needs, before any read is submitted.
    uint64_t most = 4096;
    size_t max_reads = 0;
    for (const Blob& b : batch_) {
        if (b.bytes == 0 || b.off % 512 != 0 || b.bytes % 512 != 0 || b.at % 512 != 0) return false;
        if (b.off > pack_bytes || b.bytes > pack_bytes - b.off) return false;
        if (b.at > region || b.bytes > region - b.at) return false;
        if (b.bytes > UINT64_MAX - 4095) return false;
        const uint64_t rounded = (b.bytes + 4095) / 4096 * 4096;
        if (rounded == 0 || rounded > mapped) return false;
        most = std::max(most, rounded);
        const size_t pieces = (size_t) ((b.bytes + kPiece - 1) / kPiece);
        if (max_reads > (size_t) -1 - pieces) return false;
        max_reads += pieces;
    }
    if (most > mapped) return false;
    const uint64_t place_count = mapped / most;
    if (place_count == 0 || place_count > (uint64_t) INT_MAX) return false;
    const int places = (int) place_count;

    struct Expert { uint64_t at = 0, copy = 0; int left = 0; bool out = false; };   // its window place, its last copy, pieces not yet copied
    struct Read { uint64_t off, at, to; uint32_t bytes; int blob; };
    std::vector<int> free;   // window places
    std::vector<Expert> experts;
    std::vector<Read> reads;
    std::vector<int> landed;   // pieces in the window, not yet on their way to the region
    try {
        free.reserve((size_t) places + 1);
        for (int i = places; i-- > 0;) free.push_back(i);
        experts.resize(batch_.size());
        reads.reserve(max_reads + 1);
        landed.reserve(max_reads + 1);
    } catch (const std::bad_alloc&) {
        return false;
    }

    size_t next = 0, published = 0;
    uint64_t copied = 0;
    int flying = 0, queued = 0;

    const auto refresh_copies = [&]() -> bool {
        const uint64_t done = u.window.copied();
        if (done == UINT64_MAX) return false;
        copied = done <= u.copies ? done : u.copies;
        return true;
    };
    const auto wait_copies = [&](uint64_t upto) -> bool {
        for (;;) {
            if (!refresh_copies()) return false;
            if (copied >= upto) return true;
            platform::cpu_relax();
        }
    };
    if (!wait_copies(u.copies)) { u.broken = true; return false; }   // the last batch leaves the window

    // On a run-time failure, accepted reads are drained and started copies are let finish before returning false. An I/O ring
    // that stops answering cannot be drained; the destructor closes it. Unsent reads are left with the ring and never started.
    const auto cleanup = [&](bool ring_bad) {
        u.broken = true;
        bool bad = ring_bad;
        if (!bad) {
            platform::RegionReads::Done d{};
            while (flying > 0) {
                const int n = u.reads.take(&d, 1, true);
                if (n <= 0) { bad = true; break; }
                flying -= n;
            }
        }
        for (;;) {
            if (!refresh_copies()) { bad = true; break; }
            if (copied >= u.copies) break;
            platform::cpu_relax();
        }
        (void) bad;
        (void) queued;
    };

    const auto begin = [&]() -> bool {
        const size_t from = reads.size();
        for (; next < batch_.size() && !free.empty(); ++next) {
            Expert& x = experts[next];
            const Blob& b = batch_[next];
            x.at = (uint64_t) free.back() * most;
            free.pop_back();
            for (uint64_t o = 0; o < b.bytes; o += kPiece, ++x.left)
                reads.push_back({b.off + o, x.at + o, b.at + o, (uint32_t) std::min<uint64_t>(kPiece, b.bytes - o), (int) next});
        }
        if (reads.size() == from) return true;
        for (size_t i = from; i < reads.size(); ++i) {
            const Read& r = reads[i];
            if (r.bytes == 0 || r.bytes > kPiece || r.at % 512 != 0 || r.to % 512 != 0 || r.bytes % 512 != 0) return false;
            if (r.at > mapped || r.bytes > mapped - r.at) return false;
            if (r.to > region || r.bytes > region - r.to) return false;
            if (r.off > pack_bytes || r.bytes > pack_bytes - r.off) return false;
        }
        if (u.moved) {
            for (size_t i = from; i < reads.size(); ++i) {
                const Read& r = reads[i];
                if (!u.through_ram(r.off, r.at, r.bytes)) return false;
                landed.push_back((int) i);
            }
            return true;
        }
        for (size_t i = from; i < reads.size(); ++i) u.last_word(reads[i].at + reads[i].bytes) = kCardMark;
        (void) u.last_word(reads.back().at + reads.back().bytes);
        std::atomic_thread_fence(std::memory_order_release);
        for (size_t i = from; i < reads.size(); ++i) {
            const Read& r = reads[i];
            if (!u.reads.add(r.off, (uint32_t) r.at, r.bytes, (uint64_t) i)) return false;
            ++queued;
            if ((i - from + 1) % kStart == 0) {
                if (!u.reads.start()) return false;
                flying += queued;
                queued = 0;
            }
        }
        if (queued > 0) {
            if (!u.reads.start()) return false;
            flying += queued;
            queued = 0;
        }
        return true;
    };

    const auto look = [&](const platform::RegionReads::Done& d) -> bool {
        if (d.tag >= reads.size()) return false;
        const Read& r = reads[(size_t) d.tag];
        if (r.bytes == 0 || r.bytes > kPiece || r.at % 512 != 0 || r.to % 512 != 0 || r.bytes % 512 != 0) return false;
        if (r.at > mapped || r.bytes > mapped - r.at) return false;
        if (r.to > region || r.bytes > region - r.to) return false;
        if (r.off > pack_bytes || r.bytes > pack_bytes - r.off) return false;
        const bool mark_left = u.last_word(r.at + r.bytes) == kCardMark;
        if (d.bytes == r.bytes && mark_left && !u.moved) {
            basalt::log::warn("basalt", "the card's memory was moved: file experts go through RAM from here on");
            u.moved = true;
        }
        if (d.bytes != r.bytes || mark_left || u.moved) {
            if (!u.through_ram(r.off, r.at, r.bytes)) return false;
        }
        landed.push_back((int) d.tag);
        return true;
    };

    while (published < batch_.size()) {
        if (next < batch_.size() && !free.empty()) {
            if (!begin()) { cleanup(false); return false; }
        }
        platform::RegionReads::Done done[CardWindow::kParts];
        const int n = flying > 0 ? u.reads.take(done, CardWindow::kParts, next == batch_.size()) : 0;
        if (n < 0 || n > CardWindow::kParts) { cleanup(true); return false; }
        flying -= n;
        for (int i = 0; i < n; ++i)
            if (!look(done[i])) { cleanup(false); return false; }

        for (size_t from = 0; from < landed.size();) {
            CardWindow::Part parts[CardWindow::kParts];
            const int some = (int) std::min<size_t>(landed.size() - from, CardWindow::kParts);
            for (int i = 0; i < some; ++i) {
                const Read& r = reads[(size_t) landed[from + (size_t) i]];
                parts[i] = {r.at, r.to, r.bytes};
            }
            while (u.copies - copied >= (uint64_t) CardWindow::kCopies)
                if (!wait_copies(u.copies - (uint64_t) (CardWindow::kCopies - 1))) { cleanup(false); return false; }
            const uint64_t number = u.window.copy(parts, some);
            if (number == 0) { cleanup(false); return false; }
            u.copies = number;
            for (int i = 0; i < some; ++i, ++from) {
                const int b = reads[(size_t) landed[from]].blob;
                if (b < 0 || (size_t) b >= experts.size()) { cleanup(false); return false; }
                Expert& x = experts[(size_t) b];
                x.copy = number;
                if (--x.left > 0) continue;
                if (x.left < 0) { cleanup(false); return false; }
                state_[b].store(1, std::memory_order_release);
                ++published;
            }
        }
        landed.clear();
        if (next < batch_.size()) {   // the rest wait for places
            if (!refresh_copies()) { cleanup(false); return false; }
            for (size_t b = 0; b < next; ++b) {
                Expert& x = experts[b];
                if (x.out || x.left > 0 || x.copy == 0 || x.copy > copied) continue;
                x.out = true;
                free.push_back((int) (x.at / most));
            }
        }
        if (n == 0) platform::cpu_relax();
    }
    return true;
}

}  // namespace basalt::core
