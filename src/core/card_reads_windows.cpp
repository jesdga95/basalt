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
#include <cstring>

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
    bool moved = false;
    uint64_t copies = 0;   // the last one started

    volatile uint64_t& last_word(uint64_t end) const { return *reinterpret_cast<volatile uint64_t*>(window.host() + end - 8); }

    bool through_ram(uint64_t off, uint64_t at, uint32_t bytes) {
        stage.resize(kPiece);
        if (!platform::pread_all(fd, stage.data(), bytes, off)) return false;
        std::memcpy(const_cast<uint8_t*>(window.host() + at), stage.data(), bytes);
        (void) last_word(at + bytes);   // the combined writes are on the card before it answers
        return true;
    }
};

CardReads::~CardReads() {
    stop();
    if (p_) platform::close_fd(p_->fd);
    delete p_;
}

bool CardReads::open(const std::string&, const std::string& pack, int, uint64_t bytes, std::string& err) {
    if (p_) return data_ != nullptr;
    p_ = new Impl;
    p_->fd = platform::open_fd_around_cache(pack);
    if (p_->fd < 0) { err = "cannot open " + pack; return false; }
    if (!p_->window.open(bytes, kWindow, err)) return false;
    if (!p_->reads.open(pack, const_cast<uint8_t*>(p_->window.host()), (uint32_t) p_->window.mapped(), kDepth, err)) return false;
    run_on(p_->window.device(), bytes);
    return true;
}

bool CardReads::order(CUstream_st* stream) const { return p_->window.order(stream, p_->copies); }

bool CardReads::read_batch() {
    Impl& u = *p_;
    struct Expert { uint64_t at = 0, copy = 0; int left = 0; bool out = false; };   // its window place, its last copy, pieces not yet copied
    struct Read { uint64_t off, at, to; uint32_t bytes; int blob; };
    uint64_t most = 4096;
    for (const Blob& b : batch_) most = std::max(most, (b.bytes + 4095) / 4096 * 4096);
    const int places = (int) (u.window.mapped() / most);
    if (places == 0) return false;
    std::vector<int> free;   // window places
    for (int i = places; i-- > 0;) free.push_back(i);
    std::vector<Expert> experts(batch_.size());
    std::vector<Read> reads;
    std::vector<int> landed;   // pieces in the window, not yet on their way to the region
    size_t next = 0, published = 0;
    uint64_t copied = u.window.copied();   // the last one done
    int flying = 0;
    while (copied < u.copies) { platform::cpu_relax(); copied = u.window.copied(); }   // the last batch leaves the window
    if (copied == UINT64_MAX) return false;

    // Gives window places to the next experts and starts their reads. All marks go first, so one look at the card settles that
    // they are there before the drives write.
    const auto begin = [&] {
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
        if (u.moved) {
            for (size_t i = from; i < reads.size(); ++i) {
                if (!u.through_ram(reads[i].off, reads[i].at, reads[i].bytes)) return false;
                landed.push_back((int) i);
            }
            return true;
        }
        for (size_t i = from; i < reads.size(); ++i) u.last_word(reads[i].at + reads[i].bytes) = kCardMark;
        (void) u.last_word(reads.back().at + reads.back().bytes);
        for (size_t i = from; i < reads.size(); ++i) {
            if (!u.reads.add(reads[i].off, (uint32_t) reads[i].at, reads[i].bytes, i)) return false;
            ++flying;
            if ((i - from + 1) % kStart == 0 && !u.reads.start()) return false;   // the first are on their way while the rest are queued
        }
        return u.reads.start();
    };
    const auto look = [&](const platform::RegionReads::Done& d) {
        const Read& r = reads[(size_t) d.tag];
        // this read of the window is behind the drives' writes: they are in its memory before it answers
        if (d.bytes == r.bytes && u.last_word(r.at + r.bytes) == kCardMark && !u.moved) {
            basalt::log::warn("basalt", "the card's memory was moved: file experts go through RAM from here on");
            u.moved = true;
        }
        if ((d.bytes != r.bytes || u.moved) && !u.through_ram(r.off, r.at, r.bytes)) return false;
        landed.push_back((int) d.tag);
        return true;
    };
    while (published < batch_.size()) {
        if (next < batch_.size() && !free.empty() && !begin()) return false;
        platform::RegionReads::Done done[CardWindow::kParts];
        const int n = flying > 0 ? u.reads.take(done, CardWindow::kParts, /*block=*/next == batch_.size()) : 0;
        if (n < 0) return false;
        flying -= n;
        for (int i = 0; i < n; ++i)
            if (!look(done[i])) return false;
        // what landed together is copied together; the last pieces of an expert make it visible to work behind order()
        for (size_t from = 0; from < landed.size();) {
            CardWindow::Part parts[CardWindow::kParts];
            const int some = (int) std::min<size_t>(landed.size() - from, CardWindow::kParts);
            for (int i = 0; i < some; ++i) {
                const Read& r = reads[(size_t) landed[from + (size_t) i]];
                parts[i] = {r.at, r.to, r.bytes};
            }
            while (u.copies - copied >= CardWindow::kCopies) copied = u.window.copied();   // its commands are in use
            const uint64_t number = u.window.copy(parts, some);
            if (number == 0) return false;
            u.copies = number;
            for (int i = 0; i < some; ++i, ++from) {
                const int b = reads[(size_t) landed[from]].blob;
                Expert& x = experts[(size_t) b];
                x.copy = number;
                if (--x.left > 0) continue;
                state_[b].store(1, std::memory_order_release);
                ++published;
            }
        }
        landed.clear();
        if (next < batch_.size()) {   // the rest wait for places
            copied = u.window.copied();
            for (size_t b = 0; b < next; ++b) {
                Expert& x = experts[b];
                if (x.out || x.left > 0 || x.copy > copied) continue;
                x.out = true;
                free.push_back((int) (x.at / most));
            }
        }
    }
    return true;
}

}  // namespace basalt::core
