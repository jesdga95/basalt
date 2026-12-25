// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 1u << 20;    // one unbuffered read
constexpr int kDepth = 32;               // pieces in flight: dst-aligned pieces hold no staging buffer to wait behind
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere) {
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, mapped_elsewhere)) {
        stage_ = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
        if (stage_ == nullptr) {
            err = "cannot allocate the file read buffers";
            return false;
        }
    } else {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_ = blobs;
        for (const Blob& blob : batch_)
            if (blob.state) blob.state->store(State::Pending, std::memory_order_relaxed);
        ready_ = true;
        done_ = false;
        landed_.store(0, std::memory_order_relaxed);
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

bool FileReads::wait_one(const ReadState& state, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_ || state.load(std::memory_order_acquire) != State::Pending; });
    if (state.load(std::memory_order_acquire) == State::Ready) return true;
    err = "cannot read an expert from the pack";
    return false;
}

void FileReads::complete(const Blob& blob, bool ok) {
    if (!blob.state) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        blob.state->store(ok ? State::Ready : State::Failed, std::memory_order_release);
    }
    cv_.notify_all();
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
    }
}

// The buffered fallback publishes the same landed ranges as the direct path, so an expert still on its way to a card
// scratch place can be copied as soon as its whole blob lands. A blob longer than one piece field is read in pieces.
bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    constexpr uint64_t kMostPiece = ~(uint32_t) 0;
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress(blobs.size());
    pieces_.clear();
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
        if (b.bytes == 0) { complete(b, true); continue; }
        for (uint64_t at = 0; at < b.bytes; at += kMostPiece) {
            const uint32_t n = (uint32_t) std::min<uint64_t>(kMostPiece, b.bytes - at);
            pieces_.push_back({b.off + at, 0, 0, n, b.dst + at, false, i});
            ++progress[i].pending;
        }
    }
    order_.assign(pieces_.size(), 0);
    bool ok = true;
    int n_landed = 0;
    for (size_t i = 0; i < pieces_.size(); ++i) {
        const Piece& p = pieces_[i];
        const bool landed = platform::pread_all(fd_, p.dst, p.copy, p.at);
        Progress& b = progress[p.blob];
        b.ok = b.ok && landed;
        ok = ok && landed;
        if (landed) {
            order_[(size_t) n_landed] = (int) i;
            landed_.store(++n_landed, std::memory_order_release);
        }
        if (--b.pending == 0) complete(blobs[p.blob], b.ok);
    }
    return ok;
}

// Each blob in aligned pieces; a landed piece's wanted bytes are copied to their place and its buffer takes the next piece.
// A blob is ready only if all its pieces land.
// A piece the unbuffered read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress(blobs.size());
    pieces_.clear();
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
        if (b.bytes == 0) { complete(b, true); continue; }
        const uint64_t end = b.off + b.bytes;
        for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
            const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
            const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
            uint8_t* dst = b.dst + (lo - b.off);
            // the O_DIRECT contract holds: land the piece in its slot, no staging copy
            const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
            pieces_.push_back({at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct, i});
            ++progress[i].pending;
        }
    }
    order_.assign(pieces_.size(), 0);
    bool ok = true;
    int n_landed = 0;
    const auto landed = [&](size_t i, bool success) {
        const Piece& p = pieces_[i];
        Progress& b = progress[p.blob];
        b.ok = b.ok && success;
        ok = ok && success;
        if (--b.pending == 0) complete(blobs[p.blob], b.ok);
        order_[(size_t) n_landed] = (int) i;
        landed_.store(++n_landed, std::memory_order_release);
    };
    const auto by_cache = [&](size_t i) {
        const Piece& p = pieces_[i];
        landed(i, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip));
    };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};
    bool active[kDepth] = {};
    std::string err;
    const auto submit = [&](int buf) {
        while (next < pieces_.size()) {
            const size_t i = next++;
            const Piece& pc = pieces_[i];
            uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
            if (direct_.submit(pc.at, into, pc.length, (uint64_t) buf, err)) {
                piece_of[buf] = (int) i;
                active[buf] = true;
                ++in_flight;
                return;
            }
            by_cache(i);
        }
    };
    for (int buf = 0; buf < kDepth; ++buf) submit(buf);
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf) {
                if (active[buf]) {
                    by_cache((size_t) piece_of[buf]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(next++);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            --in_flight;
            if (done[c].ok && p.direct && done[c].bytes == p.length) landed((size_t) piece_of[buf], true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                landed((size_t) piece_of[buf], true);
            }
            else by_cache((size_t) piece_of[buf]);
            submit(buf);
        }
    }
    return ok;
}

}  // namespace basalt::core
