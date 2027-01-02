// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>
#include <exception>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 256u << 10;  // split even a single routed expert across the issuing threads
constexpr int kDepth = 96;               // pieces in flight: dst-aligned pieces hold no staging buffer to wait behind
// Where a few large reads outrun many small ones: the staged piece and the pieces in flight, which bound the staging RAM,
// and the most whole pages one read lands in place, a routed expert at once.
constexpr uint32_t kLargePiece = 4u << 20;
constexpr int kLargeDepth = 8;
constexpr uint64_t kInPlace = 16ull << 20;
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
static_assert(kLargeDepth <= kDepth && kLargePiece % kAlign == 0 && kInPlace % kAlign == 0);

// A piece and the alignment its ends round out to.
constexpr size_t stage_bytes(uint32_t piece) { return (size_t) piece + kAlign; }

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

bool FileReads::open(const std::string& path, int fd, std::string& err, platform::FileCache cache,
                     platform::ReadScheduling scheduling) {
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, cache, fd, scheduling)) {
        large_ = direct_.prefers_large_reads();
        piece_ = large_ ? kLargePiece : kPiece;
        depth_ = large_ ? kLargeDepth : kDepth;
        if (direct_.needs_alignment()) {   // otherwise every piece lands in its place
            stage_ = (uint8_t*) platform::alloc_aligned(stage_bytes(piece_) * (size_t) depth_, kAlign);
            if (stage_ == nullptr) {
                err = "cannot allocate the file read buffers";
                return false;
            }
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

int FileReads::next_landed(const ReadState* states, const int* index, bool* reading, bool* landed, int n, bool wait) {
    for (;;) {
        const ReadState* first_pending = nullptr;
        int count = 0;
        for (int i = 0; i < n; ++i) {
            landed[i] = false;
            if (!reading[i]) continue;
            const ReadState& state = states[index[i]];
            switch (state.load(std::memory_order_acquire)) {
                case State::Pending:
                    if (!first_pending) first_pending = &state;
                    break;
                case State::Ready:
                    reading[i] = false;
                    landed[i] = true;
                    ++count;
                    break;
                case State::Failed:
                    return -1;
            }
        }
        if (count > 0 || !first_pending || !wait) return count;
        if (std::string err; !wait_one(*first_pending, err)) return -1;
    }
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

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) {
        const bool landed = b.bytes == 0 || platform::pread_all(fd_, b.dst, b.bytes, b.off);
        complete(b, landed);
        ok = ok && landed;
    }
    return ok;
}

// Each blob in pieces split at page boundaries. If the file needs no alignment, a piece's exact bytes land in their place.
// Otherwise a piece rounds out to whole pages: one that cannot land in place goes to a staging buffer, its wanted bytes
// are copied to their place and the buffer takes the next piece.
// With large reads, a blob that lies in its page as its destination does has only its first and last page staged: the
// whole pages between them land in place, in as few reads as they fit.
// A blob is ready only if all its pieces land.
// A piece the direct read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress(blobs.size());
    const bool aligned = direct_.needs_alignment();
    pieces_.clear();
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
        if (b.bytes == 0) { complete(b, true); continue; }
        const uint64_t end = b.off + b.bytes, whole_end = end / kAlign * kAlign;
        const bool in_place = large_ && (b.off - reinterpret_cast<uintptr_t>(b.dst)) % kAlign == 0;
        for (uint64_t at = b.off / kAlign * kAlign, to = 0; at < end; at = to) {
            to = at + piece_;
            if (in_place) to = at >= b.off && at < whole_end ? std::min(at + kInPlace, whole_end) : at + kAlign;
            const uint64_t lo = std::max(at, b.off), hi = std::min(to, end);
            const uint64_t from = aligned ? at : lo;
            const uint64_t stop = aligned ? (hi + kAlign - 1) / kAlign * kAlign : hi;
            uint8_t* dst = b.dst + (lo - b.off);
            // the read is exactly the wanted bytes and dst may take it: land the piece in its slot, no staging copy
            const bool direct = from == lo && stop == hi &&
                                (!aligned || (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0);
            pieces_.push_back({from, (uint32_t) (stop - from), (uint32_t) (lo - from), (uint32_t) (hi - lo), dst, direct, i});
            ++progress[i].pending;
        }
    }
    bool ok = true;
    const auto landed = [&](const Piece& p, bool success) {
        Progress& b = progress[p.blob];
        b.ok = b.ok && success;
        ok = ok && success;
        if (--b.pending == 0) complete(blobs[p.blob], b.ok);
    };
    const auto by_cache = [&](const Piece& p) { landed(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip)); };
    const size_t stage = stage_bytes(piece_);
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};   // of the first depth_ entries, as in the arrays below
    bool active[kDepth] = {};
    std::string err;
    // Queue the free destinations together. A partial submission owns exactly its accepted prefix.
    int free_buf[kDepth];
    int available = depth_;
    for (int i = 0; i < depth_; ++i) free_buf[i] = i;
    const auto refill = [&]() {
        while (available && next < pieces_.size()) {
            platform::ReadRequest requests[kDepth];
            const size_t count = std::min((size_t) available, pieces_.size() - next);
            for (size_t j = 0; j < count; ++j) {
                const int buf = free_buf[available - 1 - (int) j];
                const Piece& pc = pieces_[next + j];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * stage;
                requests[j] = {pc.at, into, pc.length, (uint64_t) buf};
            }
            const size_t queued = direct_.submit_batch(requests, count, err);
            for (size_t j = 0; j < queued; ++j) {
                const int buf = free_buf[--available];
                piece_of[buf] = (int) next++;
                active[buf] = true;
                ++in_flight;
            }
            if (queued < count) by_cache(pieces_[next++]);
        }
    };
    refill();
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < depth_; ++buf) {
                if (active[buf]) {
                    by_cache(pieces_[(size_t) piece_of[buf]]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) depth_) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            --in_flight;
            if (done[c].ok && p.direct && done[c].bytes == p.length) landed(p, true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * stage + p.skip, p.copy);
                landed(p, true);
            }
            else by_cache(p);
            free_buf[available++] = buf;
        }
        refill();
    }
    return ok;
}

}  // namespace basalt::core
