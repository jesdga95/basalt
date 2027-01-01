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
constexpr int kPrefetchDepth = 8;        // lower in-flight depth for speculative prefetch so cancel aborts quickly without saturating NVMe
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        cancel_prefetch();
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

bool FileReads::open(const std::string& path, int fd, std::string& err, platform::FileCache cache) {
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, cache, fd)) {
        if (direct_.needs_alignment()) {   // otherwise every piece lands in its place
            stage_ = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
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

uint64_t FileReads::start_prefetch(const std::vector<Blob>& blobs) {
    if (blobs.empty() || !thread_.joinable()) return 0;
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        gen = ++prefetch_submit_gen_;
        PrefetchItem item{gen, blobs};
        for (const Blob& b : item.blobs)
            if (b.state) b.state->store(State::Pending, std::memory_order_relaxed);
        prefetch_queue_.push_back(std::move(item));
    }
    cv_.notify_all();
    return gen;
}

void FileReads::wait_prefetch(uint64_t gen) {
    if (gen == 0 || prefetch_done_gen_.load(std::memory_order_acquire) >= gen) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return prefetch_done_gen_.load(std::memory_order_acquire) >= gen; });
}

void FileReads::cancel_prefetch() {
    if (!thread_.joinable()) return;
    std::unique_lock<std::mutex> lk(mu_);
    uint64_t target_gen = 0;
    while (!prefetch_queue_.empty()) {
        PrefetchItem dropped = std::move(prefetch_queue_.front());
        prefetch_queue_.pop_front();
        target_gen = std::max(target_gen, dropped.gen);
        for (const Blob& b : dropped.blobs)
            if (b.state) b.state->store(State::Failed, std::memory_order_release);
    }
    if (prefetch_running_) {
        prefetch_cancel_all_.store(true, std::memory_order_release);
        cv_.wait(lk, [&] { return !prefetch_running_; });
        prefetch_cancel_all_.store(false, std::memory_order_release);
    }
    if (target_gen > 0 && prefetch_done_gen_.load(std::memory_order_relaxed) < target_gen) {
        prefetch_done_gen_.store(target_gen, std::memory_order_release);
        cv_.notify_all();
    }
}

bool FileReads::wait_one(const ReadState& state, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
        const bool idle = done_ && prefetch_queue_.empty() && !prefetch_running_;
        return idle || state.load(std::memory_order_acquire) != State::Pending;
    });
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

int FileReads::next_landed(const ReadState* const* states, bool* reading, bool* landed, int n, bool wait) {
    for (;;) {
        const ReadState* first_pending = nullptr;
        int count = 0;
        for (int i = 0; i < n; ++i) {
            landed[i] = false;
            if (!reading[i]) continue;
            const ReadState& state = *states[i];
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
        cv_.wait(lk, [&] { return quit_ || ready_ || !prefetch_queue_.empty(); });
        if (quit_) return;
        if (ready_) {
            ready_ = false;
            std::vector<Blob> cur = std::move(batch_);
            lk.unlock();
            const bool ok = direct_.is_open() ? read_direct(cur, false) : read_buffered(cur, false);
            lk.lock();
            ok_ = ok;
            done_ = true;
            cv_.notify_all();
        } else if (!prefetch_queue_.empty()) {
            PrefetchItem item = std::move(prefetch_queue_.front());
            prefetch_queue_.pop_front();
            prefetch_running_ = true;
            lk.unlock();
            if (direct_.is_open()) (void) read_direct(item.blobs, true);
            else (void) read_buffered(item.blobs, true);
            lk.lock();
            prefetch_running_ = false;
            if (prefetch_done_gen_.load(std::memory_order_relaxed) < item.gen)
                prefetch_done_gen_.store(item.gen, std::memory_order_release);
            cv_.notify_all();
        }
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs, bool speculative) {
    const auto canceled = [&](const Blob& b) {
        return speculative && (prefetch_cancel_all_.load(std::memory_order_acquire) ||
                               (b.cancel && b.cancel->load(std::memory_order_acquire)));
    };
    bool ok = true;
    for (const Blob& b : blobs) {
        if (canceled(b)) {
            complete(b, false);
            ok = false;
            continue;
        }
        bool landed = true;
        if (b.bytes > 0) {
            if (!speculative) {
                landed = platform::pread_all(fd_, b.dst, b.bytes, b.off);
            } else {
                for (uint64_t off = 0; off < b.bytes; off += kPiece) {
                    if (canceled(b)) { landed = false; break; }
                    const uint64_t n = std::min<uint64_t>(kPiece, b.bytes - off);
                    if (!platform::pread_all(fd_, b.dst + off, n, b.off + off)) { landed = false; break; }
                }
            }
        }
        complete(b, landed);
        ok = ok && landed;
    }
    return ok;
}

// Each blob in pieces split at page boundaries. If the file needs no alignment, a piece's exact bytes land in their place.
// Otherwise a piece rounds out to whole pages: one that cannot land in place goes to a staging buffer, its wanted bytes
// are copied to their place and the buffer takes the next piece.
// A blob is ready only if all its pieces land.
// A piece the direct read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs, bool speculative) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    const auto is_canceled = [&](size_t idx) {
        if (!speculative) return false;
        if (prefetch_cancel_all_.load(std::memory_order_acquire)) return true;
        const Blob& b = blobs[idx];
        return b.cancel && b.cancel->load(std::memory_order_acquire);
    };
    std::vector<Progress> progress(blobs.size());
    const bool aligned = direct_.needs_alignment();
    pieces_.clear();
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
        if (is_canceled(i)) { complete(b, false); continue; }
        if (b.bytes == 0) { complete(b, true); continue; }
        const uint64_t end = b.off + b.bytes;
        for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
            const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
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
    const auto by_cache = [&](const Piece& p) {
        if (is_canceled(p.blob)) { landed(p, false); return; }
        landed(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip));
    };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};
    bool active[kDepth] = {};
    std::string err;
    // Queue the free destinations together. A partial submission owns exactly its accepted prefix.
    const int depth_cap = speculative ? kPrefetchDepth : kDepth;
    int free_buf[kDepth];
    int available = kDepth;
    for (int i = 0; i < kDepth; ++i) free_buf[i] = i;
    const auto refill = [&]() {
        while (in_flight < depth_cap && available && next < pieces_.size()) {
            platform::ReadRequest requests[kDepth];
            size_t batch_idx[kDepth];
            size_t count = 0;
            const size_t room = (size_t) std::min(available, depth_cap - in_flight);
            while (count < room && next < pieces_.size()) {
                if (is_canceled(pieces_[next].blob)) {
                    landed(pieces_[next++], false);
                    continue;
                }
                const int buf = free_buf[available - 1 - (int) count];
                const Piece& pc = pieces_[next];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
                requests[count] = {pc.at, into, pc.length, (uint64_t) buf};
                batch_idx[count] = next++;
                ++count;
            }
            if (count == 0) break;
            const size_t queued = direct_.submit_batch(requests, count, err);
            for (size_t j = 0; j < queued; ++j) {
                const int buf = free_buf[--available];
                piece_of[buf] = (int) batch_idx[j];
                active[buf] = true;
                ++in_flight;
            }
            if (queued < count) {
                const size_t fail_idx = batch_idx[queued];
                by_cache(pieces_[fail_idx]);
                next = fail_idx + 1;
            }
        }
    };
    refill();
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf) {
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
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            --in_flight;
            if (is_canceled(p.blob)) landed(p, false);
            else if (done[c].ok && p.direct && done[c].bytes == p.length) landed(p, true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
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
