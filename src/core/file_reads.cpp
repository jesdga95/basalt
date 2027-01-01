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
constexpr int kReaders = 16;             // threads issuing the reads: 16 per queue keeps either disk of a mirror pair at its 8-thread peak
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
    for (int d = 0; d < kDisks; ++d) {
        direct_[d].close();
        platform::free_aligned(stage_[d]);
    }
}

namespace {

// A copy must reproduce the original's bytes in lo .. hi: one that drifted would read wrong weights from a
// disk that never reports an error. Aligned blocks sampled across the range, read through the two
// descriptors and compared. A few hundred KiB per check, on the file cache, off the decode path. Outside the
// range the copy may even be truncated: nothing reads it there, and its size was checked before this.
bool sample_range(int pack_fd, int mfd, uint64_t lo, uint64_t hi, std::string& why) {
    if (hi <= lo + 20480) return true;   // too short for samples to say more than the size check already did
    uint8_t x[4096], y[4096];
    constexpr size_t kSamples = 20;
    bool same = true;
    for (size_t i = 0; i < kSamples && same; ++i) {
        const uint64_t off = i + 1 == kSamples ? hi - sizeof x : lo + (hi - lo) * (i + 1) / (kSamples + 1);
        same = platform::pread_all(pack_fd, x, sizeof x, off) && platform::pread_all(mfd, y, sizeof y, off) &&
               std::memcmp(x, y, sizeof x) == 0;
        if (!same) why = "at byte " + std::to_string(off) + " its bytes differ from the original's";
    }
    return same;
}

}  // namespace

// The holder for readers outside the queue; the same verdict the queue reaches at open, reached once here.
MirrorFile::~MirrorFile() {
    if (fd_ >= 0) platform::close_fd(fd_);
}

MirrorFile::MirrorFile(MirrorFile&& o) noexcept : fd_(o.fd_), lo_(o.lo_), hi_(o.hi_), extent_(o.extent_) {
    o.fd_ = -1;
}

MirrorFile& MirrorFile::operator=(MirrorFile&& o) noexcept {
    if (this != &o) {
        if (fd_ >= 0) platform::close_fd(fd_);
        fd_ = o.fd_;
        lo_ = o.lo_;
        hi_ = o.hi_;
        extent_ = o.extent_;
        o.fd_ = -1;
    }
    return *this;
}

bool MirrorFile::check(int pack_fd, const std::string& pack_path, const std::string& mirror_path, uint64_t lo,
                       uint64_t hi, std::string& why, uint64_t extent) {
    if (fd_ >= 0) return true;   // the verdict of the first check stands; re-checking costs nothing
    extent_ = extent ? extent : kDefaultExtent;
    uint64_t h = hi;
    if (h == 0) {
        uint64_t fsz = 0;
        if (!platform::file_size(pack_path, fsz) || fsz == 0) {
            why = "the original's size is unknown";
            return false;
        }
        h = fsz;
    }
    const uint64_t need = (h + kAlign - 1) / kAlign * kAlign;   // a read's last piece rounds up to an aligned end
    uint64_t msz = 0;
    const int mfd = platform::open_fd_utf8(mirror_path);
    if (mfd < 0) why = "it cannot be opened";
    else if (!platform::file_size(mirror_path, msz) || msz == 0) {
        platform::close_fd(mfd);
        why = "it cannot be opened";
    } else if (msz < need) {
        platform::close_fd(mfd);
        why = "it holds " + std::to_string(msz) + " bytes and the reads reach " + std::to_string(need);
    } else if (!sample_range(pack_fd, mfd, lo, h, why)) {
        platform::close_fd(mfd);
    } else {
        fd_ = mfd;
        lo_ = lo;
        hi_ = h;
        return true;
    }
    return false;
}

bool FileReads::open(const std::string& path, int fd, std::string& err, platform::FileCache cache,
                     const std::string& mirror_path, uint64_t mirror_lo, uint64_t mirror_hi) {
    fd_ = fd;
    std::string why;
    if (direct_[0].open(path, why, kReaders, cache, fd)) {
        if (direct_[0].needs_alignment()) {   // otherwise every piece lands in its place
            stage_[0] = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
            if (stage_[0] == nullptr) {
                err = "cannot allocate the file read buffers";
                return false;
            }
        }
        if (!mirror_path.empty()) {
            std::string mwhy;
            // only the mirror_lo .. mirror_hi bytes of the copy are read (a tier's experts section; the default
            // 0, 0: the whole file), so the copy may be a shorter file that stops just past the range - the last
            // piece of a read rounds up to the aligned end, which is what the copy must still hold
            uint64_t hi = mirror_hi;
            if (hi == 0 && !platform::file_size(path, hi)) hi = 0;
            const uint64_t need = hi ? (hi + kAlign - 1) / kAlign * kAlign : 0;
            uint64_t msz = 0;
            bool fits = false;
            if (need == 0) mwhy = "the range to read from it is unknown";
            else if (!platform::file_size(mirror_path, msz) || msz == 0) mwhy = "it cannot be opened";
            else if (msz < need) {
                mwhy = "it holds " + std::to_string(msz) + " bytes and the expert reads reach " + std::to_string(need);
            } else fits = mirror_matches(mirror_lo, hi, mirror_path, mwhy);
            if (!fits) {
                basalt::log::warn("basalt", "expert mirror %s refused: %s (the pack's disk reads alone)",
                                  mirror_path.c_str(), mwhy.c_str());
            } else if (!direct_[1].open(mirror_path, mwhy, kReaders, platform::FileCache::Bypass)) {
                basalt::log::warn("basalt", "expert mirror %s cannot be read unbuffered: %s (the pack's disk reads alone)",
                                  mirror_path.c_str(), mwhy.c_str());
            } else {
                bool ready = true;
                if (direct_[1].needs_alignment()) {   // the copy needs the same alignment its original did
                    stage_[1] = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
                    if (stage_[1] == nullptr) {
                        ready = false;
                        direct_[1].close();
                        basalt::log::warn("basalt", "cannot allocate the expert mirror's read buffers (the pack's disk reads alone)");
                    }
                }
                if (ready) {
                    mirror_.store(true, std::memory_order_relaxed);
                    basalt::log::info("basalt", "expert reads split over %s and its mirror %s",
                                      path.c_str(), mirror_path.c_str());
                }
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
        const bool ok = direct_[0].is_open() ? read_direct(batch_) : read_buffered(batch_);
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

// The copy must reproduce the pack's bytes in lo .. hi: a copy that drifted would read wrong weights from a disk
// that never reports an error. Aligned blocks sampled across the range, read through the pack's descriptor and the
// copy's own, and compared. A few hundred KiB at open, on the file cache, off the decode path. Outside the range
// the copy may even be truncated: nothing reads it there, and its size was checked against the range before this.
bool FileReads::mirror_matches(uint64_t lo, uint64_t hi, const std::string& mirror_path, std::string& why) const {
    if (hi <= lo + 20480) return true;   // too short for samples to say more than the size check already did
    const int mfd = platform::open_fd_utf8(mirror_path);
    if (mfd < 0) {
        why = "it cannot be opened";
        return false;
    }
    const bool same = sample_range(fd_, mfd, lo, hi, why);
    platform::close_fd(mfd);
    return same;
}

// Each blob in pieces split at page boundaries. If the file needs no alignment, a piece's exact bytes land in their place.
// Otherwise a piece rounds out to whole pages: one that cannot land in place goes to a staging buffer, its wanted bytes
// are copied to their place and the buffer takes the next piece.
// A blob is ready only if all its pieces land.
// A piece the direct read fails goes through the file cache. With a mirror, the pieces alternate between the two
// copies' queues (piece i of the batch belongs to queue i % 2), so both disks work on every batch, including a batch
// of one expert; the queues never speak to each other - a completion arrives on the queue it was submitted to.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress(blobs.size());
    const bool aligned = direct_[0].needs_alignment();
    pieces_.clear();
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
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
    const auto by_cache = [&](const Piece& p) { landed(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip)); };

    // a piece that cannot go through a queue reads through the file cache, off the pack's descriptor: the bytes are
    // the pack's wherever they come from, so this serves either queue's pieces unchanged; it reports through the
    // same blob progress as a queue completion does, so a blob is ready exactly when all of its pieces landed
    const int disks = mirror_.load(std::memory_order_relaxed) && direct_[1].is_open() ? kDisks : 1;
    std::vector<int> pending[kDisks];   // piece indexes each queue still owes, in batch order
    pending[0].reserve(pieces_.size());
    if (disks > 1) pending[1].reserve(pieces_.size());
    for (size_t i = 0; i < pieces_.size(); ++i) pending[i % disks].push_back((int) i);

    size_t pos[kDisks] = {};
    int in_flight[kDisks] = {};
    int piece_of[kDisks][kDepth];
    bool active[kDisks][kDepth] = {};
    uint64_t sub_us[kDisks][kDepth] = {};
    for (int d = 0; d < kDisks; ++d)
        for (int buf = 0; buf < kDepth; ++buf) {
            piece_of[d][buf] = -1;
            sub_us[d][buf] = 0;
        }
    std::string err;
    // Queue the free destinations together, per queue. A partial submission owns exactly its accepted prefix.
    int free_buf[kDisks][kDepth];
    int available[kDisks] = {};
    for (int d = 0; d < kDisks; ++d) {
        available[d] = kDepth;
        for (int i = 0; i < kDepth; ++i) free_buf[d][i] = i;
    }
    const auto refill = [&](int d) {
        while (available[d] && pos[d] < pending[d].size()) {
            platform::ReadRequest requests[kDepth];
            const size_t count = std::min((size_t) available[d], pending[d].size() - pos[d]);
            for (size_t j = 0; j < count; ++j) {
                const int buf = free_buf[d][available[d] - 1 - (int) j];
                const Piece& pc = pieces_[(size_t) pending[d][pos[d] + j]];
                uint8_t* into = pc.direct ? pc.dst : stage_[d] + (size_t) buf * kStage;
                requests[j] = {pc.at, into, pc.length, (uint64_t) buf};
            }
            const size_t queued = direct_[d].submit_batch(requests, count, err);
            for (size_t j = 0; j < queued; ++j) {
                const int buf = free_buf[d][--available[d]];
                piece_of[d][buf] = pending[d][pos[d]++];
                active[d][buf] = true;
                sub_us[d][buf] = (uint64_t) platform::now_us();
                ++in_flight[d];
            }
            if (queued < count) by_cache(pieces_[(size_t) pending[d][pos[d]++]]);
        }
    };
    // A queue that stops answering: its landed-but-unclaimed pieces and the rest of its list go the file-cache way,
    // the surviving queue takes the mirror's list and keeps streaming. The mirror is then given up for good; the
    // pack's queue, as ever, means the whole read goes through the file cache from the next batch on (run picks
    // read_buffered once direct_[0] is closed).
    const auto fail_ring = [&](int d) {
        if (!direct_[d].is_open()) return;
        direct_[d].close();
        const auto drain = [&](int q) {   // its unclaimed in-flights through the file cache: same bytes, twice read is fine
            for (int buf = 0; buf < kDepth; ++buf) {
                if (!active[q][buf]) continue;
                by_cache(pieces_[(size_t) piece_of[q][buf]]);
                active[q][buf] = false;
            }
            in_flight[q] = 0;
        };
        drain(d);
        const int other = 1 - d;
        if (d == 1 && direct_[other].is_open()) {   // the pack's queue reads the rest of the mirror's pieces at full speed
            for (; pos[d] < pending[d].size(); ++pos[d]) pending[other].push_back(pending[d][pos[d]]);
            refill(other);
            mirror_.store(false, std::memory_order_relaxed);
            basalt::log::warn("basalt", "expert mirror stopped answering mid-read: %s (the pack's disk reads alone from here on)",
                              err.empty() ? "its reads did not complete" : err.c_str());
        } else {
            if (d == 0) {   // the pack's own queue is gone: nothing is left to stream through
                if (direct_[1].is_open()) direct_[1].close();
                drain(other);
                for (int o = 0; o < kDisks; ++o) {
                    for (size_t i = pos[o]; i < pending[o].size(); ++i) by_cache(pieces_[(size_t) pending[o][i]]);
                    pos[o] = pending[o].size();
                }
                mirror_.store(false, std::memory_order_relaxed);
            } else {
                for (; pos[d] < pending[d].size(); ++pos[d]) by_cache(pieces_[(size_t) pending[d][pos[d]]]);
            }
        }
    };

    for (int d = 0; d < disks; ++d) refill(d);

    platform::Completion done[kDepth];
    const auto reap = [&](int d, int n) {
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[d][buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[d][buf]];
            active[d][buf] = false;
            --in_flight[d];
            if (done[c].ok && p.direct && done[c].bytes == p.length) landed(p, true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_[d] + (size_t) buf * kStage + p.skip, p.copy);
                landed(p, true);
            }
            else by_cache(p);
            disk_bytes_[d].fetch_add(p.copy, std::memory_order_relaxed);
            disk_us_[d].fetch_add((uint64_t) std::max(0.0, platform::now_us() - (double) sub_us[d][buf]),
                                  std::memory_order_relaxed);
            free_buf[d][available[d]++] = buf;
        }
        refill(d);
    };

    int cur = 0;
    while (in_flight[0] + in_flight[1] > 0) {
        // block on a queue that still has pieces in flight; a completion on any queue wakes this loop, so the
        // mirror's finishes never wait behind the pack's - the other queue is claimed by polling right after
        const int d = in_flight[cur] > 0 ? cur : 1 - cur;
        const int n = direct_[d].wait(done, kDepth, -1);
        if (n <= 0) {
            fail_ring(d);
            continue;
        }
        reap(d, n);
        const int other = 1 - d;
        if (in_flight[other] > 0) {
            const int m = direct_[other].wait(done, kDepth, 0);
            if (m < 0) fail_ring(other);
            else if (m > 0) reap(other, m);
        }
        cur = other;
    }
    return ok;
}

}  // namespace basalt::core
