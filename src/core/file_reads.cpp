// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/core/sidecar.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>
#include <exception>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 256u << 10;  // split even a single routed expert across the issuing threads
constexpr int kDepthPerDrive = 96;       // pieces in flight per drive
constexpr int kMaxDepth = 256;           // pieces in flight over all the drives
constexpr int kMaxStageSlots = 96;       // staging buffers for misaligned pieces, over all the drives; aligned pieces use none
constexpr int kReaders = 8;              // threads issuing the reads per drive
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

bool FileReads::open(const std::string& path, int fd, std::string& err, platform::FileCache cache) {
    return open(path, fd, {}, 0, 0, nullptr, err, cache);
}

bool FileReads::open(const std::string& path, int fd, const std::vector<std::string>& spill_paths,
                     uint64_t section_offset, uint64_t section_bytes, const uint8_t* section_sha256, std::string& err,
                     platform::FileCache cache) {
    fd_ = fd;
    std::string why;
    bool direct_ok = false;
    if (spill_paths.empty()) {
        direct_ok = direct_.open_single(path, why, kReaders, cache, fd);
    } else {
        uint64_t primary_bytes = 0;
        if (!platform::file_size(path, primary_bytes)) {
            err = "cannot stat primary model pack: " + path;
            return false;
        }
        std::vector<platform::DriveSpec> specs;
        specs.reserve(1 + spill_paths.size());
        platform::DriveSpec primary;
        primary.path = path;
        primary.workers = kReaders;
        primary.cache = cache;
        primary.backing_fd = fd;
        primary.full_coverage = true;
        specs.push_back(std::move(primary));

        for (const std::string& sp : spill_paths) {
            if (sp == path) {
                err = "expert spill sidecar duplicates primary pack path: " + sp;
                return false;
            }
            platform::DriveSpec ds;
            if (!resolve_expert_sidecar(sp, path, primary_bytes, section_offset, section_bytes, section_sha256, ds,
                                        err)) {
                return false;
            }
            ds.workers = kReaders;
            ds.cache = platform::FileCache::Bypass;
            specs.push_back(std::move(ds));
        }
        direct_ok = direct_.open(specs, why);
        if (!direct_ok) {
            err = "cannot open multi-drive expert spill reader: " + why;
            return false;
        }
        if (direct_.drive_count() > 1) {
            const int d = std::min(kMaxDepth, kDepthPerDrive * (int) direct_.drive_count());
            basalt::log::info("basalt", "expert spill: %zu backing files active via JSWQ (depth %d)",
                              direct_.drive_count(), d);
        }
    }

    depth_ = 0;
    stage_slots_ = 0;
    if (direct_ok) {
        const int drives = (int) std::max<size_t>(1, direct_.drive_count());
        depth_ = std::min(kMaxDepth, kDepthPerDrive * drives);
        if (direct_.needs_alignment()) {   // otherwise every piece lands in its place
            stage_slots_ = std::min(depth_, kMaxStageSlots);
            stage_ = (uint8_t*) platform::alloc_aligned(kStage * (size_t) stage_slots_, kAlign);
            if (stage_ == nullptr) {
                direct_.close();
                depth_ = 0;
                stage_slots_ = 0;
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
        direct_.close();
        platform::free_aligned(stage_);
        stage_ = nullptr;
        depth_ = 0;
        stage_slots_ = 0;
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
    const int depth = std::max(1, depth_);
    const int nstage = std::max(0, stage_slots_);
    size_t next = 0;
    int in_flight = 0;
    std::vector<int> piece_of((size_t) depth, 0);
    std::vector<int> stage_of((size_t) depth, -1);
    std::vector<uint8_t> active((size_t) depth, 0);
    std::vector<int> free_slots;
    free_slots.reserve((size_t) depth);
    for (int s = depth - 1; s >= 0; --s) free_slots.push_back(s);
    std::vector<int> free_stage;
    free_stage.reserve((size_t) nstage);
    for (int b = nstage - 1; b >= 0; --b) free_stage.push_back(b);
    std::string err;
    // Queue free destinations together. A partial submission owns exactly its accepted prefix.
    std::vector<platform::ReadRequest> requests;
    std::vector<int> req_slots;
    std::vector<int> req_sbufs;
    requests.reserve((size_t) depth);
    req_slots.reserve((size_t) depth);
    req_sbufs.reserve((size_t) depth);
    const auto submit_more = [&] {
        while (!free_slots.empty() && next < pieces_.size()) {
            requests.clear();
            req_slots.clear();
            req_sbufs.clear();
            size_t avail_slots = free_slots.size();
            size_t avail_stage = free_stage.size();
            for (size_t j = 0; j < avail_slots && next + j < pieces_.size(); ++j) {
                const Piece& pc = pieces_[next + j];
                int sbuf = -1;
                if (!pc.direct) {
                    if (avail_stage == 0) break;  // all stage_slots_ are active in flight -> wait() will free one
                    sbuf = free_stage[--avail_stage];
                }
                const int slot = free_slots[avail_slots - 1 - j];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) sbuf * kStage;
                requests.push_back({pc.at, into, pc.length, (uint64_t) slot});
                req_slots.push_back(slot);
                req_sbufs.push_back(sbuf);
            }
            if (requests.empty()) break;
            const size_t queued = direct_.submit_batch(requests.data(), requests.size(), err);
            for (size_t j = 0; j < queued; ++j) {
                const int slot = req_slots[j];
                const int sbuf = req_sbufs[j];
                free_slots.pop_back();
                if (sbuf >= 0) free_stage.pop_back();
                piece_of[(size_t) slot] = (int) next++;
                stage_of[(size_t) slot] = sbuf;
                active[(size_t) slot] = 1;
                ++in_flight;
            }
            if (queued < requests.size()) by_cache(pieces_[next++]);
        }
    };
    submit_more();
    std::vector<platform::Completion> done((size_t) depth);
    while (in_flight > 0) {
        const int n = direct_.wait(done.data(), depth, -1);
        if (n <= 0) {
            basalt::log::warn("basalt", "waiting for the expert reads failed: they come from the pack through the file cache from now on");
            direct_.close();
            for (int slot = 0; slot < depth; ++slot) {
                if (active[(size_t) slot]) {
                    by_cache(pieces_[(size_t) piece_of[(size_t) slot]]);
                    active[(size_t) slot] = 0;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[(size_t) c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[(size_t) c].tag >= (uint64_t) depth) continue;
            const int slot = (int) done[(size_t) c].tag;
            if (!active[(size_t) slot]) continue;
            const Piece& p = pieces_[(size_t) piece_of[(size_t) slot]];
            const int sbuf = stage_of[(size_t) slot];
            active[(size_t) slot] = 0;
            stage_of[(size_t) slot] = -1;
            free_slots.push_back(slot);
            --in_flight;
            if (done[(size_t) c].ok && p.direct && done[(size_t) c].bytes == p.length) {
                landed(p, true);
            } else if (done[(size_t) c].ok && !p.direct && sbuf >= 0 && done[(size_t) c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) sbuf * kStage + p.skip, p.copy);
                landed(p, true);
            } else {
                by_cache(p);
            }
            if (sbuf >= 0) free_stage.push_back(sbuf);
        }
        submit_more();
    }
    return ok;
}

}  // namespace basalt::core
