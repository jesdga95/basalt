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
constexpr int kPrefetchDepth = 4;        // lower unpromoted depth (1 MiB) to bound miss-tail waste; jumps to full depth on promote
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
        direct_open_ = true;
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
        demand_pending_.store(true, std::memory_order_release);
        if ((prefetch_running_ || demand_running_) && direct_open_) direct_.wake();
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
        prefetch_pending_.store(true, std::memory_order_release);
        if ((demand_running_ || prefetch_running_) && direct_open_) direct_.wake();
    }
    cv_.notify_all();
    return gen;
}

void FileReads::promote_prefetch(uint64_t gen) {
    if (gen == 0 || !thread_.joinable()) return;
    std::lock_guard<std::mutex> g(mu_);
    if (prefetch_promoted_gen_.load(std::memory_order_relaxed) < gen)
        prefetch_promoted_gen_.store(gen, std::memory_order_release);
    if (prefetch_running_ && direct_open_) direct_.wake();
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
    prefetch_pending_.store(false, std::memory_order_release);
    if (prefetch_running_) {
        prefetch_cancel_all_.store(true, std::memory_order_release);
        if (direct_open_) direct_.wake();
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

bool FileReads::take_demand(std::vector<Blob>& out) {
    if (!demand_pending_.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> g(mu_);
    if (!ready_) return false;
    ready_ = false;
    demand_running_ = true;
    demand_pending_.store(false, std::memory_order_release);
    out = std::move(batch_);
    return true;
}

void FileReads::finish_demand(bool ok) {
    {
        std::lock_guard<std::mutex> g(mu_);
        ok_ = ok;
        done_ = true;
        demand_running_ = false;
    }
    cv_.notify_all();
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_ || !prefetch_queue_.empty(); });
        if (quit_) return;
        if (direct_open_) {
            lk.unlock();
            read_direct_loop();
            lk.lock();
            continue;
        }
        if (ready_) {
            ready_ = false;
            demand_running_ = true;
            demand_pending_.store(false, std::memory_order_release);
            std::vector<Blob> cur = std::move(batch_);
            lk.unlock();
            const bool ok = read_buffered(cur, false, 0);
            lk.lock();
            ok_ = ok;
            done_ = true;
            demand_running_ = false;
            cv_.notify_all();
        } else if (!prefetch_queue_.empty()) {
            PrefetchItem item = std::move(prefetch_queue_.front());
            prefetch_queue_.pop_front();
            prefetch_pending_.store(!prefetch_queue_.empty(), std::memory_order_release);
            prefetch_running_ = true;
            lk.unlock();
            (void) read_buffered(item.blobs, true, item.gen);
            lk.lock();
            prefetch_running_ = false;
            if (prefetch_done_gen_.load(std::memory_order_relaxed) < item.gen)
                prefetch_done_gen_.store(item.gen, std::memory_order_release);
            cv_.notify_all();
        }
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs, bool speculative, uint64_t prefetch_gen) {
    (void) prefetch_gen;
    const auto canceled = [&](const Blob& b) {
        return speculative && (prefetch_cancel_all_.load(std::memory_order_acquire) ||
                               (b.cancel && b.cancel->load(std::memory_order_acquire)));
    };
    bool ok = true;
    for (const Blob& b : blobs) {
        if (speculative) {
            std::vector<Blob> d_blobs;
            if (take_demand(d_blobs)) finish_demand(read_buffered(d_blobs, false, 0));
        }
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
                    std::vector<Blob> d_blobs;
                    if (take_demand(d_blobs)) finish_demand(read_buffered(d_blobs, false, 0));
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
// With large reads, a blob that lies in its page as its destination does has only its first and last page staged: the
// whole pages between them land in place, in as few reads as they fit.
// A blob is ready only if all its pieces land.
// A piece the direct read fails goes through the file cache.
void FileReads::read_direct_loop() {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    const bool aligned = direct_.needs_alignment();

    bool s_active = false;
    uint64_t s_gen = 0;
    std::vector<Blob> s_blobs;
    std::vector<Progress> s_progress;
    size_t s_next = 0;
    int s_in_flight = 0;

    bool d_active = false;
    std::vector<Blob> d_blobs;
    std::vector<Progress> d_progress;
    size_t d_next = 0;
    int d_in_flight = 0;
    bool d_ok = true;

    const auto is_canceled = [&](size_t idx) {
        if (prefetch_cancel_all_.load(std::memory_order_acquire)) return true;
        const Blob& b = s_blobs[idx];
        return b.cancel && b.cancel->load(std::memory_order_acquire);
    };
    const auto enqueue_blobs = [&](const std::vector<Blob>& src, std::vector<Piece>& dst_pieces,
                                   std::vector<Progress>& dst_prog, bool is_spec) {
        dst_prog.assign(src.size(), Progress{});
        dst_pieces.clear();
        for (size_t i = 0; i < src.size(); ++i) {
            const Blob& b = src[i];
            if (is_spec && is_canceled(i)) { complete(b, false); continue; }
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
                dst_pieces.push_back(
                    {from, (uint32_t) (stop - from), (uint32_t) (lo - from), (uint32_t) (hi - lo), dst, direct, i});
                ++dst_prog[i].pending;
            }
        }
    };

    const auto landed_spec = [&](const Piece& p, bool success) {
        Progress& b = s_progress[p.blob];
        b.ok = b.ok && success;
        if (--b.pending == 0) complete(s_blobs[p.blob], b.ok);
    };
    const auto by_cache_spec = [&](const Piece& p) {
        if (is_canceled(p.blob)) { landed_spec(p, false); return; }
        landed_spec(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip));
    };
    const auto finish_prefetch_if_done = [&]() {
        if (s_active && s_in_flight == 0 && s_next >= pieces_.size()) {
            const uint64_t done_gen = s_gen;
            s_active = false;
            s_gen = 0;
            s_blobs.clear();
            pieces_.clear();
            {
                std::lock_guard<std::mutex> g(mu_);
                prefetch_running_ = false;
                if (prefetch_done_gen_.load(std::memory_order_relaxed) < done_gen)
                    prefetch_done_gen_.store(done_gen, std::memory_order_release);
            }
            cv_.notify_all();
        }
    };

    const auto landed_demand = [&](const Piece& p, bool success) {
        Progress& b = d_progress[p.blob];
        b.ok = b.ok && success;
        d_ok = d_ok && success;
        if (--b.pending == 0) complete(d_blobs[p.blob], b.ok);
    };
    const auto by_cache_demand = [&](const Piece& p) {
        landed_demand(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip));
    };
    const auto finish_demand_if_done = [&]() {
        if (d_active && d_in_flight == 0 && d_next >= demand_pieces_.size()) {
            const bool dok = d_ok;
            d_active = false;
            d_blobs.clear();
            demand_pieces_.clear();
            finish_demand(dok);
        }
    };

    const auto maybe_adopt_demand = [&]() {
        if (d_active) return;
        if (!take_demand(d_blobs)) return;
        d_active = true;
        d_ok = true;
        d_next = 0;
        d_in_flight = 0;
        enqueue_blobs(d_blobs, demand_pieces_, d_progress, false);
        finish_demand_if_done();
    };
    const auto maybe_adopt_prefetch = [&]() {
        if (s_active) return;
        if (d_active && d_next < demand_pieces_.size()) return;
        if (demand_pending_.load(std::memory_order_acquire)) return;
        if (!prefetch_pending_.load(std::memory_order_acquire)) return;
        PrefetchItem item;
        {
            std::lock_guard<std::mutex> g(mu_);
            if (ready_ || prefetch_queue_.empty()) {
                prefetch_pending_.store(!prefetch_queue_.empty(), std::memory_order_release);
                return;
            }
            item = std::move(prefetch_queue_.front());
            prefetch_queue_.pop_front();
            prefetch_pending_.store(!prefetch_queue_.empty(), std::memory_order_release);
            prefetch_running_ = true;
        }
        s_active = true;
        s_gen = item.gen;
        s_blobs = std::move(item.blobs);
        s_next = 0;
        s_in_flight = 0;
        enqueue_blobs(s_blobs, pieces_, s_progress, true);
        finish_prefetch_if_done();
    };

    const size_t stage = stage_bytes(piece_);
    int piece_of[kDepth] = {};   // of the first depth_ entries, as in the arrays below
    bool active[kDepth] = {};
    bool slot_is_demand[kDepth] = {};
    std::string err;
    // Queue the free destinations together. A partial submission owns exactly its accepted prefix.
    int free_buf[kDepth];
    int available = depth_;
    for (int i = 0; i < depth_; ++i) free_buf[i] = i;

    const auto refill = [&]() {
        for (;;) {
            maybe_adopt_demand();
            if (!d_active || d_next >= demand_pieces_.size()) maybe_adopt_prefetch();
            // Always retire canceled unsubmitted speculative pieces promptly so cancel_prefetch() never stalls.
            while (s_active && s_next < pieces_.size() && is_canceled(pieces_[s_next].blob))
                landed_spec(pieces_[s_next++], false);
            finish_prefetch_if_done();
            if (!s_active && (!d_active || d_next >= demand_pieces_.size())) maybe_adopt_prefetch();

            const bool promoted = s_active && s_gen > 0 &&
                                  prefetch_promoted_gen_.load(std::memory_order_acquire) >= s_gen;
            const bool have_demand = d_active && d_next < demand_pieces_.size();
            const bool new_demand = demand_pending_.load(std::memory_order_acquire);
            const bool allow_spec = s_active && (promoted || (!have_demand && !new_demand));
            const int spec_limit = promoted ? depth_ : std::min(depth_, kPrefetchDepth);
            const int spec_room_max = allow_spec ? std::max(0, spec_limit - s_in_flight) : 0;
            const bool have_spec = allow_spec && s_next < pieces_.size() && spec_room_max > 0;
            if (available == 0 || (!have_demand && !have_spec)) break;

            platform::ReadRequest requests[kDepth];
            size_t batch_idx[kDepth];
            bool batch_dem[kDepth];
            size_t count = 0;

            while (d_active && d_next < demand_pieces_.size() && (int) count < available) {
                const int buf = free_buf[available - 1 - (int) count];
                const Piece& pc = demand_pieces_[d_next];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * stage;
                requests[count] = {pc.at, into, pc.length, (uint64_t) buf};
                batch_idx[count] = d_next++;
                batch_dem[count] = true;
                ++count;
            }
            // If all demand pieces just entered this batch and no fresh demand arrived, opportunistically overlap spec tail.
            if (!s_active && (!d_active || d_next >= demand_pieces_.size()) && !demand_pending_.load(std::memory_order_acquire))
                maybe_adopt_prefetch();
            const bool promoted_now = s_active && s_gen > 0 &&
                                      prefetch_promoted_gen_.load(std::memory_order_acquire) >= s_gen;
            const bool allow_spec_now = s_active && (promoted_now ||
                                                     ((!d_active || d_next >= demand_pieces_.size()) &&
                                                      !demand_pending_.load(std::memory_order_acquire)));
            const int spec_cap_now = promoted_now ? depth_ : std::min(depth_, kPrefetchDepth);
            const int room_spec = allow_spec_now
                                      ? std::min(available - (int) count, std::max(0, spec_cap_now - s_in_flight))
                                      : 0;
            int s_added = 0;
            while (allow_spec_now && s_added < room_spec && s_next < pieces_.size()) {
                if (is_canceled(pieces_[s_next].blob)) {
                    // Keep spec piece indices contiguous in a batch so partial submit_batch rewind never re-lands a skipped piece.
                    if (s_added > 0) break;
                    landed_spec(pieces_[s_next++], false);
                    continue;
                }
                const int buf = free_buf[available - 1 - (int) count];
                const Piece& pc = pieces_[s_next];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * stage;
                requests[count] = {pc.at, into, pc.length, (uint64_t) buf};
                batch_idx[count] = s_next++;
                batch_dem[count] = false;
                ++count;
                ++s_added;
            }
            if (count == 0) {
                finish_prefetch_if_done();
                break;
            }
            const size_t queued = direct_.submit_batch(requests, count, err);
            for (size_t j = 0; j < queued; ++j) {
                const int buf = free_buf[--available];
                piece_of[buf] = (int) batch_idx[j];
                slot_is_demand[buf] = batch_dem[j];
                active[buf] = true;
                if (batch_dem[j]) ++d_in_flight;
                else ++s_in_flight;
            }
            if (queued < count) {
                size_t next_d = SIZE_MAX, next_s = SIZE_MAX;
                for (size_t j = queued + 1; j < count; ++j) {
                    if (batch_dem[j] && next_d == SIZE_MAX) next_d = batch_idx[j];
                    else if (!batch_dem[j] && next_s == SIZE_MAX) next_s = batch_idx[j];
                }
                if (next_d != SIZE_MAX) d_next = next_d;
                if (next_s != SIZE_MAX) s_next = next_s;
                if (batch_dem[queued]) by_cache_demand(demand_pieces_[batch_idx[queued]]);
                else by_cache_spec(pieces_[batch_idx[queued]]);
                finish_demand_if_done();
                finish_prefetch_if_done();
            }
        }
        finish_demand_if_done();
        finish_prefetch_if_done();
    };

    platform::Completion done[kDepth];
    for (;;) {
        refill();
        if (d_in_flight == 0 && s_in_flight == 0) {
            maybe_adopt_demand();
            if (!d_active) maybe_adopt_prefetch();
            if (!d_active && !s_active) break;
            continue;
        }
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            {
                std::lock_guard<std::mutex> g(mu_);
                direct_open_ = false;
            }
            direct_.close();
            for (int buf = 0; buf < depth_; ++buf) {
                if (active[buf]) {
                    if (slot_is_demand[buf]) {
                        by_cache_demand(demand_pieces_[(size_t) piece_of[buf]]);
                        --d_in_flight;
                    } else {
                        by_cache_spec(pieces_[(size_t) piece_of[buf]]);
                        --s_in_flight;
                    }
                    active[buf] = false;
                }
            }
            while (d_active && d_next < demand_pieces_.size()) by_cache_demand(demand_pieces_[d_next++]);
            finish_demand_if_done();
            while (s_active && s_next < pieces_.size()) by_cache_spec(pieces_[s_next++]);
            finish_prefetch_if_done();
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) depth_) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const bool is_dem = slot_is_demand[buf];
            const Piece& p = is_dem ? demand_pieces_[(size_t) piece_of[buf]] : pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            if (is_dem) --d_in_flight;
            else --s_in_flight;
            if (!is_dem && is_canceled(p.blob)) landed_spec(p, false);
            else if (done[c].ok && p.direct && done[c].bytes == p.length) {
                if (is_dem) landed_demand(p, true);
                else landed_spec(p, true);
            } else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * stage + p.skip, p.copy);
                if (is_dem) landed_demand(p, true);
                else landed_spec(p, true);
            } else {
                if (is_dem) by_cache_demand(p);
                else by_cache_spec(p);
            }
            free_buf[available++] = buf;
        }
        finish_demand_if_done();
        finish_prefetch_if_done();
    }
}

}  // namespace basalt::core
