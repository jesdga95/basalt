// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 1u << 20;            // 1 MiB staged read piece
constexpr uint32_t kPrefetchPiece = 1u << 19;    // 512 KiB chunked prefetch piece
constexpr int kDepth = 32;                       // pieces in flight
constexpr int kMaxPrefetchInFlight = 4;          // soft cap on concurrent 512 KiB prefetch pieces
constexpr int kReaders = 8;                      // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        direct_.wake();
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
    enqueue(blobs, Priority::Demand);
}

void FileReads::enqueue(const std::vector<Blob>& blobs, Priority prio) {
    if (blobs.empty()) return;
    const bool is_demand = (prio == Priority::Demand);
    {
        std::lock_guard<std::mutex> g(mu_);
        for (const Blob& b : blobs) {
            if (b.bytes == 0) {
                if (b.ready != nullptr) b.ready->store(1, std::memory_order_release);
                continue;
            }
            const uint64_t rid = next_req_id_++;
            uint32_t np = 0;
            if (is_demand && (b.off % kAlign) == 0 && (b.bytes % kAlign) == 0 &&
                (reinterpret_cast<uintptr_t>(b.dst) % kAlign) == 0 && b.bytes <= (128ull << 20)) {
                q_demand_.push_back({b.off, (uint32_t) b.bytes, 0, (uint32_t) b.bytes, b.dst, true, false, rid, b.tag, b.layer});
                np = 1;
            } else {
                const uint32_t step = is_demand ? kPiece : kPrefetchPiece;
                const uint64_t end = b.off + b.bytes;
                for (uint64_t at = b.off / kAlign * kAlign; at < end; at += step) {
                    const uint64_t lo = std::max(at, b.off), hi = std::min(at + step, end);
                    const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
                    uint8_t* dst = b.dst + (lo - b.off);
                    const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
                    Piece pc{at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct,
                             !is_demand, rid, b.tag, b.layer};
                    if (is_demand) q_demand_.push_back(pc);
                    else q_prefetch_.push_back(pc);
                    ++np;
                }
            }
            reqs_.emplace(rid, Req{np, b.ready, b.tag, is_demand});
            if (is_demand) demand_pending_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    direct_.wake();
    cv_.notify_all();
}

bool FileReads::promote(uint64_t tag) {
    if (tag == 0) return false;
    bool moved = false;
    bool promoted_req = false;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (auto& kv : reqs_) {
            if (kv.second.tag == tag && !kv.second.demand) {
                kv.second.demand = true;
                demand_pending_.fetch_add(1, std::memory_order_relaxed);
                promoted_req = true;
            }
        }
        for (auto it = q_prefetch_.begin(); it != q_prefetch_.end();) {
            if (it->tag == tag) {
                Piece pc = *it;
                pc.prefetch = false;
                q_demand_.push_back(pc);
                it = q_prefetch_.erase(it);
                moved = true;
            } else {
                ++it;
            }
        }
    }
    if (moved) {
        direct_.wake();
        cv_.notify_all();
    }
    return moved || promoted_req;
}

void FileReads::drop_stale(int32_t layer) {
    if (layer < 0) return;
    bool dropped = false;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (auto it = q_prefetch_.begin(); it != q_prefetch_.end();) {
            if (it->layer == layer) {
                const uint64_t rid = it->req_id;
                it = q_prefetch_.erase(it);
                dropped = true;
                auto rit = reqs_.find(rid);
                if (rit != reqs_.end() && --rit->second.rem == 0) {
                    if (rit->second.ready != nullptr) rit->second.ready->store(1, std::memory_order_release);
                    reqs_.erase(rit);
                }
            } else {
                ++it;
            }
        }
    }
    if (dropped && waiters_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> g(mu_);
        cv_.notify_all();
    }
}

bool FileReads::wait(std::string& err) {
    if (demand_pending_.load(std::memory_order_acquire) == 0) {
        std::lock_guard<std::mutex> g(mu_);
        if (demand_ok_) return true;
        demand_ok_ = true;
        err = "cannot read an expert from the pack";
        return false;
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return demand_pending_.load(std::memory_order_acquire) == 0; });
    if (demand_ok_) return true;
    demand_ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

bool FileReads::wait_one(const std::atomic<uint8_t>& ready, std::string& err) {
    if (ready.load(std::memory_order_acquire) != 0) return true;
    std::unique_lock<std::mutex> lk(mu_);
    waiters_.fetch_add(1, std::memory_order_relaxed);
    cv_.wait(lk, [&] {
        return ready.load(std::memory_order_acquire) != 0 || demand_pending_.load(std::memory_order_acquire) == 0;
    });
    waiters_.fetch_sub(1, std::memory_order_relaxed);
    if (ready.load(std::memory_order_acquire) != 0) return true;
    if (demand_ok_) return true;
    demand_ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

void FileReads::finish_piece(uint64_t req_id, bool ok) {
    bool wake = false;
    {
        std::lock_guard<std::mutex> g(mu_);
        auto rit = reqs_.find(req_id);
        if (rit == reqs_.end()) return;
        if (!ok && rit->second.demand) demand_ok_ = false;
        if (--rit->second.rem == 0) {
            if (rit->second.ready != nullptr) {
                rit->second.ready->store(1, std::memory_order_release);
                if (waiters_.load(std::memory_order_acquire) > 0) wake = true;
            }
            if (rit->second.demand) {
                if (demand_pending_.fetch_sub(1, std::memory_order_release) == 1) wake = true;
            }
            reqs_.erase(rit);
        }
    }
    if (wake) cv_.notify_all();
}

void FileReads::run() {
    if (direct_.is_open()) run_direct();
    else run_buffered();
}

void FileReads::run_buffered() {
    for (;;) {
        Piece pc;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !q_demand_.empty() || !q_prefetch_.empty(); });
            if (quit_ && q_demand_.empty() && q_prefetch_.empty()) return;
            if (!q_demand_.empty()) {
                pc = q_demand_.front();
                q_demand_.pop_front();
            } else {
                pc = q_prefetch_.front();
                q_prefetch_.pop_front();
            }
        }
        const bool ok = platform::pread_all(fd_, pc.dst, pc.copy, pc.at + pc.skip);
        finish_piece(pc.req_id, ok);
    }
}

void FileReads::run_direct() {
    int in_flight = 0;
    int prefetch_in_flight = 0;
    Piece slot_piece[kDepth] = {};
    bool active[kDepth] = {};
    std::string err;

    const auto by_cache = [&](const Piece& p) {
        const bool ok = platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip);
        finish_piece(p.req_id, ok);
    };

    const auto pop_next = [&](Piece& out) -> bool {
        std::lock_guard<std::mutex> g(mu_);
        if (!q_demand_.empty()) {
            out = q_demand_.front();
            q_demand_.pop_front();
            return true;
        }
        if (!q_prefetch_.empty() && prefetch_in_flight < kMaxPrefetchInFlight) {
            out = q_prefetch_.front();
            q_prefetch_.pop_front();
            return true;
        }
        return false;
    };

    const auto submit = [&](int buf) {
        Piece pc;
        while (pop_next(pc)) {
            uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
            if (direct_.submit(pc.at, into, pc.length, (uint64_t) buf, err)) {
                slot_piece[buf] = pc;
                active[buf] = true;
                ++in_flight;
                if (pc.prefetch) ++prefetch_in_flight;
                return;
            }
            by_cache(pc);
        }
    };

    platform::Completion done[kDepth];
    for (;;) {
        for (int buf = 0; buf < kDepth; ++buf) {
            if (!active[buf]) submit(buf);
        }
        if (in_flight == 0) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] {
                return quit_ || !q_demand_.empty() || (!q_prefetch_.empty() && prefetch_in_flight < kMaxPrefetchInFlight);
            });
            if (quit_ && q_demand_.empty() && q_prefetch_.empty()) return;
            continue;
        }
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf) {
                if (active[buf]) {
                    by_cache(slot_piece[buf]);
                    if (slot_piece[buf].prefetch) --prefetch_in_flight;
                    active[buf] = false;
                    --in_flight;
                }
            }
            Piece pc;
            while (pop_next(pc)) by_cache(pc);
            run_buffered();
            return;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece p = slot_piece[buf];
            active[buf] = false;
            --in_flight;
            if (p.prefetch) --prefetch_in_flight;
            if (done[c].ok && p.direct && done[c].bytes == p.length) {
                finish_piece(p.req_id, true);
            } else if (done[c].ok && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                finish_piece(p.req_id, true);
            } else {
                by_cache(p);
            }
        }
    }
}

}  // namespace basalt::core
