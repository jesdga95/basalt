// include/basalt/core/lab_queue_reads.hpp - lab: expert reads behind the decode (LAB_LEARN). A queue, first wished first read, with
// a few pieces of 1 MB in flight; it starts no new piece while a read the decode waits for is out (`blocking`).
#pragma once

#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class LabQueueReads {
public:
    struct Job {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        std::atomic<int> state{1};   ///< 0 on its way, 1 landed, 2 failed
        std::atomic<bool> first{false};   ///< a layer waits for it by now (LAB_SHARE_DEPTH): its pieces go ahead of the others'
        uint64_t next = 0;           ///< the reader's own: bytes submitted, pieces out, all right so far
        int out = 0;
        bool ok = true;
    };
    static std::atomic<int>& blocking() {   ///< reads the decode waits for right now, of every store
        static std::atomic<int> n{0};
        return n;
    }

    /// LAB_SHARE_DEPTH=N: pieces of these reads that may be out while the decode waits for a read (`blocking`): -1 (as before) none, or with
    /// LAB_GHOST_SHARE all of them.
    static int beside() {
        static const int n = [] { const char* v = std::getenv("LAB_SHARE_DEPTH"); return v != nullptr ? std::atoi(v) : -1; }();
        return n;
    }

    ~LabQueueReads() {
        if (!thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        file_.wake();
        thread_.join();
        file_.close();
        platform::free_aligned(buf_);
    }
    bool open(const std::string& path, int fd, int depth, std::string& err) {
        depth_ = std::clamp(depth, 1, kMost);
        fd_ = fd;
        if (!file_.open(path, err, depth_, /*mapped_elsewhere=*/true)) return false;
        buf_ = (uint8_t*) platform::alloc_aligned(kBuf * (size_t) depth_, kAlign);
        if (buf_ == nullptr) {
            err = "cannot allocate the lab's read buffers";
            return false;
        }
        thread_ = std::thread([this] { run(); });
        return true;
    }
    /// The job stays the caller's and lives until its state is no longer 0.
    void push(Job* j) {
        j->state.store(0, std::memory_order_relaxed);
        j->next = 0, j->out = 0, j->ok = true;
        j->first.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> g(mu_);
            q_.push_back(j);
        }
        cv_.notify_all();
        file_.wake();
    }
    /// The job's read is needed now: it goes ahead of the others and past `blocking`.
    bool wait(Job* j) {
        if (j->state.load(std::memory_order_acquire) == 0) {
            std::unique_lock<std::mutex> lk(mu_);
            urgent_ = j;
            file_.wake();
            cv_.notify_all();
            cv_.wait(lk, [&] { return j->state.load(std::memory_order_acquire) != 0; });
            urgent_ = nullptr;
        }
        return j->state.load(std::memory_order_acquire) == 1;
    }

private:
    static constexpr int kMost = 16;
    static constexpr uint64_t kPiece = 1u << 20, kAlign = platform::DirectFile::alignment(), kBuf = kPiece + 2 * kAlign;
    struct Piece {
        Job* j = nullptr;
        uint32_t skip = 0, copy = 0;
        uint8_t* dst = nullptr;
        uint64_t off = 0;
    };
    void landed(Piece& p, bool ok, const uint8_t* from) {
        if (ok) std::memcpy(p.dst, from + p.skip, p.copy);
        else ok = platform::pread_all(fd_, p.dst, p.copy, p.off);
        Job* j = p.j;
        p.j = nullptr;
        j->ok = j->ok && ok;
        if (--j->out > 0 || j->next < j->bytes) return;
        {
            std::lock_guard<std::mutex> g(mu_);
            j->state.store(j->ok ? 1 : 2, std::memory_order_release);
        }
        cv_.notify_all();
    }
    /// The next piece of the job at the head of the queue (the urgent one first); null when nothing may start.
    Job* pick(int out) {
        std::lock_guard<std::mutex> g(mu_);
        if (urgent_ != nullptr && urgent_->next < urgent_->bytes) return urgent_;
        if (beside() >= 0)
            for (Job* j : q_)
                if (j->first.load(std::memory_order_relaxed) && j->next < j->bytes) return j;
        if (blocking().load(std::memory_order_relaxed) > 0 && out >= std::max(0, beside())) return nullptr;
        while (!q_.empty() && q_.front()->next >= q_.front()->bytes) q_.pop_front();
        return q_.empty() ? nullptr : q_.front();
    }
    void run() {
        Piece at[kMost];
        int out = 0;
        std::string err;
        platform::Completion done[kMost + 4];
        for (;;) {
            for (int b = 0; b < depth_; ++b) {
                if (at[b].j != nullptr) continue;
                Job* j = pick(out);
                if (j == nullptr) break;
                const uint64_t lo = j->off + j->next, from = lo / kAlign * kAlign, hi = std::min(from + kPiece, j->off + j->bytes);
                const uint64_t len = (hi - from + kAlign - 1) / kAlign * kAlign;
                at[b] = {j, (uint32_t) (lo - from), (uint32_t) (hi - lo), j->dst + j->next, lo};
                j->next += hi - lo;
                ++j->out;
                if (file_.submit(from, buf_ + (size_t) b * kBuf, (uint32_t) len, (uint64_t) b, err)) ++out;
                else landed(at[b], false, nullptr);
            }
            if (out == 0) {
                std::unique_lock<std::mutex> lk(mu_);
                if (quit_) return;
                while (!q_.empty() && q_.front()->next >= q_.front()->bytes) q_.pop_front();
                if (q_.empty()) cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
                else cv_.wait_for(lk, std::chrono::microseconds(150));   // held back by a read the decode waits for
                continue;
            }
            const int n = file_.wait(done, depth_ + 4, 1);
            for (int c = 0; c < n; ++c) {
                if (done[c].tag >= (uint64_t) depth_ || at[done[c].tag].j == nullptr) continue;
                Piece& p = at[done[c].tag];
                --out;
                landed(p, done[c].ok && done[c].bytes >= p.skip + p.copy, buf_ + (size_t) done[c].tag * kBuf);
            }
        }
    }

    platform::DirectFile file_;
    int fd_ = -1, depth_ = 4;
    uint8_t* buf_ = nullptr;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job*> q_;
    Job* urgent_ = nullptr;
    bool quit_ = false;
};

}  // namespace basalt::core
