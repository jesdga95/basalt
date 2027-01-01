// include/basalt/core/lab_queue_reads.hpp - lab: expert reads ahead of a layer and behind the decode (LAB_LATER, LAB_LEARN_BESIDE). A queue, first wished first read, with
// a few pieces of 1 MB in flight; it starts no new piece while a read the decode waits for is out (`blocking`).
#pragma once

#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/lab_small_reads.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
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
        bool slack = false;         ///< up to 4095 bytes before and after dst are the reader's too (see FileReads::Blob)
        bool low = false;           ///< nobody waits for it soon: only while no other read is out or asked for (LAB_LEARN_BESIDE)
        bool begun = false;          ///< under the queue's lock: its first piece is out, or about to be
        bool patient = false;        ///< read for a layer further on (LAB_FORESEE): not while a layer waits for the drive, nor while another store has such reads for nearer layers
        bool near = false;           ///< ... and it is one of those for nearer layers
    };
    static std::atomic<int>& nearer() {   ///< patient reads for the first card's layers still to come
        static std::atomic<int> n{0};
        return n;
    }
    static std::atomic<int>& blocking() {   ///< reads the decode waits for right now, of every store
        static std::atomic<int> n{0};
        return n;
    }

    static std::atomic<int>& needed() {   ///< a layer waits for the drive right now: no low read starts
        static std::atomic<int> n{0};
        return n;
    }
    static std::atomic<int>& quiet() {   ///< the window's end and the next one's start: its small reads of the n-gram table find the drive idle
        static std::atomic<int> n{0};
        return n;
    }
    /// Who asks for quiet: a lone window (1), or the drafts of one of two windows in flight and the start of the next (2): the other window's layers run meanwhile and must not end it.
    static void quiet(int who, bool on) {
        if (on) quiet().fetch_or(who, std::memory_order_relaxed);
        else quiet().fetch_and(~who, std::memory_order_relaxed);
    }
    /// LAB_LOW_DEPTH=N: pieces of low reads in flight at once (2): a read that is needed all of a sudden waits behind them
    static int low_depth() {
        static const int n = [] { const char* v = std::getenv("LAB_LOW_DEPTH"); return v != nullptr ? std::max(1, std::atoi(v)) : 2; }();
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
    /// `bounce` false: every job has slack and lies as the file does, so nothing goes through buffers of the reader's own.
    bool open(const std::string& path, int fd, int depth, std::string& err, bool bounce = true) {
        depth_ = std::clamp(depth, 1, kMost);
        fd_ = fd;
        if (!file_.open(path, err, depth_, platform::FileCache::BypassOnLinux)) return false;
        if (bounce) buf_ = (uint8_t*) platform::alloc_aligned(kBuf * (size_t) depth_, kAlign);
        if (bounce && buf_ == nullptr) {
            err = "cannot allocate the lab's read buffers";
            return false;
        }
        thread_ = std::thread([this] { run(); });
        return true;
    }
    /// Pieces of this reader's low jobs in flight at once, in place of LAB_LOW_DEPTH.
    void low_most(int n) { low_most_ = std::clamp(n, 1, kMost); }
    /// The job stays the caller's and lives until its state is no longer 0.
    void push(Job* j) {
        j->state.store(0, std::memory_order_relaxed);
        j->next = 0, j->out = 0, j->ok = true, j->begun = false;
        j->first.store(false, std::memory_order_relaxed);
        if (j->patient && j->near) nearer().fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> g(mu_);
            (j->low ? low_ : q_).push_back(j);
        }
        cv_.notify_all();
        file_.wake();
    }
    /// A low job is wanted after all: by a layer that waits (`now`: ahead of every other job) or by the look ahead (behind them).
    void raise(Job* j, bool now) {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (j->patient && now) eager(j);
            if (!j->low) return;
            j->low = false;
            const auto it = std::find(low_.begin(), low_.end(), j);
            if (it == low_.end()) return;   // all its pieces are out
            low_.erase(it);
            if (now) q_.push_front(j);
            else q_.push_back(j);
        }
        cv_.notify_all();
        file_.wake();
    }
    /// Takes back a job the reader has not begun; false when it has, or when it is done.
    bool drop(Job* j) {
        std::lock_guard<std::mutex> g(mu_);
        if (j->state.load(std::memory_order_acquire) != 0 || j->begun) return false;
        q_.erase(std::remove(q_.begin(), q_.end(), j), q_.end());
        low_.erase(std::remove(low_.begin(), low_.end(), j), low_.end());
        eager(j);
        j->state.store(3, std::memory_order_release);
        return true;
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
    static void eager(Job* j) {   // under the lock: it waits for nothing any more, and nothing for it
        if (j->patient && j->near) nearer().fetch_sub(1, std::memory_order_relaxed);
        j->patient = false;
    }
    static constexpr int kMost = 96;
    static constexpr uint64_t kPiece = 1u << 20, kAlign = platform::DirectFile::alignment(), kBuf = kPiece + 2 * kAlign;
    struct Piece {
        Job* j = nullptr;
        uint32_t skip = 0, copy = 0;
        uint8_t* dst = nullptr;
        uint64_t off = 0;
        bool direct = false;
        bool low = false, patient = false;
    };
    void landed(Piece& p, bool ok, const uint8_t* from) {
        if (ok) {
            if (!p.direct) std::memcpy(p.dst, from + p.skip, p.copy);
        } else ok = platform::pread_all(fd_, p.dst, p.copy, p.off);
        Job* j = p.j;
        p.j = nullptr;
        low_out_ -= p.low, patient_out_ -= p.patient;
        j->ok = j->ok && ok;
        if (--j->out > 0 || j->next < j->bytes) return;
        {
            std::lock_guard<std::mutex> g(mu_);
            for (std::deque<Job*>* q : {&q_, &low_}) q->erase(std::remove(q->begin(), q->end(), j), q->end());   // its owner may push it again at once
            eager(j);
            j->state.store(j->ok ? 1 : 2, std::memory_order_release);
        }
        cv_.notify_all();
    }
    /// The next piece of the job at the head of the queue (the urgent one first); null when nothing may start.
    Job* pick(int out, bool& low, bool& patient) {
        std::lock_guard<std::mutex> g(mu_);
        by_small_ = false;
        Job* const j = choose(out);
        if (j != nullptr) j->begun = true, low = j->low, patient = j->patient;
        return j;
    }
    /// LAB_PATIENT_DEPTH=N: pieces of patient reads in flight at once (3): a read that a layer needs all of a sudden waits behind them
    static int patient_depth() {
        static const int n = [] { const char* v = std::getenv("LAB_PATIENT_DEPTH"); return v != nullptr ? std::max(1, std::atoi(v)) : 3; }();
        return n;
    }
    Job* choose(int out) {   // under mu_
        if (urgent_ != nullptr && urgent_->next < urgent_->bytes) return urgent_;
        if (beside() >= 0)
            for (Job* j : q_)
                if (j->first.load(std::memory_order_relaxed) && j->next < j->bytes) return j;
        if (blocking().load(std::memory_order_relaxed) > 0 && out >= std::max(0, beside())) return nullptr;
        while (!q_.empty() && q_.front()->next >= q_.front()->bytes) q_.pop_front();
        const bool waits = needed().load(std::memory_order_relaxed) > 0, others = nearer().load(std::memory_order_relaxed) > 0;
        bool held_back = false;
        for (Job* j : q_) {
            if (j->next >= j->bytes) continue;
            if (!j->patient || (!waits && (j->near || !others) && patient_out_ < patient_depth())) return j;
            held_back = true;
        }
        if (held_back) return nullptr;
        while (!low_.empty() && low_.front()->next >= low_.front()->bytes) low_.pop_front();
        const bool held = low_out_ >= (low_most_ > 0 ? low_most_ : low_depth()) || needed().load(std::memory_order_relaxed) > 0 || quiet().load(std::memory_order_relaxed) > 0;
        if (low_.empty() || held) return nullptr;
        by_small_ = platform::lab_small_reads().load(std::memory_order_relaxed) > 0;
        return by_small_ ? nullptr : low_.front();
    }
    void run() {
        Piece at[kMost];
        int out = 0, held = 0;   // held: how often in a row nothing was allowed to start
        std::string err;
        platform::Completion done[kMost + 4];
        for (;;) {
            for (int b = 0; b < depth_; ++b) {
                if (at[b].j != nullptr) continue;
                bool low = false, patient = false;
                Job* j = pick(out, low, patient);
                if (j == nullptr && by_small_ && platform::lab_small_reads_done()) j = pick(out, low, patient);
                if (j == nullptr) break;
                const uint64_t lo = j->off + j->next, from = lo / kAlign * kAlign, hi = std::min(from + kPiece, j->off + j->bytes);
                const uint64_t len = (hi - from + kAlign - 1) / kAlign * kAlign;
                uint8_t* const to = j->dst + j->next;
                const bool direct = j->slack && reinterpret_cast<uintptr_t>(to - (lo - from)) % kAlign == 0;
                at[b] = {j, (uint32_t) (lo - from), (uint32_t) (hi - lo), to, lo, direct, low, patient};
                low_out_ += low, patient_out_ += patient;
                j->next += hi - lo;
                ++j->out;
                if ((direct || buf_ != nullptr) && file_.submit(from, direct ? to - (lo - from) : buf_ + (size_t) b * kBuf, (uint32_t) len, (uint64_t) b, err)) ++out;
                else landed(at[b], false, nullptr);
            }
            if (out == 0) {
                std::unique_lock<std::mutex> lk(mu_);
                if (quit_) return;
                while (!q_.empty() && q_.front()->next >= q_.front()->bytes) q_.pop_front();
                while (!low_.empty() && low_.front()->next >= low_.front()->bytes) low_.pop_front();
                if (q_.empty() && low_.empty()) held = 0, cv_.wait(lk, [&] { return quit_ || !q_.empty() || !low_.empty(); });
                else cv_.wait_for(lk, std::chrono::microseconds(++held < 200 ? 50 : 5000));   // held back by a read the decode waits for, or between two replies
                continue;
            }
            held = 0;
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
    std::deque<Job*> q_, low_;
    int low_out_ = 0, patient_out_ = 0;   // the reader's own: pieces of low and of patient jobs in flight
    int low_most_ = 0;
    bool by_small_ = false;   // the reader's own: a low job would go out now but for the n-gram table's small reads
    Job* urgent_ = nullptr;
    bool quit_ = false;
};

}  // namespace basalt::core
