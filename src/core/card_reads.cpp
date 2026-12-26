// src/core/card_reads.cpp - see include/basalt/core/card_reads.hpp. Its backends: card_reads_linux.cpp, card_reads_windows.cpp.
#include "basalt/core/card_reads.hpp"

#include "card_reads_check.hpp"

namespace basalt::core {

CardReads::CardReads() = default;

void CardReads::run_on(uint8_t* data, uint64_t bytes) {
    data_ = data;
    bytes_ = bytes;
    thread_ = std::thread([this] { run(); });
}

void CardReads::stop() {
    if (!thread_.joinable()) return;
    wait();
    {
        std::lock_guard<std::mutex> g(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

void CardReads::start(const Blob* blobs, int n) {
    // An invalid batch ends before it starts: failed() is true and wait() returns false, nothing lands, and the
    // backend never sees an unchecked count, pointer, length or range. The next valid batch clears the failure.
    if (!is_open() || !card_reads_check(blobs, n, bytes_, pack_bytes_, nullptr)) {
        std::lock_guard<std::mutex> g(mu_);
        batch_.clear();
        for (auto& st : state_) st.store(0, std::memory_order_release);
        ready_ = false;
        done_ = true;
        failed_.store(true, std::memory_order_release);
        busy_.store(false, std::memory_order_release);
        cv_.notify_all();
        return;
    }
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_.assign(blobs, blobs + n);
        for (auto& st : state_) st.store(0, std::memory_order_release);
        failed_.store(false, std::memory_order_release);
        if (n == 0) {
            ready_ = false;
            done_ = true;
            busy_.store(false, std::memory_order_release);
            cv_.notify_all();
            return;
        }
        ready_ = true;
        done_ = false;
        busy_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

bool CardReads::wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    busy_.store(false, std::memory_order_release);
    return !failed();
}

void CardReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        if (!read_batch()) failed_.store(true, std::memory_order_release);
        lk.lock();
        done_ = true;
        cv_.notify_all();
    }
}

}  // namespace basalt::core
