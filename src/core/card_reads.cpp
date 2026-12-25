// src/core/card_reads.cpp - see include/basalt/core/card_reads.hpp. Its backends: card_reads_linux.cpp, card_reads_windows.cpp.
#include "basalt/core/card_reads.hpp"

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
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_.assign(blobs, blobs + n);
        for (int i = 0; i < n; ++i) state_[i].store(0, std::memory_order_relaxed);
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    busy_ = true;
}

bool CardReads::wait() {
    if (busy_) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return done_; });
        busy_ = false;
    }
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
