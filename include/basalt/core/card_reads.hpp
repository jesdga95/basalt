// include/basalt/core/card_reads.hpp - expert blobs read from the NVMe drives straight into the card's memory.
//
// A decode window's file experts are computed on the card; read through RAM each crosses the memory path twice and the
// card's link once more, beside the bus copies and the CPU's experts that fill both. Here the drives write into the card
// themselves, through a window of its memory that the host maps and CUDA uses (CardWindow).
// Linux: a small kernel module (tools/direct/bardma.c) names the window as a dma-buf, and io_uring reads into it from the raw
// block devices. A map file (tools/direct/make_map.py) gives each byte range of the pack its place on the drives; `open`
// compares samples with the file.
// Windows: an I/O ring that holds the window's pages reads the pack file itself. No map, no driver, no administrator.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct CUstream_st;

namespace basalt::core {

class CardReads {
public:
    struct Blob {
        uint64_t off = 0, bytes = 0;   ///< in the pack, multiples of 512
        uint64_t at = 0;               ///< in the region
    };
    static constexpr int kMost = 64;   ///< blobs of a batch

    CardReads();
    ~CardReads();
    CardReads(const CardReads&) = delete;
    CardReads& operator=(const CardReads&) = delete;

    /// `map`: the map file (Linux); `pack`, and `pack_fd` open on it: the pack. The region of `bytes` is on the current CUDA device.
    bool open(const std::string& map, const std::string& pack, int pack_fd, uint64_t bytes, std::string& err);
    bool is_open() const { return data_ != nullptr; }
    uint8_t* data() const { return data_; }
    uint64_t bytes() const { return bytes_; }

    /// Starts a batch; the last one was waited for. The region's destinations are idle on the card.
    void start(const Blob* blobs, int n);
    /// The drives are done with blob `i` of the batch: work behind `order` sees it.
    bool landed(int i) const { return i >= 0 && i < kMost && state_[i].load(std::memory_order_acquire) == 1; }
    bool failed() const { return failed_.load(std::memory_order_acquire); }
    bool busy() const { return busy_.load(std::memory_order_acquire); }
    /// wait() would not block.
    bool idle() { std::lock_guard<std::mutex> g(mu_); return done_; }
    /// The whole batch ended; false when a read failed.
    bool wait();
    /// After wait(): what is launched on `stream` from now on sees the batch.
    bool order(CUstream_st* stream) const;

private:
    struct Impl;
    void run_on(uint8_t* data, uint64_t bytes);   ///< the region is ready: its thread starts
    void stop();
    void run();
    bool read_batch();
    Impl* p_ = nullptr;
    uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0;
    uint64_t pack_bytes_ = 0;
    std::vector<Blob> batch_;
    std::atomic<int> state_[kMost]{};
    std::atomic<bool> failed_{false};
    std::atomic<bool> busy_{false};
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool ready_ = false, done_ = true, quit_ = false;
};

}  // namespace basalt::core
