// include/basalt/core/card_reads.hpp - expert blobs read from the NVMe drives straight into the card's memory (Linux).
//
// A decode window's file experts are computed on the card; read through RAM each crosses the memory path twice and the
// card's link once more, beside the bus copies and the CPU's experts that fill both. Here the drives write into the card
// themselves: the region is Vulkan memory the host can map (a window of the card's BAR), CUDA imports it, a small kernel
// module (tools/direct/bardma.c) names that window as a dma-buf, and io_uring reads into the dma-buf from the raw block devices. A map
// file (tools/direct/make_map.py) gives each byte range of the pack its place on the drives; `open` compares samples with the file.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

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

    /// `map`: the map file; `pack_fd` reads the pack for the check; the region of `bytes` is on the current CUDA device.
    bool open(const std::string& map, int pack_fd, uint64_t bytes, std::string& err);
    bool is_open() const { return data_ != nullptr; }
    uint8_t* data() const { return data_; }
    uint64_t bytes() const { return bytes_; }

    /// Starts a batch; the last one was waited for. The region's destinations are idle on the card.
    void start(const Blob* blobs, int n);
    /// Blob `i` of the batch is on the card, visible to work launched from now on.
    bool landed(int i) const { return state_[i].load(std::memory_order_acquire) == 1; }
    bool failed() const { return failed_.load(std::memory_order_acquire); }
    bool busy() const { return busy_; }
    /// wait() would not block.
    bool idle() { std::lock_guard<std::mutex> g(mu_); return done_; }
    /// The whole batch ended; false when a read failed.
    bool wait();

private:
    struct Impl;
    struct Piece { uint64_t file, bytes, disk, at; };
    void run();
    bool read_batch();
    Impl* p_ = nullptr;
    uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0;
    std::vector<Piece> map_;
    std::vector<Blob> batch_;
    std::atomic<int> state_[kMost]{};
    std::atomic<bool> failed_{false};
    bool busy_ = false;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool ready_ = false, done_ = true, quit_ = false;
};

}  // namespace basalt::core
