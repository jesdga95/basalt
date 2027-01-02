// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup or visit to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: a piece lands straight in its slot, a misaligned one through a staging buffer if the file
// needs alignment, so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not
// compete with the RAM tier for memory; whether they do is the caller's choice (see open). A file system that refuses
// unbuffered reads is read through the file cache instead.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class FileReads {
public:
    enum class State : uint8_t { Pending, Ready, Failed };
    using ReadState = std::atomic<State>;

    /// `bytes` of the file at `off` go to `dst`. An optional state is published after every piece of the blob lands.
    /// An optional `cancel` flag aborts further 256 KiB pieces of a speculative prefetch blob.
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        ReadState* state = nullptr;
        const std::atomic<bool>* cancel = nullptr;
    };

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `fd` identifies the open pack and supplies reads through the file cache. `path` names it in diagnostics.
    /// `Use` is for a file whose reads the cache has the room to keep: around it, every read goes to the disk.
    bool open(const std::string& path, int fd, std::string& err,
              platform::FileCache cache = platform::FileCache::Bypass,
              platform::ReadScheduling scheduling = platform::ReadScheduling::Automatic);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: as `open` asked (the reads are asynchronous either way);
    /// a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }

    /// Starts reading `blobs` (the previous batch was waited for). The destinations and states stay alive until `wait`.
    /// A caller may consume a destination earlier once its state is Ready (acquire).
    void start(const std::vector<Blob>& blobs);
    bool busy() const { return started_; }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);
    /// Starts a lower-priority speculative prefetch batch. Demand reads (`start`) always dispatch before queued prefetch
    /// reads and interleave ahead of in-flight unpromoted speculative reads; each 256 KiB piece checks its blob's `cancel`
    /// flag before issuing. Returns a generation token for `prefetch_done` / `wait_prefetch` / `promote_prefetch`.
    /// Destinations, states and cancel flags stay alive until `wait_prefetch(gen)` or `cancel_prefetch()`.
    uint64_t start_prefetch(const std::vector<Blob>& blobs);
    /// Promotes an in-flight or queued speculative prefetch batch `gen` to full demand queue depth.
    void promote_prefetch(uint64_t gen);
    bool prefetch_done(uint64_t gen) const { return gen == 0 || prefetch_done_gen_.load(std::memory_order_acquire) >= gen; }
    void wait_prefetch(uint64_t gen);
    /// Cancels and drains all queued or in-flight speculative prefetch reads.
    void cancel_prefetch();
    /// Wait until this blob has landed; false if any of its pieces could not be read. Still call `wait` to drain the batch.
    bool wait_one(const ReadState& state, std::string& err);
    /// Waits until more of the entries marked in `reading` have landed, and moves their marks to `landed`, which holds no
    /// others. Entry i of `n` is the blob of `states[index[i]]`; entries may share one. Returns how many landed, 0 when none
    /// was left, -1 when a blob could not be read (the marks mean nothing then). Still call `wait` to drain the batch.
    /// With `wait` false it returns at once: 0 also while every entry left is still out, which keep their marks.
    int next_landed(const ReadState* states, const int* index, bool* reading, bool* landed, int n, bool wait = true);
    /// Same as `next_landed`, where entry i names its state pointer directly (allowing demand and promoted prefetch reads).
    int next_landed(const ReadState* const* states, bool* reading, bool* landed, int n, bool wait = true);

private:
    struct Piece {
        uint64_t at = 0;          ///< file offset of the read, aligned if the file needs it
        uint32_t length = 0;      ///< length of the read, aligned if the file needs it
        uint32_t skip = 0;        ///< bytes of the read before the wanted ones
        uint32_t copy = 0;        ///< wanted bytes
        uint8_t* dst = nullptr;
        bool direct = false;      ///< lands in dst without a staging copy
        size_t blob = 0;
    };
    void run();
    void read_direct_loop();
    bool read_buffered(const std::vector<Blob>& blobs, bool speculative, uint64_t prefetch_gen = 0);
    bool take_demand(std::vector<Blob>& out);
    void finish_demand(bool ok);
    void complete(const Blob& blob, bool ok);

    platform::DirectFile direct_;
    int fd_ = -1;
    bool large_ = false;          ///< few long reads instead of many short ones (DirectFile::prefers_large_reads)
    uint32_t piece_ = 0;          ///< the longest read, except of whole pages that land in place while `large_`
    int depth_ = 0;               ///< the most reads in flight
    uint8_t* stage_ = nullptr;    ///< depth_ aligned buffers of one piece each; null if the file needs no alignment
    std::vector<Piece> pieces_;
    std::vector<Piece> demand_pieces_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct PrefetchItem {
        uint64_t gen = 0;
        std::vector<Blob> blobs;
    };
    std::vector<Blob> batch_;
    std::deque<PrefetchItem> prefetch_queue_;
    uint64_t prefetch_submit_gen_ = 0;
    std::atomic<uint64_t> prefetch_done_gen_{0};
    std::atomic<uint64_t> prefetch_promoted_gen_{0};
    std::atomic<bool> prefetch_cancel_all_{false};
    std::atomic<bool> demand_pending_{false};
    std::atomic<bool> prefetch_pending_{false};
    bool ready_ = false, done_ = true, ok_ = true, quit_ = false;
    bool demand_running_ = false;
    bool prefetch_running_ = false;
    bool direct_open_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
