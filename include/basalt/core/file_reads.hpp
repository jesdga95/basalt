// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup that routes to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: an aligned piece lands straight in its slot, a misaligned one through a staging buffer,
// so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not compete with
// the RAM tier for memory; on Windows, where the pack is also mapped, that is the tier's choice (see open). A file
// system that refuses unbuffered reads is read through the file cache instead.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace basalt::core {

class FileReads {
public:
    enum class Priority { Demand, Prefetch };

    /// `bytes` of the file at `off` go to `dst`.  When `ready` is non-null, it is set to 1 (release) as soon as all
    /// pieces of this blob have landed (or been dropped as stale).
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        std::atomic<uint8_t>* ready = nullptr;
        uint64_t tag = 0;     ///< caller-assigned id for promote()
        int32_t layer = -1;   ///< layer id for drop_stale()
    };

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache. `mapped_elsewhere` (the default):
    /// the process also maps the pack, so Windows reads it through the file cache, concurrently
    /// (platform::DirectFile::open); false reads it around the cache there too, which NTFS runs one read at a time, for a
    /// tier whose RAM is sized to what the machine has left.
    bool open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere = true);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: on Windows only when opened with `mapped_elsewhere` false (the reads
    /// are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }

    /// Enqueue `blobs` at `prio`.  Demand reads are issued whole when 4096-aligned and preempt Prefetch reads;
    /// Prefetch reads are split into 512 KiB chunks and capped in flight.
    void enqueue(const std::vector<Blob>& blobs, Priority prio);
    /// Convenience wrapper for `enqueue(blobs, Priority::Demand)`.
    void start(const std::vector<Blob>& blobs);
    bool busy() const { return demand_pending_.load(std::memory_order_acquire) > 0; }
    /// Promote any still-queued Prefetch pieces matching `tag` to Demand priority.  Returns true if any moved.
    bool promote(uint64_t tag);
    /// Drop any unstarted Prefetch pieces for `layer` (marks their `ready` flag to 1 so slots are released).
    void drop_stale(int32_t layer);

    /// Wait until all Demand reads have landed; false (with `err`) when a Demand blob could not be read.
    bool wait(std::string& err);
    /// Wait until `ready` becomes non-zero (or all Demand reads finish).  Returns false (with `err`) only if a Demand
    /// read failed.
    bool wait_one(const std::atomic<uint8_t>& ready, std::string& err);

private:
    struct Piece {
        uint64_t at = 0;          ///< aligned file offset of the read
        uint32_t length = 0;      ///< aligned length of the read
        uint32_t skip = 0;        ///< bytes of the read before the wanted ones
        uint32_t copy = 0;        ///< wanted bytes
        uint8_t* dst = nullptr;
        bool direct = false;      ///< lands in dst without a staging copy (offset, length and dst are 4096-aligned)
        bool prefetch = false;
        uint64_t req_id = 0;
        uint64_t tag = 0;
        int32_t layer = -1;
    };
    struct Req {
        uint32_t rem = 0;
        std::atomic<uint8_t>* ready = nullptr;
        uint64_t tag = 0;
        bool demand = false;
    };

    void run();
    void run_direct();
    void run_buffered();
    void finish_piece(uint64_t req_id, bool ok);

    platform::DirectFile direct_;
    int fd_ = -1;
    uint8_t* stage_ = nullptr;    ///< kDepth aligned buffers of one piece each
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Piece> q_demand_;
    std::deque<Piece> q_prefetch_;
    std::unordered_map<uint64_t, Req> reqs_;
    uint64_t next_req_id_ = 1;
    std::atomic<int> demand_pending_{0};
    std::atomic<int> waiters_{0};
    bool demand_ok_ = true;
    bool quit_ = false;
};

}  // namespace basalt::core
