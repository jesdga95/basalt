// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup or visit to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: a piece lands straight in its slot, a misaligned one through a staging buffer if the file
// needs alignment, so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not
// compete with the RAM tier for memory; whether they do is the caller's choice (see open). A file system that refuses
// unbuffered reads is read through the file cache instead.
#pragma once

#include "basalt/platform/multi_direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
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
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        ReadState* state = nullptr;
    };

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `fd` identifies the open pack and supplies reads through the file cache. `path` names it in diagnostics.
    /// The process also maps the pack, so `Bypass` runs one read at a time on NTFS: it is for a tier whose RAM is sized
    /// to what the machine has left.
    bool open(const std::string& path, int fd, std::string& err,
              platform::FileCache cache = platform::FileCache::BypassOnLinux);
    /// Opens `path` together with validated secondary expert-spill sidecars (`spill_paths`), dispatching unbuffered reads
    /// across all covering drives via JSWQ. Fails fast when any configured sidecar is invalid or unreadable.
    bool open(const std::string& path, int fd, const std::vector<std::string>& spill_paths, uint64_t section_offset,
              uint64_t section_bytes, const uint8_t* section_sha256, std::string& err,
              platform::FileCache cache = platform::FileCache::BypassOnLinux);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: as `open` asked (the reads are asynchronous either way);
    /// a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }
    size_t drive_count() const { return direct_.drive_count(); }
    int in_flight_depth() const { return depth_; }
    std::vector<platform::DriveStats> drive_stats() const { return direct_.drive_stats(); }

    /// Starts reading `blobs` (the previous batch was waited for). The destinations and states stay alive until `wait`.
    /// A caller may consume a destination earlier once its state is Ready (acquire).
    void start(const std::vector<Blob>& blobs);
    bool busy() const { return started_; }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);
    /// Wait until this blob has landed; false if any of its pieces could not be read. Still call `wait` to drain the batch.
    bool wait_one(const ReadState& state, std::string& err);
    /// Waits until more of the entries marked in `reading` have landed, and moves their marks to `landed`, which holds no
    /// others. Entry i of `n` is the blob of `states[index[i]]`; entries may share one. Returns how many landed, 0 when none
    /// was left, -1 when a blob could not be read (the marks mean nothing then). Still call `wait` to drain the batch.
    /// With `wait` false it returns at once: 0 also while every entry left is still out, which keep their marks.
    int next_landed(const ReadState* states, const int* index, bool* reading, bool* landed, int n, bool wait = true);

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
    bool read_direct(const std::vector<Blob>& blobs);
    bool read_buffered(const std::vector<Blob>& blobs);
    void complete(const Blob& blob, bool ok);

    platform::MultiDirectFile direct_;
    int fd_ = -1;
    int depth_ = 0;               ///< max pieces in flight (scales with drive count for multi-NVMe / PCIe 5.0)
    int stage_slots_ = 0;         ///< bounded staging buffers for misaligned pieces (0 if file needs no alignment)
    uint8_t* stage_ = nullptr;    ///< stage_slots_ aligned buffers of one piece each; null if the file needs no alignment
    std::vector<Piece> pieces_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Blob> batch_;
    bool ready_ = false, done_ = false, ok_ = true, quit_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
