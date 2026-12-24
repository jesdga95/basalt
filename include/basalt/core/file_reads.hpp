// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup that routes to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: an aligned piece lands straight in its slot, a misaligned one through a staging buffer,
// so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not compete with
// the RAM tier for memory; on Windows, where the pack is also mapped, that is the tier's choice (see open). A file
// system that refuses unbuffered reads is read through the file cache instead.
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

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache. `mapped_elsewhere` (the default):
    /// the process also maps the pack, so Windows reads it through the file cache, concurrently
    /// (platform::DirectFile::open); false reads it around the cache there too, which NTFS runs one read at a time, for a
    /// tier whose RAM is sized to what the machine has left.
    bool open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere = true);
    /// Opens `path` together with validated secondary expert-spill sidecars (`spill_paths`), dispatching unbuffered reads
    /// across all covering drives via JSWQ. Fails fast when any configured sidecar is invalid or unreadable.
    bool open(const std::string& path, int fd, const std::vector<std::string>& spill_paths, uint64_t section_offset,
              uint64_t section_bytes, const uint8_t* section_sha256, std::string& err, bool mapped_elsewhere = true);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: on Windows only when opened with `mapped_elsewhere` false (the reads
    /// are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }
    size_t drive_count() const { return direct_.drive_count(); }
    double effective_bw_bps() const { return direct_.effective_bw_bps(); }
    std::vector<platform::DriveStats> drive_stats() const { return direct_.drive_stats(); }

    /// Starts reading `blobs` (the previous batch was waited for). The destinations and states stay alive until `wait`.
    /// A caller may consume a destination earlier once its state is Ready (acquire).
    void start(const std::vector<Blob>& blobs);
    bool busy() const { return started_; }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);
    /// Wait until this blob has landed; false if any of its pieces could not be read. Still call `wait` to drain the batch.
    bool wait_one(const ReadState& state, std::string& err);

private:
    struct Piece {
        uint64_t at = 0;          ///< aligned file offset of the read
        uint32_t length = 0;      ///< aligned length of the read
        uint32_t skip = 0;        ///< bytes of the read before the wanted ones
        uint32_t copy = 0;        ///< wanted bytes
        uint8_t* dst = nullptr;
        bool direct = false;      ///< lands in dst without a staging copy (offset, length and dst are 4096-aligned)
        size_t blob = 0;
    };
    void run();
    bool read_direct(const std::vector<Blob>& blobs);
    bool read_buffered(const std::vector<Blob>& blobs);
    void complete(const Blob& blob, bool ok);

    platform::MultiDirectFile direct_;
    int fd_ = -1;
    uint8_t* stage_ = nullptr;    ///< kDepth aligned buffers of one piece each
    std::vector<Piece> pieces_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Blob> batch_;
    bool ready_ = false, done_ = false, ok_ = true, quit_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
