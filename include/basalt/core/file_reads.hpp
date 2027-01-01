// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup or visit to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: a piece lands straight in its slot, a misaligned one through a staging buffer if the file
// needs alignment, so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not
// compete with the RAM tier for memory; whether they do is the caller's choice (see open). A file system that refuses
// unbuffered reads is read through the file cache instead.
//
// Without a mirror this is one queue of reads on one file, exactly what it always was. With one (--expert-mirror), the
// pieces of a batch alternate between the pack's copy and a byte-identical copy of it on another disk, each read
// through its own queue: the two copies hold the same bytes at the same offsets, so a piece only chooses which disk
// runs it, and one decode step streams off both disks at the same time. A queue that breaks falls back the old way -
// its pieces through the file cache, the surviving queue at full speed - and the mirror is then given up.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

/// A checked copy of one byte range of a file on a second disk: the --expert-mirror of a pack, limited to the
/// range that holds the experts (the copy may be truncated just past it - nothing outside is ever sampled or
/// read). The tier's unbuffered queue takes the path and verifies it itself; this holder adds a buffered
/// descriptor other readers of the same range may share: prompt pools, session readers and the load plan.
/// check() compares sizes and sampled aligned blocks once; from then on serves() hands the copy the range's
/// alternating EXTENTS: whole stretches, odd ones the copy's and even ones the original's. Extents are wide
/// enough that a reader's stream through one is contiguous - the kernel reads that disk ahead inside an
/// extent - while the bytes of any layer or plan still split near evenly over the two disks, so both stream
/// every batch together. A read that fails on the copy is retried on the original: the two agree on every
/// byte of the range.
class MirrorFile {
public:
    MirrorFile() = default;
    ~MirrorFile();
    MirrorFile(const MirrorFile&) = delete;
    MirrorFile& operator=(const MirrorFile&) = delete;
    MirrorFile(MirrorFile&& o) noexcept;
    MirrorFile& operator=(MirrorFile&& o) noexcept;

    /// The copy of `path`'s `lo` .. `hi` bytes at `mirror_path` must hold the range (rounded up to an aligned
    /// end) and agree with the pack's bytes on sampled aligned blocks inside it, read through `pack_fd`
    /// (`pack_path` gives its size when `hi` is 0: the whole file). Success opens the copy's descriptor.
    /// `extent` is the stretch each descriptor streams contiguously; 0: the default. The caller sizes it from
    /// the model's geometry: wide for a per-layer chunk of gigabytes (fewer stream restarts), narrow enough
    /// that one chunk still splits over both disks. Already usable: a cheap no-op, the verdict of the first
    /// check stands.
    bool check(int pack_fd, const std::string& pack_path, const std::string& mirror_path, uint64_t lo, uint64_t hi,
               std::string& why, uint64_t extent = 0);
    bool usable() const { return fd_ >= 0; }
    int fd() const { return fd_; }
    uint64_t lo() const { return lo_; }
    uint64_t hi() const { return hi_; }
    uint64_t extent() const { return extent_; }
    /// Whether a read of `bytes` at `off` may run on the copy: wholly inside the checked range (the copy may
    /// be truncated past it) and inside an extent the copy serves - the odd-numbered ones. A read straddling
    /// an extent boundary stays one read of the start's extent: the copy holds every byte of the range, so
    /// the choice only decides which disk streams it.
    bool serves(uint64_t off, uint64_t bytes) const { return serves(off, bytes, extent_); }
    /// The variant for consumers with their own stream width: a shallow job pool needs extents at most half
    /// its working window, or the two disks relay instead of running together; deeper readers prefer wide
    /// ones. The split is only a routing choice, so any width stays correct.
    bool serves(uint64_t off, uint64_t bytes, uint64_t extent) const {
        return fd_ >= 0 && off >= lo_ && bytes <= hi_ - off && ((off / extent) & 1) != 0;
    }

private:
    static constexpr uint64_t kDefaultExtent = 16ull << 20;   // the stretch both descriptors stream within
    int fd_ = -1;
    uint64_t lo_ = 0, hi_ = 0, extent_ = kDefaultExtent;
};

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
    /// `mirror_path` (empty by default): a second copy of `path` on another disk. The unbuffered pieces then
    /// alternate between the two copies, each read through its own queue, so the two disks stream one batch at
    /// the same time. Only the bytes of `mirror_lo` .. `mirror_hi` are ever read from the copy (a tier passes its
    /// experts section; 0, 0: the whole file), so the copy may be a shorter file that stops just past the range.
    /// One too short for it, whose sampled blocks inside it differ from the pack's, or that cannot be opened for
    /// unbuffered reads, is refused with a warning and the reads stay on the pack's own disk.
    bool open(const std::string& path, int fd, std::string& err,
              platform::FileCache cache = platform::FileCache::BypassOnLinux,
              const std::string& mirror_path = std::string(), uint64_t mirror_lo = 0, uint64_t mirror_hi = 0);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: as `open` asked (the reads are asynchronous either way);
    /// a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_[0].bypasses_cache(); }
    /// Whether the batches are spread over the pack's copy and a mirror of it on another disk.
    bool dual() const { return mirror_.load(std::memory_order_relaxed); }
    /// The bytes that landed through disk `d`'s queue since the open, and the microseconds those reads took
    /// (0: the pack, 1: its mirror). `dual()` says whether there is a second one.
    uint64_t disk_bytes(int d) const { return disk_bytes_[d == 1 ? 1 : 0].load(std::memory_order_relaxed); }
    uint64_t disk_us(int d) const { return disk_us_[d == 1 ? 1 : 0].load(std::memory_order_relaxed); }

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
    /// The mirror must reproduce the pack's bytes in `lo` .. `hi` exactly; sampled aligned blocks decide (see cpp).
    bool mirror_matches(uint64_t lo, uint64_t hi, const std::string& mirror_path, std::string& why) const;

    static constexpr int kDisks = 2;    ///< the pack's queue, and its mirror's when one is open
    platform::DirectFile direct_[kDisks];
    int fd_ = -1;
    uint8_t* stage_[kDisks] = {};   ///< per queue: kDepth aligned staging buffers; null where no alignment is needed
    std::atomic<bool> mirror_{false};
    std::atomic<uint64_t> disk_bytes_[kDisks] = {}, disk_us_[kDisks] = {};
    std::vector<Piece> pieces_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Blob> batch_;
    bool ready_ = false, done_ = false, ok_ = true, quit_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
