// include/basalt/platform/multi_direct_file.hpp - multi-drive JSWQ unbuffered async file reader.
//
// Coordinates one primary DirectFile and zero or more secondary DirectFile instances holding full mirrors or
// sorted extent subsets of the same logical byte space. When only one file covers a full range with zero base
// offset, submit/wait/wake forward directly to that DirectFile with zero extra threads or locks.
//
// With multiple drives, each read goes whole to one of the drives that cover its entire byte range, picked by
// Join-Shortest-Weighted-Queue (JSWQ): argmin_i ((in_flight_bytes[i] + req_bytes) / bw_bps[i]), where each drive's
// throughput bw_bps[i] is tracked online via an active-window exponential moving average. A read no drive covers is
// refused; core::FileReads gives the primary the whole file, so every read there has a drive. A failed read halves
// its drive's estimate, at most once per estimator window: failures inside one window cost one halving, and a drive
// that keeps failing stops drawing the reads another drive can serve. Its estimate recovers only through reads that
// succeed, or when the file is reopened.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::platform {

/// One contiguous 4096-aligned mapping from logical offsets to local file offsets on a secondary drive.
struct DriveExtent {
    uint64_t logical_offset = 0;
    uint64_t length = 0;
    uint64_t local_offset = 0;
};

/// Describes one backing file attached to a MultiDirectFile.
struct DriveSpec {
    std::string path;
    int workers = 0;
    FileCache cache = FileCache::Bypass;
    int backing_fd = -1;
    bool full_coverage = true;
    uint64_t logical_base = 0;    ///< start of covered logical range when full_coverage is true
    uint64_t local_base = 0;      ///< matching start offset in `path` when full_coverage is true
    uint64_t coverage_bytes = 0;  ///< 0 = full file size minus local_base when full_coverage is true
    std::vector<DriveExtent> extents;  ///< sorted non-overlapping extents when full_coverage is false
};

struct DriveStats {
    uint64_t reads = 0;
    uint64_t bytes = 0;
    uint64_t errors = 0;
    uint64_t in_flight_bytes = 0;
    double bw_bps = 0.0;
};

/// Stateless-interface Join-Shortest-Weighted-Queue (JSWQ) scheduler with active-window EMA bandwidth tracking.
class JswqScheduler {
public:
    static constexpr double kDefaultBwBps = 2.0e9;
    static constexpr double kMinBwBps = 1.0e6;
    static constexpr double kMaxBwBps = 1.0e11;
    static constexpr double kWindowUs = 2000.0;
    static constexpr double kEmaAlpha = 0.20;

    explicit JswqScheduler(size_t drive_count = 0, double initial_bw_bps = kDefaultBwBps);

    void reset(size_t drive_count, double initial_bw_bps = kDefaultBwBps);
    size_t drive_count() const { return drives_.size(); }

    /// Picks the candidate drive index minimizing (in_flight_bytes + length) / bw_bps.
    /// Returns -1 when `candidates` is empty.
    int select(const int* candidates, size_t count, uint32_t length) const;

    /// Records a newly submitted read on `drive` at monotonic timestamp `now_us`.
    void on_submit(int drive, uint32_t length, double now_us);

    /// Records a completed read on `drive` at monotonic timestamp `now_us`.
    void on_complete(int drive, uint32_t submitted_length, uint32_t bytes_transferred, double now_us, bool ok);

    DriveStats stats(int drive) const;

private:
    struct State {
        uint64_t in_flight_bytes = 0;
        uint64_t reads = 0;
        uint64_t bytes = 0;
        uint64_t errors = 0;
        uint64_t samples = 0;
        double bw_bps = kDefaultBwBps;
        double last_ts_us = 0.0;
        double window_active_us = 0.0;
        uint64_t window_bytes = 0;
        double last_demote_us = 0.0;
        bool busy = false;
    };
    std::vector<State> drives_;
};

class MultiDirectFile {
public:
    static constexpr size_t kMaxDrives = 16;
    static constexpr uint64_t WAKE_TAG = DirectFile::WAKE_TAG;

    MultiDirectFile();
    ~MultiDirectFile();
    MultiDirectFile(const MultiDirectFile&) = delete;
    MultiDirectFile& operator=(const MultiDirectFile&) = delete;

    /// Opens a single backing file (zero-overhead direct passthrough).
    bool open_single(const std::string& path, std::string& err, int workers = 0,
                     FileCache cache = FileCache::Bypass, int backing_fd = -1);

    /// Opens one or more backing files. Drive 0 is the primary; additional drives carry full mirrors or extent maps.
    /// Fails cleanly without leaking handles if any drive cannot be opened or has invalid extents.
    bool open(const std::vector<DriveSpec>& specs, std::string& err);

    void close();
    bool is_open() const;
    size_t drive_count() const;
    /// Whether the reads of the primary file bypass the OS page cache.
    bool bypasses_cache() const;
    /// True when async reads must satisfy sector alignment. False only on single-drive Windows cached passthrough.
    bool needs_alignment() const;
    /// Primary backing file size in bytes.
    uint64_t size() const;
    static constexpr uint32_t alignment() { return DirectFile::alignment(); }

    /// Queue one aligned read at a logical byte offset.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Queue a batch of aligned reads; returns leading accepted count.
    size_t submit_batch(const ReadRequest* reqs, size_t count, std::string& err);

    /// Wait for up to `max` completions; `timeout_ms` < 0 waits indefinitely, 0 polls. Once waiting on a drive has
    /// failed it gives 0 when nothing is left to hand out: close the reader then.
    int wait(Completion* out, int max, int timeout_ms);

    /// Wake a thread blocked in `wait` (delivers one WAKE_TAG completion).
    void wake();

    /// Snapshot of per-drive counters and bandwidth estimates.
    std::vector<DriveStats> drive_stats() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace basalt::platform
