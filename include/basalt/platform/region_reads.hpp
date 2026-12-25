// include/basalt/platform/region_reads.hpp - unbuffered reads of one file into one region of memory (Windows).
//
// The region is handed to an I/O ring once, so its pages are locked once and not again for every read. For ordinary memory
// that saves a little. For card memory mapped into the process it decides: locking such a page costs about a microsecond, and
// a core that does nothing else gets 4 GB/s through ReadFile.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::platform {

/// Whether this platform has them. Linux reads into card memory by its dma-buf instead (src/core/card_reads_linux.cpp).
#if defined(_WIN32)
inline constexpr bool kRegionReads = true;
#else
inline constexpr bool kRegionReads = false;
#endif

class RegionReads {
public:
    struct Done {
        uint64_t tag = 0;
        uint32_t bytes = 0;   ///< 0 for a failed read
    };

    RegionReads() = default;
    ~RegionReads();
    RegionReads(const RegionReads&) = delete;
    RegionReads& operator=(const RegionReads&) = delete;

    /// `region` starts at a page and stays valid until this object is gone. At most `depth` reads are in flight.
    bool open(const std::string& path, void* region, uint32_t bytes, uint32_t depth, std::string& err);

    /// Queues `bytes` of the file from `off` for region byte `at`, all three multiples of the drive's sector.
    bool add(uint64_t off, uint32_t at, uint32_t bytes, uint64_t tag);
    /// Starts what is queued.
    bool start();
    /// The finished reads, at most `most`. Waits for one when `block`. -1 when the ring failed.
    int take(Done* out, int most, bool block);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace basalt::platform
