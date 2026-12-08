// src/core/ram_table.cpp - see include/basalt/core/ram_table.hpp.
#include "basalt/core/ram_table.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

namespace basalt::core {
namespace {

// Backs every page of a fresh region: one write per 4 KiB, on a few threads.  The memory is then taken, whatever
// reads the free RAM next.
void back_pages(uint8_t* p, uint64_t bytes) {
    constexpr uint64_t kPage = 4096, kSlice = 64ull << 20;
    const uint64_t slices = (bytes + kSlice - 1) / kSlice;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n = (unsigned) std::min<uint64_t>({8, slices, hw > 0 ? hw : 1});
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < n; ++t)
        pool.emplace_back([=] {
            for (uint64_t s = t; s < slices; s += n) {
                const uint64_t end = std::min(bytes, (s + 1) * kSlice);
                for (uint64_t off = s * kSlice; off < end; off += kPage) p[off] = 0;
            }
        });
    for (std::thread& t : pool) t.join();
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

bool RamTable::open(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                    std::string& err) {
    close();
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize)) {
        err = std::string("the ") + part + ": cannot stat " + path;
        return false;
    }
    if (offset > fsize || bytes > fsize - offset) {
        err = std::string("the ") + part + " extends past the end of " + path;
        return false;
    }
    if (bytes == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const double gib = (double) bytes / (double) (1ull << 30);
    platform::RegionBacking backing = platform::RegionBacking::NormalPages;
    std::string note;
    void* p = platform::alloc_region(bytes, backing, note, "", 0, mapping_base_, mapping_bytes_);
    if (p == nullptr) {
        err = std::string("the ") + part + " needs " + std::to_string((bytes + (1ull << 20) - 1) >> 20) +
              " MiB of RAM, which the system did not give (" + note + ")";
        return false;
    }
    data_ = static_cast<uint8_t*>(p);
    bytes_ = bytes;
    back_pages(data_, bytes);
    std::string held_how = "huge pages the OS never pages out";
    if (backing == platform::RegionBacking::LargePages) {
        held_ = true;
    } else {
        const uint64_t span = mapping_bytes_ ? mapping_bytes_ : bytes;
        // Pages backed as base pages (the kernel's defrag policy would have stalled the faults on compaction) get their
        // huge pages now: every token's row gathers read the table, and held pages do not move.
        if (platform::hugepage_hint_withheld()) {
            const auto c0 = std::chrono::steady_clock::now();
            const platform::Collapse c = platform::collapse_hugepages(data_, span);
            basalt::log::info("basalt", "%s %s (%.1f s)", part,
                              c == platform::Collapse::Done       ? "collapsed into transparent huge pages"
                              : c == platform::Collapse::Deferred ? "left to khugepaged for huge pages"
                                                                  : "stays on base pages (the kernel refused)",
                              seconds_since(c0));
        }
        held_ = hold_ram(data_, span, held_how);
        if (held_) hold_bytes_ = span;
        else
            basalt::log::warn("basalt", "%s not held in RAM (%s); its pages stay resident but can be paged out", part,
                              held_how.c_str());
    }
    LoadItem it;
    it.file = plan.file(path);
    it.off = offset;
    it.bytes = bytes;
    it.host = data_;
    it.part = part;
    plan.add(it);
    basalt::log::info("basalt", "%s %.2f GiB: its RAM taken in %.1f s (%s; %s), read in the start's pass", part, gib,
                      seconds_since(t0), note.c_str(), held_ ? held_how.c_str() : "not held");
    return true;
}

void RamTable::close() {
    if (hold_bytes_ > 0) release_ram(data_, hold_bytes_);
    if (mapping_base_ != nullptr) platform::free_region(mapping_base_, mapping_bytes_);
    data_ = nullptr;
    bytes_ = 0;
    mapping_base_ = nullptr;
    mapping_bytes_ = 0;
    hold_bytes_ = 0;
    held_ = false;
}

const uint8_t* RamTable::device() const { return hold_bytes_ > 0 ? held_ram_device(data_) : nullptr; }

}  // namespace basalt::core
