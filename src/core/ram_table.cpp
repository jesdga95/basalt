// src/core/ram_table.cpp - see include/basalt/core/ram_table.hpp.
#include "basalt/core/ram_table.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <thread>
#include <utility>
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

uint64_t table_fingerprint(const std::string& path, const std::string& identity, uint64_t fsize,
                           uint64_t offset, uint64_t bytes) {
    uint64_t h = mix_canonical_path(14695981039346656037ull, path);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(identity.data()), identity.size(), h);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(&fsize), sizeof(fsize), h);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(&offset), sizeof(offset), h);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(&bytes), sizeof(bytes), h);
    return h;
}

}  // namespace

bool RamTable::open(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                    std::string& err, bool defer_attach, std::shared_ptr<const platform::OpenedFile> file) {
    return open_shared(path, offset, bytes, part, plan, SharedRamRegion::env_group(), err, defer_attach, std::move(file));
}

bool RamTable::open_shared(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                           const std::string& share_group, std::string& err, bool defer_attach,
                           std::shared_ptr<const platform::OpenedFile> file) {
    close();
    err.clear();
    if (bytes == 0) return true;
    uint64_t fsize = file ? file->size() : 0;
    if ((!file && !platform::file_size(path, fsize)) || offset > fsize || bytes > fsize - offset) {
        err = std::string(part) + " range exceeds " + path;
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const double gib = (double) bytes / 1073741824.0;

    std::string identity;
    if (!share_group.empty() && (!file || file->identity(identity))) {
        const std::string key =
            SharedRamRegion::make_key(share_group, "rt", table_fingerprint(path, identity, fsize, offset, bytes));
        if (shared_.open(key, bytes, part, defer_attach)) {
            data_ = shared_.data();
            bytes_ = bytes;
            if (shared_.is_owner()) {
                back_pages(data_, bytes);
                if (platform::hugepage_hint_withheld()) {
                    const auto c0 = std::chrono::steady_clock::now();
                    const platform::Collapse c = platform::collapse_hugepages(data_, bytes);
                    basalt::log::info("basalt", "%s %s (%.1f s)", part,
                                      c == platform::Collapse::Done       ? "collapsed into transparent huge pages"
                                      : c == platform::Collapse::Deferred ? "left to khugepaged for huge pages"
                                                                          : "stays on base pages (the kernel refused)",
                                      seconds_since(c0));
                }
                std::string held_how;
                held_ = hold_ram(data_, bytes, held_how);
                if (held_) hold_bytes_ = bytes;
                else
                    basalt::log::warn("basalt", "%s not held in RAM (%s); its pages stay resident but can be paged out",
                                      part, held_how.c_str());
                attached_ = false;

                LoadItem it;
                it.file = plan.file(path, file);
                it.off = offset;
                it.bytes = bytes;
                it.host = data_;
                it.part = part;
                plan.add(it);
                plan.after_reads([this](std::string&) {
                    shared_.mark_ready();
                    return true;
                });
                basalt::log::info("basalt", "%s %.2f GiB: shared RAM created (key=%s) in %.1f s (%s), read in the start's pass",
                                  part, gib, key.c_str(), seconds_since(t0), held_ ? held_how.c_str() : "not held");
                return true;
            }
            std::string held_how;
            held_ = hold_ram(data_, bytes, held_how);
            if (held_) hold_bytes_ = bytes;
            if (defer_attach) {
                pending_attach_ = true;
                pending_path_ = path;
                pending_part_ = part;
                pending_offset_ = offset;
                pending_file_ = file;
                return true;
            }
            attached_ = true;
            basalt::log::info("basalt", "%s %.2f GiB: attached to shared RAM (key=%s) in %.1f s (%s), skipping duplicate read",
                              part, gib, key.c_str(), seconds_since(t0), held_ ? held_how.c_str() : "shared resident");
            return true;
        }
        basalt::log::warn("basalt", "%s shared RAM unavailable; falling back to private RAM", part);
    }

    // Default private anonymous RAM path.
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
    it.file = plan.file(path, file);
    it.off = offset;
    it.bytes = bytes;
    it.host = data_;
    it.part = part;
    plan.add(it);
    basalt::log::info("basalt", "%s %.2f GiB: its RAM taken in %.1f s (%s; %s), read in the start's pass", part, gib,
                      seconds_since(t0), note.c_str(), held_ ? held_how.c_str() : "not held");
    return true;
}

bool RamTable::await_ready(std::string& err) {
    err.clear();
    if (!pending_attach_) return true;
    pending_attach_ = false;
    if (shared_.await_ready(pending_part_.c_str())) {
        attached_ = true;
        basalt::log::info("basalt", "%s %.2f GiB: attached to shared RAM, duplicate read skipped",
                          pending_part_.c_str(), (double) bytes_ / 1073741824.0);
        pending_path_.clear();
        pending_part_.clear();
        pending_offset_ = 0;
        pending_file_.reset();
        return true;
    }
    // The owner never published its bytes: fall back to a private copy, read synchronously now (the
    // shared open already returned, so the start's pass cannot carry this read any more).
    basalt::log::warn("basalt", "%s shared RAM attach failed; falling back to private RAM", pending_part_.c_str());
    // open_shared closes this mapping and clears the pending fields. Keep the label alive through run().
    const std::string path = pending_path_, part = pending_part_;
    LoadPlan retry;
    if (!open_shared(path, pending_offset_, bytes_, part.c_str(), retry, {}, err, false, pending_file_)) return false;
    Loader loader;
    if (loader.run(retry, err)) return true;
    close();
    return false;
}

void RamTable::close() {
    if (hold_bytes_ > 0) release_ram(data_, hold_bytes_);
    shared_.close();
    pending_attach_ = false;
    pending_path_.clear();
    pending_part_.clear();
    pending_offset_ = 0;
    pending_file_.reset();
    if (mapping_base_ != nullptr) platform::free_region(mapping_base_, mapping_bytes_);
    data_ = nullptr;
    bytes_ = 0;
    mapping_base_ = nullptr;
    mapping_bytes_ = 0;
    hold_bytes_ = 0;
    held_ = false;
    attached_ = false;
}

const uint8_t* RamTable::device() const { return hold_bytes_ > 0 ? held_ram_device(data_) : nullptr; }

}  // namespace basalt::core
