// include/basalt/core/elastic_array.hpp - a device array that reserves its whole address range up front and backs it with
// physical memory as it is used. The address never moves, so kernel arguments and captured graphs stay valid.
#pragma once

#include "basalt/core/kv_reservoir.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

struct HostKvCopyTestAccess;

namespace basalt::core {

class ElasticArray {
public:
    ElasticArray() = default;
    ~ElasticArray();
    ElasticArray(const ElasticArray&) = delete;
    ElasticArray& operator=(const ElasticArray&) = delete;

    /// Reserves `bytes` of address space; a grow maps whole steps of `step_granules` allocation granules. Without virtual
    /// memory management the whole array is allocated at once. Shareable ranges map one granule per handle so a prefix
    /// can end inside a grow; other ranges cap each mapping at 8 MiB (rounded up to a step) unless backed by a reservoir.
    /// With `host_vmm`, backs the range with host NUMA VMM (pinned host RAM mapped into the GPU) when supported.
    /// With `all_devices`, maps host-VMM extents into `devices` (or every host_mappable GPU when `devices` is null).
    bool open(uint64_t bytes, std::string& err, uint32_t step_granules = 4, bool shareable = false, bool host_vmm = false,
              bool all_devices = false, const std::vector<int>* devices = nullptr);
    /// The array on `bytes` of a range another array reserved, from `base` (whole granules from a granule; needs virtual
    /// memory management): this array backs and gives back its bytes there and never releases the range, which outlives it.
    bool open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules = 4);
    /// Backs at least the first `bytes` bytes (rounded up to the allocation granularity; the new bytes are zeroed, on
    /// `stream`, which this waits for: null is the legacy stream, whose work queues behind whatever else runs on the card).
    /// False with `err` when the device has no memory for them with `keep_free` left; what was backed stays.
    /// With an active `reservoir` (a held KV floor) the new bytes are backed by its pages, one granule each: the floor's free
    /// pages first (no device memory is asked for), new ones above it (those need `keep_free` left free). An array that
    /// has backing keeps the source of its first bytes (the reservoir, or its own mappings) until a trim leaves it none.
    bool ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream = nullptr,
                KvReservoir* reservoir = nullptr, uint64_t* freed_physical = nullptr);
    /// The device bytes ensure(bytes) would back beyond what is backed now (its rounding included); 0 when it backs nothing.
    uint64_t growth(uint64_t bytes) const;
    /// The device bytes ensure(bytes) backs from nothing (its rounding included), whatever is backed now; 0 for a plain
    /// array, which is backed whole from open.
    uint64_t span(uint64_t bytes) const;
    /// Gives back the whole allocations that lie past `bytes` (the device is synchronised first); the address range stays.
    /// Nothing is released when the device cannot be confirmed idle or the array's backing is uncertain.
    /// With an active `reservoir` the pages go back to it (the floor first, the driver above it).
    /// When `freed_physical` is set, stores the physical bytes whose last reference was dropped by this call.
    void trim(uint64_t bytes, KvReservoir* reservoir = nullptr, uint64_t* freed_physical = nullptr);
    /// The physical device bytes trim(bytes) would release (0 for a plain, unusable, or still-shared extent).
    uint64_t reclaimable(uint64_t bytes = 0) const;
    /// Best-effort unmap of all recorded VMM extents (including after the array becomes unusable) so physical
    /// pages return to the reservoir/driver immediately; preserves `unusable_`.
    /// When `freed_physical` is set, stores the physical bytes whose last reference was dropped by this call.
    void release_mappings(uint64_t* freed_physical = nullptr);
    /// Maps all complete physical granules of `src` strictly inside `[0, prefix_bytes)` read-only at the same offsets in
    /// this array (zero new physical VRAM and zero copy). Both arrays must be shareable and VMM-backed on the same device with matching
    /// granularity, and the device must be idle before calling. Returns the byte length `[0, returned)` now shared
    /// (a multiple of `granule()`, 0 when sharing is inapplicable). When `freed_physical` / `src_freed_physical` are set,
    /// stores physical bytes whose last reference was dropped on `this` / `src` (replaced extents or failure rollback).
    /// append_only leaves existing pages alone and returns the eventual length including these untouched pages.
    uint64_t share_prefix_from(ElasticArray& src, uint64_t prefix_bytes, std::string& err,
                               uint64_t* freed_physical = nullptr, uint64_t* src_freed_physical = nullptr, bool append_only = false);
    /// Ensures every backed extent overlapping `[offset, end)` is privately writable (copy-on-write): extents with
    /// sole ownership simply flip back to read-write; shared extents are replaced by fresh private pages copying the full
    /// granule so every cell in a boundary-straddling page stays intact. No-op when `offset >= read_only_end()`.
    /// When `allocated_physical` / `freed_physical` are set, stores physical bytes newly allocated / released by this call.
    bool privatize_from(uint64_t offset, uint64_t keep_free, std::string& err, void* stream = nullptr,
                        KvReservoir* reservoir = nullptr, uint64_t* allocated_physical = nullptr,
                        uint64_t* freed_physical = nullptr, uint64_t end = UINT64_MAX);
    /// Physical bytes that `privatize_from(offset)` would allocate for still-shared read-only granules (`use_count > 1`).
    uint64_t privatize_bytes(uint64_t offset, uint64_t end = UINT64_MAX) const;
    /// False once a new extent's map, clear or release could not be confirmed: the array is not grown or trimmed again.
    bool usable() const { return !unusable_; }
    /// The last ensure failed only because the device lacked the memory (nothing was mapped).
    bool out_of_memory() const { return out_of_memory_; }
    uint8_t* data() const { return base_; }
    uint64_t backed() const { return backed_; }
    uint64_t capacity() const { return reserved_; }
    uint64_t granule() const { return gran_; }
    uint64_t read_only_end() const { return read_only_end_; }
    /// Bytes backed by physical pages currently shared with at least one other ElasticArray.
    uint64_t shared_bytes() const;
    /// Physical bytes mapped by this array not yet recorded in `seen` (tracks shared handles; sole-owner pages skip `seen`).
    uint64_t unique_bytes(std::unordered_set<unsigned long long>& seen) const;
    /// Whether `[0, bytes)` shares every physical granule identically with `other` (aligned to `granule()`).
    uint64_t shared_prefix_with(const ElasticArray& other, uint64_t max_bytes) const;
    /// The array is one whole allocation (no virtual memory management): backed and zeroed from open, never trimmed.
    bool plain() const { return plain_; }
    /// The array maps one granule per physical handle and supports copy-on-write prefix sharing.
    bool shareable() const { return shareable_; }
    /// The array is backed by host NUMA VMM rather than device VRAM.
    bool host_vmm() const { return host_vmm_; }

private:
    friend struct ::HostKvCopyTestAccess;
    struct Page;
    bool ensure_extents(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir,
                        uint64_t* freed_physical);
    std::shared_ptr<Page> alloc_page(KvReservoir* reservoir, uint64_t bytes, bool* oom);
    void recompute_read_only_end();
    struct Extent {
        uint64_t off = 0, bytes = 0;
        std::shared_ptr<Page> page;
        bool read_only = false;
    };
    uint8_t* base_ = nullptr;
    uint64_t reserved_ = 0, backed_ = 0, gran_ = 0, step_ = 0, read_only_end_ = 0;
    int device_ = -1;
    bool unusable_ = false;   // a map, clear or release could not be confirmed: the range's backing is not known
    bool out_of_memory_ = false;
    bool shareable_ = false;
    bool plain_ = false;   // one cudaMalloc, no virtual memory
    bool borrowed_ = false;   // the range is another array's (open_at): it is not released here
    bool host_vmm_ = false;   // backed by host NUMA VMM rather than device VRAM
    bool host_all_devices_ = false;
    bool has_host_devices_ = false;
    std::vector<int> host_devices_;
    std::vector<Extent> extents_;
    KvReservoir* reservoir_ = nullptr;   // the source of extents_' pages (one granule each); null: its own mappings
};

}  // namespace basalt::core
