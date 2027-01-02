// include/basalt/core/pooled_kv.hpp - a session's per-position caches backed from a model's KV pool (kv_pool.hpp): each cache
// reserves the address range of the whole context (ElasticArray) and maps it as the conversation grows, so kernels, cache
// addresses and captured graphs are those of contiguous caches and a row's bits do not change. A session's fixed regions
// (add_fixed) come from the same pool while it holds any position, so an idle slot costs nothing. The shared piece a model's
// session builds its ModelSession::kv_back / kv_trim / kv_bytes on.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_pool.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/pooled_kv_cow.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

struct HostKvCopyTestAccess;

namespace basalt::core {

/// The pool a model's sessions share, and the lock over it: a prompt read on a worker thread backs its cells beside the
/// serving thread's.
struct SharedKvPool {
    KvPool pool;
    mutable std::mutex mu;
    /// The pages the sessions' growth takes from (kv_reservoir.hpp): empty unless a floor is held.
    KvReservoir reservoir;
    /// The floor asked on this card (--kv-pool full|N; 0: none) and the room the start leaves it (hold_kv_floor).
    int64_t floor_asked = 0;
    KvFloorCard floor_card;
    /// The pages of one conversation of the whole context on this card, set when a floor is held (ExpertTierSpec::kv_floor_one_conv).
    uint64_t floor_one_conv = 0;
    /// Makes the reservoir the page source of the current device's sessions before the floor is held, for a model whose
    /// sessions back positions while it loads (KvReservoir::open). False with `err` without virtual memory management.
    bool open_reservoir(std::string& err);
    /// Holds `bytes` of the current device as the floor (--kv-pool full|N): before any session backs a position, or after
    /// open_reservoir, the pages its sessions took since counting toward it. False with `err` when the driver has no virtual
    /// memory management or the card cannot give them.
    bool hold_floor(uint64_t bytes, std::string& err);
};

/// Holds a model's KV floor on the current device (--kv-pool full|N; core/kv_floor.hpp) as `shape` lays it out on the card,
/// out of the pool's `budget` and what the card has free (the pages an opened reservoir already has counted in) beyond
/// `shape.after`, what the start still places on it once the floor is held (kv_floor_room). A floor past that room is
/// refused with the numbers and the largest count of tokens that fits (the floor is never cut to what fits). With `defer`
/// it is not refused here: nothing is held, the start goes on and check_kv_floors refuses it once the slots are made, the
/// count it names counting their buffers too (a model whose cards hold one floor each names the count every card fits).
bool hold_kv_floor(SharedKvPool& shared, int64_t floor, const KvFloorShape& shape, uint64_t budget, std::string& err, bool defer = false);

/// Once a model's pool budgets are final (the slots' own buffers placed): every card's floor must fit its room at the hold
/// and its budget less `unmapped`, the bytes the sessions count beside their pages there. Refused (kv_floor_refusal) with the
/// first card short and the largest count of tokens every card fits. Reads the plans hold_kv_floor kept with `defer`, then
/// drops them (they read the start's state).
struct KvFloorCheck {
    SharedKvPool* shared = nullptr;
    uint64_t unmapped = 0;
};
bool check_kv_floors(const std::vector<KvFloorCheck>& cards, std::string& err);

/// Bytes [at, at + n) of a cache's cells laid end to end (`row` bytes a cell) between host memory and the card, where cell c
/// lives at dev + c * cs (cs 0: end to end there too). Synchronous.
bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host);

class PooledKv {
public:
    /// A cache of `per_cell` bytes a position over `cells` positions, reserved on the current device and backed on demand;
    /// its fixed address (null with `err` when the range cannot be reserved). With `shareable`, maps one granule per
    /// handle so complete immutable prefix granules can be copy-on-write shared across sessions.
    /// For host VMM, all_devices maps into the selected devices (all host-mappable GPUs when null).
    void* add(uint64_t per_cell, int64_t cells, std::string& err, bool host_vmm = false, bool shareable = false,
              bool all_devices = false, const std::vector<int>* devices = nullptr);
    /// Caches of `per_cell[i]` bytes a position over `cells` positions in one range, a position's cells side by side (each
    /// at a 16-byte offset): cache i's cell p at at[i] + p * stride. The range maps whole allocation granules as the
    /// conversation grows, so a sequence's cells cost one granule of every stride x granule positions, not a granule of
    /// every cache. A range of fewer cells than the context (a sliding window's ring, cell p % cells) maps at most its
    /// cells. Returns the stride, 0 with `err` when the range cannot be reserved.
    int64_t add_cells(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err,
                      bool host_vmm = false, bool shareable = false);
    /// The stride of the first add_cells range (0: none).
    int64_t stride() const { return stride_; }
    /// A region of `bytes` (a session's recurrent state and window buffers) backed whole while any position is: by the
    /// first back(), given back by trim(0). Its fixed address (null with `err`).
    void* add_fixed(uint64_t bytes, std::string& err);
    /// The first `positions` positions of every cache backed from `shared` (new pages zeroed on `stream`), each map leaving
    /// `keep_free` device bytes free. False with nothing counted when the pool is short (`refused`) or a map failed (`err`).
    bool back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err, uint64_t keep_free = 0);
    /// Every cache past `positions` given back to `shared` (the device is synchronised first: ElasticArray::trim).
    void trim(int64_t positions, SharedKvPool& shared);
    /// Maps all complete physical granules of `src`'s shareable per-position caches strictly inside `[0, positions)`
    /// read-only at the same offsets in `this` (zero new physical VRAM and zero copy), trimming any stale read-only tail
    /// past the newly shared prefix and crediting `shared` for any replaced or trimmed sole-owner pages. Fixed regions and
    /// non-shareable/host-VMM/plain caches are untouched. Returns total bytes shared (0 with empty `err` when inapplicable;
    /// non-empty `err` on a fatal mapping error).
    /// With append_only, preserve existing mappings and stage only missing pages. Returns the eventual prefix size.
    uint64_t share_prefix_from(PooledKv& src, int64_t positions, SharedKvPool& shared, std::string& err, bool append_only = false);
    /// Unmaps stale read-only shared granules strictly past `keep_positions` without copy-on-write duplication (`<= 0`
    /// releases all backing like `trim(0)` when read-only pages are held). Returns `usable()`.
    bool trim_read_only(int64_t keep_positions, SharedKvPool& shared);
    /// Ensures every backed per-position granule overlapping `[position, end)` is privately writable (copy-on-write),
    /// charging `shared` for newly allocated physical pages (`use_count > 1`) while flipping sole-owner pages in place.
    /// O(1) no-op when `position` lies past all read-only granules.
    bool privatize_from(int64_t position, SharedKvPool& shared, void* stream, bool& refused, std::string& err,
                        uint64_t keep_free = 0, int64_t end = INT64_MAX);
    /// Whether any per-position cache currently holds read-only shared prefix granules.
    bool has_read_only() const;
    /// Whether any read-only shared prefix granule overlaps `[position, backed())`.
    bool needs_privatize(int64_t position) const;
    /// Physical device bytes `privatize_from(position)` would allocate for still-shared granules (`use_count > 1`).
    uint64_t privatize_bytes(int64_t position, int64_t end = INT64_MAX) const;
    /// Physical device bytes backed by granules currently shared with at least one other session.
    uint64_t shared_bytes() const;
    /// Physical bytes mapped by this session not yet recorded in `seen` (adds their handles to `seen`).
    uint64_t unique_backing(std::unordered_set<unsigned long long>& seen) const;
    /// Physical device VRAM bytes mapped by this session not yet recorded in `seen` (excluding host-VMM arrays).
    uint64_t unique_device_backing(std::unordered_set<unsigned long long>& seen) const;
    /// If `ptr` lies within one of this session's caches and `other_ptr` lies at the same offset in `other`'s matching
    /// cache, returns the shared physical byte prefix `[0, returned)` and sets `ptr_offset`; otherwise 0.
    uint64_t shared_prefix_for_ptr(const PooledKv& other, const void* ptr, const void* other_ptr,
                                   uint64_t& ptr_offset) const;
    bool empty() const { return arrays_.empty(); }
    int64_t backed() const { return backed_; }
    /// The device bytes the caches map now (host-VMM arrays included).
    uint64_t backing() const;
    /// The device VRAM bytes the caches map now (excluding host-VMM arrays).
    uint64_t device_backing() const;
    /// ... of them the per-position caches (the fixed regions left out).
    uint64_t cell_backing() const;
    /// One position's bytes across the caches.
    uint64_t position_bytes() const;
    /// The fixed regions' bytes (backed once anything is).
    uint64_t fixed_bytes() const;
    /// Bytes the session takes from the pool's budget while it backs anything, beyond what it maps: device memory it
    /// allocates otherwise meanwhile (its own window graphs, given back with trim(0)).
    void set_unmapped(uint64_t bytes) { unmapped_ = bytes; }
    uint64_t unmapped() const { return unmapped_; }
    /// The bytes trim(0) gives back to the pool: mapped non-plain pages plus unmapped bytes while backed > 0.
    uint64_t pool_held() const;
    /// Tri-state pool-fit check (kv_pool_fits_after) for backing `positions` once `freed` leaves via trim(0).
    int fits_after(int64_t positions, const SharedKvPool& shared, const PooledKv& freed) const;
    /// The device bytes back(1) maps from nothing: the fixed regions and one allocation step of every cache.
    uint64_t least_backing() const;
    /// The device bytes back(positions) would map beyond what is mapped now (allocation rounding included).
    uint64_t growth(int64_t positions) const;
    /// The host-VMM bytes back(positions) would map beyond what is mapped now (allocation rounding included).
    uint64_t host_growth(int64_t positions) const;
    /// The device bytes of pages a session maps to back `positions` positions from nothing, allocation rounding included: its
    /// caches' cells and fixed regions, without the unmapped bytes (set_unmapped) that are not pages, whatever is backed now.
    /// 0 without virtual memory management, where the caches are allocated whole when they are made.
    uint64_t pages_growth(int64_t positions) const;
    /// False once a cache's map, clear or release could not be confirmed (ElasticArray::usable).
    bool usable() const;
    /// The last back() failed only because the device lacked the memory (nothing was mapped by the failing cache).
    bool out_of_memory() const;
    /// The last back() failed because a host-VMM cache ran out of host memory.
    bool host_out_of_memory() const;
    /// Whether the first `n` caches (`n > 0`) are all usable and backed by CPU-accessible host NUMA virtual memory.
    bool host_vmm(size_t n) const;

private:
    friend struct ::HostKvCopyTestAccess;
    void release_all_locked(SharedKvPool& shared);
    void recompute_backed_locked();
    std::vector<std::unique_ptr<ElasticArray>> arrays_;
    std::vector<uint64_t> cell_, fixed_;   // per array: its bytes a position, or (cell 0) its whole bytes
    int64_t backed_ = 0, stride_ = 0;
    uint64_t unmapped_ = 0, unmapped_held_ = 0;
};

}  // namespace basalt::core
