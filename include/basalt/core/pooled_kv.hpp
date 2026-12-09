// include/basalt/core/pooled_kv.hpp - a session's per-position caches backed from a model's KV pool (kv_pool.hpp): each cache
// reserves the address range of the whole context (ElasticArray) and maps it as the conversation grows, so kernels, cache
// addresses and captured graphs are those of contiguous caches and a row's bits do not change. A session's fixed regions
// (add_fixed) come from the same pool while it holds any position, so an idle slot costs nothing. The shared piece a model's
// session builds its ModelSession::kv_back / kv_trim / kv_bytes on.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_pool.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// The pool a model's sessions share, and the lock over it: a prompt read on a worker thread backs its cells beside the
/// serving thread's.
struct SharedKvPool {
    KvPool pool;
    std::mutex mu;
};

/// Bytes [at, at + n) of a cache's cells laid end to end (`row` bytes a cell) between host memory and the card, where cell c
/// lives at dev + c * cs (cs 0: end to end there too). Synchronous.
bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host);

class PooledKv {
public:
    /// A cache of `per_cell` bytes a position over `cells` positions, reserved on the current device and backed on demand;
    /// its fixed address (null with `err` when the range cannot be reserved). With `host_from` below its bytes, the bytes
    /// from there on are pinned host memory (ElasticArray::open), which the pool does not count.
    void* add(uint64_t per_cell, int64_t cells, std::string& err, uint64_t host_from = UINT64_MAX);
    /// Caches of `per_cell[i]` bytes a position over `cells` positions in one range, a position's cells side by side (each
    /// at a 16-byte offset): cache i's cell p at at[i] + p * stride. The range maps whole allocation granules as the
    /// conversation grows, so a sequence's cells cost one granule of every stride x granule positions, not a granule of
    /// every cache. A range of fewer cells than the context (a sliding window's ring, cell p % cells) maps at most its
    /// cells. Returns the stride, 0 with `err` when the range cannot be reserved.
    int64_t add_cells(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err);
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
    bool empty() const { return arrays_.empty(); }
    int64_t backed() const { return backed_; }
    /// The device bytes the caches map now.
    uint64_t backing() const;
    /// ... of them the per-position caches (the fixed regions left out).
    uint64_t cell_backing() const;
    /// One position's bytes across the caches.
    uint64_t position_bytes() const;
    /// The fixed regions' bytes (backed once anything is).
    uint64_t fixed_bytes() const;
    /// Bytes the session takes from the pool's budget while it backs anything, beyond what it maps: device memory it
    /// allocates otherwise meanwhile (its own window graphs, given back with trim(0)).
    void set_unmapped(uint64_t bytes) { unmapped_ = bytes; }
    /// The device bytes back(1) maps from nothing: the fixed regions and one allocation step of every cache.
    uint64_t least_backing() const;
    /// The device bytes back(positions) would map beyond what is mapped now (allocation rounding included).
    uint64_t growth(int64_t positions) const;
    /// False once a cache's map, clear or release could not be confirmed (ElasticArray::usable).
    bool usable() const;
    /// The last back() failed only because the device lacked the memory (nothing was mapped by the failing cache).
    bool out_of_memory() const;

private:
    std::vector<std::unique_ptr<ElasticArray>> arrays_;
    std::vector<uint64_t> cell_, fixed_;   // per array: its bytes a position, or (cell 0) its whole bytes
    int64_t backed_ = 0, stride_ = 0;
    uint64_t unmapped_ = 0;
};

}  // namespace basalt::core
