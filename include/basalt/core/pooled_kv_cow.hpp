// include/basalt/core/pooled_kv_cow.hpp - pure boundary and pool-accounting helpers for PooledKv VMM copy-on-write
// prefix sharing. No device or CUDA dependency so host tests exercise every granule and budget invariant directly.
#pragma once

#include "basalt/core/kv_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::core {

/// Overflow-safe `positions * cell_bytes`, clamped to `capacity` (0 when `positions <= 0`).
inline uint64_t pooled_kv_span_bytes(uint64_t cell_bytes, int64_t positions, uint64_t capacity) {
    if (positions <= 0 || cell_bytes == 0 || capacity == 0) return 0;
    const uint64_t p = (uint64_t) positions;
    if (p > capacity / cell_bytes) return capacity;
    return p * cell_bytes;
}

/// Byte split of one per-position cache array for prefix sharing followed by tail D2D copy:
/// complete granules strictly inside `[0, share_limit)` are mapped read-only; `[tail_offset, total_bytes)` is copied.
struct PooledPrefixSpan {
    uint64_t total_bytes = 0;
    uint64_t share_bytes = 0;
    uint64_t tail_offset = 0;
    uint64_t tail_bytes = 0;
};

inline PooledPrefixSpan pooled_kv_prefix_span(uint64_t cell_bytes, int64_t copy_positions, int64_t share_positions,
                                              uint64_t capacity, uint64_t granule, bool shareable) {
    PooledPrefixSpan out;
    if (copy_positions <= 0 || cell_bytes == 0 || capacity == 0) return out;
    out.total_bytes = pooled_kv_span_bytes(cell_bytes, copy_positions, capacity);
    const int64_t clamped_share = std::clamp<int64_t>(share_positions, 0, copy_positions);
    const uint64_t share_limit = pooled_kv_span_bytes(cell_bytes, clamped_share, capacity);
    if (shareable && granule > 0) out.share_bytes = (share_limit / granule) * granule;
    out.tail_offset = out.share_bytes;
    out.tail_bytes = out.total_bytes > out.share_bytes ? out.total_bytes - out.share_bytes : 0;
    return out;
}

/// Write-safety bounds for mutating a cache starting at `write_positions` while preserving `[0, keep_positions)`.
/// Read-only extents starting at or above `trim_boundary` hold no preserved bytes and can be unmapped without COW.
struct PooledWriteBounds {
    uint64_t write_byte = 0;
    uint64_t keep_byte = 0;
    uint64_t trim_boundary = 0;
    bool needs_trim_tail = false;
    bool needs_privatize = false;
};

inline PooledWriteBounds pooled_kv_write_bounds(uint64_t cell_bytes, int64_t write_positions, int64_t keep_positions,
                                                uint64_t capacity, uint64_t granule, uint64_t read_only_end) {
    PooledWriteBounds out;
    const int64_t keep = std::max<int64_t>(keep_positions, 0);
    const int64_t write = std::clamp<int64_t>(write_positions, 0, keep);
    out.write_byte = pooled_kv_span_bytes(cell_bytes, write, capacity);
    out.keep_byte = pooled_kv_span_bytes(cell_bytes, keep, capacity);
    if (granule == 0 || read_only_end == 0) return out;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    out.trim_boundary = out.keep_byte == 0 ? 0
                        : out.keep_byte <= kMax - (granule - 1) ? ((out.keep_byte + granule - 1) / granule) * granule
                                                                : kMax;
    out.needs_trim_tail = read_only_end > out.trim_boundary;
    const uint64_t rem_ro = std::min(read_only_end, out.trim_boundary);
    out.needs_privatize = rem_ro > out.write_byte;
    return out;
}

/// Immutable prefix length safe to share read-only when an interleaved cache includes a one-step lagging stream (such
/// as an MTP cache whose cell `pos - 1` is written once token `pos` arrives or when an unsettled window settles).
inline int64_t pooled_kv_share_positions(int64_t positions, bool has_lagging_tail, int64_t win_pos, int win_rows,
                                         int64_t tail_next) {
    if (positions <= 0) return 0;
    if (!has_lagging_tail) return positions;
    if (positions <= 1) return 0;
    int64_t limit = positions - 1;
    if (win_rows > 0) {
        const int64_t settle_from = std::max<int64_t>(0, std::max(tail_next, win_pos - 1));
        limit = std::min(limit, settle_from);
    }
    return std::max<int64_t>(0, limit);
}

/// Earliest cell position a write or settle at `pos` may mutate when an interleaved cache has a lagging stream.
inline int64_t pooled_kv_write_pos(int64_t pos, bool has_lagging_tail, int64_t win_pos, int win_rows,
                                   int64_t tail_next) {
    if (pos <= 0) return 0;
    if (!has_lagging_tail) return pos;
    int64_t write = pos - 1;
    if (win_rows > 0) {
        const int64_t settle_from = std::max<int64_t>(0, std::max(tail_next, win_pos - 1));
        write = std::min(write, settle_from);
    }
    return std::max<int64_t>(0, write);
}

/// Reconciles `pool` after reserving `reserved` bytes for copy-on-write privatization, physically allocating
/// `allocated_physical` bytes, and physically freeing `freed_physical` bytes (e.g. on fatal rollback).
inline void pooled_kv_cow_pool_reconcile(KvPool& pool, uint64_t reserved, uint64_t allocated_physical,
                                         uint64_t freed_physical) {
    const uint64_t unused = reserved > allocated_physical ? reserved - allocated_physical : 0;
    if (unused > 0) pool.give(unused);
    if (freed_physical > 0) pool.give(freed_physical);
}

}  // namespace basalt::core
