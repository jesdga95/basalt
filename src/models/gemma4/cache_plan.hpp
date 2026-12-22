// src/models/gemma4/cache_plan.hpp - the bytes of a Gemma 4 conversation's caches from the geometry alone (no CUDA: the
// CPU tests pin them). Only a layer that keeps its own caches counts; one that reads an earlier layer's (kv_src) takes none.
#pragma once

#include "models/gemma4/pack.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::gemma4 {

/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;

/// Layer l's caches for `context` positions: a window layer's ring of the window and a chunk's rows, a full layer's cells
/// (K and V, or V alone when its keys are its values); 0 for a layer that reads another's.
uint64_t layer_cache_bytes(const Geometry& g, int l, int64_t context, KvType kv);
/// Every layer's.
uint64_t caches_bytes(const Geometry& g, int64_t context, KvType kv);
/// With the KV pool: a session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's
/// bytes a position: the full layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap`
/// positions, the window and a chunk). False when the window layers' windows differ.
bool pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap);
/// The full layers' cache bytes of one position.
uint64_t full_position_bytes(const Geometry& g, KvType kv);

}  // namespace basalt::models::gemma4
