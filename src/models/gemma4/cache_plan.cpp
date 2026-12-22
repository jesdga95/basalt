// src/models/gemma4/cache_plan.cpp - the caches' bytes of a Gemma 4 geometry (cache_plan.hpp).
#include "models/gemma4/cache_plan.hpp"

namespace basalt::models::gemma4 {
namespace {

// one position's cells of layer l: K and V, or V alone when its keys are its values
uint64_t cells_of(const LayerShape& s, KvType kv) {
    return (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv) * (s.one ? 1 : 2);
}

}  // namespace

uint64_t layer_cache_bytes(const Geometry& g, int l, int64_t context, KvType kv) {
    if (!g.owns_kv(l)) return 0;
    const LayerShape s = g.shape(l);
    return cells_of(s, kv) * (s.window > 0 ? (uint64_t) s.window + kChunk : (uint64_t) context);
}

uint64_t caches_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l) n += layer_cache_bytes(g, l, context, kv);
    return n;
}

bool pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap) {
    full.clear();
    ring.clear();
    ring_cap = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        if (!g.owns_kv(l)) continue;
        const LayerShape s = g.shape(l);
        const uint64_t cell = (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv);
        std::vector<uint64_t>& to = s.window > 0 ? ring : full;
        to.push_back(cell);
        if (!s.one) to.push_back(cell);
        if (s.window > 0) {
            if (ring_cap != 0 && ring_cap != (int64_t) s.window + kChunk) return false;
            ring_cap = (int64_t) s.window + kChunk;
        }
    }
    return true;
}

uint64_t full_position_bytes(const Geometry& g, KvType kv) {
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && g.owns_kv(l)) n += cells_of(g.shape(l), kv);
    return n;
}

}  // namespace basalt::models::gemma4
