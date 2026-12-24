// src/models/mistral5/peer_graph_cache.hpp - eviction rule for cached peer chain graphs.
#pragma once

#include <cstddef>

namespace basalt::models::mistral5 {

// Evicts cached graphs before building one new graph: enforces `max_graphs`, then evicts while
// adding the new graph would exceed `keep_graphs` and the free-memory query succeeds below
// `floor_bytes`. A failed query stops reclamation; a successful zero-free result keeps evicting
// so at most `keep_graphs` remain after the new graph is built.
template <class QueryFree, class DropOldest>
inline void evict_peer_graphs(size_t count, size_t max_graphs, size_t keep_graphs, size_t floor_bytes,
                              QueryFree&& query_free, DropOldest&& drop_oldest) {
    if (count > 0 && count >= max_graphs) {
        drop_oldest();
        --count;
    }
    while (count > 0 && count >= keep_graphs) {
        size_t free_b = 0;
        if (!query_free(free_b) || free_b >= floor_bytes) break;
        drop_oldest();
        --count;
    }
}

}  // namespace basalt::models::mistral5
