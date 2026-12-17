// include/basalt/core/vram_cells.hpp - a conversation's per-position cells held in the KV pool while no session maps
// them: the physical page handles of each cache's ElasticArray, in the order the session created them. The pool's budget
// keeps counting their bytes until release() gives them back; attach() maps the same pages under another session's
// reserved addresses without copying.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core {

struct VramExtent {
    uint64_t off = 0, bytes = 0;
    unsigned long long handle = 0;
};

struct VramArray {
    int device = -1;
    uint64_t per_cell = 0;       ///< bytes a position in this cache (0: not a per-position cache)
    uint64_t backed = 0;         ///< bytes backed before detaching
    bool reservoir = false;      ///< extents are KvReservoir pages
    std::vector<VramExtent> extents;
};

struct VramCells {
    std::vector<VramArray> arrays;
    uint64_t bytes = 0;          ///< device bytes still counted against the KV pool
    int64_t positions = 0;

    bool empty() const { return arrays.empty(); }
};

}  // namespace basalt::core
