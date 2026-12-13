#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>

namespace basalt::core::resident_blocks {
inline constexpr uint64_t block = 256ull << 20;
inline bool can_finish_chunk(uint64_t free, uint64_t hard, uint64_t held, int64_t elapsed_ms) {
    return hard && free && free < hard && free >= hard / 2 && held >= hard - free && elapsed_ms < 4000;
}
// Sorted expert starts plus an end sentinel. Never split a variable-sized blob.
template<class Starts>
inline std::size_t next_boundary(const Starts& starts, std::size_t first) {
    std::size_t end = first + 1;
    while (end + 1 < starts.size() && starts[end + 1] - starts[first] <= block) ++end;
    return end;
}
// Start shedding before admission hits the guard. Leave one block of hysteresis.
inline uint64_t retreat(uint64_t available, uint64_t reserve, uint64_t held) {
    if (!available || !reserve || available >= reserve + block) return 0;
    return std::min(held, reserve + 2 * block - available);
}

inline uint64_t growth(uint64_t available, uint64_t reserve, uint64_t cap, uint64_t used) {
    if (used >= cap || available < reserve + 4 * block) return 0;
    return std::min(block, cap - used);
}

// Offsets can move between experts during adaptive swaps. Invalidate the current
// owners, not the experts that occupied this block at startup.
template<class Offsets>
inline void detach(Offsets& offsets, uint64_t base, uint64_t bytes, uint64_t missing) {
    for (auto& offset : offsets)
        if (offset != missing && offset >= base && offset - base < bytes) offset = missing;
}
}  // namespace basalt::core::resident_blocks
