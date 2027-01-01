// The prompt staging plan for a single card with the experts backed by RAM.
#pragma once

#include "basalt/core/alloc_granule.hpp"
#include "models/mistral5/pass_plan.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5::tiles {

constexpr int kMaxChunks = 10;

// A frozen tier can stage in free memory, but none of its slots are scratch.
template <class Tier>
bool can_borrow(const Tier& tier) {
    return tier_can_lend_for_prompt(tier.frozen()) && tier.partial_lend();
}

template <class Tier>
bool borrow(Tier& tier, uint64_t bytes) {
    return can_borrow(tier) && !tier.tier_failed() && tier.lend(bytes, true);
}

// Tiling alternates two banks and borrows only replaceable copies.
// An external VRAM loan leaves a single bank and its own restore boundary.
// Adapter projections need the layer context that the tiled routing prepass runs outside.
inline bool eligible(int banks, bool has_peers, int card_homes, bool has_adapters) {
    return banks == 2 && !has_peers && card_homes == 0 && !has_adapters;
}

// Prefer the narrowest whole layer if it fits, including replaceable copies.
inline bool constrained(uint64_t whole, uint64_t available, uint64_t replaceable) {
    return whole > available && whole - available > replaceable;
}

// Extra chunks keep independent routing maps. The caller supplies the latent
// storage size for its product format. Round each allocation separately.
inline uint64_t extra_bytes(int chunks, int width, uint64_t stream_width, int used, int latent,
                            int experts, uint64_t activation_bytes, int full_chunks) {
    const uint64_t pairs = (uint64_t) width * used;
    const uint64_t bounds = (experts + 1) * sizeof(int32_t);
    const uint64_t streams = (uint64_t) width * stream_width * 4;
    const auto granule = core::cuda_malloc_bytes;
    const uint64_t mapped = granule(streams) + granule((uint64_t) width * 8) + granule(pairs * 4) * 3 +
                            granule(pairs * latent * 4) + granule(activation_bytes) + granule(bounds);
    // Reserve the previous allocation slack on short passes.
    const uint64_t padded = streams + (uint64_t) width * 8 + pairs * (4ull * latent + 12) +
                            activation_bytes + bounds + (14ull << 20);
    return (chunks - 1) * (chunks <= full_chunks ? std::max(mapped, padded) : mapped);
}

struct Plan {
    int width = 0;
    int chunks = 0;
    int experts = 0;
    uint64_t extra = 0;
    uint64_t staging = 0;
};

// Prefer few wide chunks. A failed loan changes no slots. Once a loan succeeds,
// its placement must stay fixed until the caller installs the selected plan.
template <class Work, class Extra, class Borrow>
Plan plan(int rows, int target, int minimum, int window, int off, uint64_t slot, uint64_t available,
          Work work, Extra extra, Borrow borrow) {
    for (int n = 1; n <= kMaxChunks; ++n) {
        const int width = std::max(minimum, (target + n - 1) / n);
        const int before = (n - 1) * width;
        if (before + window >= rows || before >= target) break;
        const uint64_t added = extra(n, width);
        const uint64_t scratch = work(width) + added;
        // The banks alternate. Leave padding after each bank for product reads
        // past the last weight. Never evict warm copies to widen a bank.
        for (int size : {64, 32, 16, 8}) {
            if (off <= size + 1) continue;
            const uint64_t staging = core::cuda_malloc_bytes(2ull * (size + 1) * slot + 4096);
            const uint64_t need = scratch + staging;
            if (need <= available || (size <= 16 && borrow(need))) return {width, n, size, added, staging};
        }
    }
    return {};
}

// Spread a long read over the fewest remaining passes, bounding the search.
inline int narrower(int rows, int width, int minimum) {
    int next = width / 2;
    if (width > minimum && rows > width) {
        const int passes = (rows + width - 2) / (width - 1);
        if (passes <= 8) next = std::max(next, (rows + passes - 1) / passes);
    }
    return std::max(minimum, next);
}

inline int bank(int expert, int width) { return (expert / width) & 1; }

}  // namespace basalt::models::mistral5::tiles
