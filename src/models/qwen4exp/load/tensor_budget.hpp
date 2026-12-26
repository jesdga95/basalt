#pragma once

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_cache.hpp"
#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

// The cache uses whole 256-byte slots, including the scale tail on *each* half.
inline uint64_t tensor_stride(uint64_t half) {
    return half > UINT64_MAX - 255 ? 0 : (half + 255) / 256 * 256;
}

// open_sized appends a guard once, then maps the entire allocation in pages.
inline uint64_t tensor_cache_bytes(uint64_t stride, uint64_t count) {
    if (!count) return 0;
    const uint64_t guard = core::ExpertCache::kReadPast;
    if (!stride || count > (UINT64_MAX - guard) / stride) return UINT64_MAX;
    const uint64_t request = count * stride + guard;
    const uint64_t mapped = core::cuda_malloc_bytes(request);
    return mapped < request ? UINT64_MAX : mapped;
}

// cache_size returns only the graph budget above the first-use floor. It checks
// the aligned slots here, before open_sized adds the guard and allocator rounding.
inline int64_t tensor_graph_refund(int64_t budget, int64_t floor, int64_t shortfall) {
    return std::max<int64_t>(0, std::min(shortfall, budget - floor));
}

inline int64_t tensor_slots(uint64_t free, uint64_t fixed, uint64_t reserve, uint64_t late,
                            uint64_t half_bytes, int64_t total) {
    const uint64_t stride = tensor_stride(half_bytes);
    if (!stride || total <= 0 || fixed > free) return 0;
    free -= fixed;
    if (reserve > free || late > free - reserve) return 0;
    const uint64_t room = free - reserve - late;
    uint64_t count = std::min<uint64_t>(room / stride, (uint64_t) total);
    while (count && tensor_cache_bytes(stride, count) > room) --count;
    return (int64_t) count;
}

// At startup we size every allocation. The later free reading excludes the dense
// weights and the sessions already allocated, so only keep() and the next slot remain.
struct TensorBudget {
    uint64_t early, sessions, pending, reserve, runtime, half;
    int64_t total;

    int64_t halves(uint64_t free) const {
        if (free < early || free - early < sessions) return 0;
        return tensor_slots(free - early - sessions, pending, reserve, runtime, half, total);
    }
    uint64_t keep() const {
        const uint64_t stride = tensor_stride(half);
        if (total <= 0 || !stride || (uint64_t) total > UINT64_MAX / stride) return UINT64_MAX;
        uint64_t bytes = tensor_cache_bytes(stride, (uint64_t) total);
        for (uint64_t add : {pending, reserve, runtime}) {
            if (add > UINT64_MAX - bytes) return UINT64_MAX;
            bytes += add;
        }
        return bytes;
    }
};

}  // namespace basalt::models::qwen4exp::generate
