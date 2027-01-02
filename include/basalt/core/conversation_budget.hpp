#pragma once

#include <algorithm>
#include <cstddef>

namespace basalt::core {

/// The RAM tier's admission arithmetic, kept out of the cache header so each stays under its limit.

/// What the tier must leave for others: `held` (an incoming image still alive during an
/// exchange) plus the prefault reserve (`warm`) beyond the `warm_credit` bytes of it already
/// accounted; saturates.
inline size_t budget_room_held(size_t held, size_t warm_credit, size_t warm) {
    const size_t extra = warm - std::min(warm, warm_credit);
    return extra > SIZE_MAX - held ? SIZE_MAX : held + extra;
}

/// Whether a budgeted tier of `budget` bytes could take an image of `incoming` bytes beside
/// `held` at all, eviction aside. The idle slots' parks are outside the budget, so they are
/// not what this verdict speaks of.
inline bool budget_holds(bool enabled, size_t budget, size_t warm, size_t incoming, size_t held, size_t warm_credit) {
    if (!enabled) return false;
    const size_t net = budget_room_held(held, warm_credit, warm);
    return net <= budget && incoming <= budget - net;
}

}  // namespace basalt::core
