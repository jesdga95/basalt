// src/program/serve/park_checkpoints.hpp - moving the outgoing checkpoints to the RAM tier.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <iterator>
#include <utility>

namespace basalt::program::serve {

// A move of tightly sized parts charges the same bytes as a fresh copy.
// A partial resume, a split state or an overallocated buffer keeps the copy.
inline bool can_handoff_checkpoints(const std::vector<core::ConversationCheckpoint>& checks, int64_t kept) {
    if (kept != 0 || checks.empty()) return false;
    for (const auto& c : checks) {
        if (c.ids.empty() || c.state_a.empty() ||
            c.bytes() != c.ids.size() * sizeof(int32_t) + c.state_a.size()) return false;
    }
    return true;
}

// The outgoing saves are settled before parking. Keep the original order,
// stamps and anchors. Budget the used count, not the live vector's capacity.
// ConversationCache::put consumes its image only on success.
inline bool put_ram_image(core::ConversationCache& cache, core::SavedConversation&& image,
                          core::ConversationCharge held,
                          std::vector<core::ConversationCheckpoint>* give, size_t& bytes) {
    if (give)
        image.checkpoints.assign(std::make_move_iterator(give->begin()), std::make_move_iterator(give->end()));
    bytes = image.bytes();
    const bool stored = cache.put(std::move(image), held);
    if (give) {
        if (stored) give->clear();
        else give->swap(image.checkpoints);
    }
    return stored;
}

}  // namespace basalt::program::serve
