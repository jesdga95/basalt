// src/program/serve/park_checkpoints.hpp - moving the outgoing checkpoints to the RAM tier.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace basalt::program::serve {

// Only a full switch abandons the outgoing chain. A tightly sized text
// checkpoint has the same cache charge after a move as after a fresh copy.
inline bool can_handoff_checkpoints(const std::vector<core::ConversationCheckpoint>& checks, int64_t kept) {
    if (kept != 0 || checks.empty()) return false;
    for (const auto& c : checks) {
        if (c.ids.empty() || c.state_a.empty() ||
            c.bytes() != c.ids.size() * sizeof(int32_t) + c.state_a.size()) return false;
    }
    return true;
}

// Move the settled buffers in order. The live vector may have spare capacity
// that would push an otherwise identical park over its byte budget.
inline void handoff_checkpoints(std::vector<core::ConversationCheckpoint>& from,
                                std::vector<core::ConversationCheckpoint>& to) {
    to.resize(from.size());
    std::move(from.begin(), from.end(), to.begin());
    from.clear();
}

// ConversationCache::put consumes its image only on success.
inline bool put_ram_image(core::ConversationCache& cache, core::SavedConversation&& image, size_t held,
                          std::vector<core::ConversationCheckpoint>* give, size_t& bytes) {
    if (give) handoff_checkpoints(*give, image.checkpoints);
    bytes = image.bytes();
    if (cache.put(std::move(image), held)) return true;
    if (give) handoff_checkpoints(image.checkpoints, *give);
    return false;
}

}  // namespace basalt::program::serve
