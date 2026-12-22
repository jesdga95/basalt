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

// A handoff keeps the payload in the cache budget. Only the destination
// vector's entries need fresh RAM, since the live buffers already exist.
struct ParkCheckpointBytes {
    size_t image;
    size_t allocation;
};

inline ParkCheckpointBytes park_checkpoint_bytes(const std::vector<core::ConversationCheckpoint>& checks, bool handoff) {
    size_t payload = 0;
    for (const auto& c : checks) payload += c.bytes();
    if (!handoff) return {payload, payload};
    const size_t entries = checks.size() * sizeof(core::ConversationCheckpoint);
    return {entries + payload, entries};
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
