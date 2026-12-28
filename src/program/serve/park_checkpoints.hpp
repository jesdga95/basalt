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

// Optional strides may use space the required capture will free anyway. With no disk or warm credit,
// make_room drops retained K/V when the required image alone exceeds the remaining room. Never use a
// stride to displace that K/V or another conversation.
inline bool park_strides_fit(const core::ConversationCache& cache, size_t image, size_t extra,
                             size_t held, bool ram_only) {
    const size_t room = cache.prefault_room();
    if (held <= room && image <= room - held) return extra <= room - held - image;
    // A prefault reserve can go away before make_room. Do not count a release it might avoid.
    if (!ram_only || cache.prefault_bytes() || !cache.retained_bytes()) return false;
    const size_t dropped = cache.retained_dropped_for(image, held);
    if (dropped == SIZE_MAX || extra > SIZE_MAX - image) return false;
    // Only space freed by retained K/V that `image` alone already drops may fund optional strides.
    const size_t avail = room + dropped;
    return held <= avail && image + extra <= avail - held;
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
