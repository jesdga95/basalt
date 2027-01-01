// src/program/serve/park_checkpoints.hpp - what the outgoing checkpoints add to a park.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <vector>

namespace basalt::program::serve {

// Optional strides may use space the required capture will free anyway. With no disk or warm credit,
// make_room drops retained K/V when the required image alone exceeds the remaining room. Never use a
// stride to displace that K/V or another conversation.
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

inline bool park_strides_fit(const core::ConversationCache& cache, size_t image, size_t extra,
                             size_t held, bool ram_only) {
    const size_t room = cache.prefault_room();
    if (held <= room && image <= room - held) return extra <= room - held - image;
    // A prefault reserve can go away before make_room. Do not count a release it might avoid.
    if (!ram_only || cache.prefault_bytes() || !cache.retained_bytes()) return false;
    const size_t parked = cache.evictable_bytes();
    if (extra > SIZE_MAX - image || parked > SIZE_MAX - held) return false;
    return cache.holds(image + extra, held + parked);
}

// What a chain adds to a park: its whole size in the cache's budget, but only the entries and token ids in fresh RAM,
// since the image shares the running states with the chain.
struct ParkCheckpointBytes {
    size_t image;
    size_t allocation;
};

inline ParkCheckpointBytes park_checkpoint_bytes(const std::vector<core::ConversationCheckpoint>& checks) {
    ParkCheckpointBytes b{checks.size() * sizeof(core::ConversationCheckpoint), 0};
    size_t states = 0;
    for (const auto& c : checks) {
        b.image += c.bytes();
        states += c.state_bytes();
    }
    b.allocation = b.image - states;
    return b;
}

inline ParkCheckpointBytes park_checkpoint_bytes(const std::vector<core::ConversationCheckpoint>& checks, bool handoff) {
    if (!handoff) return park_checkpoint_bytes(checks);
    size_t payload = 0;
    for (const auto& c : checks) payload += c.bytes();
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
inline bool put_ram_image(core::ConversationCache& cache, core::SavedConversation&& image, core::ConversationCharge held,
                          std::vector<core::ConversationCheckpoint>* give, size_t& bytes) {
    if (give) handoff_checkpoints(*give, image.checkpoints);
    bytes = image.bytes();
    if (cache.put(std::move(image), held)) return true;
    if (give) handoff_checkpoints(image.checkpoints, *give);
    return false;
}

}  // namespace basalt::program::serve
