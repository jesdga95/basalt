// src/program/serve/park_checkpoints.hpp - what the outgoing checkpoints add to a park.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <vector>

namespace basalt::program::serve {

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

}  // namespace basalt::program::serve
