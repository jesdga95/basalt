// src/models/deepseek41/vision_room.hpp - the homes room the pack's vision projector sets aside, and the gate that
// decides when it is set aside. Its own header so the gate's truth table is testable without the
// kernel headers around it (ops_kernels_internal.hpp).
#pragma once

#include <cstdint>

namespace basalt::models::deepseek41 {

// what card 0's homes leave beside them for the pack's projector when vision is on: the room sets the homes-or-copies
// plan, and the encoder borrows the copies per picture rather than holding any of it at rest. With 2-layer streaming the
// encoder holds global weights (142.4 MiB), two ViT layer slots (49.0 MiB), and the picture's work buffers (812.7 MiB at
// max square 31x31 canvas, 881.7 MiB at worst-case 1x1021 banner -> 1,073.1 MiB total), fitting inside 1,152 MiB.
constexpr uint64_t kVisionRoom = 9ull << 27;

/// The projector's room in a card's homes reserve: card 0 only -- the image encoder opens with the first card's tier
/// alone -- and only when the pack carries a projector and vision is on. Every other combination gives the room back
/// to the homes: with vision off nothing allocates against it at rest, so a text-only start plans its homes larger
/// by that room.
inline uint64_t vision_room(int card, uint64_t pack_vision_bytes, bool vision_on) {
    return (card == 0 && pack_vision_bytes != 0 && vision_on) ? kVisionRoom : 0;
}

}  // namespace basalt::models::deepseek41
