// include/basalt/models/gemma4/vram_room.hpp - Gemma 4 VRAM reserve and vision-room accounting.
#pragma once

#include <cstdint>

namespace basalt::models::gemma4 {

struct VramRoom {
    uint64_t avail = 0;      ///< bytes spendable after card_spare and vision_room
    uint64_t plan_free = 0;  ///< pre-reserve total matching one_conv (falls back to raw_free when avail_after_spare == 0)
};

/// Combines reserve-adjusted free VRAM with a fallback raw reading when clamped to zero.
inline VramRoom compute_vram_room(uint64_t avail_after_spare, uint64_t raw_free, uint64_t card_spare, uint64_t vision_room) {
    const uint64_t avail = avail_after_spare > vision_room ? avail_after_spare - vision_room : 0;
    const uint64_t plan_free = avail_after_spare > 0 ? avail_after_spare + card_spare : raw_free;
    return {avail, plan_free};
}

}  // namespace basalt::models::gemma4
