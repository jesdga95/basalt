// src/models/deepseek41/vision_room_test.cpp - the vision reserve's gate: the projector's 1536 MiB
// rides on card 0, the pack carrying a projector and vision being on; every other combination gives the room back to
// the homes. Hermetic: vision_room.hpp pulls in nothing but cstdint.
#include "models/deepseek41/vision_room.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    constexpr uint64_t MiB = 1ull << 20;
    // the room itself: the 1536 MiB the gate reclaims with vision off
    CHECK(kVisionRoom == 1536 * MiB);
    // a real pack's projector section (prod's mmproj is 972208288 bytes); any nonzero count carries one
    const uint64_t projector = 972208288;
    // vision on, pack carries a projector: card 0's homes keep the room -- the plan is what it always was
    CHECK(vision_room(0, projector, true) == kVisionRoom);
    // vision off: the term is 0 however the pack looks -- the encoder holds nothing at rest without the flag
    CHECK(vision_room(0, projector, false) == 0);
    // no projector in the pack: the term is 0 with vision on or off (the flag gates nothing there)
    CHECK(vision_room(0, 0, true) == 0);
    CHECK(vision_room(0, 0, false) == 0);
    // a peer card never keeps the room: the image encoder opens with the first card's tier alone
    CHECK(vision_room(1, projector, true) == 0);
    CHECK(vision_room(1, projector, false) == 0);
    if (g_fail == 0) std::printf("vision_room_test: ok\n");
    return g_fail ? 1 : 0;
}
