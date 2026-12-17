// tests/program/admission_floor_test.cpp - how far a request's KV may take the expert cache down (admission.hpp; #2081:
// four cold 129K prompts on two 16 GB cards, the fourth read in 256-token chunks on CUDA0 alone beside three slots that
// starve behind it).
#include "admission.hpp"

#include <cstdint>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::models::qwen4exp::serve::admission_floor_slots;
using basalt::models::qwen4exp::serve::kSplitMinChunk;

int main() {
    constexpr int64_t kFloor = 320, kSplitFloor = 762, kLong = 32768;
    CHECK(kSplitMinChunk == 4096);
    // a read of a long prompt beside slots that hold cells keeps the slots of the smallest split chunk
    CHECK(admission_floor_slots(kFloor, kSplitFloor, 122872, kLong, 3) == kSplitFloor);
    CHECK(admission_floor_slots(kFloor, kSplitFloor, kLong, kLong, 1) == kSplitFloor);
    // with no slot beside it the cache goes down to its floor, so any prompt can be read
    CHECK(admission_floor_slots(kFloor, kSplitFloor, 122872, kLong, 0) == kFloor);
    // a window's grow (a few cells more than its slot holds) is not a read's
    CHECK(admission_floor_slots(kFloor, kSplitFloor, 256, kLong, 3) == kFloor);
    CHECK(admission_floor_slots(kFloor, kSplitFloor, kLong - 1, kLong, 3) == kFloor);
    // without a layer split there is no split floor
    CHECK(admission_floor_slots(kFloor, 0, 122872, kLong, 3) == kFloor);
    // a floor already above the split's stays
    CHECK(admission_floor_slots(900, kSplitFloor, 122872, kLong, 3) == 900);
    if (g_fail == 0) std::printf("admission_floor_test ok\n");
    return g_fail == 0 ? 0 : 1;
}
