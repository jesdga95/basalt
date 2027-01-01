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
using basalt::models::qwen4exp::serve::prompt_preempt_needed;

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

    // Preemptive idle eviction policy for cold prompts (prompt_preempt_needed).
    constexpr int64_t kShort = 512, kMiB = 1LL << 20;
    // Decode window / zero prompt tokens never triggers preemptive eviction.
    CHECK(!prompt_preempt_needed(0, kShort, kLong, 4000 * kMiB, 100 * kMiB, 4231, 1644, 4231, kFloor, 31744, 8192));
    // Short warm turn within short_read preserves idle grace while above floor.
    CHECK(!prompt_preempt_needed(256, kShort, kLong, 100 * kMiB, 50 * kMiB, 4231, 4100, 4231, kFloor, 31744, 8192));
    // Cold prompt whose KV grow forces a narrower prefill chunk triggers preemptive eviction.
    CHECK(prompt_preempt_needed(380000, kShort, kLong, 4354 * kMiB, 200 * kMiB, 4231, 1644, 4231, kFloor, 31744, 8192));
    // Moderate cold prompt that keeps the full chunk and >50% of the live cache preserves idle grace.
    CHECK(!prompt_preempt_needed(131072, kShort, kLong, 1500 * kMiB, 200 * kMiB, 4172, 3246, 4172, kFloor, 32768, 32768));
    // Fixed chunk (want_chunk == chunk_after) that still collapses >50% of the live cache triggers when idle KV recovers slots.
    CHECK(prompt_preempt_needed(380000, kShort, kLong, 4354 * kMiB, 200 * kMiB, 4231, 1644, 4231, kFloor, 8192, 8192));
    // Same collapse does not evict if freeing idle KV recovers zero slots.
    CHECK(!prompt_preempt_needed(380000, kShort, kLong, 4354 * kMiB, 200 * kMiB, 4231, 1644, 1644, kFloor, 8192, 8192));
    // Any grow that would breach the admission floor triggers lossless preemptive eviction.
    CHECK(prompt_preempt_needed(128, kShort, kLong, 4354 * kMiB, 200 * kMiB, 4231, 200, 4231, kFloor, 0, 0));
    // Already fits in free room without chunk degradation => no eviction.
    CHECK(!prompt_preempt_needed(380000, kShort, kLong, 200 * kMiB, 500 * kMiB, 4231, 4231, 4231, kFloor, 31744, 31744));

    // Exactly half the cache survives. Only losing the next slot justifies taking idle KV back.
    CHECK(!prompt_preempt_needed(kLong, kShort, kLong, 2, 1, 1000, 500, 501, kFloor, 0, 0));
    CHECK(prompt_preempt_needed(kLong, kShort, kLong, 2, 1, 1000, 499, 500, kFloor, 0, 0));
    CHECK(!prompt_preempt_needed(kLong - 1, kShort, kLong, 2, 1, 1000, 499, 500, kFloor, 0, 0));
    // A chunk reduction alone leaves a short read alone, including the last token that fits.
    CHECK(!prompt_preempt_needed(kShort, kShort, kLong, 1, 1, 1000, 1000, 1000, kFloor, 512, 256));
    CHECK(prompt_preempt_needed(kShort + 1, kShort, kLong, 1, 1, 1000, 1000, 1000, kFloor, 512, 256));

    if (g_fail == 0) std::printf("admission_floor_test ok\n");
    return g_fail == 0 ? 0 : 1;
}
