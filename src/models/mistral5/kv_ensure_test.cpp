// src/models/mistral5/kv_ensure_test.cpp - host tests for Mistral 5 elastic KV growth recovery steps.
#include "basalt/core/tier_policy.hpp"
#include "models/mistral5/kv_ensure.hpp"

#include <cstdio>
#include <limits>

using namespace basalt::models::mistral5;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
}  // namespace

int main() {
    // A release can resolve a shortage on only one rank. Either rank staying short rules out the pair.
    CHECK(kv_pair_fits_after(-1, -1) == -1);
    CHECK(kv_pair_fits_after(1, -1) == 1);
    CHECK(kv_pair_fits_after(-1, 1) == 1);
    CHECK(kv_pair_fits_after(1, 1) == 1);
    for (int other = -1; other <= 1; ++other) {
        CHECK(kv_pair_fits_after(0, other) == 0);
        CHECK(kv_pair_fits_after(other, 0) == 0);
    }

    constexpr uint64_t kFloor = 1024ull << 20;
    constexpr uint64_t kPrompt = 4937ull << 20;

    // A small KV extension must not evict and refill a whole decode allocation
    // when the next prompt can recover all the room it needs from the copies.
    {
        KvEnsureState st;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt / 2) == kFloor + kPrompt / 2);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt) == kFloor);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt + 1) == kFloor);
        CHECK(kv_ensure_keep_free(kFloor, 0, st, kPrompt) == kFloor);
        st.keep_prompt = false;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, 1) == kFloor);
    }

    // Shrinkable extension slots beside homes are also released by PromptPath::begin before allocating,
    // so they count toward prompt_room (combined with decode copies) without ever cutting into free_floor().
    {
        constexpr int64_t kExt = 2048ll << 20;
        CHECK(kv_ensure_shrinkable_ext(false, false, kExt) == (uint64_t) kExt);
        CHECK(kv_ensure_shrinkable_ext(false, false, 0) == 0);
        CHECK(kv_ensure_shrinkable_ext(false, false, -1) == 0);
        CHECK(kv_ensure_shrinkable_ext(true, false, kExt) == 0);
        CHECK(kv_ensure_shrinkable_ext(false, true, kExt) == 0);
        CHECK(kv_ensure_shrinkable_ext(true, true, kExt) == 0);

        KvEnsureState st;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, 0, (uint64_t) kExt) == kFloor + kPrompt - (uint64_t) kExt);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt / 2, (uint64_t) kExt) ==
              kFloor + kPrompt - kPrompt / 2 - (uint64_t) kExt);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt / 2, kPrompt) == kFloor);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, 0, kPrompt + 1) == kFloor);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, ~uint64_t(0), ~uint64_t(0)) == kFloor);
        CHECK(kv_ensure_keep_free(kFloor, 0, st, 0, (uint64_t) kExt) == kFloor);
        st.keep_prompt = false;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, 0, (uint64_t) kExt) == kFloor);
    }

    // Homes on card with no borrowable copies left: try shrink once to keep prompt_room, then drop prompt_room down to
    // free_floor() instead of refusing, and refuse only if free_floor() itself cannot be met.
    {
        KvEnsureState st;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor + kPrompt);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor + kPrompt);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::DropPromptRoom);
        st.keep_prompt = false;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::Refuse);
    }

    // Frozen tier with homes on card: skip tier mutations, still drop prompt_room before refusing.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, true, true, false, kPrompt) == KvEnsureStep::DropPromptRoom);
        st.keep_prompt = false;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor);
        CHECK(kv_ensure_next_step(st, true, true, false, kPrompt) == KvEnsureStep::Refuse);
    }

    // Open prompt initially consumed the full prompt reserve (prompt_room == 0), then prompt_end() during Shrink freed
    // its buffers so prompt_room becomes non-zero on attempt 1: still drops prompt_room if needed.
    {
        KvEnsureState st;
        CHECK(kv_ensure_keep_free(kFloor, 0, st) == kFloor);
        CHECK(kv_ensure_next_step(st, false, true, false, 0) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor + kPrompt);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::DropPromptRoom);
    }

    // Copies-only tier (has_homes == false, prompt_room == 0): Shrink -> PartialLend -> LendAll -> Refuse.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::PartialLend);
        st.attempt = 2;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::LendAll);
        st.attempt = 3;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::Refuse);
    }

    // Copies-only tier without partial lend: Shrink -> LendAll -> Refuse.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, false, false, false, 0) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_next_step(st, false, false, false, 0) == KvEnsureStep::LendAll);
        st.attempt = 3;
        CHECK(kv_ensure_next_step(st, false, false, false, 0) == KvEnsureStep::Refuse);
    }

    // Frozen copies-only tier with no prompt reserve: refuses immediately.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, true, false, true, 0) == KvEnsureStep::Refuse);
    }

    // kv_ensure_prompt_room: shrinkable ext copies and open prompt buffers offset the prompt reserve without overflow.
    {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        CHECK(kv_ensure_prompt_room(kPrompt, 0, kPrompt) == 0);
        CHECK(kv_ensure_prompt_room(kPrompt, 0, kPrompt + (512ull << 20)) == 0);
        CHECK(kv_ensure_prompt_room(kPrompt, 0, 1500ull << 20) == kPrompt - (1500ull << 20));
        CHECK(kv_ensure_prompt_room(kPrompt, 0, 0) == kPrompt);
        CHECK(kv_ensure_prompt_room(kPrompt, 1000ull << 20, 2000ull << 20) == kPrompt - (3000ull << 20));
        CHECK(kv_ensure_prompt_room(kPrompt, kPrompt, 0) == 0);
        CHECK(kv_ensure_prompt_room(kPrompt, kPrompt + 1, 0) == 0);
        CHECK(kv_ensure_prompt_room(kPrompt, kMax, kMax) == 0);
        CHECK(kv_ensure_prompt_room(kPrompt, 1, kMax) == 0);
        CHECK(kv_ensure_prompt_room(kPrompt, kMax, 1) == 0);
    }

    // Permanent homes with shrinkable ext copies filling the prompt reserve during decode (16 GiB card budget,
    // 29 MoE layers x 512 experts/layer): ext_reserve_ = beside_homes - lendable_prompt_room = need - modules lets ext
    // fill the prompt reserve while base homes still preserve the full 8K-chunk prompt workspace and two-layer staging.
    {
        namespace policy = basalt::core::policy;
        constexpr int kLayers = 29;
        constexpr int kExperts = 512;
        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t kSlot = 2162688ull;   // 256-byte aligned MXFP4 blob
        constexpr uint64_t kOneEach = (uint64_t) kLayers * kSlot;
        constexpr uint64_t kPerOff = 2ull * kSlot;
        constexpr uint64_t kModules = 256ull * kMiB;
        constexpr uint64_t kVramFloor = 512ull * kMiB;
        constexpr uint64_t kSizingNeed = 650ull * kMiB;
        constexpr uint64_t kPromptChunk = 4937ull * kMiB;
        constexpr uint64_t kResHomes = kSizingNeed + kPromptChunk;
        constexpr uint64_t kResBesideHomes = kSizingNeed - kModules;
        constexpr uint64_t kFreeAfterWeights = 12800ull * kMiB;

        const int64_t main_homes =
            policy::homes_beside(kFreeAfterWeights, kResHomes + kVramFloor, kOneEach, kPerOff, kExperts);
        const policy::Homes h = policy::plan_homes(kExperts, (int) main_homes, 0, kExperts - (int) main_homes, -1);
        CHECK(h.main > 0 && h.main < kExperts);

        const uint64_t taken = (uint64_t) h.main * kOneEach;
        const uint64_t free_after_base = kFreeAfterWeights - taken;
        const int64_t old_ext =
            policy::grow_slots(free_after_base, (kResHomes - kModules) + kModules, kVramFloor, kOneEach, h.main, kExperts, -1);
        const int64_t new_ext =
            policy::grow_slots(free_after_base, kResBesideHomes + kModules, kVramFloor, kOneEach, h.main, kExperts, -1);
        // The old reserve kept the entire prompt chunk idle (only staging headroom could become ext);
        // the fixed reserve lets ext fill the prompt chunk too.
        CHECK(new_ext > old_ext);
        CHECK((uint64_t) (new_ext - old_ext) * kOneEach >= kPromptChunk - kOneEach);
        CHECK((uint64_t) new_ext * kOneEach >= kPromptChunk - kOneEach);
        CHECK(h.main + new_ext > h.main + 50);

        const uint64_t staged = (uint64_t) (kExperts - h.main) * kPerOff;
        CHECK(taken + kResHomes + staged + kVramFloor <= kFreeAfterWeights);

        // Simulated KV growth consuming part or all of the prompt reserve clamps grow_start() above free_floor_.
        const uint64_t full_ext_bytes = (uint64_t) new_ext * kOneEach;
        const uint64_t kv_half = kPromptChunk / 2;
        const uint64_t free_after_half_kv = free_after_base - kv_half;
        CHECK(free_after_half_kv < kVramFloor + full_ext_bytes);
        const int64_t clamped_half =
            policy::grow_slots(free_after_half_kv, 0, kVramFloor, kOneEach, h.main, h.main + (int) new_ext, -1);
        CHECK(clamped_half > 0 && clamped_half < new_ext);
        CHECK(free_after_half_kv >= kVramFloor + (uint64_t) clamped_half * kOneEach);

        const uint64_t free_at_floor = kVramFloor;
        const int64_t clamped_zero =
            policy::grow_slots(free_at_floor, 0, kVramFloor, kOneEach, h.main, h.main + (int) new_ext, -1);
        CHECK(clamped_zero == 0);
    }

    if (g_fail == 0) std::printf("mistral5_kv_ensure_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
