// src/models/mistral5/kv_ensure_test.cpp - host tests for Mistral 5 elastic KV growth recovery steps.
#include "models/mistral5/kv_ensure.hpp"

#include <cstdio>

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

    // A new slot charges graphs once. Reusing idle backing (even with zero live tokens) does not.
    CHECK(kv_page_growth(96, 64, false) == 32);
    CHECK(kv_page_growth(32, 64, true) == 32);
    CHECK(kv_fresh_bytes(32, 12) == 20);
    CHECK(kv_fresh_bytes(32, 48) == 0);

    // Already pinned pages are reusable even at zero headroom. Only the uncovered portion needs a budget check.
    const auto budget = [](bool* known, bool pinned) -> uint64_t {
        CHECK(pinned);
        *known = true;
        return 12;
    };
    CHECK(kv_host_satisfied(0, 0, nullptr));
    CHECK(kv_host_satisfied(32, 32, nullptr));
    CHECK(!kv_host_satisfied(32, 19, budget));
    CHECK(kv_host_satisfied(32, 20, budget));
    CHECK(kv_host_satisfied(32, 0, [](bool* known, bool) -> uint64_t { *known = false; return 0; }));

    // Of 40 idle page bytes, only 10 above the floor can fund experts. The other 30 can back KV.
    const auto mixed = kv_device_room(50, 40, 0, 170, 160);
    CHECK(mixed.grow == 20 && mixed.released == 10 && mixed.can_yield);
    const auto held = kv_device_room(10, 40, 20, 160, 160);
    CHECK(held.grow == 0 && held.released == 0 && !held.can_yield);
    const auto elastic = kv_device_room(50, 40, 0, 0, 0);
    CHECK(elastic.grow == 50 && elastic.released == 40 && elastic.can_yield);
    CHECK(kv_device_room(1, 0, 0, 160, 160).can_yield);

    // A prompt needs raw VRAM. Do not park a conversation for bytes already recoverable from idle slots.
    CHECK(!kv_device_room(0, 0, 0, 140, 160).can_yield);
    CHECK(!kv_device_room(0, 0, 0, 160, 160).can_yield);
    CHECK(kv_device_room(0, 0, 0, 170, 160).can_yield);
    CHECK(kv_device_room(0, 0, 0, 0, 0).can_yield);
    const auto prompt = kv_device_room(0, 40, 0, 170, 160);
    CHECK(prompt.released == 10 && !prompt.can_yield);
    CHECK(!kv_device_room(0, 10, 0, 170, 160).can_yield);
    CHECK(kv_device_room(0, 9, 0, 170, 160).can_yield);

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

    if (g_fail == 0) std::printf("mistral5_kv_ensure_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
