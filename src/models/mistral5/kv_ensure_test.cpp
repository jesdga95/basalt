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
    // A borrowed prefix may end exactly at the page boundary, never beyond it.
    const auto growth = [](int64_t end) -> uint64_t { return end > 4096 ? 2ull << 20 : 0; };
    CHECK(mapped_lookup_rows(4, 16, 4080, growth) == 16);
    CHECK(mapped_lookup_rows(4, 16, 4081, growth) == 15);
    CHECK(mapped_lookup_rows(4, 16, 4088, growth) == 8);
    CHECK(mapped_lookup_rows(4, 16, 4089, growth) == 7);
    CHECK(mapped_lookup_rows(4, 16, 4091, growth) == 5);
    CHECK(mapped_lookup_rows(4, 16, 4095, growth) == 4);
    CHECK(mapped_lookup_rows(4, 8, 4000, growth) == 8);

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

    if (g_fail == 0) std::printf("mistral5_kv_ensure_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
