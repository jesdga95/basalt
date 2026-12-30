// The --kv-pool floor's sizing and refusal (core/kv_floor.hpp, CPU only): the room a floor may take beside what the start
// places after it (the expert tier's least), the refusal's numbers, and the count it names: that count fits every card's room
// (so a run with it starts) and one more does not; a floor is never cut to fewer slots; a first slot that maps differently
// is sized by its own pages. And Gemma 4's context refusal (models/gemma4/context_refusal.hpp).
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/models/gemma4/context_refusal.hpp"
#include "basalt/models/gemma4/vram_room.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

constexpr uint64_t kMiB = 1ull << 20, kG = 2 * kMiB;
// a session's pages for p positions: two caches of `row` bytes a position and a fixed region, each rounded to whole granules
std::function<uint64_t(int64_t)> conv_of(uint64_t row, uint64_t fixed) {
    return [row, fixed](int64_t p) {
        const auto up = [](uint64_t b) { return (b + kG - 1) / kG * kG; };
        return 2 * up((uint64_t) p * row) + up(fixed);
    };
}
}  // namespace

int main() {
    using namespace basalt::core;
    {   // the room: the pool's budget, or the card's free memory less what is placed after the floor, whichever is less
        check(kv_floor_room(100, 500, 50) == 100, "the budget bounds the room");
        check(kv_floor_room(1000, 500, 450) == 50, "what the tier needs after the floor bounds the room");
        check(kv_floor_room(1000, 500, 600) == 0, "nothing is left when the tier needs more than the card has");
    }
    const KvFloorPlan plan{4, 1048576, conv_of(4096, 3 * kMiB)};
    {   // a card that fits: no refusal, and a failed start keeps its own exit code (the server retries it)
        const KvFloorCard card{"m", plan, plan.bytes(kKvFloorFull)};
        check(kv_floor_refusal(kKvFloorFull, {card}).empty(), "full fits a room of its own size");
        check(kv_floor_refusal(0, {KvFloorCard{"m", plan, 0}}).empty(), "no floor is never refused");
        check(!settings_refused().load() && start_exit_code(1) == 1, "a failure without a refusal keeps its exit code");
        // a refusal: the start's failure ends with the settings code (the server does not retry it); a clean exit stays 0
        check(!kv_floor_refusal(kKvFloorFull, {KvFloorCard{"m", plan, 0}}).empty(), "full in no room is refused");
        check(start_exit_code(1) == kExitSettingsRefused && start_exit_code(0) == 0, "a refused start exits with the settings code");
    }
    {   // the shape of the Hy4 refusal: budget 20083 MiB, a tier whose least is more than the budget's own keep. The count
        // named must leave the tier its least and fit the budget; one more must not.
        const uint64_t budget = 20083 * kMiB, keep = 3 * 1024 * kMiB, tier_least = 7 * 1024 * kMiB;
        const uint64_t free_b = budget + keep;
        const uint64_t room = kv_floor_room(budget, free_b, tier_least);
        check(room == free_b - tier_least, "the tier's least sets the room here");
        const std::string e = kv_floor_refusal(kKvFloorFull, {{"", plan, room}});
        const int64_t n = plan.fit(room);
        check(e.rfind("--kv-pool full (4x1048576) needs ", 0) == 0, "the refusal says what was asked, no model or card on one card");
        check(has(e, " of KV, " + std::to_string((unsigned long long) (room >> 20)) + " MiB available; "), "and the room");
        check(has(e, "; limit is --kv-pool " + std::to_string((long long) n)) && e.back() != ')', "the refusal names the count");
        check(n > 0 && plan.bytes(n) <= budget && free_b - plan.bytes(n) >= tier_least, "the count named leaves the tier its least");
        check(plan.bytes(n + 1) > room, "one token more does not fit");
        check(kv_floor_refusal(n, {{"", plan, room}}).empty(), "the count named is not refused");
        check(!kv_floor_refusal(n + 1, {{"", plan, room}}).empty(), "one more is refused");
        // without the tier counted (the room the budget alone gives) the count would leave the tier short
        const int64_t budget_only = plan.fit(budget);
        check(free_b - plan.bytes(budget_only) < tier_least, "the budget alone names a count the tier cannot open beside");
    }
    {   // two cards (a layer split): the refusal names the first card short and a count both cards hold
        const KvFloorPlan p0{4, 200000, conv_of(8192, 4 * kMiB)}, p1{4, 200000, conv_of(2048, 64 * kMiB)};
        const uint64_t r0 = p0.bytes(kKvFloorFull) / 2, r1 = p1.bytes(kKvFloorFull) / 8;
        const std::vector<KvFloorCard> cards{{"CUDA0", p0, r0}, {"CUDA1", p1, r1}};
        const std::string e = kv_floor_refusal(kKvFloorFull, cards);
        check(e.rfind("CUDA0: --kv-pool full (4x200000) needs ", 0) == 0, "the first card short is named");
        const int64_t n0 = p0.fit(r0), n1 = p1.fit(r1);
        const int64_t n = n0 < n1 ? n0 : n1;
        check(n1 < n0 && has(e, "limit is --kv-pool " + std::to_string((long long) n)), "the count is the one every card holds");
        check(kv_floor_refusal(n, cards).empty() && !kv_floor_refusal(n + 1, cards).empty(), "the count starts on both, one more does not");
        // a floor card 0 holds and card 1 does not: card 1 is named
        const int64_t mid = n0 > n1 + 1 ? n1 + 1 : n0;
        check(has(kv_floor_refusal(mid, cards), "CUDA1: --kv-pool " + std::to_string((long long) mid) + " needs "), "the card short is named");
    }
    {   // no floor fits
        const std::string e = kv_floor_refusal(kKvFloorFull, {{"m", plan, kMiB}});
        check(has(e, "no floor fits"), "a room below one page names no count");
    }
    {   // fewer slots never cut a floor silently: full and a count past the slots shrink with them, a smaller count does not
        const auto c = conv_of(4096, 0);
        check(kv_floor_size(kKvFloorFull, 1, 700000, c) < kv_floor_size(kKvFloorFull, 2, 700000, c), "full shrinks with the slots");
        check(kv_floor_size(1000000, 1, 700000, c) < kv_floor_size(1000000, 2, 700000, c), "a count past one slot's context shrinks too");
        check(kv_floor_size(300000, 1, 700000, c) == kv_floor_size(300000, 2, 700000, c), "a count one slot holds stays whole");
    }
    {   // a KV pool's start (the dense engine's, Qwen3.8-27B 16 x 131072 fp16): one conversation of the whole context must
        // fit the budget first, floor or not; then the floor's refusal names the count the budget holds
        const uint64_t graphs = 32 * kMiB, budget = 11399 * kMiB;
        const KvFloorPlan pool{16, 131072, [&](int64_t p) { return conv_of(32768, 378 * kMiB)(p) + graphs; }};
        check(kv_pool_context_refusal("", pool, budget).empty(), "one conversation fits the budget");
        const std::string s = kv_pool_context_refusal("CUDA1", pool, pool.bytes(pool.context) - 1);
        check(s.rfind("CUDA1: --max-context 131072 needs ", 0) == 0 && has(s, " MiB of KV, ") && has(s, "lower --max-context or --max-running"),
              "a budget below one conversation refuses the context, without a count");
        const int64_t n = pool.fit(budget);
        check(n > pool.context && n < pool.slots * pool.context, "the budget holds more than one conversation and less than full");
        const std::string e = kv_floor_refusal(kKvFloorFull, {{"", pool, budget}});
        check(e.rfind("--kv-pool full (16x131072) needs ", 0) == 0 && has(e, "limit is --kv-pool " + std::to_string((long long) n)),
              "the floor's refusal names the count the budget holds");
    }
    {   // a shape's room (kv_floor_room): the budget, and the free memory less what opens after the floor
        check(kv_floor_room(UINT64_MAX, 10 * kMiB, 3 * kMiB) == 7 * kMiB, "what opens after comes off the free memory");
        check(kv_floor_room(5 * kMiB, 10 * kMiB, 3 * kMiB) == 5 * kMiB, "the budget caps it");
        check(kv_floor_room(UINT64_MAX, 2 * kMiB, 3 * kMiB) == 0, "nothing past the free memory");
        check(kv_pages(1, 2 * kMiB) == 2 * kMiB && kv_pages(0, 2 * kMiB) == 0 && kv_pages(4 * kMiB, 2 * kMiB) == 4 * kMiB && kv_pages(5, 0) == 5,
              "kv_pages: whole granules, none for nothing, bytes without a granule");
    }
    {   // a first slot that maps differently (its state is its own, its cells start on a coarser step): the floor's first
        // conversation is sized by it, the others by the pool's, and the refusal's count is the one whose bytes fit
        const auto pool = conv_of(4096, 60 * kMiB), solo = conv_of(4096, 0);
        const auto first = [solo](int64_t p) { return solo(p < 4096 ? 4096 : p); };
        const KvFloorPlan p{4, 32768, pool, first};
        check(p.bytes(kKvFloorFull) == first(32768) + 3 * pool(32768), "full: the first slot's whole context and the others'");
        check(p.bytes(3000) == first(3000), "a count one conversation holds is the first slot's");
        check(p.bytes(32768 + 5000) == first(32768) + pool(5000), "past it the pool's slots take the rest");
        check(p.bytes(0) == 0, "no floor is no bytes");
        check(KvFloorPlan{4, 32768, pool}.bytes(3000) == pool(3000), "without a first slot every conversation is the pool's");
        const uint64_t room = p.bytes(kKvFloorFull) - 100 * kMiB;
        const int64_t n = p.fit(room);
        check(n > 32768 && n < 4 * 32768 && p.bytes(n) <= room && p.bytes(n + 1) > room, "the count that fits, and one more does not");
        const std::vector<KvFloorCard> cards{{"m", p, room}};
        const std::string e = kv_floor_refusal(kKvFloorFull, cards);
        check(has(e, "m: --kv-pool full (4x32768) needs ") && has(e, "limit is --kv-pool " + std::to_string((long long) n)), "the refusal names it");
        check(kv_floor_refusal(n, cards).empty() && !kv_floor_refusal(n + 1, cards).empty(),
              "the count named starts, one more is refused");
        check(p.fit(first(1) - 1) == 0 && p.fit(p.bytes(kKvFloorFull)) == 4 * 32768, "the ends: nothing fits, everything fits");
        check(kv_pool_context_refusal("m", p, first(32768)).empty() && !kv_pool_context_refusal("m", p, first(32768) - 1).empty(),
              "a start's one conversation is the first slot's");
    }
    {   // Gemma 4's context refusal: the reserve inside the need is named, narrower KV modes are suggested only when narrower
        using namespace basalt::models::gemma4;
        check(context_refusal(8192, 4080 * kMiB, 2560 * kMiB, 3000 * kMiB, KvType::F4) ==
                  "--max-context 8192 needs 4080 MiB (2560 MiB of it VRAM reserve), 3000 MiB available after weights. Lower --max-context",
              "nvfp4: the reserve is named and no narrower KV is suggested");
        check(context_refusal(8192, 4080 * kMiB, 2560 * kMiB, 3000 * kMiB, KvType::F8) ==
                  "--max-context 8192 needs 4080 MiB (2560 MiB of it VRAM reserve), 3000 MiB available after weights. Lower --max-context or use --kv nvfp4",
              "fp8: the reserve is named and nvfp4 is suggested");
        check(context_refusal(8192, 4080 * kMiB, 2560 * kMiB, 2523 * kMiB, KvType::F16) ==
                  "--max-context 8192 needs 4080 MiB (2560 MiB of it VRAM reserve), 2523 MiB available after weights. Free VRAM or use a smaller pack",
              "a smaller context cannot recover the reserve");
        check(context_refusal(8192, 4080 * kMiB, 2560 * kMiB, 3000 * kMiB, KvType::F16).find("or use --kv fp8 or --kv nvfp4") != std::string::npos,
              "fp16: fp8 or nvfp4 is suggested when there is room");
        check(basalt::models::context_room_refusal(128000, 3125 * kMiB, 0, 1).find("<1 MiB available after weights") != std::string::npos,
              "a fraction of a MiB is not zero");
    }
    {   // Gemma 4 VRAM room: vision_room stays off avail, plan_free falls back to raw_free when avail_after_spare is 0
        using namespace basalt::models::gemma4;
        const VramRoom idle = compute_vram_room(1176 * kMiB, 1500 * kMiB, 1024 * kMiB, 0);
        check(idle.avail == 1176 * kMiB && idle.plan_free == 2200 * kMiB, "reserve-adjusted room and pre-reserve total");
        const VramRoom vis = compute_vram_room(1176 * kMiB, 1500 * kMiB, 1024 * kMiB, 500 * kMiB);
        check(vis.avail == 676 * kMiB && vis.plan_free == 2200 * kMiB, "vision workspace subtracted separately from avail");
        const VramRoom tight_vis = compute_vram_room(300 * kMiB, 1500 * kMiB, 1024 * kMiB, 500 * kMiB);
        check(tight_vis.avail == 0, "vision workspace past avail clamps to 0");
        const VramRoom zero = compute_vram_room(0, 900 * kMiB, 1024 * kMiB, 0);
        check(zero.avail == 0 && zero.plan_free == 900 * kMiB, "zero availability falls back to raw free bytes");
    }
    if (fails == 0) std::printf("kv_floor_test: ok\n");
    return fails == 0 ? 0 : 1;
}
