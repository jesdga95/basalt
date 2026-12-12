// The --kv-pool floor's sizing and refusal (core/kv_floor.hpp, CPU only): the room a floor may take beside what the start
// places after it (the expert tier's least), the refusal's numbers, and the count it names: that count fits every card's room
// (so a run with it starts) and one more does not; a floor is never cut to fewer slots; a first slot that maps differently
// is sized by its own pages.
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/start_refusal.hpp"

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
        const KvFloorCard card{"m", "the KV pool has", plan, plan.bytes(kKvFloorFull)};
        check(kv_floor_refusal(kKvFloorFull, {card}).empty(), "full fits a room of its own size");
        check(kv_floor_refusal(0, {KvFloorCard{"m", "x", plan, 0}}).empty(), "no floor is never refused");
        check(!settings_refused().load() && start_exit_code(1) == 1, "a failure without a refusal keeps its exit code");
        // a refusal: the start's failure ends with the settings code (the server does not retry it); a clean exit stays 0
        check(!kv_floor_refusal(kKvFloorFull, {KvFloorCard{"m", "x", plan, 0}}).empty(), "full in no room is refused");
        check(start_exit_code(1) == kExitSettingsRefused && start_exit_code(0) == 0, "a refused start exits with the settings code");
    }
    {   // the shape of the Hy4 refusal: budget 20083 MiB, a tier whose least is more than the budget's own keep. The count
        // named must leave the tier its least and fit the budget; one more must not.
        const uint64_t budget = 20083 * kMiB, keep = 3 * 1024 * kMiB, tier_least = 7 * 1024 * kMiB;
        const uint64_t free_b = budget + keep;
        const uint64_t room = kv_floor_room(budget, free_b, tier_least);
        check(room == free_b - tier_least, "the tier's least sets the room here");
        const std::string e = kv_floor_refusal(kKvFloorFull, {{"hy4flash", "beside the tier the card has", plan, room}});
        const int64_t n = plan.fit(room);
        check(has(e, "hy4flash: --kv-pool full (4 slots x 1048576 tokens) needs "), "the refusal says what was asked");
        check(has(e, "the largest that fits is --kv-pool " + std::to_string((long long) n) + " (tokens)"), "the refusal names the count");
        check(n > 0 && plan.bytes(n) <= budget && free_b - plan.bytes(n) >= tier_least, "the count named leaves the tier its least");
        check(plan.bytes(n + 1) > room, "one token more does not fit");
        check(kv_floor_refusal(n, {{"hy4flash", "x", plan, room}}).empty(), "the count named is not refused");
        check(!kv_floor_refusal(n + 1, {{"hy4flash", "x", plan, room}}).empty(), "one more is refused");
        // without the tier counted (the room the budget alone gives) the count would leave the tier short
        const int64_t budget_only = plan.fit(budget);
        check(free_b - plan.bytes(budget_only) < tier_least, "the budget alone names a count the tier cannot open beside");
    }
    {   // two cards (a layer split): the refusal names the first card short and a count both cards hold
        const KvFloorPlan p0{4, 200000, conv_of(8192, 4 * kMiB)}, p1{4, 200000, conv_of(2048, 64 * kMiB)};
        const uint64_t r0 = p0.bytes(kKvFloorFull) / 2, r1 = p1.bytes(kKvFloorFull) / 8;
        const std::vector<KvFloorCard> cards{{"m CUDA0", "has", p0, r0}, {"m CUDA1", "has", p1, r1}};
        const std::string e = kv_floor_refusal(kKvFloorFull, cards);
        check(has(e, "m CUDA0: --kv-pool full"), "the first card short is named");
        const int64_t n0 = p0.fit(r0), n1 = p1.fit(r1);
        const int64_t n = n0 < n1 ? n0 : n1;
        check(n1 < n0 && has(e, "--kv-pool " + std::to_string((long long) n) + " (tokens)"), "the count is the one every card holds");
        check(kv_floor_refusal(n, cards).empty() && !kv_floor_refusal(n + 1, cards).empty(), "the count starts on both, one more does not");
        // a floor card 0 holds and card 1 does not: card 1 is named
        const int64_t mid = n0 > n1 + 1 ? n1 + 1 : n0;
        check(has(kv_floor_refusal(mid, cards), "m CUDA1: --kv-pool " + std::to_string((long long) mid) + " tokens"), "the card short is named");
    }
    {   // no floor fits
        const std::string e = kv_floor_refusal(kKvFloorFull, {{"m", "has", plan, kMiB}});
        check(has(e, "no floor fits"), "a room below one page names no count");
    }
    {   // fewer slots never cut a floor silently: full and a count past the slots shrink with them, a smaller count does not
        const auto c = conv_of(4096, 0);
        check(kv_floor_size(kKvFloorFull, 1, 700000, c) < kv_floor_size(kKvFloorFull, 2, 700000, c), "full shrinks with the slots");
        check(kv_floor_size(1000000, 1, 700000, c) < kv_floor_size(1000000, 2, 700000, c), "a count past one slot's context shrinks too");
        check(kv_floor_size(300000, 1, 700000, c) == kv_floor_size(300000, 2, 700000, c), "a count one slot holds stays whole");
    }
    {   // a KV pool's start (the dense engine's, Qwen3.8-27B 16 x 131072 fp16): one conversation takes the first slot's pages and
        // its window graphs from the pool (the first slot keeps the second GDN buffer, so it is the largest). The count a refusal
        // of full names is the largest the budget holds: it starts, one more is refused with the same count, whatever was asked.
        const uint64_t graphs = 32 * kMiB, budget = 11399 * kMiB;
        const KvFloorPlan pool{16, 131072, [&](int64_t p) { return conv_of(32768, 378 * kMiB)(p) + graphs; }};
        const std::string e = kv_pool_start_refusal("qwen35", kKvFloorFull, pool, budget);
        const int64_t n = pool.fit(budget);
        check(n > pool.context && n < pool.slots * pool.context, "the budget holds more than one conversation and less than full");
        check(has(e, "qwen35: --kv-pool full (16 slots x 131072 tokens) needs "), "the start's refusal says what was asked");
        check(has(e, "the KV pool has 11399 MiB; the largest that fits is --kv-pool " + std::to_string((long long) n) + " (tokens)"),
              "the start's refusal names the count the budget holds");
        check(kv_pool_start_refusal("qwen35", n, pool, budget).empty(), "the count named starts");
        const std::string e1 = kv_pool_start_refusal("qwen35", n + 1, pool, budget);
        check(has(e1, "--kv-pool " + std::to_string((long long) (n + 1)) + " tokens needs ") &&
                  has(e1, "the largest that fits is --kv-pool " + std::to_string((long long) n) + " (tokens)"),
              "one more is refused with the same count");
        check(kv_pool_start_refusal("qwen35", 0, pool, budget).empty(), "no floor starts when one conversation fits");
        // a budget below one conversation of the whole context refuses any start, floor or not, without a count
        const uint64_t short_budget = pool.bytes(pool.context) - 1;
        for (const int64_t f : {int64_t(0), int64_t(1000), kKvFloorFull}) {
            const std::string s = kv_pool_start_refusal("qwen35", f, pool, short_budget);
            check(has(s, "do not hold one conversation of the whole context") && !has(s, "largest"), "one conversation must fit first");
        }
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
        const std::string e = kv_floor_refusal(kKvFloorFull, {{"m", "the KV pool has", p, room}});
        check(has(e, "the largest that fits is --kv-pool " + std::to_string((long long) n) + " (tokens)"), "the refusal names it");
        check(kv_floor_refusal(n, {{"m", "x", p, room}}).empty() && !kv_floor_refusal(n + 1, {{"m", "x", p, room}}).empty(),
              "the count named starts, one more is refused");
        check(p.fit(first(1) - 1) == 0 && p.fit(p.bytes(kKvFloorFull)) == 4 * 32768, "the ends: nothing fits, everything fits");
        check(kv_pool_start_refusal("m", 0, p, first(32768)).empty() && !kv_pool_start_refusal("m", 0, p, first(32768) - 1).empty(),
              "a start's one conversation is the first slot's");
    }
    if (fails == 0) std::printf("kv_floor_test: ok\n");
    return fails == 0 ? 0 : 1;
}
