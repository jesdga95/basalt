// tests/models/qwen4exp/serve/image_refusal_test.cpp - an image the cache cannot lend for is named by what it needs: a slot
// count when the live slots could hold it, its bytes when they cannot (cache_slots_for's one-past-the-live-count answer,
// which read as "needs 446 slots and 445 can be lent", #2886).  Host only.
#include "models/qwen4exp/serve/image_refusal.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what, const std::string& got) {
    std::printf("%s %s: %s\n", ok ? "ok  " : "FAIL", what, got.c_str());
    if (!ok) ++failures;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    using basalt::models::qwen4exp::serve::image_lend_refusal;
    constexpr uint64_t gib = 1ull << 30;
    // more than the live slots hold: cache_slots_for answers live + 1, and the line gives the bytes, not that count
    const std::string over = image_lend_refusal(446, 445, (uint64_t) (3.53 * gib), 445, (int64_t) (2.5 * gib));
    check(has(over, "needs 3.53 GiB") && has(over, "445 live slots hold 2.50 GiB") && has(over, "445 of them can be lent") &&
              !has(over, "446"),
          "an image past the live slots", over);
    // fits the live slots, but a floor of slots with no RAM copy keeps some: the slot counts are real
    const std::string floor = image_lend_refusal(300, 120, gib, 445, (int64_t) (2.5 * gib));
    check(has(floor, "needs 300 expert-cache slots (1.00 GiB) and 120 can be lent"), "an image above the floor", floor);
    // Tensor mode uses free bytes. A fixed cost and rounded buffers give adjacent token counts the same size.
    using basalt::models::qwen4exp::serve::tensor_image_tokens;
    const auto arena = [](int n) { return (896ull << 20) + ((n + 3) / 4) * (680ull << 10); };
    const auto room = [&](uint64_t free_bytes, int expected, const char* what) {
        const int fit = tensor_image_tokens(free_bytes, 64, 16384, arena);
        check(fit == expected, what, std::to_string(fit));
    };
    room(arena(64) - 1, 0, "below the smallest image");
    room(arena(64), 64, "exactly the smallest image");
    room(arena(8192) - 1, 8188, "one byte below a buffer boundary");
    room(arena(8189), 8192, "last token on a buffer boundary");
    room(arena(16384), 16384, "the largest image fits exactly");
    room(8 * gib, 16384, "spare room does not raise the processor limit");
    return failures == 0 ? 0 : 1;
}
