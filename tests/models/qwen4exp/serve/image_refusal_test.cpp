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
    using basalt::models::qwen4exp::serve::pair_worth_staging;
    using basalt::models::qwen4exp::serve::pair_arena_fits;
    using basalt::models::qwen4exp::serve::pair_decode_fits;
    using basalt::vision::Size;
    constexpr Size half{8192, 4096}, below{8191, 4096}, above{8193, 4096};
    check(pair_decode_fits(half, half), "combined source at the pixel limit", "equal halves");
    check(pair_decode_fits(below, half) && pair_decode_fits(half, below), "combined source below the limit", "both orders");
    check(!pair_decode_fits(above, half) && !pair_decode_fits(half, above), "combined source over the limit", "both orders");
    auto pair = [](int a, int b, int64_t attached = 0) { return pair_worth_staging(a, b, attached); };
    check(pair(256, 2048) && pair(2048, 256), "fitted pair at the ratio limit", "both orders");
    check(!pair(256, 2049) && !pair(2049, 256), "fitted pair over the ratio limit", "both orders");
    check(!pair(0, 0) && !pair(1, 0) && !pair(-1, 240), "empty fitted image", "declined");
    check(!pair(239, 239) && pair(240, 240), "staging threshold", "equal views");
    check(!pair(128, 239) && !pair(512, 128) && pair(128, 512), "second serial upload", "order matters");
    check(!pair(128, 512, 128) && pair(128, 512, 127), "small first view", "already fits or grows");
    check(!pair(512, 512, 512) && pair(512, 512, 511), "reuse both views", "only if both fit");
    check(pair_worth_staging(512, 512, 512, 512), "two attached encoders", "parallel reuse");
    check(pair_arena_fits(100, 60, 120, 40) && !pair_arena_fits(100, 59, 120, 40),
          "a held arena can be released before growth", "reserve preserved");
    check(!pair_arena_fits(SIZE_MAX, 0, SIZE_MAX, 1), "arena admission overflow", "refused");
    constexpr uint64_t gib = 1ull << 30;
    // more than the live slots hold: cache_slots_for answers live + 1, and the line gives the bytes, not that count
    const std::string over = image_lend_refusal(446, 445, (uint64_t) (3.53 * gib), 445, (int64_t) (2.5 * gib));
    check(has(over, "needs 3.53 GiB") && has(over, "445 live slots hold 2.50 GiB") && has(over, "445 of them can be lent") &&
              !has(over, "446"),
          "an image past the live slots", over);
    // fits the live slots, but a floor of slots with no RAM copy keeps some: the slot counts are real
    const std::string floor = image_lend_refusal(300, 120, gib, 445, (int64_t) (2.5 * gib));
    check(has(floor, "needs 300 expert-cache slots (1.00 GiB) and 120 can be lent"), "an image above the floor", floor);
    // A fixed cost and rounded buffers give adjacent token counts the same arena size.
    using basalt::models::qwen4exp::serve::image_tokens_for_bytes;
    const auto arena = [](int n) { return (896ull << 20) + ((n + 3) / 4) * (680ull << 10); };
    const auto room = [&](uint64_t free_bytes, int expected, const char* what) {
        const int fit = image_tokens_for_bytes(free_bytes, 64, 16384, arena);
        check(fit == expected, what, std::to_string(fit));
    };
    room(arena(64) - 1, 0, "below the smallest image");
    room(arena(64), 64, "exactly the smallest image");
    room(arena(8192) - 1, 8188, "one byte below a buffer boundary");
    room(arena(8189), 8192, "last token on a buffer boundary");
    room(arena(16384), 16384, "the largest image fits exactly");
    room(8 * gib, 16384, "spare room does not raise the processor limit");
    // An image over the limit is scaled to a size the room holds; one within it keeps the size it had.
    {
        using basalt::models::qwen4exp::serve::image_geometry;
        using basalt::vision::fit_size;
        using basalt::vision::Geometry;
        using basalt::vision::Size;
        const Geometry model{16, 2, 64, 16384};
        const auto tokens = [&](Size s) { return (s.w / (model.patch * model.merge)) * (s.h / (model.patch * model.merge)); };
        const Size images[] = {{1, 1},       {224, 224},   {1280, 720},  {2048, 1536},  {2900, 2900}, {4000, 3000},
                               {3000, 6000}, {8000, 6000}, {60000, 100}, {100, 60000}, {8192, 8192}};
        int over = 0, changed = 0, scaled = 0;
        for (const uint64_t free_bytes : {arena(64), arena(1000), arena(4097), arena(9001), arena(16384)}) {
            const int limit = image_tokens_for_bytes(free_bytes, model.min_tokens, model.max_tokens, arena);
            const Geometry geo = image_geometry(model, limit);
            for (const Size& image : images) {
                const Size full = fit_size(image.w, image.h, model), got = fit_size(image.w, image.h, geo);
                if (tokens(got) < 1 || tokens(got) > limit || arena(tokens(got)) > free_bytes) ++over;
                if (tokens(full) <= limit && !(got == full)) ++changed;
                if (tokens(full) > limit) ++scaled;
            }
        }
        check(over == 0, "every scaled image fits the room", std::to_string(over) + " over");
        check(changed == 0, "an image within the limit keeps its size", std::to_string(changed) + " changed");
        check(scaled > 0, "the cases include images over the limit", std::to_string(scaled) + " scaled");
        // The model can already have rounded down to a canvas within the cache. Applying the cache
        // limit to the source unconditionally would round off another column.
        using basalt::models::qwen4exp::serve::cache_image_size;
        const Size photo{8000, 6000};
        const Size full = fit_size(photo.w, photo.h, model);
        const int exact = tokens(full);
        const auto sized = [&](Size s, int cap) { return cache_image_size(s.w, s.h, model, cap); };
        check(!(fit_size(photo.w, photo.h, image_geometry(model, exact)) == full),
              "the direct fit would change the photo", std::to_string(exact));
        check(sized(photo, exact) == full && sized(photo, exact + 1) == full,
              "the original canvas fits the cache", std::to_string(exact));
        check(sized(photo, 0) == full, "no usable cache limit keeps the normal fit", "refuse at attach if needed");
        int bad = 0;
        for (const int cap : {64, 1000, 1400, 4096, exact - 1, exact, model.max_tokens}) {
            for (const Size input : images) {
                const Size normal = fit_size(input.w, input.h, model), got = sized(input, cap);
                const Size expected = tokens(normal) <= cap ? normal : fit_size(input.w, input.h, image_geometry(model, cap));
                if (!(got == expected) || tokens(got) <= 0 || tokens(got) > cap) ++bad;
            }
        }
        check(bad == 0, "only oversized images refit from the original pixels", std::to_string(bad) + " wrong");
        check(image_geometry(model, 0).max_tokens == model.max_tokens, "no limit leaves the model's own",
              std::to_string(image_geometry(model, 0).max_tokens));
        check(image_geometry(model, 1 << 20).max_tokens == model.max_tokens, "a limit does not raise the model's own",
              std::to_string(image_geometry(model, 1 << 20).max_tokens));
    }
    return failures == 0 ? 0 : 1;
}
