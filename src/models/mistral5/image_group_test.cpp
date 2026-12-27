#include "models/mistral5/image_group.hpp"

#include <cstdio>
#include <vector>

using namespace basalt;
using namespace basalt::models::mistral5;

int main() {
    std::vector<float> rows(3);
    model::PrefillImageSpan images[] = {
        {100, rows.data(), 660, {24, 25, 672, 700}},
        {760, rows.data(), 660, {24, 25, 672, 700}},
        {1420, rows.data(), 660, {24, 25, 672, 700}},
    };
    ImageGroupPlan plan;
    int fail = 0;
    const auto expect = [&](bool want, const char* name) {
        const bool got = image_group_plan(images, 3, 320, true, false, false, true, plan);
        if (got != want) std::printf("FAIL %s\n", name), ++fail;
        if (!got && (plan.rows_each || plan.rows_total)) std::printf("FAIL stale %s plan\n", name), ++fail;
    };
    expect(true, "three adjacent equal pictures");
    if (plan.rows_each != 660 || plan.rows_total != 1980) ++fail;
    if (!image_group_plan(images, 2, 320, true, false, false, true, plan) || plan.rows_each != 660 ||
        plan.rows_total != 1320 || plan.streams != 2 || plan.images != 2)
        ++fail;
    if (image_group_plan(nullptr, 3, 320, true, false, false, true, plan) ||
        image_group_plan(images, 1, 320, true, false, false, true, plan) ||
        image_group_plan(images, 4, 320, true, false, false, true, plan))
        ++fail;
    images[1].pos++;
    expect(false, "text or a gap between pictures");
    images[1].pos--;

    std::vector<int32_t> tokens(2048, 42);
    model::PrefillImageSpan separated[] = {images[0], images[1]};
    model::PrefillTextSpan text{separated[0].pos + separated[0].n_rows, tokens.data(), 700};
    separated[1].pos = text.pos + text.n_tokens;
    if (!image_group_plan(separated, 2, 320, true, false, false, true, plan, &text) ||
        plan.rows_each != 700 || plan.rows_total != 2020 || plan.streams != 3 || plan.images != 2)
        ++fail;
    text.stop_before_next_image = true;
    if (!image_group_plan(separated, 2, 320, true, false, false, true, plan, &text) ||
        plan.rows_each != 700 || plan.rows_total != 1360 || plan.streams != 2 || plan.images != 1)
        ++fail;
    text.stop_before_next_image = false;
    // Vary the length alone. The second image always follows the complete text span.
    const auto gap = [&](int rows_each, int n, int min_rows, bool stop, bool want) {
        model::PrefillImageSpan pair[] = {images[0], images[1]};
        pair[0].n_rows = pair[1].n_rows = rows_each;
        const model::PrefillTextSpan span{pair[0].pos + rows_each, tokens.data(), n, stop};
        pair[1].pos = span.pos + n;
        const bool got = image_group_plan(pair, 2, min_rows, true, false, false, true, plan, &span);
        const int used = stop ? 1 : 2;
        if (got != want || (got && (plan.images != used || plan.streams != used + 1 ||
                                    plan.rows_each != std::max(rows_each, n) || plan.rows_total != used * rows_each + n)) ||
            (!got && (plan.images || plan.streams || plan.rows_each || plan.rows_total))) {
            std::printf("FAIL image rows %d, gap %d at cutoff %d, stop %d\n", rows_each, n, min_rows,
                        (int) stop);
            ++fail;
        }
    };
    for (bool stop : {false, true}) {
        gap(510, 319, 320, stop, false);
        gap(510, 320, 320, stop, false);
        gap(510, 321, 320, stop, true);
        gap(510, 511, 320, stop, true);
        gap(510, 512, 320, stop, true);
        gap(510, 513, 320, stop, false);
        gap(512, 512, 320, stop, true);
        gap(513, 512, 320, stop, false);
        gap(513, 513, 320, stop, true);
        gap(1024, 513, 320, stop, true);
        gap(1024, 1025, 1024, stop, false);
        gap(1025, 1024, 1024, stop, false);
        gap(1025, 1025, 1024, stop, true);
        gap(1536, 1025, 1024, stop, true);
        gap(1537, 1025, 1024, stop, false);
    }
    // Position accounting remains checked one span at a time above the larger active cutoff.
    {
        model::PrefillImageSpan pair[] = {images[0], images[1]};
        pair[0].n_rows = pair[1].n_rows = 1025;
        pair[0].pos = std::numeric_limits<int64_t>::max() - pair[0].n_rows;
        pair[1].pos = 0;
        const model::PrefillTextSpan span{std::numeric_limits<int64_t>::max(), tokens.data(), 1025};
        if (image_group_plan(pair, 2, 1024, true, false, false, true, plan, &span) || plan.rows_each ||
            plan.rows_total || plan.streams || plan.images)
            ++fail;
    }
    text.tokens = nullptr;
    if (image_group_plan(separated, 2, 320, true, false, false, true, plan, &text)) ++fail;
    text.tokens = tokens.data();
    text.pos++;
    if (image_group_plan(separated, 2, 320, true, false, false, true, plan, &text)) ++fail;
    text.pos--;
    text.n_tokens = 1100;   // within the per-span maximum, but a different 512-row stream width
    separated[1].pos = text.pos + text.n_tokens;
    if (image_group_plan(separated, 2, 320, true, false, false, true, plan, &text)) ++fail;
    text.n_tokens = 700;
    separated[1].pos = text.pos + text.n_tokens;
    model::PrefillImageSpan third = images[2];
    third.pos = separated[1].pos + separated[1].n_rows;
    model::PrefillImageSpan mixed_three[] = {separated[0], separated[1], third};
    if (image_group_plan(mixed_three, 3, 320, true, false, false, true, plan, &text)) ++fail;
    images[0].pos = -1;
    expect(false, "negative position");
    images[0].pos = std::numeric_limits<int64_t>::max();
    expect(false, "position overflow");
    images[0].pos = 100;
    images[2].n_rows++;
    expect(false, "different row counts");
    images[2].n_rows--;
    images[2].grid.w++;
    expect(false, "different image shapes");
    // A different third picture must not disqualify the first two. Both pairs in A,A,B,B can be read.
    model::PrefillImageSpan pairs[] = {images[0], images[1], images[2], images[2]};
    pairs[3].pos += pairs[2].n_rows;
    if (!pairs[0].same_shape(pairs[1]) || pairs[0].same_shape(pairs[2]) || !pairs[2].same_shape(pairs[3])) ++fail;
    for (int start : {0, 2})
        if (!image_group_plan(pairs + start, 2, 320, true, false, false, true, plan)) ++fail;
    images[2].grid.w--;
    images[2].rows = nullptr;
    expect(false, "missing data");
    images[2].rows = rows.data();
    if (image_group_plan(images, 3, 320, false, false, false, true, plan) ||
        image_group_plan(images, 3, 320, true, true, false, true, plan) ||
        image_group_plan(images, 3, 320, true, false, true, true, plan) ||
        image_group_plan(images, 3, 320, true, false, false, false, plan))
        ++fail;
    const auto check_rows = [&](int rows_each, int min_rows, int count, bool want) {
        for (int i = 0; i < count; ++i) {
            images[i].n_rows = rows_each;
            images[i].pos = 100 + i * rows_each;
        }
        const bool got = image_group_plan(images, count, min_rows, true, false, false, true, plan);
        if (got != want || plan.rows_each != (want ? rows_each : 0) || plan.rows_total != (want ? count * rows_each : 0)) {
            std::printf("FAIL %d x %d at cutoff %d\\n", count, rows_each, min_rows);
            ++fail;
        }
    };
    check_rows(320, 320, 2, false);
    check_rows(321, 320, 2, true);
    check_rows(400, 320, 2, true);
    // The cutoff applies to each picture even when the group would exceed it.
    check_rows(400, 1024, 2, false);
    check_rows(400, 1024, 3, false);
    check_rows(660, 1024, 2, false);
    check_rows(1024, 1024, 2, false);
    check_rows(1025, 1024, 2, true);
    check_rows(8192, 1024, 3, true);
    check_rows(8193, 320, 3, false);
    std::printf("image_group_test: %s\n", fail ? "FAILED" : "ok");
    return fail ? 1 : 0;
}
