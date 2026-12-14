#include "models/qwen4exp/serve/slot_read.hpp"

#include <cstdint>
#include <cstdio>
#include <initializer_list>

// Model the row address at capture time, not the contents of the position table.
// A window supplies the slot offset in its index; prompt kernels supply only the cell.
int main() {
    constexpr int offset = 64, cell = 7;
    for (int window : {0, 1}) for (int own : {0, 1}) for (int success : {0, 1}) {
        int base = 0, selections = 0, windows = 0, prompts = 0, row = -1;
        const bool ok = basalt::models::qwen4exp::serve::slot_read_with_mrope(window, own,
            [&](bool select) { ++selections; base = select ? offset : 0; },
            [&] { ++windows; row = base + (own ? offset : 0) + cell; return success != 0; },
            [&] { ++prompts; row = base + cell; return success != 0; });
        if (row != cell + (own ? offset : 0) || base != 0 || selections != (own && !window ? 2 : 0) ||
            windows != window || prompts != 1 - window || ok != (success != 0)) {
            std::fprintf(stderr, "window=%d own=%d success=%d: row=%d base=%d selections=%d\n",
                         window, own, success, row, base, selections);
            return 1;
        }
    }

    // The drafter's prompt prefill stages offset + cell and its prefill graphs keep the table pointer they were
    // given: under the moved table the row would be cell + 2*offset, past the identity range and the slot's picture
    // range. drafter_prefill_at_base puts the base back for the call and moves the slot's rows back after it.
    constexpr int32_t cells = 64;        // rows of one range: the identity rows and the slot's picture rows
    constexpr int32_t slot_off = cells;  // the slot's picture range, as vis_set takes it
    if (cell + 2 * slot_off < 2 * cells) {   // or the moved read below would still land inside the table
        std::fprintf(stderr, "cell=%d slot_off=%d cells=%d: the model does not leave the table\n",
                     cell, slot_off, cells);
        return 1;
    }
    for (int fail : {0, 1}) {
        int32_t base = slot_off;         // a picture read has the table moved to the slot's rows
        int moves = 0;
        int64_t row = -1;
        const bool ok = basalt::models::qwen4exp::serve::drafter_prefill_at_base(slot_off,
            [&](int32_t off) { ++moves; base = off; },
            [&] { row = (int64_t) base + slot_off + cell; return fail == 0; });
        if (row != slot_off + cell || base != slot_off || moves != 2 || ok != (fail == 0)) {
            std::fprintf(stderr, "fail=%d: row=%lld base=%d moves=%d\n",
                         fail, (long long) row, base, moves);
            return 1;
        }
    }
    {   // a text read (no picture range) leaves the table alone
        int moves = 0;
        const bool ok = basalt::models::qwen4exp::serve::drafter_prefill_at_base(0,
            [&](int32_t) { ++moves; }, [] { return true; });
        if (!ok || moves != 0) {
            std::fprintf(stderr, "text: moves=%d\n", moves);
            return 1;
        }
    }
    return 0;
}
