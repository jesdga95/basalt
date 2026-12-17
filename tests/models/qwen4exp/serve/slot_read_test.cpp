#include "models/qwen4exp/serve/slot_read.hpp"

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>

namespace {
using basalt::models::qwen4exp::serve::prompt_draft_kv_write;
using basalt::models::qwen4exp::serve::prompt_store;

// A distinct prefix per prompt, with only the current store in the working buffer.
struct Draft {
    int current = 2, prefix = 0, saved[3]{};
    int base = 64, fallback = 0, before = -1;
    int64_t first = -1;
    bool fail = false;

    void select(int id) {
        saved[current] = prefix;
        current = id;
        prefix = saved[id];
    }
    bool prefill_store(int id, const float*, const int32_t* next, int64_t, int64_t, std::string& err, int64_t needed) {
        ++fallback;
        before = current;
        first = needed;
        if (base != 0 || fail) { err = "fallback"; return false; }
        select(id);
        prefix = *next;
        return true;
    }
};

struct Prompt {
    int calls = 0, owner = -1;
    int64_t first = -1;
    bool fail = false;

    bool draft_kv(Draft& draft, int id, int64_t needed, const float*, const int32_t* next, int64_t n, int64_t,
                  std::string& err) {
        ++calls;
        owner = id;
        first = needed;
        if (fail) { err = "batched"; return false; }
        if (n < 64) return false;
        draft.select(id);
        draft.prefix = *next;
        return true;
    }
};

bool check_prompt_writes() {
    for (int slot : {0, 1}) {
        if (prompt_store(false, slot, 2) != 2 || prompt_store(true, slot, 2) != slot) return false;
    }
    for (int n : {18, 37, 63, 64, 65, 255}) {
        Draft draft;
        for (int slot : {0, 1}) {
            Prompt sp;
            std::string err;
            const int32_t token = 11 + slot;
            const int before = draft.current;
            int moves = 0;
            if (!prompt_draft_kv_write(sp, draft, prompt_store(true, slot, 2), 5, nullptr, &token, n, 9, err, 64,
                                       [&](int32_t off) { ++moves; draft.base = off; })) return false;
            if (!err.empty() || sp.calls != 1 || sp.owner != slot || sp.first != 5 || draft.current != slot ||
                draft.base != 64 || moves != (n < 64 ? 2 : 0) || draft.fallback != (n < 64 ? slot + 1 : 0) ||
                (n < 64 && (draft.before != before || draft.first != sp.first))) {
                std::fprintf(stderr, "rows=%d slot=%d owner=%d current=%d moves=%d\n", n, slot, sp.owner, draft.current, moves);
                return false;
            }
        }
        for (int slot : {0, 1}) {
            draft.select(slot);
            if (draft.prefix != 11 + slot) {
                std::fprintf(stderr, "rows=%d slot=%d prefix=%d\n", n, slot, draft.prefix);
                return false;
            }
        }
    }
    for (bool hard : {false, true}) {
        Draft draft;
        Prompt sp;
        sp.fail = hard;
        draft.fail = true;
        std::string err;
        int moves = 0;
        if (prompt_draft_kv_write(sp, draft, 1, 0, nullptr, nullptr, 37, 0, err, 64,
                                  [&](int32_t off) { ++moves; draft.base = off; })) return false;
        if (sp.calls != 1 || draft.fallback != (hard ? 0 : 1) || err != (hard ? "batched" : "fallback") ||
            draft.base != 64 || moves != (hard ? 0 : 2) || draft.current != 2) return false;
    }
    return true;
}
}  // namespace

// Model the row address at capture time, not the contents of the position table.
// A window supplies the slot offset in its index; prompt kernels supply only the cell.
int main() {
    if (!check_prompt_writes()) {
        std::fprintf(stderr, "prompt draft K/V dispatch or store round trip failed\n");
        return 1;
    }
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
