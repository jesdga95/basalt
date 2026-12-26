// src/models/mistral5/prompt_mark_test.cpp - host test of a checkpoint inside a prompt read: a stand-in read of passes, chunks and
// windows hands the state at the mark over once, with that position's rows in it, whatever stops or fails around it.
#include "models/mistral5/prompt_mark.hpp"

#include <cstdio>
#include <functional>
#include <vector>

using basalt::models::mistral5::PromptMark;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("prompt_mark_test: FAIL %s\n", what);
    ++fails;
}

constexpr int kChunk = 8, kWindow = 3;

struct Read {
    std::vector<int64_t> taken;   // the positions handed over
    std::vector<int64_t> state;   // and the rows the state then held
    int64_t end = 0;              // the rows that are in
    bool ok = true;
};

// The loop of Session::prefill_chunk over rows that only count: `st` is the running state, `kept` the copy a pass leaves.
Read read(int64_t pos, int n, int64_t wanted, int pass_chunks, bool all_windows, const std::function<bool(int64_t)>& stop = {},
          bool accept = true, int64_t stop_in_pass = -1, bool window_tail = false) {
    Read r;
    PromptMark mark;
    mark.open(pos, n, wanted);
    int64_t st = pos, kept = -1;
    const auto take = [&](int64_t rows) {
        r.taken.push_back(mark.take());
        r.state.push_back(rows);
        return accept;
    };
    r.end = pos;
    for (int t0 = 0; t0 < n;) {
        const int64_t at = pos + t0;
        if (stop && stop(at)) break;
        if (mark.here(at) && !take(st)) { r.ok = false; return r; }
        int rows = 0;
        const bool windows = all_windows || (window_tail && n - t0 < kChunk);
        if (windows) {
            rows = mark.window(at, std::min(kWindow, n - t0));
            st += rows;
        } else {
            rows = std::min(pass_chunks * kChunk, n - t0);
            if (window_tail) rows -= rows % kChunk;
            if (stop_in_pass >= at && stop_in_pass < at + rows) break;   // its rows are not in
            for (int s = 0; s < rows; s += kChunk) {
                const int c = std::min(kChunk, rows - s);
                mark.chunk(at + s, c);
                if (mark.rows > 0) kept = st + mark.rows;
                st += c;
            }
        }
        if (mark.passed(at, rows) && !take(kept)) { r.ok = false; return r; }
        t0 += rows;
        r.end = pos + t0;
    }
    return r;
}
}  // namespace

int main() {
    // every place of the mark: by windows, by passes of one to three chunks, and by those with a short tail in windows
    for (const int64_t pos : {0, 5})
        for (const int n : {1, 7, 8, 9, 40, 41})
            for (int mode = 0; mode < 7; ++mode)
                for (int64_t m = pos - 1; m <= pos + n + 1; ++m) {
                    const Read r = read(pos, n, m, mode > 3 ? mode - 3 : std::max(1, mode), mode == 0, {}, true, -1, mode > 3);
                    const bool inside = m > pos && m < pos + n;
                    check(r.end == pos + n && r.taken.size() == (inside ? 1u : 0u), "handed over once when it lies inside the read, else never");
                    if (inside && r.taken.size() == 1) check(r.taken[0] == m && r.state[0] == m, "with the state after exactly the rows before it");
                }
    // a stop between passes: kept when the pass over the mark is done, never for rows that are not in
    for (int64_t m = 1; m < 48; ++m)
        for (int64_t s = 0; s <= 48; s += 16) {
            const Read r = read(0, 48, m, 2, false, [&](int64_t at) { return at >= s; });
            check(r.end == std::min<int64_t>(s, 48), "a stopped read ends at its last pass");
            check(r.taken.size() == (m < r.end ? 1u : 0u), "a stopped read keeps the mark it ran over, and only that");
            check(r.taken.empty() || r.state[0] == m, "with its own state");
        }
    // a stop inside the pass that holds the mark: its rows are not in, so nothing is handed over
    check(read(0, 48, 20, 2, false, {}, true, 25).taken.empty(), "a stop inside the pass hands nothing over");
    check(read(0, 48, 20, 2, false, {}, true, 40).taken.size() == 1, "a stop in a later pass does not take it back");
    // a callback that fails ends the read there
    const Read bad = read(0, 48, 20, 2, false, {}, false);
    check(!bad.ok && bad.taken.size() == 1 && bad.end == 16, "a callback that fails ends the read and is not called again");
    PromptMark a;
    a.open(0, 48, 20);
    a.chunk(16, 8);
    check(a.rows == 4, "the rows up to the mark");
    a.close();
    check(a.at == -1 && a.rows == 0, "a closed read leaves no mark for the next");
    if (fails == 0) std::printf("prompt_mark_test: ok\n");
    return fails == 0 ? 0 : 1;
}
