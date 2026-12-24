// tests/program/batch_plan_test.cpp - a round's windows over a batch's rows: each slot's rows of the cap by its drafts'
// chances or max-min fair over its own window, and the first-fit groups that run as one batch (CPU).
#include "program/serve/batch_plan.hpp"
#include "program/serve/prompt_window.hpp"
#include "basalt/model/prefill_yield.hpp"
#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
struct TestClock {
    using duration = std::chrono::milliseconds;
    using time_point = std::chrono::time_point<TestClock>;
    inline static time_point time{};
    static time_point now() { return time; }
};

void prompt_windows() {
    using basalt::program::serve::prompt_window_queue;
    struct Slot { bool active, stop; bool swapped = false; };
    std::vector<Slot> slots = {{true, false}, {false, false}};
    std::deque<std::string> commands = {"BSTOP 0", "BSTOP 1"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && !slots[1].stop &&
          commands == std::deque<std::string>{"BSTOP 1"}, "a stop for the slot being admitted stays queued");
    slots[0].stop = false;
    commands = {"BSTOP 1", "PFREE 2"};
    check(prompt_window_queue(commands, slots) && !slots[0].stop && commands.size() == 2,
          "an ended request's stop and PFREE stay queued without holding the running slot's windows");
    slots[0].stop = false;
    commands = {"BGEN 1 4 3,4", "BSTOP 0"};
    check(!prompt_window_queue(commands, slots) && commands.size() == 2 && !slots[0].stop,
          "a later stop cannot overtake an admission");
    commands.pop_front();
    check(prompt_window_queue(commands, slots) && commands.empty() && slots[0].stop,
          "an active slot's stop reaches the batch round before its next window");
    slots[0].stop = false;
    commands = {"TRACE", "BSTOP 0"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && commands == std::deque<std::string>{"TRACE"},
          "a stop queued behind a TRACE reaches the round and the TRACE stays in the queue");
    commands = {"TRACE", "GEN 1 4 hello"};
    check(!prompt_window_queue(commands, slots) && commands == std::deque<std::string>{"TRACE", "GEN 1 4 hello"},
          "the walk ends at the first line that is neither a leading stop nor a TRACE");
    commands.clear();   // an empty queue: only the missing active slot can refuse the window
    slots[0].active = false;
    check(!prompt_window_queue(commands, slots), "no active slot: no window ready");

    using basalt::program::serve::prompt_read_queue;
    slots = {{true, false}, {false, false}};
    commands = {"BSTOP 0", "BGEN 1 4 3,4", "BSTOP 0"};
    check(prompt_read_queue(commands, slots) && slots[0].stop &&
              commands == std::deque<std::string>{"BGEN 1 4 3,4", "BSTOP 0"},
          "during a read a queued admission does not hold the running slot's window, and the stop behind it waits");
    slots[0].active = false;
    check(!prompt_read_queue(commands, slots) && commands.size() == 2, "during a read with no slot running: no window");
    // A swapped-out slot cannot decode until KV room returns; only a pending BSTOP needs a round to cancel it.
    slots = {{true, false, true}, {false, false, false}};
    commands.clear();
    check(!prompt_window_queue(commands, slots) && !prompt_read_queue(commands, slots),
          "swapped-only active slot: no window ready");
    commands = {"BSTOP 0"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && commands.empty(),
          "a stop for a swapped slot wakes one round to cancel it");
    check(prompt_read_queue(commands, slots), "a stopped swapped slot stays ready during a read");
    slots = {{true, false, true}, {true, false, false}};
    commands.clear();
    check(prompt_window_queue(commands, slots) && prompt_read_queue(commands, slots),
          "a runnable slot beside a swapped one still runs windows");

    using basalt::program::serve::prompt_decode_windows;
    using namespace std::chrono_literals;
    int windows = 0;
    const auto next = [&] { ++windows; TestClock::time += 2ms; return true; };
    const auto ready = [] { return true; };
    auto start = TestClock::now();
    TestClock::time += 12ms;
    check(prompt_decode_windows(start, ready, next) && windows == 3, "a twelve-ms chunk gives three two-ms windows");
    start = TestClock::now();
    check(prompt_decode_windows(start, ready, next) && windows == 4, "a short chunk still gives a ready slot one window");
    check(prompt_decode_windows(start, [] { return false; }, next) && windows == 4, "no ready slot takes no window");
    start = TestClock::now();
    TestClock::time += 12ms;
    check(prompt_decode_windows(start, [&] { return windows < 5; }, next) && windows == 5,
          "a slot that stopped during the first window takes no more");
    check(!prompt_decode_windows(start, ready, [] { return false; }), "a failed batch window ends the read");

    using basalt::program::serve::plan_prompt_grid;
    using basalt::program::serve::PromptGridSlice;
    constexpr int kInf = 1 << 30;
    {
        // Ungridded solo slot reads the whole span at once with no external lookahead.
        const PromptGridSlice s = plan_prompt_grid(0, 25000, false, false, 4096, 8192, kInf);
        check(s.grid == 0 && s.end == 25000 && !s.beside && !s.between && s.next_n == 0,
              "ungridded solo read spans the full text with no external lookahead");
    }
    {
        // Alone on a batch slot: uses alone_rows (8192) so a 7148-token prefix is not split, and provides next_n lookahead.
        const PromptGridSlice p0 = plan_prompt_grid(0, 7148, true, false, 4096, 8192, kInf);
        check(p0.grid == 8192 && p0.end == 7148 && !p0.between && p0.next_n == 0,
              "alone wider grid keeps a 7148-token checkpoint prefix in one chunk");
        const PromptGridSlice p1 = plan_prompt_grid(7148, 25000, true, false, 4096, 8192, kInf);
        check(p1.grid == 8192 && p1.end == 8192 && !p1.between && p1.next_n == 8192,
              "alone grid provides full 8192-token lookahead across the next grid boundary");
        const PromptGridSlice p2 = plan_prompt_grid(16384, 25000, true, false, 4096, 8192, kInf);
        check(p2.grid == 8192 && p2.end == 24576 && p2.next_n == 424,
              "alone grid clamps lookahead at text_end on the penultimate chunk");
        const PromptGridSlice p3 = plan_prompt_grid(24576, 25000, true, false, 4096, 8192, kInf);
        check(p3.grid == 8192 && p3.end == 25000 && p3.next_n == 0,
              "alone grid has zero lookahead on the final chunk");
    }
    {
        // Active decoding slot: drops back to window_rows (4096) with between=true and suppresses discarded lookahead.
        const PromptGridSlice b = plan_prompt_grid(8192, 25000, true, true, 4096, 8192, kInf);
        check(b.grid == 4096 && b.end == 12288 && b.between && !b.beside && b.next_n == 0,
              "active batch uses tighter window_rows with between=true and no wasted lookahead");
        const PromptGridSlice w = plan_prompt_grid(8192, 25000, true, true, 4096, 8192, kInf, true);
        check(w.grid == 0 && w.end == 25000 && !w.between && !w.beside && w.next_n == 0,
              "a read shorter than the model's between minimum reads whole beside running slots");
        const PromptGridSlice a = plan_prompt_grid(7148, 25000, true, false, 4096, 8192, kInf, true);
        check(a.grid == 8192 && a.end == 8192, "the between minimum leaves a read with no slot running on its alone grid");
    }
    {
        // A model with a least chunk: a shorter first or last one joins its neighbor, alone only.
        const PromptGridSlice j = plan_prompt_grid(65536, 131072 + 16383, true, false, 8192, 65536, kInf, false, 16384);
        check(j.grid == 65536 && j.end == 131072 + 16383 && j.next_n == 0, "a rest under the least chunk joins the one before it");
        const PromptGridSlice k = plan_prompt_grid(65536, 131072 + 16384, true, false, 8192, 65536, kInf, false, 16384);
        check(k.end == 131072 && k.next_n == 16384, "a rest of the least chunk is read on its own");
        const PromptGridSlice f = plan_prompt_grid(0, 131072 + 100, true, false, 8192, 65536, kInf, false, 16384);
        check(f.end == 65536 && f.next_n == 65536, "a read's earlier chunks stay on the grid");
        const PromptGridSlice h = plan_prompt_grid(65000, 200000, true, false, 8192, 65536, kInf, false, 16384);
        check(h.end == 131072, "a read that starts just before a grid line reads past it");
        const PromptGridSlice o = plan_prompt_grid(65000, 132000, true, false, 8192, 65536, kInf, false, 16384);
        check(o.end == 132000, "a short first and a short last chunk join the same one");
        const PromptGridSlice b = plan_prompt_grid(8192, 16384 + 100, true, true, 8192, 65536, kInf, false, 16384);
        check(b.end == 16384 && b.between, "the least chunk leaves a read beside running slots on its grid");
    }
    {
        // Peer between-chunks model (window_rows=4096, alone_rows=0): chunks only when another slot decodes and span >= 2*4096.
        const PromptGridSlice bp = plan_prompt_grid(0, 20000, true, true, 4096, 0, kInf, false);
        check(bp.grid == 4096 && bp.end == 4096 && bp.between && !bp.beside && bp.next_n == 0,
              "peer between-chunks slices active reads on 4096-token boundaries");
        const PromptGridSlice bs_short = plan_prompt_grid(0, 7000, true, true, 4096, 0, kInf, true);
        check(bs_short.grid == 0 && bs_short.end == 7000 && !bs_short.between && !bs_short.beside,
              "peer between-chunks keeps reads under 2*4096 in one part");
        const PromptGridSlice solo = plan_prompt_grid(0, 20000, true, false, 4096, 0, kInf, false);
        check(solo.grid == 0 && solo.end == 20000 && !solo.between && !solo.beside,
              "peer between-chunks with alone_rows=0 reads whole when no other slot decodes");
    }
    {
        // Models that read beside windows keep beside=true and window_rows without lookahead.
        const PromptGridSlice bs = plan_prompt_grid(0, 25000, true, true, 4096, 4096, 64);
        check(bs.grid == 4096 && bs.end == 4096 && bs.beside && !bs.between && bs.next_n == 0,
              "beside-capable model stays on window_rows with beside=true");
    }
}

void tail_window() {
    using basalt::program::serve::tail_in_first_window;
    // turn checkpoint at 5 in a prompt of 10 tokens: the tail 5..9 is 5 rows
    check(tail_in_first_window(5, 5, 9, 10, 5), "tail: tail of exactly rows accepted");
    check(!tail_in_first_window(5, 5, 9, 10, 4), "tail: rows+1 rejected");
    check(tail_in_first_window(5, 5, 6, 7, 2), "tail: two-row tail accepted at rows 2");
    check(!tail_in_first_window(5, 5, 8, 10, 8), "tail: a tail not ending at n-1 rejected");
    check(!tail_in_first_window(0, 0, 9, 10, 10), "tail: turn_at 0 rejected");
    check(!tail_in_first_window(-1, -1, 9, 10, 10), "tail: turn_at -1 rejected");
    check(!tail_in_first_window(4, 5, 9, 10, 8), "tail: at != turn_at rejected");
    check(!tail_in_first_window(8, 8, 9, 10, 1), "tail: rows 1 rejected");

    using basalt::program::serve::window_counter;
    bool counters = true;
    for (const uint64_t d : {uint64_t(0), uint64_t(7)})
        for (const int e0 : {0, 4, 15}) counters = counters && window_counter(d, e0) + (uint64_t) e0 == d;
    check(counters, "a folded row's counter plus its forced rows is the draw index");

    // a prompt of 12 tokens, its tail from 5 folded into one window: the last row sees what plain decode of the last token sees
    const int32_t prompt[12] = {3, 9, 4, 9, 7, 1, 9, 4, 2, 8, 6, 9};
    const int n = 12, at = 5, T = n - at, h = 6;
    int32_t folded[T * h], plain[h];
    basalt::kernels::penalty_rows(prompt, at, prompt + at, T, h, folded);
    basalt::kernels::penalty_rows(prompt, n - 1, prompt + n - 1, 1, h, plain);
    bool same = true;
    for (int j = 0; j < h; ++j) same = same && folded[(T - 1) * h + j] == plain[j];
    check(same, "the folded tail's last row counts the history plain decode counts for the last prompt token");
}

void prompt_yield() {
    using basalt::program::serve::prompt_yield_queue;
    std::deque<std::string> commands = {"PMATCH 9", "BSTOP 2", "BYIELD 3", "QUIT"};
    check(!prompt_yield_queue(commands, 1) && commands == std::deque<std::string>{"PMATCH 9", "BSTOP 2", "QUIT"},
          "a stale yield cannot park another slot and leaves control commands ordered");
    commands = {"PMATCH 9", "BYIELD 1", "BSTOP 2"};
    check(prompt_yield_queue(commands, 1) && commands == std::deque<std::string>{"PMATCH 9", "BSTOP 2"},
          "a read finds its own yield behind pending commands without consuming them");
    check(!prompt_yield_queue(commands, 1), "one yield request parks a read once");

    using basalt::program::serve::admission_can_yield;
    using basalt::program::serve::admission_gridded;
    check(admission_gridded(false, 0, 4, true, 1), "a lone batch admission in slot 0 reads on the canonical grid");
    check(admission_gridded(false, 2, 4, true, 1), "a lone batch admission in a secondary slot reads on the canonical grid");
    check(!admission_gridded(false, 0, 1, true, 1), "a one-slot server has no other slot to yield to and does not grid");
    check(!admission_gridded(false, 0, 0, false, 1), "a non-batched run with no slots does not grid");
    check(!admission_gridded(false, 0, 4, true, 0), "a lone admission with prompt cache off cannot yield and does not grid");
    check(admission_gridded(true, 0, 4, true, 0), "an admission beside running slots still grids with prompt cache off");
    check(!admission_gridded(false, -1, 4, true, 1), "a solo GEN/SGEN read is not gridded when no batch is active");
    check(!admission_gridded(true, 0, 4, false, 1), "an already active slot does not grid");
    check(admission_can_yield(0, 4, false, 1), "a batch admission in slot 0 can yield to BYIELD 0");
    check(admission_can_yield(3, 4, false, 1), "a batch admission in a secondary slot can yield");
    check(!admission_can_yield(0, 1, false, 1), "a one-slot server cannot yield to another slot");
    check(!admission_can_yield(-1, 4, false, 1), "a non-admission request cannot yield through yield_admission");
    check(!admission_can_yield(4, 4, false, 1), "an out-of-range slot cannot yield");
    check(!admission_can_yield(0, 4, true, 1), "a perplexity run never yields");
    check(!admission_can_yield(0, 4, false, 0), "a run with prompt cache off does not yield a partial read it cannot resume");

    using basalt::program::serve::prompt_first_windows;
    struct Slot { bool active; int produced; int max_new; bool stop = false; bool swapped = false; };
    std::vector<Slot> slots = {{false, 0, 20}, {true, 0, 64}, {true, 3, 64}};
    int windows = 0;
    const auto ready = [] { return true; };
    const auto next = [&] { if (++windows > 1) ++slots[1].produced; return true; };
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && windows == 17 && slots[1].produced == 16 && slots[2].produced == 3,
          "a deferred prompt gets a bounded turn without selecting an existing decoder");
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && windows == 17,
          "an already decoding slot needs no extra windows before a resumed read");
    slots[1].produced = 0;
    check(!prompt_first_windows(slots, [] { return false; }, ready, [] { return false; }),
          "a failed first window cannot resume the prompt");
    check(prompt_first_windows(slots, [] { return true; }, ready, next) && windows == 17,
          "a cancellation takes priority over a deferred first window");
    slots[1].max_new = 3;
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && slots[1].produced == 3 && windows == 20,
          "the first turn never asks a request to decode past its token limit");
    slots[1].produced = 1;
    check(prompt_first_windows(slots, [] { return false; }, ready, next) && slots[1].produced == 3 && windows == 22,
          "an admission's first raw token does not exhaust its initial turn");
    slots[1].produced = 0;
    slots[1].max_new = 64;
    windows = 0;
    check(prompt_first_windows(slots, [] { return false; }, ready, [&] { ++windows; ++slots[2].produced; return true; }) && windows == 64,
          "a KV-stalled admitted slot cannot monopolize control while an older decoder advances");
    commands = {"BSTOP 1"};
    windows = 0;
    check(prompt_first_windows(slots, [] { return false; }, [&] { return basalt::program::serve::prompt_window_queue(commands, slots); },
                               [&] { ++windows; slots[1].active = !slots[1].stop; return true; }) && windows == 1 && commands.empty(),
          "a queued stop ends the admitted slot before the parked read resumes");
    slots[1].active = true;
    commands = {"PMATCH 9", "BSTOP 1"};
    windows = 0;
    check(prompt_first_windows(slots, [] { return false; }, [&] { return basalt::program::serve::prompt_window_queue(commands, slots); },
                               [&] { ++windows; return true; }) && windows == 0 && commands.size() == 2,
          "pending control commands retain their place before extra first windows");

    using basalt::program::serve::prompt_first_windows_before_read;
    constexpr int kNoBeside = (std::numeric_limits<int>::max)();
    check(prompt_first_windows_before_read(true, 16384, 8192, 16384, kNoBeside),
          "a multi-chunk between-rounds read gives newly admitted slots their first turn");
    check(!prompt_first_windows_before_read(true, 16383, 8192, 16384, kNoBeside),
          "a short one-part read keeps immediate batch admission");
    check(!prompt_first_windows_before_read(false, 100000, 8192, 16384, kNoBeside),
          "with no running sibling, no first turn is taken");
    check(!prompt_first_windows_before_read(true, 100000, 0, 16384, kNoBeside),
          "a model without between-rounds chunking does not take a fresh first turn");
    check(!prompt_first_windows_before_read(true, 100000, 4096, 0, 64),
          "a beside-decode model already overlaps chunk 1 and skips the fresh first turn");
    check(prompt_first_windows_before_read(true, 8192, 8192, 0, kNoBeside),
          "without a between_min_rows override, window_rows is the floor");

    using basalt::model::prefill_chunk_rows;
    bool same = true;
    for (int n : {65, 4097, 8193, 108691}) {
        for (int cap : {4096, 8192}) {
            const int rows = prefill_chunk_rows(n, cap);
            std::vector<int> original, resumed;
            for (int at = 0; at < n; at += rows) original.push_back(std::min(at + rows, n));
            for (int pause = 1; pause < (int) original.size(); ++pause) {
                resumed.assign(original.begin(), original.begin() + pause);
                const int start = original[(size_t) pause - 1];
                const int next = prefill_chunk_rows(n - start, cap, rows);
                for (int at = start; at < n; at += next) resumed.push_back(std::min(at + next, n));
                same = same && original == resumed;
            }
        }
    }
    check(same, "resuming every chunk of uneven prompt parts preserves every original boundary without rereading rows");
    check(prefill_chunk_rows(22035, 4096, 7346) == 3673,
          "a wide read resuming in prompt windows partitions its remainder to fit them");
}

using Groups = std::vector<std::vector<size_t>>;

// every window in exactly one group, and no group over the cap
bool sound(const std::vector<int>& rows, const Groups& g, int cap) {
    std::vector<int> seen(rows.size(), 0);
    for (const auto& group : g) {
        int n = 0;
        for (const size_t i : group) {
            ++seen[i];
            n += rows[i];
        }
        if (group.empty() || n > cap) return false;
    }
    for (const int s : seen)
        if (s != 1) return false;
    return true;
}
}  // namespace

int run_batch_plan_test() {
    prompt_windows();
    prompt_yield();
    tail_window();
    using basalt::program::serve::batch_groups;
    using basalt::program::serve::batch_fair_shares;
    using basalt::program::serve::batch_shares;
    using basalt::program::serve::drafts_ahead;
    using Joint = std::vector<std::vector<double>>;
    using Rows = std::vector<int>;

    check(drafts_ahead(1, 0) == 0 && drafts_ahead(1, 1) == 0 && drafts_ahead(4, 1) == 0,
          "drafts_ahead returns 0 when max_window <= 1 without clamp UB");
    check(drafts_ahead(1, 2) == 1 && drafts_ahead(1, 8) == 2 && drafts_ahead(5, 8) == 5 && drafts_ahead(10, 8) == 7,
          "drafts_ahead clamps to [max(T, 2), most - 1]");

    check(batch_shares({{0.9, 0.8, 0.7}}, 8) == Rows{8}, "one slot: its drafts' rows, then the rest of the cap");
    check(batch_shares({{0.9, 0.8, 0.7}, {0.3, 0.1}}, 8) == Rows{5, 3},
          "the likelier drafts take the rows first, then the leftover rows go round the slots");
    check(batch_shares({{0.9, 0.2}, {0.5, 0.4, 0.3}}, 5) == Rows{2, 3}, "each row to the slot whose next draft is likeliest kept");
    check(batch_shares({{}, {}}, 8) == Rows{4, 4}, "without drafts the rows go round in turn");
    check(batch_shares({{0.5}, {0.5}}, 3) == Rows{2, 1}, "a tie goes to the earlier slot");
    bool whole = true;
    for (int n = 1; n <= 16; ++n) {
        Joint j((size_t) n);
        for (int i = 0; i < n; ++i) j[(size_t) i] = {0.9 / (i + 1), 0.5 / (i + 1)};
        int sum = 0;
        for (const int r : batch_shares(j, 16)) sum += r;
        whole = whole && sum == 16;
    }
    check(whole, "with no more slots than rows the shares add up to the cap, so one pass serves all");
    check(batch_shares(Joint(20), 16) == Rows(20, 16), "more slots than rows: each may take the cap");

    using basalt::program::serve::batch_confident_shares;
    check(batch_confident_shares({{0.9, 0.8, 0.7, 0.6, 0.5}, {0.4, 0.2, 0.1}}, 2, 16) == Rows{5, 3},
          "drafts while all of them stay above half, at least two, at most four");
    check(batch_confident_shares({{0.9, 0.8, 0.3}, {0.9, 0.8, 0.3}}, 8, 16) == Rows{4, 4},
          "a quarter of the slots busy: the bar falls to an eighth");
    check(batch_confident_shares({{0.9}, {}}, 2, 16) == Rows{2, 1}, "no more drafts than the slot has");
    check(batch_confident_shares({{0.9, 0.8, 0.7, 0.6}, {0.9, 0.8, 0.65, 0.55}}, 2, 8) == Rows{4, 4},
          "past the cap the least likely drafts beyond the first two come off first");
    check(batch_confident_shares({{0.9, 0.8, 0.7}, {0.9, 0.8, 0.7}, {0.9, 0.8, 0.7}}, 3, 7) == Rows{3, 2, 2},
          "then a row at a time from the slot with most, the later slot first");
    check(batch_confident_shares(Joint(20), 20, 16) == Rows(20, 16), "more slots than rows: each may take the cap");

    check(batch_fair_shares({3}, 8) == Rows{3}, "one slot keeps its window");
    check(batch_fair_shares({3, 5}, 8) == Rows{3, 5}, "windows that fit together keep their rows");
    check(batch_fair_shares({3, 7}, 8) == Rows{3, 5}, "the window wanting less is served in full, the other takes the rest");
    check(batch_fair_shares({8, 8}, 8) == Rows{4, 4}, "equal wants split evenly");
    check(batch_fair_shares({8, 8, 8}, 8) == Rows{3, 3, 2}, "a remainder row goes to the earlier slot");
    using basalt::program::serve::full_window_rows;
    check(full_window_rows(8, 1) == 8 && full_window_rows(8, 2) == 4, "a slot or two split the rows evenly");
    check(full_window_rows(8, 3) == 3, "every slot drafts: the remainder rows go to slots (3, 3, 2 after fair shares)");
    check(full_window_rows(8, 4) == 2 && full_window_rows(12, 6) == 2, "an even split keeps its rows");
    check(full_window_rows(8, 5) == 1 && full_window_rows(8, 7) == 1 && full_window_rows(12, 7) == 1,
          "one row a slot stays one row: no round where only some slots draft");
    check(full_window_rows(12, 5) == 3 && batch_fair_shares({3, 3, 3, 3, 3}, 12) == Rows{3, 3, 2, 2, 2},
          "12 rows over 5 slots: 3, 3, 2, 2, 2");
    check(full_window_rows(0, 3) == 1 && full_window_rows(8, 0) == 8, "no rows or no slots: one row at least");
    using basalt::program::serve::pipeline_job_cap;
    using basalt::program::serve::pipeline_share_slots;
    check(pipeline_job_cap(8, 2, 4, true) == 8 && pipeline_job_cap(8, 1, 2, true) == 8,
          "a full draft job takes the whole batch's rows, whatever the round's slots");
    check(pipeline_job_cap(64, 2, 4, false) == 32 && pipeline_job_cap(64, 1, 3, false) == 22,
          "a job of other models takes its share of the rows over the round's slots");
    check(pipeline_share_slots(2, 4, true) == 2 && pipeline_share_slots(2, 4, false) == 4,
          "a full draft job shares its rows over its own slots, others over the round's");
    check(batch_fair_shares({1, 8, 2, 8}, 8) == Rows{1, 3, 2, 2}, "small windows in full, the rest split what is left");
    bool filled = true, fair = true;
    for (int n = 1; n <= 16; ++n) {
        Rows want((size_t) n);
        for (int i = 0; i < n; ++i) want[(size_t) i] = 1 + (i * 7) % 16;
        const Rows r = batch_fair_shares(want, 16);
        int sum = 0, wsum = 0, lo = 99, hi = 0;
        for (int i = 0; i < n; ++i) {
            sum += r[(size_t) i];
            wsum += want[(size_t) i];
            if (r[(size_t) i] < want[(size_t) i]) lo = std::min(lo, r[(size_t) i]);
            hi = std::max(hi, r[(size_t) i]);
            fair = fair && r[(size_t) i] >= 1 && r[(size_t) i] <= want[(size_t) i];
        }
        filled = filled && sum == std::min(16, wsum);
        fair = fair && (lo == 99 || hi <= lo + 1);   // a window held short is within a row of the largest share
    }
    check(filled, "with no more slots than rows the shares fill the pass or every window, so one pass serves all");
    check(fair, "every share is 1 to the window's rows, a held window within a row of the largest share");
    check(batch_fair_shares(Rows(20, 3), 16) == Rows(20, 16), "more slots than rows: each may take the cap");

    check(batch_groups({8, 8}, 16) == Groups{{0, 1}}, "two halves run as one batch");
    {
        Groups g{{0, 1, 2}, {3}, {4, 5}};
        basalt::program::serve::part_adapted_groups(g, {false, true, false, true, true, true});
        check(g == Groups{{0, 2}, {1}, {3}, {4, 5}}, "the base model's windows and adapters' never share a group");
        Groups base{{0, 1}, {2}};
        basalt::program::serve::part_adapted_groups(base, {false, false, false});
        check(base == Groups{{0, 1}, {2}}, "without an adapter the groups stay as they are");
    }
    check(batch_groups({6, 5, 5}, 16) == Groups{{0, 1, 2}}, "three shares run as one batch");
    check(batch_groups({16, 16}, 16) == Groups{{0}, {1}}, "two full windows run one after the other");
    check(batch_groups({10, 8, 6}, 16) == Groups{{0, 2}, {1}}, "first fit: a later window fills the first group");
    check(batch_groups({1, 16, 1}, 16) == Groups{{0, 2}, {1}}, "first fit skips a window that does not fit");
    check(batch_groups({}, 16).empty(), "no windows, no groups");
    {
        // More than kWindowSegsMax windows with room in `cap` must split so no group exceeds kWindowSegsMax segments.
        const size_t kMax = (size_t) basalt::kernels::kWindowSegsMax;
        const Rows many(kMax + 4, 1);
        const int cap = (int) (kMax + 16);
        const Groups g = batch_groups(many, cap);
        const bool seg_ok = sound(many, g, cap) && g.size() == 2 && g[0].size() == kMax && g[1].size() == 4;
        check(seg_ok, "batch_groups caps segments per group at kWindowSegsMax");
        const Rows custom(20, 1);
        const Groups gc = batch_groups(custom, 32, 16);
        const bool custom_ok = sound(custom, gc, 32) && gc.size() == 2 && gc[0].size() == 16 && gc[1].size() == 4;
        check(custom_ok, "batch_groups honors an explicit max_segs cap");
    }
    {
        // Oversized windows (rows[i] > cap) run alone rather than being dropped or producing empty groups.
        const Rows big = {20, 4, 20, 4};
        const Groups g = batch_groups(big, 16);
        check(g == Groups({{0}, {1, 3}, {2}}), "oversized windows run alone and are never dropped");
    }

    bool all = true;
    for (int cap : {4, 9, 16})
        for (int a = 1; a <= cap; ++a)
            for (int b = 1; b <= cap; ++b)
                for (int c = 1; c <= cap; ++c) {
                    const std::vector<int> rows = {a, b, c};
                    all = all && sound(rows, batch_groups(rows, cap), cap);
                }
    check(all, "every window lands in exactly one group within the cap");

    {
        using basalt::program::serve::split_pipeline_groups;
        check(split_pipeline_groups({}, 8).empty(), "split_pipeline_groups: empty");
        check(split_pipeline_groups({4}, 8) == Groups{{0}}, "split_pipeline_groups: single window stays single");
        check(split_pipeline_groups({4, 4}, 8) == Groups{{0}, {1}}, "split_pipeline_groups: 2 windows split into 2 microbatches");
        check(split_pipeline_groups({4, 4, 4, 4}, 8) == Groups{{0, 2}, {1, 3}},
              "split_pipeline_groups: 4 equal windows balance 2+2 in slot order");
        check(split_pipeline_groups({4, 1, 4, 1}, 8) == Groups{{0, 1}, {2, 3}},
              "split_pipeline_groups: uneven windows balance row sums (5 vs 5)");
        const Groups g3 = split_pipeline_groups({3, 2, 2}, 8);
        check(sound({3, 2, 2}, g3, 8) && g3.size() == 2 && g3 == Groups({{0}, {1, 2}}),
              "split_pipeline_groups: 3 windows balance (3 vs 4)");
        // Overflow beyond 2 groups falls back cleanly to batch_groups without dropping any slot
        const Rows ov = {6, 6, 6};
        check(sound(ov, split_pipeline_groups(ov, 8), 8) && split_pipeline_groups(ov, 8).size() == 3,
              "split_pipeline_groups: overflow falls back to batch_groups");
        bool pipe_all = true;
        for (int cap : {4, 8, 16})
            for (int a = 1; a <= cap; ++a)
                for (int b = 1; b <= cap; ++b)
                    for (int c = 1; c <= cap; ++c) {
                        const Rows r = {a, b, c};
                        const Groups g = split_pipeline_groups(r, cap);
                        pipe_all = pipe_all && sound(r, g, cap);
                        for (const auto& grp : g)
                            pipe_all = pipe_all && std::is_sorted(grp.begin(), grp.end());
                    }
        check(pipe_all, "split_pipeline_groups: sound and slot-ordered across all 3-window cases");
        // Half-batch planning in a 2-stage pipeline keeps full-round confidence threshold via active_slots
        const std::vector<std::vector<double>> half = {{0.8, 0.7, 0.35, 0.2}, {0.8, 0.7, 0.35, 0.2}};
        check(batch_confident_shares(half, 4, 8, 4) == Rows({3, 3}),
              "batch_confident_shares: active_slots preserves full-round theta (0.50 vs 0.25)");
    }

    {   // GroupPolicy: the groups a round takes follow what the rounds measured
        const auto sim = [](basalt::program::serve::GroupPolicy& pol, const std::function<double(int)>& per_row, int slots, int rounds) {
            int64_t split_rounds = 0;
            double time = 0.0;
            const Rows rows(slots, 2);
            for (int i = 0; i < rounds; ++i) {
                const Groups g = pol.groups(rows, 64, 8);
                split_rounds += g.size() > 1;
                double ms = 0.0;
                int total = 0;
                for (const auto& grp : g) {
                    int r = 0;
                    for (const size_t k : grp) r += rows[k];
                    ms += per_row(r) * r;
                    total += r;
                }
                time += ms;
                pol.observe_round(total, ms);
            }
            return std::make_pair(split_rounds, time / rounds);
        };
        // a window that is cheaper a row when wider (a resident model): one group stays, a split is only tried now and then
        basalt::program::serve::GroupPolicy wide;
        const auto w = sim(wide, [](int r) { return 4.0 - 0.02 * r; }, 8, 960);
        check(w.first <= 960 / 8, "GroupPolicy: a model whose wide window is cheapest keeps one group (tries only)");
        // a window whose cost a row jumps past 12 rows: the round splits once the groups are measured
        basalt::program::serve::GroupPolicy bend;
        const auto b = sim(bend, [](int r) { return r <= 12 ? 2.7 : 4.3; }, 8, 960);
        check(b.first > 960 / 2 && b.second < 16 * 4.3 * 0.9, "GroupPolicy: a window that is dearer a row past a bend splits into groups below it");
        // the costs change with the state: the policy follows
        basalt::program::serve::GroupPolicy drift;
        sim(drift, [](int r) { return r <= 12 ? 2.7 : 4.3; }, 8, 480);
        const auto d = sim(drift, [](int r) { return r <= 12 ? 5.0 : 3.0; }, 8, 960);
        check(d.first < 960 / 2, "GroupPolicy: after the narrow groups turn dear it goes back to one group");
        // one group's mean is from a past state (a window it was dear in) while the split still pays: the retries reach it again
        basalt::program::serve::GroupPolicy stale;
        sim(stale, [](int r) { return r <= 12 ? 2.7 : 4.3; }, 8, 480);
        const auto sl = sim(stale, [](int r) { return r <= 12 ? 3.0 : 2.0; }, 8, 960);
        check(sl.first < 960 / 2, "GroupPolicy: a number the retries skipped over is measured again and one group comes back");
        // a retry that leaves the number it tried clearly behind waits longer before the next: few retries over a long run
        basalt::program::serve::GroupPolicy settled;
        const auto st = sim(settled, [](int r) { return 4.0 - 0.05 * r; }, 8, 2400);
        check(st.first <= 2400 / 24 / 4, "GroupPolicy: retries of a number clearly behind back off");
        // a run's ramp (its slots joining) measures one group dear in the classes it passes through, which its steady rounds do
        // not share: the steady class keeps its own means, and the run's steady rounds take one group
        basalt::program::serve::GroupPolicy ramp;
        const auto rate = [](int total, int groups) {
            if (total < 192) return groups == 1 ? 3.1 : groups == 2 ? 4.1 : 3.8;   // narrow rounds: one group dear
            return groups == 1 ? 5.0 : groups == 2 ? 4.1 : 3.8;
        };
        int64_t steady_split = 0;
        for (int run = 0; run < 3; ++run) {
            for (int i = 0; i < 700; ++i) {   // ramp of 100 rounds, then steady
                const int total = i < 100 ? 60 + i * 2 : 240;
                const Rows rows(30, std::max(2, total / 30));
                const Groups g = ramp.groups(rows, 512, 64);
                int rr = 0;
                for (const int x : rows) rr += x;
                ramp.observe_round(rr, (double) rr / rate(rr, (int) g.size()));
                if (run > 0 && i >= 300) steady_split += g.size() > 1;
            }
        }
        check(steady_split < 2 * 400 / 8, "GroupPolicy: a run's ramp does not keep its steady rounds in a split");
        // every window is in exactly one group within the cap
        basalt::program::serve::GroupPolicy any;
        bool all_sound = true;
        for (int i = 0; i < 200; ++i) {
            const Rows r = {3, 5, 2, 7, 1, 4};
            const Groups g = any.groups(r, 8, 8);
            all_sound = all_sound && sound(r, g, 8);
            any.observe_round(22, 3.0 * 22);
        }
        check(all_sound, "GroupPolicy: every window is in exactly one group within the cap");
        // switching from a stale probe on class 0 to an uncalibrated class 1 clears stale probe state
        basalt::program::serve::GroupPolicy stale_leak;
        for (int i = 0; i < 168; ++i) {
            const Groups g = stale_leak.groups({2, 2}, 64, 8);
            stale_leak.observe_round(4, g.size() == 1 ? 4.0 : 2.0);
        }
        stale_leak.groups({4, 4}, 64, 8);
        stale_leak.observe_round(8, 1.0);
        check(stale_leak.describe().find("[1: 8.00 ") != std::string::npos,
              "GroupPolicy: stale probe from another class does not corrupt uncalibrated class mean");
        int single = 0;
        for (int i = 0; i < 160; ++i) {
            const Groups g = stale_leak.groups({4, 4}, 64, 8);
            single += g.size() == 1;
            stale_leak.observe_round(8, g.size() == 1 ? 1.0 : 8.0 / 7.0);
        }
        check(single > 120, "GroupPolicy: uncalibrated class keeps faster single group after stale probe switch");
    }

    {   // SpecPolicy: the slots draft while drafted rounds give more tokens a ms, and stop where one row a slot gives more
        const auto sim = [](basalt::program::serve::SpecPolicy& pol, double on, double off, int slots, int rounds) {
            int drafted = 0;
            for (int i = 0; i < rounds; ++i) {
                const bool d = pol.draft(slots);
                drafted += d;
                pol.observe(100, 100.0 / (d ? on : off));
            }
            return drafted;
        };
        basalt::program::serve::SpecPolicy pays;
        check(sim(pays, 0.40, 0.30, 4, 640) > 640 * 3 / 4, "SpecPolicy: drafts stay where they pay");
        basalt::program::serve::SpecPolicy costs;
        check(sim(costs, 0.28, 0.35, 8, 640) < 640 / 4, "SpecPolicy: one row a slot where drafts cost more than they return");
        basalt::program::serve::SpecPolicy lone;
        check(sim(lone, 0.1, 0.9, 1, 64) == 64, "SpecPolicy: a lone slot always drafts");
        basalt::program::serve::SpecPolicy drift;
        sim(drift, 0.28, 0.35, 8, 320);
        check(sim(drift, 0.45, 0.30, 8, 1280) > 1280 / 2, "SpecPolicy: the drafts come back once they pay again");
        basalt::program::serve::SpecPolicy settled;
        check(sim(settled, 0.28, 0.35, 8, 2560) < 2560 / 16 / 2, "SpecPolicy: retries of an arm clearly behind back off");
        basalt::program::serve::SpecPolicy drop;
        bool retried = false;
        for (int i = 0; i < 640 && !retried; ++i) {
            const bool d = drop.draft(4);
            drop.observe(100, 100.0 / (d ? 0.28 : 0.35));
            retried = i >= 80 && d;
        }
        drop.draft(4);
        drop.observe(100, 100.0 / 0.28);
        drop.draft(1);
        check(retried && !drop.draft(4), "SpecPolicy: lone slot during a retry closes it cleanly");
        // RoundArms classes each slot count of 2..15 on its own, so two, three and four slot rounds do not share means
        check(basalt::program::serve::RoundArms::slot_class(2) != basalt::program::serve::RoundArms::slot_class(4) &&
                  basalt::program::serve::RoundArms::slot_class(4) != basalt::program::serve::RoundArms::slot_class(8),
              "SpecPolicy: slot counts 2, 4 and 8 each keep their own round measurements");
        bool each_own = true;
        for (int s = 2; s <= 15; ++s)
            each_own = each_own &&
                       basalt::program::serve::RoundArms::slot_class(s) == s - 2 &&
                       basalt::program::serve::RoundArms::slot_class(s) != basalt::program::serve::RoundArms::slot_class(s + 1);
        check(each_own, "SpecPolicy: every slot count from 2 to 15 has its own round class");
        check(basalt::program::serve::RoundArms::slot_class(16) == basalt::program::serve::GroupPolicy::kClasses - 1 &&
                  basalt::program::serve::RoundArms::slot_class(64) == basalt::program::serve::RoundArms::slot_class(16),
              "SpecPolicy: slot counts of 16 and more share the last round class");
        // A measurement taken at four slots does not decide a three-slot round: the two widths keep separate means
        basalt::program::serve::SpecPolicy widths;
        sim(widths, 0.28, 0.35, 4, 640);
        int drafted3 = 0;
        for (int i = 0; i < 4; ++i) {
            const bool d = widths.draft(3);
            drafted3 += d;
            widths.observe(100, 100.0 / (d ? 0.28 : 0.35));
        }
        check(drafted3 == 4, "SpecPolicy: four-slot measurements do not turn off drafting at three slots");
        // A near tie (plain only 3% faster) keeps drafting: plain must clearly beat drafting before the switch takes it off
        basalt::program::serve::SpecPolicy tie;
        check(sim(tie, 0.29, 0.30, 4, 640) > 640 * 3 / 4,
              "SpecPolicy: a near tie keeps drafting instead of flapping off from noise");
        // A near tie whose retried arm is only marginally ahead (inside the plain margin) must not keep spending
        // four-round retry probes every 32 runs: the probe wait backs off like a clear loss instead of flipping back
        basalt::program::serve::SpecPolicy near_retry;
        int plain_probe_rounds = 0;
        for (int i = 0; i < 4000; ++i) {
            const bool d = near_retry.draft(4);
            if (!d) ++plain_probe_rounds;
            near_retry.observe(100, 100.0 / (d ? 0.34 : 0.35));   // plain 2.9% faster: inside the 4% margin
        }
        check(plain_probe_rounds < 80, "SpecPolicy: near-tie retry probes back off instead of flipping every 32 runs");
        // Per-round overhead is part of the measured rate: plain rounds that win 11% inside the round lose once the
        // fixed overhead every round pays is counted, since plain needs more rounds for the same tokens
        basalt::program::serve::SpecPolicy overhead;
        int drafted_overhead = 0;
        for (int i = 0; i < 640; ++i) {
            const bool d = overhead.draft(8);
            drafted_overhead += d;
            overhead.observe(d ? 3 : 1, d ? 9.0 : 2.7, 1.2, 0, 0);
        }
        check(drafted_overhead > 640 * 3 / 4,
              "SpecPolicy: per-round overhead keeps drafting when plain only wins inside the round");
        // Overhead is counted once: passing it separately gives the same policy as folding it into the round time
        basalt::program::serve::SpecPolicy separate_overhead, folded_overhead;
        bool overhead_same = true;
        for (int i = 0; i < 64; ++i) {
            const bool d1 = separate_overhead.draft(8);
            const bool d2 = folded_overhead.draft(8);
            overhead_same = overhead_same && d1 == d2;
            separate_overhead.observe(100, 10.0, 2.0, 3, 2);
            folded_overhead.observe(100, 12.0, 3, 2);
        }
        check(overhead_same && separate_overhead.describe() == folded_overhead.describe(),
              "SpecPolicy: round overhead is counted once and equals folding it into round ms");
        // Alternating slot widths keep their own arm decisions and observations across class transitions
        basalt::program::serve::SpecPolicy alternating;
        int drafted4 = 0, drafted8 = 0;
        for (int block = 0; block < 8; ++block) {
            for (int i = 0; i < 64; ++i) {
                const bool d = alternating.draft(8);
                drafted8 += d;
                alternating.observe(100, 100.0 / (d ? 0.28 : 0.35));
            }
            for (int i = 0; i < 64; ++i) {
                const bool d = alternating.draft(4);
                drafted4 += d;
                alternating.observe(100, 100.0 / (d ? 0.40 : 0.30));
            }
        }
        const std::string alt = alternating.describe();
        check(drafted4 > 400 && drafted8 < 180 && alt.find(" [2: ") != std::string::npos &&
                  alt.find(" [6: ") != std::string::npos,
              "SpecPolicy: alternating slot widths keep their own measurements and decisions");
        // A retry run is judged on its fresh mean: an arm that recovers during a retry is not locked out by its stale one
        basalt::program::serve::SpecPolicy recover;
        int drafted_after = 0;
        for (int i = 0; i < 700; ++i) {
            const bool d = recover.draft(4);
            const double drafted_rate = i < 124 ? 0.28 : 0.44;   // the retried arm recovers from round 124 on
            recover.observe(100, 100.0 / (d ? drafted_rate : 0.35));
            if (i >= 129 && d) ++drafted_after;
        }
        check(drafted_after > 400, "SpecPolicy: a retry run replaces the arm's stale mean so a recovered arm wins");
    }

    {   // adaptive_draft_round: adaptive models follow SpecPolicy on decode rounds, fixed models keep drafting every round
        using basalt::program::serve::SpecPolicy;
        using basalt::program::serve::adaptive_draft_round;
        check(adaptive_draft_round(false, true, false, false),
              "adaptive drafting: an adaptive model's decode round follows SpecPolicy");
        check(!adaptive_draft_round(false, false, false, false),
              "adaptive drafting: a fixed model keeps drafting every round");
        check(!adaptive_draft_round(false, true, true, false),
              "adaptive drafting: --reproducible keeps the fixed round rule");
        check(!adaptive_draft_round(false, true, false, true),
              "adaptive drafting: a prompt-reading round does not switch drafts");
        check(adaptive_draft_round(true, false, false, true),
              "adaptive drafting: measured bandits keep their policy on reading rounds");
        // Eight slots where plain rounds run faster: the adaptive switch turns drafting off and keeps it off.
        SpecPolicy pol;
        int drafted = 0;
        for (int i = 0; i < 640; ++i) {
            const bool spec =
                !adaptive_draft_round(false, true, false, false) || pol.draft(8);
            drafted += spec;
            pol.observe(100, 100.0 / (spec ? 0.28 : 0.35));
        }
        check(drafted < 640 / 4, "adaptive drafting: an adaptive model stops drafting at eight slots where plain rounds win");
    }

    {   // SpecPolicy diagnostics: per-class round/window/draft counters and retry cost accounting
        using basalt::program::serve::SpecPolicy;
        SpecPolicy fresh;
        check(!fresh.used(), "SpecPolicy diagnostics: unused policy reports no counters");
        fresh.draft(1);
        fresh.observe(100, 250.0, 0, 0);
        check(!fresh.used(), "SpecPolicy diagnostics: a lone slot does not use a measured slot class");
        // Two arm-0 runs at four slots: 8 rounds (32 windows), 2 warm-up rounds and 6 measured observations
        SpecPolicy p;
        for (int i = 0; i < 8; ++i) {
            const bool d = p.draft(4);
            p.observe(100, 100.0 / (d ? 0.40 : 0.30), d ? 3 : 0, d ? 2 : 0);
        }
        const std::string s = p.describe();
        check(p.used() && s.find(" [2: ") != std::string::npos && s.find("rounds=8/0") != std::string::npos &&
                  s.find("obs=6/0") != std::string::npos && s.find("warm=2/0") != std::string::npos &&
                  s.find("win=32/0") != std::string::npos && s.find("acc=16/0") != std::string::npos &&
                  s.find("off=24/0") != std::string::npos && s.find("retry=0/0/0/0/0/0/0/") != std::string::npos,
              "SpecPolicy diagnostics: counts rounds, windows, warm-ups and drafts per slot class and arm");
        // Plain rounds clearly faster; the first retry run (drafted arm) lasts kRun rounds: 6 fresh observations and
        // its 2 warm-up observations discarded, replacing the stale mean
        SpecPolicy r;
        bool retry_seen = false;
        for (int i = 0; i < 1000 && !retry_seen; ++i) {
            const bool d = r.draft(4);
            r.observe(100, 100.0 / (d ? 0.28 : 0.35), d ? 3 : 0, d ? 2 : 0);
            retry_seen = r.describe().find("retry=1/8/32/6/2/16/24/") != std::string::npos;
        }
        check(retry_seen, "SpecPolicy diagnostics: retry cost counts rounds, windows, fresh observations, discarded warm-up and drafts");
        // A second slot class keeps its own counters and retry accounting
        SpecPolicy classes;
        for (int i = 0; i < 8; ++i) {
            classes.draft(4);
            classes.observe(100, 250.0, 3, 2);
        }
        for (int i = 0; i < 8; ++i) {
            classes.draft(8);
            classes.observe(100, 250.0, 3, 2);
        }
        const std::string cs = classes.describe();
        check(cs.find(" [0: ") == std::string::npos && cs.find(" [2: ") != std::string::npos &&
                  cs.find(" [6: ") != std::string::npos && cs.find("win=32/0") != std::string::npos &&
                  cs.find("win=64/0") != std::string::npos,
              "SpecPolicy diagnostics: each slot class keeps its own window counts");
    }

    {   // SpecPolicy arithmetic: the plain->drafted transition and recovery are measured apart from steady throughput
        using basalt::program::serve::SpecPolicy;
        using State = SpecPolicy::State;
        const auto step = [](SpecPolicy& p, bool d, double rate, int slots, double overhead, bool folded,
                             int off_slot, int acc_slot, int lines_slot) {
            const double total_ms = 100.0 / rate;
            const int offered = d ? off_slot * slots : 0;
            const int accepted = d ? acc_slot * slots : 0;
            const int dlines = d ? lines_slot * slots : 0;
            const int dwin = d ? slots : 0;
            if (folded)
                p.observe(100, total_ms, 0.0, offered, accepted, slots, dlines, dwin);
            else
                p.observe(100, total_ms - overhead, overhead, offered, accepted, slots, dlines, dwin);
        };
        {   // plain -> drafted: recovery rounds are not folded into the steady drafted mean
            SpecPolicy p;
            const double steady_d = 0.40, steady_p = 0.30;
            bool seen_plain = false, prev_drafted = true;
            int low_left = 0, recoveries_seen = 0;
            double rate_at_recovery = 0.0;
            for (int i = 0; i < 200; ++i) {
                const bool d = p.draft(4);
                if (!d) seen_plain = true;
                if (d && seen_plain && !prev_drafted) low_left = 3;
                prev_drafted = d;
                const double rate = d ? (low_left > 0 ? 0.12 : steady_d) : steady_p;
                if (d && low_left > 0) --low_left;
                step(p, d, rate, 4, 0.0, false, 2, 1, 7);
                const auto sc = p.switch_cost(4);
                if (sc.recoveries > recoveries_seen) {
                    recoveries_seen = sc.recoveries;
                    rate_at_recovery = p.steady_rate(4, 0);
                }
            }
            const auto sc = p.switch_cost(4);
            check(p.state(4) == State::DRAFTED_STABLE && recoveries_seen >= 1 &&
                      sc.transition_rounds == 1 && sc.recovery_rounds == 3 &&
                      std::fabs(rate_at_recovery - steady_d) < 0.03 && p.steady_rate(4, 0) > 0.38,
                  "SpecPolicy recovery: plain->drafted recovery stays out of the steady drafted mean");
        }
        {   // drafted -> plain -> drafted: the switch cost is charged once and kept with the transition
            SpecPolicy p;
            bool rec_phase = false, rec_done = false;
            int low_left = 0, exp_rounds = 0;
            double exp_ms = 0.0;
            for (int i = 0; i < 420; ++i) {
                const bool d = p.draft(4);
                const bool in_rec = d && p.recovering(4);
                if (in_rec && !rec_phase) {
                    rec_phase = true;
                    low_left = 2;
                    exp_rounds = 0;
                    exp_ms = 0.0;
                }
                double rate;
                if (!d) {
                    rate = 0.35;
                } else if (rec_phase && !rec_done && in_rec) {
                    rate = low_left > 0 ? 0.10 : 0.55;
                    if (low_left > 0) --low_left;
                } else {
                    rate = rec_phase ? 0.55 : 0.28;
                }
                if (in_rec && rec_phase && !rec_done) {
                    exp_ms += 100.0 / rate;
                    ++exp_rounds;
                }
                step(p, d, rate, 4, 0.0, false, 2, 1, 7);
                if (in_rec && rec_phase && p.state(4) == State::DRAFTED_STABLE) rec_done = true;
            }
            const auto sc = p.switch_cost(4);
            const int64_t total = sc.transition_rounds + sc.recovery_rounds;
            check(rec_done && sc.recoveries == 1 && sc.last_valid && total == exp_rounds &&
                      sc.last_rounds == exp_rounds && std::fabs(sc.last_ms - exp_ms) < 1e-6,
                  "SpecPolicy recovery: drafted->plain->drafted switch cost is accounted once");
        }
        {   // slow recovery is held through its rounds and does not leave the policy stuck in plain
            SpecPolicy p;
            bool rec_phase = false;
            int low_left = 0, drafted_late = 0;
            for (int i = 0; i < 700; ++i) {
                const bool d = p.draft(4);
                if (d && p.recovering(4) && !rec_phase) {
                    rec_phase = true;
                    low_left = 12;
                }
                double rate;
                if (!d) {
                    rate = 0.35;
                } else if (rec_phase && low_left > 0) {
                    rate = 0.10;
                    --low_left;
                } else {
                    rate = rec_phase ? 0.55 : 0.28;
                }
                step(p, d, rate, 4, 0.0, false, 2, 1, 7);
                if (i >= 500 && d) ++drafted_late;
            }
            const auto sc = p.switch_cost(4);
            check(rec_phase && p.state(4) == State::DRAFTED_STABLE &&
                      sc.transition_rounds + sc.recovery_rounds >= 12 && sc.recoveries >= 1 && drafted_late > 180,
                  "SpecPolicy recovery: slow recovery is held and does not leave the policy stuck in plain");
        }
        {   // fast recovery completes in its first round instead of waiting for extra rounds
            SpecPolicy p;
            bool rec_phase = false;
            int rounds_to_recover = 0;
            for (int i = 0; i < 420; ++i) {
                const bool d = p.draft(4);
                if (d && p.recovering(4) && !rec_phase) rec_phase = true;
                const double rate = d ? (rec_phase ? 0.45 : 0.28) : 0.35;
                const bool was_rec = d && p.recovering(4);
                step(p, d, rate, 4, 0.0, false, 2, 1, 7);
                if (rec_phase && was_rec && rounds_to_recover == 0 && p.state(4) == State::DRAFTED_STABLE)
                    rounds_to_recover = 1;
            }
            const auto sc = p.switch_cost(4);
            check(rec_phase && p.state(4) == State::DRAFTED_STABLE && rounds_to_recover == 1 &&
                      sc.transition_rounds == 1 && sc.recovery_rounds == 0 && sc.last_rounds == 1,
                  "SpecPolicy recovery: fast recovery completes without waiting for extra rounds");
        }
        {   // naturally low acceptance is steady, not recovery
            SpecPolicy p;
            bool rec_phase = false, recovered_first = false;
            for (int i = 0; i < 420; ++i) {
                const bool d = p.draft(4);
                if (d && p.recovering(4) && !rec_phase) rec_phase = true;
                const double rate = d ? 0.28 : 0.35;
                const bool was_rec = d && p.recovering(4);
                step(p, d, rate, 4, 0.0, false, 3, 1, 7);
                if (rec_phase && was_rec && !p.recovering(4)) recovered_first = true;
            }
            const auto sc = p.switch_cost(4);
            check(rec_phase && recovered_first && sc.transition_rounds == 1 && sc.recovery_rounds == 0 &&
                      sc.last_rounds == 1 && p.state(4) == State::PLAIN_STABLE,
                  "SpecPolicy recovery: low natural acceptance is not mistaken for recovery");
        }
        {   // slot classes keep independent recovery state and cost
            SpecPolicy p;
            for (int i = 0; i < 80; ++i) {
                const bool d = p.draft(8);
                step(p, d, d ? 0.45 : 0.30, 8, 0.0, false, 2, 1, 7);
            }
            const auto c8_before = p.switch_cost(8);
            for (int i = 0; i < 64; ++i) {
                const bool d = p.draft(4);
                step(p, d, d ? 0.45 : 0.30, 4, 0.0, false, 2, 1, 7);
            }
            int low_left = 5, exp_rounds = 0;
            double exp_ms = 0.0;
            bool class8_clean = true;
            for (int i = 0; i < 8; ++i) {
                const bool d4 = p.draft(4);
                const bool rec4 = d4 && p.recovering(4);
                double rate = d4 ? 0.45 : 0.30;
                if (rec4) {
                    rate = low_left > 0 ? 0.10 : 0.45;
                    if (low_left > 0) --low_left;
                    exp_ms += 100.0 / rate;
                    ++exp_rounds;
                }
                step(p, d4, rate, 4, 0.0, false, 2, 1, 7);
                const bool d8 = p.draft(8);
                if (p.recovering(8)) class8_clean = false;
                step(p, d8, d8 ? 0.45 : 0.30, 8, 0.0, false, 2, 1, 7);
            }
            const auto c4 = p.switch_cost(4), c8_after = p.switch_cost(8);
            class8_clean = class8_clean && p.state(8) == State::DRAFTED_STABLE &&
                           c8_after.recoveries == c8_before.recoveries &&
                           c8_after.transition_rounds == c8_before.transition_rounds &&
                           c8_after.recovery_rounds == c8_before.recovery_rounds &&
                           std::fabs(c8_after.last_ms - c8_before.last_ms) < 1e-9;
            check(class8_clean && p.state(4) == State::DRAFTED_STABLE && c4.recoveries == 1 &&
                      c4.transition_rounds == 1 && c4.recovery_rounds == 5 && c4.last_rounds == exp_rounds &&
                      std::fabs(c4.last_ms - exp_ms) < 1e-6,
                  "SpecPolicy recovery: 4-slot recovery does not contaminate the 8-slot class");
        }
        {   // a retry closing during recovery neither restarts nor duplicates the recovery cost
            SpecPolicy p;
            bool in_retry = false, interrupted = false, done = false;
            int low_left = 0, exp_rounds = 0;
            double exp_ms = 0.0;
            for (int i = 0; i < 360 && !done; ++i) {
                const bool d = p.draft(4);
                const bool rec = d && p.recovering(4);
                if (rec && !in_retry) {
                    in_retry = true;
                    low_left = 3;
                    exp_rounds = 0;
                    exp_ms = 0.0;
                }
                double rate = d ? (in_retry ? 0.50 : 0.28) : 0.35;
                if (rec && in_retry) {
                    rate = low_left > 0 ? 0.10 : 0.50;
                    if (low_left > 0) --low_left;
                    exp_ms += 100.0 / rate;
                    ++exp_rounds;
                }
                step(p, d, rate, 4, 0.0, false, 2, 1, 7);
                if (rec && in_retry && !interrupted) {
                    p.draft(1);
                    interrupted = true;
                }
                if (in_retry && p.state(4) == State::DRAFTED_STABLE) done = true;
            }
            const auto before = p.switch_cost(4);
            for (int i = 0; i < 3; ++i) {
                const bool d = p.draft(4);
                step(p, d, d ? 0.50 : 0.35, 4, 0.0, false, 2, 1, 7);
            }
            const auto after = p.switch_cost(4);
            check(done && interrupted && before.recoveries == 1 &&
                      before.transition_rounds + before.recovery_rounds == exp_rounds &&
                      before.last_rounds == exp_rounds && std::fabs(before.last_ms - exp_ms) < 1e-6 &&
                      after.recoveries == before.recoveries &&
                      after.transition_rounds == before.transition_rounds &&
                      after.recovery_rounds == before.recovery_rounds &&
                      std::fabs(after.last_ms - before.last_ms) < 1e-9,
                  "SpecPolicy recovery: a retry closing during recovery neither restarts nor duplicates its cost");
        }
        {   // overhead is counted once in the switch cost as in the steady rates
            SpecPolicy sep, fold;
            bool seen_plain = false, prev_drafted = true;
            int low_left = 0;
            double exp_ms = 0.0;
            bool same_decisions = true;
            for (int i = 0; i < 200; ++i) {
                const bool ds = sep.draft(4), df = fold.draft(4);
                same_decisions = same_decisions && ds == df;
                if (!ds) seen_plain = true;
                if (ds && seen_plain && !prev_drafted) low_left = 2;
                prev_drafted = ds;
                const double rate = ds ? (low_left > 0 ? 0.12 : 0.40) : 0.30;
                if (ds && low_left > 0) --low_left;
                if (ds && sep.recovering(4)) exp_ms += 100.0 / rate;
                step(sep, ds, rate, 4, 1.5, false, 2, 1, 7);
                step(fold, df, rate, 4, 1.5, true, 2, 1, 7);
            }
            const auto sc = sep.switch_cost(4), fc = fold.switch_cost(4);
            check(same_decisions && sep.describe() == fold.describe() &&
                      std::fabs(sc.last_ms - exp_ms) < 1e-6 && std::fabs(fc.last_ms - sc.last_ms) < 1e-9 &&
                      std::fabs(fc.transition_ms + fc.recovery_ms - sc.last_ms) < 1e-9,
                  "SpecPolicy recovery: round overhead is counted once in switch and recovery cost");
        }
    }

    {   // DraftCost: MoE unique-expert cost model prunes low-confidence drafts down to 1 row/slot without a floor
        basalt::program::serve::DraftCost dc;
        dc.set_experts(384, 8);
        check(!dc.ready(), "DraftCost: starts uncalibrated");
        check(std::fabs(dc.uniq(1) - 8.0) < 1e-9 && dc.uniq(64) < 384.0 && dc.uniq(64) > dc.uniq(16),
              "DraftCost: uniq(R) models sublinear unique-expert saturation");
        // Invalid observations are ignored and do not poison or calibrate the model
        dc.observe(0, 10.0);
        dc.observe(4, 0.0);
        dc.observe(4, -5.0);
        dc.observe(4, std::numeric_limits<double>::quiet_NaN());
        dc.observe(4, std::numeric_limits<double>::infinity());
        check(!dc.ready(), "DraftCost: invalid observations do not calibrate");
        // Boundary inputs while uncalibrated: empty, cap < n, most == 1, and exploration rounds stay bounded
        check(dc.shares({}, 6, 64).empty(), "DraftCost: empty joint returns empty shares");
        const Joint asym = {{0.95, 0.90, 0.85, 0.80, 0.75}, {0.05, 0.02, 0.01, 0.005, 0.002}};
        check(dc.shares(asym, 6, 1) == Rows({1, 1}), "DraftCost: cap < n leaves 1 row per slot");
        check(dc.shares(asym, 1, 64) == Rows({1, 1}), "DraftCost: most == 1 leaves 1 row per slot");
        for (int r = 0; r < 4; ++r) {
            const Rows ex = dc.shares(asym, 6, 64);
            check(ex.size() == 2 && ex[0] >= 1 && ex[0] <= 6 && ex[1] >= 1 && ex[1] <= 6 && ex[0] + ex[1] <= 64,
                  "DraftCost: uncalibrated exploration stays within [1, most] and cap");
        }
        // Synthetic off-card MoE cost: 8 ms base + 0.15 ms/row + 0.45 ms/unique-expert, 4 ms drafter pass
        const auto true_ms = [&](int r) { return 8.0 + 0.15 * r + 0.45 * dc.uniq(r); };
        for (int i = 0; i < 40; ++i) {
            const int r = 2 + (i % 10) * 4;
            dc.observe(r, true_ms(r));
        }
        dc.observe_draft(4.0);
        check(dc.ready(), "DraftCost: calibrated after 40 windows across widths");
        check(std::fabs(dc.predict(12) - true_ms(12)) / true_ms(12) < 0.05, "DraftCost: NNLS predicts window cost within 5%");
        // One high-confidence slot beside one low-confidence slot: high slot takes full 6-row window, low slot pruned to 1
        const Rows sh = dc.shares(asym, 6, 64);
        check(sh == Rows({6, 1}), "DraftCost: asymmetric slots give high-confidence slot full window and prune junk slot to 1");
        // Zero room (cap == n) returns 1 row per slot
        check(dc.shares(asym, 6, 2) == Rows({1, 1}), "DraftCost: cap == n leaves 1 row per slot");
        // All-junk slots take 0 draft rows (no kSpecMin floor)
        const Joint junk = {{0.05, 0.02, 0.01}, {0.04, 0.01, 0.005}, {0.03, 0.01, 0.005}, {0.02, 0.01, 0.002}};
        check(dc.shares(junk, 6, 64) == Rows({1, 1, 1, 1}), "DraftCost: all low-confidence slots prune to 1 row each");
        // Dense model (0 experts): uniq(R) == 0, NNLS converges without NaN or div-by-zero
        basalt::program::serve::DraftCost dense;
        dense.set_experts(0, 0);
        for (int i = 0; i < 32; ++i) {
            const int r = 2 + (i % 8) * 3;
            dense.observe(r, 5.0 + 0.3 * r);
        }
        check(dense.ready() && std::isfinite(dense.predict(8)) && std::fabs(dense.predict(8) - 7.4) < 0.5,
              "DraftCost: dense (0, 0) model calibrates cleanly");
        // Defensive guards: inverted or invalid expert counts, sub-microsecond observations, and non-finite/non-positive joint entries
        basalt::program::serve::DraftCost guard;
        guard.set_experts(16, 512);
        check(guard.uniq(0) == 0.0 && std::fabs(guard.uniq(1) - 16.0) < 1e-9 && std::fabs(guard.uniq(4) - 16.0) < 1e-9,
              "DraftCost: set_experts clamps k > n_expert so uniq(R) stays monotone and finite");
        guard.set_experts(8, 8);
        check(std::fabs(guard.uniq(3) - 8.0) < 1e-9, "DraftCost: k == n_expert returns n_expert without pow(0, R)");
        guard.set_experts(-4, 2);
        check(guard.uniq(4) == 0.0, "DraftCost: negative n_expert disables unique-expert term");
        guard.set_experts(64, 4);
        for (int i = 0; i < 32; ++i) guard.observe(4, 5e-4);
        check(!guard.ready(), "DraftCost: sub-microsecond observations (< 1e-3 ms) are rejected before squaring");
        for (int i = 0; i < 32; ++i) guard.observe(2 + (i % 4), 1e-3);
        check(guard.ready() && std::isfinite(guard.predict(4)), "DraftCost: 1-microsecond boundary observation calibrates cleanly");
        const Joint bad_joint = {
            {0.9, std::numeric_limits<double>::quiet_NaN(), 0.0, -0.5, std::numeric_limits<double>::infinity()},
            {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}};
        check(dc.shares(bad_joint, 6, 64) == Rows({2, 1}),
              "DraftCost: shares ignores non-finite and non-positive joint probabilities");
        // Executable bucket pricing (trim_rows): only widths that will not be trimmed down are scored or explored
        const auto bucket = [](int r) {
            if (r <= 32) return r;
            const int step = r <= 64 ? 8 : 16;
            return r / step * step;
        };
        const auto is_exec = [&](int n, int total) { return std::max(n, std::min(total, bucket(total))) == total; };
        const auto sum_rows = [](const Rows& rs) {
            int s = 0;
            for (const int x : rs) s += x;
            return s;
        };
        // Uncalibrated exploration snaps every chosen width onto an executable bucket
        basalt::program::serve::DraftCost uncal;
        uncal.set_experts(256, 8);
        Joint eight_high(8, std::vector<double>(8, 0.9));
        bool snap_ok = true;
        for (int r = 0; r < 16; ++r) {
            const Rows sh = uncal.shares(eight_high, 9, 64, bucket);
            const int tot = sum_rows(sh);
            snap_ok = snap_ok && tot >= 8 && tot <= 64 && is_exec(8, tot);
        }
        check(snap_ok, "DraftCost: uncalibrated exploration snaps total rows onto executable buckets");
        // Calibrated pricing skips untrimmable widths (e.g. 41..47) and compares executable buckets directly
        basalt::program::serve::DraftCost buck;
        buck.set_experts(256, 8);
        for (int i = 0; i < 40; ++i) {
            const int r = 8 + (i % 7) * 8;
            buck.observe(r, 8.0 + 0.12 * r + 0.02 * buck.uniq(r));
        }
        buck.observe_draft(1.0);
        // 8 slots: 4 strong slots (32 drafts) + 4 weak slots (borderline drafts that would land inside 41..47 untrimmed)
        Joint mixed(8);
        for (int i = 0; i < 4; ++i) mixed[(size_t) i] = {0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.78};
        for (int i = 4; i < 8; ++i) mixed[(size_t) i] = {0.35, 0.25, 0.10, 0.05};
        const Rows sh_buck = buck.shares(mixed, 9, 64, bucket);
        const int tot_buck = sum_rows(sh_buck);
        check(tot_buck >= 40 && is_exec(8, tot_buck),
              "DraftCost: calibrated trim_rows lands on an executable bucket without picking trimmed intermediate widths");
        // Identity trim_rows matches default shares
        check(buck.shares(mixed, 9, 64, [](int r) { return r; }) == buck.shares(mixed, 9, 64),
              "DraftCost: identity trim_rows matches unbucketed shares");
        // Non-bucket slot floor (n = 35 where bucket(35) = 32 < n): n itself stays executable and never loops or trims below n
        Joint thirty_five(35, {0.01, 0.005});
        const Rows sh_floor = buck.shares(thirty_five, 4, 64, bucket);
        check(sum_rows(sh_floor) == 35 && is_exec(35, 35),
              "DraftCost: n > trim_rows(n) keeps the 1-row-per-slot floor executable");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
