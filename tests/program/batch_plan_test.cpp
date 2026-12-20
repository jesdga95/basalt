// tests/program/batch_plan_test.cpp - a round's windows over a batch's rows: each slot's rows of the cap by its drafts'
// chances or max-min fair over its own window, and the first-fit groups that run as one batch (CPU).
#include "program/serve/batch_plan.hpp"
#include "program/serve/prompt_window.hpp"
#include "basalt/model/prefill_yield.hpp"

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
    struct Slot { bool active, stop; };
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
    struct Slot { bool active; int produced; int max_new; bool stop = false; };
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
        check(sim(drift, 0.45, 0.30, 8, 640) > 640 / 2, "SpecPolicy: the drafts come back once they pay again");
        basalt::program::serve::SpecPolicy settled;
        check(sim(settled, 0.28, 0.35, 8, 2560) < 2560 / 32 / 2, "SpecPolicy: retries of an arm clearly behind back off");
        basalt::program::serve::SpecPolicy drop;
        bool retried = false;
        for (int i = 0; i < 640 && !retried; ++i) {
            const bool d = drop.draft(4);
            drop.observe(100, 100.0 / (d ? 0.28 : 0.35));
            retried = i >= 16 && d;
        }
        drop.draft(4);
        drop.observe(100, 100.0 / 0.28);
        drop.draft(1);
        check(retried && !drop.draft(4), "SpecPolicy: lone slot during a retry closes it cleanly");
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
        dc.observe_overhead(4.0, 0.0, true);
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
        // Defensive routed_experts guard: k >= e (including swapped k > e) stays finite, bounded, and calibrates cleanly
        basalt::program::serve::DraftCost swapped;
        swapped.set_experts(8, 128);
        check(swapped.uniq(0) == 0.0 && std::fabs(swapped.uniq(1) - 8.0) < 1e-9 &&
                  std::fabs(swapped.uniq(64) - 8.0) < 1e-9,
              "DraftCost: k > e guard keeps uniq(R) finite and clamped to n_expert");
        for (int i = 0; i < 24; ++i) {
            const int r = 4 + (i % 6) * 4;
            swapped.observe(r, 6.0 + 0.25 * r);
        }
        check(swapped.ready() && std::isfinite(swapped.predict(16)) &&
                  std::fabs(swapped.predict(16) - 10.0) < 0.2,
              "DraftCost: k > e guard still calibrates linear cost accurately");
        basalt::program::serve::DraftCost all_exp;
        all_exp.set_experts(8, 8);
        check(std::fabs(all_exp.uniq(1) - 8.0) < 1e-9 && std::fabs(all_exp.uniq(32) - 8.0) < 1e-9,
              "DraftCost: k == e gives constant uniq(R) == e");
        all_exp.set_experts(-4, 8);
        check(all_exp.uniq(4) == 0.0, "DraftCost: negative expert count disables uniq(R)");
    }

    {   // trim_group_rows: drops lowest marginal joint probability first when joint is provided
        using basalt::program::serve::trim_group_rows;
        const Rows rows = {8, 8, 4, 4};   // total 24 -> trim 4 rows down to 20
        const std::vector<size_t> grp = {0, 1, 2, 3};
        const Joint joint = {
            {0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93},   // high-confidence slot 0
            {0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92},   // high-confidence slot 1
            {0.60, 0.30, 0.12},                           // lower-confidence slot 2
            {0.55, 0.25, 0.10},                           // lower-confidence slot 3
        };
        const Rows plain_trim = trim_group_rows(rows, grp, 20);
        check(plain_trim == Rows({6, 6, 4, 4}), "trim_group_rows: without joint, trims longest windows first");
        const Rows joint_trim = trim_group_rows(rows, grp, 20, {}, &joint);
        check(joint_trim == Rows({8, 8, 2, 2}), "trim_group_rows: with joint, drops lowest-marginal drafts first");
        // Prompt-reading slot is never trimmed even if its joint is empty
        const Rows with_read = trim_group_rows(rows, grp, 20, [](size_t i) { return i == 3; }, &joint);
        check(with_read == Rows({8, 7, 1, 4}), "trim_group_rows: prompt-reading slot is preserved");
        // Grammar-extended slot keeps its forced rows ahead of low-probability drafts
        const Joint short_joint = {{0.90}, {0.50, 0.20, 0.05}};
        const Rows gram_trim = trim_group_rows({4, 4}, {0, 1}, 6, {}, &short_joint, [](size_t i) { return i == 0; });
        check(gram_trim == Rows({4, 2}), "trim_group_rows: grammar-extended rows are preserved over low-marginal drafts");
    }

    {   // DraftCost: fast calibration, outlier rejection, anti-rank-1-collapse, bucket-aware shares, skip-drafter
        basalt::program::serve::DraftCost dc;
        dc.set_experts(256, 8);
        const auto true_ms = [&](int r) { return 5.5 + 0.08 * r + 0.015 * dc.uniq(r); };
        const Joint mix4 = {
            {0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86},
            {0.97, 0.95, 0.92, 0.90, 0.87, 0.84, 0.80},
            {0.55, 0.25, 0.10, 0.04, 0.01, 0.005, 0.002},
            {0.50, 0.20, 0.08, 0.03, 0.01, 0.004, 0.001},
        };
        // Fast cold-start calibration: structured probes every 3rd round reach ready() at exactly 12 windows
        for (int r = 0; r < 12; ++r) {
            const Rows sh = dc.shares(mix4, 8, 32);
            int sum = 0;
            for (int x : sh) sum += x;
            dc.observe(sum, true_ms(sum));
            dc.observe_overhead(2.2, 0.4, true);
        }
        check(dc.ready(), "DraftCost: calibrates in 12 windows with structured probes");
        check(std::fabs(dc.predict(8) - true_ms(8)) / true_ms(8) < 0.05 &&
                  std::fabs(dc.predict(32) - true_ms(32)) / true_ms(32) < 0.05,
              "DraftCost: 12-window fit predicts narrow and wide costs within 5%");
        check(std::fabs(dc.draft_ms() - 2.2) < 0.05 && std::fabs(dc.fixed_ms() - 0.4) < 0.05,
              "DraftCost: tracks drafter and fixed non-verify overhead separately");

        // Fallback cold-start calibration: without width spread, waits until 24 windows before marking ready
        basalt::program::serve::DraftCost narrow_cal;
        narrow_cal.set_experts(0, 0);
        for (int i = 0; i < 23; ++i) narrow_cal.observe(16, 7.0);
        check(!narrow_cal.ready(), "DraftCost: single-width observations do not trigger early 12-window calibration");
        narrow_cal.observe(16, 7.0);
        check(narrow_cal.ready() && std::fabs(narrow_cal.predict(16) - 7.0) < 0.2,
              "DraftCost: single-width observations fall back to calibrating at 24 windows");

        // Isolated spikes (> 2.5x EMA) are rejected without poisoning the fit or overhead EMAs
        const double pre_pred = dc.predict(24);
        dc.observe(24, 180.0);
        dc.observe(24, 220.0);
        dc.observe_overhead(150.0, 40.0, true);
        dc.observe_overhead(150.0, 40.0, true);
        check(std::fabs(dc.predict(24) - pre_pred) < 1e-6 &&
                  std::fabs(dc.draft_ms() - 2.2) < 0.05 && std::fabs(dc.fixed_ms() - 0.4) < 0.05,
              "DraftCost: isolated spikes do not poison verify, drafter, or fixed estimates");

        // Anti-rank-1-collapse: 800 steady-width rounds at R = 24 do NOT flatten the slope onto p[0]
        for (int i = 0; i < 800; ++i) dc.observe(24, true_ms(24));
        check(dc.var_r() < 1.0, "DraftCost: steady-width run drives var_r() low as expected");
        check(dc.predict(64) > dc.predict(8) * 1.3 && std::fabs(dc.predict(64) - true_ms(64)) / true_ms(64) < 0.08,
              "DraftCost: preserves calibrated slope across 800 steady-width rounds without rank-1 collapse");

        // Scale drift under steady width (1.5x slower at long context) is tracked cleanly via 1-DOF scale update
        for (int i = 0; i < 200; ++i) dc.observe(24, 1.5 * true_ms(24));
        check(std::fabs(dc.predict(24) - 1.5 * true_ms(24)) / (1.5 * true_ms(24)) < 0.12 &&
                  dc.predict(64) > dc.predict(8) * 1.3,
              "DraftCost: tracks steady-width scale drift while keeping slope ratio intact");

        // Periodic gentle probes when shares() runs keep the slope live and adapt to a genuine slope shift
        const auto steep_ms = [&](int r) { return 4.0 + 0.35 * r + 0.02 * dc.uniq(r); };
        const int64_t probes0 = dc.probes();
        for (int i = 0; i < 400; ++i) {
            const Rows sh = dc.shares(mix4, 8, 32);
            int sum = 0;
            for (int x : sh) sum += x;
            dc.observe(sum, steep_ms(sum));
        }
        check(dc.probes() > probes0 && std::fabs(dc.predict(32) - steep_ms(32)) / steep_ms(32) < 0.10 &&
                  std::fabs(dc.predict(8) - steep_ms(8)) / steep_ms(8) < 0.15,
              "DraftCost: periodic probes re-anchor and adapt when true slope changes");

        // Low-concurrency periodic re-probe (C = 2, most = 8, room = 14): steady width preserves slope and
        // periodic probes still cross min_var_r() to unlock full refit when true slope shifts
        basalt::program::serve::DraftCost c2;
        c2.set_experts(0, 0);
        const auto c2_init_ms = [](int r) { return 4.0 + 0.10 * r; };
        const auto c2_steep_ms = [](int r) { return 2.5 + 0.45 * r; };
        const Joint mix2 = {
            {0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72},
            {0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65},
        };
        for (int r = 0; r < 12; ++r) {
            const Rows sh = c2.shares(mix2, 8, 16);
            c2.observe(sh[0] + sh[1], c2_init_ms(sh[0] + sh[1]));
            c2.observe_overhead(1.5, 0.3, true);
        }
        check(c2.ready(), "DraftCost: low-concurrency (C=2) calibrates in 12 windows");
        for (int i = 0; i < 400; ++i) c2.observe(16, c2_init_ms(16));
        const int64_t c2_probes0 = c2.probes();
        for (int i = 0; i < 400; ++i) {
            const Rows sh = c2.shares(mix2, 8, 16);
            c2.observe(sh[0] + sh[1], c2_steep_ms(sh[0] + sh[1]));
        }
        check(c2.probes() > c2_probes0 &&
                  std::fabs(c2.predict(16) - c2_steep_ms(16)) / c2_steep_ms(16) < 0.10 &&
                  std::fabs(c2.predict(4) - c2_steep_ms(4)) / c2_steep_ms(4) < 0.15,
              "DraftCost: low-concurrency (C=2, room=14) periodic re-probe unlocks 1-DOF lock and adapts to slope shift");

        // Same-bucket no-op probe: when every reachable width maps to the same billed bucket, probing is skipped
        basalt::program::serve::DraftCost flat_b;
        flat_b.set_experts(0, 0);
        for (int i = 0; i < 24; ++i) flat_b.observe(4 + (i % 4) * 4, 5.0 + 0.1 * (4 + (i % 4) * 4));
        for (int i = 0; i < 300; ++i) flat_b.observe(16, 6.6);
        const int64_t fb_probes0 = flat_b.probes();
        const auto single_bucket = [](int) { return 32; };
        for (int i = 0; i < 120; ++i) flat_b.shares(mix2, 8, 16, single_bucket);
        check(flat_b.probes() == fb_probes0,
              "DraftCost: skips periodic probe when candidate widths land in the same billed bucket");

        // Warmup cold-capture spike snaps downward cleanly and never false-locks skip-draft
        basalt::program::serve::DraftCost cold_oh;
        cold_oh.set_allow_skip_draft(true);
        cold_oh.set_experts(0, 0);
        for (int i = 0; i < 12; ++i) cold_oh.observe(4 + (i % 4) * 4, 5.0 + 0.1 * (4 + (i % 4) * 4));
        cold_oh.observe_overhead(45.0, 20.0, true);   // round 0 cold capture spike
        cold_oh.observe_overhead(1.8, 0.3, true);     // round 1 warm snaps down immediately
        cold_oh.observe_overhead(40.0, 18.0, true);   // round 2 isolated warmup spike rejected
        for (int i = 0; i < 4; ++i) cold_oh.observe_overhead(1.8, 0.3, true);
        check(std::fabs(cold_oh.draft_ms() - 1.8) < 0.05 && std::fabs(cold_oh.fixed_ms() - 0.3) < 0.05,
              "DraftCost: cold-capture spikes during warmup snap down cleanly and do not latch overhead EMAs");
        // Fast downward recovery post-warmup when latency drops > 2x (alpha=0.5 drops 1.8->0.75 in 2 rounds vs 1.53 at alpha=0.1)
        cold_oh.observe_overhead(0.4, 0.05, true);
        cold_oh.observe_overhead(0.4, 0.05, true);
        check(cold_oh.draft_ms() < 0.80 && cold_oh.fixed_ms() < 0.12,
              "DraftCost: post-warmup overhead EMA recovers downward quickly after sharp drop");

        // NaN / extreme-ms guards in observe() and shares() stay finite without UB
        basalt::program::serve::DraftCost guard_dc;
        guard_dc.set_experts(16, 4);
        guard_dc.observe(8, 1e-9);   // below 1e-6 floor -> ignored
        check(!guard_dc.ready(), "DraftCost: sub-microsecond observe() is ignored");
        const Joint nan_joint = {
            {std::numeric_limits<double>::quiet_NaN(), 0.90, -0.5, 0.0},
            {0.80, std::numeric_limits<double>::infinity(), 0.40},
        };
        const Rows nan_sh = guard_dc.shares(nan_joint, 6, 16);
        check(nan_sh == Rows({2, 3}), "DraftCost: shares() ignores NaN, Inf, and non-positive joint entries");

        // Bucket-aware pricing: step-8 buckets past 32 (32, 40, 48, ...) fill free padding rows instead of stopping mid-bucket
        basalt::program::serve::DraftCost bdc;
        bdc.set_experts(0, 0);
        for (int i = 0; i < 24; ++i) {
            const int r = 8 + (i % 6) * 8;
            bdc.observe(r, 6.0 + 0.12 * r);
        }
        bdc.observe_overhead(2.0, 0.4, true);
        Joint bjoint(8);
        for (int i = 0; i < 4; ++i) bjoint[(size_t) i] = {0.95, 0.92, 0.88, 0.85, 0.80, 0.75, 0.70};   // 28 drafts
        for (int i = 4; i < 8; ++i) bjoint[(size_t) i] = {0.06, 0.02, 0.01};   // 4 small-EV drafts to reach R=40
        const auto step8_up = [](int r) { return r <= 32 ? r : ((r + 7) / 8) * 8; };
        const Rows unbucketed = bdc.shares(bjoint, 8, 64);
        const Rows bucketed = bdc.shares(bjoint, 8, 64, step8_up);
        int sum_u = 0, sum_b = 0;
        for (int x : unbucketed) sum_u += x;
        for (int x : bucketed) sum_b += x;
        check(sum_u > 32 && sum_u < 40, "DraftCost: unbucketed shares stop mid-bucket between 32 and 40");
        check(sum_b == 40, "DraftCost: bucket-aware shares fill free padding rows up to bucket 40");

        // Optional skip-drafter: requires kOutlierWarmup overhead samples, pauses after 2 weak rounds, uses already-paid
        // positive-EV drafts on pause entry, and resets zero_streak_ so re-probe also requires 2 weak rounds
        basalt::program::serve::DraftCost sdc_warm;
        sdc_warm.set_allow_skip_draft(true);
        sdc_warm.set_experts(0, 0);
        for (int i = 0; i < 16; ++i) sdc_warm.observe(4 + (i % 4) * 6, 4.0 + 0.10 * (4 + (i % 4) * 6));
        for (int i = 0; i < 5; ++i) sdc_warm.observe_overhead(5.0, 0.3, true);   // < kOutlierWarmup (6)
        const Joint weak(4, {0.20, 0.04, 0.01});   // max expected gain +1.0 tok cannot pay 5 ms drafter on 4.7 ms plain round
        sdc_warm.shares(weak, 8, 32);
        sdc_warm.shares(weak, 8, 32);
        check(!sdc_warm.skip_next_draft(), "DraftCost: skip-drafter waits until kOutlierWarmup drafter samples");

        basalt::program::serve::DraftCost sdc;
        sdc.set_allow_skip_draft(true);
        sdc.set_experts(0, 0);
        for (int i = 0; i < 16; ++i) {
            const int r = 4 + (i % 4) * 6;
            sdc.observe(r, 4.0 + 0.10 * r);
            sdc.observe_overhead(5.0, 0.3, true);   // expensive 5 ms drafter
        }
        const Rows s1 = sdc.shares(weak, 8, 32);   // 1st weak round: streak=1, does not pause yet
        check(!sdc.skip_next_draft() && s1.size() == 4, "DraftCost: single weak round does not immediately pause drafting");
        const Rows s2 = sdc.shares(weak, 8, 32);   // 2nd consecutive weak round: enters pause, still verifies positive-EV paid drafts
        check(s2 == Rows({2, 2, 2, 2}) && sdc.skip_next_draft(),
              "DraftCost: two consecutive weak rounds pause next draft while verifying positive-EV already-paid drafts");
        int skipped = 0;
        for (int i = 0; i < 6; ++i) {
            const Rows sp = sdc.shares(Joint(4), 8, 32);
            check(sp == Rows({1, 1, 1, 1}), "DraftCost: paused round runs 1 row/slot");
            if (sdc.skip_next_draft()) ++skipped;
        }
        check(skipped == 5 && !sdc.skip_next_draft(), "DraftCost: pause expires and re-enables drafter for re-probe");
        // Re-probe also requires 2 consecutive weak rounds (zero_streak_ was reset on pause entry)
        sdc.shares(weak, 8, 32);
        check(!sdc.skip_next_draft(), "DraftCost: first weak re-probe round honors 2-round confirmation guard");
        sdc.shares(weak, 8, 32);
        check(sdc.skip_next_draft(), "DraftCost: second consecutive weak re-probe round re-enters pause");
        // Concurrency change resets pause immediately; junk drafts on pause entry take 0 draft rows
        const Joint strong2 = {{0.95, 0.92, 0.90}, {0.95, 0.92, 0.90}};
        const Rows chg = sdc.shares(strong2, 8, 32);
        check(!sdc.skip_next_draft() && chg[0] > 1 && chg[1] > 1, "DraftCost: concurrency change resets skip pause");
        const Joint junk4(4, {0.02, 0.01});
        sdc.shares(junk4, 8, 32);
        const Rows j2 = sdc.shares(junk4, 8, 32);
        check(j2 == Rows({1, 1, 1, 1}) && sdc.skip_next_draft(),
              "DraftCost: pause entry with negative-EV drafts takes 1 row/slot");
        // Disabling allow_skip_draft clears any active pause immediately
        sdc.set_allow_skip_draft(false);
        check(!sdc.skip_next_draft(), "DraftCost: disabling allow_skip_draft clears pause state");

        // Noisy 500-round heterogeneous 8-slot mix with step-8 buckets: +/-3% jitter never collapses to flat R=64
        basalt::program::serve::DraftCost ndc;
        ndc.set_experts(128, 8);
        const auto step_ms = [&](int r) { return 5.8 + 0.075 * r + 0.012 * ndc.uniq(r); };
        Joint mix8(8);
        for (int i = 0; i < 4; ++i) mix8[(size_t) i] = {0.98, 0.96, 0.94, 0.92, 0.89, 0.86, 0.82};
        for (int i = 4; i < 8; ++i) mix8[(size_t) i] = {0.45, 0.16, 0.05, 0.015, 0.005, 0.002, 0.001};
        uint32_t jseed = 98765u;
        const auto jitter = [&]() {
            jseed = jseed * 1664525u + 1013904223u;
            return 0.97 + 0.06 * ((double) (jseed >> 8) / 16777216.0);   // [0.97, 1.03]
        };
        int high_full = 0, low_pruned = 0;
        for (int r = 0; r < 500; ++r) {
            const Rows sh = ndc.shares(mix8, 8, 64, step8_up);
            int sum = 0;
            for (int x : sh) sum += x;
            const int rb = step8_up(sum);
            ndc.observe(rb, step_ms(rb) * jitter());
            ndc.observe_overhead(2.4 * jitter(), 0.45 * jitter(), true);
            if (r >= 200) {
                if (sh[0] == 8 && sh[1] == 8 && sh[2] == 8 && sh[3] == 8) ++high_full;
                if (sh[4] < 8 && sh[5] < 8 && sh[6] < 8 && sh[7] < 8) ++low_pruned;
            }
        }
        check(ndc.ready() && ndc.predict(64) > ndc.predict(8) * 1.4 &&
                  std::fabs(ndc.predict(40) - step_ms(40)) / step_ms(40) < 0.08 &&
                  high_full > 280 && low_pruned > 280,
              "DraftCost: noisy 500-round heterogeneous mix stays calibrated, gives high slots 8 rows, and prunes low slots");

        // Sustained 3x regime shift escapes the 3-streak outlier guard and adapts cleanly
        for (int i = 0; i < 60; ++i) ndc.observe(40, 3.0 * step_ms(40));
        check(ndc.predict(40) > 2.2 * step_ms(40),
              "DraftCost: sustained 3x regime shift passes 3-streak outlier guard and adapts");
        for (int i = 0; i < 3; ++i) ndc.observe_overhead(10.0, 4.0, true);
        check(ndc.draft_ms() > 9.0 && ndc.fixed_ms() > 3.5,
              "DraftCost: sustained drafter and fixed overhead regime shifts pass 3-streak guard");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
