// tests/program/batch_plan_test_windows.inc - prompt_windows() and tail_window() extracted from batch_plan_test.cpp.

void prompt_windows() {
    using basalt::program::serve::prompt_window_queue;
    struct Slot { bool active, stop; bool swapped = false; };
    std::vector<Slot> slots = {{true, false}, {false, false}};
    std::deque<std::string> commands = {"BSTOP 0", "BSTOP 1"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && !slots[1].stop &&
          commands == std::deque<std::string>{"BSTOP 1"}, "a stop for the slot being admitted stays queued");
    slots[0].stop = false;
    commands = {"BSTOP 1", "TRACE"};
    check(prompt_window_queue(commands, slots) && !slots[0].stop && commands.size() == 2,
          "an ended request's stop and TRACE stay queued without holding the running slot's windows");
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
    slots[0].stop = false;
    commands = {"EYIELD", "BSTOP 0"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && commands == std::deque<std::string>{"EYIELD"},
          "a stop queued behind an EYIELD reaches the round and the EYIELD stays for the encode");
    slots[0].stop = false;
    commands = {"BYIELD 1", "BSTOP 0"};
    check(prompt_window_queue(commands, slots) && slots[0].stop && commands == std::deque<std::string>{"BYIELD 1"},
          "a stop queued behind a yield reaches the round and the yield stays for the read it names");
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
    using ms = std::chrono::milliseconds;
    int windows = 0;
    const auto next = [&] { ++windows; TestClock::time += ms(2); return true; };
    const auto ready = [] { return true; };
    auto start = TestClock::now();
    TestClock::time += ms(12);
    check(prompt_decode_windows(start, ready, next) && windows == 3, "a twelve-ms chunk gives three two-ms windows");
    start = TestClock::now();
    check(prompt_decode_windows(start, ready, next) && windows == 4, "a short chunk still gives a ready slot one window");
    check(prompt_decode_windows(start, [] { return false; }, next) && windows == 4, "no ready slot takes no window");
    start = TestClock::now();
    TestClock::time += ms(12);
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
        // Beside running slots with a least chunk: every read is covered, no chunk is short unless the read is, none grows.
        bool covered = true, least = true, bounded = true, tiled = true;
        for (int64_t from : {0, 1, 100, 6143, 6144, 6145, 8000, 8191, 8192, 12000})
            for (int64_t n = 1; n <= 30000; n += n < 5000 ? 1 : 37) {
                const int64_t to = from + n;
                int64_t at = from;
                while (at < to) {
                    const PromptGridSlice s = plan_prompt_grid(at, to, true, true, 8192, 65536, 1, false, 16384, 2048);
                    if (s.end <= at || s.end > to) { covered = false; break; }
                    least = least && (s.end - at >= 2048 || n < 2048);
                    bounded = bounded && s.end - at <= 8192;
                    tiled = tiled && (s.end == to || (s.end - from) % 256 == 0);
                    at = s.end;
                }
            }
        check(covered, "a least chunk beside running slots covers every read");
        check(least, "no chunk of a longer read is under the least one");
        check(bounded, "no chunk grows past the window grid");
        check(tiled, "every cut beside running slots is whole tiles from the read's start");
        const PromptGridSlice t = plan_prompt_grid(0, 8192 + 100, true, true, 8192, 65536, 1, false, 16384, 2048);
        check(t.end == 6144 && t.beside, "the cut before a short rest moves back");
    }
    {
        // A first part on a finer grid (8192) before wider ones (16384): a waiting request's first turn stays where one grid of 8192
        // has it, and the parts behind it are as long as the model's chunk.
        const auto plan = [](int64_t at, int64_t end, bool first, int alone_rows = 16384) {
            return plan_prompt_grid(at, end, true, false, 4096, alone_rows, kInf, false, 0, 0, 8192, first);
        };
        const PromptGridSlice a = plan(0, 40000, true), b = plan(8192, 40000, false), c = plan(24576, 40000, false);
        check(a.end == 8192 && a.next_n == 16384, "the first part ends on the finer grid and looks ahead a whole wide part");
        check(b.end == 24576 && b.next_n == 40000 - 24576, "a part behind the first holds the model's chunk");
        check(c.end == 40000 && c.next_n == 0, "the last part ends with the text");
        check(plan(0, 15435, true).end == 8192 && plan(8192, 15435, false).end == 15435, "a prompt under two chunks keeps its two parts");
        check(plan(7148, 40000, true).end == 8192, "a read behind a cached prefix ends its first part at the next line");
        check(plan(10000, 40000, false).end == 24576, "a part that starts off the grid ends on it, within the model's chunk");
        const PromptGridSlice r = plan_prompt_grid(0, 40000, true, true, 4096, 16384, kInf, false, 0, 0, 8192, true);
        check(r.end == 4096 && r.between, "beside running slots the parts stay on the window grid");
        // a wide part may be given up for a request that comes while it is read; the part after it ends on the finer grid and may not
        check(!part_may_drop(a, 0, 8192, false) && part_may_drop(b, 8192, 8192, false) && part_may_drop(c, 24576, 8192, false),
              "only a part longer than the finer grid's is given up");
        const PromptGridSlice d = plan(8192, 40000, true);
        check(d.end == 16384 && !part_may_drop(d, 8192, 8192, false), "the read gets on by a part of the finer grid after that");
        check(!part_may_drop(r, 0, 8192, true) && !part_may_drop(b, 8192, 0, false), "not beside running slots, not without a finer grid");
        // with both grids equal (--reproducible) every read is cut as on the one grid, wherever it starts
        bool same = true;
        for (int64_t at = 0; at < 40000; at += 509)
            for (int64_t end : {at + 1, at + 8192, at + 16384, int64_t{40000 + 8192}})
                for (bool first : {false, true}) {
                    const PromptGridSlice x = plan_prompt_grid(at, end, true, false, 4096, 8192, kInf), y = plan(at, end, first, 8192);
                    same = same && x.grid == y.grid && x.end == y.end && x.next_n == y.next_n;
                }
        check(same, "a finer grid equal to the wide one changes no part");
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
    using basalt::program::serve::join_read_tail;
    for (int width : {2, 4, 8, 16}) {
        for (int len = 1; len <= width * 3; ++len) {
            int calls = 0, at = 0;
            while (at < len - 1 && !join_read_tail(at, len - 1, len, width, 1)) {
                at += std::min(width, len - 1 - at);
                ++calls;
            }
            check(len - at <= width && calls + 1 == (len + width - 1) / width, "read: minimal passes including reply");
        }
    }
    check(!join_read_tail(8, 9, 12, 8, 1), "read: no fold at intermediate checkpoint");
    check(!join_read_tail(8, 9, 10, 8, 0), "read: no reply window");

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

