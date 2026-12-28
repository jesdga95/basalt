// tests/program/decode_gaps_test.cpp - the decode-gap warnings (decode_gaps.hpp): the cause picker with every cause
// the largest once and `other` as the remainder, a batch round's other work and its other groups' offload, the
// records that count nothing, the counters that run with gap warnings off, the per-(slot, cause) line limit and its
// suppressed count, `all`, the 1000 lines an hour, their capped line and the next hour's dropped count, the kv gaps
// that count but never speak, the request summaries, the parts difference over a window, the exact XGAP text and its
// due rule.
#include "decode_gaps.hpp"

#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

GapClock::time_point tp(int64_t ms) { return GapClock::time_point(std::chrono::milliseconds(ms)); }

/// A record over the 50 ms bar whose cause is `other` unless the test changes the fields.
WindowRecord rec(int slot, double gap_ms, GapClock::time_point t) {
    WindowRecord r;
    r.slot = slot;
    r.site = "decode_window";
    r.emitted = t;
    r.gap_ms = gap_ms;
    r.window_ms = 20;
    r.emit_ms = 1;
    return r;
}

void pick_causes() {
    WindowRecord r;
    r.gap_ms = 100;
    r.window_ms = 60;
    CHECK(pick_cause(r) == GapCause::window_gpu);   // the only positive part besides other (40)
    r.have_parts = true;
    r.window_ms = 100;                              // window_gpu 30, cpu_offload 70
    r.parts.cpu_offload_ms = 70;
    r.kv_ms = 5;
    r.emit_ms = 5;
    r.idle_ms = 2;
    r.command_ms = 2;                               // sum 114 over a 100 gap: no remainder
    CHECK(pick_cause(r) == GapCause::cpu_offload);
    r.have_parts = false;   // without parts the offload is not split off: all of it is window_gpu
    CHECK(pick_cause(r) == GapCause::window_gpu);
    r.have_parts = true;
    r.window_ms = 10;
    r.parts.cpu_offload_ms = 0;
    r.kv_ms = 60;                                   // sum 72, other 28
    CHECK(pick_cause(r) == GapCause::kv);
    r.kv_ms = 0;
    r.emit_ms = 60;
    CHECK(pick_cause(r) == GapCause::emit);
    r.emit_ms = 0;
    r.idle_ms = 60;
    CHECK(pick_cause(r) == GapCause::idle);
    r.idle_ms = 0;
    r.command_ms = 60;
    CHECK(pick_cause(r) == GapCause::command);
    r = WindowRecord{};
    r.gap_ms = 300;
    r.window_ms = 50;
    r.command_ms = 10;
    CHECK(pick_cause(r) == GapCause::other);        // 240 of the 300 belong to none of the parts
    r.gap_ms = 60;                                  // sum >= gap: a remainder of 0 or less never wins
    CHECK(pick_cause(r) == GapCause::window_gpu);
    WindowRecord t;                                 // ties go to the earlier name
    t.gap_ms = 100;
    t.window_ms = 50;
    t.command_ms = 50;                              // other 0
    CHECK(pick_cause(t) == GapCause::window_gpu);
    t.command_ms = 0;                               // other 50, tied with window_gpu
    CHECK(pick_cause(t) == GapCause::window_gpu);
    WindowRecord z;                                 // all parts zero with have_parts: the same causes as without parts
    z.gap_ms = 100;
    z.window_ms = 60;
    z.have_parts = true;
    CHECK(pick_cause(z) == GapCause::window_gpu);
    z.gap_ms = 300;
    z.window_ms = 50;
    z.command_ms = 10;
    CHECK(pick_cause(z) == GapCause::other);
    z.parts.side_gpu_wait_ms = 500;                 // side work overlaps the window but is never its time
    z.parts.side_cpu_ms = 500;
    CHECK(pick_cause(z) == GapCause::other);        // numbers this large change nothing
    z.window_ms = 60;
    z.command_ms = 0;
    z.kv_ms = 200;
    CHECK(pick_cause(z) == GapCause::kv);           // nor on another cause
}

void batch_rounds() {
    GapWarnings h;   // off, bar 50: three slots share every 75 ms round, 25 ms of it each slot's own window
    for (int round = 0; round < 3; ++round)
        for (int slot = 0; slot < 3; ++slot) {
            WindowRecord r;
            r.slot = slot;
            r.site = "batch_window";
            r.emitted = tp(100 * (round * 3 + slot));
            r.gap_ms = 75;
            r.window_ms = 25;
            r.round_ms = 50;
            r.emit_ms = 0.9;   // every slot's token line written since the slot's previous emit
            r.round_offload_ms = 0;   // parts unknown here: 0 leaves every cause of a plain round standing
            CHECK(h.on_window(r));
            CHECK(pick_cause(r) == GapCause::window_gpu);   // the round's other work is GPU time too: the whole gap
        }
    CHECK(h.counts(GapCause::window_gpu) == 9);
    CHECK(h.counts(GapCause::other) == 0);
    WindowRecord s;   // the same record without the round's work: the remainder is `other` again
    s.gap_ms = 75;
    s.window_ms = 25;
    s.round_ms = 0;
    s.emit_ms = 0.9;
    CHECK(pick_cause(s) == GapCause::other);
    WindowRecord c;   // chains that overlap count more offload than the window's wall time: credited up to window_ms only
    c.have_parts = true;
    c.gap_ms = 50;
    c.window_ms = 25;
    c.parts.cpu_offload_ms = 40;
    CHECK(pick_cause(c) == GapCause::cpu_offload);   // 25 credited (the 25 remainder ties, the earlier name wins), not window_gpu
    c.gap_ms = 55;
    c.command_ms = 30;                               // between the credited 25 and the counted 40
    CHECK(pick_cause(c) == GapCause::command);       // ... so the 40 never carries a gap on its own
    WindowRecord o;   // a round whose other group computed CPU experts: its offload is host work inside round_ms too
    o.have_parts = true;
    o.gap_ms = 110;
    o.window_ms = 25;
    o.round_ms = 80;
    o.parts.cpu_offload_ms = 5;
    o.round_offload_ms = 75;
    CHECK(pick_cause(o) == GapCause::cpu_offload);   // 5 + 75 credited, the GPU keeps 25 of the 110: not the other group's window
    o.round_offload_ms = 0;
    CHECK(pick_cause(o) == GapCause::window_gpu);    // without it the round's other work is GPU time again
    o.window_ms = 100;
    o.parts.cpu_offload_ms = 0;
    o.round_offload_ms = 200;                        // more offload than the round's wall time: credited up to round_ms
    CHECK(pick_cause(o) == GapCause::window_gpu);    // the GPU keeps its own 100, the offload its 80
    o.window_ms = 25;
    o.round_offload_ms = 75;
    o.have_parts = false;                            // parts unknown: the round's offload is not split off either
    CHECK(pick_cause(o) == GapCause::window_gpu);
    GapWarnings w;
    w.configure(true);
    WindowRecord v;   // a batch round's warning line carries the round's work
    v.slot = 2;
    v.site = "batch_window";
    v.emitted = tp(0);
    v.gap_ms = 75;
    v.window_ms = 25;
    v.round_ms = 50;
    v.emit_ms = 0.9;
    CHECK(w.on_window(v));
    const std::vector<std::string> l = w.take_lines();
    CHECK(l.size() == 1 && !l.empty() && l[0].find("round_ms=50.0") != std::string::npos);
}

void counted_or_not() {
    GapWarnings h;   // off by default, bar 50
    WindowRecord x = rec(0, 100, tp(0));
    x.excluded = true;
    CHECK(!h.on_window(x));
    CHECK(h.counts(GapCause::other) == 0 && h.gap_max_ms() == 0 && h.last_gap_ms(0) == -1 && h.take_lines().empty());
    CHECK(!h.on_window(rec(0, -1, tp(0))));   // no previous emit
    CHECK(h.last_gap_ms(0) == -1);
    CHECK(!h.on_window(rec(99, 100, tp(0))));   // a slot outside the tables
    CHECK(h.counts(GapCause::other) == 0);

    CHECK(h.on_window(rec(0, 100, tp(0))));   // over the bar: counted with gap warnings off
    CHECK(h.counts(GapCause::other) == 1 && h.gap_max_ms() == 100 && h.last_gap_ms(0) == 100);
    CHECK(h.take_lines().empty());            // ... but no line
    CHECK(!h.on_window(rec(0, 49.9, tp(10))));   // under the bar: only the slot's last gap moves
    CHECK(h.counts(GapCause::other) == 1 && h.last_gap_ms(0) == 49.9);
}

void lines_and_limits() {
    GapWarnings h;
    h.configure(true);
    WindowRecord r = rec(0, 200, tp(1000));
    r.window_ms = 120;
    r.emit_ms = 10;
    r.have_parts = true;
    r.parts.cpu_offload_ms = 30;
    r.parts.gpu_wait_ms = 85;   // window_gpu 90, other 70
    r.parts.host_ms = 7;
    r.parts.launch_ms = 3;
    r.parts.side_gpu_wait_ms = 12;
    r.parts.side_cpu_ms = 4;
    CHECK(h.on_window(r));
    const std::vector<std::string> l = h.take_lines();
    CHECK(l.size() == 1);
    CHECK(l.empty() ||
          l[0] == "basalt gap: warning: slot=0 cause=window_gpu gap_ms=200.0 bar_ms=50 site=decode_window "
                  "window_ms=120.0 round_ms=0.0 emit_ms=10.0 kv_ms=0.0 idle_ms=0.0 command_ms=0.0 gpu_wait_ms=85.0 "
                  "cpu_offload_ms=30.0 host_ms=7.0 launch_ms=3.0 side_gpu_wait_ms=12.0 side_cpu_ms=4.0 "
                  "t=1000 suppressed=0\n");
    WindowRecord s = rec(0, 100, tp(1500));
    s.window_ms = 100;   // cause window_gpu again: the same (slot, cause) pair as the line above
    CHECK(h.on_window(s));
    CHECK(h.take_lines().empty());
    CHECK(h.counts(GapCause::window_gpu) == 2);  // the dropped gap was still counted
    s.emitted = tp(2000);                        // 1 s on: the line says what it suppressed
    CHECK(h.on_window(s));
    const std::vector<std::string> l2 = h.take_lines();
    CHECK(l2.size() == 1 && !l2.empty() && l2[0].find("suppressed=1\n") != std::string::npos);
    s.emitted = tp(3000);   // ... and the count is reset
    CHECK(h.on_window(s));
    const std::vector<std::string> l3 = h.take_lines();
    CHECK(l3.size() == 1 && !l3.empty() && l3[0].find("suppressed=0\n") != std::string::npos);
    CHECK(h.on_window(rec(1, 100, tp(3000))));   // another slot: not limited by slot 0's line
    std::vector<std::string> l4 = h.take_lines();
    CHECK(l4.size() == 1 && !l4.empty() && l4[0].find("slot=1 ") != std::string::npos);
    WindowRecord e = rec(0, 100, tp(3000));
    e.window_ms = 5;
    e.emit_ms = 100;   // cause emit: not limited by the (0, other) line
    CHECK(h.on_window(e));
    l4 = h.take_lines();
    CHECK(l4.size() == 1 && !l4.empty() && l4[0].find("cause=emit") != std::string::npos);
    WindowRecord k = rec(0, 100, tp(4000));
    k.window_ms = 5;
    k.kv_ms = 90;   // cause kv: counted, never a line
    CHECK(h.on_window(k) && h.counts(GapCause::kv) == 1);
    CHECK(h.take_lines().empty());
}

void all_and_cap() {
    GapWarnings h;
    h.configure(true, 50, true);
    CHECK(h.on_window(rec(0, 100, tp(0))));
    CHECK(h.on_window(rec(0, 100, tp(10))));   // `all` lifts the per-slot limit
    CHECK(h.take_lines().size() == 2);
    int over = 2;
    for (int i = 2; i < GapWarnings::kHourCap; ++i)
        if (h.on_window(rec(i % GapWarnings::kMaxSlots, 100, tp(i)))) ++over;
    CHECK(over == GapWarnings::kHourCap);
    CHECK(h.take_lines().size() == (size_t) GapWarnings::kHourCap - 2);   // the budget is 1000 lines an hour
    CHECK(h.on_window(rec(0, 100, tp(5000))));   // still within the hour: one capped line, then silence
    const std::vector<std::string> l = h.take_lines();
    CHECK(l.size() == 1 && !l.empty() && l[0] == "basalt gap: warning: gap warnings capped for this hour\n");
    CHECK(h.on_window(rec(0, 100, tp(6000))));   // dropped by the cap, counted for the hour's turn
    CHECK(h.take_lines().empty());
    CHECK(h.counts(GapCause::other) == GapWarnings::kHourCap + 2);   // but counting goes on
    CHECK(h.on_window(rec(0, 100, tp(GapWarnings::kHourMs))));   // the hour turns: first the dropped count, then its line
    const std::vector<std::string> l2 = h.take_lines();
    CHECK(l2.size() == 2);
    CHECK(l2.size() == 2 && l2[0] == "basalt gap: warning: gap warnings: 1 lines suppressed in the last hour\n");
    CHECK(l2.size() == 2 && l2[1].find("slot=0 ") != std::string::npos && l2[1].find("t=3600000 ") != std::string::npos);
    CHECK(h.on_window(rec(0, 100, tp(2 * GapWarnings::kHourMs))));   // an hour that never hit the cap: no report
    const std::vector<std::string> l3 = h.take_lines();
    CHECK(l3.size() == 1 && !l3.empty() && l3[0].find("lines suppressed") == std::string::npos &&
          l3[0].find("slot=0 ") != std::string::npos);
}

void request_summaries() {
    GapWarnings h;
    h.configure(true);
    CHECK(h.take_request_summary(0).empty());
    h.request_begin(0);
    CHECK(h.take_request_summary(0).empty());
    CHECK(h.on_window(rec(0, 100, tp(0))));   // cause other
    WindowRecord k = rec(0, 80, tp(100));
    k.window_ms = 5;
    k.kv_ms = 70;   // cause kv
    CHECK(h.on_window(k));
    CHECK(!h.on_window(rec(0, 20, tp(200))));   // under the bar: not in the request tally
    CHECK(h.take_request_summary(0) ==
          "basalt gap: warning: summary slot=0 over_bar=2 gap_max_ms=100.0 window_gpu=0 cpu_offload=0 kv=1 "
          "emit=0 idle=0 command=0 other=1\n");
    CHECK(h.take_request_summary(0).empty());   // taking it resets the tally: it prints once
    CHECK(h.take_request_summary(1).empty());   // per slot
    h.request_begin(0);
    CHECK(h.take_request_summary(0).empty());   // a new request starts from zero
    h.configure(false);
    CHECK(h.on_window(rec(2, 100, tp(300))));
    CHECK(h.take_request_summary(2).empty());   // gap warnings off: no summary
}

void parts_difference() {
    basalt::core::WindowParts before{};
    before.gpu_wait_ms = 100;
    before.cpu_offload_ms = 40;
    before.host_ms = 60;
    before.launch_ms = 20;
    before.side_gpu_wait_ms = 10;
    before.side_cpu_ms = 8;
    const basalt::core::WindowParts d1 = parts_diff(basalt::core::WindowParts{}, before);   // a smaller total: reset
    CHECK(d1.gpu_wait_ms == 0 && d1.cpu_offload_ms == 0 && d1.host_ms == 0 && d1.launch_ms == 0 &&
          d1.side_gpu_wait_ms == 0 && d1.side_cpu_ms == 0);
    basalt::core::WindowParts now = before;
    now.gpu_wait_ms = 130;
    now.cpu_offload_ms = 10;   // below before: the model reset it, the window starts from the newer value
    now.host_ms = 75;
    now.launch_ms = 5;         // below before too
    now.side_gpu_wait_ms = 25;
    now.side_cpu_ms = 3;       // below before: reset like the others
    const basalt::core::WindowParts d2 = parts_diff(now, before);
    CHECK(d2.gpu_wait_ms == 30 && d2.cpu_offload_ms == 10 && d2.host_ms == 15 && d2.launch_ms == 5 &&
          d2.side_gpu_wait_ms == 15 && d2.side_cpu_ms == 3);
}

void xgap_text() {
    GapWarnings e;
    CHECK(e.xgap_line(tp(5), tp(1), 0, 0) ==
          "XGAP v=1 enabled=0 bar_ms=50 now_ms=5 start_ms=1 "
          "counts=window_gpu:0,cpu_offload:0,kv:0,emit:0,idle:0,command:0,other:0 "
          "gap_max_ms=0.0 decode_busy_s=0.000 decode_tokens=0 last=- slots=-\n");

    GapWarnings h;
    h.configure(true);
    WindowRecord r;
    r.slot = 0;
    r.site = "decode_window";
    r.emitted = tp(1000);
    r.gap_ms = 120;
    r.window_ms = 100;
    r.emit_ms = 5;
    r.idle_ms = 3;
    r.command_ms = 2;   // window_gpu 100, other 10
    CHECK(h.on_window(r));
    WindowRecord g = r;
    g.slot = 3;
    g.emitted = tp(1100);
    g.gap_ms = 10;   // under the bar: only its last gap shows
    CHECK(!h.on_window(g));
    CHECK(h.xgap_line(tp(2000), tp(0), 0.5, 10) ==
          "XGAP v=1 enabled=1 bar_ms=50 now_ms=2000 start_ms=0 "
          "counts=window_gpu:1,cpu_offload:0,kv:0,emit:0,idle:0,command:0,other:0 "
          "gap_max_ms=120.0 decode_busy_s=0.500 decode_tokens=10 "
          "last=0:1000:120.0:window_gpu:decode_window slots=0:120.0,3:10.0\n");
    GapWarnings f;   // bar_ms is printed with %g: a fractional bar shows whole, 50 still prints as 50
    f.configure(true, 12.5);
    CHECK(f.xgap_line(tp(1), tp(0), 0, 0).find(" bar_ms=12.5 ") != std::string::npos);
    f.configure(true, 50);
    CHECK(f.xgap_line(tp(1), tp(0), 0, 0).find(" bar_ms=50 ") != std::string::npos);
}

void due_rule() {
    GapWarnings h;
    CHECK(h.xgap_due(tp(0)));                  // the first call
    CHECK(h.on_window(rec(0, 100, tp(100))));   // the counts move...
    CHECK(!h.xgap_due(tp(200)));               // ... but less than a second since the last line
    CHECK(h.xgap_due(tp(1200)));               // a second since the last line, and moved
    CHECK(!h.xgap_due(tp(1700)));              // less than a second since the last line
    CHECK(!h.xgap_due(tp(2300)));              // a second since the last line, but nothing moved since it
    CHECK(h.on_window(rec(1, 100, tp(2300))));  // the counts move again
    CHECK(h.xgap_due(tp(3400)));               // a second since the last line, and moved
    WindowRecord u = rec(0, 10, tp(3500));      // a judged window under the bar moves the gauge too
    CHECK(!h.on_window(u));
    CHECK(h.xgap_due(tp(4400)));               // so its slots= line is due a second later
    u.excluded = true;
    u.emitted = tp(4500);                       // an excluded record judges nothing
    CHECK(!h.on_window(u));
    CHECK(!h.xgap_due(tp(5600)));              // a second since the last line, but nothing judged since it
}

}  // namespace

int main() {
    pick_causes();
    batch_rounds();
    counted_or_not();
    lines_and_limits();
    all_and_cap();
    request_summaries();
    parts_difference();
    xgap_text();
    due_rule();
    if (g_fail) return 1;
    std::printf("decode_gaps_test: all passed\n");
    return 0;
}
