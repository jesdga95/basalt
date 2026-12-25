// src/models/mistral5/draft_batch_collect_test.cpp - checks draft_batch pending-draft cleanup and history flushing on
// settle and flush failures, including retrying the first slot after a second-slot settle fault.
#include "models/mistral5/draft_batch_collect.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using basalt::models::mistral5::collect_draft_batch;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

struct TestResult {
    bool is_ok = true;
    std::string message;
    bool ok() const { return is_ok; }
};

struct Slot {
    int pending = 0;
    int queued = 0;
    int flushed = 0;
    bool settled = false;
    bool fail_ready = false;
    int want = 3;
};

struct Harness {
    bool hist_on = true;
    std::vector<Slot*> on;
    std::vector<int> queued;

    TestResult run(const std::vector<Slot*>& slots, bool fail_flush, const char* flush_err = "flush failed") {
        on.clear();
        queued.clear();
        hist_on = true;
        return collect_draft_batch<TestResult>(
            (int) slots.size(),
            [&](int i) -> TestResult {
                Slot* s = slots[(size_t) i];
                s->pending = 0;
                if (s->fail_ready) return {false, "mistral5: second slot settle failed"};
                if (s->want == 0) return {};
                if (!s->settled) {
                    s->settled = true;
                    s->queued += 1;
                    queued.push_back(i);
                }
                on.push_back(s);
                s->pending = s->want;
                return {};
            },
            [&](std::string& herr) {
                hist_on = false;
                if (fail_flush) {
                    herr = flush_err;
                    return false;
                }
                for (int idx : queued) slots[(size_t) idx]->flushed += 1;
                queued.clear();
                return true;
            },
            [&] {
                for (Slot* s : on) s->pending = 0;
                on.clear();
            },
            [](const std::string& herr) {
                return TestResult{false, "mistral5: the drafter: " + herr};
            });
    }
};
}  // namespace

int main() {
    // Clean single-slot control.
    Slot ctrl;
    Harness h_ctrl;
    const TestResult r_ctrl = h_ctrl.run({&ctrl}, false);
    check(r_ctrl.ok(), "control ok");
    check(ctrl.pending == 3 && ctrl.flushed == 1 && !h_ctrl.hist_on && h_ctrl.on.size() == 1, "control state");

    // Two-slot fault: second slot fails draft_ready while flush succeeds, then retry first slot against clean control.
    Slot s0, s1;
    s1.fail_ready = true;
    Harness h_fault;
    const TestResult r_fault = h_fault.run({&s0, &s1}, false);
    check(!r_fault.ok() && r_fault.message == "mistral5: second slot settle failed", "second-slot error returned");
    check(s0.pending == 0 && s1.pending == 0, "pending cleared after second-slot failure");
    check(s0.flushed == 1 && s1.flushed == 0, "first slot history flushed, second untouched");
    check(!h_fault.hist_on && h_fault.on.empty(), "collection closed and on list cleared");

    const TestResult r_retry = h_fault.run({&s0}, false);
    check(r_retry.ok(), "retry first slot ok");
    check(s0.pending == ctrl.pending && s0.flushed == ctrl.flushed && s0.queued == ctrl.queued,
          "retried first slot matches clean control");

    // Two-slot double fault: second slot fails draft_ready AND history_flush fails.
    Slot d0, d1;
    d1.fail_ready = true;
    Harness h_both;
    const TestResult r_both = h_both.run({&d0, &d1}, true, "cuda error");
    check(!r_both.ok(), "double fault fails");
    check(r_both.message.find("second slot settle failed") != std::string::npos, "double fault keeps settle error");
    check(r_both.message.find("cuda error") != std::string::npos, "double fault keeps flush error");
    check(d0.pending == 0 && d1.pending == 0, "pending cleared after double fault");
    check(!h_both.hist_on && h_both.on.empty(), "double fault clears collection state");

    // Flush-only fault after both slots succeed draft_ready.
    Slot f0, f1;
    Harness h_flush;
    const TestResult r_flush = h_flush.run({&f0, &f1}, true, "bad flush");
    check(!r_flush.ok() && r_flush.message == "mistral5: the drafter: bad flush", "flush-only error returned");
    check(f0.pending == 0 && f1.pending == 0, "pending cleared after flush-only failure");
    check(!h_flush.hist_on && h_flush.on.empty(), "flush-only clears collection state");

    // Happy path with a skipped k == 0 slot.
    Slot z0, ok1, ok2;
    z0.want = 0;
    ok2.want = 2;
    Harness h_ok;
    const TestResult r_ok = h_ok.run({&z0, &ok1, &ok2}, false);
    check(r_ok.ok(), "happy path ok");
    check(z0.pending == 0 && ok1.pending == 3 && ok2.pending == 2, "happy path pending counts");
    check(z0.flushed == 0 && ok1.flushed == 1 && ok2.flushed == 1, "happy path flushed counts");
    check(h_ok.on.size() == 2 && !h_ok.hist_on, "happy path active list");

    // Shared host staging slot ranges remain disjoint across interleaved batch and history wraps.
    constexpr int kTestStage = 4;
    using basalt::models::mistral5::batch_io_slot_offset;
    using basalt::models::mistral5::kBatchIoPlanes;
    using basalt::models::mistral5::kHistoryIoPlanes;
    check(kHistoryIoPlanes == 2 && kBatchIoPlanes >= kHistoryIoPlanes, "history copy stays two planes within slot stride");
    for (int rows : {1, 16, 64, 128}) {
        const size_t total = batch_io_slot_offset(kTestStage, rows);
        struct Range {
            int slot;
            size_t begin, end;
        };
        std::vector<Range> active(kTestStage);
        bool have[kTestStage] = {};
        for (int step = 0; step < 2 * kTestStage; ++step) {
            const int slot = step % kTestStage;
            // Interleave history (2 planes), unadapted batch (2 planes), and adapted batch (3 planes).
            const int planes = (step % 3 == 2) ? kBatchIoPlanes : kHistoryIoPlanes;
            const size_t begin = batch_io_slot_offset(slot, rows);
            const size_t end = begin + (size_t) planes * (size_t) rows;
            check(end <= total, "slot range fits inside allocated staging buffer");
            for (int other = 0; other < kTestStage; ++other) {
                if (other == slot || !have[other]) continue;
                check(end <= active[(size_t) other].begin || active[(size_t) other].end <= begin,
                      "active staging slot ranges do not overlap across wrap");
            }
            if (step >= kTestStage) check(begin == active[(size_t) slot].begin, "wrapped slot reuses its own base offset");
            active[(size_t) slot] = {slot, begin, end};
            have[slot] = true;
        }
    }

    if (g_fail) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
