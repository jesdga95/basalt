// src/models/mistral5/experts_learn_test.cpp - TierExperts learn/refill/drain ordering (CPU only):
// pins per-group merge fencing under file-backed refills, final async-read completion before draining promotions,
// that a failed last-layer read (or earlier read / merge fence failure) latches the error without draining
// queued promotions, and the order a visit's jobs are computed in while their experts are read.
#include "models/mistral5/experts_learn.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {
using basalt::models::mistral5::compute_as_landed;
using basalt::models::mistral5::learn_and_issue_ordered;
using basalt::models::mistral5::learn_layers_ordered;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

void test_staged_copy_ranges() {
    // Staging starts at layer 6, inside [4, 8). The prefix can use event 1.
    // The staged writes, including layers 6 and 7, must wait for event 2.
    using Transfer = std::array<int, 3>;   // first layer, exclusive end, merge event
    std::vector<Transfer> transfers;
    int first_staged = 10;
    const bool ok = learn_and_issue_ordered(
        10, 4,
        [&](std::string&) {
            first_staged = 6;
            return true;
        },
        [&](int l, int group) {
            const auto range = basalt::models::mistral5::copy_range(l, group, 10, 4, first_staged);
            if (range.end > l) transfers.push_back({l, range.end, range.event});
        },
        [](const std::string&) { check(false, "staging succeeds"); });
    check(ok && transfers == std::vector<Transfer>{{0, 4, 0}, {4, 6, 1}, {6, 10, 2}},
          "a staged suffix splits a merge group and waits for the partial final group");

    // Include an incomplete final group and both sentinel values used when no eviction is staged.
    bool once = true, fenced = true;
    for (const int layers : {1, 27, 28}) {
        for (const int per_event : {1, 4}) {
            for (int first = 0; first <= layers + 1; ++first) {
                int next = 0;
                for (int l = 0; l < layers; ++l) {
                    const auto range = basalt::models::mistral5::copy_range(l, l / per_event, layers, per_event, first);
                    if (range.end == l) continue;
                    once &= l == next && range.end > l && range.end <= layers;
                    for (int i = l; i < range.end; ++i)
                        fenced &= range.event == (i < first ? i : layers - 1) / per_event;
                    next = range.end;
                }
                once &= next == layers;
            }
        }
    }
    check(once, "staged and ordinary transfers cover each layer exactly once");
    check(fenced, "only the staged suffix waits for the final merge outside its group");
}

struct Trace {
    std::vector<std::string> events;
    std::vector<std::pair<int, int>> issued;
    std::string failed_err;
    int fail_calls = 0;
    int await_calls = 0;
    int sync_calls = 0;
    int queued_promotions = 0;
};

// 1. Overlapped refill happy path with both per-layer events (layers_per_event=1) and grouped events (layers_per_event=4):
// each group fences once before its first active layer's lookup, empty layers skip the fence, and await_reads completes
// after the last active layer and strictly before any promotion drains via issue_after.
void test_overlapped_happy_path(int layers_per_event) {
    constexpr int kLayers = 6;
    Trace tr;
    bool read_in_flight = false;
    const bool ok = learn_and_issue_ordered(
        kLayers, layers_per_event,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, layers_per_event, /*refill=*/true, /*wait_merge=*/true,
                [](int l) { return l != 2; },   // layer 2 has no choices
                [&](int group, std::string&) {
                    ++tr.sync_calls;
                    tr.events.push_back("sync:" + std::to_string(group));
                    return true;
                },
                [&](int l, std::string&) {
                    if (read_in_flight) tr.events.push_back("await_prev:" + std::to_string(l));
                    tr.events.push_back("learn:" + std::to_string(l));
                    read_in_flight = true;
                    ++tr.queued_promotions;
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    read_in_flight = false;
                    tr.events.push_back("await_final");
                    return true;
                },
                err);
        },
        [&](int l, int group) {
            check(!read_in_flight, "issue_after never runs while a file read is still in flight");
            tr.issued.emplace_back(l, group);
            tr.events.push_back("issue:" + std::to_string(l));
        },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(ok && tr.fail_calls == 0 && tr.await_calls == 1, "happy path completes with one final await_reads");
    check(tr.issued.size() == (size_t) kLayers, "happy path drains promotions for every layer");
    if (layers_per_event == 1) {
        check(tr.sync_calls == 5, "per-layer events sync once per non-empty layer (5 of 6)");
    } else {
        check(tr.sync_calls == 2, "grouped events (4) sync once per non-empty group (groups 0 and 1)");
    }
    // Verify causal order: sync(g) < learn(l) < await_final < issue(0).
    auto pos = [&](const std::string& tag) -> int {
        for (size_t i = 0; i < tr.events.size(); ++i)
            if (tr.events[i] == tag) return (int) i;
        return -1;
    };
    const int p_await = pos("await_final");
    const int p_issue0 = pos("issue:0");
    check(p_await >= 0 && p_issue0 > p_await, "final await_reads lands before the first issue_after");
    for (int l = 0; l < kLayers; ++l) {
        if (l == 2) continue;
        const int p_sync = pos("sync:" + std::to_string(l / layers_per_event));
        const int p_learn = pos("learn:" + std::to_string(l));
        check(p_sync >= 0 && p_sync < p_learn && p_learn < p_await,
              "layer lookup runs after its merge group fence and before final await_reads");
    }
}

// 2. Failed last-layer read before promotions are drained:
// earlier layers and the last layer succeed in lookup() (starting the last layer's async read and queuing promotions),
// then final await_reads() fails. The error must latch via fail_fn and zero issue_after calls may run.
void test_failed_last_layer_read_blocks_drain() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, /*layers_per_event=*/1,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 1, /*refill=*/true, /*wait_merge=*/true, [](int) { return true; },
                [&](int, std::string&) {
                    ++tr.sync_calls;
                    return true;
                },
                [&](int l, std::string&) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    ++tr.queued_promotions;   // including layer kLayers-1 queuing a promotion on its reading slot
                    return true;
                },
                [&](std::string& e) {
                    ++tr.await_calls;
                    e = "cannot read an expert from the pack";
                    return false;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(!ok, "failed last-layer read fails learn_and_issue_ordered");
    check(tr.queued_promotions == kLayers, "all layers including the last queued promotions before the final await");
    check(tr.await_calls == 1, "final await_reads was called after the last layer");
    check(tr.fail_calls == 1 && tr.failed_err == "cannot read an expert from the pack",
          "failed last-layer read latches the read error");
    check(tr.issued.empty(), "failed last-layer read drains zero promotions");
}

// 3. Failed mid-loop lookup (e.g. awaiting the previous layer's async read inside read_misses) stops immediately
// and drains zero promotions.
void test_failed_mid_loop_read_blocks_drain() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, 1,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 1, /*refill=*/true, /*wait_merge=*/true, [](int) { return true; },
                [](int, std::string&) { return true; },
                [&](int l, std::string& e) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    if (l == 2) {
                        e = "cannot read an expert from the pack";
                        return false;
                    }
                    ++tr.queued_promotions;
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    return true;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(!ok && tr.events.size() == 3, "mid-loop read failure stops before layer 3");
    check(tr.await_calls == 0, "mid-loop read failure returns without calling trailing await_reads");
    check(tr.fail_calls == 1 && tr.failed_err == "cannot read an expert from the pack",
          "mid-loop read failure latches the read error");
    check(tr.issued.empty(), "mid-loop read failure drains zero promotions");
}

// 4. Failed merge fence stops before lookup() can overwrite any RAM slot in that group and drains zero promotions.
void test_failed_merge_fence_blocks_drain() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, 1,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 1, /*refill=*/true, /*wait_merge=*/true, [](int) { return true; },
                [&](int group, std::string& e) {
                    if (group == 1) {
                        e = "merge fence: invalid event";
                        return false;
                    }
                    return true;
                },
                [&](int l, std::string&) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    return true;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(!ok && tr.events.size() == 1 && tr.events[0] == "learn:0",
          "failed merge fence stops before running lookup on layer 1");
    check(tr.fail_calls == 1 && tr.failed_err == "merge fence: invalid event", "failed merge fence latches error");
    check(tr.issued.empty(), "failed merge fence drains zero promotions");
}

// 5. Non-refill path (all experts in GPU/RAM): zero merge fences and zero await_reads inside learn.
void test_no_refill_skips_fences_and_await() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, 4,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 4, /*refill=*/false, /*wait_merge=*/true, [](int) { return true; },
                [&](int, std::string&) {
                    ++tr.sync_calls;
                    return true;
                },
                [&](int l, std::string&) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    return true;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(ok && tr.sync_calls == 0 && tr.await_calls == 0, "non-refill path skips merge fences and await_reads");
    check(tr.issued.size() == (size_t) kLayers && tr.fail_calls == 0, "non-refill path drains all layers");
}

// 6. prompt_begin path (wait_merge=false, refill=true): skips merge fences, awaits the final read, and fails cleanly
// before ready()/settle() if the last-layer read fails.
void test_prompt_begin_no_merge_fence_and_last_read_failure() {
    constexpr int kLayers = 3;
    int syncs = 0, awaits = 0;
    std::string err;
    const bool ok = learn_layers_ordered(
        kLayers, 1, /*refill=*/true, /*wait_merge=*/false, [](int) { return true; },
        [&](int, std::string&) {
            ++syncs;
            return true;
        },
        [](int, std::string&) { return true; },
        [&](std::string& e) {
            ++awaits;
            e = "cannot read an expert from the pack";
            return false;
        },
        err);
    check(!ok && syncs == 0 && awaits == 1 && err == "cannot read an expert from the pack",
          "prompt_begin path skips merge fences and surfaces failed last-layer read");
}

// 7. A visit's jobs while some of their experts are read: `lands` has the experts that land at each wait, ~e for one whose
// read fails. Those in RAM are computed before the first wait, and each late expert's jobs together, once, when it has landed.
void test_visit_jobs(const std::vector<std::vector<int>>& lands, const std::vector<std::vector<int>>& want, const char* what) {
    struct Job {
        int id = 0;
        const int* blob = nullptr;
    };
    const std::vector<int> needs = {3, 1, 0, 2, 1, 4, 3, 5};   // the expert of each job: two jobs for 1 and for 3
    constexpr int kExperts = 6;
    std::vector<Job> jobs;
    for (int i = 0; i < (int) needs.size(); ++i) jobs.push_back({i, nullptr});
    std::vector<int> job_miss = needs;
    const int places[kExperts] = {};
    bool reading[kExperts] = {}, landed[kExperts];
    for (const auto& batch : lands)
        for (const int e : batch) reading[e < 0 ? ~e : e] = true;
    std::vector<std::vector<int>> ran;   // per run of the pool: the jobs, in order of their number
    size_t waits = 0;
    bool there = true;
    const bool ok = compute_as_landed(
        jobs.data(), job_miss.data(), (int) jobs.size(), reading, landed, kExperts,
        [&](int e) {
            there = there && !reading[e];
            return places + e;
        },
        [&](Job* first, int n) {
            ran.emplace_back();
            for (int i = 0; i < n; ++i) {
                there = there && first[i].blob == places + needs[(size_t) first[i].id];
                ran.back().push_back(first[i].id);
            }
            std::sort(ran.back().begin(), ran.back().end());
        },
        [&] {
            std::fill(landed, landed + kExperts, false);
            if (waits == lands.size()) return 0;
            const std::vector<int>& batch = lands[waits++];
            if (batch[0] < 0) return -1;
            for (const int e : batch) reading[e] = false, landed[e] = true;
            return (int) batch.size();
        });
    check(ok == (lands.empty() || lands.back()[0] >= 0) && waits == lands.size(), what);
    check(ran == want && there, "each job runs once, from its expert's place, when the expert is there");
}

}  // namespace

int main() {
    test_staged_copy_ranges();
    test_overlapped_happy_path(/*layers_per_event=*/1);
    test_overlapped_happy_path(/*layers_per_event=*/4);
    test_failed_last_layer_read_blocks_drain();
    test_failed_mid_loop_read_blocks_drain();
    test_failed_merge_fence_blocks_drain();
    test_no_refill_skips_fences_and_await();
    test_prompt_begin_no_merge_fence_and_last_read_failure();
    test_visit_jobs({{4}, {1, 5}, {2}}, {{0, 2, 6}, {5}, {1, 4, 7}, {3}}, "late experts are computed as they land");
    test_visit_jobs({{0, 1, 2, 3, 4, 5}}, {{0, 1, 2, 3, 4, 5, 6, 7}}, "with no expert in RAM the first run waits");
    test_visit_jobs({}, {{0, 1, 2, 3, 4, 5, 6, 7}}, "with every expert in RAM one run computes them all");
    test_visit_jobs({{4}, {~2}}, {{0, 1, 2, 4, 6, 7}, {5}}, "a failed read is reported and its expert not computed");
    std::printf("mistral5_experts_learn_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
