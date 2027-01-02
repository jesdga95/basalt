// tests/core/send_stats_test.cpp - the send-side window collector (core/send_stats.hpp): every window is recorded
// from the first (the collector discards nothing - a reader skips the opening windows if it wants steady state),
// feed and expert count per layer while exec counts per window, a dump fires every kDumpEvery completed windows and
// resets the interval accumulators while the lifetime counters keep running, the bucket boundaries land where the
// tables say, and every CUDA-event failure path - a failed record of either event, a failed sync, a failed elapsed,
// a window left open - invalidates its own window, counts it dropped and never contaminates the next one.  The
// event API is mocked with --wrap (Linux): fake handles, no GPU, no cudart, and per-thread failure injection.
// Reported values are checked by capturing the dump lines the collector writes to stderr, so the test verifies what
// a reader of the log would see, not just the collector's internals.  The host-only checks (buckets, interval,
// thread isolation) run everywhere; the exec checks need the mock.
#include "basalt/core/send_stats.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "../platform/fd_redirect.hpp"

#ifdef BASALT_TEST_SEND_STATS_MOCK
// The event API is mocked wholesale: fake handles and no __real_ calls, so the test needs no GPU and no cudart.
// Failure injection is thread-local (staged_copy_test's pattern): each test sets it on the thread that runs
// windows, and the mock reads the calling thread's copy.
extern "C" {
thread_local int g_fail_record = 0, g_fail_sync = 0, g_fail_elapsed = 0;
thread_local int g_create_count = 0, g_destroy_count = 0;   // event lifecycle counts, for the leak check
thread_local double g_elapsed_ms = 1.0;   // what cudaEventElapsedTime reports, in ms
thread_local int g_fail_create_at = 0;    // fail cudaEventCreate at this 1-based call index in this thread (0 = never)
cudaError_t __wrap_cudaEventCreate(cudaEvent_t* e) {
    if (g_create_count + 1 == g_fail_create_at) return cudaErrorMemoryAllocation;
    *e = reinterpret_cast<cudaEvent_t>(uintptr_t(0x1));
    ++g_create_count;
    return cudaSuccess;
}
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { ++g_destroy_count; return cudaSuccess; }
cudaError_t __wrap_cudaEventRecord(cudaEvent_t, cudaStream_t) {
    if (g_fail_record > 0) { --g_fail_record; return cudaErrorInvalidValue; }
    return cudaSuccess;
}
cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) {
    if (g_fail_sync > 0) { --g_fail_sync; return cudaErrorUnknown; }
    return cudaSuccess;
}
cudaError_t __wrap_cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
    if (g_fail_elapsed > 0) { --g_fail_elapsed; return cudaErrorInvalidValue; }
    *ms = static_cast<float>(g_elapsed_ms);
    return cudaSuccess;
}
}
#endif

namespace ss = basalt::core::send_stats;
namespace ssd = basalt::core::send_stats::detail;

static int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

constexpr int64_t kEvery = ss::kDumpEvery;  // 256

// log::info writes each whole line to fd 2 in one fwrite+fflush, so a dup of fd 2 onto a temp file captures exactly
// the lines the collector emitted.  text() reads the file back on demand (call it after the producing threads have
// joined); the destructor only restores stderr and releases the descriptors.
class StderrCapture {
public:
    StderrCapture() {
        file_ = std::tmpfile();
        saved_ = basalt::test::fd_dup(2);
        basalt::test::fd_dup2(basalt::test::fd_fileno(file_), 2);
    }
    ~StderrCapture() {
        basalt::test::fd_dup2(saved_, 2);
        if (file_ != nullptr) std::fclose(file_);
        if (saved_ >= 0) basalt::test::fd_close(saved_);
    }
    std::string text() {
        std::fflush(stderr);
        std::rewind(file_);   // the writes went through fd 2, sharing this file's offset
        std::string out;
        char buf[4096];
        while (std::fgets(buf, sizeof buf, file_) != nullptr) out += buf;
        return out;
    }

private:
    std::FILE* file_ = nullptr;
    int saved_ = -1;
};

std::vector<std::string> lines_with(const std::string& text, const std::string& prefix) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string line = text.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        if (line.size() >= prefix.size() && line.compare(0, prefix.size(), prefix) == 0) out.push_back(line);
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return out;
}

// the value of "key=" in a line, up to the next space
std::string field(const std::string& line, const char* key) {
    const std::string k = std::string(key) + "=";
    const size_t pos = line.find(k);
    if (pos == std::string::npos) return "";
    const size_t start = pos + k.size();
    const size_t end = line.find(' ', start);
    return line.substr(start, end == std::string::npos ? std::string::npos : end - start);
}

// one window's host-side half exactly as the call sites run it: the per-layer feed and plan volume, then the close
void run_window_host_only(int layers, int64_t feed_ns, int64_t vram, int64_t entries, int64_t pcie) {
    for (int i = 0; i < layers; ++i) {
        ss::feed_layer(feed_ns);
        ss::expert_plan(vram, entries, pcie);
    }
    ss::window_end();
}

#ifdef BASALT_TEST_SEND_STATS_MOCK
// one window exactly as the call sites run it: exec_begin before the launch, the per-layer feed and plan volume,
// exec_end after the last queued work, then - on a successful drain - resolve and window_end
void run_window(ss::ExecEvents& st, int layers, int64_t feed_ns, int64_t vram, int64_t entries, int64_t pcie) {
    ss::exec_begin(st, nullptr);
    for (int i = 0; i < layers; ++i) {
        ss::feed_layer(feed_ns);
        ss::expert_plan(vram, entries, pcie);
    }
    ss::exec_end(st, nullptr);
    ss::exec_resolve(st);
    ss::window_end();
}
#endif

void bucket_boundaries() {
    // feed: [0,25) [25,50) [50,100) [100,250) [250,500) [500,inf) us
    CHECK(ssd::feed_bucket(0) == 0);
    CHECK(ssd::feed_bucket(24) == 0);
    CHECK(ssd::feed_bucket(25) == 1);
    CHECK(ssd::feed_bucket(49) == 1);
    CHECK(ssd::feed_bucket(50) == 2);
    CHECK(ssd::feed_bucket(99) == 2);
    CHECK(ssd::feed_bucket(100) == 3);
    CHECK(ssd::feed_bucket(249) == 3);
    CHECK(ssd::feed_bucket(250) == 4);
    CHECK(ssd::feed_bucket(499) == 4);
    CHECK(ssd::feed_bucket(500) == 5);
    CHECK(ssd::feed_bucket(int64_t(1) << 40) == 5);
    // exec: [0,500) [500,1000) [1000,2000) [2000,4000) [4000,8000) [8000,inf) us
    CHECK(ssd::exec_bucket(0) == 0);
    CHECK(ssd::exec_bucket(499) == 0);
    CHECK(ssd::exec_bucket(500) == 1);
    CHECK(ssd::exec_bucket(999) == 1);
    CHECK(ssd::exec_bucket(1000) == 2);
    CHECK(ssd::exec_bucket(1999) == 2);
    CHECK(ssd::exec_bucket(2000) == 3);
    CHECK(ssd::exec_bucket(3999) == 3);
    CHECK(ssd::exec_bucket(4000) == 4);
    CHECK(ssd::exec_bucket(7999) == 4);
    CHECK(ssd::exec_bucket(8000) == 5);
    CHECK(ssd::exec_bucket(int64_t(1) << 40) == 5);
}

void every_window_is_recorded_from_the_first() {
    // the collector discards nothing: the first window is recorded like any other - a reader who wants
    // steady-state numbers skips the opening windows, the collector does not
    std::thread t([] {
        CHECK(ssd::windows == 0);
        run_window_host_only(3, 30000, 1, 10, 1);
        CHECK(ssd::windows == 1);
        CHECK(ssd::feed_recorded == 3);   // per layer, from window 1
        CHECK(ssd::expert_layers == 3);
        CHECK(ssd::interval_windows == 1);
        CHECK(ssd::feed_min_ns == 30000 && ssd::feed_max_ns == 30000);
    });
    t.join();
}

void interval_reports_reset_and_keep_lifetime_counters() {
    StderrCapture cap;
    std::thread t([] {
        // interval 1: windows 1..256 (256 windows), 3 layers each, a uniform 40 us feed
        for (int64_t w = 0; w < kEvery; ++w) run_window_host_only(3, 40000, 2, 100, 1);
        CHECK(ssd::windows == kEvery);
        CHECK(ssd::feed_recorded == 0);   // the report reset the interval accumulators
        CHECK(ssd::exec_recorded == 0);
        CHECK(ssd::exec_dropped == 0);
        CHECK(ssd::expert_layers == 0);
        CHECK(ssd::interval_windows == 0);
        CHECK(ssd::feed_sum_ns == 0 && ssd::exec_sum_ns == 0);
        CHECK(ssd::feed_min_ns == -1 && ssd::exec_min_ns == -1);
        CHECK(ssd::feed_max_ns == 0 && ssd::exec_max_ns == 0);
        for (int i = 0; i < ss::kFeedNumBuckets; ++i) CHECK(ssd::feed_hist[i] == 0);
        for (int i = 0; i < ss::kExecNumBuckets; ++i) CHECK(ssd::exec_hist[i] == 0);
        // interval 2: windows 257..512 - all 256 windows recorded; mixed feeds
        for (int64_t w = 0; w < kEvery; ++w) run_window_host_only(3, (w & 1) ? 30000 : 50000, 2, 100, 1);
        CHECK(ssd::windows == 2 * kEvery);
        CHECK(ssd::feed_recorded == 0);
        CHECK(ssd::interval_windows == 0);
    });
    t.join();
    const std::string& text = cap.text();
    std::vector<std::string> feed = lines_with(text, "basalt send-feed:");
    std::vector<std::string> expert = lines_with(text, "basalt send-expert:");
    CHECK(lines_with(text, "basalt send-exec:").empty());   // no exec ran: nothing to say
    CHECK(feed.size() == 2);
    CHECK(expert.size() == 2);
    if (feed.size() == 2 && expert.size() == 2) {
        CHECK(field(feed[0], "recorded") == "768");   // 256 windows x 3 layers
        CHECK(field(feed[0], "mean") == "40.0");
        CHECK(field(feed[0], "min") == "40.0");
        CHECK(field(feed[0], "max") == "40.0");
        CHECK(feed[0].find("hist_us=[0,768,0,0,0,0]") != std::string::npos);   // 40 us lands in [25,50)
        CHECK(field(feed[1], "recorded") == "768");   // 256 x 3: every window recorded
        CHECK(field(feed[1], "mean") == "40.0");
        CHECK(field(feed[1], "min") == "30.0");
        CHECK(field(feed[1], "max") == "50.0");
        CHECK(field(expert[0], "windows") == "256");
        CHECK(field(expert[0], "layers") == "768");
        CHECK(field(expert[0], "entries/win") == "300.0");   // 100 entries x 3 layers, per window not per layer
        CHECK(field(expert[0], "vram_groups/win") == "6.0");
        CHECK(field(expert[0], "pcie_groups/win") == "3.0");
        CHECK(field(expert[1], "windows") == "256");
        CHECK(field(expert[1], "layers") == "768");
    }
}

void verifier_threads_report_their_own_volumes() {
    // two threads with different layer counts each run a full interval: each dumps its own lines, and the lines
    // stay whole (one fwrite per line) even though the two threads report concurrently
    StderrCapture cap;
    std::thread a([] {
        for (int64_t w = 0; w < kEvery; ++w) run_window_host_only(1, 20000, 1, 50, 0);
    });
    std::thread b([] {
        for (int64_t w = 0; w < kEvery; ++w) run_window_host_only(4, 60000, 3, 200, 2);
    });
    a.join();
    b.join();
    std::vector<std::string> feed = lines_with(cap.text(), "basalt send-feed:");
    std::vector<std::string> expert = lines_with(cap.text(), "basalt send-expert:");
    CHECK(feed.size() == 2);
    CHECK(expert.size() == 2);
    bool saw_a = false, saw_b = false;
    for (const std::string& l : feed) {
        if (field(l, "recorded") == "256" && field(l, "mean") == "20.0") saw_a = true;   // 256 x 1 layer
        if (field(l, "recorded") == "1024" && field(l, "mean") == "60.0") saw_b = true;   // 256 x 4 layers
    }
    CHECK(saw_a);
    CHECK(saw_b);
    bool layers_a = false, layers_b = false;
    for (const std::string& l : expert) {
        if (field(l, "windows") == "256" && field(l, "layers") == "256") layers_a = true;
        if (field(l, "windows") == "256" && field(l, "layers") == "1024") layers_b = true;
    }
    CHECK(layers_a);
    CHECK(layers_b);
}

#ifdef BASALT_TEST_SEND_STATS_MOCK
void exec_records_from_the_first_window() {
    std::thread t([] {
        ss::ExecEvents st;
        run_window(st, 2, 30000, 1, 10, 1);     // window 1: recorded like any other
        CHECK(ssd::exec_recorded == 1);
        CHECK(ssd::exec_dropped == 0);
        CHECK(ssd::feed_recorded == 2);
        CHECK(ssd::exec_min_ns == 1000000);   // the mocked 1.0 ms
        CHECK(ssd::exec_max_ns == 1000000);
        CHECK(ssd::exec_bucket(1000) == 2);
    });
    t.join();
}

void event_record_failures_invalidate_their_window() {
    std::thread t([] {
        ss::ExecEvents st;
        run_window(st, 1, 30000, 1, 10, 1);
        CHECK(ssd::exec_recorded == 1);
        CHECK(ssd::exec_dropped == 0);

        // A (the launch-side event) fails to record: the window drops, exec_begin clears active itself
        g_fail_record = 1;
        run_window(st, 1, 30000, 1, 10, 1);
        CHECK(ssd::exec_dropped == 1);
        CHECK(ssd::exec_recorded == 1);       // no sample from the failed window
        CHECK(!st.active);                    // never left active

        // B (the end event) fails to record: exec_end invalidates the window itself
        ss::exec_begin(st, nullptr);
        CHECK(st.active);
        g_fail_record = 1;
        ss::exec_end(st, nullptr);
        CHECK(!st.active);
        CHECK(ssd::exec_dropped == 2);
        ss::exec_resolve(st);                 // a stale resolve is a no-op, counted once not twice
        CHECK(ssd::exec_dropped == 2);

        // the next good window records normally: a failure cannot contaminate what follows
        run_window(st, 1, 30000, 1, 10, 1);
        CHECK(ssd::exec_recorded == 2);
        CHECK(ssd::exec_dropped == 2);
    });
    t.join();
}

void sync_and_elapsed_failures_drop_their_window() {
    std::thread t([] {
        ss::ExecEvents st;
        run_window(st, 1, 30000, 1, 10, 1);
        g_fail_sync = 1;
        run_window(st, 1, 30000, 1, 10, 1);
        CHECK(ssd::exec_dropped == 1);
        CHECK(ssd::exec_recorded == 1);
        CHECK(!st.active);
        g_fail_elapsed = 1;
        run_window(st, 1, 30000, 1, 10, 1);
        CHECK(ssd::exec_dropped == 2);
        CHECK(ssd::exec_recorded == 1);
        run_window(st, 1, 30000, 1, 10, 1);   // good again
        CHECK(ssd::exec_recorded == 2);
    });
    t.join();
}

void incomplete_windows_are_counted_not_resolved() {
    std::thread t([] {
        ss::ExecEvents st;
        // exec_begin ran but exec_end never did: the window failed before its drain, so the measurement is
        // left open.  The next exec_begin's safety net counts it dropped and starts fresh - an unfinished
        // measurement is never resolved and never silently forgotten.
        ss::exec_begin(st, nullptr);
        CHECK(st.active && st.a_recorded);
        ss::exec_begin(st, nullptr);
        CHECK(ssd::exec_dropped == 1);
        CHECK(st.active);
        // a measurement that reached exec_end but was left open (never resolved, never aborted) is caught the
        // same way: the safety net counts any measurement still active when the next window begins
        ss::exec_end(st, nullptr);
        CHECK(st.active && st.b_recorded);
        ss::exec_begin(st, nullptr);
        CHECK(ssd::exec_dropped == 2);
        // a good window records normally
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::exec_recorded == 1);
    });
    t.join();
}

void dropped_only_windows_still_report() {
    StderrCapture cap;
    std::thread t([] {
        ss::ExecEvents st;
        g_fail_record = 10000;   // every A record fails: every window drops
        for (int64_t w = 0; w < kEvery; ++w) run_window(st, 2, 30000, 1, 10, 1);
        CHECK(ssd::exec_recorded == 0);
        CHECK(ssd::windows == kEvery);   // lifetime counter, not reset by the dump; the line below proves the 256 drops
    });
    t.join();
    std::vector<std::string> exec = lines_with(cap.text(), "basalt send-exec:");
    CHECK(exec.size() == 1);
    if (exec.size() == 1) {
        CHECK(field(exec[0], "windows") == "256");   // the interval's logical windows - the denominator
        CHECK(field(exec[0], "recorded") == "0");
        CHECK(field(exec[0], "dropped") == "256");
        CHECK(field(exec[0], "mean") == "0.0");   // no samples: zero, not garbage
        CHECK(exec[0].find("stream_span_us mean=") != std::string::npos);   // the field is named, not exec_us
    }
}

void device_planned_windows_contribute_span_and_count() {
    // an ar_on window rings no layer: no feed, no plan volume - but the window still counts and is event-timed,
    // and the dump says what it has (exec only: no feed line, no expert line)
    StderrCapture cap;
    std::thread t([] {
        ss::ExecEvents st;
        for (int64_t w = 0; w < kEvery; ++w) {
            ss::exec_begin(st, nullptr);
            ss::exec_end(st, nullptr);
            ss::exec_resolve(st);
            ss::window_end();
        }
        CHECK(ssd::windows == kEvery);   // lifetime counter, not reset by the dump; the line below proves the 256 recorded
    });
    t.join();
    const std::string& text = cap.text();
    CHECK(lines_with(text, "basalt send-feed:").empty());
    CHECK(lines_with(text, "basalt send-expert:").empty());
    std::vector<std::string> exec = lines_with(text, "basalt send-exec:");
    CHECK(exec.size() == 1);
    if (exec.size() == 1) CHECK(field(exec[0], "recorded") == "256");
}

void interleaved_verifiers_do_not_clobber() {
    // two verifier instances on one host thread - the tensor-parallel solo path runs the local and peer
    // verifiers' windows back to back - each owning its own ExecEvents.  Per-instance state must drop neither
    // window and resolve both independently; the two resolved samples stage into the one logical window, which
    // window_end commits once.
    std::thread t([] {
        ss::ExecEvents local, peer;
        for (int64_t w = 0; w < 3; ++w) {
            ss::exec_begin(local, nullptr);
            ss::exec_begin(peer, nullptr);   // a shared slot would clobber the local's open window
            ss::exec_end(local, nullptr);
            ss::exec_end(peer, nullptr);
            ss::exec_resolve(local);
            ss::exec_resolve(peer);
            ss::window_end();                // one logical window commits both peers' staged samples
        }
        CHECK(ssd::exec_dropped == 0);              // interleaving drops neither instance's window
        CHECK(ssd::exec_recorded == 6);             // both instances resolved every window (3 windows x 2)
        CHECK(!local.active && !peer.active);       // neither left open
    });
    t.join();
}

void repeated_init_teardown_does_not_leak_events() {
    // repeated verifier init/teardown: each window creates its event pair and releases it with the owner, so a
    // pair created and never released shows up as a create/destroy mismatch in the mock's counters.
    std::thread t([] {
        g_create_count = 0;
        g_destroy_count = 0;
        for (int i = 0; i < 100; ++i) {
            ss::ExecEvents st;
            ss::exec_begin(st, nullptr);
            ss::exec_end(st, nullptr);
            ss::exec_resolve(st);
            ss::exec_release(st);   // the owner's destructor path
        }
        CHECK(g_create_count == 200);    // 2 events per window x 100 windows
        CHECK(g_destroy_count == 200);   // every pair released: no leak across init/teardown
    });
    t.join();
}

void tensor_parallel_peers_share_one_window_count() {
    // Tensor-parallel solo (execution.cpp): rank 1 and rank 0 share one host thread and each owns its event
    // pair.  Both launch before either drains; each rank's run_end resolves its own sample, but neither closes
    // the window - rank 0's run() calls window_end once after both run_end pass, so a rank whose peer failed
    // never commits.  The TP path plans no experts on the host, so no feed/expert is staged.  The window
    // counters and the dump cadence must count logical windows, not the two peer completions, while exec
    // records one sample per peer - the denominator stays per logical window.
    StderrCapture cap;
    std::thread t([] {
        ss::ExecEvents rank1, rank0;
        for (int64_t w = 0; w < kEvery; ++w) {
            ss::exec_begin(rank1, nullptr);   // rank 1's run_begin launches first
            ss::exec_begin(rank0, nullptr);   // rank 0's run_begin
            ss::exec_end(rank0, nullptr);     // rank 0 drains and resolves - it drives, so it does not close
            ss::exec_resolve(rank0);
            ss::exec_end(rank1, nullptr);     // rank 1 drains, resolves, and closes the logical window last
            ss::exec_resolve(rank1);
            ss::window_end();                 // once per logical window, not once per peer
        }
        CHECK(ssd::windows == kEvery);         // lifetime: kEvery logical windows, not 2*kEvery
        CHECK(ssd::interval_windows == 0);      // dumped and reset at kEvery
        CHECK(ssd::exec_recorded == 0);         // dumped and reset
    });
    t.join();
    std::vector<std::string> exec = lines_with(cap.text(), "basalt send-exec:");
    CHECK(exec.size() == 1);   // one dump every kEvery logical windows
    if (exec.size() == 1) {
        CHECK(field(exec[0], "windows") == "256");    // 256 logical windows - the denominator recorded divides by
        CHECK(field(exec[0], "recorded") == "512");   // 256 logical windows x 2 peers: two samples per window
        CHECK(field(exec[0], "dropped") == "0");
    }
    CHECK(lines_with(cap.text(), "basalt send-feed:").empty());    // the TP path stages no host feed
    CHECK(lines_with(cap.text(), "basalt send-expert:").empty());  // nor any expert volume
}

void failed_window_rolls_back_and_leaks_nothing_into_the_next() {
    // A window whose terminal drain fails never reaches window_end, so its staged feed/expert samples must not
    // be reported and must not leak into the next window: the next exec_begin discards them.  The failed
    // window's completed event pair is abandoned by the call site's exec_abort - counted dropped exactly once,
    // leaving no stale state - so the next window reuses the events cleanly and does not double-count the drop.
    // This is the "drain failed, the next window succeeds" path.
    std::thread t([] {
        ss::ExecEvents st;
        // failed window: feed/expert staged, exec completed, but the drain fails so the call site aborts the
        // measurement and skips resolve and window_end
        ss::exec_begin(st, nullptr);
        ss::feed_layer(30000);
        ss::expert_plan(1, 10, 1);
        ss::exec_end(st, nullptr);
        ss::exec_abort(st);   // the call site's drain-failure path
        CHECK(ssd::exec_dropped == 1);          // the abandoned measurement is counted dropped
        CHECK(!st.active);                      // ... and leaves no open measurement
        CHECK(ssd::t_feed_recorded == 1);       // the window's feed is still staged, pending
        CHECK(ssd::feed_recorded == 0);         // not committed to the interval
        CHECK(ssd::interval_windows == 0);      // not counted
        // the next window: exec_begin discards the failed window's staging and reuses the events
        ss::exec_begin(st, nullptr);
        CHECK(ssd::t_feed_recorded == 0);       // leftover feed discarded
        CHECK(ssd::t_expert_layers == 0);       // leftover expert discarded
        CHECK(ssd::exec_dropped == 1);          // the abort already counted it: no double-count
        ss::feed_layer(40000);
        ss::expert_plan(2, 20, 1);
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::feed_recorded == 1);         // only the successful window's feed committed
        CHECK(ssd::feed_sum_ns == 40000);       // the failed window's 30000 was rolled back
        CHECK(ssd::feed_min_ns == 40000 && ssd::feed_max_ns == 40000);
        CHECK(ssd::expert_layers == 1);         // only the successful window's expert
        CHECK(ssd::interval_windows == 1);      // only the successful window counted
        CHECK(ssd::exec_recorded == 1);         // only the successful window's exec sample
    });
    t.join();
}

void partial_event_creation_failure_cleans_up() {
    // Failure at either create leaves no live handle. The retry owns exactly one pair until release.
    const auto check_failure = [](int fail_at) {
        ss::ExecEvents st;
        g_fail_create_at = fail_at;
        ss::exec_begin(st, nullptr);
        CHECK(ssd::exec_dropped == 1);
        CHECK(st.a == nullptr && st.b == nullptr);             // partial pair cleaned up
        CHECK(!st.active && !st.a_recorded && !st.b_recorded);
        CHECK(g_create_count == fail_at - 1 && g_destroy_count == g_create_count);
        ss::exec_release(st);
        CHECK(g_destroy_count == g_create_count);
        g_fail_create_at = 0;
        ss::exec_begin(st, nullptr);                           // the next window creates cleanly
        CHECK(st.a != nullptr && st.b != nullptr);
        CHECK(st.active && st.a_recorded);
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::exec_recorded == 1);
        CHECK(ssd::exec_dropped == 1);                         // still just the one failed creation
        CHECK(g_create_count - g_destroy_count == 2);
        ss::exec_release(st);
        CHECK(g_destroy_count == g_create_count);
    };
    for (int fail_at : {1, 2}) {
        std::thread t(check_failure, fail_at);
        t.join();
    }
}

void staged_samples_commit_only_on_window_end() {
    // a resolved sample is staged, not committed: it reaches the interval counters only when window_end runs.
    // This is the mechanism behind the fix - a window that resolves but never reaches window_end contributes
    // nothing, so statistics are never reported for a window that ultimately failed.
    std::thread t([] {
        ss::ExecEvents st;
        ss::exec_begin(st, nullptr);
        ss::feed_layer(30000);
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);                 // drain succeeded: the sample is staged
        CHECK(ssd::t_exec_recorded == 1);     // staged, pending
        CHECK(ssd::t_feed_recorded == 1);
        CHECK(ssd::exec_recorded == 0);       // not committed yet
        CHECK(ssd::feed_recorded == 0);
        CHECK(ssd::interval_windows == 0);
        ss::window_end();                     // every check passed: commit
        CHECK(ssd::exec_recorded == 1);
        CHECK(ssd::feed_recorded == 1);
        CHECK(ssd::interval_windows == 1);
    });
    t.join();
}

void window_failing_a_check_after_drain_commits_nothing() {
    // the review's core scenario: the drain succeeds and the sample is resolved, but a window-integrity check
    // after the drain (window_intact, ar_plan_intact, the PLE join, dm_end, the TP sync) fails, so the call
    // site returns before window_end.  The staged sample is discarded by the next exec_begin - the failed
    // window contributes no exec sample, no feed and no window count.
    std::thread t([] {
        ss::ExecEvents st;
        ss::exec_begin(st, nullptr);
        ss::feed_layer(30000);
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);                 // drain OK, sample staged
        // [a window-integrity check fails here: the call site returns before window_end]
        CHECK(ssd::t_exec_recorded == 1);     // staged, pending
        CHECK(ssd::exec_recorded == 0);       // never committed
        CHECK(ssd::interval_windows == 0);
        // the next window discards the failed window's staging
        ss::exec_begin(st, nullptr);
        CHECK(ssd::t_exec_recorded == 0);
        CHECK(ssd::t_feed_recorded == 0);
        CHECK(ssd::exec_recorded == 0);       // still nothing committed
        ss::feed_layer(40000);
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::exec_recorded == 1);       // only the successful window's sample
        CHECK(ssd::interval_windows == 1);
    });
    t.join();
}

void abort_is_idempotent_and_counts_once() {
    // exec_abort is the explicit terminal operation for a measurement the call site can no longer resolve.
    // A repeated abort, or a resolve after an abort, is a no-op: the drop is counted exactly once and the
    // next window neither double-counts it nor inherits state from it.
    std::thread t([] {
        ss::ExecEvents st;
        ss::exec_begin(st, nullptr);
        ss::exec_end(st, nullptr);
        ss::exec_abort(st);
        CHECK(ssd::exec_dropped == 1);
        ss::exec_abort(st);                   // a second abort is a no-op
        CHECK(ssd::exec_dropped == 1);        // ... not double-counted
        ss::exec_resolve(st);                 // a resolve after an abort is a no-op
        CHECK(ssd::exec_dropped == 1);
        CHECK(!st.active && !st.a_recorded && !st.b_recorded);
        // the next window measures cleanly and does not re-count the abort
        ss::exec_begin(st, nullptr);
        CHECK(ssd::exec_dropped == 1);
        CHECK(st.active && st.a_recorded);
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::exec_recorded == 1);
    });
    t.join();
}

void failed_drain_aborts_the_measurement() {
    // the call site's drain-failure path: cudaStreamSynchronize failed, so the end event may never complete
    // and resolving would block on it (until the stall watchdog) or record a bogus sample.  The call site
    // aborts instead - counted dropped, not resolved - and a later window measures cleanly.
    std::thread t([] {
        ss::ExecEvents st;
        ss::exec_begin(st, nullptr);
        ss::exec_end(st, nullptr);
        // [cudaStreamSynchronize fails: the call site runs exec_abort, not exec_resolve]
        ss::exec_abort(st);
        CHECK(ssd::exec_dropped == 1);
        CHECK(!st.active && !st.a_recorded && !st.b_recorded);
        ss::exec_begin(st, nullptr);
        CHECK(ssd::exec_dropped == 1);        // the abort counted it once: no double-count
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::exec_recorded == 1);
    });
    t.join();
}

void launch_failure_invalidates_the_open_measurement() {
    // the launch-failure path at the call sites (execution.cpp run_begin, batch_execution.cpp): exec_begin ran
    // (event A recorded) but the graph never launched, so no exec_end will run.  The call site aborts - counted
    // dropped exactly once - and the next window starts cleanly without the safety net catching a stale
    // measurement.  This is the "failed graph launch followed by successful execution" checklist item minus the
    // GPU: the call-site pattern is what the test verifies.
    std::thread t([] {
        ss::ExecEvents st;
        ss::exec_begin(st, nullptr);          // [event A recorded]
        // [cudaGraphLaunch fails: the call site runs exec_abort, never exec_end]
        ss::exec_abort(st);
        CHECK(ssd::exec_dropped == 1);
        CHECK(!st.active && !st.a_recorded && !st.b_recorded);
        ss::exec_begin(st, nullptr);          // the next window: no stale measurement to catch
        CHECK(ssd::exec_dropped == 1);        // ... the abort counted it once: no double-count
        CHECK(st.active && st.a_recorded);
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::exec_recorded == 1);
    });
    t.join();
}

void teardown_with_an_open_measurement_counts_it_dropped() {
    // an owner destroyed while its measurement is still open - its window failed without any call site's abort
    // reaching it: exec_release counts it dropped instead of silently losing it (the safety net for the
    // "verifier destroyed with an active measurement" checklist item)
    std::thread t([] {
        ss::ExecEvents st;
        ss::exec_begin(st, nullptr);
        CHECK(ssd::exec_dropped == 0);
        ss::exec_release(st);   // the owner's destructor path with the measurement still open
        CHECK(ssd::exec_dropped == 1);
        CHECK(!st.active);
        // a later owner on the same thread starts clean and measures normally
        ss::ExecEvents st2;
        ss::exec_begin(st2, nullptr);
        CHECK(ssd::exec_dropped == 1);        // the released owner's drop counted once: no double-count
        CHECK(st2.active);
        ss::exec_end(st2, nullptr);
        ss::exec_resolve(st2);
        ss::window_end();
        CHECK(ssd::exec_recorded == 1);
    });
    t.join();
}

void tp_batch_peers_commit_one_logical_window() {
    // the tensor-parallel batch path (batch_execution.cpp): both peers launch before either drains, each owns
    // its event pair, and a single window_end closes the one logical window for the pair.  Exec records one
    // sample per peer; the window counter counts the logical window once, not once per peer.  The batch path
    // plans no experts on the host, so no feed/expert is staged.
    std::thread t([] {
        ss::ExecEvents rank1, rank0;
        for (int64_t w = 0; w < 3; ++w) {
            ss::exec_begin(rank1, nullptr);   // rank 1 launches first, under its device
            ss::exec_begin(rank0, nullptr);   // rank 0 launches
            ss::exec_end(rank1, nullptr);     // both peers' window work queued
            ss::exec_end(rank0, nullptr);
            ss::exec_resolve(rank0);          // rank 0's drain succeeded
            ss::exec_resolve(rank1);          // rank 1's drain succeeded
            ss::window_end();                 // once per logical window, not once per peer
        }
        CHECK(ssd::windows == 3);             // 3 logical windows, not 6 (one per peer)
        CHECK(ssd::exec_recorded == 6);       // 3 windows x 2 peers
        CHECK(ssd::exec_dropped == 0);
        CHECK(ssd::feed_recorded == 0);       // the batch path stages no host feed
        CHECK(ssd::expert_layers == 0);       // nor any expert volume
    });
    t.join();
}

void tp_batch_excludes_a_failed_peer_and_window() {
    // one peer's drain fails while the other's succeeds: the failed peer's measurement is aborted (counted
    // dropped), the successful peer's sample is staged - but the window fails (the call site returns before
    // window_end on a peer's drain error), so nothing is committed and the next window starts clean.
    std::thread t([] {
        ss::ExecEvents rank1, rank0;
        // failed window: rank 0's drain succeeds, rank 1's fails
        ss::exec_begin(rank1, nullptr);
        ss::exec_begin(rank0, nullptr);
        ss::exec_end(rank1, nullptr);
        ss::exec_end(rank0, nullptr);
        ss::exec_resolve(rank0);      // rank 0 drain OK: staged
        ss::exec_abort(rank1);        // rank 1 drain failed: dropped
        CHECK(ssd::exec_dropped == 1);
        CHECK(ssd::t_exec_recorded == 1);   // rank 0's sample staged, pending
        // [the call site sees rank 1's drain error and returns before window_end]
        CHECK(ssd::exec_recorded == 0);     // nothing committed
        // the next window: exec_begin discards the staged sample; both peers measure cleanly
        ss::exec_begin(rank1, nullptr);
        ss::exec_begin(rank0, nullptr);
        CHECK(ssd::t_exec_recorded == 0);   // the failed window's staged sample discarded
        CHECK(ssd::exec_dropped == 1);      // rank 1's abort counted once: no double-count
        ss::exec_end(rank1, nullptr);
        ss::exec_end(rank0, nullptr);
        ss::exec_resolve(rank0);
        ss::exec_resolve(rank1);
        ss::window_end();
        CHECK(ssd::exec_recorded == 2);     // both peers of the good window
        CHECK(ssd::windows == 1);           // one logical window
    });
    t.join();
}

void layer_split_stages_commit_one_logical_window() {
    // The layer-split batch path (run_slot_segs_one in batch_execution.cpp), serial (unpiped) variant: one
    // window split across two stages on one host thread - stage 0 covers layers [0,20), stage 1 [20,40).
    // Each stage begins with exec_begin - only the first stage (the one starting at layer 0) resets staging,
    // so stage 0's samples survive until stage 1's exec_begin - and resolves its own exec sample, but
    // window_end runs only once, at the last stage.  The window counter therefore counts the logical window
    // once, not once per stage, and both stages' feed/expert samples commit together.  40 host-planned
    // layers, 10 entries per layer, two stages (20+20).
    std::thread t([] {
        constexpr int kLayers = 20;     // layers per stage
        constexpr int64_t kEntries = 10;   // expert entries per layer
        ss::ExecEvents stage0, stage1;
        for (int64_t w = 0; w < 3; ++w) {
            ss::exec_begin(stage0, nullptr, true);   // first stage: starts the window's staging
            for (int i = 0; i < kLayers; ++i) {
                ss::feed_layer(30000);
                ss::expert_plan(2, kEntries, 1);
            }
            ss::exec_end(stage0, nullptr);
            ss::exec_resolve(stage0);
            ss::exec_begin(stage1, nullptr, false);  // last stage: keeps what stage 0 staged
            for (int i = 0; i < kLayers; ++i) {
                ss::feed_layer(30000);
                ss::expert_plan(2, kEntries, 1);
            }
            ss::exec_end(stage1, nullptr);
            ss::exec_resolve(stage1);
            ss::window_end();                     // once per logical window, not once per stage
        }
        CHECK(ssd::windows == 3);                     // 3 logical windows, not 6 (one per stage)
        CHECK(ssd::feed_recorded == 3 * 2 * kLayers);     // both stages' layers: stage 1 did not reset stage 0's
        CHECK(ssd::expert_layers == 3 * 2 * kLayers);
        CHECK(ssd::expert_entries_sum == 3 * 2 * kLayers * kEntries);
        CHECK(ssd::exec_recorded == 3 * 2);             // both stages resolved every window
        CHECK(ssd::exec_dropped == 0);
    });
    t.join();
}

void later_stage_thread_failed_window_is_discarded() {
    // The batch pipeline's stage-1 thread runs only later stages (lb_ != 0), so its exec_begin always passes
    // reset_staging = false.  It never ran a first stage, so window_open stays false on it and every exec_begin
    // resets - a window that fails after its feeds (its drain never completes, so the call site aborts and
    // returns before window_end) leaves its samples staged on that thread, and the next good window's exec_begin
    // discards them instead of committing them.  Mirrors the reviewer's replay: one stage-1 thread, 20 layers,
    // 10 entries per layer, good -> failed -> good.  Without the reset the failed window's 20 layers and 200
    // entries leak into the third window (60 layers, 600 entries); with it the interval reports only the two good
    // windows (40 layers, 400 entries).
    std::thread t([] {
        constexpr int kLayers = 20;        // layers the stage-1 thread plans per window
        constexpr int64_t kEntries = 10;   // expert entries per layer
        ss::ExecEvents st;
        // good window 1: plan this thread's layers, resolve, close
        ss::exec_begin(st, nullptr, false);  // a later stage: no open window on this thread, so it resets
        for (int i = 0; i < kLayers; ++i) {
            ss::feed_layer(30000);
            ss::expert_plan(2, kEntries, 1);
        }
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        // failed window: feeds staged, the drain fails, the call site aborts and returns before window_end
        ss::exec_begin(st, nullptr, false);
        for (int i = 0; i < kLayers; ++i) {
            ss::feed_layer(30000);
            ss::expert_plan(2, kEntries, 1);
        }
        ss::exec_end(st, nullptr);
        ss::exec_abort(st);   // the call site's drain-failure path
        CHECK(ssd::exec_dropped == 1);           // the abandoned measurement is counted dropped
        CHECK(ssd::t_feed_recorded == kLayers);  // the failed window's feed is still staged, pending
        // good window 2: this thread's exec_begin resets, discarding the failed window's staged samples
        ss::exec_begin(st, nullptr, false);
        CHECK(ssd::t_feed_recorded == 0);         // the failed window's feed discarded
        CHECK(ssd::t_expert_layers == 0);         // ... and its expert volume
        for (int i = 0; i < kLayers; ++i) {
            ss::feed_layer(30000);
            ss::expert_plan(2, kEntries, 1);
        }
        ss::exec_end(st, nullptr);
        ss::exec_resolve(st);
        ss::window_end();
        CHECK(ssd::windows == 2);                         // only the two good windows counted
        CHECK(ssd::feed_recorded == 2 * kLayers);         // the failed window's 20 layers did not leak in
        CHECK(ssd::expert_layers == 2 * kLayers);
        CHECK(ssd::expert_entries_sum == 2 * kLayers * kEntries);
        CHECK(ssd::exec_recorded == 2);                   // the two good windows' exec samples
        CHECK(ssd::exec_dropped == 1);                    // the failed window's abort, counted once
    });
    t.join();
}
#endif

}  // namespace

int main() {
    bucket_boundaries();
    every_window_is_recorded_from_the_first();
    interval_reports_reset_and_keep_lifetime_counters();
    verifier_threads_report_their_own_volumes();
#ifdef BASALT_TEST_SEND_STATS_MOCK
    exec_records_from_the_first_window();
    event_record_failures_invalidate_their_window();
    sync_and_elapsed_failures_drop_their_window();
    incomplete_windows_are_counted_not_resolved();
    dropped_only_windows_still_report();
    device_planned_windows_contribute_span_and_count();
    interleaved_verifiers_do_not_clobber();
    repeated_init_teardown_does_not_leak_events();
    tensor_parallel_peers_share_one_window_count();
    failed_window_rolls_back_and_leaks_nothing_into_the_next();
    partial_event_creation_failure_cleans_up();
    staged_samples_commit_only_on_window_end();
    window_failing_a_check_after_drain_commits_nothing();
    abort_is_idempotent_and_counts_once();
    failed_drain_aborts_the_measurement();
    launch_failure_invalidates_the_open_measurement();
    teardown_with_an_open_measurement_counts_it_dropped();
    tp_batch_peers_commit_one_logical_window();
    tp_batch_excludes_a_failed_peer_and_window();
    layer_split_stages_commit_one_logical_window();
    later_stage_thread_failed_window_is_discarded();
#endif
    if (g_fail) return 1;
    std::printf("send_stats_test: all passed\n");
    return 0;
}