// tests/core/send_stats_test.cpp - the send-side window collector (core/send_stats.hpp): the opening kWarmup
// windows are dropped by all three families on one window-based gate (not a per-layer one), feed and expert count
// per layer while exec counts per window, a dump fires every kDumpEvery completed windows and resets the interval
// accumulators while the lifetime counters keep running (so warmup is never reapplied per report), the bucket
// boundaries land where the tables say, and every CUDA-event failure path - a failed record of either event, a
// failed sync, a failed elapsed, a window left open - invalidates its own window, counts it dropped and never
// contaminates the next one.  The event API is mocked with --wrap (Linux): fake handles, no GPU, no cudart, and
// per-thread failure injection.  Reported values are checked by capturing the dump lines the collector writes to
// stderr, so the test verifies what a reader of the log would see, not just the collector's internals.  The
// host-only checks (buckets, warmup, interval, thread isolation) run everywhere; the exec checks need the mock.
#include "basalt/core/send_stats.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <io.h>
#define SS_dup _dup
#define SS_dup2 _dup2
#define SS_fileno _fileno
#define SS_close _close
#else
#include <unistd.h>
#define SS_dup dup
#define SS_dup2 dup2
#define SS_fileno fileno
#define SS_close close
#endif

#ifdef BASALT_TEST_SEND_STATS_MOCK
// The event API is mocked wholesale: fake handles and no __real_ calls, so the test needs no GPU and no cudart.
// Failure injection is thread-local (staged_copy_test's pattern): each test sets it on the thread that runs
// windows, and the mock reads the calling thread's copy.
extern "C" {
thread_local int g_fail_record = 0, g_fail_sync = 0, g_fail_elapsed = 0;
thread_local double g_elapsed_ms = 1.0;   // what cudaEventElapsedTime reports, in ms
cudaError_t __wrap_cudaEventCreate(cudaEvent_t* e) {
    *e = reinterpret_cast<cudaEvent_t>(uintptr_t(0x1));
    return cudaSuccess;
}
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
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

constexpr int64_t kWarm = ss::kWarmup;      // 8
constexpr int64_t kEvery = ss::kDumpEvery;  // 256

// log::info writes each whole line to fd 2 in one fwrite+fflush, so a dup of fd 2 onto a temp file captures exactly
// the lines the collector emitted.  text() reads the file back on demand (call it after the producing threads have
// joined); the destructor only restores stderr and releases the descriptors.
class StderrCapture {
public:
    StderrCapture() {
        file_ = std::tmpfile();
        saved_ = SS_dup(2);
        SS_dup2(SS_fileno(file_), 2);
    }
    ~StderrCapture() {
        SS_dup2(saved_, 2);
        if (file_ != nullptr) std::fclose(file_);
        if (saved_ >= 0) SS_close(saved_);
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
void run_window(int layers, int64_t feed_ns, int64_t vram, int64_t entries, int64_t pcie) {
    ss::exec_begin(nullptr);
    for (int i = 0; i < layers; ++i) {
        ss::feed_layer(feed_ns);
        ss::expert_plan(vram, entries, pcie);
    }
    ss::exec_end(nullptr);
    ss::exec_resolve();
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

void warmup_is_window_based_not_per_layer() {
    // a fresh thread's counters start at zero, so the amounts read back are exact
    std::thread t([] {
        // windows 1..8: every family stays at zero - the gate is the completed-window count, and a per-layer
        // counter would already hold 24 feed samples by now
        for (int64_t w = 1; w <= kWarm; ++w) run_window_host_only(3, 30000, 1, 10, 1);
        CHECK(ssd::windows == kWarm);
        CHECK(ssd::feed_recorded == 0);
        CHECK(ssd::expert_layers == 0);
        CHECK(ssd::interval_windows == 0);
        // window 9 is the first recorded one, for every family at once
        run_window_host_only(3, 30000, 1, 10, 1);
        CHECK(ssd::windows == kWarm + 1);
        CHECK(ssd::feed_recorded == 3);   // per layer
        CHECK(ssd::expert_layers == 3);
        CHECK(ssd::interval_windows == 1);
        CHECK(ssd::feed_min_ns == 30000 && ssd::feed_max_ns == 30000);
    });
    t.join();
}

void interval_reports_reset_and_keep_lifetime_counters() {
    StderrCapture cap;
    std::thread t([] {
        // interval 1: windows 9..256 (248 windows), 3 layers each, a uniform 40 us feed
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
        // interval 2: windows 257..512 - warmup is not reapplied, so all 256 windows are recorded; mixed feeds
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
        CHECK(field(feed[0], "recorded") == "744");   // 248 windows x 3 layers
        CHECK(field(feed[0], "mean") == "40.0");
        CHECK(field(feed[0], "min") == "40.0");
        CHECK(field(feed[0], "max") == "40.0");
        CHECK(feed[0].find("hist_us=[0,744,0,0,0,0]") != std::string::npos);   // 40 us lands in [25,50)
        CHECK(field(feed[1], "recorded") == "768");   // 256 x 3: warmup not reapplied to the second interval
        CHECK(field(feed[1], "mean") == "40.0");
        CHECK(field(feed[1], "min") == "30.0");
        CHECK(field(feed[1], "max") == "50.0");
        CHECK(field(expert[0], "windows") == "248");
        CHECK(field(expert[0], "layers") == "744");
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
        if (field(l, "recorded") == "248" && field(l, "mean") == "20.0") saw_a = true;   // 248 x 1 layer
        if (field(l, "recorded") == "992" && field(l, "mean") == "60.0") saw_b = true;   // 248 x 4 layers
    }
    CHECK(saw_a);
    CHECK(saw_b);
    bool layers_a = false, layers_b = false;
    for (const std::string& l : expert) {
        if (field(l, "windows") == "248" && field(l, "layers") == "248") layers_a = true;
        if (field(l, "windows") == "248" && field(l, "layers") == "992") layers_b = true;
    }
    CHECK(layers_a);
    CHECK(layers_b);
}

#ifdef BASALT_TEST_SEND_STATS_MOCK
void exec_warmup_and_first_window() {
    std::thread t([] {
        for (int64_t w = 1; w <= kWarm; ++w) run_window(2, 30000, 1, 10, 1);
        CHECK(ssd::exec_seen == kWarm);     // the eight resolved windows
        CHECK(ssd::exec_recorded == 0);     // all dropped as warmup
        CHECK(ssd::feed_recorded == 0);
        run_window(2, 30000, 1, 10, 1);     // window 9: the first recorded for every family
        CHECK(ssd::exec_seen == kWarm + 1);
        CHECK(ssd::exec_recorded == 1);
        CHECK(ssd::feed_recorded == 2);
        CHECK(ssd::exec_min_ns == 1000000);   // the mocked 1.0 ms
        CHECK(ssd::exec_max_ns == 1000000);
        CHECK(ssd::exec_bucket(1000) == 2);
    });
    t.join();
}

void event_record_failures_invalidate_their_window() {
    std::thread t([] {
        for (int64_t w = 0; w < kWarm + 1; ++w) run_window(1, 30000, 1, 10, 1);
        CHECK(ssd::exec_recorded == 1);
        CHECK(ssd::exec_dropped == 0);

        // A (the launch-side event) fails to record: the window drops, exec_begin clears active itself
        g_fail_record = 1;
        run_window(1, 30000, 1, 10, 1);
        CHECK(ssd::exec_dropped == 1);
        CHECK(ssd::exec_recorded == 1);       // no sample from the failed window
        CHECK(!ssd::exec_active);             // never left active
        CHECK(ssd::exec_seen == kWarm + 1);   // a failed window does not advance the warmup counter

        // B (the end event) fails to record: exec_end invalidates the window itself
        ss::exec_begin(nullptr);
        CHECK(ssd::exec_active);
        g_fail_record = 1;
        ss::exec_end(nullptr);
        CHECK(!ssd::exec_active);
        CHECK(ssd::exec_dropped == 2);
        ss::exec_resolve();                 // a stale resolve is a no-op, counted once not twice
        CHECK(ssd::exec_dropped == 2);

        // the next good window records normally: a failure cannot contaminate what follows
        run_window(1, 30000, 1, 10, 1);
        CHECK(ssd::exec_recorded == 2);
        CHECK(ssd::exec_dropped == 2);
    });
    t.join();
}

void sync_and_elapsed_failures_drop_their_window() {
    std::thread t([] {
        for (int64_t w = 0; w < kWarm + 1; ++w) run_window(1, 30000, 1, 10, 1);
        g_fail_sync = 1;
        run_window(1, 30000, 1, 10, 1);
        CHECK(ssd::exec_dropped == 1);
        CHECK(ssd::exec_recorded == 1);
        CHECK(!ssd::exec_active);
        g_fail_elapsed = 1;
        run_window(1, 30000, 1, 10, 1);
        CHECK(ssd::exec_dropped == 2);
        CHECK(ssd::exec_recorded == 1);
        run_window(1, 30000, 1, 10, 1);   // good again
        CHECK(ssd::exec_recorded == 2);
    });
    t.join();
}

void incomplete_windows_are_counted_not_resolved() {
    std::thread t([] {
        // exec_begin ran but exec_end never did: the next exec_begin counts it dropped and starts fresh
        ss::exec_begin(nullptr);
        CHECK(ssd::exec_active && ssd::exec_a_recorded);
        ss::exec_begin(nullptr);
        CHECK(ssd::exec_dropped == 1);
        CHECK(ssd::exec_active);
        // a completed-but-unresolved measurement (a failed drain: the call sites skip resolve) is not counted
        // dropped - the window itself failed, its span was never claimed
        ss::exec_end(nullptr);
        ss::exec_begin(nullptr);
        CHECK(ssd::exec_dropped == 1);
        ss::exec_end(nullptr);
        ss::exec_resolve();
        CHECK(ssd::exec_recorded == 0);   // exec_seen never passed the warmup
    });
    t.join();
}

void dropped_only_windows_still_report() {
    StderrCapture cap;
    std::thread t([] {
        g_fail_record = 10000;   // every A record fails: every window drops
        for (int64_t w = 0; w < kEvery; ++w) run_window(2, 30000, 1, 10, 1);
        CHECK(ssd::exec_recorded == 0);
        CHECK(ssd::windows == kEvery);   // lifetime counter, not reset by the dump; the line below proves the 256 drops
    });
    t.join();
    std::vector<std::string> exec = lines_with(cap.text(), "basalt send-exec:");
    CHECK(exec.size() == 1);
    if (exec.size() == 1) {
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
        for (int64_t w = 0; w < kEvery; ++w) {
            ss::exec_begin(nullptr);
            ss::exec_end(nullptr);
            ss::exec_resolve();
            ss::window_end();
        }
        CHECK(ssd::windows == kEvery);   // lifetime counter, not reset by the dump; the line below proves the 248 recorded
    });
    t.join();
    const std::string& text = cap.text();
    CHECK(lines_with(text, "basalt send-feed:").empty());
    CHECK(lines_with(text, "basalt send-expert:").empty());
    std::vector<std::string> exec = lines_with(text, "basalt send-exec:");
    CHECK(exec.size() == 1);
    if (exec.size() == 1) CHECK(field(exec[0], "recorded") == "248");
}
#endif

}  // namespace

int main() {
    bucket_boundaries();
    warmup_is_window_based_not_per_layer();
    interval_reports_reset_and_keep_lifetime_counters();
    verifier_threads_report_their_own_volumes();
#ifdef BASALT_TEST_SEND_STATS_MOCK
    exec_warmup_and_first_window();
    event_record_failures_invalidate_their_window();
    sync_and_elapsed_failures_drop_their_window();
    incomplete_windows_are_counted_not_resolved();
    dropped_only_windows_still_report();
    device_planned_windows_contribute_span_and_count();
#endif
    if (g_fail) return 1;
    std::printf("send_stats_test: all passed\n");
    return 0;
}