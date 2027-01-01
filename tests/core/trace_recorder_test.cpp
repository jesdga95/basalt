// tests/core/trace_recorder_test.cpp - the flight recorder: chrome_json's exact text (a range and a mark on two
// lanes, the metadata names, otherData, the start-time merge) and, when python3 is on PATH, that the whole output
// parses as JSON; and a Recorder end to end: start(1.0, a temp dir), events pushed through the rings from this
// thread, request_dump and take_result per ticket, a second request refused while one is pending, events older than the
// window kept out of the dump, the dump name (epoch ms, pid, seq, reason), the newest-20 pruning by that leading
// time - the file just written never removed, even though it sorts oldest - two same-reason dumps getting two
// names, and stop().
#include "basalt/core/trace_recorder.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

using namespace basalt::core::trace;
namespace fs = std::filesystem;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// the pid keeps the test's files apart when several copies of the test run at once
std::string pid_tag() { return std::to_string((long long) basalt::platform::process_id()); }

void json_text() {
    Event range{};
    range.t0_ns = 1000123456ull;   // not a whole us: the 3 decimals must show
    range.t1_ns = 1000125956ull;   // 2.5 us long
    range.payload = 42;
    range.site = (uint8_t) Site::decode_window;
    range.kind = 0;
    range.lane = 1;
    range.slot = 3;
    Event mark{};
    mark.t0_ns = 1000124000ull;
    mark.t1_ns = mark.t0_ns;
    mark.payload = -7;
    mark.site = (uint8_t) Site::gap_over_bar;
    mark.kind = 1;
    mark.lane = 0;
    mark.slot = -1;
    const Event ev[2] = {mark, range};   // newest first: chrome_json merges by start time
    const std::string s = chrome_json(ev, 2, 4242, "test", 1.5, 9);
    CHECK(s.find("{\"name\":\"decode_window\",\"ph\":\"X\",\"pid\":4242,\"tid\":1,\"ts\":1000123.456,\"dur\":2.500,"
                "\"args\":{\"slot\":3,\"payload\":42}}") != std::string::npos);
    CHECK(s.find("{\"name\":\"gap_over_bar\",\"ph\":\"i\",\"s\":\"t\",\"pid\":4242,\"tid\":0,\"ts\":1000124.000,"
                "\"args\":{\"slot\":-1,\"payload\":-7}}") != std::string::npos);
    CHECK(s.find("{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":4242,\"tid\":0,\"args\":{\"name\":\"basalt\"}}")
          != std::string::npos);
    CHECK(s.find("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":4242,\"tid\":0,\"args\":{\"name\":\"command\"}}")
          != std::string::npos);
    CHECK(s.find("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":4242,\"tid\":1,\"args\":{\"name\":\"lane 1\"}}")
          != std::string::npos);
    CHECK(s.find("\"otherData\":{\"reason\":\"test\",\"window_s\":1.500,\"dropped\":9,\"events\":2}")
          != std::string::npos);
    CHECK(s.find("\"lane 0\"") == std::string::npos);   // only the lanes with events are named
    const size_t xr = s.find("\"ph\":\"X\""), xi = s.find("\"ph\":\"i\""), xm = s.rfind("\"ph\":\"M\"");
    CHECK(xr != std::string::npos && xi != std::string::npos && xm != std::string::npos);
    CHECK(xm < xr && xr < xi);   // metadata first, the events by start time (the range before the mark)
    CHECK(s.find("otherData") > xi);
    CHECK(s.front() == '{' && s.back() == '}');
    const fs::path p = fs::path(BASALT_TEST_TMPDIR) / ("trace_recorder_json_" + pid_tag() + ".json");
    {
        std::ofstream f(p, std::ios::binary);
        f << s;
    }
    if (std::system("command -v python3 >/dev/null 2>&1") == 0) {
        const std::string cmd = "python3 -c 'import json,sys; json.load(open(sys.argv[1]))' '" + p.string() + "'";
        CHECK(std::system(cmd.c_str()) == 0);   // the whole output parses as JSON
    } else {
        std::printf("note: python3 is not on PATH, the JSON-parse check is skipped\n");
    }
    std::error_code ec;
    fs::remove(p, ec);
}

bool all_digits(const std::string& s) {
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

void recorder_end_to_end() {
    const fs::path dir = fs::path(BASALT_TEST_TMPDIR) / ("trace_recorder_dumps_" + pid_tag());
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    CHECK(!ec);
    const uint64_t now_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count();
    const auto dummy_name = [now_ms](int i) {
        char nm[96];
        std::snprintf(nm, sizeof nm, "basalt-trace-%013llu-9999999999-0-dummy.json",
                      (unsigned long long) (now_ms + 1000ull * i));
        return std::string(nm);
    };
    // 25 dummy dumps a second apart in the future, so every one of them sorts after the dump about to be
    // written.  Pruning has to count by that leading time, and the file written a moment ago - oldest by it -
    // must still be there.
    for (int i = 1; i <= 25; ++i) std::ofstream(dir / dummy_name(i), std::ios::binary) << "{}";
    Recorder& rec = Recorder::get();
    std::string err;
    CHECK(rec.start(1.0, dir.string(), err));
    CHECK(err.empty());
    CHECK(rec.running());
    CHECK(!rec.start(1.0, dir.string(), err));   // already running: refused, with a reason
    CHECK(!err.empty());
    bind_lane(0);
    const uint64_t t = now_ns();
    push_event(0, t, t + 1500, (uint8_t) Site::decode_window, 711111, 5);
    push_event(1, t + 2000, t + 2000, (uint8_t) Site::emit, 722222, -1);
    const uint64_t old = t - 4000000000ull;   // far outside the 1 s window
    push_event(0, old, old + 1000, (uint8_t) Site::batch_window, 999222, -1);
    CHECK(rec.dropped() == 0);
    const uint64_t t1 = rec.request_dump("test");
    CHECK(t1 != 0);   // the one-at-a-time rule is checked in ticket_results, where a refused request cannot
                      // upset the dumps that come after it
    std::string path, derr;
    bool got = false;
    for (int i = 0; i < 500 && !got; ++i) {   // up to 5 s: the thread wakes within one 20 ms tick
        got = rec.take_result(t1, path, derr) == DumpState::done;
        if (!got) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(got);
    CHECK(derr.empty());
    CHECK(fs::exists(path));
    CHECK(!fs::exists(path + ".tmp"));   // written to the tmp name and renamed
    // basalt-trace-<epoch ms, 13 digits>-<pid>-<seq>-<reason>.json
    const std::string base = path.substr(path.find_last_of("/\\") + 1);
    std::vector<std::string> parts;
    for (size_t pos = 0;;) {
        const size_t dash = base.find('-', pos);
        parts.push_back(base.substr(pos, dash == std::string::npos ? std::string::npos : dash - pos));
        if (dash == std::string::npos) break;
        pos = dash + 1;
    }
    CHECK(parts.size() == 6);
    if (parts.size() == 6) {
        CHECK(parts[0] == "basalt" && parts[1] == "trace");
        CHECK(parts[2].size() == 13 && all_digits(parts[2]));   // the leading epoch ms, zero-padded
        CHECK(parts[3] == std::to_string((int) basalt::platform::process_id()));   // this process's pid
        CHECK(all_digits(parts[4]));   // the per-process sequence number
        CHECK(parts[5] == "test.json");
        CHECK(std::stoull(parts[2]) >= now_ms);
    }
    const std::string body = read_file(path);
    CHECK(body.find("\"payload\":711111") != std::string::npos);
    CHECK(body.find("\"payload\":722222") != std::string::npos);
    CHECK(body.find("999222") == std::string::npos);   // older than the window: not in the dump
    CHECK(body.find("\"name\":\"command\"") != std::string::npos);   // lane 0's metadata
    CHECK(body.find("\"reason\":\"test\"") != std::string::npos);
    CHECK(body.find("\"window_s\":1.000") != std::string::npos);
    CHECK(body.find("\"dropped\":0") != std::string::npos);
    CHECK(rec.take_result(t1, path, derr) == DumpState::gone);   // a ticket's result is taken once
    size_t dumps = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.rfind("basalt-trace-", 0) == 0 && name.size() > 5 && name.compare(name.size() - 5, 5, ".json") == 0)
            ++dumps;
    }
    CHECK(dumps == 20);   // the written file (oldest by its leading time, never removed) plus 19 dummies
    for (int i = 1; i <= 6; ++i) CHECK(!fs::exists(dir / dummy_name(i)));   // the 6 oldest dummies are gone
    for (int i = 7; i <= 25; ++i) CHECK(fs::exists(dir / dummy_name(i)));   // the 19 newest stayed
    for (int i = 7; i <= 25; ++i) {
        std::error_code e2;
        fs::remove(dir / dummy_name(i), e2);
    }
    // two dumps with the same reason in quick succession share the second: the seq is what keeps them apart
    const uint64_t t2 = rec.request_dump("twice");
    CHECK(t2 != 0);
    std::string p1, e1;
    bool got1 = false;
    for (int i = 0; i < 500 && !got1; ++i) {
        got1 = rec.take_result(t2, p1, e1) == DumpState::done;
        if (!got1) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(got1);
    CHECK(e1.empty());
    const uint64_t t3 = rec.request_dump("twice");
    CHECK(t3 != 0);
    std::string p2, e2;
    bool got2 = false;
    for (int i = 0; i < 500 && !got2; ++i) {
        got2 = rec.take_result(t3, p2, e2) == DumpState::done;
        if (!got2) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(got2);
    CHECK(e2.empty());
    CHECK(p1 != p2);
    CHECK(p1.find("-twice.json") != std::string::npos && p2.find("-twice.json") != std::string::npos);
    CHECK(fs::exists(p1) && fs::exists(p2));
    CHECK(rec.dropped() == 0);
    rec.stop();
    CHECK(!rec.running());
    CHECK(lane_ring(0) == nullptr);   // the rings are disabled again
    std::string npath, nerr;
    // after stop() both guards say no (running_ is false and stop_ is set), so this one check covers a stopped
    // recorder either way; the in-between moment (stop_ set, its thread not joined yet) cannot be made to happen
    // deterministically from a test
    CHECK(rec.request_dump("late") == 0);   // stopped: no more requested dumps
    fs::remove_all(dir, ec);
    (void) npath;
    (void) nerr;
}

// The pruning's two budgets: the `error` dumps keep their own newest 3, all others the newest 20.  With the
// recorder stopped, dump_now writes its dumps directly, so the 30 of them need no thread.
void error_pruning() {
    const fs::path dir = fs::path(BASALT_TEST_TMPDIR) / ("trace_recorder_prune_" + pid_tag());
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    CHECK(!ec);
    Recorder& rec = Recorder::get();
    std::string err;
    CHECK(rec.start(1.0, dir.string(), err));
    rec.stop();
    std::string path, derr;
    for (int i = 0; i < 5; ++i) CHECK(rec.dump_now("error", path, derr) && derr.empty());
    for (int i = 0; i < 25; ++i) CHECK(rec.dump_now("other", path, derr) && derr.empty());
    size_t n_err = 0, n_other = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.rfind("basalt-trace-", 0) != 0 || name.size() <= 5 || name.compare(name.size() - 5, 5, ".json") != 0)
            continue;
        if (name.find("-error.json") != std::string::npos) ++n_err; else ++n_other;
    }
    CHECK(n_err == 3);     // 5 error dumps: the newest 3 stayed
    CHECK(n_other == 20);  // 25 others: the newest 20 stayed
    fs::remove_all(dir, ec);
}

}  // namespace

// Tickets: every request gets its own answer.  Results are kept per ticket (the oldest untaken one drops when
// a 9th finishes), a ticket's result is taken once, and a ticket never issued or already answered is `gone` at
// once, so no caller ever waits for a result that cannot come.
void ticket_results() {
    const fs::path dir = fs::path(BASALT_TEST_TMPDIR) / ("trace_recorder_tickets_" + pid_tag());
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    CHECK(!ec);
    Recorder& rec = Recorder::get();
    std::string err;
    CHECK(rec.start(1.0, dir.string(), err));
    std::string path, derr;
    // One dump at a time, checked against a dump that may be over by the next call: a test cannot hold the
    // recorder mid-write, so retry (at most 50 tries) until a second request is refused while the first one is
    // in flight.  Every busy result is taken, so none of these dumps counts against the kept 8.
    bool refused_seen = false;
    for (int i = 0; i < 50 && !refused_seen; ++i) {
        uint64_t a = 0;
        for (int k = 0; k < 500 && (a = rec.request_dump("busy")) == 0; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(a != 0);
        const uint64_t b = rec.request_dump("busy2");   // at once: accepted only if a was already over
        if (b == 0) refused_seen = true;   // b was refused while a was the waiting or the writing one
        DumpState as = rec.take_result(a, path, derr);
        CHECK(as != DumpState::gone);   // a is waiting, being written or just finished: it can never be gone
        for (int k = 0; k < 500 && as != DumpState::done; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            as = rec.take_result(a, path, derr);
        }
        CHECK(as == DumpState::done);
        CHECK(fs::exists(path));
        if (b != 0) {   // a was over when b came, so b's dump runs now: take its result too
            DumpState bs = rec.take_result(b, path, derr);
            for (int k = 0; k < 500 && bs != DumpState::done; ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                bs = rec.take_result(b, path, derr);
            }
            CHECK(bs == DumpState::done);
        }
    }
    CHECK(refused_seen);
    const uint64_t t1 = rec.request_dump("first");
    CHECK(t1 != 0);
    // a request is refused until the previous dump ended, so the request that comes through says the one
    // before it is done - and its result waits untaken under its ticket
    uint64_t t2 = 0;
    for (int i = 0; i < 500 && (t2 = rec.request_dump("second")) == 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(t2 != 0);
    uint64_t t3 = 0;
    for (int i = 0; i < 500 && (t3 = rec.request_dump("third")) == 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(t3 != 0);
    CHECK(rec.take_result(t2, path, derr) == DumpState::done);   // the results taken in the other order
    CHECK(path.find("-second.json") != std::string::npos);
    CHECK(rec.take_result(t1, path, derr) == DumpState::done);
    CHECK(path.find("-first.json") != std::string::npos);
    CHECK(rec.take_result(t1, path, derr) == DumpState::gone);   // taken once
    CHECK(rec.take_result(t3 + 1000000, path, derr) == DumpState::gone);   // a ticket never issued
    for (int i = 0; i < 500 && rec.take_result(t3, path, derr) != DumpState::done; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(path.find("-third.json") != std::string::npos);
    // nine dumps with none of their results taken
    const uint64_t oldest = rec.request_dump("oldest");
    CHECK(oldest != 0);
    uint64_t later[8];
    for (int i = 0; i < 8; ++i) {
        uint64_t t = 0;
        for (int k = 0; k < 500 && (t = rec.request_dump("newer")) == 0; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(t != 0);
        later[i] = t;   // the request came through: the dump before it is over, its result kept
    }
    // the stop comes before the checks: thread_main takes the stop flag and a pending request in one turn under
    // mx_ and writes that dump before it exits, so the kept results are fixed now - later[0..7], with `oldest`
    // pushed out by the eighth newer result - and nothing can drop one behind the checks' backs.
    rec.stop();
    CHECK(!rec.running());
    CHECK(rec.take_result(oldest, path, derr) == DumpState::gone);   // pushed out by 8 newer results
    for (int i = 0; i < 8; ++i) {   // the eight kept ones, each with its written file
        CHECK(rec.take_result(later[i], path, derr) == DumpState::done);
        CHECK(fs::exists(path));
    }
    fs::remove_all(dir, ec);
}

int main() {
    json_text();
    recorder_end_to_end();
    error_pruning();
    ticket_results();
    if (g_fail) return 1;
    std::printf("trace_recorder_test: all passed\n");
    return 0;
}
