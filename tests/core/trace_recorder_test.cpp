// tests/core/trace_recorder_test.cpp - the flight recorder: chrome_json's exact text (a range and a mark on two
// lanes, the metadata names, otherData, the start-time merge) and, when python3 is on PATH, that the whole output
// parses as JSON; and a Recorder end to end: start(1.0, a temp dir), events pushed through the rings from this
// thread, request_dump and take_result, a second request refused while one is pending, events older than the
// window kept out of the dump, the dump name (epoch ms, pid, seq, reason), the newest-20 pruning by that leading
// time - the file just written never removed, even though it sorts oldest - two same-reason dumps getting two
// names, and stop().
#include "basalt/core/trace_recorder.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/platform/system.hpp"

#include <chrono>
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
    CHECK(rec.request_dump("test"));
    CHECK(!rec.request_dump("again"));   // one dump at a time: refused while one is pending or writing
    std::string path, derr;
    bool got = false;
    for (int i = 0; i < 500 && !got; ++i) {   // up to 5 s: the thread wakes within one 20 ms tick
        got = rec.take_result(path, derr);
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
    CHECK(!rec.take_result(path, derr));   // a finished dump is taken once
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
    CHECK(rec.request_dump("twice"));
    std::string p1, e1;
    bool got1 = false;
    for (int i = 0; i < 500 && !got1; ++i) {
        got1 = rec.take_result(p1, e1);
        if (!got1) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(got1);
    CHECK(e1.empty());
    CHECK(rec.request_dump("twice"));
    std::string p2, e2;
    bool got2 = false;
    for (int i = 0; i < 500 && !got2; ++i) {
        got2 = rec.take_result(p2, e2);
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
    CHECK(!rec.request_dump("late"));   // stopped: no more requested dumps
    fs::remove_all(dir, ec);
    (void) npath;
    (void) nerr;
}

}  // namespace

int main() {
    json_text();
    recorder_end_to_end();
    if (g_fail) return 1;
    std::printf("trace_recorder_test: all passed\n");
    return 0;
}
