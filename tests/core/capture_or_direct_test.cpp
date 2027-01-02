// tests/core/capture_or_direct_test.cpp - host test of a capture that finds no device memory: the work runs direct.
#include "basalt/core/capture_or_direct.hpp"

#include <cstdio>

namespace {

using basalt::core::capture_or_direct;
using basalt::core::CaptureRun;

int fails = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("capture_or_direct_test: FAIL %s\n", what);
    ++fails;
}

std::string calls;   // b begin, w the work, e end, l launch, r recover

struct FakeGraph {
    bool begins = true, ends = true, launches = true, recovers = true;
    cudaError_t code = cudaSuccess;
    bool step(char c, bool ok, std::string& err) {
        calls += c;
        if (!ok) err = "refused";
        return ok;
    }
    bool begin(int, std::string& err) { return step('b', begins, err); }
    bool end(int, std::string& err) { return step('e', ends, err); }
    bool launch(int, std::string& err) { return step('l', launches, err); }
    cudaError_t status() const { return code; }
};

CaptureRun run(FakeGraph g, std::string& err) {
    calls.clear();
    err.clear();
    return capture_or_direct(g, 0, [] { calls += 'w'; }, [&](std::string& e) { calls += 'r'; if (!g.recovers) e = "refused"; return g.recovers; }, err);
}

}  // namespace

int main() {
    std::string err;
    FakeGraph g;
    check(run(g, err) == CaptureRun::Captured && calls == "bwel" && err.empty(), "a capture with room runs as its graph, once");

    // Check the timing boundary without relying on wall-clock resolution or actual device work.
    struct TimedGraph : FakeGraph {
        using Time = std::chrono::steady_clock::time_point;
        Time stamp = Time::min();
        bool end(int s, std::string& e) {
            check(stamp == Time::min(), "capture includes graph instantiation");
            return FakeGraph::end(s, e);
        }
        bool launch(int s, std::string& e) {
            check(stamp != Time::min(), "capture excludes the first replay");
            return FakeGraph::launch(s, e);
        }
    } timed;
    auto measure = [&] {
        timed.stamp = TimedGraph::Time::min();
        return capture_or_direct(timed, 0, [] {}, [](std::string&) { return true; }, err, &timed.stamp);
    };
    check(measure() == CaptureRun::Captured, "a timed capture still launches");
    timed.ends = false;
    timed.code = cudaErrorMemoryAllocation;
    check(measure() == CaptureRun::Direct && timed.stamp == TimedGraph::Time::min(), "a direct fallback has no capture time");

    g.ends = false;
    g.code = cudaErrorMemoryAllocation;
    check(run(g, err) == CaptureRun::Direct && calls == "bwerw" && err.empty(), "no memory for the graph: clear up, then run direct, no error");

    g.recovers = false;
    check(run(g, err) == CaptureRun::Failed && calls == "bwer" && err == "refused", "a stream that failed stops the window");

    g.recovers = true;
    g.code = cudaErrorInvalidValue;
    check(run(g, err) == CaptureRun::Failed && calls == "bwe" && err == "refused", "another capture error is reported and nothing runs again");

    g = {};
    g.launches = false;
    check(run(g, err) == CaptureRun::Failed && calls == "bwel" && err == "refused", "a graph that does not launch is reported");
    g.code = cudaErrorMemoryAllocation;
    check(run(g, err) == CaptureRun::Failed && calls == "bwel" && err == "refused", "nor does its work run again when memory is the reason");

    g = {};
    g.begins = false;
    check(run(g, err) == CaptureRun::Failed && calls == "b" && err == "refused", "a capture that does not start runs nothing");
    g.code = cudaErrorMemoryAllocation;
    check(run(g, err) == CaptureRun::Direct && calls == "brw" && err.empty(), "no memory at the start: the work runs once, direct");

    if (fails == 0) std::printf("capture_or_direct_test: ok\n");
    return fails == 0 ? 0 : 1;
}
