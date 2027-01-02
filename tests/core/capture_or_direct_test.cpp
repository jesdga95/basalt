// tests/core/capture_or_direct_test.cpp - host test of a capture that finds no device memory: the work runs direct.
#include "basalt/core/capture_or_direct.hpp"

#include "basalt/core/graph.hpp"

#include <cstdio>
#include <cstring>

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
    using Priority = basalt::core::CapturedGraph::Priority;
    bool begins = true, ends = true, launches = true, recovers = true;
    cudaError_t code = cudaSuccess;
    bool step(char c, bool ok, std::string& err) {
        calls += c;
        if (!ok) err = "refused";
        return ok;
    }
    bool begin(int, std::string& err) { return step('b', begins, err); }
    void discard() noexcept { calls += 'd'; }
    bool end(int, std::string& err, Priority priority) { return step(priority == Priority::Captured ? 'p' : 'e', ends, err); }
    bool launch(int, std::string& err) { return step('l', launches, err); }
    cudaError_t status() const { return code; }
};

CaptureRun run(FakeGraph g, std::string& err) {
    calls.clear();
    err.clear();
    return capture_or_direct(g, 0, [] { calls += 'w'; }, [&](std::string& e) { calls += 'r'; if (!g.recovers) e = "refused"; return g.recovers; }, err);
}

// Optional device check. The default test still runs on hosts without a GPU.
void stream_reuse() {
    cudaStream_t stream = nullptr;
    int* buf = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&buf, sizeof(int)) != cudaSuccess) {
        check(false, "device setup");
        if (stream) cudaStreamDestroy(stream);
        return;
    }
    {
        basalt::core::CapturedGraph graph;
        std::string err;
        auto recover = [](std::string&) { return false; };
        auto record = [&] { check(cudaMemsetAsync(buf, 0, sizeof(int), stream) == cudaSuccess, "record memset"); };
        struct CopyFailure {};
        try {
            capture_or_direct(graph, stream, [&] { record(); throw CopyFailure{}; }, recover, err);
            check(false, "device work failure must propagate");
        } catch (const CopyFailure&) {
            cudaStreamCaptureStatus state{};
            check(cudaStreamIsCapturing(stream, &state) == cudaSuccess && state == cudaStreamCaptureStatusNone,
                  "the stream left capture mode");
        }
        check(capture_or_direct(graph, stream, record, recover, err) == CaptureRun::Captured &&
                  cudaStreamSynchronize(stream) == cudaSuccess,
              "fresh capture and replay on the same stream");
    }
    cudaFree(buf);
    cudaStreamDestroy(stream);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--device") == 0) stream_reuse();
    std::string err;
    FakeGraph g;
    check(run(g, err) == CaptureRun::Captured && calls == "bwel" && err.empty(), "a capture with room runs as its graph, once");

    calls.clear();
    const auto ran = capture_or_direct(g, 0, [] { calls += 'w'; }, [](std::string&) { return false; }, err, nullptr,
                                       FakeGraph::Priority::Captured);
    check(ran == CaptureRun::Captured && calls == "bwpl", "the verifier keeps each captured stream's priority");

    // Check the timing boundary without relying on wall-clock resolution or actual device work.
    struct TimedGraph : FakeGraph {
        using Time = std::chrono::steady_clock::time_point;
        Time stamp = Time::min();
        bool end(int s, std::string& e, Priority priority) {
            check(stamp == Time::min(), "capture includes graph instantiation");
            return FakeGraph::end(s, e, priority);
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

    for (bool capturing : {true, false}) {
        calls.clear();
        err.clear();
        g.begins = capturing;
        g.code = cudaErrorMemoryAllocation;
        struct CopyFailure {};
        try {
            capture_or_direct(g, 0, [] { calls += 'w'; throw CopyFailure{}; },
                              [](std::string&) { calls += 'r'; return true; }, err);
            check(false, "the work failure must propagate");
        } catch (const CopyFailure&) {
            check(calls == (capturing ? "bwd" : "brw"), "discard only an active capture, without retry or launch");
        }
    }

    if (fails == 0) std::printf("capture_or_direct_test: ok\n");
    return fails == 0 ? 0 : 1;
}
