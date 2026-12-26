// src/models/mistral5/capture_or_direct_test.cpp - host test of a capture that finds no device memory: the work runs direct.
#include "models/mistral5/capture_or_direct.hpp"

#include <cstdio>

namespace {

using basalt::models::mistral5::capture_or_direct;
using basalt::models::mistral5::CaptureRun;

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
