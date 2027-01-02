// tests/core/graph_capture_exception_test.cpp - a GraphRegistry::record whose body throws must not leave the
// stream in capture: the capture after it on the same stream has to succeed (GPU; exit 77 without a GPU).
#include "basalt/core/graph.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

using basalt::core::CapturedGraph;
using basalt::core::GraphRegistry;
using basalt::core::LayerType;

int fails = 0;

void check(bool ok, const char* what) {
    std::printf("graph_capture_exception_test: %s %s\n", what, ok ? "ok" : "FAIL");
    fails += !ok;
}

// A body that records a node: a memset is a memory node in a capture, and `end` refuses a capture of zero nodes.
void memset_body(void* stream, float* d_x) {
    cudaMemsetAsync(d_x, 0, 256 * sizeof(float), (cudaStream_t) stream);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return 1;
    float* d_x = nullptr;
    if (cudaMalloc(&d_x, 256 * sizeof(float)) != cudaSuccess) return 1;
    cudaMemset(d_x, 0xFF, 256 * sizeof(float));

    GraphRegistry reg((void*) stream);

    // 1. A body that throws after launching: record propagates the exception and records nothing.
    bool threw = false;
    std::string err;
    try {
        (void) reg.record(LayerType::GDN, 1,
                          [&] {
                              memset_body((void*) stream, d_x);
                              throw std::runtime_error("body failed mid-capture");
                          },
                          err);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "record propagates the body's exception");
    check(reg.size() == 0, "the failed capture recorded nothing");

    // 2. ...and the stream must not be left in capture: a fresh begin/end on it succeeds, and replays.
    CapturedGraph g;
    bool ok = g.begin((void*) stream, err);
    check(ok, "begin after a throwing body");
    if (ok) {
        memset_body((void*) stream, d_x);
        ok = g.end((void*) stream, err);
        check(ok, "end after a throwing body");
    }
    if (ok) {
        check(g.launch((void*) stream, err), "launch after a throwing body");
        check(g.wait_ms(5000), "wait after a throwing body");
    }
    float h[256];
    cudaMemcpy(h, d_x, sizeof h, cudaMemcpyDeviceToHost);
    bool zeroed = true;
    for (float v : h) zeroed = zeroed && v == 0.f;
    check(zeroed, "the replayed graph wrote the memset");

    // 3. The registry itself records again after the throw.
    std::string err2;
    check(reg.record(LayerType::GDN, 2, [&] { memset_body((void*) stream, d_x); }, err2),
          "record after a throwing body");
    check(reg.size() == 1, "the second record is cached");

    // A CUDA error left by the body also abandons the capture exactly once.
    check(!reg.record(LayerType::GDN, 3, [&] {
        memset_body(stream, d_x);
        cudaDeviceProp prop{};
        (void) cudaGetDeviceProperties(&prop, n);
    }, err), "record rejects the body's CUDA error");
    check(cudaPeekAtLastError() == cudaSuccess, "cleanup left no CUDA error");
    check(reg.record(LayerType::GDN, 3, [&] { memset_body(stream, d_x); }, err),
          "retry after the body's CUDA error");

    // Invalidating capture makes end itself fail. Consume that error before destruction
    // so a second EndCapture in the destructor would be visible.
    {
        CapturedGraph invalid;
        check(invalid.begin(stream, err), "begin before invalidation");
        check(cudaStreamSynchronize(stream) != cudaSuccess, "invalidate capture");
        (void) cudaGetLastError();
        check(!invalid.end(stream, err), "end rejects invalidated capture");
        (void) cudaGetLastError();
    }
    check(cudaPeekAtLastError() == cudaSuccess, "no second end after invalidation");
    check(reg.record(LayerType::GDN, 4, [&] { memset_body(stream, d_x); }, err),
          "record after invalidation");

    // An invalidating call inside the body also makes the destructor's EndCapture fail.
    check(!reg.record(LayerType::GDN, 5, [&] { (void) cudaStreamSynchronize(stream); }, err),
          "record rejects an invalidating body");
    check(cudaPeekAtLastError() == cudaSuccess, "abandoning invalid capture left no CUDA error");
    check(reg.record(LayerType::GDN, 5, [&] { memset_body(stream, d_x); }, err),
          "retry after an invalidating body");

    cudaFree(d_x);
    cudaStreamDestroy(stream);
    return fails ? 1 : 0;
}
