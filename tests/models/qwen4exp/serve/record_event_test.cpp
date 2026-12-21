// tests/models/qwen4exp/serve/record_event_test.cpp - record_event fences a failed record by draining
// its stream, so a caller that proceeds after a true return has the stream's work done even though the
// event was never recorded.  The fault case needs two devices: an event created on one and a stream on
// the other makes cudaEventRecord fail with an invalid handle.  It queues a 1 GiB pinned copy, which
// stays in flight past the call, and asserts the stream is idle immediately after record_event returns:
// without the drain that assertion fails.  With one device the fault case cannot run, so the test
// reports skip (77) after the happy path; a runner that cannot allocate the 1 GiB pair skips likewise.
#include "basalt/models/qwen4exp/serve/record_event.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

using basalt::models::qwen4exp::serve::record_event;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void cleanup(cudaEvent_t ev, cudaStream_t s) {
    if (s != nullptr) check(cudaStreamDestroy(s), "destroy stream");
    if (ev != nullptr) check(cudaEventDestroy(ev), "destroy event");
}

}  // namespace

int main() {
    int n = 0;
    check(cudaGetDeviceCount(&n), "device count");
    if (n < 1) return 77;

    // Happy path: event and stream on the same device.
    check(cudaSetDevice(0), "set device 0");
    cudaStream_t s = nullptr;
    cudaEvent_t ev = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "create stream");
    check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "create event");
    if (!record_event(ev, s, 0, "record_event happy path")) {
        std::fprintf(stderr, "happy path: record_event returned false\n");
        return 1;
    }
    check(cudaEventSynchronize(ev), "happy path: event sync");
    if (cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "happy path: sticky error left set\n");
        return 1;
    }
    cleanup(ev, s);

    if (n < 2) {
        std::printf("record_event: happy path only (one device); fault case skipped\n");
        return 77;
    }

    // Fault: the event lives on device 0, the stream on device 1.  The record fails; the drain fences
    // the stream, so record_event returns true and leaves no sticky error behind.
    check(cudaSetDevice(0), "set device 0");
    check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "create event on device 0");
    check(cudaSetDevice(1), "set device 1");
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "create stream on device 1");
    // A large pinned copy stays in flight past the call, so cudaStreamQuery(s) can only read complete
    // after the drain inside record_event.  Small pageable copies would already be done by then.
    constexpr size_t kCopyBytes = 1u << 30;   // 1 GiB: far longer than the log-and-drain path
    unsigned char* host = nullptr;
    unsigned char* dev = nullptr;
    if (const cudaError_t e = cudaHostAlloc(&host, kCopyBytes, cudaHostAllocDefault); e == cudaErrorMemoryAllocation) {
        std::printf("record_event: cannot allocate 1 GiB pinned host; fault case skipped\n");
        (void) cudaGetLastError();
        cleanup(ev, s);
        return 77;
    } else {
        check(e, "allocate pinned host");
    }
    if (const cudaError_t e = cudaMalloc(&dev, kCopyBytes); e == cudaErrorMemoryAllocation) {
        std::printf("record_event: cannot allocate 1 GiB on device 1; fault case skipped\n");
        (void) cudaGetLastError();
        check(cudaFreeHost(host), "free pinned host");
        cleanup(ev, s);
        return 77;
    } else {
        check(e, "allocate device");
    }
    check(cudaMemcpyAsync(dev, host, kCopyBytes, cudaMemcpyHostToDevice, s), "queue large pinned copy");
    if (!record_event(ev, s, 1, "record_event wrong device")) {
        std::fprintf(stderr, "wrong device: record_event returned false (drain should have fenced it)\n");
        check(cudaFree(dev), "free device");
        check(cudaFreeHost(host), "free pinned host");
        return 1;
    }
    if (cudaStreamQuery(s) != cudaSuccess) {
        std::fprintf(stderr, "wrong device: stream still busy after record_event (drain missing?)\n");
        check(cudaFree(dev), "free device");
        check(cudaFreeHost(host), "free pinned host");
        return 1;
    }
    if (cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "wrong device: sticky error left set\n");
        check(cudaFree(dev), "free device");
        check(cudaFreeHost(host), "free pinned host");
        return 1;
    }
    check(cudaFree(dev), "free device");
    check(cudaFreeHost(host), "free pinned host");
    cleanup(ev, s);
    std::printf("record_event: happy path and wrong-device drain fence: PASS\n");
    return 0;
}
