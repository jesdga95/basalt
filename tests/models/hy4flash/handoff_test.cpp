// A failed head stream drain must leave both pinned hand-off slots intact for retry.
#include "models/hy4flash/handoff.hpp"

#include <cstdio>

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return 1;
    basalt::models::hy4flash::Handoff hand;
    std::string err;
    if (!hand.reserve(16, 0, stream, err)) return 1;
    float* const a = hand.h[0];
    float* const b = hand.h[1];
    hand.last = a;

    // Synchronizing a capturing stream is forbidden. This exercises the real failure path on one GPU.
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return 1;
    const bool reused = hand.reserve(16, 0, stream, err);
    const bool grew = hand.reserve(32, 0, stream, err);
    const bool clean = cudaPeekAtLastError() == cudaSuccess;
    cudaGraph_t graph = nullptr;
    const cudaError_t end = cudaStreamEndCapture(stream, &graph);
    if (graph) cudaGraphDestroy(graph);
    (void) cudaGetLastError();
    const bool preserved = reused && !grew && clean && end == cudaErrorStreamCaptureInvalidated &&
                           err.find(cudaGetErrorString(cudaErrorStreamCaptureUnsupported)) != std::string::npos &&
                           hand.h[0] == a && hand.h[1] == b && hand.last == a && hand.floats == 16;
    if (!preserved) std::printf("hand-off growth did not preserve slots and stream error: %s\n", err.c_str());
    const bool retried = hand.reserve(32, 0, stream, err) && hand.floats == 32 && hand.h[0] && hand.h[1];
    for (float* p : hand.h) if (p) cudaFreeHost(p);
    cudaStreamDestroy(stream);
    return preserved && retried ? 0 : 1;
}
