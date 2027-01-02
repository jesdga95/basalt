// src/core/window_sync.cpp - the timed waits and launches of a decode window (window_sync.hpp).
#include "basalt/core/window_sync.hpp"

namespace basalt::core::window_sync {

cudaError_t host_sync(cudaStream_t s) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return cudaStreamSynchronize(s);
}

cudaError_t host_sync(cudaEvent_t e) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return cudaEventSynchronize(e);
}

cudaError_t timed_graph_launch(cudaGraphExec_t g, cudaStream_t s) {
    window_clock::Timer t(window_clock::Part::launch);
    return cudaGraphLaunch(g, s);
}

}  // namespace basalt::core::window_sync
