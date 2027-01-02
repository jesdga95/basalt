// include/basalt/core/capture_or_direct.hpp - a shape's work captured as a graph, or run direct when the card has no memory for the graph.
#pragma once

#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <string>

namespace basalt::core {

enum class CaptureRun { Captured, Direct, Failed };

/// `body` launches the shape's work into `stream`. Captured: `graph` holds it and has run. Direct: the capture found no device
/// memory at its start or end, so nothing of it ran; `recover` cleared up and `body` ran without a graph. Failed: `err` says
/// why. A launch that fails stays a failure, whatever its code: its work may have been submitted.
/// When requested, record the end of capture and instantiation before submitting the first replay.
template <class Graph, class Stream, class Body, class Recover>
CaptureRun capture_or_direct(Graph& graph, Stream stream, Body&& body, Recover&& recover, std::string& err,
                             std::chrono::steady_clock::time_point* capture_end = nullptr,
                             typename Graph::Priority priority = Graph::Priority::Launch) {
    bool captured = graph.begin(stream, err);
    if (captured) {
        try {
            body();
        } catch (...) {
            // A failed copy can throw while the shared stream is still recording.
            graph.discard();
            throw;
        }
        captured = graph.end(stream, err, priority);
    }
    if (captured) {
        if (capture_end) *capture_end = std::chrono::steady_clock::now();
        return graph.launch(stream, err) ? CaptureRun::Captured : CaptureRun::Failed;
    }
    if (graph.status() != cudaErrorMemoryAllocation) return CaptureRun::Failed;
    err.clear();
    if (!recover(err)) return CaptureRun::Failed;
    body();
    return CaptureRun::Direct;
}

/// The usual `recover`: the error taken back and the stream drained; false when the stream itself failed.
inline bool capture_dropped(cudaStream_t stream, std::string& err) {
    (void) cudaGetLastError();
    const cudaError_t rc = cudaStreamSynchronize(stream);
    if (rc != cudaSuccess) err = cudaGetErrorString(rc);
    return rc == cudaSuccess;
}

}  // namespace basalt::core
