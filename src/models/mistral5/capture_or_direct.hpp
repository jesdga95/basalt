// src/models/mistral5/capture_or_direct.hpp - a shape's work captured as a graph, or run direct when the card has no memory for the graph.
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace basalt::models::mistral5 {

enum class CaptureRun { Captured, Direct, Failed };

/// `body` launches the shape's work into `stream`. Captured: `graph` holds it and has run. Direct: the capture found no device
/// memory at its start or end, so nothing of it ran; `recover` cleared up and `body` ran without a graph. Failed: `err` says
/// why. A launch that fails stays a failure, whatever its code: its work may have been submitted.
template <class Graph, class Stream, class Body, class Recover>
CaptureRun capture_or_direct(Graph& graph, Stream stream, Body&& body, Recover&& recover, std::string& err) {
    bool captured = graph.begin(stream, err);
    if (captured) {
        body();
        captured = graph.end(stream, err);
    }
    if (captured) return graph.launch(stream, err) ? CaptureRun::Captured : CaptureRun::Failed;
    if (graph.status() != cudaErrorMemoryAllocation) return CaptureRun::Failed;
    err.clear();
    if (!recover(err)) return CaptureRun::Failed;
    body();
    return CaptureRun::Direct;
}

}  // namespace basalt::models::mistral5
