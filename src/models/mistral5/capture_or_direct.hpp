// src/models/mistral5/capture_or_direct.hpp - a shape's work captured as a graph, or run direct when the card has no memory for the graph.
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace basalt::models::mistral5 {

enum class CaptureRun { Captured, Direct, Failed };

/// `body` launches the shape's work into `stream`. Captured: `graph` holds it and has run. Direct: the graph found no device
/// memory, so nothing of it ran; `recover` cleared up and `body` ran again, without a graph. Failed: `err` says why.
template <class Graph, class Stream, class Body, class Recover>
CaptureRun capture_or_direct(Graph& graph, Stream stream, Body&& body, Recover&& recover, std::string& err) {
    if (!graph.begin(stream, err)) return CaptureRun::Failed;
    body();
    if (graph.end(stream, err) && graph.launch(stream, err)) return CaptureRun::Captured;
    if (graph.status() != cudaErrorMemoryAllocation) return CaptureRun::Failed;
    err.clear();
    recover();
    body();
    return CaptureRun::Direct;
}

}  // namespace basalt::models::mistral5
