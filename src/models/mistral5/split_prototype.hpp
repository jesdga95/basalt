// src/models/mistral5/split_prototype.hpp - scratch GPU prototype interfaces for split-mode optimizations.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5::split_prototype {

enum class TransportRingEventKind {
    kSourceCopy,
    kReadyRecord,
    kDestWaitReady,
    kDestCopy,
    kConsumedRecord,
    kSourceWaitConsumed,
    kSlotReuse,
    kStreamSynchronize,
};

struct TransportRingEvent {
    TransportRingEventKind kind = TransportRingEventKind::kSourceCopy;
    int slice = 0;
    int slot = 0;
    int dev = 0;
};

struct TransportRingObserver {
    std::vector<TransportRingEvent> events;
    int total_stream_syncs = 0;
    int slice_loop_stream_syncs = 0;
    int drain_stream_syncs = 0;
    bool bitwise_match = false;
    int slices_run = 0;

    void record(TransportRingEventKind kind, int slice, int slot, int dev) {
        if (kind == TransportRingEventKind::kStreamSynchronize) ++total_stream_syncs;
        events.push_back(TransportRingEvent{kind, slice, slot, dev});
    }
};

bool transport_ring_probe(int src_dev, int dst_dev, int rows, int n_embd, bool peer, std::string& err);

/// A cross-card wait/record/copy-out seen by a split hop, tagged by whether it happened
/// while a per-card graph capture was open. `CapturedGraph` exposes no node types, so this
/// observer is the evidence that destination waits and cross-card event records stay outside
/// capture: the prototype marks capture open only between `CapturedGraph::begin`/`end`, and
/// the window-hop paths in split_run.cpp note every wait, record and peer copy-out here.
enum class GraphCaptureEventKind {
    kDestWait,       ///< cudaStreamWaitEvent on a destination stream for a hop event
    kSourceWait,     ///< cudaStreamWaitEvent on a source stream for a consumed event
    kEventRecord,    ///< cudaEventRecord of a hop event (ready / consumed / done)
    kPeerCopyOut,    ///< copy_peer launched on a source stream toward another card
};

struct GraphCaptureEvent {
    GraphCaptureEventKind kind = GraphCaptureEventKind::kDestWait;
    int dev = 0;
    bool captured = false;
};

struct GraphCaptureObserver {
    std::vector<GraphCaptureEvent> events;
    bool capturing = false;
    int captures_started = 0;
    int captures_completed = 0;
    int captured_waits = 0;
    int captured_records = 0;
    int captured_peer_copy_outs = 0;
    int outside_waits = 0;
    int outside_records = 0;
    int outside_peer_copy_outs = 0;

    void note_wait(int dev, GraphCaptureEventKind kind) {
        events.push_back({kind, dev, capturing});
        if (capturing) ++captured_waits; else ++outside_waits;
    }
    void note_record(int dev) {
        events.push_back({GraphCaptureEventKind::kEventRecord, dev, capturing});
        if (capturing) ++captured_records; else ++outside_records;
    }
    void note_peer_copy_out(int dev) {
        events.push_back({GraphCaptureEventKind::kPeerCopyOut, dev, capturing});
        if (capturing) ++captured_peer_copy_outs; else ++outside_peer_copy_outs;
    }
};

/// Test-only hook: the observer the window-hop paths record waits/records into.
GraphCaptureObserver& graph_capture_observer_for_test();
/// Mark a per-card capture open/closed (called around `CapturedGraph::begin`/`end` only).
void graph_capture_observe_begin();
void graph_capture_observe_end();

bool transport_ring_probe(int src_dev, int dst_dev, int rows, int n_embd, bool peer, std::string& err,
                          TransportRingObserver* observer);

}  // namespace basalt::models::mistral5::split_prototype
