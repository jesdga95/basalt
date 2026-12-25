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

bool transport_ring_probe(int src_dev, int dst_dev, int rows, int n_embd, bool peer, std::string& err,
                          TransportRingObserver* observer);

}  // namespace basalt::models::mistral5::split_prototype
