// src/models/mistral5/split_graph.hpp - shared split transport declarations (must not include split_run.hpp or session_internal.hpp).
#pragma once

#include "models/mistral5/split_plan.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {

struct SplitHop {
    SplitHopTransport transport = SplitHopTransport::kLegacyMapped;
    float* dst_dev[2] = {};  ///< kPeer only: destination-device staging slots
    float* pinned[2] = {};   ///< kAsyncMapped only: pinned double buffers
    cudaEvent_t ready[2] = {};
    cudaEvent_t consumed[2] = {};
    int slot = 0;
    uint64_t bytes = 0;
};

SplitHopTransport split_hop_transport(int src_dev, int dst_dev, bool same,
                                      bool src_peer, bool dst_peer);
uint64_t split_hop_bytes(int rows, int n_embd, SplitHopTransport transport);

}  // namespace basalt::models::mistral5
