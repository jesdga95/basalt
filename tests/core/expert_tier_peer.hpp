#pragma once

#include "basalt/core/expert_tier.hpp"

#include <string>

// An armed host share belongs to the worker until it publishes the plan.
// Exercise that interval without racing two host threads.
inline bool check_worker_finish(basalt::core::ExpertTier& tier, const basalt::kernels::NativeExpertLayout& layout,
                                int layer, float* rows) {
    auto* peer = tier.peer_for(layer);
    std::string err;
    if (!peer || peer->p2p_signal() || !peer->arm(layout, rows, 1, 1, 1, err)) return false;
    tier.settle();
    const bool retained = peer->armed();
    return peer->finish(nullptr, err) && retained;
}
