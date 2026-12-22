// src/models/mistral5/tp_peer_route.hpp - Pure host routing resolution for TP=2 + shadow-cached peer experts.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

enum class TpExpertSource : uint8_t { MainRank0 = 0, MainRank1 = 1, PeerCard = 2, CpuRam = 3 };

/// Resolves the single active execution source for a routed expert in TP=2 + peer mode:
/// - owner == 0 / 1: executes on main GPU 0 / 1 (any peer shadow copy is inactive)
/// - owner == kCpu (2) and peer_idx >= 0: executes on peer card `peer_idx` (cold or evicted shadow)
/// - owner == kCpu (2) and peer_idx < 0: executes on CPU pool from RAM
inline TpExpertSource tp_peer_resolve_source(uint8_t owner, int peer_idx) noexcept {
    if (owner == 0) return TpExpertSource::MainRank0;
    if (owner == 1) return TpExpertSource::MainRank1;
    return peer_idx >= 0 ? TpExpertSource::PeerCard : TpExpertSource::CpuRam;
}

/// Counts how many execution paths would fire for an expert given main GPU residency (`on_gpu`),
/// doorbell dispatch (`ring_sent = !on_gpu`), and peer-vs-CPU selection inside the doorbell.
/// Must always equal 1 (never 0, never 2 — even when a main-GPU expert also has a peer shadow copy).
inline int tp_peer_active_sources(uint8_t owner, bool has_peer_copy) noexcept {
    const bool on_r0 = (owner == 0);
    const bool on_r1 = (owner == 1);
    const bool doorbell = (!on_r0 && !on_r1);
    const bool on_peer = doorbell && has_peer_copy;
    const bool on_cpu = doorbell && !has_peer_copy;
    return (int) on_r0 + (int) on_r1 + (int) on_peer + (int) on_cpu;
}

}  // namespace basalt::models::mistral5
