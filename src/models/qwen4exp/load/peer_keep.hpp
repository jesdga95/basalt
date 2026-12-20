#pragma once
// src/models/qwen4exp/load/peer_keep.hpp - the keep a gpu-mode peer card holds for itself before its expert tier is
// dealt: the terms below, summed and rounded up to whole MiB.  The start (resident_plan) measures a peer's free memory
// after its tier loads, so the tier's term is 0 there; the dry run (memory_plan) reads the card idle, so its tier term
// carries the tier's own loads.  Both sides sum through this one sizing: the plan's room and the start's room leave the
// same terms out.
#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::engine_local {

struct PeerKeep {
    uint64_t tier = 0;     ///< the tier's own loads on the card: its buffers and the runtime its streams, events and kernel modules take
    uint64_t pin_map = 0;  ///< the page-locked host mappings charged to every card
    uint64_t split = 0;    ///< the verify head's and the GDN mixer's rows the first peer loads after its tier fills
    uint64_t prompt = 0;   ///< the first peer's prefill buffers
};

inline uint64_t peer_keep_bytes(const PeerKeep& k, bool first) {
    const uint64_t sum = k.tier + k.pin_map + (first ? k.split + k.prompt : 0);
    return (sum + ((uint64_t) 1 << 20) - 1) >> 20 << 20;   // whole MiB
}

// The automatic plan already includes backed prompt slots and swap places. A smaller explicit
// budget packs experts first, with swap places beside them when physical RAM allows.
inline uint64_t peer_arena_estimate(uint64_t planned, uint64_t budget, uint64_t experts, uint64_t lend, uint64_t spares) {
    if (!budget) return planned;
    if (budget < experts + spares) return (std::min)(budget, experts) + spares;
    return (std::min)(budget, experts + spares + lend);
}

/// Inputs for estimating the page-table VRAM (`pin_mapping_bytes`) a peer card must reserve before its expert tier fills:
///   - Post-`resident_load` (`before_resident_load == false`): exact `pin_mapping_bytes(pin_pending_bytes)` (0 when host
///     VMM mapped the complement on the main card only, or when the complement is pageable).
///   - Pre-`resident_load` (`before_resident_load == true`, e.g. `--peer-exclusive` where `pin_pending_bytes == 0`):
///     0 when single/peer host VMM will map on the main card only (`host_vmm_main_only`), or
///     `pin_mapping_bytes(arena_est_bytes)` when portable registration will map the RAM complement across every card.
struct PeerPinMapAsk {
    uint64_t pin_pending_bytes = 0;
    bool before_resident_load = false;
    bool host_vmm_main_only = false;
    bool resident_pin = false;
    uint64_t arena_est_bytes = 0;
};

inline uint64_t peer_pin_map_bytes(const PeerPinMapAsk& a, uint64_t (*map_bytes)(uint64_t)) {
    if (a.pin_pending_bytes > 0) return map_bytes(a.pin_pending_bytes);
    if (!a.before_resident_load) return 0;
    if (!a.resident_pin || a.host_vmm_main_only) return 0;
    return map_bytes(a.arena_est_bytes);
}

}  // namespace basalt::models::qwen4exp::engine_local
