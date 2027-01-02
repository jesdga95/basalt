// src/models/mistral5/tp_peer_route.hpp - Pure host routing resolution for TP=2 + shadow-cached peer experts.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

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

/// Orders main-GPU resident `(layer, expert)` pairs coldest-first for peer shadow caching.
/// `rank_order` has shape `[n_layers * n_expert]` storing `rank_pos -> expert_id` (0 = hottest, n_expert-1 = coldest),
/// matching `build_expert_rank`. When `rank_order` is empty or incomplete, falls back to descending `slot` index.
inline std::vector<std::pair<int, int>> tp_peer_order_shadow_candidates(
    int n_layers, int n_expert, const std::vector<uint8_t>& owner, uint8_t cpu_owner,
    const std::vector<int32_t>& rank_order, const std::vector<int32_t>& slot) {
    const size_t total = (size_t) n_layers * (size_t) n_expert;
    std::vector<std::pair<int, int>> out;
    out.reserve(total / 2);
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e)
            if (owner[(size_t) l * (size_t) n_expert + (size_t) e] != cpu_owner) out.emplace_back(l, e);
    if (rank_order.size() >= total) {
        std::vector<uint32_t> pos_of(total, 0);
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * (size_t) n_expert;
            for (int pos = 0; pos < n_expert; ++pos) {
                const int32_t e = rank_order[base + (size_t) pos];
                if (e >= 0 && e < n_expert) pos_of[base + (size_t) e] = (uint32_t) pos;
            }
        }
        std::sort(out.begin(), out.end(), [&](auto a, auto b) {
            const size_t ia = (size_t) a.first * (size_t) n_expert + (size_t) a.second;
            const size_t ib = (size_t) b.first * (size_t) n_expert + (size_t) b.second;
            if (pos_of[ia] != pos_of[ib]) return pos_of[ia] > pos_of[ib];
            return a < b;
        });
    } else {
        std::sort(out.begin(), out.end(), [&](auto a, auto b) {
            const size_t ia = (size_t) a.first * (size_t) n_expert + (size_t) a.second;
            const size_t ib = (size_t) b.first * (size_t) n_expert + (size_t) b.second;
            if (slot[ia] != slot[ib]) return slot[ia] > slot[ib];
            return a < b;
        });
    }
    return out;
}

}  // namespace basalt::models::mistral5
