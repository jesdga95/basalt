// src/models/ernie55/context_policy.hpp - KV cache precision & context sizing for ERNIE-5.5-Flash (CPU-only).
#pragma once

#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::ernie55::ctxp {

enum class CacheFormat { Fp8, Fp16 };

inline bool cache_format(const std::string& s, CacheFormat& out) {
    if (s.empty() || s == "fp8") { out = CacheFormat::Fp8; return true; }
    if (s == "fp16") { out = CacheFormat::Fp16; return true; }
    return false;
}

/// Elastic MLA-DSA KV + indexer-K bytes per position across `n_dsa` DSA layers.
inline uint64_t dsa_bytes_per_position(int n_dsa, int mla_kv_lora, int mla_rope, int idx_dim, CacheFormat fmt) {
    const bool fp8 = fmt == CacheFormat::Fp8;
    return (uint64_t) n_dsa * (layout::dsa_row_bytes(fp8, mla_kv_lora, mla_rope) + layout::idx_row_bytes(fp8, idx_dim));
}

/// Bytes per context position across all HCA + MLA-DSA layers (excluding the fixed HCA sliding-window rings).
inline uint64_t bytes_per_position(int n_hca, int n_dsa, int hca_ratio, int hca_head_dim, int mla_kv_lora,
                                   int mla_rope, int idx_dim, CacheFormat fmt) {
    const bool fp8 = fmt == CacheFormat::Fp8;
    const uint64_t hca_row = layout::hca_row_bytes(fp8, hca_head_dim);
    const uint64_t hca_per_pos = (uint64_t) n_hca * ((hca_row + (uint64_t) hca_ratio - 1) / (uint64_t) hca_ratio);
    return hca_per_pos + dsa_bytes_per_position(n_dsa, mla_kv_lora, mla_rope, idx_dim, fmt);
}

/// The positions each session backs at start: the elastic base (kElasticKvBase solo, kElasticKvBaseBatch batch), never more
/// than the context. A --kv-pool floor is held beside them, the model's (core/kv_floor.hpp; floor_positions).
inline int64_t dsa_base_positions(int64_t asked, int sessions) {
    return std::min<int64_t>(asked, sessions > 1 ? core::kElasticKvBaseBatch : core::kElasticKvBase);
}

/// The positions of the MLA-DSA caches the start backs or holds, every session's together: their bases, or the floor
/// --kv-pool full|N holds when that is more (full: every session at the whole context; N tokens, at most that).
inline int64_t startup_positions(int64_t asked, int sessions, int64_t kv_floor) {
    const int64_t whole = (int64_t) std::max(sessions, 1) * asked;
    const int64_t held = kv_floor == core::kKvFloorFull ? whole : std::min(kv_floor, whole);
    return std::max((int64_t) std::max(sessions, 1) * dsa_base_positions(asked, sessions), held);
}

/// Startup KV bytes for one session: fixed HCA compressed rows (full context, ~1.2 MiB/layer at 262K) plus
/// the elastic MLA-DSA caches backed up to `base` positions (kElasticKvBase solo, kElasticKvBaseBatch batch).
inline uint64_t startup_kv_bytes(int64_t asked, int n_hca, int n_dsa, int hca_ratio, int hca_head_dim,
                                 int mla_kv_lora, int mla_rope, int idx_dim, CacheFormat fmt, int sessions = 1) {
    const bool fp8 = fmt == CacheFormat::Fp8;
    const uint64_t hca_row = layout::hca_row_bytes(fp8, hca_head_dim);
    const uint64_t hca_comp = (uint64_t) n_hca * ((uint64_t) asked / (uint64_t) std::max(1, hca_ratio) + 2) * hca_row;
    const int64_t base = dsa_base_positions(asked, sessions);
    return hca_comp + (uint64_t) base * dsa_bytes_per_position(n_dsa, mla_kv_lora, mla_rope, idx_dim, fmt);
}

/// Positions the split's cards can back together: a position costs the DSA layers of every card that owns any,
/// so the ceiling is limited by the card with the tightest spare-VRAM / DSA-bytes ratio.
inline int64_t split_ceiling(int64_t backed, int64_t full, int n_cards, const double* spare, const double* cell_bytes) {
    int64_t room = full;
    bool any = false;
    for (int c = 0; c < n_cards; ++c) {
        if (cell_bytes[c] <= 0.0) continue;
        const int64_t n = backed + (int64_t) (std::max(0.0, spare[c]) / cell_bytes[c]);
        room = !any ? n : std::min(room, n);
        any = true;
    }
    return std::min(full, room);
}

struct Plan {
    int64_t context = 0;
    uint64_t kv_bytes = 0;
    std::string error;
};

inline Plan plan_context(int64_t asked, int64_t max_pos, uint64_t free_vram, int n_hca, int n_dsa, int hca_ratio,
                         int hca_head_dim, int mla_kv_lora, int mla_rope, int idx_dim, CacheFormat fmt,
                         int sessions = 1) {
    Plan p;
    if (asked < 1024 || asked > max_pos) {
        p.error = "--max-context " + std::to_string(asked) + " out of range [1024, " + std::to_string(max_pos) + "]";
        return p;
    }
    p.context = asked;
    p.kv_bytes = startup_kv_bytes(asked, n_hca, n_dsa, hca_ratio, hca_head_dim, mla_kv_lora, mla_rope, idx_dim, fmt,
                                  sessions);
    if (free_vram > 0 && p.kv_bytes > free_vram / 2) {
        p.error = "--max-context " + std::to_string(asked) + " needs " + std::to_string(p.kv_bytes >> 20) +
                  " MiB startup KV cache, more than half of " + std::to_string(free_vram >> 20) + " MiB free VRAM";
        return p;
    }
    return p;
}

struct TierReserve {
    uint64_t copies = 0;        ///< beside slots that are all copies (a long prompt lends them)
    uint64_t homes = 0;         ///< beside permanent VRAM homes (cannot be lent during a prompt)
    uint64_t beside_homes = 0;  ///< beside homes + ext copies (shrunk during a prompt)
    uint64_t modules = 0;       ///< CUDA / MMQ modules loaded on first prompt
};

constexpr uint64_t kCopiesReserveBytes = 512ull << 20;
constexpr uint64_t kBesideHomesReserveBytes = 512ull << 20;
constexpr uint64_t kModuleRoomBytes = 7ull << 27;

/// Computes ExpertTier VRAM reserves so cards holding permanent VRAM homes (`homes_.main > 0`) always leave
/// enough free VRAM for prompt MMQ staging, the prompt expert ring beside the homes, MMQ stream-k headroom, and
/// first-prompt module loads. `home_ring_bytes` is the double-buffered prefill expert ring the prompt path opens
/// next to the homes (0: no ring, as before).
inline TierReserve plan_tier_reserve(uint64_t home_prompt_bytes, uint64_t mmq_headroom_bytes,
                                     uint64_t home_ring_bytes = 0) {
    TierReserve r;
    r.copies = kCopiesReserveBytes;
    r.beside_homes = kBesideHomesReserveBytes;
    r.modules = kModuleRoomBytes;
    r.homes = home_prompt_bytes + home_ring_bytes + mmq_headroom_bytes + kModuleRoomBytes;
    return r;
}

}  // namespace basalt::models::ernie55::ctxp
