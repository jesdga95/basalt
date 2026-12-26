// src/models/mistral5/idle_kv_recycle.hpp - pure policy checks for recycling idle batch-slot KV backing.
#pragma once

#include <cstdint>
#include <limits>

namespace basalt::models::mistral5 {

// Keep fixed state and the first cell granule mapped on kv_trim(0) only for usable multi-slot sessions
// outside an external VRAM loan (single-slot loans keep their full backing promised for the loan).
inline bool idle_kv_keep_on_trim(int64_t positions, int slots, bool usable, bool vram_loan) {
    return positions == 0 && slots > 1 && usable && !vram_loan;
}

// Reclaim check for VRAM headroom: optionally counts free pages already held by a KV reservoir.
inline bool idle_kv_vram_satisfied(uint64_t need_vram, uint64_t keep_free, uint64_t free_bytes,
                                   uint64_t reservoir_free, bool count_reservoir) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t extra = count_reservoir ? reservoir_free : 0;
    const uint64_t avail = free_bytes > kMax - extra ? kMax : free_bytes + extra;
    return keep_free <= avail && need_vram <= avail - keep_free;
}

// Maximum raw CUDA VRAM bytes that trimming idle slots can release back to the driver above a KV reservoir floor
// (UINT64_MAX when no reservoir is active; 0 while owned_pages <= floor_pages so trimming only recycles floor pages).
inline uint64_t idle_kv_releasable_vram(bool reservoir_active, uint64_t owned_pages, uint64_t floor_pages,
                                        uint64_t granule) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (!reservoir_active) return kMax;
    if (owned_pages <= floor_pages) return 0;
    const uint64_t above = owned_pages - floor_pages;
    return granule > 0 && above > kMax / granule ? kMax : above * granule;
}

// Stop freeing idle slots into a full KV reservoir floor when the caller needs raw VRAM outside it.
inline bool idle_kv_stop_for_reservoir_floor(bool count_reservoir, uint64_t need_pool, uint64_t need_vram,
                                             uint64_t keep_free, bool reservoir_active, uint64_t owned_pages,
                                             uint64_t floor_pages) {
    return !count_reservoir && need_pool == 0 && (need_vram > 0 || keep_free > 0) && reservoir_active &&
           owned_pages <= floor_pages;
}

// PromptPath already counts tier->lent_bytes() in its available room; subtract it when asking reclaim_idle_kv
// for unlent CUDA free VRAM.
inline uint64_t idle_kv_prompt_need_vram(uint64_t need, uint64_t lent) {
    return need > lent ? need - lent : 0;
}

// Pool-fit check including idle-kept slots that reclaim_idle_kv() can release.
// Callers pass `positions > pk.backed() ? pk.growth(positions) : 0` (growth already includes unmapped when pk.backed() == 0).
inline bool idle_kv_fits_after(uint64_t pool_free, uint64_t freed_held, uint64_t reclaimable, uint64_t need) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    uint64_t avail = pool_free;
    avail = avail > kMax - freed_held ? kMax : avail + freed_held;
    avail = avail > kMax - reclaimable ? kMax : avail + reclaimable;
    return avail >= need;
}

}  // namespace basalt::models::mistral5
