// src/models/hy4flash/stq_peer_prefill_plan.hpp - constants, plan struct, and VRAM footprint helpers for stq_peer_prefill.cpp.
#pragma once

#include "models/hy4flash/stq_peer_prefill.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/moe_stq.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::hy4flash::detail {

inline constexpr int kFusedRows = 24;          // experts with at most this many rows use fused/grouped v8 kernels
inline constexpr int64_t kChunkCandidates[4] = {2048, 1024, 512, 256};
inline constexpr uint64_t kSlackBytes = 64ull << 20;   // headroom for streams, events and driver overhead
inline constexpr size_t kFusedPlanCap = 512;           // max single-expert fused plans per layer before ring wrap
inline constexpr size_t kFusedPlanRings = 4;           // multi-layer parity ring so worker never stalls on comp_st_
inline constexpr size_t kMaxV8Words = 4096;            // words per grouped v8 plan ring (covers 2x 256-group batches)
inline constexpr int kMaxV8Buckets = basalt::kernels::cpu::kExl3MaxRateBuckets;  // matches main GPU Phase 1
inline constexpr int kMaxV8Groups = 256;               // max experts per grouped v8 launch (matches main GPU Phase 1)

// The fused plan the single-expert grouped kernel reads: one group of rows over one blob, writing contiguously.
struct alignas(32) FusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

inline constexpr size_t kFusedPlanBytes = kFusedPlanRings * kFusedPlanCap * sizeof(FusedPlan);
inline constexpr size_t kV8PlanBytes = kFusedPlanRings * kMaxV8Words * sizeof(uint32_t);

// Largest grouped v8 batch row count whose scratch fits inside `gu_bytes` (capped to `cr`).
inline int64_t v8_max_rows_for(int64_t cr, int64_t n, int64_t ff) {
    const size_t gu_bytes = (size_t) cr * 2 * (size_t) ff * sizeof(float);
    int64_t lo = 0, hi = cr;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (basalt::kernels::exl3_expert_scratch_bytes(mid, n, ff) <= gu_bytes)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

// The exact device footprint one chunk_rows configuration costs on the peer card (clamped to max_rows): every buffer
// open() allocates there. The pinned host staging is host RAM, not peer VRAM, and does not count here.
inline uint64_t footprint(const StqPeerPrefill::Dims& d, int64_t chunk_rows) {
    const int64_t cr = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, std::max<int64_t>(d.max_rows, 1)));
    const int64_t n = d.n_embd, ff = d.n_ff;
    uint64_t b = 0;
    b += (uint64_t) d.max_tokens * (uint64_t) n * 4;                                  // d_x_
    b += (uint64_t) d.max_rows * 4;                                                   // d_tok_
    b += 2 * (uint64_t) d.max_blob_bytes;                                             // d_blob_[2]
    b += 2 * (uint64_t) cr * (uint64_t) n * 4;                                        // d_out_[2]
    if (d.pair1_only && (n % 128) == 0 && (ff % 128) == 0) {
        const int64_t cap = std::min<int64_t>(cr, 1024);
        b += (uint64_t) d.max_tokens * (uint64_t) n * 2;                              // d_x_f16_
        b += (uint64_t) basalt::prefill::stq::scratch_bytes(cap, 32, n, ff);          // d_pair1_scr_
        return b;
    }
    b += (uint64_t) cr * 4;                                                           // d_ident_
    b += (uint64_t) cr * (uint64_t) n * 2;                                            // d_xq1_
    b += (uint64_t) cr * (uint64_t) ff * 2;                                           // d_xq2_
    b += (uint64_t) cr * 2 * (uint64_t) ff * 4;                                       // d_gu_
    b += 2 * 2 * (uint64_t) ff * (uint64_t) n * 2;                                    // dq_gu_[2]
    b += 2 * (uint64_t) n * (uint64_t) ff * 2;                                        // dq_dn_[2]
    b += (uint64_t) basalt::kernels::exl3_expert_scratch_bytes(kFusedRows, n, ff);    // d_fused_scr_
    b += kFusedPlanBytes;                                                             // d_fused_plan_
    b += kV8PlanBytes;                                                                // d_v8_plan_
    if (d.reduce_on_peer)
        b += (uint64_t) d.max_tokens * ((uint64_t) n + (uint64_t) d.n_used) * 4 + (uint64_t) d.max_rows * 4;
    return b;
}

}  // namespace basalt::models::hy4flash::detail
