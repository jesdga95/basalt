// src/prefill/peer_share_policy.hpp - host-only sizing policy for PeerShare dynamic buffers.
#pragma once

#include "basalt/core/alloc_granule.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace basalt::prefill::peer_share_detail {

// Free device memory left untouched on the second card above peer_reserve_bytes when allocating d_acc.
constexpr uint64_t kReduceHeadroom = 32ull << 20;
// Free device memory left untouched on the second card above peer_reserve_bytes when expanding optional staging
// (covers lazy MMQ stream-k fixup pool allocations and CUDA allocator slab rounding).
constexpr uint64_t kExtraStageHeadroom = 48ull << 20;

inline size_t sat_add(size_t a, size_t b) {
    return b > std::numeric_limits<size_t>::max() - a ? std::numeric_limits<size_t>::max() : a + b;
}

inline size_t reduce_keep_bytes(const PeerShare::Dims& d) {
    return sat_add(d.peer_reserve_bytes, (size_t) kReduceHeadroom);
}

inline size_t extra_stage_keep_bytes(const PeerShare::Dims& d) {
    return sat_add(d.peer_reserve_bytes, (size_t) kExtraStageHeadroom);
}

inline size_t malloc_bytes_or_zero(size_t b) {
    return b > 0 ? (size_t) core::cuda_malloc_bytes(b) : 0;
}

inline int64_t target_launch_rows(const PeerShare::Dims& d, int n_tokens) {
    if (!d.reduce_primary || n_tokens <= 0) return d.launch_rows;
    const int64_t avg_tok_k = std::max<int64_t>(1, d.max_rows / std::max(d.max_tokens, 1));
    const int64_t est_grp_rows = (int64_t) n_tokens * avg_tok_k * d.launch_experts / std::max(d.n_expert, 1);
    if (est_grp_rows <= 1024) return std::min<int64_t>(d.launch_rows, 1024);
    if (est_grp_rows <= 2048) return std::min<int64_t>(d.launch_rows, 2048);
    return d.launch_rows;
}

// Whether fit_launch_rows needs a live peer cudaMemGetInfo query: when target_launch_rows <= 1024 all three
// pick_launch_rows step candidates collapse to want, so querying free VRAM cannot change the decision.
inline bool launch_rows_needs_mem_query(const PeerShare::Dims& d, int n_tokens) {
    return d.reduce_primary && n_tokens > 0 && target_launch_rows(d, n_tokens) > 1024;
}

// Whether dynamic extra staging beyond d.stage_bufs is beneficial: on P2P links activations travel via peer D2D on
// s_main, so extra host-to-device staging on s_stage hides RAM transfers behind pre-route attention. Without P2P,
// activations and weights share the peer's host-to-device copy engine with s_stage, so deep dynamic pre-staging
// queues RAM blobs ahead of activations and stalls peer compute.
inline bool allow_extra_stage(const PeerShare::Dims& d, bool p2p_m2p) {
    return d.reduce_primary && p2p_m2p && d.group_bytes > 0;
}

// Choose launch scratch row capacity without dropping peer_reserve_bytes just to fit optional peer reduction.
// Never upsizes past target_launch_rows(d, n_tokens), and falls back to min(want, 1024) when under extreme pressure.
template <class ScratchFn>
inline int64_t pick_launch_rows(const PeerShare::Dims& d, int n_tokens, bool want_reduce, size_t acc_need,
                                size_t act_need, size_t pool, ScratchFn&& scratch_bytes) {
    const int64_t want = target_launch_rows(d, n_tokens);
    if (!d.reduce_primary || n_tokens <= 0) return want;
    const int64_t steps[] = {want, std::min<int64_t>(want, 2048), std::min<int64_t>(want, 1024)};
    auto pick = [&](size_t base_need) -> int64_t {
        for (size_t i = 0; i < 3; ++i) {
            const int64_t r = steps[i];
            if (i > 0 && r >= steps[i - 1]) continue;
            if (pool >= sat_add(base_need, (size_t) scratch_bytes(r))) return r;
        }
        return 0;
    };
    const size_t keep = reduce_keep_bytes(d);
    if (want_reduce) {
        if (const int64_t r = pick(sat_add(sat_add(acc_need, act_need), keep)); r > 0) return r;
    }
    if (const int64_t r = pick(sat_add(act_need, keep)); r > 0) return r;
    // Only the minimum launch is mandatory. Never spend the reserve to enlarge it.
    return steps[2];
}

}  // namespace basalt::prefill::peer_share_detail
