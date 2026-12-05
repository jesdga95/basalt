#pragma once
// The host bytes a server page-locks after the expert cache is sized.  Locked host memory takes device memory for its
// mapping, so the cache's estimate charges these bytes at the rate a probe measures.

#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// The most of the cache a prompt chunk borrows (when its copies run from locked RAM).
inline constexpr int64_t kMaxLendPct = 90;

struct PinInputs {
    // the resident RAM copy of the experts (--resident-experts), and whether its pages are locked
    bool experts_in_ram = false;
    bool pin = false;
    uint64_t expert_bytes = 0;   // every expert
    uint64_t cache_bytes = 0;    // the experts the cache will hold
    uint64_t peer_bytes = 0;     // experts held only on the peer card (--peer-exclusive)
    int64_t lend_pct = 0;        // the most of the cache the prompt path borrows; their experts stay in RAM too
    uint64_t ram_cap = 0;        // the most RAM the copy may take (--resident-budget-gib, else the pinnable RAM)
    // the checkpoint pool every chain shares (--prompt-cache, --checkpoint-pool-mib)
    uint64_t checkpoint_bytes = 0;
    int64_t prompt_cache = 0;
    uint64_t pool_limit = 0;
    int64_t slots = 0;
    uint64_t checkpoint_ram = 0;   // the RAM the pool may take, one block kept for the save in flight (0: not known)
};

/// The RAM copy's locked bytes: the experts no GPU tier holds, plus those of the cache slots the prompt path may borrow,
/// within the RAM it may take.  0 when the experts stay in the file or the copy is not locked.
inline uint64_t pinned_expert_bytes(const PinInputs& in) {
    if (!in.experts_in_ram || !in.pin) return 0;
    const uint64_t held = std::min(in.expert_bytes, in.cache_bytes + in.peer_bytes);
    const uint64_t lent = std::min(in.cache_bytes, in.cache_bytes * (uint64_t) std::max<int64_t>(in.lend_pct, 0) / 100);
    return std::min(in.expert_bytes - held + lent, in.ram_cap);
}

/// The checkpoint pool's locked bytes: the checkpoints the chains can hold under the pool limit and in the RAM there is,
/// and the one a save fills.  0 with checkpoints off or a pool that holds fewer than two.
inline uint64_t pinned_checkpoint_bytes(const PinInputs& in) {
    if (in.checkpoint_bytes == 0) return 0;
    size_t pool = basalt::program::conv_cache::pool_checkpoints(in.pool_limit, in.checkpoint_bytes, in.prompt_cache,
                                                                in.slots);
    if (in.checkpoint_ram > 0) {
        const uint64_t fit = in.checkpoint_ram / in.checkpoint_bytes;
        pool = fit > 1 ? (size_t) std::min<uint64_t>(pool, fit - 1) : 0;
    }
    if (pool < 2) return 0;
    return in.checkpoint_bytes * (uint64_t) (pool + 1);
}

}  // namespace basalt::models::qwen4exp::generate
