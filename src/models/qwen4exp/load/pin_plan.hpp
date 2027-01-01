#pragma once
// The host bytes a server page-locks after the expert cache is sized.  Locked host memory takes device memory for its
// mapping, so the cache's estimate charges these bytes at the rate a probe measures.

#include "basalt/core/conversation_pool.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace basalt::models::qwen4exp::generate {

/// The most of the cache's slots an automatic prompt chunk borrows (when its copies run from locked RAM).
inline constexpr int64_t kMaxLendPct = 90;
/// The slots a prompt loan always leaves the cache.
inline constexpr int64_t kLendKeepSlots = 128;
/// The most slots a prompt chunk borrows from a cache of `slots`, `pct` of them at most (negative: none).
inline int64_t lend_slots_most(int64_t slots, int64_t pct) {
    return std::min(slots - kLendKeepSlots, slots * pct / 100);
}

/// The checkpoint pool a server reserves: `pool` checkpoints of `checkpoint_bytes` (every session's part together) under
/// the pool limit and the chains' demand, `keep` blocks of each session's part (the one a save fills besides), and the
/// locked bytes of them all.  pool 0: the limit fits fewer than two checkpoints.
struct CheckpointBlocks {
    size_t pool = 0;
    size_t keep = 0;
    uint64_t pinned = 0;
};
inline CheckpointBlocks checkpoint_blocks(uint64_t checkpoint_bytes, const std::vector<uint64_t>& parts, uint64_t limit,
                                          int64_t prompt_cache, int64_t slots) {
    CheckpointBlocks b;
    b.pool = basalt::program::conv_cache::pool_checkpoints(limit, checkpoint_bytes, prompt_cache, slots);
    if (b.pool == 0) return b;
    b.keep = b.pool + 1;
    for (uint64_t p : parts) b.pinned += p * (uint64_t) b.keep;
    return b;
}

/// How many whole checkpoints of `serve_bytes` fit in `keep` reserved blocks of each size in `parts`
/// (matching `CheckpointPool::reserved_states`).
inline uint64_t checkpoint_states_held(const std::vector<uint64_t>& parts, size_t keep, uint64_t serve_bytes) {
    if (serve_bytes == 0 || keep == 0) return 0;
    uint64_t have = 0;
    for (uint64_t p : parts) {
        if (p < basalt::core::CheckpointPool::kMinBytes) continue;
        have += (uint64_t) basalt::core::CheckpointPool::states_in_piece((size_t) p, (size_t) serve_bytes) *
                (uint64_t) keep;
    }
    return have;
}

/// The checkpoint blocks a serve start locks beyond the load's: it counts the whole checkpoints of `serve_bytes` that
/// fit inside the load's reserved blocks (`keep` blocks of each size in `parts`) and locks the rest of its pool and
/// the save's block at `serve_bytes`.  The most it maps: the RAM it finds may hold fewer.
inline uint64_t checkpoint_topup(const std::vector<uint64_t>& parts, size_t keep, uint64_t serve_bytes, uint64_t limit,
                                 int64_t prompt_cache, int64_t slots) {
    if (serve_bytes == 0) return 0;
    const size_t pool = basalt::program::conv_cache::pool_checkpoints(limit, serve_bytes, prompt_cache, slots);
    if (pool < 2) return 0;
    const uint64_t have = checkpoint_states_held(parts, keep, serve_bytes);
    return pool + 1 > have ? (pool + 1 - have) * serve_bytes : 0;
}

/// What a start knows when it sizes the cache, for the bytes it will lock after.
struct PinFacts {
    // the resident RAM copy of the experts (--resident-experts), and whether its pages are locked
    bool experts_in_ram = false;
    bool pin = false;
    uint64_t expert_bytes = 0;     // every expert
    uint64_t cache_room = 0;       // the VRAM the cache may take
    std::vector<int64_t> profile_blobs;   // the profile's experts' bytes, hottest first: what a start fills the tiers with
    bool prompt_lends = false;     // the prompt path borrows cache slots
    bool lend_auto = false;        // with an automatic chunk (--prefill-chunk auto), which lends kMaxLendPct at most
    uint64_t kv_tail_bytes = 0;    // the KV's part of the elastic tail: the sessions' unbacked KV
    bool peer_exclusive = false;   // experts the peer holds have no RAM copy (--peer-exclusive)
    uint64_t peer_room = 0;        // what the peer's expert tier may hold
    uint64_t resident_budget = 0;  // --resident-budget-gib (0: none)
    bool ram_known = false;
    uint64_t pinnable = 0;         // the RAM that can be locked
    uint64_t ram_reserve = 0;      // the RAM the tiers leave free
    uint64_t checkpoints = 0;      // the solo chain's checkpoint blocks (checkpoint_blocks), reserved before the copy
    uint64_t checkpoint_topup = 0; // the slots' further checkpoint blocks, which the serve start locks from the RAM the copy leaves
    bool integrated = false;       // true when the primary device is an integrated unified-memory GPU
    int64_t loan_slot_cap = -1;    // upper bound on automatic prompt-loan slots (< 0: unbounded)
    bool lent_backed = true;       // the slots the prompt path and the elastic KV borrow have copies (lent_slots_backed)
};

/// A pinned arena also holds spare places beyond the expert copy.
inline uint64_t resident_arena_budget(uint64_t budget, uint64_t room, bool pin) {
    return pin ? std::min(budget, room) : budget;
}

/// The load's RAM copy target, before whole experts and swap places are packed.
/// An explicit page-locked copy is limited to the room available now, just like an automatic copy.
inline uint64_t resident_copy_target(uint64_t complement, uint64_t budget, uint64_t automatic, uint64_t room, bool pin) {
    if (!budget) return std::min({automatic, complement, room});
    return std::min(complement, resident_arena_budget(budget, room, pin));
}

/// Whether the RAM copy also backs the cache slots the prompt path and the elastic KV borrow.  On an integrated GPU such
/// a copy takes the memory it is meant to give back, so without an explicit budget those slots refill from the file.
inline bool lent_slots_backed(bool integrated, bool one_card, bool budget_given) {
    return !integrated || !one_card || budget_given;
}

/// Upper bound on the host copy. A plain file mapping owns no arena. A fully covered integrated
/// card with the automatic budget skips that arena as well (resident_load).
inline uint64_t host_expert_bound(uint64_t bytes, bool mapped, bool resident, uint64_t budget, bool skip_copy) {
    if (!mapped) return bytes;
    if (!resident || skip_copy) return 0;
    return budget ? std::min(bytes, budget) : bytes;
}

struct PinBytes {
    uint64_t experts = 0, checkpoints = 0;
    uint64_t total() const { return experts + checkpoints; }
};

/// How many of `blobs[from..]` fill `room` in profile order (each at its slot stride).
inline size_t ranked_fill(const std::vector<int64_t>& blobs, size_t from, uint64_t room) {
    const std::vector<int64_t> rest(blobs.begin() + (std::ptrdiff_t) std::min(from, blobs.size()), blobs.end());
    return (size_t) basalt::core::blobs_within(rest, room);
}
inline uint64_t blob_sum(const std::vector<int64_t>& blobs, size_t from, size_t to) {
    uint64_t bytes = 0;
    for (size_t i = from; i < to && i < blobs.size(); ++i) bytes += (uint64_t) blobs[i];
    return bytes;
}

/// The RAM copy's locked bytes are the experts no GPU tier holds at the start (the profile's hottest, as far as each
/// tier's room goes; none without a profile), plus those of the cache's last slots, which the prompt path (as many as it
/// may borrow) and the elastic KV (the slots within its bytes) take back when those have copies (`lent_backed`), within
/// the RAM the copy may take after the solo chain's checkpoint blocks; 0 when the experts stay in the file or the copy is
/// not locked.  The checkpoint pool (the solo chain's blocks and the slots' top-up) is locked whatever the experts do.
inline PinBytes pinned_after_cache(const PinFacts& f) {
    PinBytes b;
    b.checkpoints = f.checkpoints + f.checkpoint_topup;
    if (!f.experts_in_ram || !f.pin) return b;
    auto less = [](uint64_t a, uint64_t c) { return a > c ? a - c : 0; };
    const auto& bl = f.profile_blobs;
    const size_t n = ranked_fill(bl, 0, f.cache_room);
    const size_t n_peer = f.peer_exclusive ? ranked_fill(bl, n, f.peer_room) : 0;
    const uint64_t outside = less(f.expert_bytes, blob_sum(bl, 0, n + n_peer));
    if (f.integrated && outside == 0 && n_peer == 0 && !bl.empty() && f.resident_budget == 0) return b;
    size_t tail = 0;
    for (uint64_t covered = 0; tail < n && covered < f.kv_tail_bytes; ++tail)
        covered += ((uint64_t) bl[n - 1 - tail] + 255) / 256 * 256;
    int64_t loan = f.prompt_lends ? std::max<int64_t>(lend_slots_most((int64_t) n, f.lend_auto ? kMaxLendPct : 100), 0) : 0;
    if (f.lend_auto && f.loan_slot_cap >= 0) loan = std::min(loan, f.loan_slot_cap);
    const size_t back = f.lent_backed ? std::min(n, (size_t) loan + tail) : 0;
    const uint64_t lent = blob_sum(bl, n - back, n);
    const uint64_t ram = f.resident_budget > 0 ? f.resident_budget
                       : f.ram_known         ? less(f.pinnable, f.ram_reserve + f.checkpoints)
                                             : f.expert_bytes;
    b.experts = std::min(outside + lent, ram);
    return b;
}

/// Device-memory charge applied ahead of cache sizing for memory locked afterwards. Integrated GPUs share memory with
/// the host, so the checkpoint pool is charged directly without using a host-allocation probe that would double-charge
/// host expert copies against the expert cache.
inline uint64_t late_pin_charge(const PinFacts& f, const PinBytes& b, uint64_t probe_drop, uint64_t probe_bytes) {
    if (f.integrated) return b.checkpoints;
    const uint64_t pinned = b.total();
    if (pinned == 0 || probe_bytes == 0 || probe_drop == 0) return 0;
    return (uint64_t) ((double) probe_drop * (double) pinned / (double) probe_bytes);
}

/// Automatic prompt-chunk cap shared by cache sizing and resident-RAM planning.
inline int64_t max_auto_prefill_chunk(size_t card_count, bool experts_in_vram, bool stq_dequant, uint64_t max_blob) {
    return card_count <= 1 && experts_in_vram
               ? (stq_dequant ? 32768 : 16384)
               : max_blob > (3u << 19) ? 65536 : (stq_dequant ? 32768 : 16384);
}

/// Extra physical RAM and OS commit margin preserved when auto-selecting in-memory PLE storage on an integrated GPU.
inline constexpr uint64_t kAutoPleMarginBytes = 6ull << 30;

/// Inputs deciding whether an omitted --ple-io flag switches to in-memory storage on an integrated GPU.
struct AutoPleInputs {
    bool integrated = false;
    bool ple_io_given = false;
    uint64_t table_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t carveout_free = 0;
    uint64_t ram_available = 0;
    std::optional<uint64_t> commit_available;
    uint64_t ram_reserve = 0;
    uint64_t margin_bytes = kAutoPleMarginBytes;
};

inline bool auto_ple_in_ram(const AutoPleInputs& in) {
    if (!in.integrated || in.ple_io_given || in.table_bytes == 0 || in.ram_available == 0) return false;
    auto fits = [](uint64_t avail, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
        for (uint64_t part : {a, b, c, d}) {
            if (avail < part) return false;
            avail -= part;
        }
        return true;
    };
    const uint64_t host_experts = in.expert_bytes > in.carveout_free ? in.expert_bytes - in.carveout_free : 0;
    if (!fits(in.ram_available, in.table_bytes, host_experts, in.ram_reserve, in.margin_bytes)) return false;
    if (in.commit_available.has_value() &&
        !fits(*in.commit_available, in.table_bytes, in.expert_bytes, in.ram_reserve, in.margin_bytes))
        return false;
    return true;
}

/// Whether startup checks if file-backed experts overflow VRAM + RAM to the SSD. Tensor mode requires both ranks to
/// hold every expert half in VRAM (aborting startup otherwise), so routed experts never spill to the SSD.
inline bool check_file_tier_ssd_warning(uint64_t model_bytes, bool mmap_experts, bool tp_active) {
    return model_bytes > 0 && mmap_experts && !tp_active;
}

}  // namespace basalt::models::qwen4exp::generate
