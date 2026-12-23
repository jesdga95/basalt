// src/models/mistral5/idx_share.hpp - the plan the sequence-parallel prompt's indexer split shares between the two ranks
// (prompt_tp2_sp.hpp): one group size for both, each rank's rows of a group, and the pair's host rendezvous. Host only.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

namespace basalt::models::mistral5 {

/// The rows of an attention group both ranks use: each rank proposes a pass from its own card's multiprocessors
/// (sdsa_pass_rows), and the smaller one is the plan, so two cards of different sizes still walk the same groups.
inline int idx_share_group_rows(int pass_rank0, int pass_rank1) { return std::min(pass_rank0, pass_rank1); }

/// Rank `rank`'s rows [lo, hi) of a group of `gn` rows: rank 0 the first half rounded up to 32 rows (a screen group),
/// rank 1 the rest.
struct IdxShareRows {
    int lo = 0, hi = 0;
};
inline IdxShareRows idx_share_rows(int gn, int rank) {
    const int half = std::min(gn, (gn / 2 + 31) / 32 * 32);
    return rank == 0 ? IdxShareRows{0, half} : IdxShareRows{half, gn};
}

/// One rendezvous of the pair's host threads: this rank's count of reached rendezvous goes up by one and is published in
/// `mine`; it returns once the peer's (`peer`) reaches it. Both ranks run the same groups, so the counts meet; both start
/// at 0 each prompt pass (TpPromptPath::run_pass, after the last pass's join). Aborted: the pair's abort word went up
/// (a rank failed); TimedOut: the peer did not arrive within `limit` (the caller raises the abort word).
enum class IdxMeet { Ok, Aborted, TimedOut };
inline IdxMeet idx_pair_meet(std::atomic<uint64_t>& mine, const std::atomic<uint64_t>& peer, uint64_t& count,
                             const volatile uint32_t* abort_word, std::chrono::milliseconds limit) {
    const uint64_t n = ++count;
    mine.store(n, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + limit;
    for (uint32_t spin = 0; peer.load(std::memory_order_acquire) < n; ++spin) {
        if (abort_word && *abort_word != 0) return IdxMeet::Aborted;
        if ((spin & 255u) == 0 && std::chrono::steady_clock::now() > deadline) return IdxMeet::TimedOut;
        std::this_thread::yield();
    }
    if (abort_word && *abort_word != 0) return IdxMeet::Aborted;   // the peer arrived, but the pair failed meanwhile
    return IdxMeet::Ok;
}

}  // namespace basalt::models::mistral5
