// src/models/mistral5/pass_plan.hpp - how many chunks a pass of prompt rows takes (no GPU types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

/// The read length above which a prompt read runs as a chunk rather than windows: a chunk copies in every expert the card lacks,
/// while a decode window streams its rows through the tier; a short read in a batch slot folds into the decode rounds beside
/// other requests. A read longer than this is a chunk: above kPromptChunkFromPeer rows with experts off the card on a peer
/// placement with an unfrozen expert tier and high card residency (at least kPromptPeerMinGpuPercent of all experts on the cards
/// and at least kPromptPeerMinHomesPercent of a layer's experts homed on the peers -- the peer placement where the window path
/// wins), above kPromptChunkFromOffCard rows with experts off the card on one card, in tensor mode, with --diag-tier-frozen
/// (the frozen tier does not fetch or promote the experts the window path relies on), or on a peer placement that is
/// CPU-heavy, low-residency or has few peer homes, else above two windows (all experts on the card).
inline constexpr int kPromptChunkFromOffCard = 320;
inline constexpr int kPromptChunkFromPeer = 1024;
inline constexpr int kPromptPeerMinGpuPercent = 75;
inline constexpr int kPromptPeerMinHomesPercent = 25;

/// Whether a peer placement has the card residency the 1,024-row window path wins on: at least kPromptPeerMinGpuPercent of
/// all experts on the cards and at least kPromptPeerMinHomesPercent of a layer's experts homed on the peers.
inline bool prompt_peer_resident(int64_t gpu_slots, int64_t experts, int peer_homes, int layer_experts) {
    return experts > 0 && layer_experts > 0 &&
           gpu_slots * 100 >= experts * kPromptPeerMinGpuPercent &&
           (int64_t) peer_homes * 100 >= (int64_t) layer_experts * kPromptPeerMinHomesPercent;
}

inline int prompt_chunk_from(bool experts_off, bool peer_windows, int window_rows) {
    if (!experts_off) return 2 * window_rows;
    return peer_windows ? kPromptChunkFromPeer : kPromptChunkFromOffCard;
}

/// The full-width chunks a pass's streams can hold: the first one's, and one more per `stream` bytes of the `free` bytes (with what
/// the tier lent) above `held`, at most `chunks` (those the rows take) and `most`.
inline int room_chunks(uint64_t free, uint64_t held, uint64_t stream, int chunks, int most) {
    const uint64_t spare = free > held ? free - held : 0;
    return (int) std::min<uint64_t>({(uint64_t) std::max(1, most), 1 + spare / std::max<uint64_t>(stream, 1),
                                     (uint64_t) std::max(1, chunks)});
}

/// The chunks of a pass over `rows` rows, `chunk` rows each: at most `cap` of the full width and, when the path has a stream for it
/// (`tail_rows` > 0), one more, short chunk of at most `tail_rows` rows after them. A last chunk of at most `window_rows` rows is left
/// to the window kernels. The pass then takes min(rows, chunks * chunk) rows; the rest is the next pass's.
inline int pass_chunks(int rows, int chunk, int cap, int tail_rows, int window_rows) {
    const int slots = cap + (tail_rows > 0 ? 1 : 0);
    int chunks = std::max(1, std::min(slots, (rows + chunk - 1) / chunk));
    if (chunks > 1 && rows - (chunks - 1) * chunk <= window_rows) --chunks;
    // the short slot's chunk is what is left of the pass (at most a full chunk): it has to fit that slot's streams
    if (chunks > cap && std::min(chunk, rows - (chunks - 1) * chunk) > tail_rows) --chunks;
    return chunks;
}

/// The bytes above the floor to ask of the tier for a prompt that needs `need`, `avail` of them there now (`loan` of those the
/// tier's loan, one block). The staging is one block too (`staging` bytes): when the free memory beside the loan, the `floor`
/// included (the prompt leaves as much of the loan unused), cannot hold it, the loan has to hold it whole, however much the two
/// have together. A prompt fits once avail >= the result.
inline uint64_t staging_need(uint64_t need, uint64_t avail, uint64_t loan, uint64_t floor, uint64_t staging) {
    const uint64_t beside = avail > loan ? avail - loan : 0;
    return beside + floor >= staging ? need : std::max(need, beside + staging);
}

}  // namespace basalt::models::mistral5
