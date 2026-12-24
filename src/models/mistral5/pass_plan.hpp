// src/models/mistral5/pass_plan.hpp - how many chunks a pass of prompt rows takes (no GPU types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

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

inline constexpr int kPromptCopiedFrom = 320;    // full-staging prompt cutoff (peer, TP2, or non-demand)
inline constexpr int kPromptDemandFrom = 128;    // single-bank demand-staged cutoff (single card, no peers)
inline constexpr int kPromptDemandMaxRows = 1024;

/// True when single-bank routed-only demand staging is available (single-card tier without peers or TP2).
inline bool prompt_demand_available(bool tp2, bool has_tier, bool has_peers) {
    return !tp2 && has_tier && !has_peers;
}

/// Rows above which a prompt read uses the prompt path rather than decode windows.
/// Preserves the 320-row cutoff whenever experts are off the card and demand staging is unavailable.
inline int prompt_chunk_from(bool experts_off, bool demand_available, int window_rows) {
    if (!experts_off) return 2 * window_rows;
    return demand_available ? kPromptDemandFrom : kPromptCopiedFrom;
}

/// True when PromptPath::begin() should open single-bank demand staging for `rows`.
inline bool prompt_use_demand(int rows, bool demand_available) {
    return demand_available && rows <= kPromptDemandMaxRows;
}

/// Open/re-open decision for PromptPath::begin() when a read of `rows` arrives.
struct PromptBeginPlan {
    int want = 0;
    bool want_demand = false;
    bool reuse = false;
    bool reset_fit = false;
};

inline PromptBeginPlan plan_prompt_begin(bool began, bool cur_demand, int cur_rows, int fit, int rows,
                                         int min_chunk, int max_chunk, bool demand_available) {
    const int cap = began ? fit : max_chunk;
    const auto round_want = [&](int limit) {
        return std::min(limit, (std::max(rows, 1) + min_chunk - 1) / min_chunk * min_chunk);
    };
    const bool want_demand = prompt_use_demand(rows, demand_available);
    const bool need_pipelined = cur_demand && !want_demand;
    int want = round_want(cap);
    if (began && cur_rows >= want && !need_pipelined) return {want, want_demand, true, false};
    const bool reset_fit = began && need_pipelined;
    if (reset_fit) want = round_want(max_chunk);
    return {want, want_demand, false, reset_fit};
}

}  // namespace basalt::models::mistral5
