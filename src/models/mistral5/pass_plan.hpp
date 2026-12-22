// src/models/mistral5/pass_plan.hpp - how many chunks a pass of prompt rows takes (no GPU types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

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
