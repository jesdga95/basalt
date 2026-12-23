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

/// The rows of a read of `rows` rows at `pos` that go before its first full chunk so that every chunk ends on a multiple of `grid`
/// (absolute positions) or at the read's end: 0 from a multiple, all of them when the read ends before the next one.
inline int grid_lead(int64_t pos, int rows, int grid) {
    const int64_t in = pos % grid;
    return in == 0 ? 0 : (int) std::min<int64_t>(rows, grid - in);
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
