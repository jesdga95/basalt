// src/models/mistral5/pass_plan.hpp - how many chunks a pass of prompt rows takes (no GPU types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

/// A read of more rows than this runs as chunks, a shorter one as decode windows: a chunk copies in every expert the card lacks,
/// a window computes them where they are.
inline constexpr int kPromptChunkFrom = 320;
/// The same beside a peer whose card pair holds nearly all experts (prompt_peer_resident): the windows find them on a card.
inline constexpr int kPromptChunkFromPeer = 1024;
inline constexpr int kPromptPeerMinGpuPercent = 75;
inline constexpr int kPromptPeerMinHomesPercent = 25;

/// Whether a peer placement holds enough on the cards for the longer windows: at least kPromptPeerMinGpuPercent of all experts on
/// the cards and at least kPromptPeerMinHomesPercent of a layer's experts homed on the peers.
inline bool prompt_peer_resident(int64_t gpu_slots, int64_t experts, int peer_homes, int layer_experts) {
    return experts > 0 && layer_experts > 0 &&
           gpu_slots * 100 >= experts * kPromptPeerMinGpuPercent &&
           (int64_t) peer_homes * 100 >= (int64_t) layer_experts * kPromptPeerMinHomesPercent;
}

/// `tensor_resident`: a tensor pair with every expert on its cards, which reads in chunks from two windows on.
inline int prompt_chunk_from(bool tensor_resident, bool peer_windows, int window_rows) {
    if (tensor_resident) return 2 * window_rows;
    return peer_windows ? kPromptChunkFromPeer : kPromptChunkFrom;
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

/// The rows of a read of `rows` rows at `pos` that go before its first full chunk so that every chunk ends on a multiple of `grid`
/// (absolute positions) or at the read's end: 0 from a multiple, all of them when the read ends before the next one.
inline int grid_lead(int64_t pos, int rows, int grid) {
    const int64_t in = pos % grid;
    return in == 0 ? 0 : (int) std::min<int64_t>(rows, grid - in);
}

/// Whether a read that has just taken `n` rows, `done` of its `total` in all, says so: after every chunk, at the end, and in windows (at
/// most `window` rows) whenever they pass a multiple of `every`. They need not end on one: a lead before the grid can have any length.
inline bool progress_due(int done, int n, int total, int window, int every) {
    return n > window || done == total || done / every > (done - n) / every;
}

/// Whether open buffers of `chunk` rows serve `rows` more rows of a read without being opened anew: their pass holds the full chunks that
/// come (`held` chunks, `asked` when it was opened: fewer held for want of room is no reason to ask again), and a short last piece of up
/// to `ride` rows was asked for as well when one comes (`rode`).
inline bool pass_serves(int rows, int chunk, int held, int asked, int ride, bool rode) {
    const int rem = rows % chunk;
    const bool rides = ride > 0 && rem > 0 && rem <= ride;
    if (rides && !rode) return false;
    return held < asked || (rows + chunk - 1) / chunk - (rides ? 1 : 0) <= asked;
}

/// The rows a read still brings in chunks with `done` of its `in_chunks` rows behind it, at most `most` (what a pass can take). The last rows
/// of a call are judged by their own number, not by the call's: a short rest may go a way of its own.
inline int rows_to_come(int64_t in_chunks, int64_t done, int most) {
    return (int) std::min<int64_t>(std::max<int64_t>(in_chunks - done, 0), most);
}

/// Whether open buffers take the rows that come one chunk at a time, so that each chunk may go a way of its own (a routed read): one chunk is
/// all that comes, or the buffers serve the read (`serves`, as pass_serves() has it) with room for one chunk only. Buffers that were opened for
/// one chunk are opened anew for a longer read: a pass shares one sweep of the staging among its chunks.
inline bool chunk_by_chunk(int rows, int chunk, int slots, bool serves) { return rows <= chunk || (slots == 1 && serves); }

/// The rows worth handing over in the next call, after a pass that was asked for `asked` rows of full chunks and found room for
/// `held`: what it found, in whole chunks, when that was less; else `most`, a whole pass, once it was asked for more than `room`. Narrow
/// buffers can hold a read's short last piece as a chunk of their own: what goes past `most` is not counted.
inline int room_after(int room, int held, int asked, int chunk, int most) {
    held = std::min(held, most), asked = std::min(asked, most);
    if (held < asked) return std::max(1, held / chunk) * chunk;
    return asked > room ? most : room;
}

/// The chunks a pass of narrow buffers takes of `rows` rows, `chunks` of them holding fewer: a rest of up to `tail_rows` rows that only the
/// buffers' width leaves is no tail of the read, so the last chunk waits and takes it along (with full-width buffers nothing is left so).
inline int whole_rest(int rows, int chunk, int chunks, int tail_rows) {
    const int rest = rows - chunks * chunk;
    return chunks > 1 && rest > 0 && rest <= tail_rows ? chunks - 1 : chunks;
}

/// The bytes above the floor to ask of the tier for a prompt that needs `need`, `avail` of them there now (`loan` of those the
/// tier's loan, one block). The staging is one block too (`staging` bytes): when the free memory beside the loan, the `floor`
/// included (the prompt leaves as much of the loan unused), cannot hold it, the loan has to hold it whole, however much the two
/// have together. A prompt fits once avail >= the result.
inline uint64_t staging_need(uint64_t need, uint64_t avail, uint64_t loan, uint64_t floor, uint64_t staging) {
    const uint64_t beside = avail > loan ? avail - loan : 0;
    return beside + floor >= staging ? need : std::max(need, beside + staging);
}

/// Minimum chunk width kept while halving to stay in one pass; narrower widths (1024, 512) carry high per-chunk
/// overhead, so at this width the planner trims pass streams before halving further.
inline constexpr int kMinPassChunk = 2048;

/// Full-width chunks a pass targets at chunk width `chunk` (capped by `max_pass` and by the pass span
/// `pass_limit * max_chunk` when `chunk < max_chunk`).
inline int pass_target_chunks(int total_rows, int chunk, int max_chunk, int pass_limit, int max_pass, int tail_rows,
                              int ride) {
    const int c = std::max(1, chunk);
    const int rem = total_rows % c;
    const int whole = std::max(1, (total_rows + c - 1) / c - (tail_rows > 0 && rem > 0 && rem <= ride ? 1 : 0));
    const int cap = std::min(std::max(1, max_pass), std::max(1, pass_limit) * std::max(1, max_chunk / c));
    return std::min(cap, whole);
}

/// Whether `chunk` rows can cover `total_rows` in a single pass of at most `max_pass` chunks.
inline bool pass_width_meets_target(int total_rows, int chunk, int max_pass, int tail_rows, int ride) {
    const int c = std::max(1, chunk);
    const int rem = total_rows % c;
    const int whole = std::max(1, (total_rows + c - 1) / c - (tail_rows > 0 && rem > 0 && rem <= ride ? 1 : 0));
    return whole <= std::max(1, max_pass);
}

struct PromptWidthStep {
    int rows = 0;
    bool drop_one_extra = false;
};

/// Next sizing step after a lend fails at `rows`: halve down to `min_pass_chunk` while the narrower width still fits
/// `total_rows` within `max_pass` chunks; otherwise trim one chunk stream from `extra` before halving below
/// `min_pass_chunk` down to `min_chunk`. Returns false when nothing remains to relax.
inline bool next_prompt_width_step(int rows, int min_chunk, int min_pass_chunk, int total_rows, int max_pass,
                                   int tail_rows, int ride, uint64_t extra, PromptWidthStep& out) {
    const int floor_w = std::max(min_chunk, min_pass_chunk);
    if (rows > floor_w) {
        const int next_rows = std::max(floor_w, rows / 2);
        if (extra == 0 || pass_width_meets_target(total_rows, next_rows, max_pass, tail_rows, ride)) {
            out = {next_rows, false};
            return true;
        }
    }
    if (extra > 0) {
        out = {rows, true};
        return true;
    }
    if (rows > min_chunk) {
        out = {std::max(min_chunk, rows / 2), false};
        return true;
    }
    return false;
}

/// Shared-layout savings to credit against `own` during prompt sizing: full `savings` for direct peer staging,
/// otherwise keeping `scan_fork_reserve` inside the loan so un-aliased scan-fork buffers still fit unless dropped.
inline uint64_t prompt_savings_credit(uint64_t savings, uint64_t scan_fork_reserve, bool direct_staging) {
    if (direct_staging) return savings;
    return savings > scan_fork_reserve ? savings - scan_fork_reserve : 0;
}

/// The bytes above the floor to ask of the tier for a prompt, crediting `savings` from the shared buffer layout
/// against `own`. When `direct_staging` is true (direct peer DMA into cudaMalloc staging, no external loan), check
/// the single-block staging fallback against the free memory strictly above `floor` (`beside >= stage_room`).
inline uint64_t prompt_need(uint64_t own, uint64_t savings, uint64_t extra, uint64_t staging, uint64_t stage_room,
                            uint64_t avail, uint64_t loan, uint64_t floor, bool direct_staging) {
    const uint64_t base = (own > savings ? own - savings : 0) + extra + staging;
    return staging_need(base, avail, loan, direct_staging ? 0 : floor, stage_room);
}

/// Whether to protect every slot in `loan` (keeping `bufs_.left = 0`) because sharing covers the loan and free
/// VRAM outside the loan holds `need_outside`.
inline bool protect_loan(uint64_t loan, uint64_t savings, uint64_t free_out, uint64_t need_outside) {
    return loan > 0 && loan <= savings && free_out >= need_outside;
}

/// Device-byte shortfall for opening prompt work buffers (`own_bytes`, margin included) and one contiguous staging
/// block (`staging_bytes`, plus `stage_room` when `staging_bytes` > 0), after reserving `kv_grow_bytes` of new KV
/// backing. `free_above`: free memory above `floor` (including any active loan); `ext_bytes`: droppable extension
/// slots returned to free memory by a shrink; `arena_bytes`: lendable contiguous base arena (partial_lend).
/// Zero when both the total room and a single contiguous block for staging fit.
inline uint64_t prompt_room_shortfall(uint64_t own_bytes, uint64_t staging_bytes, uint64_t stage_room,
                                      uint64_t free_above, uint64_t floor, uint64_t ext_bytes,
                                      uint64_t arena_bytes, uint64_t kv_grow_bytes = 0,
                                      bool direct_staging = false, uint64_t savings = 0) {
    const uint64_t total_need = prompt_need(own_bytes, savings, 0, staging_bytes, 0, 0, 0, floor, direct_staging);
    if (direct_staging) floor = 0;
    const uint64_t stage_block = staging_bytes > 0 ? staging_bytes + stage_room : 0;
    uint64_t rem_grow = kv_grow_bytes;
    auto take = [&](uint64_t& bucket) {
        const uint64_t used = std::min(bucket, rem_grow);
        bucket -= used;
        rem_grow -= used;
    };
    take(free_above);
    take(ext_bytes);
    take(arena_bytes);
    const uint64_t free_with_ext = free_above + ext_bytes;
    const uint64_t total_avail = free_with_ext + arena_bytes;
    uint64_t shortfall = rem_grow;
    if (total_avail < total_need) shortfall = std::max(shortfall, total_need - total_avail);
    if (stage_block > 0 && free_with_ext + floor < stage_block && arena_bytes < stage_block) {
        const uint64_t need_free = stage_block - (free_with_ext + floor);
        const uint64_t need_arena = stage_block - arena_bytes;
        shortfall = std::max(shortfall, std::min(need_free, need_arena));
    }
    return shortfall;
}

/// Whether prompt or vision staging may borrow or shrink slots from an expert tier.
/// A frozen tier (--diag-tier-frozen) keeps its initial placement intact and never lends or shrinks.
inline bool tier_can_lend_for_prompt(bool frozen) { return !frozen; }

struct PromptBorrowable {
    uint64_t ext_bytes = 0;
    uint64_t arena_bytes = 0;
};

/// Bytes the prompt path may borrow from the expert tier for work buffers and staging.
/// A frozen tier (--diag-tier-frozen) never lends or shrinks, so both buckets are zero.
inline PromptBorrowable prompt_borrowable_bytes(bool frozen, bool copies_only, bool partial_lend,
                                                int64_t mapped_ext, int64_t mapped_base) {
    if (frozen) return {};
    const uint64_t ext_b = (uint64_t) std::max<int64_t>(0, mapped_ext);
    const uint64_t base_b = (uint64_t) std::max<int64_t>(0, mapped_base);
    return {copies_only && partial_lend ? 0 : ext_b, copies_only && partial_lend ? base_b : 0};
}

}  // namespace basalt::models::mistral5
