// src/models/mistral5/pass_plan.hpp - how many chunks a pass of prompt rows takes (no GPU types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cstddef>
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

/// Contiguous device bytes needed to stage one host-VMM KV layer through `kv_end` absolute positions (clamped to `context`).
inline uint64_t kv_stage_bytes(int64_t kv_end, int64_t context, size_t row_bytes) {
    if (kv_end <= 0 || context <= 0 || row_bytes == 0) return 0;
    const uint64_t rows = (uint64_t) std::min(kv_end, context);
    return rows > UINT64_MAX / (uint64_t) row_bytes ? 0 : rows * (uint64_t) row_bytes;
}

/// Whether open buffers covering `stage_rows` serve `kv_end` without reopening (covered, or equal/smaller already missed).
inline bool kv_stage_serves(int64_t kv_end, int64_t stage_rows, int64_t failed_at) {
    return kv_end <= stage_rows || (failed_at > 0 && kv_end >= failed_at);
}

/// Minimum absolute KV position required by the executable pass: `kv_end` for grouped multi-stream calls, otherwise
/// `kv_end` trimmed from `step_rows` to the rows actually executed under the active chunk width, pass slots, and routing.
inline int64_t kv_pass_need(int64_t kv_end, int step_rows, int chunk, int cap, int tail_rows, int window_rows,
                            int chunk_from, bool routed, bool grouped) {
    if (kv_end <= 0 || grouped || step_rows <= 0 || chunk <= 0) return kv_end;
    const int r0 = routed ? std::min(step_rows, chunk) : step_rows;
    const int s = whole_rest(r0, chunk, pass_chunks(r0, chunk, std::max(1, cap), tail_rows, window_rows), chunk_from);
    const int exec = std::min(r0, s * chunk);
    return kv_end - (int64_t) (step_rows - exec);
}

/// Location of expert staging slot `k` in bank `bank` across the base (`base_n`) and extension (`ext_n`) buffers.
struct StageSlot {
    bool ext = false;
    size_t offset = 0;
};
inline StageSlot stage_slot_pos(int bank, int k, int base_n, int ext_n, size_t slot_bytes) {
    return k < base_n ? StageSlot{false, ((size_t) bank * (size_t) base_n + (size_t) k) * slot_bytes}
                      : StageSlot{true, ((size_t) bank * (size_t) ext_n + (size_t) (k - base_n)) * slot_bytes};
}

/// Staging slot index for one off-card expert: displaced saves for layers >= banks go to the back; with direct peer
/// staging and an extension buffer in the loan, host experts take extension slots first so peer DMA stays in base.
inline int stage_assign_slot(bool save, bool later_bank, bool direct_ext, bool host, int base_n, int& front, int& back) {
    if (save && later_bank) return --back;
    if (direct_ext && host && back > base_n) return --back;
    return front++;
}

/// The bytes above the floor to ask of the tier for a prompt that needs `need`, `avail` of them there now (`loan` of those the
/// tier's loan, one block). The staging is one block too (`staging` bytes): when the free memory beside the loan, the `floor`
/// included (the prompt leaves as much of the loan unused), cannot hold it, the loan has to hold it whole, however much the two
/// have together. A prompt fits once avail >= the result.
inline uint64_t staging_need(uint64_t need, uint64_t avail, uint64_t loan, uint64_t floor, uint64_t staging) {
    const uint64_t beside = avail > loan ? avail - loan : 0;
    return beside + floor >= staging ? need : std::max(need, beside + staging);
}

/// The bytes above the floor to ask of the tier for a prompt. When `direct_staging` is true (direct peer DMA into
/// cudaMalloc staging, no external loan), count the shared buffer layout's `savings` against `own`, and check the
/// single-block staging fallback against the free memory strictly above `floor` (`beside >= stage_room`).
inline uint64_t prompt_need(uint64_t own, uint64_t savings, uint64_t extra, uint64_t staging, uint64_t stage_room,
                            uint64_t avail, uint64_t loan, uint64_t floor, bool direct_staging) {
    if (direct_staging) {
        const uint64_t base = (own > savings ? own - savings : 0) + extra + staging;
        return staging_need(base, avail, loan, 0, stage_room);
    }
    return staging_need(own + extra + staging, avail, loan, floor, stage_room);
}

/// Whether to protect every slot in `loan` (keeping `bufs_.left = 0`) because sharing covers the loan. With
/// `direct_staging`, also require the free VRAM outside the loan to cover `need_outside`.
inline bool protect_loan(uint64_t loan, uint64_t savings, uint64_t free_out, uint64_t need_outside, bool direct_staging) {
    return loan > 0 && loan <= savings && (!direct_staging || free_out >= need_outside);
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
    // Match prompt_need: only direct copies credit sharing and keep the floor out of staging.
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

}  // namespace basalt::models::mistral5
