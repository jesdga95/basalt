// src/program/serve/prompt_window.hpp - scheduling batch windows between synchronized prompt chunks.
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// A prompt may release control without consuming the serving loop's other commands.
inline bool prompt_yield_queue(std::deque<std::string>& lines, int slot) {
    for (auto it = lines.begin(); it != lines.end();) {
        if (it->rfind("BYIELD ", 0) != 0) { ++it; continue; }
        const int b = std::atoi(it->c_str() + 7);
        it = lines.erase(it);
        if (b == slot) return true;
    }
    return false;
}

/// Admission can defer a short prompt's tail. Newly admitted slots get a bounded turn before a parked read resumes.
template <class Slots, class Halted, class Ready, class Next>
bool prompt_first_windows(Slots& slots, Halted halted, Ready ready, Next next) {
    std::vector<bool> newly_admitted;
    for (const auto& s : slots) newly_admitted.push_back(s.active && s.produced <= 1);
    for (int round = 0; round < 64 && !halted(); ++round) {
        bool first = false;
        for (size_t b = 0; b < slots.size(); ++b) {
            const auto& s = slots[b];
            // a slot preempted for KV room cannot take its turn: it does not hold the read back
            first = first || (newly_admitted[b] && s.active && !s.swapped && s.produced < std::min<int64_t>(s.max_new, 16));
        }
        if (!first || !ready()) return true;
        if (!next()) return false;
    }
    return true;
}

/// True when a fresh between-chunks admission read should let newly admitted slots take a bounded first turn before chunk 1.
inline bool prompt_first_windows_before_read(bool batch_running, int64_t remaining, int window_rows,
                                             int64_t between_min_rows, int beside_rows) {
    if (!batch_running || window_rows <= 0 || beside_rows <= window_rows) return false;
    const int64_t floor = between_min_rows > 0 ? between_min_rows : (int64_t) window_rows;
    return remaining >= floor;
}

/// The most prompt rows read whole in a row before the replies they hold back start (prompt_burst_whole).
constexpr int64_t kPromptBurstMax = 65536;

/// True when a read of `rows` rows goes whole because every running slot was only just admitted: the prompts arrived together,
/// and reading them beside the first replies ends the last one later. A slot that has run a window is never held for it. Slot 0's
/// request may draw its first token before it joins the batch: that token alone does not end the burst.
/// `held`: the rows read since the last window; `burst_rows`: the model's prefill_burst_rows, 0 for never.
template <class Slots>
bool prompt_burst_whole(const Slots& slots, int64_t rows, int64_t held, int64_t burst_rows) {
    if (rows >= burst_rows || held + rows > kPromptBurstMax) return false;
    bool fresh = false;
    for (const auto& s : slots) {
        if (!s.active || s.swapped) continue;   // a swapped-out slot runs no window the read could hold
        if (s.produced > 1 || s.windows > 0) return false;   // a scoring slot counts its rows, not its windows
        fresh = true;
    }
    return fresh;
}

/// True when a read that gave way resumes and the slots admitted meanwhile should take a bounded first turn before it. A model that
/// yields inside a chunk always gives it. Any other model parks only at a chunk's end (BYIELD); its resumed read is then like a
/// fresh one: the turn pays off on the same terms (prompt_first_windows_before_read), not beside a read or before a short rest.
inline bool prompt_first_windows_before_resume(bool at_start, bool resumed_partial, bool yieldable, bool batch_running,
                                               int64_t remaining, int window_rows, int64_t between_min_rows, int beside_rows) {
    if (!at_start || !resumed_partial) return false;
    return yieldable || prompt_first_windows_before_read(batch_running, remaining, window_rows, between_min_rows, beside_rows);
}

/// True when a first turn takes control lines as they come (prompt_window_ready): only before a read that yields inside a chunk,
/// which takes them between its chunks anyway. Any other turn lets them wait for it (read_window_ready), as a fresh read does.
inline bool prompt_first_turn_takes_lines(bool resumed, bool yieldable) { return resumed && yieldable; }

/// Apply leading stops for active slots. Lines that change nothing a window runs are passed over and stay in the queue
/// for dispatch: "TRACE" (its trace_reply is a no-op once a window's gaps_flush answered it), "BYIELD <slot>" (the read
/// it names takes it at its chunk's end, dispatch drops it), "EYIELD" (the encode under way takes it), and a stop for a
/// slot that is not running (one that ended meanwhile, or the slot being admitted). These lines do not hold running slots
/// behind a long read. Any other command keeps its place before the next window.
template <class Slot>
bool prompt_window_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    for (size_t i = 0; i < lines.size();) {
        const std::string& cmd = lines[i];
        if (cmd == "TRACE" || cmd == "EYIELD" || cmd.rfind("BYIELD ", 0) == 0) { ++i; continue; }   // passed over, not popped
        if (cmd.rfind("BSTOP ", 0) != 0) return false;
        const int b = std::atoi(cmd.c_str() + 6);
        if (b < 0 || b >= (int) slots.size() || !slots[(size_t) b].active) { ++i; continue; }
        slots[(size_t) b].stop = true;
        lines.erase(lines.begin() + (long) i);
    }
    // A swapped-out slot cannot decode until KV room returns; only a pending BSTOP still needs a round to cancel it.
    for (const Slot& s : slots)
        if (s.active && (!s.swapped || s.stop)) return true;
    return false;
}

/// The windows during a prompt read, beside a chunk or between two, go on whatever waits behind the read: the next
/// request's command is taken once the read is done either way, so holding the windows for it stalls the running slots
/// for the rest of the read. The leading stops apply first; true while a slot runs.
template <class Slot>
bool prompt_read_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    prompt_window_queue(lines, slots);
    for (const Slot& s : slots)
        if (s.active && (!s.swapped || s.stop)) return true;
    return false;
}

/// The sampler counter of a window whose first `forced` rows are prompt rows: the sampler adds the row, so row `forced`
/// draws index `drawn`.
inline uint64_t window_counter(uint64_t drawn, int forced) { return drawn - (uint64_t) forced; }

/// A prompt's tail past its turn checkpoint, `at` == `turn_at`, read whole by the first decode window: it ends the
/// prompt (`to` == `n` - 1, past `at`) and fits in `rows`.
inline bool tail_in_first_window(int64_t at, int64_t turn_at, int64_t to, int64_t n, int64_t rows) {
    return turn_at > 0 && at == turn_at && to == n - 1 && to > at && n - at <= rows;
}

/// A full read has no room for the reply's input. Never fold across a checkpoint or into an empty reply.
inline bool join_read_tail(int64_t at, int64_t to, int64_t n, int width, int64_t max_new) {
    return max_new > 0 && to == n - 1 && at >= 0 && at < to && to - at < width;
}

/// Between two prompt chunks, run at least one ready window. Start another while less than half the chunk time has elapsed.
template <class Clock, class Ready, class Next>
bool prompt_decode_windows(std::chrono::time_point<Clock> chunk_start, Ready ready, Next next) {
    const auto start = Clock::now();
    const auto budget = (start - chunk_start) / 2;
    do {
        if (!ready()) break;
        if (!next()) return false;
    } while (Clock::now() - start < budget);
    return true;
}

/// A prompt path's products and attention may share work between the rows of a tile, counted from the chunk's first row.
/// Cut at whole tiles, a read keeps the tiles it has in one part.
constexpr int64_t kPromptTileRows = 256;

/// Chunk grid boundary and optional next-chunk lookahead span for a gridded text read in [at, text_end).
struct PromptGridSlice {
    int grid = 0;
    int64_t end = 0;
    bool beside = false;
    bool between = false;
    int next_n = 0;
};

inline bool admission_gridded(bool batch_on, int admit_slot, size_t n_slots, bool slot_idle, int prompt_cache) {
    return (batch_on || (admit_slot >= 0 && n_slots > 1 && prompt_cache > 0)) && slot_idle;
}

inline bool admission_can_yield(int admit_slot, size_t n_slots, bool has_ppl, int prompt_cache) {
    return admit_slot >= 0 && n_slots > 1 && (size_t) admit_slot < n_slots && !has_ppl && prompt_cache > 0;
}

/// Whether the engine can park and resume a prompt that carries media (`prefill_yield_media=1` in INFO): either
/// cooperative mid-chunk yield (`prefill_yieldable`), or batched chunk-boundary admission yield (`BYIELD <slot>`).
inline bool prefill_yields_media(bool yieldable, int batch, int prompt_cache, int window_rows, int alone_rows) {
    return yieldable || (batch > 1 && prompt_cache > 0 && (window_rows > 0 || alone_rows > 0));
}

/// `one_part`: a read beside running slots shorter than the model's prefill_between_min_rows, read whole.
/// `alone_min_rows`: the fewest rows a chunk holds with no slot running (prefill_alone_min_rows).
/// `running_min_rows`: the same beside running slots (prefill_running_min_rows, under half the grid): the cuts lie whole tiles
/// (kPromptTileRows) from `at`, none leaves a shorter chunk, and no chunk grows past `window_rows`.
/// `alone_first_rows`: the finer grid of a read alone (prefill_alone_first_rows; 0: none). Its `first` part ends at that grid's next
/// line, the parts behind it at the last line within `alone_rows`.
inline PromptGridSlice plan_prompt_grid(int64_t at, int64_t text_end, bool gridded, bool batch_running,
                                        int window_rows, int alone_rows, int beside_rows, bool one_part = false,
                                        int alone_min_rows = 0, int running_min_rows = 0,
                                        int alone_first_rows = 0, bool first = false) {
    PromptGridSlice s;
    s.grid = gridded ? (batch_running ? (one_part ? 0 : window_rows) : alone_rows) : 0;
    const int64_t line = !batch_running && alone_first_rows > 0 ? std::min(alone_first_rows, s.grid) : s.grid;
    const auto part_end = [&](int64_t from, int64_t rows) { return std::min(text_end, (from + rows) / line * line); };
    s.end = s.grid > 0 ? part_end(at, first ? line : s.grid) : text_end;
    if (s.grid > 0 && !batch_running) {
        if (s.end - at < alone_min_rows) s.end = std::min(text_end, s.end + s.grid);
        if (text_end - s.end < alone_min_rows) s.end = text_end;
    }
    if (s.grid > 0 && batch_running && running_min_rows > 0 && s.end < text_end) {
        const auto tiled = [at](int64_t end) { return at + (end - at) / kPromptTileRows * kPromptTileRows; };
        s.end = tiled(s.end);
        if (s.end - at < running_min_rows) s.end = std::min(text_end, at + s.grid);
        if (s.end < text_end && text_end - s.end < running_min_rows) {
            s.end = tiled(text_end - running_min_rows);
            if (s.end - at < running_min_rows) s.end = text_end;
        }
    }
    s.beside = s.grid > 0 && batch_running && s.end - at >= beside_rows;
    s.between = s.grid > 0 && batch_running && !s.beside;
    if (s.grid > 0 && s.end < text_end && !s.between && !s.beside) {
        s.next_n = (int) (part_end(s.end, s.grid) - s.end);
    }
    return s;
}

/// Whether a part may be given up for a shorter request that comes while it is read: a read alone, in a part longer than the
/// finer grid's (`first_rows`; 0: none). The request then waits for the last fifth of a wide part at most.
inline bool part_may_drop(const PromptGridSlice& s, int64_t at, int first_rows, bool batch_running) {
    return s.grid > 0 && !batch_running && first_rows > 0 && s.end - at > first_rows;
}

}  // namespace basalt::program::serve
