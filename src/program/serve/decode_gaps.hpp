// src/program/serve/decode_gaps.hpp - a warning line when a decode gap goes over the bar and why it did, plus the
// counters the XGAP line and /metrics read.  The shared serve code fills one WindowRecord per decode window of a
// slot and calls on_window; the cause picker, the counters, the line limiter and the XGAP text live here.  The
// gap warning lines wait in a queue the command thread drains with take_lines().
//
//   slot=... cause=... gap_ms=... bar_ms=... site=... window_ms=... round_ms=... ... t=... suppressed=...
//       a warning line per over-bar gap: at most one per (slot, cause) per second (unless `all`) and at most 1000
//       lines per hour, then one "gap warnings capped for this hour" line; at the next hour one line with how many
//       were dropped.  A `kv` gap is counted but never makes a line (making KV room is normal work).
//   XGAP v=1 enabled=... bar_ms=... now_ms=... start_ms=... counts=... gap_max_ms=... decode_busy_s=...
//       decode_tokens=... last=... slots=...
//       the state line, at most once a second and only when a window was judged since the last line (xgap_due,
//       xgap_line) - its slots= and decode totals are a live gauge, so they refresh while decoding runs under the
//       bar too
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "basalt/core/window_parts.hpp"
#include "basalt/log_text.hpp"
#include "basalt/platform/clock.hpp"

namespace basalt::program::serve {

using GapClock = std::chrono::steady_clock;

/// Why a decode gap went over the bar.  Fixed names (they are a protocol: XGAP, /metrics); 8..15 reserved.
enum class GapCause : uint8_t {
    window_gpu, cpu_offload, kv, emit, idle, command, other, kReserved = 8, kCount = 16
};

/// The name of a cause; "reserved" for 8..15, which the protocol never says.
const char* cause_name(GapCause c);

/// One decode window of one slot, filled once by the shared serve code and passed by reference.  Times in ms.
struct WindowRecord {
    int slot = 0;
    const char* site = "";             ///< trace::site_name of the window ("decode_window" solo, "batch_window")
    GapClock::time_point emitted{};   ///< when its token line was written (end of the emit)
    double gap_ms = -1;                ///< since the slot's previous emit; < 0: no previous emit (no gap to judge)
    double window_ms = 0;              ///< wall time of the model's decode_window/run_window call
    double round_ms = 0;               ///< batch: the round's other decode work within the gap (other slots' and groups' windows, decode_kept, drafts); solo 0
    double round_offload_ms = 0;       ///< batch: the cpu_offload of the other decode work within round_ms (the other slots' and groups' windows since this slot's previous emit), when parts are known; solo 0
    double emit_ms = 0;                ///< the token line writes within the gap (batch: every slot's)
    double kv_ms = 0;                  ///< making KV room before the window
    double idle_ms = 0;                ///< command thread waiting for input/napping within the gap
    double command_ms = 0;             ///< command thread busy between windows within the gap (not idle)
    bool have_parts = false;           ///< `parts` holds this window's difference of WindowParts
    basalt::core::WindowParts parts;   ///< differences over the window (not running totals)
    bool excluded = false;             ///< first window after admission or a read, park/cancel, cold (graph capture)
};

/// The difference of a window's WindowParts running totals: a value below the one before means the model reset
/// them, so the window starts again from the newer one.
basalt::core::WindowParts parts_diff(const basalt::core::WindowParts& now, const basalt::core::WindowParts& before);

/// The cause: the largest of window_gpu (window_ms + round_ms minus the window's own offload and the other decode work's
/// offload when have_parts: a batch round's other decode work is GPU time too, but work that computed CPU experts inside
/// it is not), cpu_offload (parts.cpu_offload_ms clamped to [0, window_ms] plus round_offload_ms
/// clamped to [0, round_ms]: a model whose chains overlap can count more offload than the window's wall time), kv,
/// emit, idle, command, and other = gap_ms minus the sum of all of those (when > 0).  Ties go to the earlier name in
/// the enum order.
GapCause pick_cause(const WindowRecord& r);

/// The gap warning lines of the decode gaps that went over the bar, their counters and their limiter: at most 1000
/// lines per hour, then one capped line; at the next hour one line with how many were dropped.  One per engine, used
/// from the command thread only (its callers: end_slot, the request finish and the stats tick).
class GapWarnings {
public:
    static constexpr int kMaxSlots = 64;       ///< the fixed per-slot tables' size; slots outside it are ignored
    static constexpr int kHourCap = 1000;      ///< gap warning lines per hour, then one "gap warnings capped for this hour"
    static constexpr int64_t kHourMs = 3600000;  ///< the hour kHourCap counts over, on the records' own emitted clock
    static constexpr int64_t kRateMs = 1000;   ///< the per-(slot, cause) line limit

    GapWarnings();

    /// Gap warnings on/off, the bar in ms (default 50), `all` = no per-slot limit (the process cap still holds).
    void configure(bool enabled, double bar_ms = 50, bool all = false);

    /// One decode window of one slot: true when its gap went over the bar and was counted.  Records of excluded
    /// windows, of gaps without a previous emit and of slots outside the tables count nothing.  The counters run
    /// whether gap warnings are on or not; only the lines need `enabled`.
    bool on_window(const WindowRecord& r);

    /// The queued gap warning lines; the command thread writes them.
    std::vector<std::string> take_lines();

    /// A request starts in `slot`: its tally (the over-bar gaps by cause and the max gap) starts from zero.
    void request_begin(int slot);

    /// One warning line with the request's over-bar gaps by cause; empty when gap warnings are off or it had none.
    /// Takes the slot's tally with it: reset whether or not a line came out, so the summary can print only once.
    std::string take_request_summary(int slot);

    /// The XGAP state line: the counters, the latest over-bar gaps and the last gap of every slot that had one.
    std::string xgap_line(GapClock::time_point now, GapClock::time_point start, double decode_busy_s,
                           int64_t decode_tokens) const;

    /// Whether an XGAP line is due: at most once a second and only when a window was judged since the last line
    /// (or on the first call).  The caller that gets true writes the xgap_line.
    bool xgap_due(GapClock::time_point now);

    int64_t counts(GapCause c) const;
    double gap_max_ms() const { return gap_max_ms_; }
    double last_gap_ms(int slot) const { return slot >= 0 && slot < kMaxSlots ? last_gap_[slot] : -1; }

private:
    static constexpr int kCauses = 7;      ///< the named causes, in the enum's order
    static constexpr int kLastRing = 8;    ///< the latest over-bar gaps kept for XGAP
    static constexpr int64_t kNoLine = -1; ///< (slot, cause) never made a line

    struct RequestTally {
        int64_t counts[kCauses] = {};
        double gap_max_ms = 0;
    };
    struct LastGap {
        int slot = 0;
        int64_t t_ms = 0;
        double gap_ms = 0;
        GapCause cause = GapCause::other;
        char site[32] = {};
    };

    static int64_t steady_ms(GapClock::time_point t);
    static std::string num1(double v);

    /// The newest over-bar gaps, oldest first; the ring overwrites its oldest entry when full.
    void note_last(const WindowRecord& r, GapCause cause);

    /// The limiter and the queue of one over-bar gap's line (never called for `kv`).  A line dropped by the
    /// per-(slot, cause) limit adds 1 to that pair's suppressed count; the next line for it says so and resets.
    void warn_line(const WindowRecord& r, GapCause cause);

    bool enabled_ = false;
    double bar_ms_ = 50;
    bool all_ = false;
    double gap_max_ms_ = 0;
    int64_t counts_[(int) GapCause::kCount] = {};
    double last_gap_[kMaxSlots];               ///< the slot's last gap, -1 when it had none
    RequestTally req_[kMaxSlots];              ///< the current request's tally per slot
    int64_t last_line_ms_[kMaxSlots][kCauses]; ///< when the pair last made a line
    int64_t suppressed_[kMaxSlots][kCauses];   ///< lines dropped for the pair since its last line
    int64_t lines_ = 0;                        ///< gap warning lines made in the current hour window, against the cap
    bool capped_ = false;                      ///< the hour's cap is hit: its further lines count into capped_dropped_
    int64_t budget_start_ms_ = kNoLine;        ///< the current hour window's start, on the records' own emitted clock
    int64_t capped_dropped_ = 0;               ///< lines the cap dropped within the current window
    LastGap last_[kLastRing];
    int last_n_ = 0;
    int last_head_ = 0;
    uint64_t version_ = 0;          ///< grows with every judged window (over the bar or not)
    uint64_t sent_version_ = 0;     ///< version_ when the last XGAP line was taken
    bool first_xgap_ = true;
    GapClock::time_point xgap_at_{};
    std::vector<std::string> pending_;
};

}  // namespace basalt::program::serve
