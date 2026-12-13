// include/basalt/model/loop/flags.hpp - the looped adapter's flags, the same on every model that takes them:
//
//   --loop-adapter PATH   (config key loop-adapter) the adapter's checkpoint (basalt/model/loop/checkpoint.hpp); unset,
//                         the base model, with nothing allocated and nothing run
//   --loop-passes N       (config key loop-passes) core passes per token; default the checkpoint's num_passes.  1 is the
//                         base path, bit for bit; above the checkpoint's max_trained_passes is refused
//   --loop-adaptive       per-token early exit by the 4-stream Hyper-Connection syndrome (default off)
//   --loop-cache-1x       one core state set: the pass-0 anchor is what the cache keeps (default off)
//   --loop-tau-p1 F       the first syndrome threshold (default 2.536153)
//   --loop-tau-p2 F       the second syndrome threshold (default 2.607781)
//   --loop-cal-dump FILE  write the collected syndromes, to re-tune the thresholds
//   --loop-stats FILE     write the tokens/passes distribution
//
// A model takes them in its own parse_flag; a model without loop hooks leaves them unknown.
#pragma once

#include "basalt/model/flag_table.hpp"

#include <string>

namespace basalt::model {
class FlagArgs;

namespace loop {

struct LoopFlags {
    std::string adapter;   ///< --loop-adapter (empty: none)
    int passes = 0;        ///< --loop-passes (0: the checkpoint's num_passes)
    bool adaptive = false;
    bool cache_1x = false;
    float tau_p1 = 2.536153f;
    float tau_p2 = 2.607781f;
    std::string cal_dump;
    std::string stats_path;
    bool given() const { return !adapter.empty(); }
    bool adaptive_given() const { return adaptive || cache_1x; }
};

/// Stores the flag `flag` (--loop-adapter or --loop-passes) the way data/flags.toml declares it: the program's
/// src/program/cli/arguments.cpp calls this for both, as it does for the route flags. A bad value is an error line
/// and `code` 2.
void read_loop_flag(Flag flag, FlagArgs& args, LoopFlags& f, int& code);
/// Takes --loop-adapter or --loop-passes with its value; false for any other flag.  A bad value is an error line and
/// `code` 2.
bool parse_loop_flag(const std::string& a, FlagArgs& args, LoopFlags& f, int& code);
/// --loop-passes without --loop-adapter: false with `err`.
bool check_loop_flags(const LoopFlags& f, std::string& err);

}  // namespace loop
}  // namespace basalt::model
