// include/basalt/program/flag_rules.hpp - rules for flags every model reads the same way.
#pragma once

#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <string>

namespace basalt::program {

/// The batch slots a start runs from `--max-running`. 1 given is the same as unset: a pooled served start runs one slot
/// over the KV pool, any other start runs its solo session (0). 2 or more are that many slots.
inline int resolve_batch_slots(int max_running, bool serve, bool pooled) {
    if (max_running > 1) return max_running;
    return serve && pooled ? 1 : 0;
}

/// The flag parser's CountMib limit (src/model/flag_table.cpp), in MiB: the largest --commit-reserve-mib the CLI
/// accepts.  A direct caller past it saturates instead of letting the byte conversion wrap to zero.
inline constexpr int64_t kMaxCommitReserveMib = INT64_MAX / (1 << 20);

/// The byte figure of a --commit-reserve-mib value.  Values past the parser's limit saturate at UINT64_MAX rather than
/// wrapping, so a direct caller cannot silently turn the check off; the parser already refuses those values.
inline uint64_t commit_reserve_bytes(int64_t reserve_mib) {
    if (reserve_mib <= 0) return 0;
    if (reserve_mib > kMaxCommitReserveMib) return UINT64_MAX;
    return (uint64_t) reserve_mib << 20;
}

/// The refusal `--commit-reserve-mib` words for a budget: "" when the reserve is off, the budget is unknown, or the
/// admission-time headroom is enough.  The start (arguments.cpp) and a request (serve/request_image.cpp) both use this
/// rule, so the figure they refuse on cannot drift.  It is a check of the current headroom, not a prediction of the
/// allocation that follows.
inline std::string commit_reserve_problem(const basalt::platform::CommitBudget& budget, int64_t reserve_mib,
                                          bool physical_only) {
    if (reserve_mib <= 0 || !budget.known) return {};
    const uint64_t headroom = basalt::platform::commit_headroom(budget, physical_only);
    if (headroom >= commit_reserve_bytes(reserve_mib)) return {};
    return "--commit-reserve-mib " + std::to_string(reserve_mib) + ": the system commit headroom is " +
           std::to_string(headroom >> 20) + " MiB, below the reserve (" +
           (physical_only ? "physical-only" : "system") + " budget)";
}

/// Whether the start-time --commit-reserve-mib check applies: the reserve is set and this is not a planning query.
/// `--gpu-plan` loads nothing (the server asks the engine about a model's cards and flags with it), so it must not
/// reject the model for a headroom the actual start will check.
inline bool commit_check_applies(int64_t reserve_mib, bool gpu_plan) {
    return reserve_mib > 0 && !gpu_plan;
}

/// What `--vram-reserve-mib` comes to on a model: the VRAM the main card leaves free.
struct VramReserve {
    int mib = 0;
    enum class How { Default, Given, Raised } how = How::Default;
    int asked = 0;   ///< the value given (Given and Raised)
    int floor = 0;   ///< the model's floor (Raised)
};

/// One rule for every model. A value given is honoured as it is (0 included); unset takes the model's own default spare.
/// A model declares the floor it needs (0: none): a value below it, given or default, is raised to it.
inline VramReserve resolve_vram_reserve(bool given, int asked_mib, int default_mib, int floor_mib) {
    VramReserve r;
    r.mib = std::max(given ? asked_mib : default_mib, 0);
    r.how = given ? VramReserve::How::Given : VramReserve::How::Default;
    r.asked = asked_mib;
    r.floor = floor_mib;
    if (r.mib < floor_mib) {
        r.mib = floor_mib;
        r.how = VramReserve::How::Raised;
    }
    return r;
}

/// The start-log line every model writes for it.
inline std::string vram_reserve_line(const VramReserve& r) {
    std::string s = std::to_string(r.mib) + " MiB";
    switch (r.how) {
    case VramReserve::How::Default: return s + " (the model's default)";
    case VramReserve::How::Given: return s + " (--vram-reserve-mib)";
    case VramReserve::How::Raised:
        return s + " (--vram-reserve-mib " + std::to_string(r.asked) + " is below the " + std::to_string(r.floor) +
               " MiB this model needs, raised to it)";
    }
    return s;
}

/// Use the slots that fit at load time, which can be fewer than requested.
inline std::string low_vram_advice(int slots) {
    std::string hint;
    if (slots > 1)
        hint = "With " + std::to_string(slots) + " slots loaded, try --max-running " + std::to_string(slots - 1) + " first. ";
    return hint + "With --expert-cache auto, try raising --vram-reserve-mib";
}

inline void log_vram_reserve(const char* tag, const VramReserve& r) {
    basalt::log::info(tag, "VRAM reserve: %s", vram_reserve_line(r).c_str());
}

}  // namespace basalt::program
